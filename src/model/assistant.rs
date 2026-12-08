//! # A Gemma 4 assistant, as a drafter
//!
//! Google publishes small "assistant" models beside Gemma 4 (`google/gemma-4-E2B-it-assistant` and the others; in
//! GGUF files the architecture `gemma4-assistant`). An assistant drafts tokens for its Gemma 4 model, the target:
//! a few blocks that compute a query only and attend to the target's own stored K and V, fed with the target's
//! embedding of a token and the target's last hidden state.
//!
//! One step of the graph: the token's row of the target's `token_embd`, scaled by the square root of the target's
//! width, is joined with the paired row h (the embedding first) and mixed by `pre_projection` into the assistant's
//! width. Each block then computes a query only (RMS-normed per head, rotated at the step's position), attends over
//! the target's cache with a scale of 1, and adds its feed-forward part (tanh GELU) as a gemma4 block does, with
//! the norms after attention and after the feed-forward and the per-layer output scale. The final norm gives a row
//! y; the logits are the assistant's `token_embd` times y (over the whole vocabulary), and `post_projection` of y is
//! the paired row of the next step.
//!
//! Each block is a gemma4 shared-KV block, so [`Assistant`] holds the blocks as a gemma4 [`Model`] made from a view
//! of the file, whose blocks read the target's cache ([`ModelConfig::foreign_kv`]) and whose pass adds no position to
//! it; the two projections are applied before and after that pass. How the session drafts with it is in
//! `session.rs`.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4-assistant.cpp llama_model_gemma4_assistant::graph::graph

use crate::canonical::{CanonicalFile, Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::kernels;

use super::config::{ASSISTANT_KEY, Architecture, ForeignKv};
use super::kv_cache::KvCache;
use super::{Linear, Logits, Model, Rows};

/// The architecture name of an assistant's file.
const ARCH: &str = "gemma4-assistant";

/// A Gemma 4 assistant paired with its target, ready to draft.
#[derive(Debug, Clone)]
pub struct Assistant {
    /// The blocks, the final norm and the output (the assistant's own `token_embd`), as a gemma4 model that reads
    /// the target's cache.
    model: Model,
    /// `nextn.pre_projection`: `[n_embd, 2 * n_target]`, from the target's embedding and hidden state.
    pre_projection: Linear,
    /// `nextn.post_projection`: `[n_target, n_embd]`, the next step's hidden state.
    post_projection: Linear,
    /// The target's width.
    n_target: usize,
}

impl Assistant {
    /// Whether `file` is a Gemma 4 assistant (`general.architecture` `gemma4-assistant`).
    pub fn is_assistant(file: &CanonicalFile) -> bool {
        file.metadata.get("general.architecture").and_then(TypedValue::as_str) == Some(ARCH)
    }

    /// The assistant of `file` for `target`.
    ///
    /// The assistant keeps no cache of its own: each of its sliding-window blocks reads the K and V the target's
    /// second-to-last block reads, and each of its full-attention blocks those its last block reads (following the
    /// target's own sharing of K and V between its blocks).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `target` is not a gemma4 model, or the two do not fit: another vocabulary, an
    /// `embedding_length_out` other than the target's width, or blocks whose heads cannot read the target's K and
    /// V; the errors of [`Model::from_canonical`] for the blocks and of the projections' tensors.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model::create_memory (LLM_ARCH_GEMMA4_ASSISTANT)
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4-assistant.cpp llama_model_gemma4_assistant::load_arch_tensors
    pub fn from_canonical(file: &CanonicalFile, target: &Model, n_ctx: usize) -> Result<Assistant> {
        let path = file.provenance.source_path.clone();
        let refuse = |detail: String| Error::Unsupported { path: path.clone(), detail };
        let t = &target.config;
        if t.arch != Architecture::Gemma4 {
            return Err(refuse(format!("a Gemma 4 assistant drafts for a gemma4 model, not {}", t.arch.name())));
        }
        let view = view_of(file);
        let mut model = Model::from_canonical(&view, n_ctx, None)?;
        let c = &model.config;
        // embedding_length_out carries the target's width, which must differ from the assistant's own.
        let n_target = file.metadata.get(&format!("{ARCH}.embedding_length_out")).and_then(TypedValue::as_u64);
        if n_target != Some(t.n_embd as u64) || t.n_embd == c.n_embd {
            return Err(refuse(format!(
                "its {ARCH}.embedding_length_out is {n_target:?}, and the target's width is {}",
                t.n_embd
            )));
        }
        // Its proposals are token ids of the target's vocabulary.
        if c.n_vocab != t.n_vocab {
            return Err(refuse(format!("its vocabulary has {} tokens, the target's {}", c.n_vocab, t.n_vocab)));
        }
        // Window blocks read what the target's block n_layer - 2 reads, full blocks what its block n_layer - 1
        // reads, each followed through the target's own sharing.
        let source = |il: usize| {
            let l = t.kv_layer(il);
            (l, t.layers[l])
        };
        let foreign = ForeignKv { window: source(t.n_layer - 2), full: source(t.n_layer - 1) };
        for (il, shape) in c.layers.iter().enumerate() {
            let (l, read) = if c.swa_layers[il] { foreign.window } else { foreign.full };
            // The same check as for a block of the model itself that reads another block's K and V: the same
            // head width, and query heads that divide evenly among the K and V heads.
            if read.d != shape.d || !shape.n_head.is_multiple_of(read.n_head_kv) {
                return Err(refuse(format!(
                    "its block {il} reads the target's block {l}, whose heads of {} values ({} of them) do not fit \
                     its {} query heads of {}",
                    read.d, read.n_head_kv, shape.n_head, shape.d
                )));
            }
        }
        model.config.foreign_kv = Some(foreign);
        let linear = |name: &str, rows: usize, cols: usize| -> Result<Linear> {
            let tensor =
                file.tensor(name).ok_or_else(|| Error::MissingTensor { path: path.clone(), name: name.to_string() })?;
            let w = kernels::Matrix::new(tensor.clone());
            if (w.rows(), w.cols()) != (rows, cols) {
                return Err(Error::Malformed {
                    path: path.clone(),
                    format: "gguf",
                    detail: format!("{name} is {} x {}, not {rows} x {cols}", w.rows(), w.cols()),
                });
            }
            Ok(Linear { w, bias: None, scale: None })
        };
        let embd = model.config.n_embd;
        Ok(Assistant {
            pre_projection: linear("nextn.pre_projection.weight", embd, 2 * t.n_embd)?,
            post_projection: linear("nextn.post_projection.weight", t.n_embd, embd)?,
            model,
            n_target: t.n_embd,
        })
    }

    /// The blocks as a model, for placing them as the target is placed (its precision, the GPU).
    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    /// The blocks as a model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// One step: `token` with its paired row `h` (`n_target` values), at the position after what `cache` (the
    /// target's) holds, which it reads and leaves as it was. Returns the logits and the next step's paired row
    /// (`h_next`).
    ///
    /// The graph is the one the module documentation describes.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `h` is not one row of the target's width; the errors of the pass.
    pub fn step(&self, target: &Model, token: u32, h: &[f32], cache: &mut KvCache) -> Result<(Logits, Vec<f32>)> {
        let nt = self.n_target;
        if h.len() != nt {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{} values paired with a token for the assistant, not {nt}", h.len()),
            });
        }
        // e: the target's embedding of the token times sqrt(n_target), as the target scales its own (`forward`).
        let mut joined = kernels::rows(&target.token_embd, &[token])?;
        let scale = (nt as f32).sqrt();
        joined.iter_mut().for_each(|v| *v *= scale);
        joined.extend_from_slice(h);
        let x = self.pre_projection.apply(&joined, 1)?;
        // The step's position: the one after the target's cache, which the pass does not add to.
        let p0 = cache.len();
        let rope = [[p0, p0, p0, 0]];
        let (mut logits, mut rows) =
            self.model.forward_inner(Rows::Placed { values: &x, rope: &rope }, cache, 1, false, 1)?;
        let (last, y) = match (logits.pop(), rows.pop()) {
            (Some(last), Some(y)) => (last, y),
            _ => {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "the assistant's pass gave no logits".into(),
                });
            }
        };
        let h_next = self.post_projection.apply(&y.into_vec()?, 1)?;
        Ok((last, h_next))
    }
}

/// The assistant's file seen as a gemma4 model: its keys under `gemma4.`, and [`ASSISTANT_KEY`], by which the
/// configuration takes every block as one that stores no K and V of its own.
fn view_of(file: &CanonicalFile) -> CanonicalFile {
    let mut metadata = Metadata::new();
    let prefix = format!("{ARCH}.");
    for (k, v) in file.metadata.iter() {
        let key = match k.strip_prefix(&prefix) {
            Some(rest) => format!("gemma4.{rest}"),
            None => k.to_string(),
        };
        metadata.insert(key, v.clone());
    }
    metadata.insert("general.architecture".into(), TypedValue::String("gemma4".into()));
    metadata.insert(ASSISTANT_KEY.into(), TypedValue::Bool(true));
    CanonicalFile { tensors: file.tensors.clone(), metadata, provenance: file.provenance.clone() }
}
