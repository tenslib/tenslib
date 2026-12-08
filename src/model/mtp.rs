//! # A model's own MTP block, as a drafter
//!
//! Qwen 3.5's files (qwen35, qwen35moe) may keep a multi-token-prediction block after their language blocks
//! (`nextn_predict_layers` 1, the last block `blk.{L}`). It drafts tokens for the model: the MTP graph runs with its
//! own KV cache, fed each token with the model's hidden state of the position before.
//!
//! The head takes two inputs at each position: the token's embedding e (from `nextn.embed_tokens` when the file has
//! it, else from `token_embd`) and the hidden-state row h paired with it. Each is RMS-normed with its own weight
//! (`nextn.enorm`, `nextn.hnorm`), the two are joined (e first) and mixed by `nextn.eh_proj` into one row x. A
//! full-attention qwen35 block with the MTP block's own tensors runs on x; its output is RMS-normed with
//! `nextn.shared_head_norm` (else `output_norm`), which gives the head's own hidden state (h_nextn), and the logits
//! are `nextn.shared_head_head` (else `output.weight`) times that row.
//!
//! qwen4exp's head (Qwen4) is the same with several residual streams: h is the model's streams after its last block
//! (`streams * n_embd` values, before the output mixer), RMS-normed as one row with `nextn.hnorm`, and each stream s
//! is mixed with e alone, `eh_proj([e, h_s])`, giving the head's input streams. Its block is a qwen4exp block (the
//! mixers, gated attention with QSA, the experts), its streams after the block are its h_nextn, and the logits are
//! `output.weight` times its own output mixer (`nextn.hc_head_*`). The head may come from a file of its own, beside
//! the model's (the head's block, the embedding and the output: unsloth's `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
//!
//! So the head is the model's graph with one block: [`MtpHead`] holds a one-block [`Model`] made from a view of the
//! same file (block L as block 0, the head's norm and output as the model's), whose pass runs the block, its cache
//! and its head on the CPU or the GPU as any model's does, and the input mix (`eh_proj`) before it, whose rows go in
//! as rows given in place of tokens. How the session drafts with it is in `session.rs`.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::graph_mtp::graph_mtp
// UPSTREAM llama.cpp a9d9b7e28652 src/models/qwen4exp.cpp llama_model_qwen4exp::graph_mtp

use std::path::Path;

use crate::canonical::{ArrayValue, CanonicalFile, CanonicalTensor, Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::kernels;

use super::kv_cache::KvCache;
use super::{Linear, Logits, Model, Rows};

/// A model's MTP block, ready to draft: the one-block model and the input mix.
#[derive(Debug, Clone)]
pub struct MtpHead {
    /// The MTP block as a model of one block: its embeddings, block, final norm and head.
    model: Model,
    /// `nextn.eh_proj`: `[n_embd, 2 * n_embd]`, the mix of the normed embedding and hidden state.
    eh_proj: Linear,
    /// `nextn.enorm` and `nextn.hnorm`: the weights of the two norms before the mix (`hnorm` has `streams * n_embd`).
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    /// The residual streams (qwen4exp's hyper_connection.count; 1 for qwen35).
    streams: usize,
}

impl MtpHead {
    /// The MTP head of `file`, or `None` when it has none to draft with: an architecture other than qwen35, qwen35moe
    /// and qwen4exp, or no MTP block (`nextn_predict_layers` 0). `file` may also be a file of the head alone.
    ///
    /// The MTP block is the file's last block. A file with more than one is refused: how several heads would chain
    /// is not settled.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for more than one MTP block; the errors of [`Model::from_canonical`] for the block.
    /// `n_vocab` is as for [`Model::from_canonical`] (the vocabulary size of a Hugging Face directory).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::graph_mtp::graph_mtp: one MTP block
    // only (its asserts on n_layer_nextn).
    pub fn from_canonical(file: &CanonicalFile, n_ctx: usize, n_vocab: Option<usize>) -> Result<Option<MtpHead>> {
        let path = file.provenance.source_path.clone();
        let arch_name = match file.metadata.get("general.architecture").and_then(TypedValue::as_str) {
            Some(name @ ("qwen35" | "qwen35moe" | "qwen4exp")) => name.to_string(),
            _ => return Ok(None),
        };
        let key = |name: &str| format!("{arch_name}.{name}");
        let count = |name: &str| file.metadata.get(&key(name)).and_then(TypedValue::as_u64).unwrap_or(0) as usize;
        let (n_nextn, n_all) = (count("nextn_predict_layers"), count("block_count"));
        match n_nextn {
            0 => return Ok(None),
            1 => {}
            n => {
                return Err(Error::Unsupported {
                    path,
                    detail: format!("{n} MTP blocks: drafting with chained MTP heads is not supported"),
                });
            }
        }
        let l = n_all - 1;
        let view = view_of(file, &arch_name, l, n_all);
        let model = Model::from_canonical(&view, n_ctx, n_vocab)?;
        let nextn = |part: &str| format!("blk.{l}.nextn.{part}");
        let n_embd = model.config.n_embd;
        let streams = model.config.hyper.as_ref().map_or(1, |h| h.streams);
        let missing = |name: &str| Error::MissingTensor { path: path.clone(), name: name.to_string() };
        let vector = |name: &str| -> Result<Vec<f32>> {
            let tensor = file.tensor(name).ok_or_else(|| missing(name))?;
            kernels::Matrix::new(tensor.clone()).to_vec()
        };
        let eh = kernels::Matrix::new(
            file.tensor(&nextn("eh_proj.weight")).ok_or_else(|| missing(&nextn("eh_proj.weight")))?.clone(),
        );
        if (eh.rows(), eh.cols()) != (n_embd, 2 * n_embd) {
            return Err(Error::Malformed {
                path,
                format: "gguf",
                detail: format!(
                    "{} is {} x {}, not {n_embd} x {}",
                    nextn("eh_proj.weight"),
                    eh.rows(),
                    eh.cols(),
                    2 * n_embd
                ),
            });
        }
        Ok(Some(MtpHead {
            model,
            eh_proj: Linear { w: eh, bias: None, scale: None },
            enorm: vector(&nextn("enorm.weight"))?,
            hnorm: {
                let hnorm = vector(&nextn("hnorm.weight"))?;
                if hnorm.len() != streams * n_embd {
                    return Err(Error::Malformed {
                        path,
                        format: "gguf",
                        detail: format!(
                            "{} has {} values, not {}",
                            nextn("hnorm.weight"),
                            hnorm.len(),
                            streams * n_embd
                        ),
                    });
                }
                hnorm
            },
            streams,
        }))
    }

    /// Whether `file` holds an MTP head alone: `nextn_predict_layers` above 0, the last block's `nextn.eh_proj`, and
    /// no language block (no `blk.0`), as `convert_hf_to_gguf.py --mtp` writes it beside the model.
    pub fn is_head_file(file: &CanonicalFile) -> bool {
        let Some(arch) = file.metadata.get("general.architecture").and_then(TypedValue::as_str) else { return false };
        let count = |name: &str| {
            file.metadata.get(&format!("{arch}.{name}")).and_then(TypedValue::as_u64).unwrap_or(0) as usize
        };
        let n_all = count("block_count");
        count("nextn_predict_layers") > 0
            && n_all > 0
            && file.tensor(&format!("blk.{}.nextn.eh_proj.weight", n_all - 1)).is_some()
            && !file.tensors.iter().any(|t| t.name.starts_with("blk.0."))
    }

    /// The one-block model, for placing it as the model is placed (its precision, the GPU).
    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    /// The one-block model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The values of a hidden-state row the head reads: the model's width, times the streams of a qwen4exp model.
    pub fn hidden_width(&self) -> usize {
        self.streams * self.model.config.n_embd
    }

    /// An empty cache for the head, for `n_ctx` positions (as long as the model's context).
    ///
    /// # Errors
    ///
    /// As [`Model::new_cache`].
    pub fn new_cache(&self, n_ctx: usize) -> Result<KvCache> {
        self.model.new_cache(n_ctx)
    }

    /// Runs the head on `tokens`, each paired with the row of `hidden` at the same index (the model's hidden state
    /// of the position before the token's, or zeros for a sequence's first token), at the positions after what
    /// `cache` holds. Returns the logits after the last token and the head's own hidden state (its h_nextn) of
    /// every token.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `hidden` is not one row of the model's width per token; the errors of the pass.
    pub fn step(&self, tokens: &[u32], hidden: &[f32], cache: &mut KvCache) -> Result<(Logits, Vec<Logits>)> {
        let c = &self.model.config;
        let (n, embd, hc) = (tokens.len(), c.n_embd, self.streams);
        if n == 0 || hidden.len() != n * hc * embd {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{n} tokens and {} hidden values for the MTP head", hidden.len()),
            });
        }
        // x = eh_proj([rms_norm(e) * enorm, rms_norm(h) * hnorm]), e first.
        let mut e = kernels::rows(&self.model.token_embd, tokens)?;
        kernels::rms_norm(&mut e, embd, c.eps, &self.enorm);
        // h normed as one row of all its streams; each stream then joined with e (qwen4exp), giving n * hc rows.
        let mut h = hidden.to_vec();
        kernels::rms_norm(&mut h, hc * embd, c.eps, &self.hnorm);
        let mut joined = Vec::with_capacity(2 * n * hc * embd);
        for (e, h) in e.chunks_exact(embd).zip(h.chunks_exact(hc * embd)) {
            for h in h.chunks_exact(embd) {
                joined.extend_from_slice(e);
                joined.extend_from_slice(h);
            }
        }
        let x = self.eh_proj.apply(&joined, n * hc)?;
        // The positions after the cache's, as a text token's: (p, p, p, 0).
        let next = cache.rope_next();
        let rope: Vec<[usize; 4]> = (next..next + n).map(|p| [p, p, p, 0]).collect();
        let result = self.model.forward_inner(Rows::Placed { values: &x, rope: &rope }, cache, 1, false, n);
        let (mut logits, rows) = result?;
        let last = logits.pop().ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: "the MTP head gave no logits".into(),
        })?;
        Ok((last, rows))
    }
}

/// `file` seen as a model of one block: its block `l` as block 0, the MTP head's embeddings, norm and output as the
/// model's (each the head's own tensor when the file has it, else the model's: `nextn.embed_tokens` or
/// `token_embd`, `nextn.shared_head_norm` or `output_norm`, `nextn.shared_head_head` or `output.weight`), its keys
/// for one full-attention block.
fn view_of(file: &CanonicalFile, arch: &str, l: usize, n_all: usize) -> CanonicalFile {
    let mut metadata = Metadata::new();
    for (k, v) in file.metadata.iter() {
        let value = match v {
            // Per-layer arrays have an entry for every block in the file: block l's alone.
            TypedValue::Array(values) if k.starts_with(&format!("{arch}.")) && values.len() == n_all => {
                slice_one(values, l).map_or_else(|| v.clone(), TypedValue::Array)
            }
            _ => v.clone(),
        };
        metadata.insert(k.to_string(), value);
    }
    // qwen4exp: PLE is in a language block, not the head's.
    metadata.retain(|k, _| !k.starts_with(&format!("{arch}.ple.")));
    metadata.insert(format!("{arch}.block_count"), TypedValue::U32(1));
    metadata.insert(format!("{arch}.nextn_predict_layers"), TypedValue::U32(0));
    // The MTP block is a full-attention block, not a recurrent one.
    metadata.insert(format!("{arch}.attention.recurrent_layers"), TypedValue::Bool(false));
    let prefix = format!("blk.{l}.");
    let nextn = format!("blk.{l}.nextn.");
    let named = |name: &str| file.tensor(name).cloned();
    let renamed = |t: &CanonicalTensor, name: &str| CanonicalTensor { name: name.to_string(), ..t.clone() };
    let mut tensors: Vec<CanonicalTensor> = Vec::new();
    for t in &file.tensors {
        if let Some(rest) = t.name.strip_prefix(&prefix)
            && !t.name.starts_with(&nextn)
        {
            tensors.push(renamed(t, &format!("blk.0.{rest}")));
        }
    }
    let first = |names: [&str; 2]| names.iter().find_map(|n| named(n));
    if let Some(t) = first([&format!("{nextn}embed_tokens.weight"), "token_embd.weight"]) {
        tensors.push(renamed(&t, "token_embd.weight"));
    }
    if let Some(t) = first([&format!("{nextn}shared_head_norm.weight"), "output_norm.weight"]) {
        tensors.push(renamed(&t, "output_norm.weight"));
    }
    if let Some(t) = first([&format!("{nextn}shared_head_head.weight"), "output.weight"]) {
        tensors.push(renamed(&t, "output.weight"));
    }
    // qwen4exp: the head's own output mixer stands as the model's.
    for part in ["norm", "down", "up"] {
        if let Some(t) = named(&format!("{nextn}hc_head_{part}.weight")) {
            tensors.push(renamed(&t, &format!("output_hc_{part}.weight")));
        }
    }
    let mut provenance = file.provenance.clone();
    provenance.source_path = Path::new(&format!("{} (MTP block)", file.provenance.source_path.display())).to_path_buf();
    CanonicalFile { tensors, metadata, provenance }
}

/// Entry `l` of a per-layer array, as an array of one.
fn slice_one(values: &ArrayValue, l: usize) -> Option<ArrayValue> {
    Some(match values {
        ArrayValue::Bool(v) => ArrayValue::Bool(vec![*v.get(l)?]),
        ArrayValue::U32(v) => ArrayValue::U32(vec![*v.get(l)?]),
        ArrayValue::I32(v) => ArrayValue::I32(vec![*v.get(l)?]),
        ArrayValue::U64(v) => ArrayValue::U64(vec![*v.get(l)?]),
        ArrayValue::I64(v) => ArrayValue::I64(vec![*v.get(l)?]),
        ArrayValue::F32(v) => ArrayValue::F32(vec![*v.get(l)?]),
        _ => return None,
    })
}
