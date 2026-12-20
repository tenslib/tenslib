//! # DFlash drafters: DSpark and DFlash2
//!
//! A DFlash draft model (a GGUF file of the architecture `dflash`, published beside its target) proposes several
//! tokens at a time for its target model to check. It keeps a cache of its own, written from the target's hidden
//! states of every position the target has computed, and drafts a block in one pass: the last accepted token and a
//! row for each proposal, which attend to that cache and to one another, then a head that walks the block position by
//! position.
//!
//! ```text
//!   target pass ---- features of each position ----> inject: K and V of each draft layer
//!                                                              |
//!   last token, mask, mask, ... ---> block pass ---------------+---> head ---> proposals
//!                                    attends to the cache and the block
//! ```
//!
//! Two variants are read, told apart by their tensors as llama.cpp tells them:
//!
//! - **DSpark** (a Markov head, `markov_w1`), the kind Inkling-2-Mini's draft is: per-layer context mixes (no `fc`),
//!   mask embeddings, the recurrent Markov head with a context state, no confidence head.
//! - **DFlash2** (a selector, `selector_hidden`), the kind Muse Glimmer 1.5's draft is: one projection `fc` of the
//!   features shared by the layers, the mask token's embedding for the rows after the anchor, grouped dynamic
//!   convolutions around each layer's attention and feed-forward, and a selector that scores the step from each
//!   position's likeliest candidates to the next position's.
//!
//! Both take the target's own token embeddings and output. Files of the other variants (base DFlash, LiliCorr, the
//! DeepSeek-V4 and Mistral Large 4 backbones) are refused, and so are files with parts these drafts do not have.
//!
//! This module computes on the CPU with the matrices wherever they were placed (a product with a matrix on a GPU is
//! computed there). It does not decide when to draft or what to keep of a draft: that is the session's.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/dspark.cpp llama_model_dflash::graph_dspark::graph_dspark

use std::collections::VecDeque;

use half::f16;

use crate::canonical::{ArrayValue, CanonicalFile, TypedValue};
use crate::error::{Error, Result};
use crate::kernels::{self, Matrix};

use super::{Linear, Model};

/// The architecture name of a draft's file.
const ARCH: &str = "dflash";

/// A DFlash draft model (DSpark or DFlash2) paired with its target.
#[derive(Debug, Clone)]
pub struct Dflash {
    layers: Vec<Layer>,
    /// `output_norm`: the final norm of the block pass.
    output_norm: Vec<f32>,
    /// What the block's rows are.
    rows: BlockRows,
    /// DFlash2: `fc` and `enc.output_norm`, the projection of the target's features that every layer's context K
    /// and V are made from. DSpark's layers mix the features themselves (`Layer::context`).
    fc: Option<(Linear, Vec<f32>)>,
    /// What walks the block.
    head: Head,
    /// `dflash.target_layers`: the target's layer visits whose input is read, in the order of the features.
    target_layers: Vec<usize>,
    /// The width, the target's too.
    embd: usize,
    n_head: usize,
    n_head_kv: usize,
    /// Values per head.
    d: usize,
    eps: f32,
    /// `dflash.block_size`: the most rows of a block, the anchor included.
    block_size: usize,
    /// The window of the sliding-window layers.
    window: usize,
    /// Whether every row of a block sees the cache through its first row's window (DSpark, llama.cpp's
    /// `block_uniform`), rather than each through its own (DFlash2).
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/dspark.cpp: self_attn_mask_swa.block_uniform
    uniform_window: bool,
    rope: kernels::RopeParams,
    n_rot: usize,
    /// The vocabulary, the target's too.
    n_vocab: usize,
    /// DFlash2's convolutions: `dflash.conv_kernel_size` taps, one coefficient per `dflash.conv_group_size`
    /// channels (0 and 0 for DSpark).
    conv_kernel: usize,
    conv_group: usize,
}

/// The rows of a block after the anchor, and the anchor's.
#[derive(Debug, Clone)]
enum BlockRows {
    /// DSpark: the anchor's token embedding normed with `token_embd_norm`; the k-th row after it `mask_embd`'s row
    /// k - 1.
    Mask { token_embd_norm: Vec<f32>, mask_embd: Vec<f32> },
    /// DFlash2: the token embeddings of the anchor and of the mask token (`tokenizer.ggml.mask_token_id`) after it.
    Tokens { mask: u32 },
}

/// What walks the block's rows.
#[derive(Debug, Clone)]
enum Head {
    Markov(Box<Markov>),
    Selector(Box<Selector>),
}

/// DSpark's recurrent Markov head with a context state.
#[derive(Debug, Clone)]
struct Markov {
    /// `markov_w1`: a row of `rank` values per token.
    w1: Matrix,
    /// `markov_w2` and its bias: the head's bias on the logits, from `rank` values.
    w2: Linear,
    /// `joint_proj` and its bias: `3 * rank` values from `2 * rank + 2 * n_embd`.
    joint_proj: Linear,
    /// `markov_ctx_mix` and `markov_ctx_norm`: the head's own mix of the target features (f_rnn).
    ctx_mix: Vec<f32>,
    ctx_norm: Vec<f32>,
    /// `markov_w1`'s width.
    rank: usize,
    /// The draft file's `final_logit_softcapping`: each position's logits plus the Markov bias are `tanh(v / c) * c`
    /// before the most likely is taken (0, the default, is no cap).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::load_arch_hparams
    softcap: f32,
}

/// DFlash2's selector.
#[derive(Debug, Clone)]
struct Selector {
    /// `selector_predecessor` and `selector_successor`: a row of `rank` values per token.
    predecessor: Matrix,
    successor: Matrix,
    /// `selector_hidden`: each position's gate, `rank` values from its final hidden row.
    hidden: Linear,
    /// `dflash.selector_top_k`: the candidates of each position.
    top_k: usize,
    /// `logit_scale` (0: none) and `final_logit_softcapping` (0: none), the latter applied to the logits, or to the
    /// scores where `selector_softcap_after_correction` says so.
    logit_scale: f32,
    softcap: f32,
    softcap_after: bool,
}

/// One block of the draft.
#[derive(Debug, Clone)]
struct Layer {
    attn_norm: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Linear,
    up: Linear,
    down: Linear,
    /// DSpark: this layer's own mix of the target features and its context K and V.
    context: Option<LayerContext>,
    /// DFlash2: the convolutions around the attention and the feed-forward.
    conv: Option<Conv>,
    /// Whether this layer sees the window only.
    swa: bool,
}

/// A DSpark layer's context: `ctx_mix` (its weights of the target features), `ctx_norm`, and the K and V of the mix.
#[derive(Debug, Clone)]
struct LayerContext {
    mix: Vec<f32>,
    norm: Vec<f32>,
    k: Linear,
    v: Linear,
    k_norm: Vec<f32>,
}

/// A DFlash2 layer's convolutions: `attn_conv_base` and `attn_conv_proj`, `ffn_conv_base` and `ffn_conv_proj`. Each
/// base holds `n_embd` values per tap and side; each projection gives `2 * kernel` coefficients per group of
/// channels and row.
#[derive(Debug, Clone)]
struct Conv {
    attn_base: Vec<f32>,
    attn_proj: Linear,
    ffn_base: Vec<f32>,
    ffn_proj: Linear,
}

/// A draft's cache: what [`Dflash::inject`] wrote for each position the target computed.
#[derive(Debug, Clone, Default)]
pub struct DflashCache {
    /// The positions written, ascending.
    positions: Vec<usize>,
    /// Per layer: the keys (rotated) and the values of each position, `n_head_kv * d` values each, rounded to F16
    /// as a cache of F16 entries holds them.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// DSpark: f_rnn of the latest positions, the position and its row.
    f_rnn: VecDeque<(usize, Vec<f32>)>,
}

/// The names the drafters had before DFlash2 was read.
#[doc(hidden)]
pub type Dspark = Dflash;
#[doc(hidden)]
pub type DsparkCache = DflashCache;

impl DflashCache {
    /// The number of positions written.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether nothing is written.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Keeps the first `n` positions only (the target went back to them).
    pub fn truncate(&mut self, n: usize) {
        if n >= self.positions.len() {
            return;
        }
        let per = self.k.iter().map(|k| k.len() / self.positions.len()).collect::<Vec<_>>();
        for ((k, v), per) in self.k.iter_mut().zip(&mut self.v).zip(per) {
            k.truncate(n * per);
            v.truncate(n * per);
        }
        self.positions.truncate(n);
        let last = self.positions.last().copied();
        self.f_rnn.retain(|(p, _)| last.is_some_and(|last| *p <= last));
    }
}

/// The value an F16 cache holds for `x`.
fn through_f16(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = f16::from_f32(*v).to_f32());
}

impl Dflash {
    /// Whether `file` is a draft of the `dflash` architecture (any variant).
    pub fn is_dflash(file: &CanonicalFile) -> bool {
        file.metadata.get("general.architecture").and_then(TypedValue::as_str) == Some(ARCH)
    }

    /// The draft of `file` for `target`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a draft of another variant than DSpark with per-layer context mixes and the
    /// recurrent head or DFlash2 with a shared `fc`, one with parts those drafts do not have, or one that does not
    /// fit the target (its width, its vocabulary, the layers it reads); [`Error::MissingTensor`] and
    /// [`Error::Malformed`] for a file that lacks a tensor or has one of another shape.
    pub fn from_canonical(file: &CanonicalFile, target: &Model) -> Result<Dflash> {
        let path = file.provenance.source_path.clone();
        let refuse = |detail: String| Error::Unsupported { path: path.clone(), detail };
        let get = |key: &str| file.metadata.get(&format!("{ARCH}.{key}"));
        let uint = |key: &str| -> Result<usize> {
            get(key)
                .and_then(TypedValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| refuse(format!("the draft has no {ARCH}.{key}")))
        };
        let has = |name: &str| file.tensor(name).is_some();
        let flag = |key: &str, default: bool| get(key).and_then(TypedValue::as_bool).unwrap_or(default);
        let float = |key: &str| get(key).and_then(TypedValue::as_f64).map(|v| v as f32);
        // The variant, by its tensors and keys as llama.cpp tells them: a Markov head (`markov_w1`) is DSpark, a
        // selector (`selector_hidden`) DFlash2.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash.cpp llama_model_dflash::load_arch_hparams
        let dspark = has("markov_w1.weight");
        if !dspark && !has("selector_hidden.weight") {
            return Err(refuse(
                "a DFlash draft without a Markov head or a selector: tenslib drafts with DSpark and \
                               DFlash2 files only"
                    .into(),
            ));
        }
        if get("hyper_connection.count").is_some() || get("attention.kv_lora_rank").is_some() {
            return Err(refuse(
                "a DFlash draft on the DeepSeek-V4 or Mistral Large 4 backbone, which is not read".into(),
            ));
        }
        // What neither variant read here has: their own embeddings or output, a reduced vocabulary, causal blocks,
        // attention sinks, other activations and scales, and the optional norms and scales of the base graph.
        let other = has("d2t")
            || has("token_embd.weight")
            || has("output.weight")
            || has("blk.0.attn_sinks.weight")
            || has("blk.0.attn_post_norm.weight")
            || has("blk.0.ffn_post_norm.weight")
            || has("blk.0.layer_output_scale.weight")
            || has("blk.0.rope_freqs.weight")
            || flag("attention.causal", false)
            || float("embedding_scale").is_some_and(|v| v != 0.0)
            || float("attention.scale").is_some_and(|v| v != 0.0)
            || float("attention.value_scale").is_some_and(|v| v != 0.0)
            || get("hidden_act").and_then(TypedValue::as_str).is_some_and(|a| a != "silu");
        let fits = if dspark {
            !has("fc.weight")
                && has("blk.0.ctx_mix.weight")
                && has("mask_embd.weight")
                && has("joint_proj.weight")
                && flag("has_markov_context", false)
                && !flag("sample_from_anchor", true)
                && !flag("has_confidence_head", false)
        } else {
            has("fc.weight") && !has("blk.0.ctx_mix.weight") && !has("token_embd_norm.weight")
        };
        if other || !fits {
            return Err(refuse(if dspark {
                "a DSpark draft of another kind than Inkling-2's (per-layer context mixes, mask embeddings, the \
                 recurrent head with a context state, the target's embeddings and output)"
                    .into()
            } else {
                "a DFlash2 draft of another kind than Muse Glimmer's (a shared fc, the mask token's embedding, the \
                 target's embeddings and output)"
                    .into()
            }));
        }
        let t = &target.config;
        let embd = uint("embedding_length")?;
        let (n_head, n_head_kv) = (uint("attention.head_count")?, uint("attention.head_count_kv")?);
        let d = uint("attention.key_length")?;
        let n_layer = uint("block_count")?;
        let n_ff = uint("feed_forward_length")?;
        let block_size = uint("block_size")?;
        let n_vocab = match file.metadata.get("tokenizer.ggml.tokens") {
            Some(TypedValue::Array(a)) => a.len(),
            _ => return Err(refuse("the draft has no vocabulary".into())),
        };
        if embd != t.n_embd || n_vocab != t.n_vocab {
            return Err(refuse(format!(
                "the draft's width and vocabulary are {embd} and {n_vocab}, the target's {} and {}",
                t.n_embd, t.n_vocab
            )));
        }
        if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) || uint("attention.value_length")? != d || block_size < 2
        {
            return Err(refuse("the draft's heads or block size are not ones the graph takes".into()));
        }
        // The draft names the target's layers whose hidden states it reads (`dflash.target_layers`); the target's
        // layer count, last, means its final normed output where the target's pass gives it.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::load_arch_hparams
        let target_layers: Vec<usize> = match get("target_layers") {
            Some(TypedValue::Array(ArrayValue::I32(ids))) => ids.iter().map(|&i| i as usize).collect(),
            Some(TypedValue::Array(ArrayValue::U32(ids))) => ids.iter().map(|&i| i as usize).collect(),
            _ => return Err(refuse(format!("the draft has no {ARCH}.target_layers"))),
        };
        let visits = target
            .feature_layers()
            .ok_or_else(|| refuse(format!("a {} model gives a drafter no hidden states", t.arch.name())))?;
        let last_ok = target.final_feature();
        let within = target_layers
            .iter()
            .enumerate()
            .all(|(i, &l)| l < visits || (last_ok && l == visits && i + 1 == target_layers.len()));
        if target_layers.is_empty() || !within {
            return Err(refuse(format!("the draft reads the target's layers {target_layers:?}, of {visits}")));
        }
        let swa: Vec<bool> = match get("attention.sliding_window_pattern") {
            Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() >= n_layer => flags[..n_layer].to_vec(),
            _ => vec![false; n_layer],
        };
        let window = get("attention.sliding_window").and_then(TypedValue::as_u64).unwrap_or(0) as usize;
        if swa.iter().any(|&s| s) && window == 0 {
            return Err(refuse("the draft has window layers and no window".into()));
        }
        // DFlash2's convolutions.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash2.cpp llama_model_dflash::load_tensors_dflash2
        let (conv_kernel, conv_group) = if dspark {
            (0, 0)
        } else {
            let (kernel, group) = (uint("conv_kernel_size")?, uint("conv_group_size")?);
            if kernel == 0 || group == 0 || !embd.is_multiple_of(group) {
                return Err(refuse("the draft's convolutions do not fit its width".into()));
            }
            (kernel, group)
        };
        let matrix = |name: &str, rows: usize, cols: usize| -> Result<Matrix> {
            let tensor =
                file.tensor(name).ok_or_else(|| Error::MissingTensor { path: path.clone(), name: name.to_string() })?;
            let w = Matrix::new(tensor.clone());
            if (w.rows(), w.cols()) != (rows, cols) {
                return Err(Error::Malformed {
                    path: path.clone(),
                    format: "gguf",
                    detail: format!("{name} is {} x {}, not {rows} x {cols}", w.rows(), w.cols()),
                });
            }
            Ok(w)
        };
        let linear = |name: &str, rows: usize, cols: usize| -> Result<Linear> {
            Ok(Linear { w: matrix(name, rows, cols)?, bias: None, scale: None })
        };
        let vector = |name: &str, len: usize| -> Result<Vec<f32>> {
            let tensor =
                file.tensor(name).ok_or_else(|| Error::MissingTensor { path: path.clone(), name: name.to_string() })?;
            let values = Matrix::new(tensor.clone()).to_vec()?;
            if values.len() != len {
                return Err(Error::Malformed {
                    path: path.clone(),
                    format: "gguf",
                    detail: format!("{name} has {} values, not {len}", values.len()),
                });
            }
            Ok(values)
        };
        let n_target = target_layers.len();
        let layers = (0..n_layer)
            .map(|il| {
                let name = |part: &str| format!("blk.{il}.{part}.weight");
                let context = if dspark {
                    Some(LayerContext {
                        mix: vector(&name("ctx_mix"), n_target)?,
                        norm: vector(&name("ctx_norm"), embd)?,
                        k: linear(&name("attn_k_ctx"), n_head_kv * d, embd)?,
                        v: linear(&name("attn_v_ctx"), n_head_kv * d, embd)?,
                        k_norm: vector(&name("attn_k_ctx_norm"), d)?,
                    })
                } else {
                    None
                };
                let conv = if dspark {
                    None
                } else {
                    let projected = 2 * conv_kernel * (embd / conv_group);
                    Some(Conv {
                        attn_base: vector(&format!("blk.{il}.attn_conv_base"), 2 * conv_kernel * embd)?,
                        attn_proj: linear(&name("attn_conv_proj"), projected, embd)?,
                        ffn_base: vector(&format!("blk.{il}.ffn_conv_base"), 2 * conv_kernel * embd)?,
                        ffn_proj: linear(&name("ffn_conv_proj"), projected, embd)?,
                    })
                };
                Ok(Layer {
                    attn_norm: vector(&name("attn_norm"), embd)?,
                    q: linear(&name("attn_q"), n_head * d, embd)?,
                    k: linear(&name("attn_k"), n_head_kv * d, embd)?,
                    v: linear(&name("attn_v"), n_head_kv * d, embd)?,
                    o: linear(&name("attn_output"), embd, n_head * d)?,
                    q_norm: vector(&name("attn_q_norm"), d)?,
                    k_norm: vector(&name("attn_k_norm"), d)?,
                    ffn_norm: vector(&name("ffn_norm"), embd)?,
                    gate: linear(&name("ffn_gate"), n_ff, embd)?,
                    up: linear(&name("ffn_up"), n_ff, embd)?,
                    down: linear(&name("ffn_down"), embd, n_ff)?,
                    context,
                    conv,
                    swa: swa[il],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (rows, fc, head) = if dspark {
            let w1 = {
                let tensor = file
                    .tensor("markov_w1.weight")
                    .ok_or_else(|| Error::MissingTensor { path: path.clone(), name: "markov_w1.weight".into() })?;
                Matrix::new(tensor.clone())
            };
            let rank = w1.cols();
            if w1.rows() != n_vocab {
                return Err(refuse(format!("markov_w1 has {} rows, the vocabulary {n_vocab} tokens", w1.rows())));
            }
            let mut w2 = linear("markov_w2.weight", n_vocab, rank)?;
            w2.bias = has("markov_w2.bias").then(|| vector("markov_w2.bias", n_vocab)).transpose()?;
            // "joint = joint_proj([state, markov_w1[prev], hidden_i, f_rnn]) + bias split in three".
            let mut joint_proj = linear("joint_proj.weight", 3 * rank, 2 * rank + 2 * embd)?;
            joint_proj.bias = Some(vector("joint_proj.bias", 3 * rank)?);
            let rows = BlockRows::Mask {
                token_embd_norm: vector("token_embd_norm.weight", embd)?,
                mask_embd: vector("mask_embd.weight", (block_size - 1) * embd)?,
            };
            let head = Head::Markov(Box::new(Markov {
                w1,
                w2,
                joint_proj,
                ctx_mix: vector("markov_ctx_mix.weight", n_target)?,
                ctx_norm: vector("markov_ctx_norm.weight", embd)?,
                rank,
                softcap: float("final_logit_softcapping").unwrap_or(0.0),
            }));
            (rows, None, head)
        } else {
            // DFlash2's selector and the mask token its rows after the anchor are.
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash2.cpp llama_model_dflash::load_tensors_dflash2
            // UPSTREAM llama.cpp a9d9b7e28652 common/speculative.cpp common_speculative_impl_draft_dflash: mask_token_id
            let mask = file
                .metadata
                .get("tokenizer.ggml.mask_token_id")
                .and_then(TypedValue::as_u64)
                .filter(|&m| (m as usize) < n_vocab)
                .ok_or_else(|| refuse("the draft has no mask token (tokenizer.ggml.mask_token_id)".into()))?;
            let rank = uint("selector_rank")?;
            let top_k = uint("selector_top_k")?;
            if rank == 0 || top_k == 0 || top_k > n_vocab {
                return Err(refuse("the draft's selector has no rank or candidates".into()));
            }
            let selector = Selector {
                predecessor: matrix("selector_predecessor.weight", n_vocab, rank)?,
                successor: matrix("selector_successor.weight", n_vocab, rank)?,
                hidden: linear("selector_hidden.weight", rank, embd)?,
                top_k,
                logit_scale: float("logit_scale").unwrap_or(0.0),
                softcap: float("final_logit_softcapping").unwrap_or(0.0),
                softcap_after: flag("selector_softcap_after_correction", false),
            };
            let fc = (linear("fc.weight", embd, n_target * embd)?, vector("enc.output_norm.weight", embd)?);
            (BlockRows::Tokens { mask: mask as u32 }, Some(fc), Head::Selector(Box::new(selector)))
        };
        let rope = kernels::RopeParams {
            freq_base: float("rope.freq_base").unwrap_or(10000.0),
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: uint("context_length")?,
        };
        Ok(Dflash {
            layers,
            output_norm: vector("output_norm.weight", embd)?,
            rows,
            fc,
            head,
            target_layers,
            embd,
            n_head,
            n_head_kv,
            d,
            eps: float("attention.layer_norm_rms_epsilon")
                .ok_or_else(|| refuse("the draft has no norm epsilon".into()))?,
            block_size,
            window,
            uniform_window: dspark,
            rope,
            n_rot: get("rope.dimension_count").and_then(TypedValue::as_u64).map_or(d, |v| v as usize),
            n_vocab,
            conv_kernel,
            conv_group,
        })
    }

    /// Whether this is a DSpark draft (a Markov head) rather than DFlash2 (a selector).
    pub fn is_dspark(&self) -> bool {
        matches!(self.head, Head::Markov(_))
    }

    /// The target's layer visits whose input the draft reads (`KvCache::keep_features`).
    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    /// The most tokens a draft proposes: one fewer than the block holds, since the block's first row is the anchor
    /// (the last accepted token), not a proposal.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_dspark: n_draft_max is
    // block_size - 1 when sample_from_anchor is false, as in Inkling-2's draft.
    pub fn max_tokens(&self) -> usize {
        self.block_size - 1
    }

    /// The draft's weight matrices, for placing them where the target's are and setting their precision. The rows
    /// read one at a time (`markov_w1`, the selector's per-token rows) stay where they are.
    pub fn matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut all: Vec<&mut Matrix> = Vec::new();
        for l in &mut self.layers {
            for linear in [&mut l.q, &mut l.k, &mut l.v, &mut l.o, &mut l.gate, &mut l.up, &mut l.down] {
                all.push(&mut linear.w);
            }
            if let Some(c) = &mut l.context {
                all.push(&mut c.k.w);
                all.push(&mut c.v.w);
            }
            if let Some(c) = &mut l.conv {
                all.push(&mut c.attn_proj.w);
                all.push(&mut c.ffn_proj.w);
            }
        }
        if let Some((fc, _)) = &mut self.fc {
            all.push(&mut fc.w);
        }
        match &mut self.head {
            Head::Markov(m) => {
                all.push(&mut m.w2.w);
                all.push(&mut m.joint_proj.w);
            }
            Head::Selector(s) => all.push(&mut s.hidden.w),
        }
        all
    }

    /// Takes the draft's matrices off the GPU: their products are computed on the CPU from then on.
    pub fn leave_gpu(&mut self) {
        #[cfg(gpu)]
        self.matrices_mut().into_iter().for_each(Matrix::leave_gpu);
    }

    /// An empty cache for this draft.
    pub fn new_cache(&self) -> DflashCache {
        let n = self.layers.len();
        DflashCache { positions: Vec::new(), k: vec![Vec::new(); n], v: vec![Vec::new(); n], f_rnn: VecDeque::new() }
    }

    /// `sum_i mix[i] * target_i` for each of `n` rows of features, then the RMS norm with `norm`.
    ///
    /// The sum of the four products is added in double precision and rounded to float32 once.
    // The same as ggml_vec_dot_f32's remainder loop.
    fn mixed(&self, features: &[f32], n: usize, mix: &[f32], norm: &[f32]) -> Vec<f32> {
        let (embd, taps) = (self.embd, mix.len());
        let mut out = vec![0.0f32; n * embd];
        for row in 0..n {
            let f = &features[row * taps * embd..(row + 1) * taps * embd];
            for e in 0..embd {
                let sum: f64 = (0..taps).map(|i| f64::from(mix[i]) * f64::from(f[i * embd + e])).sum();
                out[row * embd + e] = sum as f32;
            }
        }
        kernels::rms_norm(&mut out, embd, self.eps, norm);
        out
    }

    /// Writes the cache for the positions the target computed: `features` holds, for each of `positions`, the
    /// target's features in the order of [`Dflash::target_layers`] (`KvCache::take_features`).
    ///
    /// DFlash2: the features of each position, joined, go through `fc` and the RMS norm with `enc.output_norm`; each
    /// layer writes K (its `attn_k` of that, normed per head with `attn_k_norm`, then rotated) and V (its `attn_v`)
    /// into its cache. DSpark has no shared `fc`: each layer mixes the target's features itself (a weighted sum with
    /// its `ctx_mix`, then the RMS norm with `ctx_norm`) and writes K (normed with `attn_k_ctx_norm`, then rotated)
    /// and V of the mix; the Markov head's context state, `f_rnn`, is made the same way with `markov_ctx_mix` and
    /// `markov_ctx_norm`, and the last `block_size + 1` positions' states are kept.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when the features are not those of the positions, or a position is not after the
    /// cache's last; the errors of the products.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash.cpp llama_model_dflash::graph_base::build_inject
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::graph_base::build_inject_ctx_mix
    pub fn inject(&self, cache: &mut DflashCache, positions: &[usize], features: &[f32]) -> Result<()> {
        let (n, embd, taps) = (positions.len(), self.embd, self.target_layers.len());
        let ordered = positions.windows(2).all(|w| w[0] < w[1])
            && cache.positions.last().is_none_or(|&last| positions.first().is_none_or(|&p| p > last));
        if features.len() != n * taps * embd || !ordered {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!(
                    "{} feature values for {n} positions of a DFlash draft, or positions out of order",
                    features.len()
                ),
            });
        }
        if n == 0 {
            return Ok(());
        }
        if let Head::Markov(m) = &self.head {
            let f_rnn = self.mixed(features, n, &m.ctx_mix, &m.ctx_norm);
            for (row, &p) in positions.iter().enumerate() {
                cache.f_rnn.push_back((p, f_rnn[row * embd..(row + 1) * embd].to_vec()));
            }
            while cache.f_rnn.len() > self.block_size + 1 {
                cache.f_rnn.pop_front();
            }
        }
        let shared = match &self.fc {
            Some((fc, norm)) => {
                let mut g = fc.apply(features, n)?;
                kernels::rms_norm(&mut g, embd, self.eps, norm);
                Some(g)
            }
            None => None,
        };
        for (il, l) in self.layers.iter().enumerate() {
            let (mut k, mut v, k_norm) = match (&l.context, &shared) {
                (Some(c), _) => {
                    let cur = self.mixed(features, n, &c.mix, &c.norm);
                    (c.k.apply(&cur, n)?, c.v.apply(&cur, n)?, &c.k_norm)
                }
                (None, Some(g)) => (l.k.apply(g, n)?, l.v.apply(g, n)?, &l.k_norm),
                (None, None) => unreachable!("a layer of a draft with neither context"),
            };
            kernels::rms_norm(&mut k, self.d, self.eps, k_norm);
            kernels::rope(&mut k, positions, self.n_head_kv, self.d, self.n_rot, true, &self.rope, None);
            through_f16(&mut k);
            through_f16(&mut v);
            cache.k[il].extend_from_slice(&k);
            cache.v[il].extend_from_slice(&v);
        }
        cache.positions.extend_from_slice(positions);
        Ok(())
    }

    /// Proposes up to `count` tokens to follow `anchor`, the token at position `pos0` (the last one accepted, which
    /// the target has not computed yet): none where the cache does not reach the position before it (or, DSpark,
    /// lacks the context state of that position).
    ///
    /// The block's rows start at `pos0`. DSpark: the anchor's row is its token embedding normed with
    /// `token_embd_norm`, and the k-th row after it is mask embedding k - 1. DFlash2: the token embeddings of the
    /// anchor and of the mask token after it. After the block pass (`block`) the target's output gives each row
    /// after the anchor its logits, and the head walks those rows in order (`markov_walk`, `selector_walk`).
    ///
    /// # Errors
    ///
    /// The errors of the products.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dspark.cpp llama_model_dflash::build_dspark_inp_block
    // UPSTREAM llama.cpp a9d9b7e28652 common/speculative.cpp common_speculative_impl_draft_dflash2::draft
    pub fn draft(
        &self,
        cache: &DflashCache,
        target: &Model,
        anchor: u32,
        pos0: usize,
        count: usize,
    ) -> Result<Vec<u32>> {
        let count = count.min(self.max_tokens());
        if count == 0 || cache.positions.last().is_none_or(|&last| last + 1 != pos0) {
            return Ok(Vec::new());
        }
        // DSpark: no draft is made without the context state of the token before the block.
        // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_dspark
        let f_rnn = match &self.head {
            Head::Markov(_) => match cache.f_rnn.iter().find(|(q, _)| *q + 1 == pos0) {
                Some((_, f)) => Some(f),
                None => return Ok(Vec::new()),
            },
            Head::Selector(_) => None,
        };
        let (embd, n) = (self.embd, count + 1);
        // The block's rows.
        let x = match &self.rows {
            BlockRows::Mask { token_embd_norm, mask_embd } => {
                let mut x = kernels::rows(&target.token_embd, &[anchor])?;
                kernels::rms_norm(&mut x, embd, self.eps, token_embd_norm);
                x.extend_from_slice(&mask_embd[..count * embd]);
                x
            }
            BlockRows::Tokens { mask } => {
                let ids: Vec<u32> = std::iter::once(anchor).chain(std::iter::repeat_n(*mask, count)).collect();
                kernels::rows(&target.token_embd, &ids)?
            }
        };
        let started = std::time::Instant::now();
        let hidden = self.block(cache, x, pos0, n)?;
        let block_ms = started.elapsed().as_secs_f64() * 1e3;
        // The target's output on the draft rows: llama.cpp takes the target's output.weight as it stands (get_lm_head),
        // cut to the vocabulary.
        let base = kernels::linear_rows(&hidden[embd..], count, &target.output.w, 0, self.n_vocab, None, None)?;
        let base_ms = started.elapsed().as_secs_f64() * 1e3 - block_ms;
        let drafted = match (&self.head, f_rnn) {
            (Head::Markov(m), Some(f_rnn)) => self.markov_walk(m, &hidden, base, f_rnn, anchor, count)?,
            (Head::Selector(s), _) => self.selector_walk(s, &hidden, base, anchor, count)?,
            (Head::Markov(_), None) => return Ok(Vec::new()),
        };
        log::debug!(
            "a DFlash block of {n} rows over {} positions: the layers {block_ms:.1} ms, the output {base_ms:.1} ms, the \
             head {:.1} ms",
            cache.positions.len(),
            started.elapsed().as_secs_f64() * 1e3 - block_ms - base_ms
        );
        Ok(drafted)
    }

    /// DSpark's walk: the Markov head's state starts at zeros and `prev` at the anchor. At each row, `joint_proj` of
    /// [state, `markov_w1`'s row of `prev`, the row's hidden state, `f_rnn`] is split in three parts a, b and c: with
    /// gate = sigmoid(a) and cand = tanh(b), the state becomes cand + gate * (state - cand); `markov_w2` of tanh(c)
    /// is a bias added to the row's logits, and the most likely token of the sum is the proposal and the next `prev`.
    ///
    /// Only each position's most likely token is read here. The sum is soft-capped first when the draft file gives a
    /// cap: the cap cannot change which token is largest, except where it rounds two large values to the same
    /// float, and then the first of them is taken.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dspark.cpp build_dspark_markov_head
    fn markov_walk(
        &self,
        m: &Markov,
        hidden: &[f32],
        base: Vec<f32>,
        f_rnn: &[f32],
        anchor: u32,
        count: usize,
    ) -> Result<Vec<u32>> {
        let (embd, rank) = (self.embd, m.rank);
        let mut state = vec![0.0f32; rank];
        let mut prev = anchor;
        let mut drafted = Vec::with_capacity(count);
        for i in 0..count {
            let mut joint = state.clone();
            m.w1.append_row(prev as usize, &mut joint)?;
            joint.extend_from_slice(&hidden[(i + 1) * embd..(i + 2) * embd]);
            joint.extend_from_slice(f_rnn);
            let j = m.joint_proj.apply(&joint, 1)?;
            for r in 0..rank {
                let gate = kernels::math::sigmoid(j[r]);
                let cand = kernels::math::tanh(j[rank + r]);
                state[r] = cand + gate * (state[r] - cand);
            }
            let mv: Vec<f32> = j[2 * rank..].iter().map(|&v| kernels::math::tanh(v)).collect();
            let bias = m.w2.apply(&mv, 1)?;
            let row = &base[i * self.n_vocab..(i + 1) * self.n_vocab];
            // The first of equal values, as ggml's argmax. The cap as ggml computes it: scaled by 1 / c, tanh, scaled
            // by c.
            let cap = m.softcap;
            let mut best = (0usize, f32::NEG_INFINITY);
            for (t, (&b, &a)) in row.iter().zip(&bias).enumerate() {
                let mut v = b + a;
                if cap > 0.0 {
                    v = kernels::math::tanh(v * (1.0 / cap)) * cap;
                }
                if v > best.1 {
                    best = (t, v);
                }
            }
            prev = best.0 as u32;
            drafted.push(prev);
        }
        Ok(drafted)
    }

    /// DFlash2's walk over the selector's lattice, greedy.
    ///
    /// Each row's logits (times `logit_scale`, soft-capped, where the file gives them) give its `top_k` candidates,
    /// the most likely first, and their logits are their unary scores; the row's gate is `selector_hidden` of its
    /// final hidden row. The step from a predecessor token p to candidate c scores
    /// `selector_successor[c] . (selector_predecessor[p] * gate) + unary[c]` (soft-capped here instead where
    /// `selector_softcap_after_correction` says so). The walk starts at the anchor and takes, at each row, the
    /// candidate with the highest score after the token it took at the row before: the first of equal scores, as
    /// std::max_element does.
    ///
    /// llama.cpp scores every predecessor of a row in one product and reads the row of the one taken; only that row
    /// is computed here, with the same values. Its least probability to go on (`p_min`) is 0 by default, so the
    /// walk takes every row of the block.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash2.cpp build_dflash2_selector
    // UPSTREAM llama.cpp a9d9b7e28652 common/speculative.cpp common_speculative_impl_draft_dflash2::draft
    fn selector_walk(
        &self,
        s: &Selector,
        hidden: &[f32],
        mut base: Vec<f32>,
        anchor: u32,
        count: usize,
    ) -> Result<Vec<u32>> {
        let (embd, n_vocab) = (self.embd, self.n_vocab);
        // The transforms of the target's output that the selector reads (build_logits).
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash.cpp llama_model_dflash::graph_base::build_logits
        if s.logit_scale != 0.0 {
            base.iter_mut().for_each(|v| *v *= s.logit_scale);
        }
        let cap = |v: f32| kernels::math::tanh(v * (1.0 / s.softcap)) * s.softcap;
        if s.softcap > 0.0 && !s.softcap_after {
            base.iter_mut().for_each(|v| *v = cap(*v));
        }
        let gates = s.hidden.apply(&hidden[embd..], count)?;
        let rank = gates.len() / count;
        let mut prev = anchor;
        let mut drafted = Vec::with_capacity(count);
        let (mut predecessor, mut successor) = (Vec::with_capacity(rank), Vec::with_capacity(rank));
        for i in 0..count {
            let row = &base[i * n_vocab..(i + 1) * n_vocab];
            // The candidates, the most likely first (the lower id first among equal logits).
            let mut order: Vec<u32> = (0..n_vocab as u32).collect();
            let k = s.top_k.min(n_vocab);
            order.select_nth_unstable_by(k - 1, |&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            let mut candidates = order[..k].to_vec();
            candidates.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
            // The predecessor's row times this row's gate.
            predecessor.clear();
            s.predecessor.append_row(prev as usize, &mut predecessor)?;
            let gate = &gates[i * rank..(i + 1) * rank];
            let cond: Vec<f32> = predecessor.iter().zip(gate).map(|(p, g)| p * g).collect();
            let mut best = (0usize, f32::NEG_INFINITY);
            for (c, &token) in candidates.iter().enumerate() {
                successor.clear();
                s.successor.append_row(token as usize, &mut successor)?;
                let mut score = kernels::dot(&successor, &cond) + row[token as usize];
                if s.softcap > 0.0 && s.softcap_after {
                    score = cap(score);
                }
                if score > best.1 {
                    best = (c, score);
                }
            }
            prev = candidates[best.0];
            drafted.push(prev);
        }
        Ok(drafted)
    }

    /// The block pass: the rows `x` (`n` of them) at positions `pos0 ..`, to the final norm's output of each.
    ///
    /// Each layer: the RMS norm with `attn_norm`; q, k and v, each head RMS-normed (`q_norm`, `k_norm`) and q and k
    /// rotated; attention over the injected context and the whole block (not causal: the files read here do not ask
    /// for it), then `wo`, added to the rows; a SwiGLU feed-forward on the rows normed with `ffn_norm`, added too.
    /// DFlash2 puts a convolution (`conv`) before q, k and v (on the normed rows) and after `wo`, and before and after
    /// the feed-forward. After the last layer, the RMS norm with `output_norm`.
    ///
    /// A window layer sees the cached positions within the window of each query's position (DFlash2), or of the
    /// anchor's for every row of the block (DSpark, whose rows share the mask row of the first), and the block. The
    /// block's own keys and values are rounded to F16 as the context's are in the cache.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash.cpp llama_model_dflash::graph_base::build_layers
    fn block(&self, cache: &DflashCache, mut h: Vec<f32>, pos0: usize, n: usize) -> Result<Vec<f32>> {
        let (embd, d, hq, hk) = (self.embd, self.d, self.n_head, self.n_head_kv);
        let positions: Vec<usize> = (pos0..pos0 + n).collect();
        let scale = 1.0 / (d as f32).sqrt();
        for (il, l) in self.layers.iter().enumerate() {
            let mut a = h.clone();
            kernels::rms_norm(&mut a, embd, self.eps, &l.attn_norm);
            let attn_dynamic = match &l.conv {
                Some(c) => {
                    let dynamic = c.attn_proj.apply(&a, n)?;
                    a = self.conv(&a, &dynamic, &c.attn_base, 0, n);
                    Some(dynamic)
                }
                None => None,
            };
            let mut q = l.q.apply(&a, n)?;
            let mut k = l.k.apply(&a, n)?;
            let mut v = l.v.apply(&a, n)?;
            kernels::rms_norm(&mut q, d, self.eps, &l.q_norm);
            kernels::rms_norm(&mut k, d, self.eps, &l.k_norm);
            kernels::rope(&mut q, &positions, hq, d, self.n_rot, true, &self.rope, None);
            kernels::rope(&mut k, &positions, hk, d, self.n_rot, true, &self.rope, None);
            through_f16(&mut k);
            through_f16(&mut v);
            // The cached positions each row sees: all, or those with `query - p < window`, the query being the row's
            // own position or the anchor's.
            let first_seen = |row: usize| {
                if !l.swa {
                    return 0;
                }
                let query = if self.uniform_window { pos0 } else { pos0 + row };
                cache.positions.partition_point(|&p| p + self.window <= query)
            };
            let (ck, cv) = (&cache.k[il], &cache.v[il]);
            let cached = cache.positions.len();
            let mut out = vec![0.0f32; n * hq * d];
            kernels::pool::global().for_each_chunk_mut(&mut out, d, |index, o| {
                let (row, head) = (index / hq, index % hq);
                let g = head / (hq / hk);
                let first = first_seen(row);
                let query = &q[(row * hq + head) * d..(row * hq + head + 1) * d];
                let mut scores = Vec::with_capacity(cached - first + n);
                for j in first..cached {
                    scores.push(kernels::dot(query, &ck[(j * hk + g) * d..(j * hk + g + 1) * d]) * scale);
                }
                for j in 0..n {
                    scores.push(kernels::dot(query, &k[(j * hk + g) * d..(j * hk + g + 1) * d]) * scale);
                }
                kernels::softmax(&mut scores);
                let seen = cached - first;
                for (j, &w) in scores.iter().enumerate() {
                    let value = if j < seen {
                        &cv[((first + j) * hk + g) * d..((first + j) * hk + g + 1) * d]
                    } else {
                        &v[((j - seen) * hk + g) * d..((j - seen) * hk + g + 1) * d]
                    };
                    for (o, &x) in o.iter_mut().zip(value) {
                        *o += w * x;
                    }
                }
            });
            let mut attended = l.o.apply(&out, n)?;
            if let (Some(c), Some(dynamic)) = (&l.conv, &attn_dynamic) {
                attended = self.conv(&attended, dynamic, &c.attn_base, 1, n);
            }
            h.iter_mut().zip(&attended).for_each(|(h, a)| *h += a);
            let mut f = h.clone();
            kernels::rms_norm(&mut f, embd, self.eps, &l.ffn_norm);
            let ffn_dynamic = match &l.conv {
                Some(c) => {
                    let dynamic = c.ffn_proj.apply(&f, n)?;
                    f = self.conv(&f, &dynamic, &c.ffn_base, 0, n);
                    Some(dynamic)
                }
                None => None,
            };
            let mut gate = l.gate.apply(&f, n)?;
            let up = l.up.apply(&f, n)?;
            kernels::swiglu(&mut gate, &up);
            let mut down = l.down.apply(&gate, n)?;
            if let (Some(c), Some(dynamic)) = (&l.conv, &ffn_dynamic) {
                down = self.conv(&down, dynamic, &c.ffn_base, 1, n);
            }
            h.iter_mut().zip(&down).for_each(|(h, f)| *h += f);
        }
        kernels::rms_norm(&mut h, embd, self.eps, &self.output_norm);
        Ok(h)
    }

    /// DFlash2's grouped dynamic convolution of the block's rows `x` (`n` rows), on `side` 0 (before) or 1 (after).
    ///
    /// Each row t's `dynamic` (its projection, `2 * kernel` coefficients per group of `conv_group` channels: group
    /// fastest, then tap, then side) gives tap j's weight of channel c: the coefficient of c's group plus `base`'s
    /// value of c at tap j and the side (channel fastest, then tap, then side). out[t] = sum over taps j < min(kernel,
    /// n) of weight[t][j] * x[t - j], x before the block's first row being zeros; the terms are added in the order of
    /// the taps.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/dflash2.cpp llama_model_dflash::build_dflash2_conv
    fn conv(&self, x: &[f32], dynamic: &[f32], base: &[f32], side: usize, n: usize) -> Vec<f32> {
        let (embd, kernel, group) = (self.embd, self.conv_kernel, self.conv_group);
        let groups = embd / group;
        let per_row = 2 * kernel * groups;
        let mut out = vec![0.0f32; n * embd];
        for t in 0..n {
            for c in 0..embd {
                let mut sum = 0.0f32;
                for j in 0..kernel.min(n) {
                    let weight = dynamic[t * per_row + (side * kernel + j) * groups + c / group]
                        + base[c + embd * (j + kernel * side)];
                    let value = if t >= j { x[(t - j) * embd + c] } else { 0.0 };
                    sum = if j == 0 { weight * value } else { sum + weight * value };
                }
                out[t * embd + c] = sum;
            }
        }
        out
    }
}
