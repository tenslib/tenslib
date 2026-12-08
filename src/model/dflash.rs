//! # A DSpark drafter
//!
//! A DSpark draft model (a GGUF file of the architecture `dflash` with a Markov head; Inkling-2-Mini's is published
//! beside it) proposes several tokens at a time for its target model to check. It keeps a cache of its own, written
//! from the target's hidden states of every position the target has computed, and drafts a block in one pass: the
//! last accepted token and a row of mask embeddings, which attend to that cache and to one another, then a head
//! that walks the block position by position.
//!
//! ```text
//!   target pass ---- features of each position ----> inject: K and V of each draft layer, and f_rnn
//!                                                              |
//!   last token, mask, mask, ... ---> block pass (3 layers) ---+---> head ---> proposals
//!                                    attends to the cache and the block
//! ```
//!
//! Each step is described where it is done. What is read here is the variant Inkling-2-Mini's draft is: per-layer
//! context mixes (no `fc`), mask embeddings, the recurrent Markov head with a context state, no confidence head, the
//! target's own token embeddings and output. Files of the other variants (base DFlash, DFlash2, LiliCorr, the
//! DeepSeek-V4 and Mistral Large 4 backbones) are refused.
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

/// A DSpark draft model paired with its target.
#[derive(Debug, Clone)]
pub struct Dspark {
    layers: Vec<Layer>,
    /// `output_norm`: the final norm of the block pass.
    output_norm: Vec<f32>,
    /// `token_embd_norm`: the norm of the anchor's embedding.
    token_embd_norm: Vec<f32>,
    /// `mask_embd`: the rows of the block after the anchor, `block_size - 1` of `n_embd` values.
    mask_embd: Vec<f32>,
    /// `markov_w1`: a row of `rank` values per token.
    markov_w1: Matrix,
    /// `markov_w2` and its bias: the head's bias on the logits, from `rank` values.
    markov_w2: Linear,
    /// `joint_proj` and its bias: the recurrent head, `3 * rank` values from `2 * rank + 2 * n_embd`.
    joint_proj: Linear,
    /// `markov_ctx_mix` and `markov_ctx_norm`: the head's own mix of the target features (f_rnn).
    markov_ctx_mix: Vec<f32>,
    markov_ctx_norm: Vec<f32>,
    /// `dflash.target_layers`: the target's layer visits whose input is read, in the order of the mixes.
    target_layers: Vec<usize>,
    /// The width, the target's too.
    embd: usize,
    n_head: usize,
    n_head_kv: usize,
    /// Values per head.
    d: usize,
    /// `markov_w1`'s width.
    rank: usize,
    eps: f32,
    /// `dflash.block_size`: the most rows of a block, the anchor included.
    block_size: usize,
    /// The window of the sliding-window layers.
    window: usize,
    rope: kernels::RopeParams,
    n_rot: usize,
    /// The vocabulary, the target's too.
    n_vocab: usize,
    /// The draft file's `final_logit_softcapping`: each position's logits plus the Markov bias are `tanh(v / c) * c`
    /// before the most likely is taken (0, the default, is no cap).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::load_arch_hparams
    softcap: f32,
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
    /// `ctx_mix`: this layer's weights of the target features.
    ctx_mix: Vec<f32>,
    ctx_norm: Vec<f32>,
    k_ctx: Linear,
    v_ctx: Linear,
    k_ctx_norm: Vec<f32>,
    /// Whether this layer sees the window only.
    swa: bool,
}

/// A draft's cache: what [`Dspark::inject`] wrote for each position the target computed.
#[derive(Debug, Clone, Default)]
pub struct DsparkCache {
    /// The positions written, ascending.
    positions: Vec<usize>,
    /// Per layer: the keys (rotated) and the values of each position, `n_head_kv * d` values each, rounded to F16
    /// as a cache of F16 entries holds them.
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// f_rnn of the latest positions: the position and its row.
    f_rnn: VecDeque<(usize, Vec<f32>)>,
}

impl DsparkCache {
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

impl Dspark {
    /// Whether `file` is a draft of the `dflash` architecture (any variant).
    pub fn is_dflash(file: &CanonicalFile) -> bool {
        file.metadata.get("general.architecture").and_then(TypedValue::as_str) == Some(ARCH)
    }

    /// The draft of `file` for `target`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a draft of another variant than DSpark with per-layer context mixes and the
    /// recurrent head, or one that does not fit the target (its width, its vocabulary, the layers it reads);
    /// [`Error::MissingTensor`] and [`Error::Malformed`] for a file that lacks a tensor or has one of another shape.
    pub fn from_canonical(file: &CanonicalFile, target: &Model) -> Result<Dspark> {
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
        // A DSpark draft is a `dflash` file with a Markov head (`markov_w1`). The other variants are told apart by
        // their tensors and keys as llama.cpp tells them.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::load_arch_hparams
        if !has("markov_w1.weight") {
            let which =
                if has("selector_hidden.weight") { "a DFlash2 draft" } else { "a DFlash draft without a Markov head" };
            return Err(refuse(format!("{which}: tenslib drafts with DSpark files only")));
        }
        if get("hyper_connection.count").is_some() || get("attention.kv_lora_rank").is_some() {
            return Err(refuse(
                "a DSpark draft on the DeepSeek-V4 or Mistral Large 4 backbone, which is not read".into(),
            ));
        }
        let flag = |key: &str, default: bool| get(key).and_then(TypedValue::as_bool).unwrap_or(default);
        if has("fc.weight")
            || !has("blk.0.ctx_mix.weight")
            || !has("mask_embd.weight")
            || !has("joint_proj.weight")
            || !flag("has_markov_context", false)
            || flag("sample_from_anchor", true)
            || flag("has_confidence_head", false)
            || has("d2t")
            || has("token_embd.weight")
            || has("output.weight")
            || has("blk.0.attn_sinks.weight")
            || flag("attention.causal", false)
        {
            return Err(refuse(
                "a DSpark draft of another kind than Inkling-2's (per-layer context mixes, mask embeddings, the \
                 recurrent head with a context state, the target's embeddings and output)"
                    .into(),
            ));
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
        // The draft names the target's layers whose hidden states it reads (`dflash.target_layers`).
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::load_arch_hparams
        let target_layers: Vec<usize> = match get("target_layers") {
            Some(TypedValue::Array(ArrayValue::I32(ids))) => ids.iter().map(|&i| i as usize).collect(),
            Some(TypedValue::Array(ArrayValue::U32(ids))) => ids.iter().map(|&i| i as usize).collect(),
            _ => return Err(refuse(format!("the draft has no {ARCH}.target_layers"))),
        };
        let visits = target
            .feature_layers()
            .ok_or_else(|| refuse(format!("a {} model gives a drafter no hidden states", t.arch.name())))?;
        let within =
            target_layers.iter().enumerate().all(|(i, &l)| l < visits || (l == visits && i + 1 == target_layers.len()));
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
                    ctx_mix: vector(&name("ctx_mix"), n_target)?,
                    ctx_norm: vector(&name("ctx_norm"), embd)?,
                    k_ctx: linear(&name("attn_k_ctx"), n_head_kv * d, embd)?,
                    v_ctx: linear(&name("attn_v_ctx"), n_head_kv * d, embd)?,
                    k_ctx_norm: vector(&name("attn_k_ctx_norm"), d)?,
                    swa: swa[il],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let markov_w1 = {
            let tensor = file
                .tensor("markov_w1.weight")
                .ok_or_else(|| Error::MissingTensor { path: path.clone(), name: "markov_w1.weight".into() })?;
            Matrix::new(tensor.clone())
        };
        let rank = markov_w1.cols();
        if markov_w1.rows() != n_vocab {
            return Err(refuse(format!("markov_w1 has {} rows, the vocabulary {n_vocab} tokens", markov_w1.rows())));
        }
        let mut markov_w2 = linear("markov_w2.weight", n_vocab, rank)?;
        markov_w2.bias = has("markov_w2.bias").then(|| vector("markov_w2.bias", n_vocab)).transpose()?;
        // "joint = joint_proj([state, markov_w1[prev], hidden_i, f_rnn]) + bias split in three".
        let mut joint_proj = linear("joint_proj.weight", 3 * rank, 2 * rank + 2 * embd)?;
        joint_proj.bias = Some(vector("joint_proj.bias", 3 * rank)?);
        let float = |key: &str| get(key).and_then(TypedValue::as_f64).map(|v| v as f32);
        let rope = kernels::RopeParams {
            freq_base: float("rope.freq_base").unwrap_or(10000.0),
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: uint("context_length")?,
        };
        Ok(Dspark {
            layers,
            output_norm: vector("output_norm.weight", embd)?,
            token_embd_norm: vector("token_embd_norm.weight", embd)?,
            mask_embd: vector("mask_embd.weight", (block_size - 1) * embd)?,
            markov_w1,
            markov_w2,
            joint_proj,
            markov_ctx_mix: vector("markov_ctx_mix.weight", n_target)?,
            markov_ctx_norm: vector("markov_ctx_norm.weight", embd)?,
            target_layers,
            embd,
            n_head,
            n_head_kv,
            d,
            rank,
            eps: float("attention.layer_norm_rms_epsilon")
                .ok_or_else(|| refuse("the draft has no norm epsilon".into()))?,
            block_size,
            window,
            rope,
            n_rot: get("rope.dimension_count").and_then(TypedValue::as_u64).map_or(d, |v| v as usize),
            n_vocab,
            softcap: float("final_logit_softcapping").unwrap_or(0.0),
        })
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

    /// The draft's weight matrices, for placing them where the target's are and setting their precision.
    pub fn matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut all: Vec<&mut Matrix> = Vec::new();
        for l in &mut self.layers {
            for linear in [
                &mut l.q,
                &mut l.k,
                &mut l.v,
                &mut l.o,
                &mut l.gate,
                &mut l.up,
                &mut l.down,
                &mut l.k_ctx,
                &mut l.v_ctx,
            ] {
                all.push(&mut linear.w);
            }
        }
        all.push(&mut self.markov_w2.w);
        all.push(&mut self.joint_proj.w);
        all
    }

    /// Takes the draft's matrices off the GPU: their products are computed on the CPU from then on.
    pub fn leave_gpu(&mut self) {
        #[cfg(feature = "cuda")]
        self.matrices_mut().into_iter().for_each(Matrix::leave_gpu);
    }

    /// An empty cache for this draft.
    pub fn new_cache(&self) -> DsparkCache {
        let n = self.layers.len();
        DsparkCache { positions: Vec::new(), k: vec![Vec::new(); n], v: vec![Vec::new(); n], f_rnn: VecDeque::new() }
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
    /// target's features in the order of [`Dspark::target_layers`] (`KvCache::take_features`).
    ///
    /// There is no shared `fc` projection: each draft layer mixes the target's features itself (a weighted sum with
    /// its `ctx_mix`, then the RMS norm with `ctx_norm`) and writes K (normed with `attn_k_ctx_norm`, then rotated)
    /// and V of the mix into its cache. The Markov head's context state, `f_rnn`, is made the same way with
    /// `markov_ctx_mix` and `markov_ctx_norm`; the last `block_size + 1` positions' states are kept.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when the features are not those of the positions, or a position is not after the
    /// cache's last; the errors of the products.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::graph_base::build_inject_ctx_mix
    pub fn inject(&self, cache: &mut DsparkCache, positions: &[usize], features: &[f32]) -> Result<()> {
        let (n, embd, taps) = (positions.len(), self.embd, self.target_layers.len());
        let ordered = positions.windows(2).all(|w| w[0] < w[1])
            && cache.positions.last().is_none_or(|&last| positions.first().is_none_or(|&p| p > last));
        if features.len() != n * taps * embd || !ordered {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!(
                    "{} feature values for {n} positions of a DSpark draft, or positions out of order",
                    features.len()
                ),
            });
        }
        if n == 0 {
            return Ok(());
        }
        let f_rnn = self.mixed(features, n, &self.markov_ctx_mix, &self.markov_ctx_norm);
        for (row, &p) in positions.iter().enumerate() {
            cache.f_rnn.push_back((p, f_rnn[row * embd..(row + 1) * embd].to_vec()));
        }
        while cache.f_rnn.len() > self.block_size + 1 {
            cache.f_rnn.pop_front();
        }
        for (il, l) in self.layers.iter().enumerate() {
            let cur = self.mixed(features, n, &l.ctx_mix, &l.ctx_norm);
            let mut k = l.k_ctx.apply(&cur, n)?;
            let mut v = l.v_ctx.apply(&cur, n)?;
            kernels::rms_norm(&mut k, self.d, self.eps, &l.k_ctx_norm);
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
    /// the target has not computed yet): none where the cache lacks the state of the token before it.
    ///
    /// The block's rows start at `pos0`: the anchor's row is its token embedding normed with `token_embd_norm`, and
    /// the k-th row after it is mask embedding k - 1. After the block pass (`block`) the target's output
    /// gives each row its base logits, and the Markov head walks the rows in order. Its state starts at zeros and
    /// `prev` at the anchor. At each row, `joint_proj` of [state, `markov_w1`'s row of `prev`, the row's hidden
    /// state, `f_rnn`] is split in three parts a, b and c: with gate = sigmoid(a) and cand = tanh(b), the state
    /// becomes cand + gate * (state - cand); `markov_w2` of tanh(c) is a bias added to the base logits, and the
    /// most likely token of the sum is the proposal and the next `prev`.
    ///
    /// Only each position's most likely token is read here. The sum is soft-capped first when the draft file gives a
    /// cap: the cap cannot change which token is largest, except where it rounds two large values to the same
    /// float, and then the first of them is taken.
    ///
    /// # Errors
    ///
    /// The errors of the products.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dspark.cpp llama_model_dflash::build_dspark_inp_block
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dspark.cpp build_dspark_markov_head
    pub fn draft(
        &self,
        cache: &DsparkCache,
        target: &Model,
        anchor: u32,
        pos0: usize,
        count: usize,
    ) -> Result<Vec<u32>> {
        let count = count.min(self.max_tokens());
        // No draft is made without the context state of the token before the block.
        // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_dspark
        let before = pos0.checked_sub(1).and_then(|p| cache.f_rnn.iter().find(|(q, _)| *q == p));
        let Some((_, f_rnn)) = before else { return Ok(Vec::new()) };
        if count == 0 || cache.positions.last().is_none_or(|&last| last + 1 != pos0) {
            return Ok(Vec::new());
        }
        let (embd, n, rank) = (self.embd, count + 1, self.rank);
        // The block's rows.
        let mut x = kernels::rows(&target.token_embd, &[anchor])?;
        kernels::rms_norm(&mut x, embd, self.eps, &self.token_embd_norm);
        x.extend_from_slice(&self.mask_embd[..count * embd]);
        let started = std::time::Instant::now();
        let hidden = self.block(cache, x, pos0, n)?;
        let block_ms = started.elapsed().as_secs_f64() * 1e3;
        // The target's output on the draft rows: llama.cpp takes the target's output.weight as it stands (get_lm_head),
        // cut to the vocabulary.
        let base = kernels::linear_rows(&hidden[embd..], count, &target.output.w, 0, self.n_vocab, None, None)?;
        let base_ms = started.elapsed().as_secs_f64() * 1e3 - block_ms;
        let mut state = vec![0.0f32; rank];
        let mut prev = anchor;
        let mut drafted = Vec::with_capacity(count);
        for i in 0..count {
            let mut joint = state.clone();
            self.markov_w1.append_row(prev as usize, &mut joint)?;
            joint.extend_from_slice(&hidden[(i + 1) * embd..(i + 2) * embd]);
            joint.extend_from_slice(f_rnn);
            let j = self.joint_proj.apply(&joint, 1)?;
            for r in 0..rank {
                let gate = kernels::math::sigmoid(j[r]);
                let cand = kernels::math::tanh(j[rank + r]);
                state[r] = cand + gate * (state[r] - cand);
            }
            let m: Vec<f32> = j[2 * rank..].iter().map(|&v| kernels::math::tanh(v)).collect();
            let bias = self.markov_w2.apply(&m, 1)?;
            let row = &base[i * self.n_vocab..(i + 1) * self.n_vocab];
            // The first of equal values, as ggml's argmax. The cap as ggml computes it: scaled by 1 / c, tanh, scaled
            // by c.
            let cap = self.softcap;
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
        log::debug!(
            "a DSpark block of {n} rows over {} positions: the layers {block_ms:.1} ms, the output {base_ms:.1} ms, the \
             head {:.1} ms",
            cache.positions.len(),
            started.elapsed().as_secs_f64() * 1e3 - block_ms - base_ms
        );
        Ok(drafted)
    }

    /// The block pass: the rows `x` (`n` of them) at positions `pos0 ..`, to the final norm's output of each.
    ///
    /// Each layer: the RMS norm with `attn_norm`; q, k and v, each head RMS-normed (`q_norm`, `k_norm`) and q and k
    /// rotated; attention over the injected context and the whole block (not causal: the files read here do not ask
    /// for it), then `wo`, added to the rows; a SwiGLU feed-forward on the rows normed with `ffn_norm`, added too.
    /// After the last layer, the RMS norm with `output_norm`.
    ///
    /// A window layer sees the cached positions within the window of the anchor's position, for every row of the block
    /// (the whole block shares the mask row of its first query), and the block. The block's own keys and values are
    /// rounded to F16 as the context's are in the cache.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/dflash.cpp llama_model_dflash::graph_base::build_layers
    fn block(&self, cache: &DsparkCache, mut h: Vec<f32>, pos0: usize, n: usize) -> Result<Vec<f32>> {
        let (embd, d, hq, hk) = (self.embd, self.d, self.n_head, self.n_head_kv);
        let positions: Vec<usize> = (pos0..pos0 + n).collect();
        let scale = 1.0 / (d as f32).sqrt();
        for (il, l) in self.layers.iter().enumerate() {
            let mut a = h.clone();
            kernels::rms_norm(&mut a, embd, self.eps, &l.attn_norm);
            let mut q = l.q.apply(&a, n)?;
            let mut k = l.k.apply(&a, n)?;
            let mut v = l.v.apply(&a, n)?;
            kernels::rms_norm(&mut q, d, self.eps, &l.q_norm);
            kernels::rms_norm(&mut k, d, self.eps, &l.k_norm);
            kernels::rope(&mut q, &positions, hq, d, self.n_rot, true, &self.rope, None);
            kernels::rope(&mut k, &positions, hk, d, self.n_rot, true, &self.rope, None);
            through_f16(&mut k);
            through_f16(&mut v);
            // The cached positions this layer sees: all, or those with `pos0 - p < window`.
            let first = if l.swa { cache.positions.partition_point(|&p| p + self.window <= pos0) } else { 0 };
            let seen = cache.positions.len() - first;
            let (ck, cv) = (&cache.k[il][first * hk * d..], &cache.v[il][first * hk * d..]);
            let mut out = vec![0.0f32; n * hq * d];
            kernels::pool::global().for_each_chunk_mut(&mut out, d, |index, o| {
                let (row, head) = (index / hq, index % hq);
                let g = head / (hq / hk);
                let query = &q[(row * hq + head) * d..(row * hq + head + 1) * d];
                let mut scores = Vec::with_capacity(seen + n);
                for j in 0..seen {
                    scores.push(kernels::dot(query, &ck[(j * hk + g) * d..(j * hk + g + 1) * d]) * scale);
                }
                for j in 0..n {
                    scores.push(kernels::dot(query, &k[(j * hk + g) * d..(j * hk + g + 1) * d]) * scale);
                }
                kernels::softmax(&mut scores);
                for (j, &w) in scores.iter().enumerate() {
                    let value = if j < seen {
                        &cv[(j * hk + g) * d..(j * hk + g + 1) * d]
                    } else {
                        &v[((j - seen) * hk + g) * d..((j - seen) * hk + g + 1) * d]
                    };
                    for (o, &x) in o.iter_mut().zip(value) {
                        *o += w * x;
                    }
                }
            });
            let attended = l.o.apply(&out, n)?;
            h.iter_mut().zip(&attended).for_each(|(h, a)| *h += a);
            let mut f = h.clone();
            kernels::rms_norm(&mut f, embd, self.eps, &l.ffn_norm);
            let mut gate = l.gate.apply(&f, n)?;
            let up = l.up.apply(&f, n)?;
            kernels::swiglu(&mut gate, &up);
            let down = l.down.apply(&gate, n)?;
            h.iter_mut().zip(&down).for_each(|(h, f)| *h += f);
        }
        kernels::rms_norm(&mut h, embd, self.eps, &self.output_norm);
        Ok(h)
    }
}
