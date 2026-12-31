//! # A whole forward pass on an NVIDIA GPU
//!
//! [`Model::forward`] computes the graph on the CPU, sending only the matrix products to a GPU when
//! the weights are there. When the whole model fits on the GPU, with its KV cache, this file runs the
//! entire pass there instead, and the activations never leave it:
//!
//! ```text
//!   CPU: token embeddings, RoPE's cos/sin, which cached tokens each token sees --upload--+
//!                                                                                       v
//!   GPU: for each block: rms_norm, Q K V products, q/k norms, RoPE, KV store, attention,
//!        output product, residual, rms_norm, feed-forward products and gate, residual
//!        then: the output norm and the output product for the last token
//!                                                                                       |
//!   CPU: soft-capping (gemma3) <-------------------------------------------- download --+
//! ```
//!
//! Two copies per call, where the products-only path makes two per product (about 130 per token).
//!
//! The steps are those of [`Model::forward`], in the same order, and every kernel gives the bits of
//! the CPU function it replaces (`kernels::cuda`). So the logits are the CPU's, bit for bit; a test
//! in `crate::kernels::cuda` and each release's comparison of the devices' logits on real models check that.
//!
//! ## When it is used
//!
//! [`Model::enable_gpu_forward`] turns it on once every weight matrix is on the GPU
//! ([`Model::place_on_gpu`]): it copies the norm weights and biases over, and from then on
//! [`Model::new_cache`] makes caches in GPU memory. A forward pass with such a cache runs here; one
//! with a cache in CPU memory runs as before.
//!
//! qwen35's linear-attention blocks run here too (`ssm_gates`, `ssm_conv`, `l2_norm_rows`,
//! `gated_delta`, `silu_mul` of `forward.cu`), with their recurrent state in the cache's GPU memory,
//! and so does its gated query (`sigmoid_mul`).
//!
//! lfm2's convolution blocks use the same convolution kernel without its SiLU, and `mul` for the
//! products with B and C.
//!
//! gemma4 needs no kernel of its own: each block has its own sizes, V is normed with a weight of
//! ones, a shared-KV block reads an earlier block's part of the cache, and the per-layer vectors are
//! computed on the CPU (as in [`Model::forward`], with their one product on the GPU) and travel with
//! the RoPE tables, laid out block by block so that each block's are one run.
//!
//! Mixtures of experts run here, with their routing decided on the GPU by `moe_route` (`Model::route`'s
//! arithmetic; only the chosen ids come back, `experts_on_gpu`); qwen35moe's shared expert too. A model too large for
//! the GPU can keep its experts' weights on the CPU ([`Model::place_on_gpu`] places them last): the pass
//! still runs here, and a block whose experts are on the CPU sends its rows there, where `Model::moe`
//! runs, and gets the result back, two copies per block.
//!
//! ## Dense models larger than the GPU: streamed matrices
//!
//! A dense model whose weights do not all fit still runs this pass when its cache fits beside the matrices
//! that do ([`Model::stream_rest_to`], chosen by `session::place`). The others are *streamed*: they stay in
//! CPU memory, and each product with one is computed in one of two ways ([`Model::weights`]):
//!
//! - a prompt: the weights are copied to the GPU and the usual kernel runs on the copy. The copies are queued
//!   ahead of their use on a second stream, from page-locked memory, so they cross the PCIe link while the
//!   GPU computes ([`Streaming`]). "A prompt" is a call of at least `Streaming::copy_from` tokens, the point
//!   where a copy costs what the CPU's products cost, measured when the model is placed (with a desktop CPU
//!   on a PCIe gen 3 x8 link, about 8 in the exact mode and 20 to 25 in the fast mode);
//! - fewer tokens (a reply, token by token): the activations go to the CPU, the CPU computes the products,
//!   and they come back; a copy of the weights would cost more than the CPU's work.
//!
//! The same bits either way in the exact mode: the GPU kernels and the CPU give the CPU's bits. On a PCIe gen 3
//! x8 link, a small dense model with a quarter of its weights resident reads prompts tens of times faster this
//! way than with the products-only split, and generates about a quarter faster. The output layer is placed on
//! the GPU first (`Model::place_for_streaming`), and the GPU's working memory for the copies is a budget set at
//! placement (`Gpu::set_staging_budget`).
//!
//! ## Not covered
//!
//! - llama experts without a gate tensor: such a model keeps the products-only path.
//! - Streaming a mixture's experts for a few tokens: those left on the CPU run there inside the pass, as above.
//!   For a long prompt they are streamed where there is room to copy them in, a slice of a block's at a time
//!   (`session::place`, its DECISION on Qwen3-30B-A3B; the session's warning says so).
//! - Heads larger than [`kernels::cuda::MAX_HEAD`] values.

use crate::kernels::gpu::Rewrite;
use crate::kernels::gpu::steps::*;
use std::sync::Arc;

use super::{Ffn, KvCache, Linear, Mixer, Model, Qkv};
use crate::error::{Error, Result};
use crate::kernels::{self, gpu::Gpu, gpu::GpuVec, gpu::TopChoice};
use crate::model::config::{Architecture, RopeType};

// May hold `unsafe` code (see the crate docs, "Unsafe code"): the copies of experts into a store read the model's
// weights after the call that queued them has returned.
#[cfg(feature = "cuda")]
pub(super) mod by_block;
#[allow(unsafe_code)]
#[cfg(feature = "cuda")]
mod expert_cache;
mod ffn;
mod hyper;
mod inkling;
mod inputs;
mod latent;
mod nemochonk;
mod nemotron;
// May hold `unsafe` code (see the crate docs, "Unsafe code"). Streamed weights cross NVIDIA's PCIe link; an Apple
// GPU shares the Mac's memory and streams nothing.
#[allow(unsafe_code)]
#[cfg(feature = "cuda")]
mod streaming;
use ffn::Begun;
use inputs::*;
#[cfg(feature = "cuda")]
use streaming::*;
#[cfg(feature = "cuda")]
pub(super) use streaming::{expert_slices, streaming_ahead};

/// Up to how many tokens a gated attention's queries and gates are laid out together, in memory of their own.
const GATES_AT_ONCE: usize = 16;

/// Makes the store of a block's experts, from their gate (where they have one), up and down, and whether gate and up are one
/// tensor; `None` for experts on the GPU, or that no store can serve.
#[cfg(feature = "cuda")]
type MakeStore<'a> =
    dyn Fn(Option<&Linear>, &Linear, &Linear, bool) -> Result<Option<std::sync::Mutex<expert_cache::ExpertCache>>> + 'a;

/// How a prompt is read block by block ([`Model::forward_by_block`]): its parts, `(first token, tokens)`, each through
/// block 0, then each through block 1 and so on, so that a block's copied weights serve all of them. Every part's
/// steps are those of a call of its own: the same launches on the same values.
#[derive(Debug)]
pub(super) struct ByBlock<'a> {
    parts: Vec<(usize, usize)>,
    /// For each part, the rows a window layer moves to its front first (from, count), and the token then in its row
    /// 0 (`KvCache::window_moves`).
    moves: Vec<(usize, usize, usize)>,
    /// The bytes of a block's copies kept for the parts after the first.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    keep: u64,
    /// The bytes free besides, into which the next block's copies are queued while this one's are in use.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    spare: u64,
    /// Looked at before every block: the pass ends there with nothing when it is set.
    stop: &'a std::sync::atomic::AtomicBool,
}

impl ByBlock<'_> {
    /// The parts, the one that token `at` is inside cut in two there: a checkpoint's place is then between two parts, where
    /// a family with recurrent states copies each block's as the parts before it left them.
    fn parts_cut_at(&self, at: Option<usize>) -> Vec<(usize, usize)> {
        let mut parts = self.parts.clone();
        if let Some(at) = at
            && let Some(i) = parts.iter().position(|&(first, n)| first < at && at < first + n)
        {
            let (first, n) = parts[i];
            parts.splice(i..=i, [(first, at - first), (at, first + n - at)]);
        }
        parts
    }
}

/// Weights on the GPU for a product: resident or copied for one use, or a copy that the parts of a prompt read block
/// by block share (`Streaming::copy`).
enum HeldWeights<'a> {
    Once(kernels::gpu::OnGpu<'a>),
    #[cfg(feature = "cuda")]
    Kept(Arc<kernels::gpu::Prefetched>),
}

impl std::ops::Deref for HeldWeights<'_> {
    type Target = kernels::gpu::GpuWeights;
    fn deref(&self) -> &Self::Target {
        match self {
            HeldWeights::Once(weights) => weights,
            #[cfg(feature = "cuda")]
            HeldWeights::Kept(copy) => &copy.weights,
        }
    }
}

#[cfg(not(feature = "cuda"))]
impl Model {
    /// The parts of streamed experts a call copies: never asked for on an Apple GPU, to which nothing streams
    /// (`streaming.rs` is NVIDIA's).
    fn streamed_parts(
        &self,
        _extra: &GpuExperts,
        _tensors: &[&kernels::Matrix],
        _n_expert: usize,
    ) -> Vec<Vec<(usize, usize)>> {
        unreachable!("nothing streams to an Apple GPU")
    }

    /// A part of streamed experts: never asked for on an Apple GPU (as [`Model::streamed_parts`]).
    fn expert_part(
        &self,
        _gpu: &Arc<Gpu>,
        _m: &kernels::Matrix,
        _index: usize,
        _part: &[(usize, usize)],
    ) -> Result<HeldWeights<'_>> {
        unreachable!("nothing streams to an Apple GPU")
    }
}

/// What a [`Linear`] needs on the GPU besides its weights: its bias.
#[derive(Debug)]
struct GpuLinear {
    bias: Option<GpuVec>,
}

/// The small tensors of a linear-attention block (qwen35), on the GPU.
#[derive(Debug)]
struct GpuLinearAttention {
    dt_bias: GpuVec,
    a: GpuVec,
    conv: GpuVec,
    norm: GpuVec,
}

/// The norm weights and biases of one block, on the GPU.
#[derive(Debug)]
struct GpuBlock {
    attn_norm: GpuVec,
    /// Q, K and V, or the fused QKV alone; for a linear-attention block its qkv, gate, beta and
    /// alpha projections, in that order.
    qkv: Vec<GpuLinear>,
    /// A linear-attention block's other tensors; `None` for an attention block.
    linear: Option<GpuLinearAttention>,
    q_norm: Option<GpuVec>,
    k_norm: Option<GpuVec>,
    /// The output projection: attn_output, or ssm_out for a linear-attention block.
    attn_out: GpuLinear,
    post_attn_norm: Option<GpuVec>,
    ffn_norm: GpuVec,
    /// Gate, up, down; or up, down for the split feed-forward.
    ffn: Vec<GpuLinear>,
    post_ffn_norm: Option<GpuVec>,
    /// gemma4's per-layer term: inp_gate, proj and post_norm.
    per_layer: Option<(GpuLinear, GpuLinear, GpuVec)>,
    /// spark2_5's head gate.
    head_gate: Option<GpuLinear>,
    /// gemma4's experts' small tensors: the router's input scale, the experts' input norm, and the norms
    /// of the dense and expert branches.
    gemma4_experts: Option<[GpuVec; 4]>,
    /// lfm2's convolution kernels, for a convolution block (whose in_proj is `qkv[0]` and out_proj
    /// `attn_out`).
    short_conv: Option<GpuVec>,
    /// qwen35moe's shared expert: its gate, up and down, and its per-token gate vector as a matrix of
    /// one row.
    shared: Option<GpuShared>,
    /// The small per-expert vectors of a block with experts, for routing a token on the GPU.
    experts: Option<GpuExperts>,
    /// gpt-oss's attention sinks, one per query head.
    sinks: Option<GpuVec>,
}

/// A block's per-expert vectors on the GPU ([`Model::experts_by_token`]): lfm2moe's selection bias, and
/// the gate's, up's and down's `.scale` (one value per expert), each where the model has it.
#[derive(Debug)]
struct GpuExperts {
    bias: Option<GpuVec>,
    gate_scales: Option<GpuVec>,
    up_scales: Option<GpuVec>,
    down_scales: Option<GpuVec>,
    /// Room for the up scales of the experts copied in for a prompt, laid out as each part's experts are, where the
    /// experts have up scales and are streamed.
    part_scales: Option<std::sync::Mutex<GpuVec>>,
    /// gpt-oss: the router's bias, and each expert's gate, up and down biases (a value per weight row).
    router_bias: Option<GpuVec>,
    gate_bias: Option<GpuVec>,
    up_bias: Option<GpuVec>,
    down_bias: Option<GpuVec>,
    /// A store of the block's experts on the GPU, where they stay in CPU memory (`expert_cache`).
    #[cfg(feature = "cuda")]
    cache: Option<std::sync::Mutex<expert_cache::ExpertCache>>,
}

impl GpuExperts {
    /// Whether these experts can be copied in for a prompt or kept in a store: their products read nothing by the
    /// expert's number but the up scales, which both lay out for themselves. (gpt-oss's biases are added after the
    /// products, by the expert's own number.)
    fn can_stream(&self) -> bool {
        let biases = [&self.gate_bias, &self.up_bias, &self.down_bias].map(Option::is_some);
        self.gate_scales.is_none()
            && biases.iter().all(|&b| b == biases[0])
            && (self.up_scales.is_none() || self.part_scales.is_some())
    }
}

/// [`GpuExperts::part_scales`] for experts whose up tensor is `up`: `Some(None)` where they need none, `None` where the
/// GPU has no room.
fn part_scales(gpu: &Gpu, up: &Linear) -> Result<Option<Option<std::sync::Mutex<GpuVec>>>> {
    let Some(scales) = up.scale.as_ref().filter(|_| up.w.gpu_weights().is_none()) else { return Ok(Some(None)) };
    Ok(gpu.upload_vector(scales)?.map(|v| Some(std::sync::Mutex::new(v))))
}

/// qwen35moe's shared expert on the GPU, beside the matrices its [`super::SharedExpert`] holds.
#[derive(Debug)]
struct GpuShared {
    gate: GpuLinear,
    up: GpuLinear,
    down: GpuLinear,
    /// `ffn_gate_inp_shexp`, `[1, n_embd]` in F32: its product with a row is `kernels::dot` of the two,
    /// since the product kernels compute the defined dot (`kernels::cuda`). `None` for deepseek2's shared
    /// experts, which are added ungated.
    gate_inp: Option<kernels::gpu::GpuWeights>,
}

/// Everything of a model that the GPU forward pass needs besides the weight matrices, which the
/// matrices hold themselves.
#[derive(Debug)]
pub(super) struct GpuForward {
    gpu: Arc<Gpu>,
    blocks: Vec<GpuBlock>,
    output_norm: GpuVec,
    output: GpuLinear,
    /// For gemma4's V norm, which has no weight: a weight of ones for each head size, with that size.
    ones: Vec<(usize, GpuVec)>,
    /// gemma4's per-layer inputs: `per_layer_model_proj` and `per_layer_proj_norm`.
    per_layer: Option<(GpuLinear, GpuVec)>,
    /// The means of copying streamed matrices in ahead of their use; `None` when none is streamed.
    #[cfg(feature = "cuda")]
    streaming: Option<Streaming>,
    /// deepseek2's latent attention: the ids 0, 1, ... of its heads (u32 bits), which its products of one token read as
    /// a mixture's chosen experts (`Model::absorbed_attention_on_gpu`); made once, not for every block of every token.
    head_ids: Option<GpuVec>,
    /// inkling2_loop's small tensors, for its own pass (`inkling.rs`).
    inkling: Option<inkling::GpuInkling>,
    /// nemotron_h_moe's own blocks' small tensors (`nemotron.rs`).
    nemotron: Option<nemotron::GpuNemotron>,
    /// nemochonk's own blocks' small tensors (`nemochonk.rs`).
    nemochonk: Option<nemochonk::GpuChonk>,
    /// qwen4exp's mixers' norm weights (`hyper.rs`).
    hyper: Option<hyper::GpuHyper>,
}

/// See [`streaming_ahead`].
#[cfg(feature = "cuda")]
const AHEAD_MIN_BYTES: u64 = 64 << 20;

/// The bytes of a slice of a streamed expert tensor at most: copied and computed a slice at a time, a block's
/// experts need room for a few slices on the GPU rather than three whole tensors (Qwen3-30B-A3B: 113 MB each,
/// whose room cost generation 11% in experts kept on the CPU).
#[cfg(feature = "cuda")]
const EXPERT_SLICE_BYTES: usize = 16 << 20;

/// The largest switch point [`Streaming::new`] sets for a mixture's experts, whose CPU products for one token
/// touch a share of the block's experts only.
#[cfg(feature = "cuda")]
const EXPERTS_COPY_FROM_MAX: usize = 4096;

/// The largest switch point [`Streaming::new`] sets: a CPU so fast or a link so slow that the CPU should take
/// prompts of hundreds of tokens is outside what the rates were fitted on, so a call of that size copies.
#[cfg(feature = "cuda")]
const PROMPT_COPY_FROM_MAX: usize = 256;

/// A call's logits, still in the GPU's scratch memory ([`super::Logits`]).
#[derive(Debug)]
pub(crate) struct GpuLogits {
    gpu: Arc<Gpu>,
    buffer: crate::kernels::gpu::pool::PooledBuffer,
}

impl GpuLogits {
    /// The logits at the start of `buffer`, a scratch buffer of `gpu`.
    pub(super) fn new(gpu: Arc<Gpu>, buffer: crate::kernels::gpu::pool::PooledBuffer) -> Self {
        GpuLogits { gpu, buffer }
    }

    /// All `len` logits, copied to the host.
    pub(super) fn download(&self, len: usize) -> Result<Vec<f32>> {
        let mut logits = vec![0.0f32; len];
        self.gpu.download_f32(self.buffer.buffer(), 0, &mut logits)?;
        Ok(logits)
    }

    /// `Gpu::top_logits` of the `len` logits.
    pub(super) fn top(&self, len: usize, count: usize, also: &[u32]) -> Result<Option<TopChoice>> {
        self.gpu.top_logits(self.buffer.buffer(), len, count, also)
    }
}

/// Copies `values` to the GPU, or says the budget is used up.
/// A norm weight, or one value in its place where the model has none (qwen4exp's blocks and output, whose norms are
/// its mixers'): never read then.
/// Whether a quantised cache's rotations and stores are one launch (`GraphGpu::kv_rotate_store`): yes unless the
/// environment sets TENSLIB_ONE_STORE to 0 (to compare with the separate kernels; the same bits).
fn one_store() -> bool {
    // NVIDIA's launch alone: an Apple GPU takes the separate kernels (RoPE, the rotations, the stores; the same bits).
    if cfg!(not(feature = "cuda")) {
        return false;
    }
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONE.get_or_init(|| std::env::var_os("TENSLIB_ONE_STORE").is_none_or(|v| v != "0"))
}

/// Whether RoPE and the query's scale go into the rotation and store's launch where they can (`KvRope`); off with
/// `TENSLIB_ROPE_IN_STORE=0`, to compare.
fn rope_in_store() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TENSLIB_ROPE_IN_STORE").is_none_or(|v| v != "0"))
}

fn or_unused(values: &[f32]) -> &[f32] {
    if values.is_empty() { &[0.0] } else { values }
}

fn vector(gpu: &Gpu, values: &[f32]) -> Result<Option<GpuVec>> {
    Ok(gpu.upload_vector(values)?)
}

#[cfg(feature = "cuda")]
impl Model {
    /// The stores of experts the GPU pass made (`expert_cache`): how many blocks have one, and the GPU memory they
    /// take in all.
    pub(crate) fn expert_stores(&self) -> (usize, u64) {
        let blocks = self.gpu_forward.iter().flat_map(|g| &g.blocks);
        let own = self.gpu_forward.iter().flat_map(|g| g.own_extras());
        blocks
            .filter_map(|b| b.experts.as_ref())
            .chain(own)
            .filter_map(|x| x.cache.as_ref())
            .fold((0, 0), |(count, bytes), s| (count + 1, bytes + s.lock().unwrap_or_else(|e| e.into_inner()).bytes()))
    }
}

/// The small tensors of the experts of the families whose blocks are their own, in the order of `Model::own_experts`.
#[cfg(feature = "cuda")]
fn own_extras<'a>(
    inkling: Option<&'a inkling::GpuInkling>,
    nemotron: Option<&'a nemotron::GpuNemotron>,
    nemochonk: Option<&'a nemochonk::GpuChonk>,
) -> Vec<&'a GpuExperts> {
    let (i, n) = (inkling.into_iter().flat_map(|g| g.experts()), nemotron.into_iter().flat_map(|g| g.experts()));
    i.chain(n).chain(nemochonk.into_iter().flat_map(|g| g.experts())).collect()
}

impl GpuForward {
    /// [`own_extras`] of this model.
    #[cfg(feature = "cuda")]
    fn own_extras(&self) -> Vec<&GpuExperts> {
        own_extras(self.inkling.as_ref(), self.nemotron.as_ref(), self.nemochonk.as_ref())
    }

    /// Copies the norm weights and biases of `model` to `gpu`. `None` when they do not fit.
    fn new(model: &Model, gpu: &Arc<Gpu>) -> Result<Option<Self>> {
        // Returns None from `new` at the first vector that does not fit.
        macro_rules! fit {
            ($values:expr) => {
                match vector(gpu, $values)? {
                    Some(v) => v,
                    None => return Ok(None),
                }
            };
        }
        macro_rules! fit_optional {
            ($values:expr) => {
                match $values {
                    Some(values) => Some(fit!(values)),
                    None => None,
                }
            };
        }
        let linear = |l: &Linear| -> Result<Option<GpuLinear>> {
            Ok(Some(GpuLinear {
                bias: match &l.bias {
                    Some(b) => match vector(gpu, b)? {
                        Some(v) => Some(v),
                        None => return Ok(None),
                    },
                    None => None,
                },
            }))
        };
        macro_rules! fit_linear {
            ($l:expr) => {
                match linear($l)? {
                    Some(l) => l,
                    None => return Ok(None),
                }
            };
        }
        // A store of experts for each block whose experts stay in CPU memory (`expert_cache`), where the session
        // left room for one (`Model::set_expert_cache`): the room in equal parts, a whole number of experts each.
        #[cfg(feature = "cuda")]
        let store = {
            let c = &model.config;
            let (embd, ff, k, n_expert) = (c.expert_embd(), c.n_ff_exp, c.n_expert_used, c.n_expert);
            let in_cpu_memory = |up: &Linear| up.w.gpu_weights().is_none();
            let count = model
                .blocks
                .iter()
                .filter(|b| match (&b.ffn, &b.experts) {
                    (Ffn::Experts { up, .. }, _) => in_cpu_memory(up),
                    (_, Some(ex)) => in_cpu_memory(&ex.up),
                    _ => false,
                })
                .count()
                + model.own_experts().iter().filter(|(up, _)| in_cpu_memory(up)).count();
            let room = if count > 0 { model.expert_cache_bytes / count as u64 } else { 0 };
            let copies = if room > 0 { Some(Arc::new(gpu.device().new_stream()?)) } else { None };
            move |gate: Option<&Linear>, up: &Linear, down: &Linear, fused: bool| -> Result<Option<_>> {
                let Some(copies) = copies.as_ref().filter(|_| in_cpu_memory(up)) else { return Ok(None) };
                if !super::placement::can_be_stored(gate, up, down) {
                    return Ok(None);
                }
                let rows = (ff, if fused { 2 * ff } else { ff }, embd);
                let bytes = |l: &Linear, rows: usize| (rows * l.w.staging_source().2) as u64;
                let expert = gate.map_or(0, |g| bytes(g, rows.0)) + bytes(up, rows.1) + bytes(down, rows.2);
                let capacity = (room / expert.max(1)) as usize;
                if capacity < 2 * k {
                    return Ok(None);
                }
                let cache = expert_cache::ExpertCache::new(gpu, gate, up, down, rows, n_expert, capacity, copies)?;
                Ok(cache.map(std::sync::Mutex::new))
            }
        };
        let mut blocks = Vec::with_capacity(model.blocks.len());
        for block in &model.blocks {
            let (qkv, linear, q_norm, k_norm, attn_out) = match &block.mixer {
                Mixer::Attention { qkv, q_norm, k_norm, attn_out, .. } => {
                    let qkv = match qkv {
                        // Q, then K and V when the block has them (gemma4: not in a shared-KV block, and
                        // V may be absent).
                        Qkv::Separate { q, k, v } => {
                            let mut all = vec![fit_linear!(q)];
                            for l in k.iter().chain(v.iter()) {
                                all.push(fit_linear!(l));
                            }
                            all
                        }
                        Qkv::Fused(fused) => vec![fit_linear!(fused)],
                    };
                    (qkv, None, fit_optional!(q_norm), fit_optional!(k_norm), fit_linear!(attn_out))
                }
                Mixer::Linear(la) => {
                    let qkv = vec![
                        fit_linear!(&la.qkv),
                        fit_linear!(&la.gate),
                        fit_linear!(&la.beta),
                        fit_linear!(&la.alpha),
                    ];
                    let small = GpuLinearAttention {
                        dt_bias: fit!(&la.dt_bias),
                        a: fit!(&la.a),
                        conv: fit!(&la.conv),
                        norm: fit!(&la.norm),
                    };
                    (qkv, Some(small), None, None, fit_linear!(&la.out))
                }
                Mixer::ShortConv(sc) => (vec![fit_linear!(&sc.in_proj)], None, None, None, fit_linear!(&sc.out_proj)),
                // bailingmoe3's KDA block: attn_q, attn_k, attn_v, ssm_f_a, ssm_beta and ssm_g_a, and its small
                // tensors where qwen35 keeps its own (dt_bias per channel, a per head, the joined convolutions).
                Mixer::Kda(kda) => {
                    let qkv = [&kda.q, &kda.k, &kda.v, &kda.f_a, &kda.beta, &kda.g_a]
                        .into_iter()
                        .map(&linear)
                        .collect::<Result<Option<Vec<_>>>>()?;
                    let Some(qkv) = qkv else { return Ok(None) };
                    let small = GpuLinearAttention {
                        dt_bias: fit!(&kda.dt_bias),
                        a: fit!(&kda.a),
                        conv: fit!(&kda.conv),
                        norm: fit!(&kda.norm),
                    };
                    (qkv, Some(small), None, None, fit_linear!(&kda.out))
                }
                // deepseek2: [attn_q_a,] attn_q (or attn_q_b), attn_kv_a_mqa, attn_kv_b; the norms of the query
                // compression and of the latent in q_norm and k_norm.
                Mixer::Mla(m) => {
                    let mut qkv = Vec::new();
                    if let Some((a, _)) = &m.q_a {
                        qkv.push(fit_linear!(a));
                    }
                    qkv.extend([fit_linear!(&m.q), fit_linear!(&m.kv_a)]);
                    // attn_kv_b; an MLA file's attn_k_b and attn_v_b are used as matrices, by row ranges.
                    if let super::MlaKv::Decompressed(kv_b) = &m.kv {
                        qkv.push(fit_linear!(kv_b));
                    }
                    let q_norm = fit_optional!(m.q_a.as_ref().map(|(_, norm)| norm));
                    (qkv, None, q_norm, Some(fit!(&m.kv_a_norm)), fit_linear!(&m.attn_out))
                }
            };
            let gemma4_experts = match &block.experts {
                Some(ex) => {
                    Some([fit!(&ex.router_scale), fit!(&ex.pre_norm), fit!(&ex.post_norm_1), fit!(&ex.post_norm_2)])
                }
                None => None,
            };
            let head_gate = match &block.mixer {
                Mixer::Attention { head_gate: Some(hg), .. } => Some(fit_linear!(hg)),
                Mixer::Mla(m) => match &m.head_gate {
                    Some(hg) => Some(fit_linear!(hg)),
                    None => None,
                },
                _ => None,
            };
            let short_conv = match &block.mixer {
                Mixer::ShortConv(sc) => Some(fit!(&sc.conv)),
                _ => None,
            };
            let ffn = match &block.ffn {
                Ffn::Dense { gate, up, down } => vec![fit_linear!(gate), fit_linear!(up), fit_linear!(down)],
                Ffn::Split { up, down } => vec![fit_linear!(up), fit_linear!(down)],
                // Experts run here with a gate tensor or qwen35moe's fused gate and up (llama's experts
                // without a gate apply silu to the up rows alone, not here).
                Ffn::Experts { gate, fused, .. } if gate.is_some() || *fused => Vec::new(),
                Ffn::Experts { .. } => return Ok(None),
            };
            let shared = match &block.ffn {
                Ffn::Experts { shared: Some(sh), .. } => {
                    let embd = model.config.n_embd;
                    let gate_inp = match &sh.gate_inp {
                        Some(values) => {
                            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                            let dtype = crate::dtype::DTypeId::Float32;
                            match kernels::gpu::GpuWeights::upload(gpu, dtype, &bytes, 4 * embd, embd)? {
                                Some(w) => Some(w),
                                None => return Ok(None),
                            }
                        }
                        None => None,
                    };
                    Some(GpuShared {
                        gate: fit_linear!(&sh.gate),
                        up: fit_linear!(&sh.up),
                        down: fit_linear!(&sh.down),
                        gate_inp,
                    })
                }
                _ => None,
            };
            let experts = match (&block.ffn, &block.experts) {
                (Ffn::Experts { router_bias, gate, up, down, selection_bias, fused, .. }, _) => {
                    // (Only a store reads it, and only NVIDIA GPUs have stores.)
                    #[cfg(not(feature = "cuda"))]
                    let _ = fused;
                    Some(GpuExperts {
                        bias: fit_optional!(selection_bias),
                        gate_scales: fit_optional!(gate.as_ref().and_then(|g| g.scale.as_ref())),
                        up_scales: fit_optional!(&up.scale),
                        down_scales: fit_optional!(&down.scale),
                        part_scales: match part_scales(gpu, up)? {
                            Some(v) => v,
                            None => return Ok(None),
                        },
                        router_bias: fit_optional!(router_bias),
                        gate_bias: fit_optional!(gate.as_ref().and_then(|g| g.bias.as_ref())),
                        up_bias: fit_optional!(&up.bias),
                        down_bias: fit_optional!(&down.bias),
                        #[cfg(feature = "cuda")]
                        cache: store(gate.as_ref(), up, down, *fused)?,
                    })
                }
                (_, Some(ex)) => Some(GpuExperts {
                    bias: None,
                    gate_scales: fit_optional!(ex.gate.as_ref().and_then(|g| g.scale.as_ref())),
                    up_scales: fit_optional!(&ex.up.scale),
                    down_scales: fit_optional!(&ex.down.scale),
                    part_scales: match part_scales(gpu, &ex.up)? {
                        Some(v) => v,
                        None => return Ok(None),
                    },
                    router_bias: None,
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                    #[cfg(feature = "cuda")]
                    cache: store(ex.gate.as_ref(), &ex.up, &ex.down, ex.fused)?,
                }),
                _ => None,
            };
            blocks.push(GpuBlock {
                attn_norm: fit!(or_unused(&block.attn_norm)),
                qkv,
                linear,
                q_norm,
                k_norm,
                attn_out,
                post_attn_norm: fit_optional!(&block.post_attn_norm),
                ffn_norm: fit!(or_unused(&block.ffn_norm)),
                ffn,
                post_ffn_norm: fit_optional!(&block.post_ffn_norm),
                per_layer: match &block.per_layer {
                    Some(pl) => Some((fit_linear!(&pl.inp_gate), fit_linear!(&pl.proj), fit!(&pl.post_norm))),
                    None => None,
                },
                short_conv,
                head_gate,
                gemma4_experts,
                shared,
                experts,
                sinks: match &block.mixer {
                    Mixer::Attention { sinks: Some(s), .. } => Some(fit!(s)),
                    _ => None,
                },
            });
        }
        let mut sizes: Vec<usize> = model.config.layers.iter().map(|s| s.d).collect();
        // gemma4's router input is normed with no weight, over the model width.
        // muse-glimmer's embedding norm has none either.
        if model.blocks.iter().any(|b| b.experts.is_some()) || model.config.arch.traits().embd_norm {
            sizes.push(model.config.n_embd);
        }
        sizes.sort_unstable();
        sizes.dedup();
        let mut ones = Vec::with_capacity(sizes.len());
        for d in sizes {
            ones.push((d, fit!(&vec![1.0; d])));
        }
        let per_layer = match &model.per_layer_input {
            Some(pli) => Some((fit_linear!(&pli.model_proj), fit!(&pli.proj_norm))),
            None => None,
        };
        let inkling = match &model.inkling {
            Some(w) => match inkling::GpuInkling::new(
                model,
                w,
                gpu,
                #[cfg(feature = "cuda")]
                &store,
            )? {
                Some(i) => Some(i),
                None => return Ok(None),
            },
            None => None,
        };
        let nemotron = match &model.nemotron {
            Some(w) => match nemotron::GpuNemotron::new(
                w,
                gpu,
                #[cfg(feature = "cuda")]
                &store,
            )? {
                Some(gn) => Some(gn),
                None => return Ok(None),
            },
            None => None,
        };
        let nemochonk = match &model.nemochonk {
            Some(w) => match nemochonk::GpuChonk::new(
                w,
                gpu,
                #[cfg(feature = "cuda")]
                &store,
            )? {
                Some(gk) => Some(gk),
                None => return Ok(None),
            },
            None => None,
        };
        #[cfg(feature = "cuda")]
        let streaming = {
            let streamed = model.streamed_in_order();
            let measured = model.measured_rates.clone();
            // A mixture streams its experts only (`Model::stream_rest_to`); their switch point counts the share of
            // them a token uses.
            let c = &model.config;
            let share = (c.n_expert > 0).then(|| (c.n_expert_used as f64 / c.n_expert as f64, c.n_expert));
            // What a call copies of them: all, less what the blocks' stores hold (at least a twentieth).
            let stores: u64 = blocks
                .iter()
                .filter_map(|b: &GpuBlock| b.experts.as_ref())
                .chain(own_extras(inkling.as_ref(), nemotron.as_ref(), nemochonk.as_ref()))
                .filter_map(|x| x.cache.as_ref())
                .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).bytes())
                .sum();
            let all: u64 = streamed.iter().map(|m| m.byte_len() as u64).sum();
            let copied = if all > 0 { (1.0 - stores as f64 / all as f64).max(0.05) } else { 1.0 };
            if streamed.is_empty() { None } else { Some(Streaming::new(gpu, &streamed, measured, share, copied)?) }
        };
        let c = &model.config;
        let head_ids = match c.mla {
            Some(_) => Some(fit!(&(0..c.n_head as u32).map(f32::from_bits).collect::<Vec<_>>())),
            None => None,
        };
        let hyper = match &model.hyper {
            Some(w) => match hyper::GpuHyper::new(w, gpu)? {
                Some(gh) => Some(gh),
                None => return Ok(None),
            },
            None => None,
        };
        Ok(Some(GpuForward {
            gpu: Arc::clone(gpu),
            blocks,
            nemotron,
            nemochonk,
            hyper,
            inkling,
            output_norm: fit!(or_unused(&model.output_norm)),
            output: fit_linear!(&model.output),
            ones,
            per_layer,
            #[cfg(feature = "cuda")]
            streaming,
            head_ids,
        }))
    }

    /// The GPU this runs on.
    pub(crate) fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
}

/// A matrix of the pass, for one product of `n` tokens, and where that product is computed.
///
/// The three ways differ only in [`product_into`], [`Model::products_parts`] and [`FastInput::lays_out`]:
///
/// | the matrix | `gpu` | the product |
/// |---|---|---|
/// | resident on the GPU | the resident copy | a GPU kernel |
/// | streamed, `n >= Streaming::copy_from(..)` | a copy made now ([`crate::kernels::Matrix::on_gpu`]) | the same kernel |
/// | streamed, fewer tokens | `None` | the CPU (`Matrix::products_on_cpu`): activations down, products up |
///
/// In the exact mode all three give the same bits.
struct Weights<'a> {
    matrix: &'a kernels::Matrix,
    gpu: Option<HeldWeights<'a>>,
}

impl Model {
    /// `l`'s weights for a product of `n` tokens ([`Weights`]): resident; streamed and computed on the CPU
    /// (fewer than `Streaming::copy_from` tokens); or streamed and copied in, from the copies queued ahead
    /// ([`Streaming`]) or now. [`Model::enable_gpu_forward`] made sure that each matrix is resident or streamed.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if copying streamed weights in fails.
    fn weights<'a>(&'a self, l: &'a Linear, n: usize) -> Result<Weights<'a>> {
        let Some(gpu) = l.w.streamed_to() else {
            return Ok(Weights {
                matrix: &l.w,
                gpu: Some(HeldWeights::Once(l.w.on_gpu()?.expect("every matrix is on the GPU"))),
            });
        };
        // Nothing streams to an Apple GPU (the matrix stays with the CPU's products).
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (gpu, n);
            Ok(Weights { matrix: &l.w, gpu: None })
        }
        #[cfg(feature = "cuda")]
        self.weights_streamed(l, n, gpu)
    }

    /// [`Model::weights`] of a streamed matrix: copied in ahead or now for a prompt, else the CPU's products.
    #[cfg(feature = "cuda")]
    fn weights_streamed<'a>(&'a self, l: &'a Linear, n: usize, gpu: &Arc<Gpu>) -> Result<Weights<'a>> {
        let streaming = self.gpu_forward.as_deref().and_then(|g| g.streaming.as_ref());
        if streaming.is_none_or(|s| n < s.copy_from(l.w.precision())) {
            return Ok(Weights { matrix: &l.w, gpu: None });
        }
        // Copied ahead on the second stream, while a forward call's copies run; else copied now.
        let streaming = streaming.expect("checked above");
        let now = || match l.w.on_gpu()? {
            Some(kernels::gpu::OnGpu::Staged(weights)) => Ok(Some(weights)),
            _ => Ok(None),
        };
        let copy = streaming.copy(gpu, std::ptr::from_ref(&l.w) as usize, &now)?;
        Ok(Weights { matrix: &l.w, gpu: Some(copy.expect("streamed matrices have a GPU kernel")) })
    }
}

/// [`visible`] for each of `positions`, the same runs, found by binary search where the cached positions are in
/// order (they always are: positions in the cache only grow), by [`visible`]'s scan otherwise (which refuses where a
/// run is broken).
///
/// DECISION: [`visible`] scans the cache three times for each token, so a call cost the CPU its tokens times the
/// cache: on a 13,000-token prompt of gemma-4-E2B (two runs a token: the window and the whole) the GPU waited 12 to
/// 18 ms for it before every chunk of 1,024 tokens, growing with the cache, about 14% of the prompt.
pub(super) fn visible_runs(
    cpos: &[usize],
    positions: impl IntoIterator<Item = usize>,
    window: Option<usize>,
    block_end: Option<usize>,
) -> Result<Vec<(usize, usize)>> {
    if !cpos.windows(2).all(|w| w[0] <= w[1]) {
        return positions.into_iter().map(|p| visible(cpos, p, window, block_end)).collect();
    }
    Ok(positions
        .into_iter()
        .map(|pos| {
            // In order, `visible`'s filter keeps cpos[j] <= max(pos, block_end) (a first run) and, with a window,
            // pos < cpos[j] + window (a last run): their overlap; none kept is (0, 0), as `visible` gives.
            let limit = block_end.map_or(pos, |end| end.max(pos));
            let hi = cpos.partition_point(|&p| p <= limit);
            let lo = window.map_or(0, |n_swa| cpos[..hi].partition_point(|&p| p + n_swa <= pos));
            if lo < hi { (lo, hi) } else { (0, 0) }
        })
        .collect())
}

/// The run of cached tokens that token `t` sees: what `Model::attention` filters, as `lo..hi`.
///
/// The filter keeps cached token `j` when `cpos[j] <= pos` (or, in a picture's block, `cpos[j] <= block_end`) and,
/// with a window, `pos - cpos[j] < window`. Positions in the cache only grow, so that is always one unbroken run;
/// the code checks it and refuses otherwise rather than compute something else.
fn visible(cpos: &[usize], pos: usize, window: Option<usize>, block_end: Option<usize>) -> Result<(usize, usize)> {
    let keep = |j: usize| {
        (cpos[j] <= pos || block_end.is_some_and(|end| cpos[j] <= end))
            && window.is_none_or(|n_swa| pos < cpos[j] + n_swa)
    };
    let lo = (0..cpos.len()).find(|&j| keep(j)).unwrap_or(0);
    let hi = (lo..cpos.len()).find(|&j| !keep(j)).unwrap_or(cpos.len());
    if (hi..cpos.len()).any(keep) {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: "the cached positions are not in order, which the GPU attention needs".into(),
        });
    }
    Ok((lo, hi))
}

impl Model {
    /// Turns on the whole forward pass on the GPU (see the module header). Returns false, and changes
    /// nothing, when it cannot be used: a weight matrix other than the experts' is not on the GPU, the
    /// model has llama experts without a gate tensor, its heads are too large, or its norm weights do
    /// not fit. Experts left on the CPU run there, block by block, inside the pass.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    pub fn enable_gpu_forward(&mut self) -> Result<bool> {
        // qwen4exp's hyper-connections, indexers and PLE run on the CPU only (`model::hyper`).
        if self.pass_on_cpu_only() {
            return Ok(false);
        }
        // On an Apple GPU, the families whose every step is ported (`kernels::metal`) alone.
        #[cfg(not(feature = "cuda"))]
        if !self.metal_covers() {
            return Ok(false);
        }
        let output = &self.output.w;
        let Some(gpu) = output.gpu_weights().map(|w| w.gpu()).or(output.streamed_to()).map(Arc::clone) else {
            return Ok(false);
        };
        // Every matrix but the experts' (which may run on the CPU, block by block: `experts_on_gpu`), on this
        // GPU or streamed to it.
        let all_on_gpu = self.matrices_split_mut().0.iter().all(|m| {
            m.gpu_weights().is_some_and(|w| Arc::ptr_eq(w.gpu(), &gpu))
                || m.streamed_to().is_some_and(|g| Arc::ptr_eq(g, &gpu))
        });
        let widest_head = self.config.layers.iter().map(|s| s.d).max().unwrap_or(0);
        let taps = match (&self.config.nemotron, self.config.ssm) {
            (Some(nm), _) => nm.d_conv,
            (None, Some(s)) => s.d_conv,
            (None, None) => self.config.l_cache,
        };
        if !all_on_gpu || widest_head > kernels::gpu::MAX_HEAD || taps > kernels::gpu::MAX_CONV {
            return Ok(false);
        }
        self.gpu_forward = GpuForward::new(self, &gpu)?.map(Arc::new);
        Ok(self.gpu_forward.is_some())
    }

    /// Whether every step of this model's pass is on an Apple GPU yet (`kernels::metal`): blocks of attention (no
    /// per-head gate) and dense feed-forwards, none of the families with parts of their own.
    #[cfg(not(feature = "cuda"))]
    fn metal_covers(&self) -> bool {
        use super::{Ffn, Mixer};
        self.blocks.iter().all(|b| {
            matches!(
                &b.mixer,
                Mixer::Attention { .. } | Mixer::ShortConv(_) | Mixer::Linear(_) | Mixer::Kda(_) | Mixer::Mla(_)
            ) && matches!(b.ffn, Ffn::Dense { .. } | Ffn::Split { .. } | Ffn::Experts { .. })
        })
    }

    /// [`Model::forward`] on the GPU, with the cache's keys and values in GPU memory. The caller has
    /// checked the tokens and the cache's room, and pushed the new positions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_gpu(
        &self,
        g: &GpuForward,
        rows: super::Rows,
        rope4: &[[usize; 4]],
        start: usize,
        cache: &KvCache,
        keep: usize,
        hidden: bool,
        extra_hidden: usize,
        mut hyper_state: Option<&mut crate::model::kv_cache::HyperState>,
        by_block: Option<&ByBlock<'_>>,
    ) -> Result<(Vec<super::Logits>, Vec<super::Logits>)> {
        let c = &self.config;
        let gpu = &g.gpu;
        let n = rope4.len();
        // inkling2_loop: its own pass (`inkling.rs`), on text tokens.
        if let (Some(w), Some(gi)) = (&self.inkling, &g.inkling) {
            let super::Rows::Tokens(tokens) = rows else {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "an inkling2_loop model takes text tokens only".into(),
                });
            };
            if extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "an inkling2_loop model gives no drafter its hidden states".into(),
                });
            }
            #[cfg(feature = "cuda")]
            let _call = self.begin_streaming(g, tokens.len(), by_block)?;
            let rows = self.forward_inkling_gpu(g, gi, w, tokens, start, cache, keep, hidden, by_block)?;
            return Ok((rows, Vec::new()));
        }
        // nemotron_h_moe: its own pass (`nemotron.rs`), on text tokens.
        if let (Some(w), Some(gn)) = (&self.nemotron, &g.nemotron) {
            let super::Rows::Tokens(tokens) = rows else {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a nemotron_h_moe model takes text tokens only".into(),
                });
            };
            if extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a nemotron_h_moe model gives no drafter its hidden states".into(),
                });
            }
            #[cfg(feature = "cuda")]
            let _call = self.begin_streaming(g, tokens.len(), by_block)?;
            let rows = self.forward_nemotron_gpu(g, gn, w, tokens, start, cache, keep, hidden, by_block)?;
            return Ok((rows, Vec::new()));
        }
        // nemochonk: its own pass (`nemochonk.rs`), on text tokens.
        if let (Some(w), Some(gk)) = (&self.nemochonk, &g.nemochonk) {
            let state = hyper_state.expect("the indexers' keys are lent to the GPU pass");
            if extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a nemochonk model gives no drafter its hidden states".into(),
                });
            }
            #[cfg(feature = "cuda")]
            let _call = self.begin_streaming(g, n, by_block)?;
            let rows = self.forward_nemochonk_gpu(g, gk, w, rows, n, start, cache, keep, hidden, state, by_block)?;
            return Ok((rows, Vec::new()));
        }
        // The rows the pass must finish: those whose logits are asked for, and those whose hidden states are.
        let rows_out = keep.max(extra_hidden);
        // A picture's rows are given as they are, without the token embeddings' scales; where something is
        // looked up by token (gemma4's per-layer vectors) they stand as the padding token, id 0, as in `forward`.
        let padding;
        let (tokens, placed) = match rows {
            super::Rows::Tokens(tokens) => (tokens, false),
            super::Rows::Placed { .. } => {
                padding = vec![self.picture_token(); n];
                (&padding[..], true)
            }
        };
        let embd = c.n_embd;
        // A prompt's streamed matrices are copied in ahead of their use ([`Streaming`]); `_call` ends the
        // copies however this call ends.
        #[cfg(feature = "cuda")]
        let _call = self.begin_streaming(g, n, by_block)?;
        // The widest of each size over the blocks, for the working memory; gemma4's blocks differ.
        let widest = |f: fn(&super::config::LayerShape) -> usize| c.layers.iter().map(f).max().unwrap_or(0);
        let (qw, kvw, ff) = (widest(|s| s.q_width()), widest(|s| s.kv_width()), widest(|s| s.n_ff));
        let pos: Vec<usize> = (start..start + n).collect();
        let gemma4 = c.arch == Architecture::Gemma4;

        // The token embeddings, as in `forward`: the table's rows decoded on the GPU (or on the CPU for a format
        // it does not decode), then gemma's scale, the same multiplication there.
        let streams = c.hyper.as_ref().map_or(1, |hy| hy.streams);
        // Read block by block, each part's x is made on its own (below): no buffer holds the whole prompt's.
        let mut x_gpu = gpu.scratch(if by_block.is_some() { 1 } else { n * embd })?;
        // qwen3vl: a picture row's DeepStack features, block j's n rows from j * n * n_embd (`forward`).
        let mut deepstack = None;
        match rows {
            // qwen4exp: every stream of each token (an MTP head's input), or a picture's rows, which every stream begins as
            // (`forward`).
            super::Rows::Placed { values, .. } if self.hyper.is_some() && values.len() != n * embd => {
                self.check_stream_rows(values.len(), n)?;
                x_gpu = gpu.scratch(n * streams * embd)?;
                gpu.upload_f32(values, x_gpu.buffer_mut(), 0)?;
            }
            super::Rows::Tokens(_) if by_block.is_some() => {}
            super::Rows::Tokens(tokens) => gpu.decode_rows(&self.token_embd, tokens, x_gpu.buffer_mut(), 0)?,
            super::Rows::Placed { values, .. } if c.n_deepstack > 0 => {
                let width = c.input_width();
                let rows: Vec<&[f32]> = values.chunks_exact(width).collect();
                let x: Vec<f32> = rows.iter().flat_map(|r| &r[..embd]).copied().collect();
                gpu.upload_f32(&x, x_gpu.buffer_mut(), 0)?;
                let features: Vec<f32> = (1..=c.n_deepstack)
                    .flat_map(|j| rows.iter().flat_map(move |r| &r[j * embd..(j + 1) * embd]))
                    .copied()
                    .collect();
                let mut ds = gpu.scratch(features.len())?;
                gpu.upload_f32(&features, ds.buffer_mut(), 0)?;
                deepstack = Some(ds);
            }
            super::Rows::Placed { values, .. } => gpu.upload_f32(values, x_gpu.buffer_mut(), 0)?,
        }
        let scale_embedded = |x: &mut crate::kernels::gpu::GpuBuffer, n: usize| -> Result<()> {
            // granite's embedding scale, as `forward`.
            if c.embedding_scale != 0.0 && !placed {
                gpu.scale(x, 0, n * embd, c.embedding_scale)?;
            }
            if c.arch.is_gemma() && !placed {
                gpu.scale(x, 0, n * embd, (embd as f32).sqrt())?;
            }
            // muse-glimmer's RMS norm of the token embeddings and of a picture's, with no weight, as `forward`.
            if c.arch.traits().embd_norm {
                let ones = &g.ones.iter().find(|(size, _)| *size == embd).expect("ones of the model width").1;
                gpu.rms_norm_in_place(x, 0, ones, n, embd, c.eps)?;
            }
            Ok(())
        };
        if by_block.is_none() {
            scale_embedded(x_gpu.buffer_mut(), n)?;
        }
        // qwen4exp: the residual is `streams` copies of each token's embedding (`hyper.rs`), which `x_gpu` holds from
        // here on (an MTP head's rows are the streams already).
        let streams_given = matches!(rows, super::Rows::Placed { values, .. } if values.len() != n * embd);
        let in_streams = |x: crate::kernels::gpu::pool::PooledBuffer, n: usize| -> Result<_> {
            if self.hyper.is_none() || streams_given {
                return Ok(x);
            }
            let mut r = gpu.scratch(n * streams * embd)?;
            gpu.copy_cols(x.buffer(), embd, 0, streams, r.buffer_mut(), embd, 0, embd, n * streams, false)?;
            Ok(r)
        };
        if by_block.is_none() {
            x_gpu = in_streams(x_gpu, n)?;
        }
        // gemma4's per-layer vectors (`Model::per_layer_inputs`): the table's rows and their scale the same way,
        // the rest once x is there (below).
        let pl = c.n_embd_per_layer;
        let per_embd = match &self.per_layer_input {
            Some(pli) => {
                let mut e = gpu.scratch(n * c.n_layer * pl)?;
                gpu.decode_rows(&pli.token_embd, tokens, e.buffer_mut(), 0)?;
                gpu.scale(e.buffer_mut(), 0, n * c.n_layer * pl, (pl as f32).sqrt())?;
                Some(e)
            }
            None => None,
        };
        let (q_scale, kq_scale) = self.attention_scales();
        let neox = c.arch.rope_type() == RopeType::Neox;
        let ff_factors = self.freq_factors.as_deref();
        // qwen35 and qwen3vl: IMROPE, from each row's four positions, as in `forward`.
        let table = if c.multi_section_rope() {
            kernels::rope_table_multi(rope4, c.n_rot, c.rope_sections, &self.rope, c.rope_interleaved())
        } else {
            kernels::rope_table(&pos, c.n_rot, &self.rope, ff_factors)
        };
        // The window blocks' table: their own rotated count (gemma4's differs), and in gemma4 no
        // frequency factors, as in `forward`.
        let table_swa = match (0..c.n_layer).find(|&il| c.swa_layers[il]) {
            Some(il) => {
                let factors = if c.arch.traits().swa_freq_factors { ff_factors } else { None };
                kernels::rope_table(&pos, c.layers[il].n_rot, &self.rope_swa, factors)
            }
            None => Vec::new(),
        };
        let cpos = cache.positions().to_vec();
        // A picture's rows see one another in both directions in the window layers (`Model::picture_block_end`).
        let block_end = self.picture_block_end(placed, start, n);
        let ranges = visible_runs(&cpos, pos.iter().copied(), None, None)?;
        let ranges_swa = if table_swa.is_empty() {
            Vec::new()
        } else {
            visible_runs(&cpos, pos.iter().copied(), Some(c.n_swa), block_end)?
        };
        // Window layers kept to their window (`kv_cache::WindowRows`): their row 0 holds token `window_base`, so their
        // runs and their new rows count from there. Every window block reads such a layer (`Model::window_rows`).
        let (window_base, windowed) = match cache.window() {
            Some(w) => (w.base, w.layers.clone()),
            None => (0, Vec::new()),
        };
        // A prompt read block by block: the token in row 0 when each part is run.
        let base_of = |t: usize| match by_block {
            Some(b) => b.moves[b.parts.partition_point(|&(first, _)| first <= t) - 1].2,
            None => window_base,
        };
        let ranges_swa = if window_base == 0 && by_block.is_none() {
            ranges_swa
        } else {
            ranges_swa
                .into_iter()
                .enumerate()
                .map(|(t, run)| (base_of(t), run))
                .map(|(window_base, (lo, hi))| match (lo < hi, lo >= window_base) {
                    (false, _) => Ok((0, 0)),
                    (true, true) => Ok((lo - window_base, hi - window_base)),
                    (true, false) => Err(Error::Unsupported {
                        path: Default::default(),
                        detail: format!(
                            "a window layer's run from token {lo}, before its first row kept ({window_base})"
                        ),
                    }),
                })
                .collect::<Result<Vec<_>>>()?
        };

        // Working memory. `by` holds the products in the matrix kernels' layout before `finish`
        // lays them out, so it takes the widest product (most products are laid out by their own
        // launch, `product_into`; a gated query, a matrix of several projections for few tokens, and a
        // mixture's routers and runs go through `by`).
        let gated_rows = if c.arch.is_qwen35() { 2 * qw } else { qw };
        // Read block by block, the working memory is a part's: every part uses it in turn.
        let (whole, n) = (n, by_block.map_or(n, |b| b.parts.iter().map(|p| p.1).max().unwrap_or(n)));
        // A linear-attention block's projections (qwen35): the joint qkv, z, beta and alpha.
        let (cw, di, hv) = c.ssm.map_or((0, 0, 0), |s| (s.conv_width(), s.d_inner, s.n_v_heads));
        let per_width = if per_embd.is_none() { 0 } else { c.n_layer * pl };
        // The dense feed-forwards' tokens at a time (`Model::gpu_prompt_plan`), which size their buffers; they do
        // not use `by`. Where even 128 do not fit the working memory, the dense ones take 128 at a time all the
        // same (they take as many as `gt` holds); any other feed-forward that writes `gt` (Phi's joint gate and
        // up) takes all `n` at once, so its buffers hold `n`: with 128, an exact call of 1,100 tokens of
        // Phi-4-mini (its scores counted, no flash attention) wrote past them. Sessions plan calls that fit.
        let fallback = if self.dense_feed_forwards() { n.min(128) } else { n };
        let ffn_n = self.ffn_tokens_within(n, start + whole).unwrap_or(fallback).min(n);
        let ffn_by = if self.dense_feed_forwards() { 0 } else { 2 * ff };
        let widest = [gated_rows + 2 * kvw, ffn_by, embd, cw + di + 2 * hv, 3 * c.l_cache.min(1) * embd, per_width]
            .into_iter()
            .max()
            .unwrap_or(0);
        let mut h = gpu.scratch(n * embd)?;
        let mut q = gpu.scratch(n * qw)?;
        let mut k = gpu.scratch(n * kvw)?;
        let mut v = gpu.scratch(n * kvw)?;
        let mut a = gpu.scratch(n * qw)?;
        let mut o = gpu.scratch(n * embd)?;
        let mut gt = gpu.scratch(ffn_n * ff)?;
        let mut up = gpu.scratch(ffn_n * ff)?;
        let mut by = gpu.scratch(n * widest)?;
        let mut gate = gpu.scratch(n * qw)?;
        let mut mixed = gpu.scratch(n * cw)?;
        let mut conv_out = gpu.scratch(n * cw)?;
        let mut z = gpu.scratch(n * di)?;
        let mut beta = gpu.scratch(n * hv)?;
        let mut alpha = gpu.scratch(n * hv)?;
        let mut lin_out = gpu.scratch(n * di)?;
        // bailingmoe3's KDA blocks: the decay factors, one per key channel.
        let kda_width = if c.arch == super::Architecture::BailingMoe3 { di } else { 0 };
        let mut kda_decay = gpu.scratch(n * kda_width)?;
        let mut per_gate = gpu.scratch(n * pl)?;
        // lfm2's convolution block: B, C, X and the convolution's output.
        let sc_width = if c.l_cache > 0 { embd } else { 0 };
        let (mut sc_b, mut sc_c, mut sc_x, mut sc_y) = (
            gpu.scratch(n * sc_width)?,
            gpu.scratch(n * sc_width)?,
            gpu.scratch(n * sc_width)?,
            gpu.scratch(n * sc_width)?,
        );
        // Everything else the CPU prepares goes over in one copy: the cos/sin tables and the
        // attention bounds. A copy costs about as much whatever its size.
        let per_len = if per_embd.is_some() { n * c.n_layer } else { 0 };
        let window_widths = c.kv_widths();
        let mut inputs: Vec<f32> = Vec::with_capacity(table.len() + table_swa.len() + 4 * n + per_len);
        inputs.extend_from_slice(&table);
        inputs.extend_from_slice(&table_swa);
        let bounds_at = inputs.len();
        // The bounds are integers; they travel as their bits in f32 slots.
        inputs.extend(Gpu::attention_bounds(&ranges)?.into_iter().map(f32::from_bits));
        let bounds_swa_at = inputs.len();
        inputs.extend(Gpu::attention_bounds(&ranges_swa)?.into_iter().map(f32::from_bits));
        // Where each block's vector of each token is in the per-layer vectors: [token][block] to [block][token]
        // (`gather_rows`), so that block il's are one run of n * n_embd_per_layer values.
        let per_rows_at = inputs.len();
        if per_embd.is_some() {
            for il in 0..c.n_layer {
                inputs.extend((0..n).map(|t| f32::from_bits((t * c.n_layer + il) as u32)));
            }
        }
        let mut cs = gpu.scratch(inputs.len())?;
        gpu.upload_f32(&inputs, cs.buffer_mut(), 0)?;
        // gemma4's per-layer vectors, the rest of `Model::per_layer_inputs` with the same operations in the
        // same order: per = rms_norm(linear(x, model_proj) * f32(1 / sqrt(n_embd))) * proj_norm, then
        // (per + e) * f32(1 / sqrt(2)), laid out block by block.
        let per_blocks = match (&self.per_layer_input, &g.per_layer, &per_embd) {
            (Some(pli), Some((proj, proj_norm)), Some(per_embd)) => {
                let total = n * c.n_layer * pl;
                let mut per = gpu.scratch(total)?;
                self.linear_on_gpu(gpu, &pli.model_proj, proj, x_gpu.buffer(), n, per.buffer_mut(), 0, 0)?;
                gpu.scale(per.buffer_mut(), 0, total, 1.0 / (c.n_embd as f32).sqrt())?;
                gpu.rms_norm_in_place(per.buffer_mut(), 0, proj_norm, n * c.n_layer, pl, c.eps)?;
                gpu.add(per.buffer_mut(), 0, per_embd.buffer(), 0, total)?;
                gpu.scale(per.buffer_mut(), 0, total, (1.0f64 / 2.0f64.sqrt()) as f32)?;
                let mut blocks = gpu.scratch(total)?;
                gpu.gather_rows(
                    per.buffer(),
                    blocks.buffer_mut(),
                    cs.buffer(),
                    per_rows_at,
                    n * c.n_layer,
                    pl,
                    n * c.n_layer,
                )?;
                Some(blocks)
            }
            _ => None,
        };

        let mut kv = cache.gpu_kv().ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: "the GPU forward pass needs a KV cache in GPU memory".into(),
        })?;
        // A cache emptied since the last call (`KvCache::clear`) starts its recurrent states from zero.
        if kv.stale {
            kv.zero_recurrent()?;
            kv.stale = false;
        }
        // The window of recurrent states (`StateWindow`, speculative decoding): the slot this call's states go to
        // from, where it is open; their copies are written as the steps run.
        // A checkpoint asked for inside this call (`KvCache::checkpoint_within`): after its first `split` tokens,
        // each recurrent step runs in two parts with its state copied between, where the two calls of a prompt
        // cut there ran before (`Session`). The steps of every other kind take all the tokens at once.
        // A model that only reads this cache (a Gemma 4 assistant) leaves its checkpoint to the model it belongs to.
        let asked = if c.reads_only() { None } else { kv.within.take() };
        if self.hyper.is_some() && (kv.types.0.is_quantised() || kv.types.1.is_quantised()) {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "qwen4exp's GPU pass keeps its keys and values in F16 only".into(),
            });
        }
        let split = asked.filter(|&p| p > start && p < start + whole).map(|p| p - start);
        let mut made = match split {
            Some(_) => kv.checkpoint_buffer()?,
            None => None,
        };
        let split = split.filter(|_| made.is_some());
        // qwen4exp's state on the CPU is cut back to the checkpoint after the call (`KvCache::take_checkpoint_within`).
        if let Some(state) = hyper_state.as_deref_mut() {
            state.back_to = split.map(|at| start + at);
        }
        // A call split for a checkpoint keeps no window's states (it closes the window).
        let snap_slot = if split.is_some() || by_block.is_some() {
            kv.window_slot(0, usize::MAX)
        } else {
            kv.window_slot(start, n)
        };
        let (conv_at, matrices_at) = kv.saved_offsets();
        let kv = &mut *kv;

        // qwen4exp's sparse attention on the GPU, where this call has it there.
        let shortest = by_block.map_or(n, |b| b.parts.iter().map(|p| p.1).min().unwrap_or(0));
        let mut qsa_pass = self.qsa_pass(gpu, start, whole, shortest, kv.types)?;
        let mut qsa_later = hyper::QsaLater::new(self.hyper.as_deref(), by_block.is_none());
        let mut ple_pass = hyper::PlePass::default();
        // Whether the last block's second residual, x += o, is still to add (see the end of the loop).
        let mut residual_to_add = false;
        // The tokens still in the pass, and how many before them have left it: all of them and none, until
        // the blocks that only the last `keep` need (`ModelConfig::last_token_from`).
        let (all, mut n, mut skip) = (whole, whole, 0);
        // Each part's x, when there are several; x += o is done at the end of a part's block then, since `o` is the
        // next part's.
        let mut xs = Vec::new();
        if let Some(b) = by_block {
            for &(first, m) in &b.parts {
                let mut x = gpu.scratch(m * embd)?;
                gpu.decode_rows(&self.token_embd, &tokens[first..first + m], x.buffer_mut(), 0)?;
                scale_embedded(x.buffer_mut(), m)?;
                xs.push(in_streams(x, m)?);
            }
        }
        let n_parts = by_block.map_or(1, |b| b.parts.len());
        // A drafter's features (`KvCache::keep_features`), as the CPU pass keeps them: the stream as it enters each
        // block asked for, with the block before's last residual added where it is still to add, copied down. The
        // rows stay in the pass until the last of them is kept.
        let taps = cache.feature_taps().map(|(visits, _)| visits);
        let mut kept: Vec<(usize, Vec<f32>)> = Vec::new();
        for (il, (block, gb)) in self.blocks.iter().zip(&g.blocks).enumerate() {
            // The block before's copies go, and this one's are kept for all its parts.
            #[cfg(feature = "cuda")]
            if by_block.is_some()
                && let Some(s) = &g.streaming
            {
                match by_block {
                    Some(b) => s.next_block(&g.gpu, (b.keep, b.spare))?,
                    None => s.keep_block(None),
                }
            }
            if by_block.is_some_and(|b| b.stop.load(std::sync::atomic::Ordering::Relaxed)) {
                return Ok((Vec::new(), Vec::new()));
            }
            // A prompt's parts go through a block whose experts are copied in half by half: every part through its token
            // mixer, which needs none of them and beside which they arrive, then every part through its experts. A part's
            // mixer reads nothing of another part's feed-forward, so the values are the same. (Not the block that goes on
            // with the last tokens alone, nor those with steps of a few families after the feed-forward.)
            let halves = n_parts > 1
                && Some(il) != c.last_token_from()
                && (matches!(block.ffn, Ffn::Experts { .. }) || block.experts.is_some())
                && block.per_layer.is_none()
                && c.residual_scale == 0.0
                && deepstack.is_none();
            for (second, part) in (0..=usize::from(halves)).flat_map(|s| (0..n_parts).map(move |p| (s == 1, p))) {
                if second {
                    (skip, n) = by_block.expect("parts are a pass's block by block").parts[part];
                    std::mem::swap(&mut x_gpu, &mut xs[part]);
                    let bufs = (&mut x_gpu, &mut h, &mut by, &mut gt, &mut up, &mut o);
                    if self.hyper.is_some() {
                        self.hyper_feed_forward_gpu(gpu, g, block, gb, bufs, n, il, None)?;
                    } else {
                        let (x, h, by, gt, up, o) = bufs;
                        self.feed_forward_on_gpu(gpu, block, gb, x, h, by, gt, up, o, n, il, Begun::Added)?;
                        gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                        if let Some(s) = block.out_scale {
                            gpu.scale(x_gpu.buffer_mut(), 0, n * embd, s)?;
                        }
                    }
                    std::mem::swap(&mut x_gpu, &mut xs[part]);
                    continue;
                }
                if let Some(b) = by_block {
                    (skip, n) = b.parts[part];
                    std::mem::swap(&mut x_gpu, &mut xs[part]);
                    let (from, count, _) = b.moves[part];
                    if count > 0 && windowed.get(il).copied().unwrap_or(false) {
                        let only: Vec<bool> = (0..windowed.len()).map(|l| l == il).collect();
                        kv.move_rows_to_front(&only, &window_widths, from, count)?;
                    }
                }
                // The checkpoint's place among this part's tokens. Where it is the part's first token, the states are
                // copied as the part before left them.
                let split = match split {
                    Some(at) if by_block.is_some() => {
                        if at == skip
                            && skip > 0
                            && let Some((copy, _)) = made.as_mut()
                        {
                            for (state, to) in [(&kv.conv[il], conv_at[il]), (&kv.matrices[il], matrices_at[il])] {
                                if c.is_recurrent(il) && state.len() >= 4 {
                                    gpu.copy_f32(state, 0, copy, to, state.len() / 4)?;
                                }
                            }
                        }
                        (at > skip && at < skip + n).then(|| at - skip)
                    }
                    other => other,
                };
                'part: {
                    if let Some(visits) = &taps
                        && visits.contains(&il)
                    {
                        let mut rows = vec![0.0f32; n * embd];
                        if residual_to_add {
                            let mut sum = gpu.scratch(n * embd)?;
                            gpu.copy_f32(x_gpu.buffer(), 0, sum.buffer_mut(), 0, n * embd)?;
                            gpu.add(sum.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                            gpu.download_f32(sum.buffer(), 0, &mut rows)?;
                        } else {
                            gpu.download_f32(x_gpu.buffer(), 0, &mut rows)?;
                        }
                        kept.push((il, rows));
                    }
                    let tapped = taps.as_ref().is_none_or(|visits| visits.iter().all(|&v| v < il));
                    if Some(il) == c.last_token_from() && n > rows_out && !c.multi_section_rope() && tapped {
                        // The last `rows_out` tokens' x, with the residual still to add, become the pass's rows: copied to
                        // the start of `h`, which then is x.
                        let last = (n - rows_out) * embd;
                        gpu.copy_f32(x_gpu.buffer(), last, h.buffer_mut(), 0, rows_out * embd)?;
                        if std::mem::take(&mut residual_to_add) {
                            gpu.add(h.buffer_mut(), 0, o.buffer(), last, rows_out * embd)?;
                        }
                        std::mem::swap(&mut x_gpu, &mut h);
                        (skip, n) = (n - rows_out, rows_out);
                    }
                    let window = c.swa_layers[il];
                    // The block's own sizes and the cache layer it reads, as in `forward`.
                    let shape = c.layers[il];
                    let (qw, kvw, d) = (shape.q_width(), shape.kv_width(), shape.d);
                    let stores_kv = il < c.n_layer_kv;
                    let source = c.kv_layer(il);
                    // Where this block's new rows go: after the cache's, counted from the window's first row kept.
                    let store_at = if windowed.get(il).copied().unwrap_or(false) {
                        start + skip - base_of(skip)
                    } else {
                        start + skip
                    };
                    // The tables of this block's kind (cos and sin, the tokens' visible runs and their bounds), from
                    // the first token still in the pass.
                    let (cs_at, block_ranges, bounds_at) = if window {
                        (
                            table.len() + skip * (table_swa.len() / all),
                            &ranges_swa[skip..skip + n],
                            bounds_swa_at + 2 * skip,
                        )
                    } else {
                        (skip * (table.len() / all), &ranges[skip..skip + n], bounds_at + 2 * skip)
                    };

                    // h = rms_norm(x) * attn_norm, after the block before's last residual where that is still to add
                    // (`residual_to_add`): the two are one launch then, as inside a block.
                    // k2-horizon's group norm (`residual_norm`) takes the residual in a launch of its own.
                    let groups = c.norm_groups;
                    // qwen4exp: PLE's block, then the mixer in place of the norm (`hyper.rs`); its inject values wait for the
                    // combine after the token mixer.
                    let mut inject_attn = None;
                    if let (Some(hw), Some(gh)) = (&self.hyper, &g.hyper) {
                        let hb = &hw.blocks[il];
                        if let Some(ple) = &hb.ple {
                            let state = hyper_state.as_deref_mut().expect("qwen4exp's state is lent to the GPU pass");
                            let tokens = &tokens[skip..skip + n];
                            match gh.ple.as_ref().filter(|_| qsa_pass.is_some()) {
                                Some(vectors) => {
                                    let ple = (&**hw, ple, vectors);
                                    let (r, end) = (x_gpu.buffer_mut(), start + whole);
                                    self.ple_on_gpu(gpu, &mut ple_pass, ple, r, tokens, end, state)?;
                                }
                                None => self.ple_gpu(gpu, hw, ple, x_gpu.buffer_mut(), tokens, state)?,
                            }
                        }
                        let mut inj = gpu.scratch(n * streams)?;
                        let (r, mix) = (x_gpu.buffer(), &hb.attn);
                        self.hc_mix_gpu(gpu, mix, &gh.blocks[il][0], r, 0, n, h.buffer_mut(), Some(inj.buffer_mut()))?;
                        inject_attn = Some(inj);
                    } else if std::mem::take(&mut residual_to_add) {
                        if groups > 1 {
                            gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                            gpu.rms_norm_groups(
                                x_gpu.buffer(),
                                0,
                                h.buffer_mut(),
                                0,
                                &gb.attn_norm,
                                n,
                                embd,
                                groups,
                                c.eps,
                            )?;
                        } else {
                            gpu.add_rms_norm(
                                x_gpu.buffer_mut(),
                                o.buffer(),
                                h.buffer_mut(),
                                &gb.attn_norm,
                                n,
                                embd,
                                c.eps,
                            )?;
                        }
                    } else {
                        gpu.rms_norm_groups(
                            x_gpu.buffer(),
                            0,
                            h.buffer_mut(),
                            0,
                            &gb.attn_norm,
                            n,
                            embd,
                            groups,
                            c.eps,
                        )?;
                    }
                    let (qkv, attn_out, gated) = match &block.mixer {
                        Mixer::Attention { qkv, attn_out, gated, .. } => (qkv, attn_out, *gated),
                        Mixer::Mla(m) => {
                            let ml = c.mla.expect("a latent-attention block has its sizes");
                            let mut a2 = gpu.scratch(n * c.n_head * ml.d_v)?;
                            self.latent_attention_on_gpu(
                                gpu,
                                m,
                                gb,
                                h.buffer(),
                                &mut a2,
                                n,
                                il,
                                start + skip,
                                kv,
                                kq_scale,
                                (cs.buffer(), cs_at, block_ranges, bounds_at),
                            )?;
                            // bailingmoe3: one sigmoid gate per head on its d_v values (`forward`).
                            if let (Some(hg), Some(ghg)) = (&m.head_gate, &gb.head_gate) {
                                self.linear_on_gpu(gpu, hg, ghg, h.buffer(), n, gate.buffer_mut(), 0, 0)?;
                                gpu.head_gate(a2.buffer_mut(), gate.buffer(), n * c.n_head * ml.d_v, ml.d_v)?;
                            }
                            self.linear_on_gpu(gpu, &m.attn_out, &gb.attn_out, a2.buffer(), n, o.buffer_mut(), 0, 0)?;
                            if halves {
                                gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                                break 'part;
                            }
                            self.feed_forward_on_gpu(
                                gpu,
                                block,
                                gb,
                                &mut x_gpu,
                                &mut h,
                                &mut by,
                                &mut gt,
                                &mut up,
                                &mut o,
                                n,
                                il,
                                Begun::No,
                            )?;
                            residual_to_add = true;
                            break 'part;
                        }
                        Mixer::Linear(la) => {
                            // `Model::linear_attention`, step for step, into `o`.
                            let lin = gb.linear.as_ref().expect("a linear-attention block has its tensors on the GPU");
                            let ssm = c.ssm.expect("qwen35 has the ssm sizes");
                            let (cw, kd, hv, di) =
                                (ssm.conv_width(), ssm.n_k_heads * ssm.d_state, ssm.n_v_heads, ssm.d_inner);
                            // apply_group, so linear_group: always `v * s + b`.
                            let mut hin = FastInput::new(self, h.buffer(), 0, embd, n);
                            for ((l, gl), (dst, width)) in [&la.qkv, &la.gate, &la.beta, &la.alpha]
                                .into_iter()
                                .zip(&gb.qkv)
                                .zip([(&mut mixed, cw), (&mut z, di), (&mut beta, hv), (&mut alpha, hv)])
                            {
                                let s = l.scale.as_ref().map_or(1.0, |s| s[0]);
                                let bias = gl.bias.as_ref();
                                let w = self.weights(l, n)?;
                                product_into(gpu, &mut hin, &w, 0, width, dst.buffer_mut(), 0, width, bias, true, s)?;
                            }
                            gpu.ssm_gates(beta.buffer_mut(), alpha.buffer_mut(), &lin.dt_bias, &lin.a, hv, n * hv)?;
                            let window = kv.window.as_mut();
                            let (conv_snap, matrix_snap) = match (snap_slot, window) {
                                (Some(first), Some(w)) => {
                                    (Some((&mut w.conv[il], first)), Some((&mut w.matrices[il], first)))
                                }
                                _ => (None, None),
                            };
                            if let (Some(at), Some((copy, _))) = (split, made.as_mut()) {
                                gpu.conv_history_at(
                                    mixed.buffer(),
                                    &kv.conv[il],
                                    copy,
                                    conv_at[il],
                                    at - 1,
                                    cw,
                                    ssm.d_conv,
                                )?;
                            }
                            gpu.ssm_conv(
                                mixed.buffer(),
                                &mut kv.conv[il],
                                &lin.conv,
                                conv_out.buffer_mut(),
                                n,
                                cw,
                                ssm.d_conv,
                                true,
                                conv_snap,
                            )?;
                            gpu.l2_norm_rows(conv_out.buffer_mut(), 0, n, ssm.n_k_heads, ssm.d_state, cw, c.eps)?;
                            gpu.l2_norm_rows(conv_out.buffer_mut(), kd, n, ssm.n_k_heads, ssm.d_state, cw, c.eps)?;
                            let fast = self.precision == super::Precision::Fast;
                            let (hk, ds) = (ssm.n_k_heads, ssm.d_state);
                            let (q, a, b) = (conv_out.buffer(), alpha.buffer(), beta.buffer());
                            if let (Some(at), Some((copy, _))) = (split, made.as_mut()) {
                                let state = &mut kv.matrices[il];
                                gpu.gated_delta(
                                    q,
                                    a,
                                    b,
                                    state,
                                    lin_out.buffer_mut(),
                                    at,
                                    hv,
                                    hk,
                                    ds,
                                    cw,
                                    fast,
                                    None,
                                    0,
                                )?;
                                gpu.copy_f32(state, 0, copy, matrices_at[il], hv * ds * ds)?;
                                gpu.gated_delta(
                                    q,
                                    a,
                                    b,
                                    state,
                                    lin_out.buffer_mut(),
                                    n - at,
                                    hv,
                                    hk,
                                    ds,
                                    cw,
                                    fast,
                                    None,
                                    at,
                                )?;
                            } else {
                                let state = &mut kv.matrices[il];
                                gpu.gated_delta(
                                    q,
                                    a,
                                    b,
                                    state,
                                    lin_out.buffer_mut(),
                                    n,
                                    hv,
                                    hk,
                                    ds,
                                    cw,
                                    fast,
                                    matrix_snap,
                                    0,
                                )?;
                            }
                            gpu.rms_norm_in_place(lin_out.buffer_mut(), 0, &lin.norm, n * hv, ssm.d_state, c.eps)?;
                            // qwen4exp's output gate is sigmoid(z), qwen35's silu(z).
                            if la.sigmoid_gate {
                                gpu.sigmoid_mul(lin_out.buffer_mut(), 0, z.buffer(), 0, n * di)?;
                            } else {
                                gpu.silu_mul(lin_out.buffer_mut(), 0, z.buffer(), 0, n * di)?;
                            }
                            self.linear_on_gpu(gpu, &la.out, &gb.attn_out, lin_out.buffer(), n, o.buffer_mut(), 0, 0)?;
                            if let Some(norm) = &gb.post_attn_norm {
                                gpu.rms_norm_in_place(o.buffer_mut(), 0, norm, n, embd, c.eps)?;
                            }
                            if let Some(inj) = inject_attn.take() {
                                if halves {
                                    gpu.hc_combine(x_gpu.buffer_mut(), o.buffer(), inj.buffer(), n, streams, embd)?;
                                    break 'part;
                                }
                                let bufs = (&mut x_gpu, &mut h, &mut by, &mut gt, &mut up, &mut o);
                                self.hyper_feed_forward_gpu(gpu, g, block, gb, bufs, n, il, Some(inj))?;
                                break 'part;
                            }
                            if halves {
                                gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                                break 'part;
                            }
                            self.feed_forward_on_gpu(
                                gpu,
                                block,
                                gb,
                                &mut x_gpu,
                                &mut h,
                                &mut by,
                                &mut gt,
                                &mut up,
                                &mut o,
                                n,
                                il,
                                Begun::No,
                            )?;
                            residual_to_add = true;
                            break 'part;
                        }
                        Mixer::Kda(kda) => {
                            // `Model::kda_attention`, step for step, into `o`.
                            let lin = gb.linear.as_ref().expect("a KDA block has its tensors on the GPU");
                            let ssm = c.ssm.expect("bailingmoe3 has its KDA sizes");
                            let (cw, hs, heads, ds) = (ssm.conv_width(), ssm.d_inner, ssm.n_v_heads, ssm.d_state);
                            // apply_group, so linear_group: always `v * s + b`. Q, K and V side by side in `mixed` (rows
                            // of cw); the decay projection in `kda_decay`, beta in `beta`, the output gate in `z`.
                            let mut hin = FastInput::new(self, h.buffer(), 0, embd, n);
                            let mut product = |l: &Linear,
                                               gl: &GpuLinear,
                                               dst: &mut crate::kernels::gpu::GpuBuffer,
                                               at: usize,
                                               rows: usize,
                                               ld| {
                                let s = l.scale.as_ref().map_or(1.0, |s| s[0]);
                                let w = self.weights(l, n)?;
                                product_into(gpu, &mut hin, &w, 0, rows, dst, at, ld, gl.bias.as_ref(), true, s)
                            };
                            for (i, l) in [&kda.q, &kda.k, &kda.v].into_iter().enumerate() {
                                product(l, &gb.qkv[i], mixed.buffer_mut(), i * hs, hs, cw)?;
                            }
                            product(&kda.f_a, &gb.qkv[3], kda_decay.buffer_mut(), 0, hs, hs)?;
                            product(&kda.beta, &gb.qkv[4], beta.buffer_mut(), 0, heads, heads)?;
                            product(&kda.g_a, &gb.qkv[5], z.buffer_mut(), 0, hs, hs)?;
                            // The decay factor of each key channel, and sigmoid(beta).
                            let lower = c.kda_gate_lower_bound;
                            gpu.kda_gates(
                                kda_decay.buffer_mut(),
                                beta.buffer_mut(),
                                &lin.dt_bias,
                                &lin.a,
                                heads,
                                ds,
                                lower,
                                n * hs,
                                n * heads,
                            )?;
                            let window = kv.window.as_mut();
                            let (conv_snap, matrix_snap) = match (snap_slot, window) {
                                (Some(first), Some(w)) => {
                                    (Some((&mut w.conv[il], first)), Some((&mut w.matrices[il], first)))
                                }
                                _ => (None, None),
                            };
                            if let (Some(at), Some((copy, _))) = (split, made.as_mut()) {
                                gpu.conv_history_at(
                                    mixed.buffer(),
                                    &kv.conv[il],
                                    copy,
                                    conv_at[il],
                                    at - 1,
                                    cw,
                                    ssm.d_conv,
                                )?;
                            }
                            gpu.ssm_conv(
                                mixed.buffer(),
                                &mut kv.conv[il],
                                &lin.conv,
                                conv_out.buffer_mut(),
                                n,
                                cw,
                                ssm.d_conv,
                                true,
                                conv_snap,
                            )?;
                            gpu.l2_norm_rows(conv_out.buffer_mut(), 0, n, heads, ds, cw, c.eps)?;
                            gpu.l2_norm_rows(conv_out.buffer_mut(), hs, n, heads, ds, cw, c.eps)?;
                            let (q, d, b) = (conv_out.buffer(), kda_decay.buffer(), beta.buffer());
                            if let (Some(at), Some((copy, _))) = (split, made.as_mut()) {
                                let state = &mut kv.matrices[il];
                                gpu.gated_delta_kda(q, d, b, state, lin_out.buffer_mut(), at, heads, ds, cw, None, 0)?;
                                gpu.copy_f32(state, 0, copy, matrices_at[il], heads * ds * ds)?;
                                gpu.gated_delta_kda(
                                    q,
                                    d,
                                    b,
                                    state,
                                    lin_out.buffer_mut(),
                                    n - at,
                                    heads,
                                    ds,
                                    cw,
                                    None,
                                    at,
                                )?;
                            } else {
                                let state = &mut kv.matrices[il];
                                gpu.gated_delta_kda(
                                    q,
                                    d,
                                    b,
                                    state,
                                    lin_out.buffer_mut(),
                                    n,
                                    heads,
                                    ds,
                                    cw,
                                    matrix_snap,
                                    0,
                                )?;
                            }
                            gpu.rms_norm_in_place(lin_out.buffer_mut(), 0, &lin.norm, n * heads, ds, c.eps)?;
                            gpu.sigmoid_mul(lin_out.buffer_mut(), 0, z.buffer(), 0, n * hs)?;
                            self.linear_on_gpu(gpu, &kda.out, &gb.attn_out, lin_out.buffer(), n, o.buffer_mut(), 0, 0)?;
                            if halves {
                                gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                                break 'part;
                            }
                            self.feed_forward_on_gpu(
                                gpu,
                                block,
                                gb,
                                &mut x_gpu,
                                &mut h,
                                &mut by,
                                &mut gt,
                                &mut up,
                                &mut o,
                                n,
                                il,
                                Begun::No,
                            )?;
                            residual_to_add = true;
                            break 'part;
                        }
                        Mixer::ShortConv(sc) => {
                            // `Model::short_conv`, step for step, into `o`.
                            let kernels_gpu =
                                gb.short_conv.as_ref().expect("a convolution block has its kernels on the GPU");
                            // Linear::apply, so linear_rows: `v * s + b` only with a scale or a bias.
                            let affine = sc.in_proj.scale.is_some() || sc.in_proj.bias.is_some();
                            let s = sc.in_proj.scale.as_ref().map_or(1.0, |s| s[0]);
                            let bias = gb.qkv[0].bias.as_ref();
                            let (w, mut hin) =
                                (&self.weights(&sc.in_proj, n)?, FastInput::new(self, h.buffer(), 0, embd, n));
                            // One token: the three parts in one launch that lays each out (no `finish`, which took 3
                            // launches a block).
                            let parts = vec![
                                (w, 0, embd, sc_b.buffer_mut(), bias, affine, s),
                                (w, embd, embd, sc_c.buffer_mut(), bias, affine, s),
                                (w, 2 * embd, embd, sc_x.buffer_mut(), bias, affine, s),
                            ];
                            let merged = products_one_merged(gpu, &mut hin, parts)?;
                            let whole = !merged && !hin.lays_out(gpu, w);
                            if whole {
                                self.products_parts(
                                    gpu,
                                    &[(w, 0, 3 * embd)],
                                    h.buffer(),
                                    0,
                                    n * embd,
                                    n,
                                    by.buffer_mut(),
                                )?;
                            }
                            for (part, dst) in
                                [&mut sc_b, &mut sc_c, &mut sc_x].into_iter().enumerate().filter(|_| !merged)
                            {
                                let (to, first) = (dst.buffer_mut(), part * embd);
                                if whole {
                                    gpu.finish(by.buffer(), 0, to, 0, bias, n, embd, first, embd, affine, s)?;
                                } else {
                                    product_into(gpu, &mut hin, w, first, embd, to, 0, embd, bias, affine, s)?;
                                }
                            }
                            // b * xs, the convolution with no activation, then c * y.
                            gpu.mul(sc_b.buffer_mut(), 0, sc_x.buffer(), 0, n * embd)?;
                            let conv_snap = match (snap_slot, kv.window.as_mut()) {
                                (Some(first), Some(w)) => Some((&mut w.conv[il], first)),
                                _ => None,
                            };
                            if let (Some(at), Some((copy, _))) = (split, made.as_mut()) {
                                gpu.conv_history_at(
                                    sc_b.buffer(),
                                    &kv.conv[il],
                                    copy,
                                    conv_at[il],
                                    at - 1,
                                    embd,
                                    c.l_cache,
                                )?;
                            }
                            gpu.ssm_conv(
                                sc_b.buffer(),
                                &mut kv.conv[il],
                                kernels_gpu,
                                sc_y.buffer_mut(),
                                n,
                                embd,
                                c.l_cache,
                                false,
                                conv_snap,
                            )?;
                            gpu.mul(sc_y.buffer_mut(), 0, sc_c.buffer(), 0, n * embd)?;
                            self.linear_on_gpu(
                                gpu,
                                &sc.out_proj,
                                &gb.attn_out,
                                sc_y.buffer(),
                                n,
                                o.buffer_mut(),
                                0,
                                0,
                            )?;
                            // lfm3's post-norm after either mixer, as `forward`.
                            if let Some(norm) = &gb.post_attn_norm {
                                gpu.rms_norm_in_place(o.buffer_mut(), 0, norm, n, embd, c.eps)?;
                            }
                            if halves {
                                gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                                break 'part;
                            }
                            self.feed_forward_on_gpu(
                                gpu,
                                block,
                                gb,
                                &mut x_gpu,
                                &mut h,
                                &mut by,
                                &mut gt,
                                &mut up,
                                &mut o,
                                n,
                                il,
                                Begun::No,
                            )?;
                            residual_to_add = true;
                            break 'part;
                        }
                    };
                    // Q, K and V. qwen35's query rows hold, per head, d query values and then d gate values: `finish`
                    // then lays out the two halves of each head separately.
                    let q_rows = if gated { 2 * qw } else { qw };
                    // Without a gated query, each product writes its results where they belong, affine step included.
                    // With one, the products go to `by`: where the query rows start there, the first row of them, and
                    // how to lay them out.
                    let mut q_done = false;
                    let (q_src_at, q_first, q_affine, q_scale_value, q_bias) = match qkv {
                        // `linear_group`: always `v * s + b`.
                        Qkv::Separate { q: lq, k: lk, v: lv } if !gated => {
                            let sc = |l: &Linear| l.scale.as_ref().map_or(1.0, |s| s[0]);
                            let mut hin = FastInput::new(self, h.buffer(), 0, embd, n);
                            let bq = gb.qkv[0].bias.as_ref();
                            // One token: Q, K and V in one launch where they can share it.
                            let merged = match (lk, lv) {
                                (Some(lk), Some(lv)) if n == 1 => {
                                    let (wq, wk, wv) =
                                        (self.weights(lq, n)?, self.weights(lk, n)?, self.weights(lv, n)?);
                                    let (bk, bv) = (gb.qkv[1].bias.as_ref(), gb.qkv[2].bias.as_ref());
                                    let parts = vec![
                                        (&wq, 0, qw, q.buffer_mut(), bq, true, sc(lq)),
                                        (&wk, 0, kvw, k.buffer_mut(), bk, true, sc(lk)),
                                        (&wv, 0, kvw, v.buffer_mut(), bv, true, sc(lv)),
                                    ];
                                    products_one_merged(gpu, &mut hin, parts)?
                                }
                                _ => false,
                            };
                            if !merged {
                                product_into(
                                    gpu,
                                    &mut hin,
                                    &self.weights(lq, n)?,
                                    0,
                                    qw,
                                    q.buffer_mut(),
                                    0,
                                    qw,
                                    bq,
                                    true,
                                    sc(lq),
                                )?;
                                if let Some(lk) = lk {
                                    let bk = gb.qkv[1].bias.as_ref();
                                    let w = self.weights(lk, n)?;
                                    product_into(gpu, &mut hin, &w, 0, kvw, k.buffer_mut(), 0, kvw, bk, true, sc(lk))?;
                                    match lv {
                                        Some(lv) => {
                                            let (bv, to) = (gb.qkv[2].bias.as_ref(), v.buffer_mut());
                                            let w = self.weights(lv, n)?;
                                            product_into(gpu, &mut hin, &w, 0, kvw, to, 0, kvw, bv, true, sc(lv))?
                                        }
                                        // gemma4 without attn_v: V is K's projection. One token computes it again; for
                                        // many, `finish` of one "token" of n * kvw outputs is a copy.
                                        None if n == 1 => {
                                            let to = v.buffer_mut();
                                            let w = self.weights(lk, n)?;
                                            product_into(gpu, &mut hin, &w, 0, kvw, to, 0, kvw, bk, true, sc(lk))?
                                        }
                                        None => gpu.finish(
                                            k.buffer(),
                                            0,
                                            v.buffer_mut(),
                                            0,
                                            None,
                                            1,
                                            n * kvw,
                                            0,
                                            n * kvw,
                                            false,
                                            1.0,
                                        )?,
                                    }
                                }
                            }
                            q_done = true;
                            (0, 0, true, 1.0, None)
                        }
                        Qkv::Separate { q: lq, k: lk, v: lv } => {
                            // Q, and K and V when the block has them (`forward`'s three cases).
                            // The views must live until the launch: streamed weights are copied in for it.
                            let mut held = vec![(self.weights(lq, n)?, q_rows)];
                            for l in lk.iter().chain(lv.iter()) {
                                held.push((self.weights(l, n)?, kvw));
                            }
                            let parts: Vec<_> = held.iter().map(|(w, rows)| (w, 0, *rows)).collect();
                            self.products_parts(gpu, &parts, h.buffer(), 0, n * embd, n, by.buffer_mut())?;
                            // linear_group: always `v * s + b`.
                            let finish =
                                |gpu: &Gpu,
                                 l: &Linear,
                                 gl: &GpuLinear,
                                 at: usize,
                                 dst: &mut crate::kernels::gpu::GpuBuffer| {
                                    let s = l.scale.as_ref().map_or(1.0, |s| s[0]);
                                    gpu.finish(by.buffer(), at, dst, 0, gl.bias.as_ref(), n, kvw, 0, kvw, true, s)
                                };
                            if let Some(lk) = lk {
                                finish(gpu, lk, &gb.qkv[1], q_rows * n, k.buffer_mut())?;
                                match lv {
                                    Some(lv) => finish(gpu, lv, &gb.qkv[2], (q_rows + kvw) * n, v.buffer_mut())?,
                                    // gemma4 without attn_v: V is K's projection, laid out a second time.
                                    None => finish(gpu, lk, &gb.qkv[1], q_rows * n, v.buffer_mut())?,
                                }
                            }
                            (0, 0, true, lq.scale.as_ref().map_or(1.0, |s| s[0]), gb.qkv[0].bias.as_ref())
                        }
                        Qkv::Fused(fused) => {
                            let held = self.weights(fused, n)?;
                            let w = &held;
                            // linear_rows: `v * s + b` only with a scale or a bias.
                            let affine = fused.scale.is_some() || fused.bias.is_some();
                            let s = fused.scale.as_ref().map_or(1.0, |s| s[0]);
                            let bias = gb.qkv[0].bias.as_ref();
                            let mut hin = FastInput::new(self, h.buffer(), 0, embd, n);
                            // One token: Q, K and V, rows of the one matrix, in one launch that lays each out (no
                            // `finish`), where they can share it.
                            let merged = !gated && n == 1 && {
                                let parts = vec![
                                    (w, 0, qw, q.buffer_mut(), bias, affine, s),
                                    (w, qw, kvw, k.buffer_mut(), bias, affine, s),
                                    (w, qw + kvw, kvw, v.buffer_mut(), bias, affine, s),
                                ];
                                products_one_merged(gpu, &mut hin, parts)?
                            };
                            if merged {
                                q_done = true;
                            } else if gated || !hin.lays_out(gpu, w) {
                                let rows = q_rows + 2 * kvw;
                                self.products_parts(gpu, &[(w, 0, rows)], h.buffer(), 0, n * embd, n, by.buffer_mut())?;
                                gpu.finish(by.buffer(), 0, k.buffer_mut(), 0, bias, n, kvw, q_rows, kvw, affine, s)?;
                                gpu.finish(
                                    by.buffer(),
                                    0,
                                    v.buffer_mut(),
                                    0,
                                    bias,
                                    n,
                                    kvw,
                                    q_rows + kvw,
                                    kvw,
                                    affine,
                                    s,
                                )?;
                            } else {
                                product_into(gpu, &mut hin, w, 0, qw, q.buffer_mut(), 0, qw, bias, affine, s)?;
                                product_into(gpu, &mut hin, w, qw, kvw, k.buffer_mut(), 0, kvw, bias, affine, s)?;
                                product_into(gpu, &mut hin, w, qw + kvw, kvw, v.buffer_mut(), 0, kvw, bias, affine, s)?;
                                q_done = true;
                            }
                            (0, 0, affine, s, bias)
                        }
                    };
                    if gated && n <= GATES_AT_ONCE {
                        // Every head's query and gate laid out in one launch, then the two parted: three launches for the
                        // 2 n_head below, which one token spent 0.4 ms on in Qwen4-35B-A3B's ten attention blocks.
                        let both = 2 * qw;
                        let mut pairs = gpu.scratch(n * both)?;
                        let (from, to) = (by.buffer(), pairs.buffer_mut());
                        gpu.finish(from, q_src_at, to, 0, q_bias, n, both, q_first, both, q_affine, q_scale_value)?;
                        let heads = n * c.n_head;
                        gpu.copy_cols(pairs.buffer(), 2 * d, 0, 1, q.buffer_mut(), d, 0, d, heads, false)?;
                        gpu.copy_cols(pairs.buffer(), 2 * d, d, 1, gate.buffer_mut(), d, 0, d, heads, false)?;
                    } else if gated {
                        for head in 0..c.n_head {
                            let first = q_first + 2 * d * head;
                            gpu.finish(
                                by.buffer(),
                                q_src_at,
                                q.buffer_mut(),
                                head * d,
                                q_bias,
                                n,
                                d,
                                first,
                                qw,
                                q_affine,
                                q_scale_value,
                            )?;
                            gpu.finish(
                                by.buffer(),
                                q_src_at,
                                gate.buffer_mut(),
                                head * d,
                                q_bias,
                                n,
                                d,
                                first + d,
                                qw,
                                q_affine,
                                q_scale_value,
                            )?;
                        }
                    } else if !q_done {
                        gpu.finish(
                            by.buffer(),
                            q_src_at,
                            q.buffer_mut(),
                            0,
                            q_bias,
                            n,
                            qw,
                            q_first,
                            qw,
                            q_affine,
                            q_scale_value,
                        )?;
                    }
                    // gemma4: V divided by its RMS per head, with no weight. Then the query's and the keys' norms; all of
                    // them in one launch (`Gpu::rms_norm_parts`).
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
                    let mut norms: Vec<(&mut crate::kernels::gpu::GpuBuffer, usize, &GpuVec)> = Vec::new();
                    if gemma4 && stores_kv {
                        let ones = &g.ones.iter().find(|(size, _)| *size == d).expect("ones for every head size").1;
                        norms.push((v.buffer_mut(), n * shape.n_head_kv, ones));
                    }
                    // hunyuan-dense's come after RoPE (below).
                    let norm_after_rope = c.arch.traits().qk_norm_after_rope;
                    if !norm_after_rope {
                        if let Some(qn) = &gb.q_norm {
                            norms.push((q.buffer_mut(), n * shape.n_head, qn));
                        }
                        if let Some(kn) = &gb.k_norm {
                            norms.push((k.buffer_mut(), n * shape.n_head_kv, kn));
                        }
                    }
                    if !norms.is_empty() {
                        gpu.rms_norm_parts(&mut norms, d, c.eps)?;
                    }
                    // A quantised cache: Q and K rotated after RoPE, V before it is stored, by a Hadamard transform of each
                    // head's chunks; the output rotated back below. Stored as blocks of 32, read back as F16 for the
                    // attention.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_attn
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-kv-cache.cpp llama_kv_cache::llama_kv_cache: when it rotates
                    let (kt, vt) = kv.types;
                    let (rot_k, rot_v) = (kt.rotation(d, true), vt.rotation(d, false));
                    // Where K and V are both quantised and rotated, the rotations and the stores are one launch (the same
                    // bits; `TENSLIB_ONE_STORE=0` keeps them apart).
                    let together = stores_kv && rot_k > 0 && rot_v > 0 && rot_v <= rot_k && one_store();
                    // And where that launch's chunks are whole heads, RoPE and the query's scale are in it too
                    // (`KvRope`: the same bits; `TENSLIB_ROPE_IN_STORE=0` keeps them apart), unless norms come between.
                    let rope_in_store = together
                        && c.rope_layers[il]
                        && !norm_after_rope
                        && rot_k == d
                        && shape.n_rot.is_multiple_of(2)
                        && shape.n_rot <= d
                        && rope_in_store();
                    // smollm3's every fourth block does not rotate, as in `forward`.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/smollm3.cpp llama_model_smollm3::load_arch_hparams
                    if c.rope_layers[il] && !rope_in_store {
                        if stores_kv {
                            let (hq, hk, rot) = (shape.n_head, shape.n_head_kv, shape.n_rot);
                            gpu.rope_qk(q.buffer_mut(), k.buffer_mut(), cs.buffer(), cs_at, n, hq, hk, d, rot, neox)?;
                        } else {
                            gpu.rope(q.buffer_mut(), 0, cs.buffer(), cs_at, n, shape.n_head, d, shape.n_rot, neox)?;
                        }
                    }
                    // hunyuan-dense normalises K and Q after RoPE, not before, as in `forward`.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/hunyuan-vl.cpp llama_model_hunyuan_vl::graph::graph
                    if norm_after_rope {
                        let mut norms: Vec<(&mut crate::kernels::gpu::GpuBuffer, usize, &GpuVec)> = Vec::new();
                        if let Some(kn) = &gb.k_norm {
                            norms.push((k.buffer_mut(), n * shape.n_head_kv, kn));
                        }
                        if let Some(qn) = &gb.q_norm {
                            norms.push((q.buffer_mut(), n * shape.n_head, qn));
                        }
                        if !norms.is_empty() {
                            gpu.rms_norm_parts(&mut norms, d, c.eps)?;
                        }
                    }
                    if let (Some(s), false) = (q_scale, rope_in_store) {
                        gpu.scale(q.buffer_mut(), 0, n * qw, s)?;
                    }
                    if together {
                        let kvs = &mut *kv;
                        let stores = (&mut kvs.k[il], &mut kvs.v[il]);
                        let (widths, rotations) = ((qw, kvw), (rot_k, rot_v));
                        let rope = rope_in_store.then_some(crate::kernels::gpu::steps::KvRope {
                            cs: cs.buffer(),
                            cs_at,
                            n_rot: shape.n_rot,
                            neox,
                            q_scale,
                        });
                        gpu.kv_rotate_store(
                            q.buffer_mut(),
                            k.buffer(),
                            v.buffer(),
                            stores,
                            store_at,
                            n,
                            widths,
                            rotations,
                            (kt, vt),
                            rope,
                        )?;
                    }
                    if rot_k > 0 && !together {
                        gpu.fwht(q.buffer_mut(), 0, n * qw, rot_k)?;
                        if stores_kv {
                            gpu.fwht(k.buffer_mut(), 0, n * kvw, rot_k)?;
                        }
                    }
                    if rot_v > 0 && stores_kv && !together {
                        gpu.fwht(v.buffer_mut(), 0, n * kvw, rot_v)?;
                    }
                    if stores_kv && !together {
                        let kvs = &mut *kv;
                        let (kd, vd) = (&mut kvs.k[il], &mut kvs.v[il]);
                        if kt.is_quantised() || vt.is_quantised() {
                            for (x, dst, ty) in [(k.buffer(), kd, kt), (v.buffer(), vd, vt)] {
                                if ty.is_quantised() {
                                    gpu.kv_store_quant(x, dst, store_at, n, kvw, ty)?;
                                } else {
                                    gpu.kv_store(x, 0, dst, store_at * kvw, n * kvw)?;
                                }
                            }
                        } else {
                            gpu.kv_store2(k.buffer(), v.buffer(), kd, vd, store_at * kvw, n * kvw)?;
                        }
                    }
                    let source_kvw = c.kv_source_shape(il).kv_width();
                    let cached = block_ranges.iter().map(|&(_, hi)| hi).max().unwrap_or(0);
                    // The least start of the tokens' runs: no attention kernel reads a row before it, so only the rows from it
                    // on are converted (a sliding window's layer converts its window, not the whole cache).
                    let first = block_ranges.iter().filter(|&&(lo, hi)| lo < hi).map(|&(lo, _)| lo).min().unwrap_or(0);
                    // The fast mode's decode kernels read a quantised cache directly where K and V share a type; elsewhere (a
                    // prompt, mixed types) its rows are made F16 first.
                    let fast = self.precision == super::Precision::Fast;
                    let group = shape.n_head / c.kv_source_shape(il).n_head_kv.max(1);
                    let direct = kt.is_quantised() && kt == vt && Gpu::reads_quantised(fast, n, d, group);
                    let k_half = if kt.is_quantised() && !direct {
                        Some(gpu.kv_dequant_half(&kv.k[source], first, cached, source_kvw, kt)?)
                    } else {
                        None
                    };
                    let v_half = if vt.is_quantised() && !direct {
                        Some(gpu.kv_dequant_half(&kv.v[source], first, cached, source_kvw, vt)?)
                    } else {
                        None
                    };
                    // qwen4exp's QSA: the indexer's choice and the attention over the chosen rows, on the CPU (`hyper.rs`).
                    let qsa = self.hyper.as_ref().and_then(|hw| hw.blocks[il].indexer.as_ref());
                    let done = match qsa {
                        Some(indexer) => {
                            let state = hyper_state.as_deref_mut().expect("qwen4exp's state is lent to the GPU pass");
                            let caches = (&kv.k[source], &kv.v[source]);
                            let (hb, qb, sizes) = (h.buffer(), q.buffer(), (il, n, cached));
                            let (a, rope4) = (a.buffer_mut(), &rope4[skip..skip + n]);
                            let norms = g.hyper.as_ref().and_then(|gh| gh.indexers[il].as_ref());
                            match (&mut qsa_pass, norms) {
                                (Some(pass), Some(norms)) => {
                                    let (indexer, at) = ((indexer, norms), (il, start + skip));
                                    let tables = (cs.buffer(), cs_at, bounds_at);
                                    self.qsa_on_gpu(
                                        gpu,
                                        pass,
                                        indexer,
                                        hb,
                                        qb,
                                        caches,
                                        a,
                                        at,
                                        block_ranges,
                                        tables,
                                        state,
                                        kq_scale,
                                    )?
                                }
                                _ => self.qsa_attention_gpu(
                                    gpu,
                                    indexer,
                                    hb,
                                    qb,
                                    caches,
                                    a,
                                    sizes,
                                    rope4,
                                    state,
                                    kq_scale,
                                    &mut qsa_later,
                                )?,
                            }
                        }
                        None => false,
                    };
                    if !done {
                        gpu.attention(
                            q.buffer(),
                            0,
                            k_half.as_ref().map_or(&kv.k[source], |b| b.buffer()),
                            v_half.as_ref().map_or(&kv.v[source], |b| b.buffer()),
                            block_ranges,
                            cs.buffer(),
                            bounds_at,
                            a.buffer_mut(),
                            0,
                            shape.n_head,
                            c.kv_source_shape(il).n_head_kv,
                            d,
                            kq_scale,
                            self.precision == super::Precision::Fast,
                            gb.sinks.as_ref(),
                            if direct { kt } else { Default::default() },
                        )?;
                    }
                    if rot_v > 0 {
                        gpu.fwht(a.buffer_mut(), 0, n * qw, rot_v)?;
                    }
                    if gated {
                        gpu.sigmoid_mul(a.buffer_mut(), 0, gate.buffer(), 0, n * qw)?;
                    }
                    // spark2_5: one sigmoid gate per head, from the block's normed input `h` (`forward`); muse-glimmer: one
                    // for each value of the output.
                    if let (Mixer::Attention { head_gate: Some(hg), .. }, Some(ghg)) = (&block.mixer, &gb.head_gate) {
                        self.linear_on_gpu(gpu, hg, ghg, h.buffer(), n, gate.buffer_mut(), 0, 0)?;
                        if c.arch.traits().head_gate == crate::model::traits::HeadGate::Full {
                            gpu.sigmoid_mul(a.buffer_mut(), 0, gate.buffer(), 0, n * qw)?;
                        } else {
                            gpu.head_gate(a.buffer_mut(), gate.buffer(), n * qw, d)?;
                        }
                    }
                    self.linear_on_gpu(gpu, attn_out, &gb.attn_out, a.buffer(), n, o.buffer_mut(), 0, 0)?;
                    if let Some(norm) = &gb.post_attn_norm {
                        // muse-glimmer's post-norms have an epsilon of their own, as `forward`.
                        let eps = c.arch.traits().post_norm_eps.unwrap_or(c.eps);
                        gpu.rms_norm_in_place(o.buffer_mut(), 0, norm, n, embd, eps)?;
                    }
                    // granite's residual scale on the attention output, then (below) on the feed-forward's, as `forward`.
                    if c.residual_scale != 0.0 {
                        gpu.scale(o.buffer_mut(), 0, n * embd, c.residual_scale)?;
                    }
                    if let Some(inj) = inject_attn.take() {
                        if halves {
                            gpu.hc_combine(x_gpu.buffer_mut(), o.buffer(), inj.buffer(), n, streams, embd)?;
                            break 'part;
                        }
                        let bufs = (&mut x_gpu, &mut h, &mut by, &mut gt, &mut up, &mut o);
                        self.hyper_feed_forward_gpu(gpu, g, block, gb, bufs, n, il, Some(inj))?;
                        break 'part;
                    }
                    if halves {
                        gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                        break 'part;
                    }
                    self.feed_forward_on_gpu(
                        gpu,
                        block,
                        gb,
                        &mut x_gpu,
                        &mut h,
                        &mut by,
                        &mut gt,
                        &mut up,
                        &mut o,
                        n,
                        il,
                        Begun::No,
                    )?;
                    if c.residual_scale != 0.0 {
                        gpu.scale(o.buffer_mut(), 0, n * embd, c.residual_scale)?;
                    }
                    // The block's second residual, x += o, which `feed_forward_on_gpu` leaves to add: at once where
                    // the block has more steps on x, and otherwise with the next block's norm.
                    let adds_features = deepstack.is_some() && il < c.n_deepstack;
                    if block.per_layer.is_some() || block.out_scale.is_some() || adds_features {
                        gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                    } else {
                        residual_to_add = true;
                    }
                    // gemma4's per-layer term and output scale, as `per_layer_output` and `forward`.
                    if let (Some(plb), Some((inp_gate, proj, post_norm))) = (&block.per_layer, &gb.per_layer) {
                        self.linear_on_gpu(
                            gpu,
                            &plb.inp_gate,
                            inp_gate,
                            x_gpu.buffer(),
                            n,
                            per_gate.buffer_mut(),
                            0,
                            0,
                        )?;
                        let gelu = Some((2.0 / std::f32::consts::PI).sqrt());
                        let per = per_blocks.as_ref().expect("gemma4's per-layer vectors, made above");
                        gpu.gate(per_gate.buffer_mut(), 0, per.buffer(), (il * all + skip) * pl, n * pl, gelu)?;
                        self.linear_on_gpu(gpu, &plb.proj, proj, per_gate.buffer(), n, o.buffer_mut(), 0, 0)?;
                        gpu.rms_norm_in_place(o.buffer_mut(), 0, post_norm, n, embd, c.eps)?;
                        gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                    }
                    if let Some(s) = block.out_scale {
                        gpu.scale(x_gpu.buffer_mut(), 0, n * embd, s)?;
                    }
                    // qwen3vl adds the DeepStack features after the block, as in `forward`.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3vl.cpp llama_model_qwen3vl::graph::graph
                    if let Some(ds) = deepstack.as_ref().filter(|_| adds_features) {
                        gpu.add(x_gpu.buffer_mut(), 0, ds.buffer(), il * n * embd, n * embd)?;
                    }
                }
                if by_block.is_some() {
                    if std::mem::take(&mut residual_to_add) {
                        gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
                    }
                    std::mem::swap(&mut x_gpu, &mut xs[part]);
                }
            }
        }
        if let Some(state) = hyper_state {
            match &qsa_pass {
                Some(pass) => self.qsa_pass_done(gpu, pass, state)?,
                None => self.qsa_later_done(gpu, &qsa_later, state)?,
            }
        }
        if let Some(mut last) = xs.pop() {
            std::mem::swap(&mut x_gpu, &mut last);
        }
        if let Some(visits) = &taps {
            // In the drafter's order.
            let features: Vec<Vec<f32>> = visits
                .iter()
                .map(|v| kept.iter().find(|(il, _)| il == v).map(|(_, rows)| rows.clone()).unwrap_or_default())
                .collect();
            let positions: Vec<usize> = (start..start + all).collect();
            cache.push_features(&features, &positions, embd);
        }

        if residual_to_add {
            gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
        }
        // The last `rows_out` tokens through the final norm: the last `keep` for their logits, the last
        // `extra_hidden` for their hidden states (as `forward`).
        let groups = c.norm_groups;
        match (&self.hyper, &g.hyper) {
            // qwen4exp: the head mixer over the streams of the rows out is the output norm.
            (Some(hw), Some(gh)) => {
                self.hc_mix_gpu(gpu, &hw.head, &gh.head, x_gpu.buffer(), n - rows_out, rows_out, h.buffer_mut(), None)?;
            }
            _ => gpu.rms_norm_groups(
                x_gpu.buffer(),
                (n - rows_out) * embd,
                h.buffer_mut(),
                0,
                &g.output_norm,
                rows_out,
                embd,
                groups,
                c.eps,
            )?,
        }
        // The final norm's rows from `first`, one buffer each.
        let rows_of = |first: usize, count: usize| -> Result<Vec<super::Logits>> {
            let mut rows = Vec::with_capacity(count);
            for t in first..first + count {
                let mut row = gpu.scratch(embd)?;
                gpu.copy_f32(h.buffer(), t * embd, row.buffer_mut(), 0, embd)?;
                rows.push(super::Logits::on_gpu(Arc::clone(gpu), row, embd));
            }
            Ok(rows)
        };
        // qwen4exp: a drafter reads the streams after the last block, not the output mixer's rows.
        let extra = if self.hyper.is_some() {
            let width = streams * embd;
            let mut rows = Vec::with_capacity(extra_hidden);
            for t in n - extra_hidden..n {
                let mut row = gpu.scratch(width)?;
                gpu.copy_f32(x_gpu.buffer(), t * width, row.buffer_mut(), 0, width)?;
                rows.push(super::Logits::on_gpu(Arc::clone(gpu), row, width));
            }
            rows
        } else {
            rows_of(rows_out - extra_hidden, extra_hidden)?
        };
        let first = rows_out - keep;
        if hidden {
            // The final norm's rows ([`Model::forward_hidden`]).
            let rows = rows_of(first, keep)?;
            if let (Some(at), Some((copy, reservation))) = (split, made) {
                kv.made = Some((start + at, kv.saved(copy, reservation)));
            }
            gpu.wait()?;
            return Ok((rows, extra));
        }
        let mut logits_gpu = gpu.scratch(keep * c.n_vocab)?;
        self.linear_on_gpu(gpu, &self.output, &g.output, h.buffer(), keep, logits_gpu.buffer_mut(), 0, first * embd)?;
        // Soft-capping, as in `forward`: on the GPU, where it takes no time; on the CPU, the one thread
        // that waits for the download took 9 ms for Gemma's 262,144 logits.
        // muse-glimmer's logit_scale multiplies the logits before the soft cap, as `forward`.
        if c.logit_multiplier != 1.0 {
            gpu.scale(logits_gpu.buffer_mut(), 0, keep * c.n_vocab, c.logit_multiplier)?;
        }
        let cap = c.final_logit_softcapping;
        if cap != 0.0 {
            gpu.softcap(logits_gpu.buffer_mut(), 0, keep * c.n_vocab, cap)?;
        }
        // granite's logit scale, as `forward`.
        if c.logit_scale != 1.0 {
            gpu.scale(logits_gpu.buffer_mut(), 0, keep * c.n_vocab, 1.0 / c.logit_scale)?;
        }
        // Each token's logits in a buffer of their own, where the sampler finds them.
        let mut rows = Vec::with_capacity(keep);
        if keep == 1 {
            rows.push(logits_gpu);
        } else {
            for t in 0..keep {
                let mut row = gpu.scratch(c.n_vocab)?;
                gpu.copy_f32(logits_gpu.buffer(), t * c.n_vocab, row.buffer_mut(), 0, c.n_vocab)?;
                rows.push(row);
            }
        }
        // The checkpoint made inside the call, for `KvCache::take_checkpoint_within`.
        if let (Some(at), Some((copy, reservation))) = (split, made) {
            kv.made = Some((start + at, kv.saved(copy, reservation)));
        }
        // Waits for everything queued above, so that a failure is reported by this call, which undoes the
        // cache's new positions; the logits stay here until something asks for them.
        gpu.wait()?;
        Ok((rows.into_iter().map(|row| super::Logits::on_gpu(Arc::clone(gpu), row, c.n_vocab)).collect(), extra))
    }

    /// [`kernels::cuda::launch_products`], or in the fast mode [`kernels::cuda::launch_products_fast`]: the
    /// same layout either way.
    /// [`Model::launch_products`] for parts of the pass ([`Weights`]): on the GPU when every part's product is
    /// computed there; otherwise every part on the CPU, from one copy of the activations (a part on the GPU
    /// gives the same bits in the exact mode, so the split is for speed only).
    #[allow(clippy::too_many_arguments)]
    fn products_parts(
        &self,
        gpu: &Gpu,
        parts: &[(&Weights, usize, usize)],
        x: &crate::kernels::gpu::GpuBuffer,
        x_at: usize,
        x_len: usize,
        n: usize,
        y: &mut crate::kernels::gpu::GpuBuffer,
    ) -> Result<()> {
        let on_gpu: Option<Vec<_>> =
            parts.iter().map(|(w, first, rows)| Some((w.gpu.as_deref()?, *first, *rows))).collect();
        if let Some(on_gpu) = on_gpu {
            return self.launch_products(&on_gpu, x, x_at, x_len, n, y);
        }
        let mut host = vec![0.0f32; x_len];
        gpu.download_f32(x, x_at, &mut host)?;
        let mut products = Vec::new();
        for (w, first, rows) in parts {
            products.extend(w.matrix.products_on_cpu(&host, n, *first, *rows)?);
        }
        Ok(gpu.upload_f32(&products, y, 0)?)
    }

    fn launch_products(
        &self,
        parts: &[(&kernels::gpu::GpuWeights, usize, usize)],
        x: &crate::kernels::gpu::GpuBuffer,
        x_at: usize,
        x_len: usize,
        n: usize,
        y: &mut crate::kernels::gpu::GpuBuffer,
    ) -> Result<()> {
        match self.precision {
            super::Precision::Fast => Ok(kernels::gpu::launch_products_fast(parts, x, x_at, x_len, n, y)?),
            super::Precision::Exact => Ok(kernels::gpu::launch_products(parts, x, x_at, x_len, n, y)?),
        }
    }

    /// `Linear::apply` on the GPU: the product of `x` (n rows, from its start) with all rows of `l`,
    /// laid out into `dst` from element `dst_at`, `v * s + b` applied only with a scale or a bias, as
    /// `kernels::linear_rows` does.
    #[allow(clippy::too_many_arguments)]
    fn linear_on_gpu(
        &self,
        gpu: &Gpu,
        l: &Linear,
        gl: &GpuLinear,
        x: &crate::kernels::gpu::GpuBuffer,
        n: usize,
        dst: &mut crate::kernels::gpu::GpuBuffer,
        dst_at: usize,
        x_at: usize,
    ) -> Result<()> {
        let mut input = FastInput::new(self, x, x_at, l.w.cols(), n);
        self.linear_on_gpu_from(gpu, l, gl, &mut input, dst, dst_at)
    }

    /// [`Model::linear_on_gpu`] from an input made ready already, which products sharing it make ready once (the
    /// fast mode's packing).
    fn linear_on_gpu_from(
        &self,
        gpu: &Gpu,
        l: &Linear,
        gl: &GpuLinear,
        input: &mut FastInput,
        dst: &mut crate::kernels::gpu::GpuBuffer,
        dst_at: usize,
    ) -> Result<()> {
        let held = self.weights(l, input.n)?;
        let rows = l.w.rows();
        let affine = l.scale.is_some() || l.bias.is_some();
        let s = l.scale.as_ref().map_or(1.0, |s| s[0]);
        product_into(gpu, input, &held, 0, rows, dst, dst_at, rows, gl.bias.as_ref(), affine, s)
    }
}

#[cfg(test)]
mod tests {
    use super::{visible, visible_runs};

    #[test]
    fn the_runs_by_binary_search_are_the_scans() {
        // Positions in order, some repeated (several rows at one position), with and without windows and blocks.
        let mut seed = 7u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        for case in 0..200 {
            let len = next() % 60;
            let mut cpos = Vec::with_capacity(len);
            let mut p = next() % 5;
            for _ in 0..len {
                cpos.push(p);
                p += next() % 3;
            }
            let window = if case % 3 == 0 { None } else { Some(1 + next() % 20) };
            let block_end = if case % 5 == 0 { Some(next() % (p + 3)) } else { None };
            let positions: Vec<usize> = (0..20).map(|_| next() % (p + 5)).collect();
            let want: Vec<(usize, usize)> =
                positions.iter().map(|&q| visible(&cpos, q, window, block_end).unwrap()).collect();
            assert_eq!(visible_runs(&cpos, positions.iter().copied(), window, block_end).unwrap(), want, "{cpos:?}");
        }
        // Out of order: the scan's answer, and its refusal where a run is broken.
        assert!(visible_runs(&[0, 5, 1, 2], [1], None, None).is_err());
        assert_eq!(visible_runs(&[0, 5, 1, 2], [9], None, None).unwrap(), vec![(0, 4)]);
    }

    #[test]
    fn the_visible_run_is_what_the_cpu_filter_keeps() {
        let cpos: Vec<usize> = (0..10).collect();
        assert_eq!(visible(&cpos, 9, None, None).unwrap(), (0, 10));
        assert_eq!(visible(&cpos, 4, None, None).unwrap(), (0, 5));
        assert_eq!(visible(&cpos, 9, Some(3), None).unwrap(), (7, 10));
        assert_eq!(visible(&cpos, 1, Some(5), None).unwrap(), (0, 2));
        // A picture's block (positions 4 to 7): its rows see the block's later rows, and the window still bounds the
        // past, from the query's own position.
        assert_eq!(visible(&cpos, 5, None, Some(7)).unwrap(), (0, 8));
        assert_eq!(visible(&cpos, 5, Some(3), Some(7)).unwrap(), (3, 8));
        assert_eq!(visible(&cpos, 7, Some(2), Some(7)).unwrap(), (6, 8));
        // Positions out of order would not be one run.
        assert!(visible(&[0, 5, 1, 2], 1, None, None).is_err());
    }
}
