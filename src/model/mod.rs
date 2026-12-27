//! # Running a model: the llama, qwen2, qwen3, gemma3, phi3, qwen35, qwen35moe, gemma4, lfm2, lfm2moe and
//! spark2_5 graphs
//!
//! A [`Model`] holds a model's hyperparameters and references to its weights (which stay in the mapped
//! file), and runs its *graph*: the computation that turns token ids into logits for the next token.
//!
//! Each architecture has its own tensors and graph. The llama, qwen2 and qwen3 graphs share one structure:
//!
//! ```text
//!   tokens -> embedding -> for each block:
//!                            h = rms_norm(x) * attn_norm
//!                            q, k, v = linear(h)          (+ per-head RMSNorm of q, k: qwen3)
//!                            rope(q), rope(k)             (NORM pairs: llama; NEOX: qwen2, qwen3)
//!                            x += attn_out(attention(q, cached k, v))
//!                            h = rms_norm(x) * ffn_norm
//!                            x += ffn_down(silu(ffn_gate(h)) * ffn_up(h))      (or experts: llama)
//!                       -> rms_norm * output_norm -> output (or token_embd when tied) -> logits
//! ```
//!
//! gemma3 keeps that structure and changes the details:
//!
//! ```text
//!   tokens -> embedding * sqrt(n_embd) -> for each block:
//!                            h = rms_norm(x) * attn_norm
//!                            q, k, v = linear(h);  per-head RMSNorm of q, k
//!                            rope(q), rope(k)      (NEOX; window layers use their own base)
//!                            q *= 1/sqrt(d)        (the query is scaled, the scores are not)
//!                            a = attn_out(attention(q, cached k, v))   (window layers: the last
//!                                                                       n_swa positions only)
//!                            x += rms_norm(a) * post_attention_norm
//!                            h = rms_norm(x) * ffn_norm
//!                            f = ffn_down(gelu(ffn_gate(h)) * ffn_up(h))
//!                            x += rms_norm(f) * post_ffw_norm
//!                       -> rms_norm * output_norm -> token_embd (tied) -> logits (soft-capped if set)
//! ```
//!
//! phi3 is the llama structure with three changes: Q, K and V come from
//! one fused projection; the query is scaled after RoPE, as in gemma3; and the feed-forward has one up
//! projection of `2 * n_ff` rows whose first half gates the second:
//!
//! ```text
//!   u = ffn_up(h);   x += ffn_down(silu(u[first half]) * u[second half])
//! ```
//!
//! qwen35 (Qwen 3.5) has two kinds of block. Every few blocks one is
//! qwen3's attention with an output gate: the query projection is twice as wide, and the second half
//! of each head, through a sigmoid, multiplies the attention output. The others are linear attention,
//! which keeps a recurrent state in the cache instead of keys and values:
//!
//! ```text
//!   mixed = attn_qkv(h)          conv over the last 3 rows and this batch's -> silu -> q, k (l2-normed), v
//!   z, beta, alpha = attn_gate(h), sigmoid(ssm_beta(h)), ssm_alpha(h)
//!   g = softplus(alpha + ssm_dt) * ssm_a                                            the log decay per head
//!   for each token, each value head:  S *= exp(g);  S += k (beta (v - k S));  o = q S / sqrt(d_state)
//!   x += ssm_out(rms_norm(o) * ssm_norm * silu(z))
//! ```
//!
//! qwen35moe is qwen35 with a mixture of experts in place of the dense feed-forward: 8 of 256 routed
//! experts per token (softmax router, weights renormalised, as llama's), plus a shared expert whose
//! output is scaled by `sigmoid(h . ffn_gate_inp_shexp)`, one value per token.
//!
//! Its RoPE is the interleaved multi-section kind; for text every rotated pair reads the token's
//! position, which makes it NEOX over the first `n_rot` values (`kernels::rope_table_multi`).
//!
//! qwen3next (Qwen3-Next) is qwen35moe's graph, block for block, with four differences: plain NEOX RoPE over
//! `n_rot` values, which for text is the table above; beta and alpha in one
//! tensor `ssm_ba`; value head `h` reading key head `h / r` where qwen35's reads `h % n_k_heads`; and, in older files,
//! an `ssm_in` that is refused. `Loader::qwen3next_linear` takes the first three into the weights (the key heads
//! repeated for the value heads), so that the step is the same as qwen35's. The rest is as for qwen35moe: the linear
//! step in float32 as one fused operation, the gated full-attention block, the order inside a block and the norm
//! before the feed-forward, the routed experts and the gated shared expert, and the routing near-ties that may part
//! two correct implementations by more than rounding (see below).
//!
//! gemma4 (Gemma 4) is gemma3 with these changes:
//!
//! ```text
//!   before the blocks:  per[t, il] = (norm(per_layer_model_proj(x) / sqrt(n_embd)) * per_layer_proj_norm
//!                                     + per_layer_token_embd[token] * sqrt(n_embd_per_layer)) / sqrt(2)
//!   in each block:      its own head count, KV head count, head size (window blocks smaller) and
//!                       feed-forward width; V RMS-normed with no weight; neither the query nor the
//!                       scores scaled; full blocks rotate with rope_freqs.weight's factors
//!                       the last shared_kv_layers blocks compute a query only and read the K and V of
//!                       an earlier block of their kind
//!   after the feed-forward:  x += norm(proj(gelu(inp_gate(x)) * per[:, il])) * post_norm
//!                            x *= layer_output_scale
//! ```
//!
//! lfm2 (LFM2) mixes qwen3's attention blocks with short-convolution
//! blocks, a block being a convolution when its `head_count_kv` entry is 0. Every block ends in the
//! same SwiGLU feed-forward:
//!
//! ```text
//!   b, c, xs = shortconv.in_proj(h)                     three parts of n_embd
//!   y = conv over the last l_cache - 1 rows of b * xs and this batch's (no bias, no activation)
//!   x += shortconv.out_proj(c * y)
//! ```
//!
//! lfm2moe is lfm2 with, from block `leading_dense_block_count` on, a mixture of experts in place of
//! the feed-forward: sigmoid scores (as `expert_gating_func` says), the experts chosen on the scores
//! plus a per-expert selection bias, weighted by the scores alone.
//!
//! spark2_5 (Spark X2.5) is the llama structure with a fused QKV and
//! no Q or K norm, gemma3's sliding window (window blocks with their own RoPE base and rotated count),
//! a GELU feed-forward, and one more gate:
//!
//! ```text
//!   a = attention(...);   a[head] *= sigmoid(attn_gate(h))[head]     one value per head, from h
//! ```
//!
//! Only the logits of the last token are computed; each token's logits depend only on its own row, so leaving the
//! others out changes nothing.
//!
//! A Hugging Face directory is first described in the same GGUF terms by [`hf_checkpoint`], so the
//! graphs and the tensor lookup below have one form of input.
//!
//! Weights are used in their stored dtype and dequantised to float row by row, with the activations kept in
//! float. This is the exact product, and the one tenslib implements: the activations are not first packed to Q8_0,
//! Q8_1 or Q8_K (an approximation) before a product with F16, BF16 or quantised weights.

//! ## Where the architectures differ
//!
//! - Every tensor has exactly the shape its hyperparameters give it (`Loader::optional_matrix`); expert tensors
//!   take the place of dense ones when expert_count is above 0.
//! - qwen2's graph applies the feed-forward's `.scale` tensors. So do lfm2's and lfm2moe's.
//! - qwen3's Q and K norms run per head, before RoPE, with the block's epsilon.
//! - gemma3: the embedding scale, the query scale and its 62-block exception, the sliding window and its RoPE
//!   base, the GELU feed-forward, the two post-norms, and the soft-capping of the logits, each noted where it is
//!   done in [`Model::forward`].
//! - qwen35, qwen35moe: the linear-attention step, the gated query, and the norm before the feed-forward, noted
//!   where they are done; the routed experts, the shared expert and the fused gate and up tensor.
//! - Routing near-ties (qwen35moe, qwen3next, qwen3moe, lfm2moe, flint, mellum): two experts whose router scores
//!   are within float32 rounding at the cut may be chosen differently by two implementations, both correctly; the
//!   results then part by much more than rounding. Nothing is done about it; a comparison with another
//!   implementation on such a prompt is not evidence of an error.
//! - granite: its four multipliers, noted where each is applied in [`Model::forward`]; granite loads as llama
//!   does (`Architecture::is_llama_like`) and reads no vision input. smollm3: no RoPE in every fourth block
//!   (`ModelConfig::rope_layers`).
//! - lfm3 keeps lfm2's convolution state and the attention cache; its gate per head is spark2_5's with its scale;
//!   its full blocks divide their frequencies by rope_freqs (the 1e30 factors leave their pairs practically
//!   unrotated) and
//!   its window blocks their own base with no factors; the post-attention norm follows either mixer.
//! - k2-horizon: the group RMS norms of the residual stream (`residual_norm`).
//! - flint: RoPE by attention.rope_pattern (`ModelConfig::rope_layers`), windows by the pattern, and gpt-oss's
//!   sinks in every block; deepseek2's experts with one ungated shared expert after the leading dense blocks;
//!   routing near-ties as above.
//! - mellum: the window blocks' plain RoPE and the full blocks' YaRN (`rope_swa`); routing near-ties as above.
//! - phi3: the split feed-forward and the query scale; the long or short RoPE factors are chosen by the context
//!   size the model is built for ([`Model::from_canonical`]).
//! - gemma4: the attention details, the per-layer embeddings, the order inside a block and the window, noted where
//!   they are done. As for gemma3, GELU is its formula in f32, not a table of F16 values.
//! - lfm2, lfm2moe: the convolution block and the order inside a block, noted where they are done; lfm2moe's
//!   experts are chosen on score plus selection bias and weighted by the score.
//! - qwen3moe: the shapes as qwen3's (`Architecture::shape_rule`); the routing weights always renormalised over
//!   the chosen experts, with the floor on the sum (`Model::route`), expert_weights_scale not read; full attention
//!   with scale 1/sqrt(d) and experts in every block, with no shared expert.
//! - deepseek2: multi-head latent attention, from `attn_kv_b` (decompressed) or in absorbed form (`attn_k_b`,
//!   `attn_v_b`), one cached row per token (`Model::latent_attention`); YaRN's magnitude in the attention scale
//!   (`Model::attention_scales`); routing on biased scores with groups, weighted by the unbiased scores
//!   (`Model::route`).
//! - gpt-oss: every bias, the sinks and output.weight are required; experts chosen by the biased router logits,
//!   weighted by the softmax over the chosen ones (`Model::route`), each expert's biases added after its products
//!   (`Model::moe`); scores scaled by 1 / sqrt(rope.dimension_count) (d, which equals it), each head's sink in the
//!   softmax (`kernels::softmax_with_sink`), window blocks on the window.
//! - spark2_5: the head gate and the RoPE of each kind of block, noted where they are done. GELU is its tanh
//!   formula in f32; neither a table of F16 values nor the publisher's exact GELU.
//! - gemma4's mixture-of-experts block (26B A4B): the dense feed-forward kept as a shared expert, the router on its
//!   own normed input, GELU experts, the two branch norms (`Model::gemma4_moe`, `Model::feed_forward`).
//! - Every expert sum adds `(y * sc) * we`: the expert's output times its down scale, then times its weight, in
//!   that order.

// Against llama.cpp, for maintainers: it applies qwen2's feed-forward .scale tensors from 7bcbc04fbf47 (at
// 6050b467c07a it did not). Its CPU products pack the activations to Q8_0, Q8_1 or Q8_K, so on F16, BF16 and
// quantised files the logits agree within a tolerance and not bit for bit. flint on a Q4_K_M file parts from it by
// up to 2.6 (on the first five blocks dequantised to F32, within 0.004); mellum on a BF16 file by about 1 (in F32
// within 0.005). Its F16 rounding of gemma4 26B A4B's attention is not reproduced, so the differences there are
// larger than for other models. GELU's F16 table is not what limits the agreement for gemma3 and gemma4.

/// The name of a GGUF file's `general.file_type` code, the main number format of its weights, without its
/// `MOSTLY_` (`"Q4_K_M"`, `"F16"`); `None` for a code with no name. Individual tensors may be
/// in other formats.
#[must_use]
pub fn file_type_name(code: u64) -> Option<&'static str> {
    crate::generated::file_types::LLAMA_FTYPES
        .iter()
        .find(|(c, _)| u64::from(*c) == code)
        .map(|(_, name)| name.trim_start_matches("MOSTLY_"))
}

mod assistant;
mod attention;
pub mod config;
mod deepseek4;
mod dflash;
mod ffn;
mod glm5;
#[cfg(gpu)]
mod gpu;
#[cfg(feature = "cuda")]
pub(crate) use gpu::by_block::ReadByBlock;
mod hadamard;
pub(crate) mod nemochonk;
pub(crate) mod nemotron_h;
// Reading a Hugging Face directory as llama.cpp's converter would describe it: used when a model is opened.
#[doc(hidden)]
pub mod hf_checkpoint;
mod hyper;
mod inkling;
pub mod kv_cache;
mod load;
mod mtp;
mod placement;
#[cfg(feature = "cuda")]
pub(crate) use placement::expert_store_room;
pub(crate) mod recurrent;
mod traits;

use std::path::Path;

use crate::canonical::CanonicalFile;
use crate::error::{Error, Result};
#[cfg(gpu)]
use crate::kernels::gpu::steps::*;
use crate::kernels::{self, Matrix, RopeParams};
#[doc(hidden)]
pub use assistant::Assistant;
use config::{Architecture, DenseGate, ModelConfig, RopeScaling};
#[doc(hidden)]
pub use dflash::{Dflash, DflashCache, Dspark, DsparkCache};
use kv_cache::KvCache;
#[doc(hidden)]
pub use mtp::MtpHead;
use traits::{FinalNorm, HeadGate, OutBias, Output, PostNorms, SwaRope};

/// The floor under the sum of selected expert weights before renormalising: 6.103515625e-5, which is exactly
/// 2^-14.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
const MOE_WEIGHT_FLOOR: f32 = 1.0 / 16384.0;

/// Queries per task of the CPU's attention ([`Model::attention`]).
const ATTENTION_QUERIES: usize = 16;

/// A weight with its optional bias and `.scale`.
#[derive(Debug, Clone)]
struct Linear {
    w: Matrix,
    bias: Option<Vec<f32>>,
    /// Shape [1] for an ordinary weight, [n_expert] for an expert tensor.
    scale: Option<Vec<f32>>,
}

impl Linear {
    fn apply(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        kernels::linear(x, n, &self.w, self.bias.as_deref(), self.scale.as_ref().map(|s| s[0]))
    }

    fn part(&self) -> kernels::LinearPart<'_> {
        (&self.w, self.bias.as_deref(), self.scale.as_ref().map(|s| s[0]))
    }
}

/// Applies several linears to the same input in one parallel pass (see [`kernels::linear_group`]).
fn apply_group<const N: usize>(x: &[f32], n: usize, parts: [&Linear; N]) -> Result<[Vec<f32>; N]> {
    let outputs = kernels::linear_group(x, n, &parts.map(Linear::part))?;
    Ok(outputs.try_into().expect("one output per part"))
}

/// The attention projections: separate Q, K, V, or one fused QKV.
///
/// As with [`Ffn`], there is one per block, so the size difference between the variants does not
/// matter.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum Qkv {
    /// `k` is `None` in a block that stores no K or V (gemma4's shared-KV blocks); `v` is also `None`
    /// when the file has no attn_v and V is the K projection (gemma4).
    Separate {
        q: Linear,
        k: Option<Linear>,
        v: Option<Linear>,
    },
    Fused(Linear),
}

/// The feed-forward part of a block.
///
/// The two variants differ in size, but there is one per block, so boxing the larger would only add
/// an indirection.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense {
        gate: Linear,
        up: Linear,
        down: Linear,
    },
    /// phi3: `up` has `2 * n_ff` rows; the first half of its output gates the second.
    Split {
        up: Linear,
        down: Linear,
    },
    Experts {
        router: Matrix,
        /// gpt-oss: `ffn_gate_inp.bias`, added to the router's logits.
        router_bias: Option<Vec<f32>>,
        gate: Option<Linear>,
        /// The up rows; with `fused`, each expert's gate rows and then its up rows (qwen35moe's
        /// `ffn_gate_up_exps`).
        up: Linear,
        down: Linear,
        fused: bool,
        /// qwen35moe's shared expert, gated per token.
        shared: Option<Box<SharedExpert>>,
        /// lfm2moe's `exp_probs_b.bias`: added to the scores for choosing the experts only.
        selection_bias: Option<Vec<f32>>,
    },
}

/// The shared expert of qwen35moe: a SiLU feed-forward over the same input as the routed experts,
/// multiplied by `sigmoid(h . gate_inp)`, one value per token.
#[derive(Debug, Clone)]
struct SharedExpert {
    /// `ffn_gate_inp_shexp`: `n_embd` values; deepseek2's shared experts have none and are added as they
    /// are.
    gate_inp: Option<Vec<f32>>,
    gate: Linear,
    up: Linear,
    down: Linear,
}

/// How a block mixes information between tokens.
///
/// The variants differ in size, but there is one per block, so boxing the larger would only add an
/// indirection.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum Mixer {
    /// Attention over the KV cache.
    Attention {
        qkv: Qkv,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        attn_out: Linear,
        /// qwen35: the query projection is twice as wide, and its second half of each head gates the
        /// attention output.
        gated: bool,
        /// spark2_5: `attn_gate`, one value per query head from the block's normed input; its sigmoid
        /// multiplies that head's attention output.
        head_gate: Option<Linear>,
        /// gpt-oss: `attn_sinks`, one logit per query head that joins the softmax.
        sinks: Option<Vec<f32>>,
    },
    /// qwen35's linear attention (a gated delta net), with a recurrent state in place of a KV cache.
    Linear(LinearAttention),
    /// lfm2's short convolution, with the last few convolution inputs as its state.
    ShortConv(ShortConv),
    /// deepseek2's multi-head latent attention.
    Mla(Box<Mla>),
    /// bailingmoe3's KDA block: linear attention whose state decays per key channel.
    Kda(Box<Kda>),
}

/// The tensors of a bailingmoe3 KDA block. Its projections take no bias and no scale.
#[derive(Debug, Clone)]
struct Kda {
    /// `attn_q`, `attn_k`, `attn_v`: `n_head * d_kda` rows each.
    q: Linear,
    k: Linear,
    v: Linear,
    /// `ssm_conv1d_q`, `_k` and `_v`: a kernel of `d_conv` taps per channel, the last on the current token, joined
    /// in Q, K, V order. Each channel's convolution is its own, so the three are one convolution over the rows
    /// [Q, K, V] side by side, as qwen35's over its joint projection (`conv_window`).
    conv: Vec<f32>,
    /// `ssm_f_a`: the decay projection, `n_head * d_kda` rows.
    f_a: Linear,
    /// `ssm_dt.bias`: added to the decay projection, `n_head * d_kda` values.
    dt_bias: Vec<f32>,
    /// `ssm_a`: exp(A_log), one positive multiplier of the decay logits per head.
    a: Vec<f32>,
    /// `ssm_beta`: one beta logit per head.
    beta: Linear,
    /// `ssm_g_a`: the output gate, `n_head * d_kda` rows.
    g_a: Linear,
    /// `ssm_norm.weight`: the RMS norm of each head's output, `d_kda` values shared by the heads.
    norm: Vec<f32>,
    /// `attn_output`.
    out: Linear,
}

/// The tensors of deepseek2's multi-head latent attention.
#[derive(Debug, Clone)]
struct Mla {
    /// With query compression, `attn_q_a` and the weight of its norm; `q` is then `attn_q_b`.
    q_a: Option<(Linear, Vec<f32>)>,
    /// `attn_q`, or `attn_q_b` after `q_a`: `n_head * d_k` rows.
    q: Linear,
    /// `attn_kv_a_mqa`: the latent (the first `kv_lora_rank` rows) and the shared rotated key part.
    kv_a: Linear,
    /// `attn_kv_a_norm`: the latent's norm weight.
    kv_a_norm: Vec<f32>,
    /// How keys and values come from the latent.
    kv: MlaKv,
    /// `attn_output`.
    attn_out: Linear,
    /// bailingmoe3: `attn_gate`, one value per head from the block's normed input; its sigmoid multiplies that
    /// head's output after `attn_v_b`. `None` for deepseek2.
    head_gate: Option<Linear>,
}

/// The tensors of an lfm2 convolution block.
#[derive(Debug, Clone)]
struct ShortConv {
    /// `shortconv.in_proj`: B, C and X, `n_embd` rows each, in that order.
    in_proj: Linear,
    /// `shortconv.conv.weight`: `n_embd` kernels of `l_cache` taps, row-major; the last tap multiplies
    /// the current token.
    conv: Vec<f32>,
    /// `shortconv.out_proj`.
    out_proj: Linear,
}

/// The keys and values of deepseek2's attention, from the latent.
#[derive(Debug, Clone)]
enum MlaKv {
    /// `attn_kv_b`, a file without the MLA keys: per head, `d_nope` key rows then `d_v` value rows; keys
    /// and values are decompressed and attended to by every head (the graph's "older files" branch).
    Decompressed(Linear),
    /// `attn_k_b` and `attn_v_b`, an MLA file: per head, `kv_lora_rank` rows of `d_nope` and `d_v` rows of
    /// `kv_lora_rank` (the absorbed form of the attention).
    Absorbed {
        /// `attn_k_b`: `n_head * kv_lora_rank` rows of `d_nope` values.
        k_b: Matrix,
        /// `attn_v_b`: `n_head * d_v` rows of `kv_lora_rank` values.
        v_b: Matrix,
    },
}

/// The tensors of a linear-attention block (qwen35's gated delta net).
#[derive(Debug, Clone)]
struct LinearAttention {
    /// `attn_qkv`: the joint Q, K, V projection, `ssm.conv_width()` rows.
    qkv: Linear,
    /// `attn_gate`: the output gate z, `d_inner` rows.
    gate: Linear,
    /// `ssm_beta`, `ssm_alpha`: one value per value head and token.
    beta: Linear,
    alpha: Linear,
    /// `ssm_dt.bias`: added to alpha before softplus.
    dt_bias: Vec<f32>,
    /// `ssm_a`: -exp(A_log), multiplies the softplus to give the log decay.
    a: Vec<f32>,
    /// `ssm_conv1d.weight`: `conv_width` kernels of `d_conv` taps, row-major; the last tap multiplies
    /// the current token.
    conv: Vec<f32>,
    /// `ssm_norm.weight`: RMSNorm weight over each value head's output.
    norm: Vec<f32>,
    /// `ssm_out`: back to the model width.
    out: Linear,
    /// qwen4exp: the output gate is `sigmoid(z)`, not `silu(z)`.
    sigmoid_gate: bool,
}

#[derive(Debug, Clone)]
struct Block {
    attn_norm: Vec<f32>,
    mixer: Mixer,
    /// gemma3, gemma4: applied to the attention output before it joins the residual.
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
    /// gemma3, gemma4: applied to the feed-forward output before it joins the residual.
    post_ffn_norm: Option<Vec<f32>>,
    /// gemma4: the block's use of the per-layer token embedding, after the feed-forward.
    per_layer: Option<PerLayerBlock>,
    /// gemma4: `layer_output_scale`, which multiplies the block's output.
    out_scale: Option<f32>,
    /// gemma4's mixture of experts beside the dense feed-forward (26B A4B), when the block has a router.
    experts: Option<Box<Gemma4Experts>>,
}

/// The tensors of a gemma4 mixture-of-experts block. The
/// dense feed-forward stays, as a shared expert.
#[derive(Debug, Clone)]
struct Gemma4Experts {
    /// `ffn_gate_inp`: the router, `n_expert` rows.
    router: Matrix,
    /// `ffn_gate_inp.scale`: `n_embd` values that multiply the router's input.
    router_scale: Vec<f32>,
    /// `pre_ffw_norm_2`: the experts' input norm.
    pre_norm: Vec<f32>,
    /// `post_ffw_norm_1`, `post_ffw_norm_2`: the norms of the dense branch's and the experts' outputs.
    post_norm_1: Vec<f32>,
    post_norm_2: Vec<f32>,
    /// `ffn_gate_exps`, absent when `ffn_gate_up_exps` holds both.
    gate: Option<Linear>,
    /// `ffn_up_exps`, or the fused `ffn_gate_up_exps` with the up tensor's scale.
    up: Linear,
    /// `ffn_down_exps`, with its per-expert `.scale`.
    down: Linear,
    fused: bool,
}

/// gemma4's per-layer token embedding, before the first block: a second table
/// with a small vector per token and block, mixed with a projection of the token's embedding.
#[derive(Debug, Clone)]
struct PerLayerInput {
    /// `per_layer_token_embd`: per token, `n_layer` vectors of `n_embd_per_layer` values.
    token_embd: Matrix,
    /// `per_layer_model_proj`: from the scaled token embedding to `n_layer * n_embd_per_layer`.
    model_proj: Linear,
    /// `per_layer_proj_norm`: the RMSNorm weight of each projected vector.
    proj_norm: Vec<f32>,
}

/// The tensors with which a gemma4 block adds its per-layer vector to its output.
#[derive(Debug, Clone)]
struct PerLayerBlock {
    /// `inp_gate`: `n_embd` to `n_embd_per_layer`.
    inp_gate: Linear,
    /// `proj`: back to `n_embd`.
    proj: Linear,
    /// `post_norm`.
    post_norm: Vec<f32>,
}

/// A loaded model, ready to run.
#[derive(Debug, Clone)]
pub struct Model {
    config: ModelConfig,
    token_embd: Matrix,
    blocks: Vec<Block>,
    output_norm: Vec<f32>,
    output: Linear,
    /// `cls.output` of a decoder that reranks (Qwen3-Reranker): the classification head that rank pooling applies to the
    /// last token's row, `n_out` rows of `n_embd` (the "yes" row, then the "no" row).
    cls_output: Option<Linear>,
    /// The file's chat template named `rerank` (`tokenizer.chat_template.rerank`), with `{query}` and `{document}` to
    /// fill: how a decoder that reranks (Qwen3-Reranker) is given a pair.
    rerank_template: Option<String>,
    /// How the KV cache stores K and V ([`Model::set_cache_types`]); F16 unless set.
    cache_types: (kv_cache::CacheType, kv_cache::CacheType),
    rope: RopeParams,
    /// The RoPE parameters of gemma3's and gemma4's window layers: their own base, and scale 1.
    rope_swa: RopeParams,
    /// RoPE frequency factors; gemma4 applies them to the blocks that attend to everything only.
    freq_factors: Option<Vec<f32>>,
    /// gemma4's per-layer token embedding, when the model has one.
    per_layer_input: Option<PerLayerInput>,
    /// qwen4exp's hyper-connection mixers, indexers and PLE (`hyper.rs`).
    hyper: Option<Box<hyper::HyperWeights>>,
    /// inkling2_loop's layers (`inkling.rs`); `blocks` is empty then.
    inkling: Option<Box<inkling::InklingWeights>>,
    /// deepseek4's blocks and output head (`deepseek4.rs`); `blocks` is empty then.
    deepseek4: Option<Box<deepseek4::Deepseek4Weights>>,
    /// glm5-next's blocks (`glm5.rs`); `blocks` is empty then.
    glm5: Option<Box<glm5::Glm5Weights>>,
    /// nemotron_h_moe's blocks (`nemotron_h.rs`).
    nemotron: Option<Box<nemotron_h::NemotronWeights>>,
    /// nemochonk's blocks (`nemochonk.rs`).
    nemochonk: Option<Box<nemochonk::ChonkWeights>>,
    /// The norm weights and biases on the GPU, when the whole forward pass runs there
    /// ([`Model::enable_gpu_forward`]).
    #[cfg(gpu)]
    gpu_forward: Option<std::sync::Arc<gpu::GpuForward>>,
    /// GPU memory the session left for stores of the experts that stay in CPU memory (`gpu::expert_cache`); 0 for
    /// none.
    #[cfg(feature = "cuda")]
    expert_cache_bytes: u64,
    /// The room left for the copies of streamed weights ([`Model::set_copy_room`]).
    #[cfg(feature = "cuda")]
    copy_room: u64,
    /// The GPU this model is being placed on, while the room for its prompts is worked out ([`Model::prompt_room`]).
    #[cfg(feature = "cuda")]
    planned_for: Option<std::sync::Arc<kernels::gpu::Gpu>>,
    /// The rates measured for placement planning (`Model::measure_rates`), which streaming reuses.
    #[cfg(feature = "cuda")]
    measured_rates: Option<crate::plan::Rates>,
    /// Exact or fast products ([`Precision`]).
    precision: Precision,
    /// The 4-bit prompt mode ([`Model::set_fp4_prompts`]).
    fp4_prompts: bool,
    /// Hadamard-folded weights (stored with a Hadamard rotation folded in), which are computed on the CPU only.
    hadamard_folded: bool,
    /// The file's MTP (multi-token prediction) block, ready to draft with, until a session takes it
    /// ([`Model::take_mtp`]).
    mtp: Option<Box<MtpHead>>,
}

/// How a model's matrix products are computed: [`kernels::Precision`], set for every matrix by
/// [`Model::set_precision`].
pub use crate::kernels::Precision;

/// The fewest tokens of a call whose NVFP4 and MXFP4 products the 4-bit prompt mode takes ([`Model::set_fp4_prompts`]): more
/// than a draft check holds, so that generation and drafts keep the fast mode's 8 bits.
pub const FP4_FROM_TOKENS: usize = 32;

/// What a forward pass starts from: one row for each new place in the sequence.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Rows<'a> {
    /// Tokens: their rows of the embedding table, at the next rotary positions.
    Tokens(&'a [u32]),
    /// Rows given as they are (a picture's embeddings), each with its rotary positions (t, h, w, e).
    Placed {
        /// One row of the model's width for each entry of `rope`.
        values: &'a [f32],
        /// Each row's rotary positions.
        rope: &'a [[usize; 4]],
    },
}

/// The logits for the token after the last one, one per vocabulary entry: on the host, or still on the
/// GPU that computed them.
///
/// A sampler that starts with top_k needs the few best logits and those of the tokens it penalises, and
/// copying a whole vocabulary's logits from a GPU costs more than choosing those there (152,000 logits:
/// 134 us to copy, a fifteenth of a generated token of a small model). [`Logits::top`] chooses them on
/// the GPU; [`Logits::all`] copies everything, once, when something needs it.
#[derive(Debug)]
pub struct Logits {
    len: usize,
    /// The values, once they are on the host.
    host: Option<Vec<f32>>,
    /// Where they were computed, when that was a GPU.
    #[cfg(gpu)]
    gpu: Option<gpu::GpuLogits>,
}

/// What [`Logits::top`] gives.
#[derive(Debug, Clone, PartialEq)]
#[doc(hidden)]
pub struct TopLogits {
    /// The best logits with their token ids, best first: the order of `f32::total_cmp`, and lower ids
    /// first among logits of the same bits.
    pub best: Vec<(u32, f32)>,
    /// The logits of the ids that were asked for as well, in their order.
    pub also: Vec<f32>,
}

impl Logits {
    /// Logits that are on the host.
    pub fn from_vec(values: Vec<f32>) -> Self {
        Logits {
            len: values.len(),
            host: Some(values),
            #[cfg(gpu)]
            gpu: None,
        }
    }

    /// `len` logits at the start of a scratch buffer of `gpu`.
    #[cfg(gpu)]
    pub(crate) fn on_gpu(
        gpu: std::sync::Arc<crate::kernels::gpu::Gpu>,
        buffer: crate::kernels::gpu::pool::PooledBuffer,
        len: usize,
    ) -> Self {
        Logits { len, host: None, gpu: Some(gpu::GpuLogits::new(gpu, buffer)) }
    }

    /// Whether the logits have been copied to the host (or were there from the start).
    #[cfg(all(test, gpu))]
    pub(crate) fn is_on_host(&self) -> bool {
        self.host.is_some()
    }

    /// How many there are: the vocabulary's size.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// All the logits, copied from the GPU the first time if they are there.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the copy fails.
    pub fn all(&mut self) -> Result<&[f32]> {
        #[cfg(gpu)]
        if self.host.is_none()
            && let Some(gpu) = &self.gpu
        {
            self.host = Some(gpu.download(self.len)?);
        }
        Ok(self.host.as_deref().unwrap_or(&[]))
    }

    /// All the logits, as [`Model::forward`] returns them.
    ///
    /// # Errors
    ///
    /// As for [`Logits::all`].
    pub fn into_vec(mut self) -> Result<Vec<f32>> {
        self.all()?;
        Ok(self.host.take().unwrap_or_default())
    }

    /// The `count` best logits and the logits of the ids in `also`, chosen where the logits are, when
    /// that is a GPU and it saves copying them all; `None` otherwise (they are on the host already, or
    /// the request is one the GPU does not serve: see `Gpu::top_logits`), and the caller then takes
    /// [`Logits::all`]. What it returns is what the same choice over all the logits gives.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU fails.
    #[doc(hidden)]
    pub fn top(&mut self, count: usize, also: &[u32]) -> Result<Option<TopLogits>> {
        #[cfg(gpu)]
        if self.host.is_none()
            && let Some(gpu) = &self.gpu
        {
            return Ok(gpu.top(self.len, count, also)?.map(|(best, also)| TopLogits { best, also }));
        }
        let _ = (count, also);
        Ok(None)
    }
}

/// Where the weight matrices of a model are after [`Model::place_on_gpu`].
///
/// Only matrices that take part in products are counted: the attention and feed-forward weights of
/// every block and the output layer. Norm weights and biases are small and always on the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Placement {
    /// The GPU that was asked for.
    pub device: tensmem::DeviceId,
    /// Matrices now on the GPU, and their size in bytes.
    pub on_gpu: usize,
    /// See `on_gpu`.
    pub gpu_bytes: u64,
    /// Matrices left on the CPU (no room, or a format without a GPU kernel), and their size.
    pub on_cpu: usize,
    /// See `on_cpu`.
    pub cpu_bytes: u64,
}

/// A residual-stream RMS norm over rows of `width` values with the full-width weight `w`: the ordinary one
/// (`kernels::rms_norm`), or with `groups` above 1 k2-horizon's group norm: each of the `groups` contiguous slices of
/// `width / groups` values is divided by its own root mean square, and the whole row then multiplied by the
/// full-width weight. Each slice is then `kernels::rms_norm` with its part of the weight, the same arithmetic.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/k2-horizon.cpp k2_horizon_group_rms_norm
fn residual_norm(x: &mut [f32], width: usize, groups: usize, eps: f32, w: &[f32]) {
    if groups <= 1 {
        return kernels::rms_norm(x, width, eps, w);
    }
    let slice = width / groups;
    for row in x.chunks_exact_mut(width) {
        for (part, weight) in row.chunks_exact_mut(slice).zip(w.chunks_exact(slice)) {
            kernels::rms_norm(part, slice, eps, weight);
        }
    }
}

impl Model {
    /// Chooses exact or fast products ([`Precision`]) for every matrix of the model, on whichever device
    /// computes them; exact until this is called.
    pub fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
        for m in self.matrices_mut() {
            m.set_precision(precision);
        }
    }

    /// The memory a KV cache of `n_ctx` tokens takes when full, in bytes, on the GPU (the CPU's grows as tokens are
    /// added, and keeps every token of a window layer): the keys and values of the attention blocks (a window layer
    /// kept to its window, `Model::window_rows`, its rows only), and the recurrent state of linear-attention and
    /// convolution blocks (qwen35, lfm2) in f32.
    pub fn kv_cache_bytes(&self, n_ctx: usize) -> u64 {
        let c = &self.config;
        let recurrent = c.recurrent.iter().filter(|&&r| r).count() as u64;
        let state = c.recurrent_sizes().map_or(0, |(conv, matrices)| conv + matrices) as u64;
        let window = self.window_rows(n_ctx);
        let kv: u64 = c
            .kv_widths()
            .iter()
            .enumerate()
            .map(|(il, &w)| {
                let rows = match &window {
                    Some((layers, rows)) if layers[il] => *rows,
                    _ => n_ctx,
                };
                (self.cache_types.0.row_bytes(w) + self.cache_types.1.row_bytes(w)) as u64 * rows as u64
            })
            .sum();
        kv + 4 * recurrent * state
    }

    /// The window layers a GPU cache of `n_ctx` tokens keeps to their window (`kv_cache::WindowRows`): which cache
    /// layers, and the rows each has room for. `None` where every layer keeps every token: a model other than gemma3
    /// and gemma4 (whose GPU passes alone read such a cache), a Gemma 4 assistant (which reads its target's), a
    /// context no longer than the window and a call, or rows that are not whole floats (the copies move floats).
    pub(crate) fn window_rows(&self, n_ctx: usize) -> Option<(Vec<bool>, usize)> {
        let c = &self.config;
        if !c.arch.is_gemma() || c.n_swa == 0 || c.foreign_kv.is_some() || c.inkling.is_some() {
            return None;
        }
        let rows = kv_cache::WindowRows::rows_for(c.n_swa, crate::session::PROMPT_BATCH_GPU);
        if rows >= n_ctx {
            return None;
        }
        let widths = c.kv_widths();
        if widths.len() != c.n_layer {
            return None;
        }
        let layers: Vec<bool> = (0..c.n_layer).map(|il| c.swa_layers[il] && widths[il] > 0).collect();
        let whole = |w: usize| {
            self.cache_types.0.row_bytes(w).is_multiple_of(4) && self.cache_types.1.row_bytes(w).is_multiple_of(4)
        };
        // Every block reads a layer of its own kind (gemma4's shared blocks read their kind's last), so that a block's
        // runs and its layer's rows agree.
        let same_kind = (0..c.n_layer).all(|il| {
            let source = c.kv_layer(il);
            widths[source] == 0 || layers[source] == c.swa_layers[il]
        });
        let any = layers.iter().any(|&l| l);
        (any && same_kind && (0..c.n_layer).filter(|&il| layers[il]).all(|il| whole(widths[il])))
            .then_some((layers, rows))
    }

    /// Exact or fast products.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The 4-bit prompt mode, a precision of its own on top of the fast mode: in the fast mode, on a GPU of compute
    /// capability 12.x (RTX 50 series), the products of NVFP4 and MXFP4 weights in a call of at least
    /// [`FP4_FROM_TOKENS`] tokens (reading a prompt; generation and the checks of drafts are shorter) pack their
    /// activations to the weights' format and run on the 4-bit tensor cores (tensmath-cuda's `fp4`), about three
    /// (NVFP4) or two (MXFP4) times as fast as the 8-bit ones; the experts of a mixture too, where the GPU holds them.
    /// Tensors the file marks `prec_a4` false keep 8 bits. Every other product is the fast mode's. Its results are not
    /// the same bits on other hardware or code, and are further from the exact products than the fast mode's; it is
    /// off until this asks for it. Returns whether it applies: false on any other GPU, or without the `cuda` feature
    /// (nothing changes then).
    pub fn set_fp4_prompts(&mut self, on: bool) -> bool {
        #[cfg(gpu)]
        {
            let has = self.gpu_forward.as_ref().is_some_and(|g| g.gpu().has_fp4());
            self.fp4_prompts = on && has;
            self.fp4_prompts
        }
        #[cfg(not(gpu))]
        {
            let _ = on;
            false
        }
    }

    /// Whether any of the model's matrices is stored as `dtype`.
    pub(crate) fn has_matrices_of(&mut self, dtype: tensmath::DTypeId) -> bool {
        self.matrices_mut().iter().any(|m| m.dtype() == dtype)
    }

    /// Whether the 4-bit prompt mode is on ([`Model::set_fp4_prompts`]).
    pub fn fp4_prompts(&self) -> bool {
        self.fp4_prompts
    }

    /// The number of layer visits whose input a drafter can ask this model for (`KvCache::keep_features`), which is
    /// also the id that asks for the final norm's output where [`Model::final_feature`] says so: inkling2_loop's
    /// cache slots, the block count elsewhere. `None` for a model whose passes keep no features.
    #[doc(hidden)]
    pub fn feature_layers(&self) -> Option<usize> {
        if let Some(k) = &self.config.inkling {
            return Some(k.slots());
        }
        // The passes of their own (qwen4exp's streams, deepseek4, glm5-next, nemotron_h, nemochonk) keep none.
        let own = self.hyper.is_some()
            || self.deepseek4.is_some()
            || self.glm5.is_some()
            || self.nemotron.is_some()
            || self.nemochonk.is_some();
        (!own).then_some(self.config.n_layer)
    }

    /// Whether a drafter can ask for the final norm's output as its last feature ([`Model::feature_layers`] itself):
    /// inkling2_loop's pass gives it, the others the blocks' inputs only.
    pub fn final_feature(&self) -> bool {
        self.config.inkling.is_some()
    }

    /// The GPU the whole forward pass runs on, if it does: a session gives it to its picture tower too.
    #[cfg(gpu)]
    pub(crate) fn pass_gpu(&self) -> Option<std::sync::Arc<crate::kernels::gpu::Gpu>> {
        self.gpu_forward.as_ref().map(|g| g.gpu().clone())
    }

    /// Whether the whole forward pass runs on a GPU when given a cache in GPU memory (`enable_gpu_forward`,
    /// in a build with the `cuda` feature). Always false without it.
    #[doc(hidden)]
    pub fn gpu_forward_enabled(&self) -> bool {
        #[cfg(gpu)]
        return self.gpu_forward.is_some();
        #[cfg(not(gpu))]
        false
    }

    /// Gives the GPU's kept buffers of working memory and copies back to the driver (NVIDIA's pools), so that a call
    /// that ran out of memory can be tried once more before the session leaves the GPU. Nothing elsewhere.
    #[doc(hidden)]
    pub fn release_gpu_pools(&self) {
        #[cfg(feature = "cuda")]
        if let Some(g) = &self.gpu_forward {
            g.gpu().trim_pools();
        }
    }

    /// The context size at which this model's construction changes, if there is one: phi3 (and llama with
    /// longrope) take their long RoPE factors when the context is greater than
    /// `rope.scaling.original_context_length`, and the short ones otherwise. A model built
    /// for one context must not be run with a context on the other side of this value.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model::get_rope_factors
    #[doc(hidden)]
    pub fn context_boundary(&self) -> Option<usize> {
        let c = &self.config;
        match (c.arch, c.rope_scaling) {
            (Architecture::Phi3, _) | (Architecture::Llama, RopeScaling::LongRope) => Some(c.n_ctx_orig_yarn),
            _ => None,
        }
    }

    /// The file's MTP block as a drafter ([`MtpHead`]), taken out of the model; `None` for a file without one (or
    /// once taken).
    #[doc(hidden)]
    pub fn take_mtp(&mut self) -> Option<MtpHead> {
        self.mtp.take().map(|b| *b)
    }

    /// Whether the file has an MTP block to draft with that has not been taken.
    #[doc(hidden)]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Whether the file's weights are Hadamard-folded (stored with a Hadamard rotation folded in, which the model
    /// undoes on its inputs). Such a model runs on the CPU:
    /// the GPU passes have no input transform yet.
    #[doc(hidden)]
    pub fn hadamard_folded(&self) -> bool {
        self.hadamard_folded
    }

    /// The hyperparameters.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// An empty KV cache sized for this model and `n_ctx` tokens: in GPU memory when the GPU forward
    /// pass is on ([`Model::enable_gpu_forward`]) and the GPU has room, in CPU memory otherwise
    /// ([`KvCache::is_on_gpu`] says which).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU driver fails. A GPU without room is not an error.
    pub fn new_cache(&self, n_ctx: usize) -> Result<KvCache> {
        let widths = self.config.kv_widths();
        let n_slots = widths.len();
        // qwen35: a recurrent state per linear-attention block; lfm2: per convolution block. None where no block keeps
        // one (an MTP head's view: one full-attention block of a qwen35 or qwen4exp file), so that the cache can be cut
        // back to any length.
        let stateful = self.config.inkling.is_some() || self.config.recurrent.iter().any(|&r| r);
        let recurrent = self
            .config
            .recurrent_sizes()
            .filter(|_| stateful)
            .map(|(conv, matrices)| kv_cache::RecurrentSizes { conv, matrices });
        let with_state = |cache: KvCache| {
            let cache = match recurrent {
                // inkling2_loop: every slot keeps its convolutions' inputs beside its K and V.
                Some(sizes) if self.config.inkling.is_some() => cache.with_recurrent(&vec![true; n_slots], sizes),
                Some(sizes) => cache.with_recurrent(&self.config.recurrent, sizes),
                None => cache,
            };
            // qwen4exp: the indexers' keys and PLE's histories.
            // nemochonk: its indexers' keys.
            let hyper = self.config.hyper.is_some() || self.config.nemochonk.is_some();
            let cache = if hyper { cache.with_hyper(self.config.n_layer) } else { cache };
            // deepseek4: the compressor and compressed rows of each block.
            if self.config.deepseek4.is_some() {
                cache.with_ds4(self.ds4_cache_layers())
            } else if self.config.glm5.is_some() {
                // glm5-next: the k-pool indexers' keys, gates and pools.
                cache.with_ds4(self.glm5_cache_layers())
            } else {
                cache
            }
        };
        #[cfg(gpu)]
        if let Some(g) = &self.gpu_forward {
            // inkling2_loop: every slot keeps both its keys and values and its convolutions' inputs.
            let every_slot = vec![true; n_slots];
            let marks = recurrent.map(|sizes| match self.config.inkling {
                Some(_) => (every_slot.as_slice(), sizes.conv, sizes.matrices, true),
                None => (self.config.recurrent.as_slice(), sizes.conv, sizes.matrices, false),
            });
            // Gemma's window layers keep only their last tokens (`kv_cache::WindowRows`).
            let window = self.window_rows(n_ctx);
            let capacities: Vec<usize> = (0..widths.len())
                .map(|il| match &window {
                    Some((layers, rows)) if layers[il] => *rows,
                    _ => n_ctx,
                })
                .collect();
            if let Some(kv) = g.gpu().new_kv(&widths, &capacities, marks, self.cache_types)? {
                let cache = KvCache::on_gpu(widths, n_ctx, kv);
                let cache = match window {
                    Some((layers, rows)) => cache.with_window(layers, self.config.n_swa, rows),
                    None => cache,
                };
                return Ok(with_state(cache));
            }
        }
        Ok(with_state(KvCache::new(widths, n_ctx)))
    }

    /// Runs the graph on `tokens`, which follow the tokens already in `cache`, and returns the logits
    /// for the token after the last one (`n_vocab` values).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if the cache would overflow its capacity, and dequantisation errors.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        self.forward_logits(tokens, cache)?.into_vec()
    }

    /// [`Model::forward`], leaving the logits where they were computed: for a sampler that may need only
    /// the best of them ([`Logits::top`]), and for the calls of a prompt whose logits nobody reads.
    ///
    /// # Errors
    ///
    /// As for [`Model::forward`].
    pub fn forward_logits(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Logits> {
        let mut logits = self.forward_logits_last(tokens, cache, 1)?;
        logits.pop().ok_or_else(|| Error::Unsupported { path: Default::default(), detail: "no logits".into() })
    }

    /// [`Model::forward_logits`] for each of the last `keep` tokens (1 to `tokens.len()`), in order: the logits
    /// after each, as a call of that token alone, after the ones before it, would give them. Checking the tokens a
    /// smaller model proposed takes them all in one call (`Session`'s speculative decoding).
    ///
    /// The exact mode's products and steps give each token the bits it gets alone; the fast mode's can differ a
    /// little with the tokens taken together, as a prompt's do with where it is cut.
    ///
    /// # Errors
    ///
    /// As for [`Model::forward`]; and [`Error::Unsupported`] for a `keep` of 0 or more than the tokens.
    pub fn forward_logits_last(&self, tokens: &[u32], cache: &mut KvCache, keep: usize) -> Result<Vec<Logits>> {
        if keep == 0 || keep > tokens.len() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("logits of {keep} of {} tokens asked for", tokens.len()),
            });
        }
        let result = self.forward_inner(Rows::Tokens(tokens), cache, keep, false, 0);
        if result.is_err() && cache.has_recurrent_state() {
            // A recurrent state that a failed call may have half updated cannot be repaired by
            // forgetting the call's tokens, as K and V can: start again from nothing.
            cache.clear();
        }
        Ok(result?.0)
    }

    /// [`Model::forward_logits_last`], and the final norm's output (`n_embd` values, the row the output projection
    /// multiplies) of the last `hidden` tokens as well: what a drafter that reads the model's own hidden states
    /// needs: the target model's hidden state at every position it is asked for.
    ///
    /// # Errors
    ///
    /// As for [`Model::forward_logits_last`], and [`Error::Unsupported`] for more `hidden` rows than tokens.
    #[doc(hidden)]
    pub fn forward_logits_and_hidden(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        keep: usize,
        hidden: usize,
    ) -> Result<(Vec<Logits>, Vec<Logits>)> {
        if keep == 0 || keep > tokens.len() || hidden > tokens.len() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("logits of {keep} and hidden states of {hidden} of {} tokens asked for", tokens.len()),
            });
        }
        let result = self.forward_inner(Rows::Tokens(tokens), cache, keep, false, hidden);
        if result.is_err() && cache.has_recurrent_state() {
            cache.clear();
        }
        result
    }

    /// The classification head of a decoder that reranks (`cls.output`), applied to `hidden`, a row after the final norm:
    /// what rank pooling gives before the softmax. `None` for a model without the head.
    ///
    /// # Errors
    ///
    /// As for [`kernels::linear`].
    pub fn classify(&self, hidden: &[f32]) -> Result<Option<Vec<f32>>> {
        let Some(head) = &self.cls_output else { return Ok(None) };
        kernels::linear_rows(hidden, 1, &head.w, 0, head.w.rows(), head.bias.as_deref(), None).map(Some)
    }

    /// How the KV cache will store K and V: F16 (the default), or a quantised type in GPU memory.
    /// Read by [`Model::new_cache`] and [`Model::kv_cache_bytes`]; a cache in CPU memory is F16 whatever is set.
    pub fn set_cache_types(&mut self, k: kv_cache::CacheType, v: kv_cache::CacheType) {
        self.cache_types = (k, v);
    }

    /// How the KV cache stores K and V ([`Model::set_cache_types`]).
    pub fn cache_types(&self) -> (kv_cache::CacheType, kv_cache::CacheType) {
        self.cache_types
    }

    /// The file's `rerank` chat template, for a decoder that reranks.
    pub fn rerank_template(&self) -> Option<&str> {
        self.rerank_template.as_deref()
    }

    /// The hidden states after the final norm of each of the last `keep` tokens (1 to `tokens.len()`), in order:
    /// what pooling reads, the vector the output projection would multiply and is not applied to (an embedding,
    /// `crate::embedding`). Each is a [`Logits`] of `n_embd` values, on the host or still on the GPU.
    ///
    /// Pooling reads the hidden state after the final norm, in float32.
    ///
    /// # Errors
    ///
    /// As for [`Model::forward_logits_last`].
    #[doc(hidden)]
    pub fn forward_hidden(&self, tokens: &[u32], cache: &mut KvCache, keep: usize) -> Result<Vec<Logits>> {
        if keep == 0 || keep > tokens.len() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("hidden states of {keep} of {} tokens asked for", tokens.len()),
            });
        }
        let result = self.forward_inner(Rows::Tokens(tokens), cache, keep, true, 0);
        if result.is_err() && cache.has_recurrent_state() {
            cache.clear();
        }
        Ok(result?.0)
    }

    /// Runs the graph on rows that are not tokens, a picture's embeddings ([`crate::vision`]), which follow what
    /// is in `cache` as tokens would: `values` is one row of the model's width for each entry of `rope`, its
    /// rotary positions (t, h, w, 0). Returns the logits after the last row.
    ///
    /// For the multi-section RoPE of the Qwen vision models, with p0 the position after the picture's start token,
    /// the embedding at row r and column c of the merged grid has (t, h, w) = (p0, p0 + r, p0 + c). The picture
    /// takes max(rows, columns) positions, so the next text token is at p0 + max(rows, columns), and text tokens
    /// again have (p, p, p). Attention over the picture's rows is causal, as for text, and the cache holds each
    /// row's K and V as it would a token's.
    ///
    /// Gemma 4's pictures take ordinary positions, one each, with no multi-section RoPE: its rows are given
    /// (p, p, p, 0), of which the model's one-dimensional positions use only that each row follows the one before.
    ///
    /// # Errors
    ///
    /// As for [`Model::forward`]; and [`Error::Unsupported`] for an architecture that takes no
    /// pictures, or values that are not whole rows.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd.cpp mtmd_image_tokens_get_decoder_pos
    #[doc(hidden)]
    pub fn forward_embeddings(&self, values: &[f32], rope: &[[usize; 4]], cache: &mut KvCache) -> Result<Logits> {
        let unsupported = |detail: &str| Error::Unsupported { path: Default::default(), detail: detail.into() };
        let arch = self.config.arch;
        if !self.config.multi_section_rope()
            && !matches!(arch, Architecture::Gemma4 | Architecture::Nemochonk | Architecture::MuseGlimmer)
        {
            return Err(unsupported("this model's architecture cannot be given a picture's embeddings yet"));
        }
        if rope.is_empty() || values.len() != rope.len() * self.config.input_width() {
            return Err(unsupported("the embeddings are not whole rows of the model's width"));
        }
        let result = self.forward_inner(Rows::Placed { values, rope }, cache, 1, false, 0);
        if result.is_err() && cache.has_recurrent_state() {
            cache.clear();
        }
        result?.0.pop().ok_or_else(|| unsupported("the pass gave no logits"))
    }

    /// The last position of a picture's block when the pass `start .. start + n` is one picture's rows
    /// (`placed`) and this model's window layers read a picture in both directions, else `None`.
    ///
    /// The mask for one picture is transformers': its sliding-window layers let a row see a key when it is within
    /// the window and either earlier or in the same picture, and its full-attention layers stay causal. So the
    /// picture is read in both directions on the window layers only, for projection widths other than 1536 and 2560
    /// (E2B and E4B read a picture causally). A picture's rows are one block, and the pass holds all of them
    /// (`session::pictures`).
    // UPSTREAM transformers v5.22.2 models/gemma4/modeling_gemma4.py create_masks_for_vision_model
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd.cpp mtmd_decode_use_non_causal
    pub(crate) fn picture_block_end(&self, placed: bool, start: usize, n: usize) -> Option<usize> {
        (placed && self.config.reads_pictures_both_ways()).then(|| start + n - 1)
    }

    /// [`Model::forward_logits_last`] without the checks of `keep` and the clean-up after an error.
    ///
    /// With `hidden` the rows returned are the final norm's output, `n_embd` values each, and the output projection
    /// is not applied ([`Model::forward_hidden`]). The second list is the final norm's output of the last
    /// `extra_hidden` rows as well (none for 0), for a drafter that reads the model's hidden states
    /// ([`Model::forward_logits_and_hidden`]).
    fn forward_inner(
        &self,
        rows: Rows,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
        extra_hidden: usize,
    ) -> Result<(Vec<Logits>, Vec<Logits>)> {
        let n = match rows {
            Rows::Tokens(tokens) => tokens.len(),
            Rows::Placed { rope, .. } => rope.len(),
        };
        // A pass over several rows is long jobs of many chunks, which every thread of the pool helps with; one
        // token's short jobs stay on the usual threads (`kernels::pool`, "Two widths").
        match n {
            0 | 1 => self.forward_rows(rows, cache, keep, hidden, extra_hidden),
            _ => kernels::pool::wide(|| self.forward_rows(rows, cache, keep, hidden, extra_hidden)),
        }
    }

    /// The token a picture's rows stand as where something is looked up by token: the padding token, id 0 (gemma4's
    /// per-layer vectors), or for qwen4exp's n-grams its image token.
    fn picture_token(&self) -> u32 {
        self.config.hyper.as_ref().and_then(|h| h.ple.as_ref()).map_or(0, |ple| ple.image)
    }

    /// That `values` values are `n` rows of every stream of a qwen4exp model.
    fn check_stream_rows(&self, values: usize, n: usize) -> Result<()> {
        let width = self.hyper_streams() * self.config.n_embd;
        if values == n * width {
            return Ok(());
        }
        Err(Error::Unsupported {
            path: Default::default(),
            detail: format!(
                "a qwen4exp model takes a picture's rows of {} values or rows of its {width} stream values, not {}",
                self.config.n_embd,
                values / n.max(1)
            ),
        })
    }

    /// [`Model::forward_inner`], on the threads its caller chose.
    fn forward_rows(
        &self,
        rows: Rows,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
        extra_hidden: usize,
    ) -> Result<(Vec<Logits>, Vec<Logits>)> {
        let c = &self.config;
        let n = match rows {
            Rows::Tokens(tokens) => tokens.len(),
            Rows::Placed { rope, .. } => rope.len(),
        };
        if n == 0 {
            return Err(Error::Unsupported { path: Default::default(), detail: "no tokens to run".into() });
        }
        // A model that only reads the cache it is given (a Gemma 4 assistant reading its target's, `assistant.rs`) adds
        // no position to it: its rows sit at the positions after the cache's and see every position the cache holds.
        let reads_only = c.reads_only();
        if !reads_only && cache.len() + n > cache.capacity() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!(
                    "the context is full ({} tokens); start a new conversation or open the session with a larger context",
                    cache.capacity()
                ),
            });
        }
        // Checked before the cache is touched, so that a refused call leaves it as it was.
        if let Rows::Tokens(tokens) = rows
            && let Some(&t) = tokens.iter().find(|&&t| t as usize >= c.n_vocab)
        {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("token id {t} is outside the vocabulary of {} tokens", c.n_vocab),
            });
        }
        let start = cache.len();
        let pos: Vec<usize> = (start..start + n).collect();
        // The rotary positions (qwen35's four): a text token's is the next one, three times, and 0, as llama.cpp
        // gives a text token (p, p, p, 0); a placed row brings its own.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-batch.cpp llama_batch_allocr::init
        let rope4: Vec<[usize; 4]> = match rows {
            Rows::Tokens(_) => {
                let next = cache.rope_next();
                (next..next + n).map(|p| [p, p, p, 0]).collect()
            }
            Rows::Placed { rope, .. } => rope.to_vec(),
        };
        // Room in the window layers kept to their window, before the call's rows are added.
        #[cfg(gpu)]
        #[cfg(gpu)]
        if !reads_only && cache.window().is_some() {
            cache.make_window_room(n, start)?;
        }
        match rows {
            _ if reads_only => {}
            Rows::Tokens(_) => cache.push_positions(&pos),
            Rows::Placed { rope, .. } => cache.push_placed(&pos, rope),
        }
        if !reads_only && self.hyper.is_some() {
            cache.push_places(&rope4);
        }
        // The whole pass on the GPU, when the model and this cache are there.
        #[cfg(gpu)]
        if let Some(g) = &self.gpu_forward
            && cache.is_on_gpu()
        {
            // qwen4exp's state on the CPU (PLE's, QSA's) is lent to the pass and given back after it.
            let mut hyper_state = cache.take_hyper();
            let result =
                self.forward_gpu(g, rows, &rope4, start, cache, keep, hidden, extra_hidden, hyper_state.as_mut(), None);
            cache.put_hyper(hyper_state);
            if result.is_err() {
                // The cache must not keep positions it has no keys and values for.
                cache.truncate(start);
            }
            return result;
        }
        let embd = c.n_embd;

        // x = W("TOKEN_EMBD")[tokens], or the rows as they were given.
        // A placed row stands where the padding token (id 0) would for what is looked up by token: gemma4's
        // per-layer vectors: for a picture's row both llama.cpp and transformers take the per-layer row of token 0
        // and project it with the picture's embedding as input. The scales of token embeddings are not for it
        // (llama.cpp's `scale_tok` scales the token rows alone; transformers scatters the image features into
        // embeddings already scaled).
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::build_inp_per_layer
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_inp_embd
        let padding;
        let (tokens, mut x, placed) = match rows {
            Rows::Tokens(tokens) => (tokens, kernels::rows(&self.token_embd, tokens)?, false),
            Rows::Placed { values, .. } => {
                padding = vec![self.picture_token(); n];
                (&padding[..], values.to_vec(), true)
            }
        };
        // qwen3vl: a picture row is n_embd * (1 + n_deepstack) values, of which the first n_embd are the block
        // input; the rest are the DeepStack features, n_embd for each block that adds them (`deepstack[j]`: n rows
        // of block j's). A text row's are zeros, which are not added.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3vl.cpp llama_model_qwen3vl::graph::graph
        let deepstack: Vec<Vec<f32>> = if placed && c.n_deepstack > 0 {
            let width = c.input_width();
            let rows: Vec<&[f32]> = x.chunks_exact(width).collect();
            let features =
                (1..=c.n_deepstack).map(|j| rows.iter().flat_map(|r| &r[j * embd..(j + 1) * embd]).copied().collect());
            let features = features.collect();
            x = rows.iter().flat_map(|r| &r[..embd]).copied().collect();
            features
        } else {
            Vec::new()
        };
        let gemma4 = c.arch == Architecture::Gemma4;
        if c.arch.is_gemma() && !placed {
            // gemma3 and gemma4 multiply the token embeddings by sqrt(n_embd), computed in float32.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::graph
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
            let scale = (embd as f32).sqrt();
            x.iter_mut().for_each(|v| *v *= scale);
        }
        // granite multiplies the token embeddings by embedding_scale when it is not 0.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_inp_embd
        if c.embedding_scale != 0.0 && !placed {
            x.iter_mut().for_each(|v| *v *= c.embedding_scale);
        }
        // muse-glimmer RMS-norms the token embeddings, with no weight (ones change no bit), and a picture's as well.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::graph::graph
        if c.arch.traits().embd_norm {
            kernels::rms_norm(&mut x, embd, c.eps, &vec![1.0; embd]);
        }
        // qwen4exp: the residual is several streams, with a mixer in place of every norm (`hyper.rs`).
        // Placed rows are every stream of each token (an MTP head's input), or a picture's, which every stream begins as.
        if let Some(hw) = &self.hyper {
            let given = x.len() != n * embd;
            if given {
                self.check_stream_rows(x.len(), n)?;
            }
            return self.forward_hyper(hw, &x, (tokens, given), &pos, &rope4, cache, (keep, hidden, extra_hidden));
        }
        // deepseek4: its own blocks and hyper-connections (`deepseek4.rs`).
        if let Some(w) = &self.deepseek4 {
            if placed || extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a DeepSeek-V4 model takes text tokens only, and gives no drafter its hidden states".into(),
                });
            }
            let logits = if c.arch == Architecture::Deepseek41 {
                self.forward_deepseek41(w, &x, tokens, start, cache, keep, hidden)?
            } else {
                self.forward_deepseek4(w, &x, tokens, start, cache, keep, hidden)?
            };
            return Ok((logits, Vec::new()));
        }
        // glm5-next: its own blocks and hyper-connections (`glm5.rs`).
        if let Some(w) = &self.glm5 {
            if placed || extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a glm5-next model takes text tokens only, and gives no drafter its hidden states".into(),
                });
            }
            return Ok((self.forward_glm5(w, &x, n, start, cache, keep, hidden)?, Vec::new()));
        }
        // nemotron_h_moe: its own blocks (`nemotron_h.rs`).
        if let Some(w) = &self.nemotron {
            if placed || extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a nemotron_h_moe model takes text tokens only, and gives no drafter its hidden states"
                        .into(),
                });
            }
            return Ok((self.forward_nemotron(w, &x, n, start, cache, keep, hidden)?, Vec::new()));
        }
        // nemochonk: its own blocks and residual streams (`nemochonk.rs`).
        if let Some(w) = &self.nemochonk {
            if extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a nemochonk model gives no drafter its hidden states".into(),
                });
            }
            return Ok((self.forward_nemochonk(w, &x, n, start, cache, keep, hidden)?, Vec::new()));
        }
        // inkling2_loop: its own layers and loop (`inkling.rs`).
        if let Some(w) = &self.inkling {
            if placed || extra_hidden > 0 {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "an inkling2_loop model takes text tokens only, and gives no drafter its hidden states"
                        .into(),
                });
            }
            return Ok((self.forward_inkling(w, x, &pos, cache, keep, hidden)?, Vec::new()));
        }
        // gemma4: each block's per-layer vector for each token, from the scaled embedding.
        let per = match &self.per_layer_input {
            Some(pli) => Some(self.per_layer_inputs(pli, tokens, &x)?),
            None => None,
        };
        let (q_scale, kq_scale) = self.attention_scales();
        let block_end = self.picture_block_end(placed, start, n);

        let neox = c.arch.rope_type() == config::RopeType::Neox;
        // qwen35 and qwen3vl: IMROPE, from each row's four positions.
        let multi_table = c
            .multi_section_rope()
            .then(|| kernels::rope_table_multi(&rope4, c.n_rot, c.rope_sections, &self.rope, c.rope_interleaved()));
        // From here on the tokens still in the pass: all of them, until the blocks that only the last `keep`
        // need (`ModelConfig::last_token_from`).
        let (mut n, mut pos, mut per) = (n, pos, per);
        // The rows the pass must finish: those whose logits are asked for, and those whose hidden states are.
        let rows_out = keep.max(extra_hidden);
        // A drafter's features (`KvCache::keep_features`): the stream as it enters each block asked for, of every row
        // (llama.cpp's t_layer_inp). The rows stay in the pass until the last of them is kept.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::graph::graph:
        // t_layer_inp
        let taps = cache.feature_taps().map(|(visits, _)| visits);
        let all_pos = taps.as_ref().map(|_| pos.clone());
        let mut kept: Vec<(usize, Vec<f32>)> = Vec::new();
        for (il, block) in self.blocks.iter().enumerate() {
            if let Some(visits) = &taps
                && visits.contains(&il)
            {
                kept.push((il, x.clone()));
            }
            let tapped = taps.as_ref().is_none_or(|visits| visits.iter().all(|&v| v < il));
            if Some(il) == c.last_token_from() && n > rows_out && multi_table.is_none() && tapped {
                let gone = n - rows_out;
                x.drain(..gone * embd);
                pos.drain(..gone);
                if let Some(per) = &mut per {
                    per.drain(..gone * c.n_layer * c.n_embd_per_layer);
                }
                n = rows_out;
            }
            // A window layer (gemma3, gemma4 and the others with one) rotates with its own base and hides cached
            // tokens that are n_swa or more positions back.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model::get_rope_freq_base
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-hparams.h llama_hparams::is_masked_swa
            let window = c.swa_layers[il].then_some(c.n_swa);
            let rope = if window.is_some() { &self.rope_swa } else { &self.rope };
            // The block's own sizes, and whether it stores K and V (gemma4's blocks differ in both).
            let shape = c.layers[il];
            let (qw, kvw, d) = (shape.q_width(), shape.kv_width(), shape.d);
            let stores_kv = il < c.n_layer_kv;
            let mut h = x.clone();
            residual_norm(&mut h, embd, c.norm_groups, c.eps, &block.attn_norm);
            let (qkv, q_norm, k_norm, attn_out, gated, head_gate, sinks) = match &block.mixer {
                Mixer::Attention { qkv, q_norm, k_norm, attn_out, gated, head_gate, sinks } => {
                    (qkv, q_norm, k_norm, attn_out, *gated, head_gate, sinks.as_deref())
                }
                Mixer::Linear(la) => {
                    let mut attn = self.linear_attention(la, &h, n, il, cache)?;
                    if let Some(norm) = &block.post_attn_norm {
                        kernels::rms_norm(&mut attn, embd, c.eps, norm);
                    }
                    add(&mut x, &attn);
                    self.feed_forward(block, &mut x, n)?;
                    continue;
                }
                Mixer::Kda(kda) => {
                    let attn = self.kda_attention(kda, &h, n, il, cache)?;
                    add(&mut x, &attn);
                    self.feed_forward(block, &mut x, n)?;
                    continue;
                }
                Mixer::Mla(m) => {
                    let mut a = self.latent_attention(m, &h, &pos, il, cache, kq_scale)?;
                    // bailingmoe3: each head's d_v output values are multiplied by the sigmoid of that head's
                    // gate, a projection of the block's normed input.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::graph::graph
                    if let Some(gate) = &m.head_gate {
                        let dv = c.mla.expect("a latent-attention block has its sizes").d_v;
                        let g = gate.apply(&h, n)?;
                        for (values, &gv) in a.chunks_exact_mut(dv).zip(&g) {
                            let s = kernels::math::sigmoid(gv);
                            values.iter_mut().for_each(|v| *v *= s);
                        }
                    }
                    let attn = m.attn_out.apply(&a, n)?;
                    add(&mut x, &attn);
                    self.feed_forward(block, &mut x, n)?;
                    continue;
                }
                Mixer::ShortConv(sc) => {
                    let mut a = self.short_conv(sc, &h, n, il, cache)?;
                    // lfm3: when the block has a post-attention norm, it is applied to the output of either
                    // mixer (lfm2 has none).
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm3.cpp llama_model_lfm3::graph
                    if let Some(norm) = &block.post_attn_norm {
                        kernels::rms_norm(&mut a, embd, c.eps, norm);
                    }
                    // lfm2: the mixer's output is added to the residual, then the SwiGLU feed-forward of the
                    // normed sum is added to that.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2.cpp llama_model_lfm2::graph
                    add(&mut x, &a);
                    self.feed_forward(block, &mut x, n)?;
                    continue;
                }
            };
            let q_rows = if gated { 2 * qw } else { qw };
            let (mut q, mut k, mut v) = match qkv {
                Qkv::Separate { q, k: Some(k), v: Some(v) } => {
                    let [q, k, v] = apply_group(&h, n, [q, k, v])?;
                    (q, k, v)
                }
                // gemma4 without attn_v: "V is the K projection (before K's norm and RoPE)".
                Qkv::Separate { q, k: Some(k), v: None } => {
                    let [q, k] = apply_group(&h, n, [q, k])?;
                    let v = k.clone();
                    (q, k, v)
                }
                // gemma4's shared-KV block: "computes its query only".
                Qkv::Separate { q, k: None, .. } => (q.apply(&h, n)?, Vec::new(), Vec::new()),
                Qkv::Fused(fused) => {
                    let y = fused.apply(&h, n)?;
                    let width = q_rows + 2 * kvw;
                    let part = |from: usize, len: usize| -> Vec<f32> {
                        y.chunks_exact(width).flat_map(|r| r[from..from + len].iter().copied()).collect()
                    };
                    (part(0, q_rows), part(q_rows, kvw), part(q_rows + kvw, kvw))
                }
            };
            // qwen35: the query projection gives, per head, d query values and then d gate values.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::graph::build_layer_attn
            let gate = if gated {
                let mut query = Vec::with_capacity(n * qw);
                let mut gate = Vec::with_capacity(n * qw);
                for head in q.chunks_exact(2 * d) {
                    query.extend_from_slice(&head[..d]);
                    gate.extend_from_slice(&head[d..]);
                }
                q = query;
                Some(gate)
            } else {
                None
            };
            if !stores_kv {
                // A block that reads an earlier block's K and V does not use what a fused projection gave for
                // its own.
                (k, v) = (Vec::new(), Vec::new());
            } else if gemma4 {
                // gemma4 divides V by its root mean square over each head (with the model's epsilon and no
                // weight) before it is stored. A weight of ones changes no bit.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
                kernels::rms_norm(&mut v, d, c.eps, &vec![1.0; d]);
            }
            // qwen3, gemma3, qwen35 and gemma4: RMSNorm over each head's d values, before RoPE; hunyuan-dense
            // after it (below).
            let norm_after_rope = c.arch.traits().qk_norm_after_rope;
            if !norm_after_rope {
                if let Some(qn) = q_norm {
                    kernels::rms_norm(&mut q, d, c.eps, qn);
                }
                if let Some(kn) = k_norm {
                    kernels::rms_norm(&mut k, d, c.eps, kn);
                }
            }
            if let Some(table) = &multi_table {
                kernels::rope_apply(&mut q, table, shape.n_head, d, shape.n_rot, neox);
                kernels::rope_apply(&mut k, table, shape.n_head_kv, d, shape.n_rot, neox);
            } else {
                // gemma4 (and lfm3): a sliding-window block rotates without frequency factors; a block that
                // attends to everything uses those of rope_freqs.weight.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_tensors
                let ff = if !c.arch.traits().swa_freq_factors && window.is_some() {
                    None
                } else {
                    self.freq_factors.as_deref()
                };
                // smollm3's every fourth block does not rotate.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/smollm3.cpp llama_model_smollm3::load_arch_hparams
                if c.rope_layers[il] {
                    kernels::rope(&mut q, &pos, shape.n_head, d, shape.n_rot, neox, rope, ff);
                    if stores_kv {
                        kernels::rope(&mut k, &pos, shape.n_head_kv, d, shape.n_rot, neox, rope, ff);
                    }
                }
            }
            // hunyuan-dense's Q and K norms come after RoPE, over each head's d values: K first, then Q.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/hunyuan-vl.cpp llama_model_hunyuan_vl::graph::graph
            if norm_after_rope {
                if let Some(kn) = k_norm {
                    kernels::rms_norm(&mut k, d, c.eps, kn);
                }
                if let Some(qn) = q_norm {
                    kernels::rms_norm(&mut q, d, c.eps, qn);
                }
            }
            if let Some(scale) = q_scale {
                q.iter_mut().for_each(|v| *v *= scale);
            }
            if stores_kv {
                cache.append(il, &k, &v);
            }

            // gemma4's shared-KV blocks attend to an earlier block's K and V; the others to their own.
            // The query heads are grouped by the K/V heads of the block that stored them: n_head divided by
            // that block's K/V head count query heads to each.
            let source = c.kv_layer(il);
            let read = config::LayerShape { n_head_kv: c.kv_source_shape(il).n_head_kv, ..shape };
            let block_end = if window.is_some() { block_end } else { None };
            let mut a = self.attention(&q, &pos, cache, source, read, kq_scale, window, block_end, sinks);
            // "The attention output, before attn_output, is multiplied by the sigmoid of the gate half."
            if let Some(gate) = gate {
                a.iter_mut().zip(&gate).for_each(|(v, g)| *v *= kernels::math::sigmoid(*g));
            }
            // spark2_5: attn_gate projects the block's normed input (the h that feeds attn_qkv) to one value
            // per query head; its sigmoid multiplies all d values of that head's attention output before
            // attn_output.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/spark2-5.cpp llama_model_spark2_5::graph::graph
            // muse-glimmer: attn_gate gives one value for each value of the attention output, its sigmoid the factor.
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::graph::graph
            if let Some(head_gate) = head_gate
                && c.arch.traits().head_gate == crate::model::traits::HeadGate::Full
            {
                let g = head_gate.apply(&h, n)?;
                a.iter_mut().zip(&g).for_each(|(v, gv)| *v *= kernels::math::sigmoid(*gv));
            } else if let Some(head_gate) = head_gate {
                let g = head_gate.apply(&h, n)?;
                for (row, gates) in a.chunks_exact_mut(qw).zip(g.chunks_exact(shape.n_head)) {
                    for (values, &gv) in row.chunks_exact_mut(d).zip(gates) {
                        let s = kernels::math::sigmoid(gv);
                        values.iter_mut().for_each(|v| *v *= s);
                    }
                }
            }
            let mut attn = attn_out.apply(&a, n)?;
            // The post-attention and post-feed-forward norms (gemma3 and others) are applied to the
            // sublayer's output, before it is added to the residual.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::graph
            if let Some(norm) = &block.post_attn_norm {
                let eps = c.arch.traits().post_norm_eps.unwrap_or(c.eps);
                kernels::rms_norm(&mut attn, embd, eps, norm);
            }
            // granite scales each sublayer's output by residual_scale when it is not 0.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/granite.cpp llama_model_granite::graph::build_layer_ffn
            if c.residual_scale != 0.0 {
                attn.iter_mut().for_each(|v| *v *= c.residual_scale);
            }
            add(&mut x, &attn);
            self.feed_forward(block, &mut x, n)?;
            if let Some(per) = &per {
                self.per_layer_output(block, il, per, &mut x, n)?;
            }
            // gemma4: the block's output is multiplied by its layer_output_scale when it has one.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
            if let Some(scale) = block.out_scale {
                x.iter_mut().for_each(|v| *v *= scale);
            }
            // qwen3vl: after block il, for il < n_deepstack_layers, values (il + 1) * n_embd to (il + 2) * n_embd of
            // each input row are added to that row's hidden state, after the feed-forward residual and before the
            // next block.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3vl.cpp llama_model_qwen3vl::graph::graph
            if let Some(features) = deepstack.get(il) {
                add(&mut x, features);
            }
        }
        if let (Some(visits), Some(all_pos)) = (&taps, &all_pos) {
            // In the drafter's order.
            let features: Vec<Vec<f32>> = visits
                .iter()
                .map(|v| kept.iter().find(|(il, _)| il == v).map(|(_, rows)| rows.clone()).unwrap_or_default())
                .collect();
            cache.push_features(&features, all_pos, embd);
        }

        // Only the last `keep` tokens' logits are needed (and the last `extra_hidden` rows' hidden states); a
        // product of several rows gives each the bits it gets alone (`kernels::linear_rows`).
        let mut all = x[(n - rows_out) * embd..].to_vec();
        residual_norm(&mut all, embd, c.norm_groups, c.eps, &self.output_norm);
        let extra: Vec<Logits> = all[(rows_out - extra_hidden) * embd..]
            .chunks_exact(embd)
            .map(|row| Logits::from_vec(row.to_vec()))
            .collect();
        let last = &all[(rows_out - keep) * embd..];
        if hidden {
            return Ok((last.chunks_exact(embd).map(|row| Logits::from_vec(row.to_vec())).collect(), extra));
        }
        let mut logits = self.output.apply(last, keep)?;
        // muse-glimmer multiplies the logits by logit_scale before the soft-capping (1 for the others).
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::graph::graph
        if c.logit_multiplier != 1.0 {
            logits.iter_mut().for_each(|v| *v *= c.logit_multiplier);
        }
        // When final_logit_softcapping c is not 0 (gemma3 and others), the logits become tanh(logits / c) * c.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::graph
        let cap = c.final_logit_softcapping;
        if cap != 0.0 {
            // On the thread pool: one thread takes 9 ms for Gemma's 262,144 logits.
            kernels::pool::global().for_each_chunk_mut(&mut logits, 4096, |_, chunk| {
                chunk.iter_mut().for_each(|v| *v = kernels::math::tanh(*v / cap) * cap);
            });
        }
        // granite multiplies the logits by 1 / logit_scale (1 for the others, which changes no bit).
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/granite.cpp llama_model_granite::graph::graph
        if c.logit_scale != 1.0 {
            let inverse = 1.0 / c.logit_scale;
            logits.iter_mut().for_each(|v| *v *= inverse);
        }
        if keep == 1 {
            return Ok((vec![Logits::from_vec(logits)], extra));
        }
        Ok((logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect(), extra))
    }

    /// gemma4's per-layer vectors, before the first block: `per[t, il]`, `n_embd_per_layer` values for
    /// each token `t` and block `il`, from the token ids and `x`, the token embeddings already scaled.
    ///
    /// In this order, every scalar in float32: `e` is the token's row of `per_layer_token_embd` times
    /// sqrt(n_embd_per_layer); `pr` is `per_layer_model_proj` applied to `x`, times 1 / sqrt(n_embd); each vector of
    /// `pr` is RMS-normed and multiplied by `per_layer_proj_norm`; and `per = (pr + e) * (1 / sqrt(2))`.
    // UPSTREAM transformers v5.22.2 models/gemma4/modeling_gemma4.py project_per_layer_inputs: the order followed.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::project_per_layer_inputs:
    // the same values, with the two scales folded into the norm's weight and epsilon.
    fn per_layer_inputs(&self, pli: &PerLayerInput, tokens: &[u32], x: &[f32]) -> Result<Vec<f32>> {
        let c = &self.config;
        let (n, pl) = (tokens.len(), c.n_embd_per_layer);
        let e = self.per_layer_embeddings(pli, tokens)?;
        let mut per = pli.model_proj.apply(x, n)?;
        // A float32 division of two float32 values: the same as rounding the double quotient, so
        // 1 / sqrt(n_embd) in float32 has one value however it is computed.
        let pr_scale = 1.0 / (c.n_embd as f32).sqrt();
        per.iter_mut().for_each(|v| *v *= pr_scale);
        kernels::rms_norm(&mut per, pl, c.eps, &pli.proj_norm);
        let half = (1.0f64 / 2.0f64.sqrt()) as f32;
        per.iter_mut().zip(&e).for_each(|(p, e)| *p = (*p + e) * half);
        Ok(per)
    }

    /// The first part of [`Model::per_layer_inputs`], which the GPU pass shares: each token's rows of
    /// `per_layer_token_embd` (`n_layer * n_embd_per_layer` values), times `sqrt(n_embd_per_layer)`.
    fn per_layer_embeddings(&self, pli: &PerLayerInput, tokens: &[u32]) -> Result<Vec<f32>> {
        let c = &self.config;
        let pl = c.n_embd_per_layer;
        let mut e = kernels::rows(&pli.token_embd, tokens)?;
        let e_scale = (pl as f32).sqrt();
        e.iter_mut().for_each(|v| *v *= e_scale);
        Ok(e)
    }

    /// gemma4's per-layer term at the end of block `il`, added to `x` (the block's output so far):
    /// `y + rms_norm(linear(gelu_tanh(linear(y, inp_gate)) * per[:, il], proj)) * post_norm`
    /// (after the feed-forward and its residual add).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
    fn per_layer_output(&self, block: &Block, il: usize, per: &[f32], x: &mut [f32], n: usize) -> Result<()> {
        let c = &self.config;
        let Some(plb) = &block.per_layer else { return Ok(()) };
        let pl = c.n_embd_per_layer;
        let mut g = plb.inp_gate.apply(x, n)?;
        // per[:, il]: block il's vector of each token.
        let mine: Vec<f32> = (0..n)
            .flat_map(|t| per[(t * c.n_layer + il) * pl..(t * c.n_layer + il + 1) * pl].iter().copied())
            .collect();
        kernels::geglu(&mut g, &mine);
        let mut y = plb.proj.apply(&g, n)?;
        kernels::rms_norm(&mut y, c.n_embd, c.eps, &plb.post_norm);
        add(x, &y);
        Ok(())
    }
}

/// `x += y`.
fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
