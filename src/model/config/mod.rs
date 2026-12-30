//! # Model hyperparameters
//!
//! The numbers that shape a model (width, number of layers, heads, RoPE settings, ...), read from GGUF
//! metadata, with a default for each key a converter may leave out.
//!
//! The fields have short names (`n_embd`, `n_head_kv`, ...), with `d` for the head size.
//!
//! What a model must satisfy to load (each architecture's own checks are at its keys in the code):
//!
//! - key_length, value_length and rope.dimension_count are equal, as llama's, qwen2's, qwen3's and most other
//!   graphs need. gemma3 and gemma4 ask it of the first two only; phi3 (Phi-4 mini), spark2_5 and the Qwen 3.5
//!   family may rotate fewer values than a head has; the latent-attention architectures check their own sizes.
//! - A per-layer key (head counts, feed-forward width) given as an array whose values differ does not load for
//!   llama, qwen2, qwen3 and the other architectures whose graph uses the layer-0 value for every block. gemma3,
//!   phi3, qwen3moe and the others listed in the code take the layer-0 value without that check; gemma4 reads every
//!   block's value.
//! - attention.scale, attention.sliding_window, the YaRN keys and (llama) expert_weights_scale and
//!   expert_shared_feed_forward_length are not read for llama, qwen2 and qwen3: their defaults apply even when the
//!   file has them, and [`yarn_defaults`] holds the YaRN ones.
//! - gemma3 reads the sliding window, its pattern and its RoPE base, and the logit soft-capping. phi3's query width,
//!   head_count * key_length, is the embedding length, and its sliding window is ignored, with a note.
//! - qwen3moe, mellum, flint and the other mixtures of experts need expert_count and expert_used_count above 0;
//!   granite needs logit_scale; lfm3 needs its window, a pattern with at least one window block, and the window
//!   blocks' RoPE base; k2-horizon's group_norm_groups divides the width; flint needs its patterns, its window and
//!   its expert keys. Required tensors (lfm3's post-norms in pairs, mellum's and flint's output.weight) are checked
//!   when the model is loaded (`model`).
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams: the shared keys

use std::path::Path;

mod arch;
mod archs;
pub use arch::Architecture;
pub(crate) use arch::DenseGate;
pub(crate) use archs::ASSISTANT_KEY;
use archs::*;

use crate::canonical::{ArrayValue, Metadata, TypedValue};
use crate::error::{Error, Result};

/// Which values of a head RoPE rotates together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RopeType {
    /// Consecutive pairs (i, i + 1).
    Norm,
    /// Pairs half a rotation apart (i, i + n_rot/2): Hugging Face's `rotate_half`.
    Neox,
}

/// `{arch}.rope.scaling.type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RopeScaling {
    /// `none`.
    None,
    /// `linear` (the default when the key is absent).
    Linear,
    /// `yarn`.
    Yarn,
    /// `longrope`.
    LongRope,
}

/// The hyperparameters of one model.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ModelConfig {
    /// Which graph to run.
    pub arch: Architecture,
    /// Vocabulary size: the number of `tokenizer.ggml.tokens`, or for a Hugging Face checkpoint the
    /// `vocab_size` of its config (the rows of the embedding).
    pub n_vocab: usize,
    /// Model width.
    pub n_embd: usize,
    /// Number of blocks.
    pub n_layer: usize,
    /// Training context length.
    pub n_ctx_train: usize,
    /// How the hidden states of an input become one embedding (`{arch}.pooling_type`; none when the file does not
    /// say).
    pub pooling: crate::embedding::Pooling,
    /// Query heads (block 0's; [`ModelConfig::layers`] has every block's).
    pub n_head: usize,
    /// Key/value heads (fewer than `n_head` for grouped-query attention).
    pub n_head_kv: usize,
    /// Head size of Q, K and V (gemma4: of the blocks that attend to everything).
    pub d: usize,
    /// Values of each head that RoPE rotates.
    pub n_rot: usize,
    /// Feed-forward width (block 0's).
    pub n_ff: usize,
    /// Every block's head counts, head size, rotated values and feed-forward width. The same for every
    /// block except in gemma4.
    pub layers: Vec<LayerShape>,
    /// The blocks that compute and store their own K and V: 0 to `n_layer_kv - 1`. Every block but
    /// in gemma4, whose later blocks read an earlier block's ([`ModelConfig::kv_layer`]).
    pub n_layer_kv: usize,
    /// A Gemma 4 assistant's blocks read another model's stored K and V, not their own or an earlier block's: the
    /// target's blocks and their sizes ([`ForeignKv`], set by `model::assistant`). `None` for every other model.
    pub foreign_kv: Option<ForeignKv>,
    /// gemma4: the width of the per-layer token embedding; 0 when there is none, and for the others.
    pub n_embd_per_layer: usize,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// RoPE base frequency.
    pub rope_freq_base: f32,
    /// RoPE scaling type.
    pub rope_scaling: RopeScaling,
    /// `1 / rope.scaling.factor`, or 1.
    pub rope_freq_scale: f32,
    /// YaRN original context (and the longrope long/short switch).
    pub n_ctx_orig_yarn: usize,
    /// `rope.scaling.attn_factor`.
    pub rope_attn_factor: f32,
    /// `rope.scaling.yarn_ext_factor`: how much of the unscaled rotation YaRN mixes back in; below 0 (the default)
    /// means 1 when the scaling type is YaRN and 0 otherwise.
    pub yarn_ext_factor: f32,
    /// `rope.scaling.yarn_attn_factor`, the attention factor when YaRN is off (with it on, the factor comes from
    /// the scaling factor instead).
    pub yarn_attn_factor: f32,
    /// `rope.scaling.yarn_beta_fast`, where YaRN's blend between scaled and unscaled rotation begins.
    pub yarn_beta_fast: f32,
    /// `rope.scaling.yarn_beta_slow`, where it ends.
    pub yarn_beta_slow: f32,
    /// Experts (llama only; 0 is the dense feed-forward).
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Sliding-window length in tokens (gemma3 only; 0 means every layer attends to everything).
    pub n_swa: usize,
    /// For each layer, whether it attends to the window only. All false when `n_swa` is 0.
    pub swa_layers: Vec<bool>,
    /// RoPE base of the window layers (gemma3 only).
    pub rope_freq_base_swa: f32,
    /// `final_logit_softcapping`: the logits are `tanh(logits / c) * c` (gemma3 only; 0 means off).
    pub final_logit_softcapping: f32,
    /// granite and smollm3: `attention.scale`, the scores' scale in place of 1 / sqrt(d); 0 when the key is
    /// absent or 0, which keeps 1 / sqrt(d). Not read for llama.
    pub attention_scale: f32,
    /// granite: `embedding_scale`, which multiplies the token embedding when it is not 0;
    /// 0 for the others.
    pub embedding_scale: f32,
    /// granite: `residual_scale`, which multiplies each block's attention output and feed-forward output
    /// before their residual adds, when it is not 0; 0 for the others.
    pub residual_scale: f32,
    /// granite: `logit_scale` (required): the logits are multiplied by 1 / it. 1 for the others.
    pub logit_scale: f32,
    /// muse-glimmer: `logit_scale` (required): the logits are multiplied by it, before the soft-capping. 1 for the
    /// others.
    pub logit_multiplier: f32,
    /// For each block, whether its attention rotates Q and K: false in smollm3's every fourth block, true
    /// everywhere else.
    pub rope_layers: Vec<bool>,
    /// k2-horizon: `attention.group_norm_groups`, the slices each residual-stream RMS norm normalises on its own;
    /// 1, an ordinary RMS norm, for the others.
    pub norm_groups: usize,
    /// qwen35: the RoPE sections (t, h, w, e) of `rope.dimension_sections`; all zero otherwise.
    pub rope_sections: [usize; 4],
    /// qwen3vl: `n_deepstack_layers`, the DeepStack feature vectors a picture row carries after its embedding, one
    /// for each of the first blocks; 0 otherwise.
    pub n_deepstack: usize,
    /// qwen4exp: hyper-connections, QSA and PLE (`None` for every other architecture).
    pub hyper: Option<HyperConfig>,
    /// inkling2_loop: its own hyperparameters (`None` for every other architecture).
    pub inkling: Option<InklingConfig>,
    /// deepseek4: its own hyperparameters (`None` for every other architecture).
    pub deepseek4: Option<Deepseek4Config>,
    /// glm5-next: its own hyperparameters (`None` for every other architecture).
    pub glm5: Option<Glm5Config>,
    /// nemotron_h_moe's Mamba-2 sizes and block kinds; `None` for every other architecture.
    pub nemotron: Option<NemotronConfig>,
    /// nemochonk's own sizes and block kinds; `None` for every other architecture.
    pub nemochonk: Option<NemochonkConfig>,
    /// For each language block, whether it is linear attention (qwen35, bailingmoe3's KDA blocks) or a short
    /// convolution (lfm2); all false otherwise.
    pub recurrent: Vec<bool>,
    /// The sizes of the linear-attention blocks (qwen35; bailingmoe3's KDA blocks, with as many key heads as
    /// value heads).
    pub ssm: Option<SsmConfig>,
    /// lfm2: `shortconv.l_cache`, the taps of the short convolution; 0 for the others.
    pub l_cache: usize,
    /// lfm2moe: `leading_dense_block_count`, the first blocks, which keep the dense feed-forward; 0
    /// for the others.
    pub n_dense_lead: usize,
    /// How router logits become expert scores: softmax for llama and qwen35moe; lfm2moe's
    /// `expert_gating_func`.
    pub gating: MoeGating,
    /// The width of one expert's feed-forward: `n_ff` for llama, `expert_feed_forward_length` for
    /// qwen35moe.
    pub n_ff_exp: usize,
    /// The width of qwen35moe's shared expert, and deepseek2's shared experts together; 0 otherwise.
    pub n_ff_shexp: usize,
    /// Whether the chosen experts' weights are divided by their sum: always but in deepseek2, which
    /// does it when `expert_weights_norm` is true.
    pub moe_renormalise: bool,
    /// deepseek2's `expert_weights_scale`: the chosen weights are multiplied by it unless it is 0 or 1;
    /// 1 for the others.
    pub moe_weights_scale: f32,
    /// deepseek2's `expert_group_count` and `expert_group_used_count`: with more than one group, the
    /// experts are chosen within the best groups. 0 for the others.
    pub n_expert_groups: usize,
    /// The groups kept when `n_expert_groups` is more than 1.
    pub n_group_used: usize,
    /// `rope_yarn_log_mul`: deepseek2's `rope.scaling.yarn_log_multiplier / 0.1`; 0 for the others.
    pub rope_yarn_log_mul: f32,
    /// deepseek2's multi-head latent attention sizes, and bailingmoe3's in its MLA blocks; `None` for the others.
    pub mla: Option<MlaConfig>,
    /// bailingmoe3: `kda.gate_lower_bound`, the most negative log decay of a KDA block (below 0); 0 for the others.
    pub kda_gate_lower_bound: f32,
    /// Things about the file a user should be told, for the caller to show as warnings.
    pub notes: Vec<String>,
}

/// The sizes of deepseek2's multi-head latent attention.
///
/// Each query head has `d_nope` values that are not rotated and `d_rope` that are; keys and values come
/// from one latent of `kv_lora_rank` values per token and one rotated key part of `d_rope` values shared
/// by the heads. The block's [`LayerShape`] is that of the attention tenslib runs: in a file with
/// `attn_kv_b`, ordinary multi-head attention with heads of `d_k` values, the rotated part first
/// (`Model::forward` says why) and the values padded to `d_k` with zeros; in an MLA file (`absorbed`),
/// multi-query attention over the cached [latent, rotated key] rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MlaConfig {
    /// `d_k - d_rope`: the unrotated part of a query head.
    pub d_nope: usize,
    /// `rope.dimension_count`: the rotated part of a query head and of the shared key part.
    pub d_rope: usize,
    /// The query and key head size: `attention.key_length_mla` in an MLA file, else `key_length`.
    pub d_k: usize,
    /// The value head size: `attention.value_length_mla` in an MLA file, else `value_length`.
    pub d_v: usize,
    /// `attention.q_lora_rank`: the rank of the query compression; 0 in a lite model (plain `attn_q`).
    pub q_lora_rank: usize,
    /// `attention.kv_lora_rank`: the width of the latent.
    pub kv_lora_rank: usize,
    /// An MLA file (`key_length_mla` and `value_length_mla` set, `attn_k_b` and `attn_v_b`); otherwise
    /// a file with `attn_kv_b`.
    pub absorbed: bool,
}

impl MlaConfig {
    /// The values of a query's and a key's row in the attention, and of a value's: the head's, or in the absorbed form the
    /// rotated part with the latent, and the latent.
    #[cfg(feature = "cuda")]
    pub(crate) fn flash_shape(&self) -> (usize, usize) {
        if self.absorbed { (self.d_rope + self.kv_lora_rank, self.kv_lora_rank) } else { (self.d_k, self.d_v) }
    }
}

/// How a router's logits become expert scores (`expert_gating_func`: 1 and 2), and gpt-oss's way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MoeGating {
    /// The softmax over the experts.
    Softmax,
    /// The sigmoid of each logit.
    Sigmoid,
    /// gpt-oss's gating: the experts are chosen by their raw logits, and their weights
    /// are the softmax over the chosen logits only.
    SoftmaxWeight,
}

/// The blocks of another model whose stored K and V a model's blocks read (a Gemma 4 assistant's of its target's), with
/// those blocks' sizes: one for the sliding-window blocks and one for the blocks that attend to everything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ForeignKv {
    /// The target's block read by the window blocks, and its sizes.
    pub window: (usize, LayerShape),
    /// The target's block read by the other blocks, and its sizes.
    pub full: (usize, LayerShape),
}

/// The attention and feed-forward sizes of one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct LayerShape {
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads; divides `n_head`.
    pub n_head_kv: usize,
    /// Head size of Q, K and V.
    pub d: usize,
    /// Values of each head that RoPE rotates, from the start of the head.
    pub n_rot: usize,
    /// Feed-forward width.
    pub n_ff: usize,
}

impl LayerShape {
    /// The query width, `n_head * d`.
    pub fn q_width(&self) -> usize {
        self.n_head * self.d
    }

    /// The key/value width, `n_head_kv * d`.
    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.d
    }
}

/// What qwen4exp adds to qwen35moe's blocks: hyper-connections, QSA's indexer, and PLE.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct HyperConfig {
    /// `hyper_connection.count`: residual streams (above 1).
    pub streams: usize,
    /// `hyper_connection.low_rank`: the width of the mixers' gate projection.
    pub low_rank: usize,
    /// QSA's indexer query heads (`attention.indexer.head_count`).
    pub indexer_heads: usize,
    /// The indexer's head size (`attention.indexer.key_length`).
    pub indexer_d: usize,
    /// The token budget (`attention.indexer.top_k`): `top_k / compress_ratio` blocks are kept.
    pub indexer_top_k: usize,
    /// `attention.compress_ratios` for the language blocks: the block size of QSA, 0 for a block without it.
    pub compress: Vec<usize>,
    /// PLE, in the one block `ple.layers` names; `None` without the key.
    pub ple: Option<PleConfig>,
}

/// qwen4exp's PLE: hashed n-gram embeddings added to the streams of one block.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PleConfig {
    /// The 0-based block that adds them (`ple.layers`).
    pub layer: usize,
    /// `ple.ngram_size`: n-grams of 2 to this many tokens.
    pub ngram: usize,
    /// `ple.heads_per_ngram`: hash heads for each length.
    pub per_gram: usize,
    /// `ple.conv_kernel`: taps of the convolution, dilated by `ngram`.
    pub kernel: usize,
    /// `ple.eos_token_id`: the token that ends an n-gram's context.
    pub eos: u32,
    /// `ple.image_token_id`: what a picture's place counts as in an n-gram; the end token where a file has none.
    pub image: u32,
    /// `embedding_length_per_layer_input`: the width of a hash head's embedding row.
    pub d: usize,
    /// `ple.layer_multipliers`: the hash's multiplier for each position of the n-gram.
    pub multipliers: Vec<u64>,
    /// `ple.head_offsets`: the first row of each head's range in `per_layer_token_embd`.
    pub offsets: Vec<u64>,
    /// `ple.head_vocab_sizes`: the number of rows of each head's range.
    pub vocab: Vec<u64>,
}

/// What inkling2_loop adds to the common hyperparameters: the clips and the relative-position bias of its attention,
/// its short convolutions, the residual blocks, SITU, and the loop over its core.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct InklingConfig {
    /// `vocab_size`: the rows of token_embd and output; the logits keep the first `n_vocab` (`vocab_size_unpadded`).
    pub n_vocab_padded: usize,
    /// `attention.qk_clip`: the largest L2 norm of a query or key head.
    pub qk_clip: f32,
    /// `attention.relative_clip`: the largest L2 norm of a relative-position query head.
    pub rel_clip: f32,
    /// `attention.relative_length`: the rank of the relative-position bias.
    pub n_rel: usize,
    /// `attention.relative_extent`: the distances with their own bias row in a full-attention layer.
    pub rel_extent: usize,
    /// `attention.log_scale_floor` and `attention.log_scale_alpha`: tau = 1 + alpha ln(max(1, (pos + 1) / floor)).
    pub log_floor: f32,
    /// See `log_floor`.
    pub log_alpha: f32,
    /// `shortconv.l_cache`: the taps of each short convolution.
    pub n_conv: usize,
    /// `attn_res.block_size`: layers per residual block.
    pub block: usize,
    /// `activation.situ_beta` and `activation.situ_linear_beta`: the soft caps of SITU's gate and up.
    pub situ_beta: f32,
    /// See `situ_beta`.
    pub situ_lb: f32,
    /// `loop.start`, `loop.end`: the core, layers `loop_start..loop_end`, run `loop_count` times.
    pub loop_start: usize,
    /// See `loop_start`.
    pub loop_end: usize,
    /// See `loop_start`.
    pub loop_count: usize,
    /// `loop.gate_rank`: the rank of the message controllers.
    pub gate_rank: usize,
    /// `block_count`: the physical layers.
    pub n_layer: usize,
}

/// DeepSeek-V4's hyperparameters beside the shared ones. The query
/// heads, the head size `d` and the rotated values `R` (the last `R` of each head) are [`ModelConfig::n_head`],
/// [`ModelConfig::d`] and [`ModelConfig::n_rot`]; the experts' are the shared ones too.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Deepseek4Config {
    /// `nextn_predict_layers`: the MTP blocks at the end, which this graph does not run.
    pub n_nextn: usize,
    /// `attention.q_lora_rank`: the query latent.
    pub q_lora: usize,
    /// `attention.sliding_window`: a key at position p0 is seen from p1 when p0 <= p1 and p1 - p0 < n_swa.
    pub n_swa: usize,
    /// `attention.output_group_count` (G) and `attention.output_lora_rank` (Ro).
    pub n_out_groups: usize,
    /// See `n_out_groups`.
    pub o_lora: usize,
    /// `attention.compress_ratios`, per trunk block: 0, 4 or 128.
    pub compress: Vec<usize>,
    /// `attention.compress_rope_freq_base`: the RoPE base of the compressed blocks and their indexers.
    pub compress_base: f32,
    /// `attention.indexer.head_count`, `key_length` and `top_k`.
    pub idx_heads: usize,
    /// See `idx_heads`.
    pub idx_d: usize,
    /// See `idx_heads`.
    pub idx_top_k: usize,
    /// `hyper_connection.count` (4), `sinkhorn_iterations` and `epsilon`.
    pub hc: usize,
    /// See `hc`.
    pub sinkhorn_iters: usize,
    /// See `hc`.
    pub hc_eps: f32,
    /// `hash_layer_count`: blocks below it route by `ffn_gate_tid2eid`.
    pub n_hash: usize,
    /// `expert_shared_count`: the shared FFN is `n_ff_exp * n_expert_shared` wide.
    pub n_expert_shared: usize,
    /// `swiglu_clamp_exp` and `swiglu_clamp_shexp` per trunk block: the SwiGLU limits (applied above 1e-6).
    pub clamp_exp: Vec<f32>,
    /// See `clamp_exp`.
    pub clamp_shexp: Vec<f32>,
    /// deepseek41: its sources, candidate blocks and Engram (`None` for deepseek4).
    pub v41: Option<Box<Deepseek41Config>>,
}

/// The kind of a nemotron_h_moe block, which has one sublayer after its norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NemotronBlock {
    /// A Mamba-2 mixer, with a recurrent state.
    Mamba,
    /// Attention without positions, over the KV cache.
    Attention,
    /// A feed-forward: the experts when the model has any, else a dense squared-ReLU feed-forward.
    FeedForward,
}

/// Nemotron-H's sizes beside the shared ones (architecture `nemotron_h_moe`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NemotronConfig {
    /// `ssm.conv_kernel`: the convolution's taps.
    pub d_conv: usize,
    /// `ssm.inner_size`: heads times head size.
    pub d_inner: usize,
    /// `ssm.state_size`: state values per group.
    pub d_state: usize,
    /// `ssm.time_step_rank`: the Mamba-2 heads.
    pub n_ssm_head: usize,
    /// `ssm.group_count`: the groups of B and C.
    pub n_group: usize,
    /// Each block's kind, from `attention.head_count_kv` and `feed_forward_length`.
    pub blocks: Vec<NemotronBlock>,
}

impl NemotronConfig {
    /// The convolution's channels: x, then B and C.
    pub fn conv_channels(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }

    /// A Mamba-2 head's size.
    pub fn head_size(&self) -> usize {
        self.d_inner / self.n_ssm_head
    }
}

/// The feed-forward of a nemochonk block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChonkFfn {
    /// None: the block is its mixer alone.
    None,
    /// `ffn_up`, the activation and `ffn_down`.
    Dense,
    /// The experts and the shared expert.
    Experts,
}

/// NemoChonk's sizes beside the shared ones (architecture `nemochonk`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NemochonkConfig {
    /// `hyper_connection.count`: the residual streams.
    pub streams: usize,
    /// The recurrent blocks' heads (`ssm.group_count`), a key's values (`ssm.state_size`), a value's
    /// (`ssm.inner_size` over the heads) and the updates a token (3, fixed in the graph).
    pub(crate) delta: crate::model::nemochonk::DeltaSizes,
    /// `ssm.conv_kernel`: the convolution's taps.
    pub d_conv: usize,
    /// `ssm.decay_min`: the least log decay; 0: none.
    pub decay_min: f32,
    /// `moe_latent_size`: the experts' width.
    pub latent: usize,
    /// Whether the experts are chosen by the router's logits plus the bias (`router_bias_space` "logit"), not by their
    /// sigmoids plus it ("score").
    pub bias_on_logits: bool,
    /// The activation's bound (16, fixed in the graph).
    pub relu_clamp: f32,
    /// `attention.indexer.head_count`, `key_length` and `top_k`, and the epsilon of its LayerNorms
    /// (`attention.layer_norm_epsilon`).
    pub idx_heads: usize,
    /// See `idx_heads`.
    pub idx_d: usize,
    /// See `idx_heads`.
    pub idx_top_k: usize,
    /// See `idx_heads`.
    pub ln_eps: f32,
    /// Each block's feed-forward; its mixer is recurrent where `attention.head_count_kv` is 0
    /// ([`ModelConfig::is_recurrent`]).
    pub ffn: Vec<ChonkFfn>,
}

impl NemochonkConfig {
    /// The convolution's channels: Q, then each update's K, then each update's V.
    pub fn conv_channels(&self) -> usize {
        let s = self.delta;
        s.heads * (s.d + s.updates * (s.d + s.v))
    }
}

/// GLM-5.3-Flash's hyperparameters beside the shared ones. The KDA
/// sizes are [`ModelConfig::ssm`]'s (`n_head` heads of `kda.head_dim`), the experts the shared ones.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Glm5Config {
    /// `attention.q_lora_rank`, `kv_lora_rank`, `key_length_mla` (dk), `value_length_mla` (dv).
    pub q_lora: usize,
    /// See `q_lora`.
    pub kv_lora: usize,
    /// See `q_lora`.
    pub dk: usize,
    /// See `q_lora`.
    pub dv: usize,
    /// `attention.layer_norm_epsilon`: the indexer key LayerNorm's (default 0).
    pub ln_eps: f32,
    /// `kda.gate_lower_bound`; `None` (absent): the softplus gate.
    pub kda_lb: Option<f32>,
    /// `attention.indexer.head_count`, `key_length`, `top_k`, `kpool`, `kpool_select_tail`.
    pub idx_heads: usize,
    /// See `idx_heads`.
    pub idx_d: usize,
    /// See `idx_heads`.
    pub idx_top_k: usize,
    /// See `idx_heads`.
    pub kpool: usize,
    /// See `idx_heads`.
    pub kpool_tail: bool,
    /// `attention.indexer.types` per trunk block: true runs its indexer, false reuses the latest selection.
    pub idx_types: Vec<bool>,
    /// `hyper_connection.count` (4), `sinkhorn_iterations` and `epsilon`.
    pub hc: usize,
    /// See `hc`.
    pub sinkhorn_iters: usize,
    /// See `hc`.
    pub hc_eps: f32,
    /// `swiglu_clamp_exp` and `swiglu_clamp_shexp` per trunk block (the second also the dense blocks').
    pub clamp_exp: Vec<f32>,
    /// See `clamp_exp`.
    pub clamp_shexp: Vec<f32>,
}

/// What DeepSeek-V4.1 has beside deepseek4's hyperparameters.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Deepseek41Config {
    /// `attention.kv_source_layers`: the blocks that make compressed rows.
    pub kv_sources: Vec<usize>,
    /// `attention.indexer.source_layers`: the blocks that choose rows.
    pub idx_sources: Vec<usize>,
    /// `attention.indexer.candidate_source_layer` (-1: none), `candidate_top_k_blocks`, `candidate_block_size`.
    pub cand_src: Option<usize>,
    /// See `cand_src`.
    pub cand_top_k: usize,
    /// See `cand_src`.
    pub cand_bs: usize,
    /// Engram, when `ple.layers` names blocks.
    pub engram: Option<EngramConfig>,
}

impl Deepseek41Config {
    /// The latest kv source at or before block `il` (`latest(kv_sources, il)`).
    pub fn kv_source(&self, il: usize) -> Option<usize> {
        self.kv_sources.iter().copied().rev().find(|&s| s <= il)
    }

    /// The latest index source at or before block `il`.
    pub fn idx_source(&self, il: usize) -> Option<usize> {
        self.idx_sources.iter().copied().rev().find(|&s| s <= il)
    }
}

/// DeepSeek-V4.1's Engram (`ple.*`, `engram.*` keys): which blocks, the n-gram hash and its tables.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EngramConfig {
    /// `ple.layers`, increasing.
    pub layers: Vec<usize>,
    /// `ple.ngram_size`, `ple.heads_per_ngram`, `embedding_length_per_layer_input`.
    pub ngram: usize,
    /// See `ngram`.
    pub heads: usize,
    /// See `ngram`.
    pub dim: usize,
    /// `ple.layer_multipliers`: `ngram` a block.
    pub mult: Vec<u64>,
    /// `ple.head_offsets` and `ple.head_vocab_sizes`: `(ngram - 1) * heads` a block.
    pub offsets: Vec<u64>,
    /// See `offsets`.
    pub sizes: Vec<u64>,
    /// `engram.token_map[engram.pad_token_id]`: the id a blocked slot takes.
    pub pad: i64,
    /// `engram.token_map`: token id -> compressed id.
    pub map: Vec<i32>,
}

impl EngramConfig {
    /// The columns of a block: `(ngram - 1) * heads`.
    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }
}

impl InklingConfig {
    /// The cache's layer slots: one per physical layer for the first pass, and one per core layer for each later pass
    /// (`n_layer + (loop_count - 1) * (loop_end - loop_start)` in all).
    pub fn slots(&self) -> usize {
        self.n_layer + (self.loop_count - 1) * (self.loop_end - self.loop_start)
    }

    /// The slot of layer `il` in pass `pass` (0 for the layers outside the core): `il` in the first pass; in a later
    /// pass, one of the slots after the physical layers', `n_layer + (pass - 1) * (loop_end - loop_start) + (il -
    /// loop_start)`.
    pub fn slot(&self, pass: usize, il: usize) -> usize {
        if pass == 0 {
            il
        } else {
            self.n_layer + (pass - 1) * (self.loop_end - self.loop_start) + (il - self.loop_start)
        }
    }

    /// The physical layer whose weights slot `slot` runs.
    pub fn slot_layer(&self, slot: usize) -> usize {
        if slot < self.n_layer {
            slot
        } else {
            self.loop_start + (slot - self.n_layer) % (self.loop_end - self.loop_start)
        }
    }
}

impl PleConfig {
    /// The number of hash heads: `(ngram - 1) * per_gram`.
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.per_gram
    }
}

/// The sizes of a linear-attention block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SsmConfig {
    /// `ssm.conv_kernel`: taps of the causal convolution.
    pub d_conv: usize,
    /// `ssm.inner_size`: value width, `n_v_heads * d_state`.
    pub d_inner: usize,
    /// `ssm.state_size`: the head size, of keys and of values.
    pub d_state: usize,
    /// `ssm.time_step_rank`: value heads.
    pub n_v_heads: usize,
    /// `ssm.group_count`: key heads; divides `n_v_heads`.
    pub n_k_heads: usize,
}

impl SsmConfig {
    /// Width of the joint Q, K, V projection: `2 * n_k_heads * d_state + d_inner`.
    pub fn conv_width(&self) -> usize {
        2 * self.n_k_heads * self.d_state + self.d_inner
    }
}

/// The defaults of the YaRN settings a file may leave out: a file's `rope.scaling.yarn_*` keys replace them (read
/// for every architecture).
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-hparams.h llama_hparams: yarn_ext_factor, yarn_attn_factor, yarn_beta_*
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams: the optional yarn_* keys
pub mod yarn_defaults {
    /// `yarn_ext_factor`: -1 means "decide from the scaling type".
    pub const EXT_FACTOR: f32 = -1.0;
    /// `yarn_attn_factor`.
    pub const ATTN_FACTOR: f32 = 1.0;
    /// `yarn_beta_fast`.
    pub const BETA_FAST: f32 = 32.0;
    /// `yarn_beta_slow`.
    pub const BETA_SLOW: f32 = 1.0;
}

impl ModelConfig {
    /// The parameters the graph passes to RoPE, worked out from the model's own settings (none of them is
    /// overridden).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-context.cpp llama_context::llama_context: the YaRN factors
    pub fn rope_params(&self) -> crate::kernels::RopeParams {
        let hp = self;
        let mut freq_scale = hp.rope_freq_scale;
        if hp.rope_scaling == RopeScaling::None {
            freq_scale = 1.0;
        }
        let mut ext = hp.yarn_ext_factor;
        if ext < 0.0 {
            ext = if hp.rope_scaling == RopeScaling::Yarn { 1.0 } else { 0.0 };
        }
        let mut attn = hp.yarn_attn_factor;
        if ext != 0.0 {
            let factor = 1.0 / freq_scale;
            let mscale = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * crate::kernels::math::ln(s) + 1.0 };
            // With a YaRN log multiplier, the factor is the ratio of two mscales: the first takes 1, or for deepseek2
            // the multiplier itself when it is not 1; the second takes the multiplier. Only deepseek2 reads the
            // multiplier; the others have llama.cpp's default of 0.
            let log_mul = hp.rope_yarn_log_mul;
            attn = if log_mul != 0.0 {
                let m = if hp.arch == Architecture::Deepseek2 && log_mul != 1.0 { log_mul } else { 1.0 };
                mscale(factor, m) / mscale(factor, log_mul)
            } else {
                mscale(factor, 1.0)
            };
            attn *= 1.0 / (1.0 + 0.1 * crate::kernels::math::ln(factor));
        }
        attn *= hp.rope_attn_factor;
        // With YaRN on, the attention factor comes from the scaling factor alone (mellum's full blocks rely on this):
        // a file's rope.scaling.yarn_attn_factor counts only when YaRN is off, as in llama.cpp's context.
        crate::kernels::RopeParams {
            freq_base: hp.rope_freq_base,
            freq_scale,
            ext_factor: ext,
            attn_factor: attn,
            beta_fast: hp.yarn_beta_fast,
            beta_slow: hp.yarn_beta_slow,
            n_ctx_orig: hp.n_ctx_orig_yarn,
        }
    }

    /// Reads the hyperparameters from GGUF metadata.
    ///
    /// # Errors
    ///
    /// - [`Error::Unsupported`] for an architecture tenslib does not run.
    /// - [`Error::RuleViolation`] for the checks this makes (head sizes that differ, per-layer arrays whose
    ///   values differ, and each architecture's own), and [`Error::Malformed`] for a missing required key.
    pub fn from_gguf(metadata: &Metadata, path: &Path) -> Result<Self> {
        Self::from_gguf_with_vocab(metadata, path, None)
    }

    /// As [`ModelConfig::from_gguf`], for metadata that may come without a tokenizer.
    ///
    /// A GGUF file carries its vocabulary, and the vocabulary size is taken from it. Metadata
    /// derived from a Hugging Face checkpoint ([`crate::model::hf_checkpoint`]) has no
    /// `tokenizer.ggml.tokens`; its caller passes the config's `vocab_size` as `n_vocab` instead.
    /// `None` means "count `tokenizer.ggml.tokens`".
    ///
    /// # Errors
    ///
    /// As [`ModelConfig::from_gguf`]; the missing-vocabulary error only when `n_vocab` is `None`.
    pub fn from_gguf_with_vocab(metadata: &Metadata, path: &Path, n_vocab: Option<usize>) -> Result<Self> {
        let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
        let arch = Architecture::from_gguf(metadata, path)?;
        let arch_name = arch.name();
        let key = |name: &str| format!("{arch_name}.{name}");
        let get = |name: &str| metadata.get(&key(name));
        let uint = |name: &str| get(name).and_then(TypedValue::as_u64).map(|v| v as usize);
        let required =
            |name: &str| uint(name).ok_or_else(|| malformed(format!("{} is required but missing", key(name))));
        let float = |name: &str| get(name).and_then(TypedValue::as_f64).map(|v| v as f32);
        let rule = |detail: String| Error::RuleViolation {
            path: path.to_path_buf(),
            rule: &crate::rules::MODEL_HYPERPARAMETERS,
            detail,
        };
        // Sizes and counts are 32-bit numbers in llama.cpp, which refuses a key of another type. An integer under the
        // architecture's keys that is larger is refused before any is used, so that the sums and the products of two
        // that follow cannot overflow. The hash constants of the n-gram embeddings are 64-bit there too; they are
        // checked where they are read.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-hparams.h llama_hparams
        const WIDE: [&str; 3] = ["ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes"];
        let prefix = format!("{arch_name}.");
        for (name, value) in metadata.iter() {
            let Some(own) = name.strip_prefix(prefix.as_str()) else { continue };
            let too_large = |v: u64| v > u64::from(u32::MAX);
            let large = match value {
                TypedValue::Array(values) => values.to_u64_vec().is_some_and(|v| v.into_iter().any(too_large)),
                value => value.as_u64().is_some_and(too_large),
            };
            if large && !WIDE.contains(&own) {
                return Err(rule(format!("{name} holds a value above 4294967295, larger than a size can be")));
            }
        }

        let n_embd = required("embedding_length")?;
        // The blocks in the file. For qwen35 the last `nextn_predict_layers` of them are multi-token
        // prediction blocks, which a text graph does not run; `n_layer` counts the others. Per-layer arrays have
        // an entry for every block in the file. llama.cpp accepts 1 to 512 blocks.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams
        let n_layer_all = required("block_count")?;
        if !(1..=512).contains(&n_layer_all) {
            return Err(malformed(format!("{} is {n_layer_all}; 1 to 512 blocks are supported", key("block_count"))));
        }
        // bailingmoe3, deepseek4 and glm5-next end with such blocks too. For deepseek4, `Model::from_canonical` takes
        // the count as 0 for a file without their tensors, as llama.cpp does.
        let n_nextn = if arch.is_qwen35()
            || arch == Architecture::BailingMoe3
            || arch.is_deepseek4()
            || arch == Architecture::Glm5Next
            || arch == Architecture::NemotronHMoe
            || arch == Architecture::Nemochonk
        {
            uint("nextn_predict_layers").unwrap_or(0)
        } else {
            0
        };
        if n_nextn >= n_layer_all {
            return Err(malformed(format!("{} leaves no block to run", key("nextn_predict_layers"))));
        }
        let n_layer = n_layer_all - n_nextn;
        let n_ctx_train = required("context_length")?;

        // A per-layer key is a scalar, which holds for every block, or an array of block_count values.
        let per_layer_values = |name: &str, default: usize| -> Result<Vec<usize>> {
            match get(name) {
                None => Ok(vec![default; n_layer_all]),
                Some(TypedValue::Array(values)) => values
                    .to_u64_vec()
                    .filter(|v| v.len() == n_layer_all)
                    .map(|v| v.into_iter().map(|x| x as usize).collect())
                    .ok_or_else(|| malformed(format!("{} is not an array of {n_layer_all} integers", key(name)))),
                Some(value) => value
                    .as_u64()
                    .map(|v| vec![v as usize; n_layer_all])
                    .ok_or_else(|| malformed(format!("{} is not an integer", key(name)))),
            }
        };
        // The graphs other than gemma4's use the layer-0 value of a per-layer key, so for llama, qwen2 and qwen3 an
        // array whose values differ does not load: it would run with the wrong sizes.
        let per_layer = |name: &str, default: usize| -> Result<usize> {
            let values = per_layer_values(name, default)?;
            // The architectures listed here take the layer-0 value without that check. gemma4 reads the whole
            // arrays as well ([`gemma4`]).
            let layer_0_only = matches!(
                arch,
                Architecture::Gemma3
                    | Architecture::Phi3
                    | Architecture::Gemma4
                    | Architecture::Spark2_5
                    | Architecture::Qwen3Moe
                    | Architecture::Mellum
                    | Architecture::Flint
                    | Architecture::BailingMoe3
                    | Architecture::Inkling2Loop
                    | Architecture::Glm5Next
                    | Architecture::NemotronHMoe
                    | Architecture::Nemochonk
            ) || arch.is_qwen35()
                || arch.is_deepseek4()
                || arch.is_lfm2();
            if !layer_0_only && values.iter().any(|&v| v != values[0]) {
                return Err(rule(format!("{} differs between layers: {values:?}", key(name))));
            }
            Ok(values[0])
        };
        let n_head = per_layer("attention.head_count", 0)?;
        let n_head_kv = per_layer("attention.head_count_kv", n_head)?;
        let n_ff = per_layer("feed_forward_length", 0)?;
        if n_head == 0 {
            return Err(malformed(format!("{} is 0 or missing", key("attention.head_count"))));
        }
        let d = uint("attention.key_length").unwrap_or(n_embd / n_head);
        let d_v = uint("attention.value_length").unwrap_or(n_embd / n_head);
        let n_rot = uint("rope.dimension_count").unwrap_or(d);
        // key_length, value_length and rope.dimension_count must be equal: llama.cpp's graphs for llama, qwen2,
        // qwen3 and most others assert it. gemma3 and gemma4 ask it of the first two only; phi3 (Phi-4 mini),
        // spark2_5 and the Qwen 3.5 family may rotate fewer values than a head has and leave the rest unrotated.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen2.cpp llama_model_qwen2::graph::graph: the assertions
        let partial_rotation =
            matches!(arch, Architecture::Gemma3 | Architecture::Phi3 | Architecture::Gemma4 | Architecture::Spark2_5)
                || arch.is_qwen35();
        // deepseek2's and bailingmoe3's sizes are checked with their own keys (`archs::deepseek2`,
        // `archs::bailingmoe3`, below).
        // inkling2_loop has no RoPE (its rope.dimension_count is written as 0); its sizes are checked with its own
        // keys (`archs::inkling2`).
        // deepseek4 rotates the last rope.dimension_count values of each head (`archs::deepseek4`).
        // nemotron_h_moe rotates nothing, so its rope.dimension_count (84 in Nemotron 3.5 Lightning, whose heads have
        // 128 values) is not used; its key_length and value_length are checked below.
        let latent = matches!(
            arch,
            Architecture::Deepseek2
                | Architecture::BailingMoe3
                | Architecture::Inkling2Loop
                | Architecture::Glm5Next
                | Architecture::NemotronHMoe
                | Architecture::Nemochonk
        ) || arch.is_deepseek4();
        if !latent && (d_v != d || (n_rot != d && !partial_rotation)) {
            return Err(rule(format!("key_length {d}, value_length {d_v}, rope.dimension_count {n_rot}")));
        }
        // llama.cpp does not read attention.layer_norm_rms_epsilon for qwen2vl, so its RMSNorms there do not use the
        // file's value. tenslib uses the file's epsilon, as the publisher's code does and as for every architecture.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen2vl.cpp llama_model_qwen2vl::load_arch_hparams
        // nemotron_h_moe: attention.layer_norm_epsilon is required, and is the default of the RMS epsilon.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_hparams
        let eps = if arch == Architecture::NemotronHMoe {
            let ln = float("attention.layer_norm_epsilon")
                .ok_or_else(|| malformed(format!("{} is required but missing", key("attention.layer_norm_epsilon"))))?;
            float("attention.layer_norm_rms_epsilon").unwrap_or(ln)
        } else {
            float("attention.layer_norm_rms_epsilon").ok_or_else(|| {
                malformed(format!("{} is required but missing", key("attention.layer_norm_rms_epsilon")))
            })?
        };

        let rope_scaling = match get("rope.scaling.type").and_then(TypedValue::as_str) {
            None | Some("linear") => RopeScaling::Linear,
            Some("none") => RopeScaling::None,
            Some("yarn") => RopeScaling::Yarn,
            Some("longrope") => RopeScaling::LongRope,
            Some(other) => {
                return Err(malformed(format!("rope.scaling.type {other:?} is not none, linear, yarn or longrope")));
            }
        };
        // rope.scaling.factor, else the older rope.scale_linear; a factor f gives 1/f, and 0 counts as absent.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams
        let factor = float("rope.scaling.factor").or_else(|| float("rope.scale_linear")).filter(|&f| f != 0.0);
        let n_vocab = match (n_vocab, metadata.get("tokenizer.ggml.tokens").and_then(TypedValue::as_array)) {
            (Some(n_vocab), _) => n_vocab,
            (None, Some(ArrayValue::String(tokens))) => tokens.len(),
            (None, _) => return Err(malformed("tokenizer.ggml.tokens is missing, so n_vocab is unknown".into())),
        };

        let (n_expert, n_expert_used) = match arch {
            Architecture::Llama
            | Architecture::Qwen35Moe
            | Architecture::Qwen3Next
            | Architecture::Qwen4Exp
            | Architecture::Lfm2Moe
            | Architecture::Gemma4
            | Architecture::Qwen3Moe
            | Architecture::Mellum
            | Architecture::Flint
            | Architecture::Deepseek2
            | Architecture::BailingMoe3
            | Architecture::Inkling2Loop
            | Architecture::Deepseek4
            | Architecture::Deepseek41
            | Architecture::Glm5Next
            | Architecture::NemotronHMoe
            | Architecture::Nemochonk
            | Architecture::GptOss => (uint("expert_count").unwrap_or(0), per_layer("expert_used_count", 0)?),
            _ => (0, 0),
        };
        // lfm2moe: expert_count, expert_used_count, expert_feed_forward_length and expert_gating_func are required,
        // and leading_dense_block_count defaults to 0. The gating functions 1 (softmax) and 2 (sigmoid) run; llama.cpp
        // has others, which tenslib refuses.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2moe.cpp llama_model_lfm2moe::load_arch_hparams
        let (mut n_dense_lead, mut gating) = (0, MoeGating::Softmax);
        if arch == Architecture::Lfm2Moe {
            n_dense_lead = uint("leading_dense_block_count").unwrap_or(0);
            gating = match uint("expert_gating_func") {
                Some(1) => MoeGating::Softmax,
                Some(2) => MoeGating::Sigmoid,
                Some(other) => {
                    return Err(Error::Unsupported {
                        path: path.to_path_buf(),
                        detail: format!(
                            "{} is {other}; only 1 (softmax) and 2 (sigmoid) are supported",
                            key("expert_gating_func")
                        ),
                    });
                }
                None => return Err(malformed(format!("{} is required but missing", key("expert_gating_func")))),
            };
        }
        // An expert's width defaults to n_ff // n_expert_used, and the shared expert's to n_ff; a stored 0 means the
        // default too. For llama an expert has the dense width.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35moe.cpp llama_model_qwen35moe::load_arch_tensors
        let (n_ff_exp, n_ff_shexp) = if arch == Architecture::Gemma4 {
            // gemma4: expert_count counts the experts of a block that has a router, and expert_feed_forward_length
            // is one expert's width (its layer-0 value); both default to 0. Whether a block has experts is the
            // presence of its router (model/load.rs); a file with one needs the three.
            (per_layer("expert_feed_forward_length", 0)?, 0)
        } else if arch == Architecture::Lfm2Moe {
            let exp = per_layer("expert_feed_forward_length", 0)?;
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || exp == 0 {
                return Err(malformed(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, 0)
        } else if matches!(arch, Architecture::Qwen35Moe | Architecture::Qwen3Next | Architecture::Qwen4Exp) {
            let exp = per_layer("expert_feed_forward_length", 0)?;
            let exp = if exp == 0 { n_ff.checked_div(n_expert_used).unwrap_or(0) } else { exp };
            let shexp = uint("expert_shared_feed_forward_length").filter(|&v| v != 0).unwrap_or(n_ff);
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || exp == 0 {
                return Err(malformed(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, shexp)
        } else if matches!(arch, Architecture::Qwen3Moe | Architecture::Mellum) {
            // qwen3moe and mellum: an expert's width defaults to n_ff // n_expert_used (for a stored 0 too), and
            // expert_count and expert_used_count must be present and above 0, as llama.cpp throws otherwise.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3moe.cpp llama_model_qwen3moe::load_arch_tensors
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/mellum.cpp llama_model_mellum::load_arch_tensors
            let exp = per_layer("expert_feed_forward_length", 0)?;
            let exp = if exp == 0 { n_ff.checked_div(n_expert_used).unwrap_or(0) } else { exp };
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || exp == 0 {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, 0)
        } else if arch == Architecture::Inkling2Loop {
            // inkling2_loop: expert_count, expert_used_count and expert_feed_forward_length are required.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_hparams
            let exp = per_layer("expert_feed_forward_length", 0)?;
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || exp == 0 {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, 0)
        } else if arch.is_deepseek4() || arch == Architecture::Glm5Next {
            // deepseek4, deepseek41 and glm5-next: expert_count, expert_used_count and expert_feed_forward_length
            // are required.
            let exp = per_layer("expert_feed_forward_length", 0)?;
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || exp == 0 {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, 0)
        } else if arch == Architecture::NemotronHMoe {
            // nemotron_h_moe: an expert's width defaults to n_ff // n_expert_used (a stored 0 too), n_ff being the
            // widest block's feed_forward_length (the layer-0 value is a Mamba-2 block's 0); the shared expert's
            // width defaults to 0.
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_hparams
            let exp = per_layer("expert_feed_forward_length", 0)?;
            let widest = per_layer_values("feed_forward_length", 0)?.into_iter().max().unwrap_or(0);
            let exp = if exp == 0 { widest.checked_div(n_expert_used).unwrap_or(0) } else { exp };
            if n_expert > 0 && (n_expert_used == 0 || n_expert_used > n_expert || exp == 0) {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, uint("expert_shared_feed_forward_length").unwrap_or(0))
        } else if arch == Architecture::Nemochonk {
            // nemochonk: expert_feed_forward_length has a value a block, 0 where it has no experts; the shared expert is as
            // wide as an expert.
            // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::load_arch_hparams
            let widths = per_layer_values("expert_feed_forward_length", 0)?;
            let exp = widths.iter().copied().max().unwrap_or(0);
            if widths.iter().any(|&w| w != 0 && w != exp)
                || exp > 0 && (n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert)
            {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of widths {widths:?}",
                    key("expert_count")
                )));
            }
            (exp, exp)
        } else if arch == Architecture::GptOss {
            // gpt-oss: expert_feed_forward_length and attention.sliding_window are required, and a file with 0
            // experts or 0 used is refused.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/openai-moe.cpp llama_model_openai_moe::load_arch_hparams
            gating = MoeGating::SoftmaxWeight;
            let exp = per_layer("expert_feed_forward_length", 0)?;
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || exp == 0 {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {exp}",
                    key("expert_count")
                )));
            }
            (exp, 0)
        } else {
            (n_ff, 0)
        };

        // gemma3 uses a sliding window only when attention.sliding_window is present and above 0, and reads the
        // pattern and the window blocks' RoPE base only then; llama, qwen2 and qwen3 do not read the key at all.
        // gpt-oss requires the window, its pattern defaults to 2 and its window RoPE base to rope.freq_base; the
        // pattern is read as gemma3's.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::load_arch_hparams
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/openai-moe.cpp llama_model_openai_moe::load_arch_hparams
        let n_swa = match arch {
            Architecture::Gemma3 => uint("attention.sliding_window").unwrap_or(0),
            Architecture::GptOss => uint("attention.sliding_window")
                .filter(|&v| v > 0)
                .ok_or_else(|| rule(format!("{} is required but missing", key("attention.sliding_window"))))?,
            // lfm3 requires the window, its pattern (one bool per block, checked below) and the window blocks' RoPE
            // base. mellum has window blocks only when attention.sliding_window is present and above 0.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm3.cpp llama_model_lfm3::load_arch_hparams
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/mellum.cpp llama_model_mellum::load_arch_hparams
            Architecture::Mellum => uint("attention.sliding_window").unwrap_or(0),
            // flint requires attention.sliding_window_pattern, attention.rope_pattern and attention.sliding_window
            // (the patterns are checked below).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/flint.cpp llama_model_flint::load_arch_hparams
            Architecture::Flint => uint("attention.sliding_window")
                .filter(|&v| v > 0)
                .ok_or_else(|| rule(format!("{} is required but missing", key("attention.sliding_window"))))?,
            Architecture::Lfm3 => uint("attention.sliding_window")
                .filter(|&v| v > 0)
                .ok_or_else(|| rule(format!("{} is required but missing", key("attention.sliding_window"))))?,
            // muse-glimmer requires the window; its pattern defaults to 4 and its window base to rope.freq_base.
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::load_arch_hparams
            Architecture::MuseGlimmer => uint("attention.sliding_window")
                .filter(|&v| v > 0)
                .ok_or_else(|| rule(format!("{} is required but missing", key("attention.sliding_window"))))?,
            _ => 0,
        };
        let gpt_oss = arch == Architecture::GptOss;
        let mut swa_layers = vec![false; n_layer];
        let mut rope_freq_base_swa = 10000.0;
        if n_swa > 0 {
            // The pattern is an array, one bool per layer saying whether it uses the window, or a number n, which
            // makes layer il a window layer when n is 0 or il % n < n - 1 (default 6).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_swa_pattern
            let pattern_key = "attention.sliding_window_pattern";
            match get(pattern_key) {
                Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() >= n_layer => {
                    swa_layers.copy_from_slice(&flags[..n_layer]);
                }
                Some(TypedValue::Array(_)) => {
                    return Err(malformed(format!("{} is not an array of {n_layer} booleans", key(pattern_key))));
                }
                other => {
                    let n = match other {
                        None if gpt_oss => 2,
                        // mellum's and muse-glimmer's default period is 4.
                        None if matches!(arch, Architecture::Mellum | Architecture::MuseGlimmer) => 4,
                        None => 6,
                        Some(value) => value
                            .as_u64()
                            .map(|v| v as usize)
                            .ok_or_else(|| malformed(format!("{} is not a number", key(pattern_key))))?,
                    };
                    for (il, layer) in swa_layers.iter_mut().enumerate() {
                        *layer = n == 0 || il % n < n - 1;
                    }
                }
            }
            // gpt-oss and mellum: the window blocks' RoPE base defaults to rope.freq_base.
            let base_default = if gpt_oss || matches!(arch, Architecture::Mellum | Architecture::MuseGlimmer) {
                float("rope.freq_base").unwrap_or(10000.0)
            } else {
                10000.0
            };
            rope_freq_base_swa = float("rope.freq_base_swa").unwrap_or(base_default);
        }
        // DECISION: a gemma3 file that has one of the _swa size keys is refused. llama.cpp would use its value for
        // the window layers, a layout tenslib's gemma3 graph does not have; running such a file as if the key were
        // absent would give other numbers than llama.cpp without saying so.
        if arch == Architecture::Gemma3 {
            for name in ["attention.key_length_swa", "attention.value_length_swa", "rope.dimension_count_swa"] {
                if get(name).is_some() {
                    return Err(Error::Unsupported {
                        path: path.to_path_buf(),
                        detail: format!("{} is present; tenslib's gemma3 graph is for files without it", key(name)),
                    });
                }
            }
        }
        // inkling2_loop: final_logit_softcapping defaults to 0 (none).
        let final_logit_softcapping =
            if arch.is_gemma() || matches!(arch, Architecture::Inkling2Loop | Architecture::MuseGlimmer) {
                float("final_logit_softcapping").unwrap_or(0.0)
            } else {
                0.0
            };
        // muse-glimmer: logit_scale is required, and multiplies the logits.
        let logit_multiplier = if arch == Architecture::MuseGlimmer {
            float("logit_scale").ok_or_else(|| {
                malformed(format!("{} is missing (a muse-glimmer model needs it)", key("logit_scale")))
            })?
        } else {
            1.0
        };
        // granite requires logit_scale; a scale key that is absent or 0 is not applied. smollm3's graph reads
        // attention.scale the same way.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/granite.cpp llama_model_granite::load_arch_hparams
        // nemotron_h_moe reads it too (0: 1 / sqrt(key_length)).
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_hparams
        let llama_extras = matches!(arch, Architecture::Granite | Architecture::Smollm3 | Architecture::NemotronHMoe);
        let attention_scale = if llama_extras { float("attention.scale").unwrap_or(0.0) } else { 0.0 };
        let (embedding_scale, residual_scale, logit_scale) = if arch == Architecture::Granite {
            let logit = float("logit_scale")
                .ok_or_else(|| malformed(format!("{} is missing (a granite model needs it)", key("logit_scale"))))?;
            (float("embedding_scale").unwrap_or(0.0), float("residual_scale").unwrap_or(0.0), logit)
        } else {
            (0.0, 0.0, 1.0)
        };
        // smollm3: block il has RoPE exactly when (il + 1) % 4 != 0. llama.cpp fixes the step at 4 and does not
        // read the checkpoint's no_rope_layers.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/smollm3.cpp llama_model_smollm3::load_arch_hparams
        let mut rope_layers: Vec<bool> =
            (0..n_layer_all).map(|il| arch != Architecture::Smollm3 || (il + 1) % 4 != 0).collect();
        // muse-glimmer rotates exactly the window blocks (rope_pattern is the window pattern); the others have no
        // positions.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::load_arch_hparams
        if arch == Architecture::MuseGlimmer {
            for (il, layer) in rope_layers.iter_mut().enumerate() {
                *layer = swa_layers.get(il).copied().unwrap_or(false);
            }
        }
        // flint rotates Q and K (NEOX) only in the blocks whose attention.rope_pattern entry is true (an array of
        // booleans, required: checked below).
        if arch == Architecture::Flint
            && let Some(TypedValue::Array(ArrayValue::Bool(flags))) = get("attention.rope_pattern")
            && flags.len() >= n_layer_all
        {
            rope_layers.copy_from_slice(&flags[..n_layer_all]);
        }
        // k2-horizon: attention.group_norm_groups defaults to 1, 0 is read as 1, and it must divide the width. Its
        // experts and value experts are not run yet, so a file that has them is refused.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/k2-horizon.cpp llama_model_k2_horizon::load_arch_hparams
        let mut norm_groups = 1;
        if arch == Architecture::K2Horizon {
            norm_groups = uint("attention.group_norm_groups").unwrap_or(1).max(1);
            if !n_embd.is_multiple_of(norm_groups) {
                return Err(rule(format!(
                    "{} is {norm_groups}, which does not divide the width {n_embd}",
                    key("attention.group_norm_groups")
                )));
            }
            for name in ["expert_count", "attention.value_expert_count"] {
                if uint(name).unwrap_or(0) > 0 {
                    return Err(Error::Unsupported {
                        path: path.to_path_buf(),
                        detail: format!(
                            "{} is set: k2-horizon's experts have not yet been checked on any model, so tenslib does \
                             not run them yet",
                            key(name)
                        ),
                    });
                }
            }
        }

        let (mut moe_renormalise, mut moe_weights_scale, mut n_expert_groups, mut n_group_used) = (true, 1.0, 0, 0);
        let (mut rope_yarn_log_mul, mut mla) = (0.0, None);
        let (mut n_head_kv, mut d, mut n_rot, mut n_ff_exp, mut n_ff_shexp) =
            (n_head_kv, d, n_rot, n_ff_exp, n_ff_shexp);
        if arch == Architecture::Deepseek2 {
            let ds = deepseek2(metadata, path, n_layer_all, n_vocab, n_embd, n_head)?;
            let m = ds.mla;
            // The attention tenslib runs (`MlaConfig`): multi-query over [latent, rotated key] rows in an MLA
            // file, else multi-head with heads of d_k values.
            (n_head_kv, d) = if m.absorbed { (1, m.kv_lora_rank + m.d_rope) } else { (n_head, m.d_k) };
            n_rot = m.d_rope;
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
                return Err(rule(format!("{} has {n_expert} experts, {n_expert_used} used", key("expert_count"))));
            }
            (n_ff_exp, n_ff_shexp) = (ds.n_ff_exp, ds.n_ff_exp * ds.n_expert_shared);
            (n_dense_lead, gating) = (ds.n_dense_lead, ds.gating);
            (moe_renormalise, moe_weights_scale) = (ds.weights_norm, ds.weights_scale);
            (n_expert_groups, n_group_used) = (ds.n_groups, ds.n_group_used);
            rope_yarn_log_mul = ds.rope_yarn_log_mul;
            mla = Some(m);
        }
        // bailingmoe3: its own keys (`archs::bailingmoe3`), its MLA blocks run as deepseek2's absorbed attention.
        let mut bailing = None;
        if arch == Architecture::BailingMoe3 {
            let kv_heads = per_layer_values("attention.head_count_kv", n_head)?;
            let b = bailingmoe3(metadata, path, n_layer, n_head, &kv_heads)?;
            let m = b.mla;
            (n_head_kv, d, n_rot) = (1, m.kv_lora_rank + m.d_rope, m.d_rope);
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert {
                return Err(rule(format!("{} has {n_expert} experts, {n_expert_used} used", key("expert_count"))));
            }
            (n_ff_exp, n_ff_shexp) = (b.n_ff_exp, b.n_ff_shexp);
            (n_dense_lead, gating) = (b.n_dense_lead, b.gating);
            (moe_renormalise, moe_weights_scale) = (b.weights_norm, b.weights_scale);
            (n_expert_groups, n_group_used) = (b.n_groups, b.n_group_used);
            mla = Some(m);
            bailing = Some(b);
        }
        if arch == Architecture::Flint {
            // flint: the keys llama.cpp reads as required (leading_dense_block_count, expert_feed_forward_length,
            // expert_shared_count, expert_shared_feed_forward_length, expert_weights_norm, expert_gating_func),
            // expert_count and expert_used_count above 0, and the two patterns.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/flint.cpp llama_model_flint::load_arch_hparams
            let missing = |name: &str| rule(format!("{} is required but missing", key(name)));
            let required = |name: &str| uint(name).ok_or_else(|| missing(name));
            n_dense_lead = required("leading_dense_block_count")?;
            n_ff_exp = required("expert_feed_forward_length")?;
            required("expert_shared_count")?;
            n_ff_shexp = required("expert_shared_feed_forward_length")?;
            moe_renormalise = get("expert_weights_norm")
                .and_then(TypedValue::as_bool)
                .ok_or_else(|| missing("expert_weights_norm"))?;
            gating = match required("expert_gating_func")? {
                1 => MoeGating::Softmax,
                2 => MoeGating::Sigmoid,
                other => {
                    return Err(rule(format!("{} is {other}, not 1 or 2", key("expert_gating_func"))));
                }
            };
            let scale = float("expert_weights_scale").unwrap_or(0.0);
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
            if n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert || n_ff_exp == 0 {
                return Err(rule(format!(
                    "{} has {n_expert} experts, {n_expert_used} used, of width {n_ff_exp}",
                    key("expert_count")
                )));
            }
            for pattern in ["attention.sliding_window_pattern", "attention.rope_pattern"] {
                match get(pattern) {
                    Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() >= n_layer => {}
                    _ => {
                        return Err(rule(format!("{} is not an array of {n_layer} booleans", key(pattern))));
                    }
                }
            }
        }
        if arch == Architecture::Mellum {
            // mellum: expert_weights_norm defaults to true and expert_gating_func to 1 (softmax; 2 is sigmoid); the
            // routing weights are multiplied by expert_weights_scale unless it is 0 or 1 (kept as 1 then, as
            // `ModelConfig::moe_weights_scale` says).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/mellum.cpp llama_model_mellum::load_arch_hparams
            moe_renormalise = get("expert_weights_norm").and_then(TypedValue::as_bool).unwrap_or(true);
            gating = if uint("expert_gating_func") == Some(2) { MoeGating::Sigmoid } else { MoeGating::Softmax };
            let scale = float("expert_weights_scale").unwrap_or(0.0);
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
        }
        let mut notes = Vec::new();
        let mut layers = vec![LayerShape { n_head, n_head_kv, d, n_rot, n_ff }; n_layer];
        let mut inkling = None;
        let (mut n_swa, mut swa_layers) = (n_swa, swa_layers);
        if arch == Architecture::Inkling2Loop {
            // inkling2_loop routes by sigmoid scores: the experts are chosen by score plus the bias exp_probs_b and
            // weighted by their scores divided by (their sum + 1e-20), times expert_weights_scale unless that is 0
            // or 1.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_hparams
            gating = MoeGating::Sigmoid;
            moe_renormalise = true;
            let scale = float("expert_weights_scale").unwrap_or(0.0);
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
            let heads = per_layer_values("attention.head_count", 0)?;
            let kv_heads = per_layer_values("attention.head_count_kv", n_head)?;
            let k = archs::inkling2(metadata, path, n_layer_all, n_nextn, n_vocab, eps, &heads, &kv_heads)?;
            (n_swa, swa_layers) = (k.0, k.1);
            let d_swa = k.2;
            for (layer, &swa) in layers.iter_mut().zip(&swa_layers) {
                (layer.n_rot, layer.d) = (0, if swa { d_swa } else { d });
            }
            n_rot = 0;
            if get("loop.varying").and_then(TypedValue::as_bool) == Some(true) {
                // loop.varying (the checkpoint's is_varloop) is read, but the graph does not use it.
                notes.push(format!("{} is true; the graph does not use it", key("loop.varying")));
            }
            inkling = Some(k.3);
        }
        let mut deepseek4 = None;
        if arch.is_deepseek4() {
            let ds = archs::deepseek4(metadata, path, arch, n_layer_all, n_layer, n_nextn, n_head, n_head_kv, d, d_v)?;
            // deepseek4: expert_weights_norm (normalise the chosen weights) and expert_weights_scale (applied unless
            // it is 0 or 1) are required; the shared experts are one fused feed-forward n_ff_exp * n_expert_shared
            // wide.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_hparams
            moe_renormalise = get("expert_weights_norm")
                .and_then(TypedValue::as_bool)
                .ok_or_else(|| malformed(format!("{} is required but missing", key("expert_weights_norm"))))?;
            let scale = float("expert_weights_scale")
                .ok_or_else(|| malformed(format!("{} is required but missing", key("expert_weights_scale"))))?;
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
            n_ff_shexp = n_ff_exp * ds.n_expert_shared;
            if n_rot > d || n_rot % 2 != 0 {
                return Err(malformed(format!(
                    "{} is {n_rot}; it must be even and no more than the head size {d}",
                    key("rope.dimension_count")
                )));
            }
            deepseek4 = Some(ds);
        }
        let mut glm5 = None;
        let mut glm5_ssm = None;
        if arch == Architecture::Glm5Next {
            let kv_heads = per_layer_values("attention.head_count_kv", 0)?;
            let (g, ssm) = archs::glm5_next(metadata, path, n_layer_all, n_layer, n_head, n_rot, &kv_heads)?;
            // glm5-next: expert_weights_norm defaults to false, an expert_weights_scale of 0 or 1 means none, the
            // gating is sigmoid, and the blocks below leading_dense_block_count have the dense feed-forward.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::load_arch_hparams
            gating = MoeGating::Sigmoid;
            moe_renormalise = get("expert_weights_norm").and_then(TypedValue::as_bool).unwrap_or(false);
            let scale = float("expert_weights_scale").unwrap_or(0.0);
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
            n_dense_lead = uint("leading_dense_block_count").unwrap_or(0);
            n_ff_shexp = n_ff_exp
                * uint("expert_shared_count")
                    .ok_or_else(|| malformed(format!("{} is required but missing", key("expert_shared_count"))))?;
            // A KDA block keeps a recurrent state and no K and V; a latent block keeps one latent per position.
            for (il, layer) in layers.iter_mut().enumerate() {
                (layer.n_head_kv, layer.d, layer.n_rot) = if kv_heads[il] == 0 { (0, d, 0) } else { (1, g.kv_lora, 0) };
            }
            glm5_ssm = Some(ssm);
            glm5 = Some(g);
        }
        let mut nemotron = None;
        if arch == Architecture::NemotronHMoe {
            let kv_heads = per_layer_values("attention.head_count_kv", 0)?;
            let widths = per_layer_values("feed_forward_length", 0)?;
            let heads = per_layer_values("attention.head_count", 0)?;
            let nm = archs::nemotron_h(metadata, path, n_layer, &kv_heads, &widths)?;
            // Sigmoid scores; expert_weights_norm defaults to false; an expert_weights_scale of 0 or 1 means none.
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_hparams
            gating = MoeGating::Sigmoid;
            moe_renormalise = get("expert_weights_norm").and_then(TypedValue::as_bool).unwrap_or(false);
            let scale = float("expert_weights_scale").unwrap_or(0.0);
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
            if d_v != d {
                return Err(rule(format!("key_length {d} and value_length {d_v} differ")));
            }
            // Each block's own sizes: only an attention block keeps K and V.
            for (il, layer) in layers.iter_mut().enumerate() {
                let attention = nm.blocks[il] == NemotronBlock::Attention;
                (layer.n_head, layer.n_head_kv, layer.n_rot, layer.n_ff) = (
                    if attention { heads[il] } else { n_head },
                    if attention { kv_heads[il] } else { 0 },
                    0,
                    widths[il],
                );
                if attention && (layer.n_head == 0 || layer.n_head_kv == 0 || layer.n_head % layer.n_head_kv != 0) {
                    return Err(rule(format!(
                        "block {il} has {} query heads and {} key heads",
                        layer.n_head, layer.n_head_kv
                    )));
                }
            }
            nemotron = Some(nm);
        }
        let mut nemochonk = None;
        if arch == Architecture::Nemochonk {
            let kv_heads = per_layer_values("attention.head_count_kv", 0)?;
            let widths = per_layer_values("feed_forward_length", 0)?;
            let experts = per_layer_values("expert_feed_forward_length", 0)?;
            let ck = archs::nemochonk(metadata, path, n_layer, &widths, &experts)?;
            // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::load_arch_hparams
            gating = MoeGating::Sigmoid;
            moe_renormalise = get("expert_weights_norm").and_then(TypedValue::as_bool).unwrap_or(false);
            let scale = float("expert_weights_scale").unwrap_or(0.0);
            moe_weights_scale = if scale == 0.0 { 1.0 } else { scale };
            // Only an attention block keeps K and V, of one head.
            for (il, layer) in layers.iter_mut().enumerate() {
                (layer.n_head, layer.n_head_kv, layer.n_rot, layer.n_ff) = (n_head, kv_heads[il], 0, widths[il]);
                if kv_heads[il] > 1 || d_v != d {
                    return Err(rule(format!("block {il} has {} key heads of {d} and {d_v} values", kv_heads[il])));
                }
            }
            nemochonk = Some(ck);
        }
        let (mut n_layer_kv, mut n_embd_per_layer) = (n_layer, 0);
        if arch == Architecture::Gemma4 {
            let heads = per_layer_values("attention.head_count", 0)?;
            // Without attention.head_count_kv each block has as many K/V heads as query heads: llama.cpp starts from
            // a copy of the head counts.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams
            let kv_heads = match get("attention.head_count_kv") {
                None => heads.clone(),
                Some(_) => per_layer_values("attention.head_count_kv", 0)?,
            };
            let widths = per_layer_values("feed_forward_length", 0)?;
            let g = gemma4(metadata, path, n_layer, d, n_rot, &heads, &kv_heads, &widths)?;
            (layers, n_layer_kv, n_embd_per_layer) = (g.layers, g.n_layer_kv, g.n_embd_per_layer);
            (n_swa, swa_layers, rope_freq_base_swa) = (g.n_swa, g.swa_layers, g.rope_freq_base_swa);
        }

        if arch == Architecture::Spark2_5 {
            // spark2_5 has one head size: a file whose _swa head sizes differ from key_length would give tensors of
            // the wrong shape. attention.sliding_window and an array attention.sliding_window_pattern are required.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/spark2-5.cpp llama_model_spark2_5::load_arch_hparams
            for name in ["attention.key_length_swa", "attention.value_length_swa"] {
                if let Some(v) = uint(name).filter(|&v| v != d) {
                    return Err(rule(format!("{} is {v}, not key_length {d}", key(name))));
                }
            }
            n_swa = uint("attention.sliding_window")
                .ok_or_else(|| rule(format!("{} is required but missing", key("attention.sliding_window"))))?;
            swa_layers = match get("attention.sliding_window_pattern") {
                Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() == n_layer => flags.clone(),
                _ => {
                    return Err(rule(format!(
                        "{} is not an array of {n_layer} booleans",
                        key("attention.sliding_window_pattern")
                    )));
                }
            };
            // The window blocks' RoPE base defaults to rope.freq_base, and their rotated values to
            // rope.dimension_count.
            rope_freq_base_swa = float("rope.freq_base_swa").unwrap_or(float("rope.freq_base").unwrap_or(10000.0));
            let n_rot_swa = uint("rope.dimension_count_swa").unwrap_or(n_rot);
            // The head counts are per block, and the K/V heads default to the query heads.
            let heads = per_layer_values("attention.head_count", 0)?;
            let kv_heads = match get("attention.head_count_kv") {
                None => heads.clone(),
                Some(_) => per_layer_values("attention.head_count_kv", 0)?,
            };
            for (il, layer) in layers.iter_mut().enumerate() {
                let rot = if swa_layers[il] { n_rot_swa } else { n_rot };
                let (h, h_kv) = (heads[il], kv_heads[il]);
                if h == 0 || h_kv == 0 || !h.is_multiple_of(h_kv) || rot > d || rot % 2 != 0 {
                    return Err(malformed(format!(
                        "block {il} has {h} query heads, {h_kv} key/value heads and {rot} rotated values of {d}"
                    )));
                }
                (layer.n_head, layer.n_head_kv, layer.n_rot) = (h, h_kv, rot);
            }
        }

        let (rope_sections, mut recurrent, ssm) = if arch.is_qwen35() {
            qwen35(metadata, path, arch, n_layer, n_layer_all, d, n_rot)?
        } else if arch == Architecture::Qwen3Vl {
            // qwen3vl requires rope.dimension_sections.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3vl.cpp llama_model_qwen3vl::load_arch_hparams
            (archs::rope_sections(metadata, path, arch, d, n_rot)?, vec![false; n_layer], None)
        } else if arch == Architecture::Qwen2Vl {
            // qwen2vl: key_length, value_length and rope.dimension_count (when present) must be equal, as the graph
            // asserts, and rope.dimension_sections is required. The first two are checked with the other
            // architectures'.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen2vl.cpp llama_model_qwen2vl::load_arch_hparams
            if n_rot != d {
                return Err(Error::RuleViolation {
                    path: path.to_path_buf(),
                    rule: &crate::rules::MODEL_HYPERPARAMETERS,
                    detail: format!("rope.dimension_count is {n_rot}, the heads {d} values"),
                });
            }
            (archs::rope_sections(metadata, path, arch, d, n_rot)?, vec![false; n_layer], None)
        } else if let Some(b) = &bailing {
            // A KDA block keeps no K and V, as an lfm2 convolution block.
            for (layer, &kda) in layers.iter_mut().zip(&b.recurrent) {
                if kda {
                    layer.n_head_kv = 0;
                }
            }
            ([0; 4], b.recurrent.clone(), Some(b.ssm))
        } else if let Some(ssm) = glm5_ssm {
            let kv_heads = per_layer_values("attention.head_count_kv", 0)?;
            ([0; 4], kv_heads[..n_layer].iter().map(|&h| h == 0).collect(), Some(ssm))
        } else if let Some(nm) = &nemotron {
            // A Mamba-2 block keeps a recurrent state (sized by `ModelConfig::recurrent_sizes`).
            ([0; 4], nm.blocks.iter().map(|&b| b == NemotronBlock::Mamba).collect(), None)
        } else if nemochonk.is_some() {
            ([0; 4], layers.iter().map(|l| l.n_head_kv == 0).collect(), None)
        } else {
            ([0; 4], vec![false; n_layer], None)
        };
        let hyper = if arch == Architecture::Qwen4Exp {
            Some(archs::hyper(metadata, path, n_layer, n_layer_all, &recurrent)?)
        } else {
            None
        };
        let mut l_cache = 0;
        if arch.is_lfm2() {
            // lfm2, lfm2moe and lfm3: block il is a convolution block exactly when its attention.head_count_kv entry
            // is 0.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2.cpp llama_model_lfm2::load_arch_hparams
            let kv_heads = per_layer_values("attention.head_count_kv", n_head)?;
            recurrent = kv_heads[..n_layer].iter().map(|&h| h == 0).collect();
            // The attention blocks' K/V heads stand for the model in `n_head_kv`.
            n_head_kv = kv_heads.iter().copied().find(|&h| h > 0).unwrap_or(n_head);
            for (il, layer) in layers.iter_mut().enumerate() {
                layer.n_head_kv = kv_heads[il];
                // attn_q.weight is n_embd wide, so the query width is n_embd, and each query head reads one K/V
                // head. lfm3's query width may differ from n_embd.
                let width_fixed = arch != Architecture::Lfm3;
                if kv_heads[il] > 0 && ((width_fixed && n_head * d != n_embd) || !n_head.is_multiple_of(kv_heads[il])) {
                    return Err(rule(format!(
                        "block {il}: {n_head} query heads of {d} are not the width {n_embd}, or {} K/V heads \
                             do not divide them",
                        kv_heads[il]
                    )));
                }
            }
            // shortconv.l_cache, the convolution's kernel length, is required and at least 2.
            l_cache = uint("shortconv.l_cache")
                .filter(|&l| l >= 2)
                .ok_or_else(|| malformed(format!("{} is missing or less than 2", key("shortconv.l_cache"))))?;
            // attention.sliding_window, when present and above 0, puts every attention block under that window, as
            // llama.cpp reads it. The converter never writes the key, so no file checked so far has it.
            if arch != Architecture::Lfm3
                && let Some(window) = uint("attention.sliding_window").filter(|&w| w > 0)
            {
                n_swa = window;
                swa_layers = recurrent.iter().map(|&r| !r).collect();
            }
        }
        if arch == Architecture::Lfm3 {
            // lfm3 requires the pattern and rope.freq_base_swa, and llama.cpp refuses a file whose pattern has no
            // window block.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm3.cpp llama_model_lfm3::load_arch_hparams
            let flags = matches!(get("attention.sliding_window_pattern"), Some(TypedValue::Array(ArrayValue::Bool(_))));
            if !flags || get("rope.freq_base_swa").is_none() {
                return Err(rule(format!(
                    "{} (an array of booleans) and {} are required",
                    key("attention.sliding_window_pattern"),
                    key("rope.freq_base_swa")
                )));
            }
            if !swa_layers.iter().zip(&recurrent).any(|(&swa, &conv)| swa && !conv) {
                return Err(rule("LFM3 requires sliding window attention layers".into()));
            }
            // A convolution block's pattern entry is not used.
            swa_layers.iter_mut().zip(&recurrent).for_each(|(swa, &conv)| *swa &= !conv);
        }
        if arch == Architecture::Phi3 {
            // phi3: head_count * key_length must be the embedding length, as the query rows of the fused tensor and
            // attn_output are embedding_length wide.
            if n_head * d != n_embd {
                return Err(rule(format!("head_count {n_head} times key_length {d} is not embedding_length {n_embd}")));
            }
            if n_rot > d || n_rot % 2 != 0 {
                return Err(malformed(format!(
                    "{} is {n_rot}; it must be even and no more than the head size {d}",
                    key("rope.dimension_count")
                )));
            }
            // phi3's attention.sliding_window is read and, when above 0, ignored with a note: llama.cpp runs phi3
            // without a sliding window, so every token attends to every earlier one.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/phi3.cpp llama_model_phi3::load_arch_hparams
            if let Some(window) = uint("attention.sliding_window").filter(|&w| w > 0) {
                notes.push(format!(
                    "{} is {window} and is ignored: phi3 runs without a sliding window, every token attending \
                     to all earlier ones",
                    key("attention.sliding_window")
                ));
            }
        }

        Ok(ModelConfig {
            arch,
            n_vocab,
            n_embd,
            n_layer,
            n_ctx_train,
            pooling: uint("pooling_type")
                .and_then(|v| crate::embedding::Pooling::from_gguf(v as u64))
                .unwrap_or_default(),
            n_head,
            n_head_kv,
            d,
            n_rot,
            n_ff,
            layers,
            n_layer_kv,
            foreign_kv: None,
            n_embd_per_layer,
            eps,
            rope_freq_base: {
                let base = float("rope.freq_base").unwrap_or(10000.0);
                // hunyuan-dense: when rope.scaling.alpha is present and above 0, the base is scaled again by
                // alpha^(d / (d - 2)), worked out in f32. hunyuan-dense's class in llama.cpp derives from hunyuan-vl's.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/hunyuan-vl.cpp llama_model_hunyuan_vl::load_arch_hparams
                match float("rope.scaling.alpha").filter(|&alpha| alpha > 0.0) {
                    Some(alpha) if arch == Architecture::HunyuanDense => {
                        base * crate::kernels::math::powf(alpha, d as f32 / (d as f32 - 2.0))
                    }
                    _ => base,
                }
            },
            rope_scaling,
            rope_freq_scale: factor.map_or(1.0, |f| 1.0 / f),
            n_ctx_orig_yarn: uint("rope.scaling.original_context_length").unwrap_or(n_ctx_train),
            rope_attn_factor: float("rope.scaling.attn_factor").unwrap_or(1.0),
            yarn_ext_factor: float("rope.scaling.yarn_ext_factor").unwrap_or(yarn_defaults::EXT_FACTOR),
            yarn_attn_factor: float("rope.scaling.yarn_attn_factor").unwrap_or(yarn_defaults::ATTN_FACTOR),
            yarn_beta_fast: float("rope.scaling.yarn_beta_fast").unwrap_or(yarn_defaults::BETA_FAST),
            yarn_beta_slow: float("rope.scaling.yarn_beta_slow").unwrap_or(yarn_defaults::BETA_SLOW),
            n_expert,
            n_expert_used,
            n_swa,
            swa_layers,
            rope_freq_base_swa,
            final_logit_softcapping,
            attention_scale,
            embedding_scale,
            residual_scale,
            logit_scale,
            logit_multiplier,
            rope_layers,
            norm_groups,
            rope_sections,
            // qwen3vl: n_deepstack_layers defaults to 0.
            n_deepstack: if arch == Architecture::Qwen3Vl { uint("n_deepstack_layers").unwrap_or(0) } else { 0 },
            hyper,
            inkling,
            deepseek4,
            glm5,
            nemotron,
            nemochonk,
            recurrent,
            ssm,
            l_cache,
            n_dense_lead,
            gating,
            n_ff_exp,
            n_ff_shexp,
            moe_renormalise,
            moe_weights_scale,
            n_expert_groups,
            n_group_used,
            rope_yarn_log_mul,
            mla,
            kda_gate_lower_bound: bailing.as_ref().map_or(0.0, |b| b.gate_lower_bound),
            notes,
        })
    }

    /// The width the experts work in: the model's, or below it in nemochonk (`moe_latent_size`).
    pub fn expert_embd(&self) -> usize {
        self.nemochonk.as_ref().map_or(self.n_embd, |ck| ck.latent)
    }

    /// The sizes of a recurrent block's state in f32 values, (convolution history, state matrices):
    /// qwen35's linear attention, or lfm2's short convolution (the last `l_cache - 1` rows of B * X).
    /// `None` for a model without such blocks.
    pub fn recurrent_sizes(&self) -> Option<(usize, usize)> {
        if let Some(k) = &self.inkling {
            // inkling2_loop: the last l_cache - 1 inputs of each of its short convolutions (on K, V, the attention
            // output and the MoE output) are a layer slot's state between calls, with the widest layer's K and V.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_hparams
            let kvw = self.layers.iter().map(LayerShape::kv_width).max().unwrap_or(0);
            Some(((k.n_conv - 1) * (2 * kvw + 2 * self.n_embd), 0))
        } else if let Some(nm) = &self.nemotron {
            // nemotron_h_moe: the convolution's last d_conv - 1 inputs, and per head a head size by d_state state.
            Some(((nm.d_conv - 1) * nm.conv_channels(), nm.d_inner * nm.d_state))
        } else if let Some(ck) = &self.nemochonk {
            // nemochonk: the convolution's last d_conv - 1 inputs, and a key by value matrix a head.
            Some(((ck.d_conv - 1) * ck.conv_channels(), ck.delta.heads * ck.delta.d * ck.delta.v))
        } else if let Some(ssm) = self.ssm {
            Some(((ssm.d_conv - 1) * ssm.conv_width(), ssm.n_v_heads * ssm.d_state * ssm.d_state))
        } else if self.l_cache > 0 {
            Some(((self.l_cache - 1) * self.n_embd, 0))
        } else {
            None
        }
    }

    /// Whether a picture's rows see one another in both directions in the window layers (gemma4 models other
    /// than E2B and E4B, whose widths are 1536 and 2560, as transformers' `use_bidirectional_attention: "vision"`
    /// has it).
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd.cpp mtmd_decode_use_non_causal
    pub fn reads_pictures_both_ways(&self) -> bool {
        self.arch == Architecture::Gemma4 && ![1536, 2560].contains(&self.n_embd)
    }

    /// Whether block `il` keeps a recurrent state and no K and V: linear attention (qwen35, qwen35moe)
    /// or a short convolution (lfm2).
    pub fn is_recurrent(&self, il: usize) -> bool {
        self.recurrent.get(il).copied().unwrap_or(false)
    }

    /// The block whose stored K and V block `il` attends to: its own, except in gemma4's last
    /// `shared_kv_layers` blocks.
    ///
    /// Such a block computes only its query. A sliding-window block attends to the stored K and V of block
    /// n_kv - 2, and a block that attends to everything to those of block n_kv - 1, where n_kv is the number of
    /// blocks that store their own.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_hparams
    pub fn kv_layer(&self, il: usize) -> usize {
        if let Some(f) = &self.foreign_kv {
            return if self.swa_layers[il] { f.window.0 } else { f.full.0 };
        }
        if il < self.n_layer_kv {
            il
        } else if self.swa_layers[il] {
            self.n_layer_kv - 2
        } else {
            self.n_layer_kv - 1
        }
    }

    /// The sizes of the block whose stored K and V block `il` reads ([`ModelConfig::kv_layer`]): its own, an earlier
    /// block's, or for a Gemma 4 assistant the target's block's.
    pub fn kv_source_shape(&self, il: usize) -> LayerShape {
        match &self.foreign_kv {
            Some(f) => {
                if self.swa_layers[il] {
                    f.window.1
                } else {
                    f.full.1
                }
            }
            None => self.layers[self.kv_layer(il)],
        }
    }

    /// Whether this model only reads the cache it is given and stores nothing in it (a Gemma 4 assistant, which
    /// reads its target's): a pass then adds no position to the cache.
    pub fn reads_only(&self) -> bool {
        self.foreign_kv.is_some()
    }

    /// Whether RoPE takes each row's four positions with the IMROPE sections (`kernels::rope_table_multi`): the
    /// Qwen 3.5 family's, qwen3vl's and qwen2vl's.
    pub fn multi_section_rope(&self) -> bool {
        self.arch.is_qwen35() || matches!(self.arch, Architecture::Qwen3Vl | Architecture::Qwen2Vl)
    }

    /// Whether the multi-section RoPE takes its sections interleaved (IMROPE: Qwen 3.5's and qwen3vl's) or one
    /// after another (MROPE: qwen2vl's), `kernels::rope_table_multi`.
    ///
    /// qwen2vl's sections come one after another: rotated pair i (of n_rot / 2 = d / 2) reads position channel t
    /// when i < s0, h when i < s0 + s1, w when i < s0 + s1 + s2, and e otherwise.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_rope_type: MROPE for qwen2vl
    pub fn rope_interleaved(&self) -> bool {
        self.arch != Architecture::Qwen2Vl
    }

    /// The width of a row given in place of a token (a picture's): `n_embd`, and for qwen3vl `n_deepstack` more
    /// blocks of `n_embd`.
    pub fn input_width(&self) -> usize {
        self.n_embd * (1 + self.n_deepstack)
    }

    /// The first of the blocks that only the last token of a call has to go through, when the model ends
    /// with such blocks: gemma4's shared-KV blocks.
    ///
    /// A gemma4 shared-KV block stores nothing, so K and V are kept for the first n_kv blocks only. What such a
    /// block computes for a token is read by that token's later blocks alone, never by another token: no result
    /// changes when the tokens whose logits nobody asks for stop before it.
    // llama.cpp prunes the same way (a prompt of 512 tokens runs gemma-4-E2B's last 20 blocks for one token).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph: prune_shared
    pub fn last_token_from(&self) -> Option<usize> {
        let rest_keeps_nothing = (self.n_layer_kv..self.n_layer).all(|il| !self.is_recurrent(il));
        (self.n_layer_kv < self.n_layer && rest_keeps_nothing).then_some(self.n_layer_kv)
    }

    /// The K (and V) values each block stores per token: 0 for a block that stores none (qwen35's
    /// linear attention, gemma4's shared-KV blocks).
    pub fn kv_widths(&self) -> Vec<usize> {
        // inkling2_loop: a slot per layer and pass, each with its K and V.

        if let Some(k) = &self.inkling {
            return (0..k.slots()).map(|slot| self.layers[k.slot_layer(slot)].kv_width()).collect();
        }
        (0..self.n_layer)
            .map(|il| if il < self.n_layer_kv && !self.is_recurrent(il) { self.layers[il].kv_width() } else { 0 })
            .collect()
    }

    /// The query width, `n_head * d` (equal to `n_embd` for llama and qwen2, possibly not for qwen3).
    pub fn q_width(&self) -> usize {
        self.n_head * self.d
    }

    /// The key/value width, `n_head_kv * d`.
    pub fn kv_width(&self) -> usize {
        self.n_head_kv * self.d
    }
}

#[cfg(test)]
mod tests;
