//! # What each architecture's graph does differently, in one table
//!
//! The architectures tenslib runs share most of their graph: an embedding, blocks of attention (or a recurrent
//! mixer) and a feed-forward with RMS norms around them, a final norm and an output layer. Where their graphs
//! differ in a way that is a choice among a few (which norm tensor ends the stack, whether the attention
//! output has a bias, whether each head has a gate, how a sliding-window block rotates ...), the choice is a field
//! of [`ArchTraits`], and [`Architecture::traits`] gives each architecture's in one place. Loading
//! (`Model::from_canonical`) and the forward passes read the fields instead of naming architectures, so adding an
//! architecture means writing its entry here, and the compiler refuses to build until it has one.
//!
//! What is not a choice among a few stays where it is done: the structure of a mixture of experts, the recurrent
//! mixers (qwen35's linear attention, lfm2's short convolution), latent attention (deepseek2) and gemma4's
//! per-layer inputs are code of their own, chosen by the architecture there.
//!
//! Each entry lists only how it differs from [`BASE`], with a citation beside it of the code whose loader and graph
//! it follows.

use super::config::Architecture;

/// The final norm's tensor (the norm after the last block).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FinalNorm {
    /// `output_norm.weight`.
    OutputNorm,
    /// `token_embd_norm.weight`: lfm2's final norm, applied after the last block although its name says otherwise.
    TokenEmbdNorm,
}

/// The output layer's weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Output {
    /// `output.weight` when the file has it, else the token embedding (tied embeddings).
    Optional,
    /// `output.weight` is required: the token embedding never stands in for it.
    Required,
    /// Not looked for: the logits always use the token embedding.
    Ignored,
}

/// The attention output projection's bias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutBias {
    /// None loaded.
    None,
    /// `attn_output.bias` when the file has it.
    Optional,
    /// `attn_output.bias` is required.
    Required,
}

/// A sigmoid gate per attention head, from the block's normed input (`attn_gate`, one value per head).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadGate {
    /// None.
    None,
    /// With no bias and no scale.
    Plain,
    /// With its `.scale` tensor applied when the file has one.
    Scaled,
    /// One value per value of the attention output (`n_head * d` rows), with its `.scale` when the file has one
    /// (muse-glimmer).
    Full,
}

/// The norms of a sublayer's output before its residual add (`post_attention_norm`, `post_ffw_norm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PostNorms {
    /// None.
    None,
    /// Both, in every block.
    Required,
    /// Both or neither in each block (a block with one is refused).
    BothOrNeither,
}

/// How a sliding-window block rotates, against the full blocks' parameters (`ModelConfig::rope_params`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SwaRope {
    /// As the full blocks.
    Same,
    /// `rope.freq_base_swa`, and the rest as the full blocks (the file's scale).
    OwnBase,
    /// `rope.freq_base_swa` and a frequency scale of 1.
    OwnBaseUnscaled,
    /// `rope.freq_base_swa`, scale 1 and no YaRN: ext_factor 0, attn_factor 1, beta 32 and 1.
    OwnBasePlain,
}

/// One architecture's choices (see the module comment).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ArchTraits {
    /// The norm after the last block.
    pub final_norm: FinalNorm,
    /// The output layer's weight.
    pub output: Output,
    /// `output.bias`, when the file has it.
    pub output_bias: bool,
    /// `output.scale`, when the file has it.
    pub output_scale: bool,
    /// Biases of separate Q, K and V projections, when the file has them.
    pub qkv_bias: bool,
    /// A bias of the fused `attn_qkv` projection, or the three separate ones joined.
    pub fused_qkv_bias: bool,
    /// qwen35's query rows hold, per head, the query and then a gate of the same size.
    pub gated_query: bool,
    /// RMS norms of Q and K per head, one weight per head size, before RoPE.
    pub qk_norm: bool,
    /// The Q and K norms after RoPE instead (hunyuan-dense).
    pub qk_norm_after_rope: bool,
    /// The attention output projection's bias.
    pub attn_out_bias: OutBias,
    /// A sigmoid gate per attention head.
    pub head_gate: HeadGate,
    /// A learned sink logit per attention head (`attn_sinks`), as gpt-oss.
    pub sinks: bool,
    /// The sublayers' post-norms.
    pub post_norms: PostNorms,
    /// The tensor of the norm before the feed-forward.
    pub ffn_norm: &'static str,
    /// A dense feed-forward's (bias, scale): whether gate, up and down load their biases and apply their scales.
    /// None where the architecture has no plain dense feed-forward (phi3's is split; mixtures of experts in every
    /// block; deepseek2's leading dense blocks, loaded with its experts).
    pub dense_ffn: Option<(bool, bool)>,
    /// How a sliding-window block rotates.
    pub swa_rope: SwaRope,
    /// Whether a sliding-window block applies the frequency factors (`rope_freqs` and the like).
    pub swa_freq_factors: bool,
    /// The epsilon of the post-norms, where it is fixed in the graph rather than the file's
    /// (`attention.layer_norm_rms_epsilon` for `None`).
    pub post_norm_eps: Option<f32>,
    /// The token embeddings are RMS-normed (with the file's epsilon and no weight) before the first block.
    pub embd_norm: bool,
}

/// What an entry does not say: llama's and qwen2's graph without their extra biases.
pub(crate) const BASE: ArchTraits = ArchTraits {
    final_norm: FinalNorm::OutputNorm,
    output: Output::Optional,
    output_bias: false,
    output_scale: true,
    qkv_bias: true,
    fused_qkv_bias: true,
    gated_query: false,
    qk_norm: false,
    qk_norm_after_rope: false,
    attn_out_bias: OutBias::None,
    head_gate: HeadGate::None,
    sinks: false,
    post_norms: PostNorms::None,
    ffn_norm: "ffn_norm.weight",
    dense_ffn: Some((false, true)),
    swa_rope: SwaRope::OwnBaseUnscaled,
    swa_freq_factors: true,
    post_norm_eps: None,
    embd_norm: false,
};

impl Architecture {
    /// This architecture's choices ([`ArchTraits`]).
    pub(crate) fn traits(self) -> ArchTraits {
        match self {
            // llama: an optional attention output bias, and a feed-forward with optional biases and its `.scale`
            // tensors.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/llama.cpp llama_model_llama::load_arch_tensors
            Architecture::Llama => {
                ArchTraits { attn_out_bias: OutBias::Optional, dense_ffn: Some((true, true)), ..BASE }
            }
            // qwen2: an optional output bias, and the feed-forward's scales applied. qwen2vl's text model is qwen2's
            // block with its Q, K and V biases, and the same optional output bias.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen2.cpp llama_model_qwen2::load_arch_tensors
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen2vl.cpp llama_model_qwen2vl::load_arch_tensors
            Architecture::Qwen2 | Architecture::Qwen2Vl => ArchTraits { output_bias: true, ..BASE },
            // qwen3: the Q and K norms per head.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3.cpp llama_model_qwen3::load_arch_tensors
            Architecture::Qwen3 => ArchTraits { qk_norm: true, ..BASE },
            // qwen3vl: qwen3's block (optional Q, K, V and output biases, the Q and K norms per head).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3vl.cpp llama_model_qwen3vl::load_arch_tensors
            Architecture::Qwen3Vl => ArchTraits { qk_norm: true, ..BASE },
            // gemma3: no attention biases, Q and K norms, both post-norms; a window block rotates with
            // rope.freq_base_swa and a frequency scale of 1.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::load_arch_tensors
            Architecture::Gemma3 => {
                ArchTraits { qkv_bias: false, qk_norm: true, post_norms: PostNorms::Required, ..BASE }
            }
            // phi3: no biases, and its feed-forward's gate and up projections in one tensor.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/phi3.cpp llama_model_phi3::load_arch_tensors
            Architecture::Phi3 => ArchTraits { qkv_bias: false, fused_qkv_bias: false, dense_ffn: None, ..BASE },
            // qwen35: the gated query, Q and K norms, and post_attention_norm as the norm before the feed-forward;
            // qwen35moe, qwen3next and qwen4exp do the same.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::graph::graph
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3next.cpp llama_model_qwen3next::graph::graph
            Architecture::Qwen35 | Architecture::Qwen35Moe | Architecture::Qwen3Next | Architecture::Qwen4Exp => {
                ArchTraits { gated_query: true, qk_norm: true, ffn_norm: "post_attention_norm.weight", ..BASE }
            }
            // gemma4: no attention biases, Q and K norms, both post-norms; only the full blocks load rope_freqs, so
            // a window block rotates without frequency factors.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_tensors
            Architecture::Gemma4 => ArchTraits {
                qkv_bias: false,
                fused_qkv_bias: false,
                qk_norm: true,
                post_norms: PostNorms::Required,
                swa_freq_factors: false,
                ..BASE
            },
            // lfm2: token_embd_norm is the final norm, Q and K norms; a window block sees fewer tokens but rotates
            // as the full blocks do.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2.cpp llama_model_lfm2::get_rope_params
            Architecture::Lfm2 => {
                ArchTraits { final_norm: FinalNorm::TokenEmbdNorm, qk_norm: true, swa_rope: SwaRope::Same, ..BASE }
            }
            // lfm2moe: the logits always use the token embedding; otherwise as lfm2. llama.cpp's loader would take an
            // output.weight, but gguf-py registers no such tensor for lfm2moe, so no converted file has one.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2moe.cpp llama_model_lfm2moe::load_arch_tensors
            // UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/constants.py MODEL_TENSORS[MODEL_ARCH.LFM2MOE]
            Architecture::Lfm2Moe => ArchTraits {
                final_norm: FinalNorm::TokenEmbdNorm,
                output: Output::Ignored,
                qk_norm: true,
                swa_rope: SwaRope::Same,
                ..BASE
            },
            // spark2_5: the output layer without a scale; a gate per head with no bias or scale; the feed-forward
            // with neither; a window block rotates with rope.freq_base_swa and the file's frequency scale.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/spark2-5.cpp llama_model_spark2_5::load_arch_hparams
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/spark2-5.cpp llama_model_spark2_5::graph::graph
            Architecture::Spark2_5 => ArchTraits {
                output_scale: false,
                head_gate: HeadGate::Plain,
                dense_ffn: Some((false, false)),
                swa_rope: SwaRope::OwnBase,
                ..BASE
            },
            // qwen3moe: Q and K norms, experts in every block.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3moe.cpp llama_model_qwen3moe::load_arch_tensors
            Architecture::Qwen3Moe => ArchTraits { qk_norm: true, dense_ffn: None, ..BASE },
            // deepseek2: latent attention (code of its own), its leading dense blocks loaded with its experts.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::load_arch_tensors
            Architecture::Deepseek2 => ArchTraits { dense_ffn: None, ..BASE },
            // bailingmoe3: KDA and latent attention (code of their own; the MLA blocks' head gate with the
            // latent attention), its leading dense blocks loaded with its experts, as deepseek2's.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::load_arch_tensors
            Architecture::BailingMoe3 => ArchTraits { dense_ffn: None, ..BASE },
            // gpt-oss: output.weight and the attention output bias required, sinks, post_attention_norm as the
            // norm before the mixture of experts, experts in every block, and a window block rotating with
            // rope.freq_base_swa and the full blocks' frequency scale.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/openai-moe.cpp llama_model_openai_moe::load_arch_hparams
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/openai-moe.cpp llama_model_openai_moe::load_arch_tensors
            Architecture::GptOss => ArchTraits {
                output: Output::Required,
                attn_out_bias: OutBias::Required,
                sinks: true,
                ffn_norm: "post_attention_norm.weight",
                dense_ffn: None,
                swa_rope: SwaRope::OwnBase,
                ..BASE
            },
            // granite: as llama, the feed-forward with its optional biases and scales.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/granite.cpp llama_model_granite::load_arch_tensors
            Architecture::Granite => {
                ArchTraits { attn_out_bias: OutBias::Optional, dense_ffn: Some((true, true)), ..BASE }
            }
            // smollm3: llama's, with the feed-forward's biases and no scales.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/smollm3.cpp llama_model_smollm3::graph::graph
            Architecture::Smollm3 => {
                ArchTraits { attn_out_bias: OutBias::Optional, dense_ffn: Some((true, false)), ..BASE }
            }
            // lfm3: Q and K norms, the gate per head with its scale, post-norms both or neither in a block, and a
            // window block with a frequency scale of 1 and no frequency factors (only the full blocks load
            // rope_freqs).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm3.cpp llama_model_lfm3::load_arch_tensors
            Architecture::Lfm3 => ArchTraits {
                qk_norm: true,
                head_gate: HeadGate::Scaled,
                post_norms: PostNorms::BothOrNeither,
                swa_freq_factors: false,
                ..BASE
            },
            // k2-horizon: a feed-forward with no bias or scale.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/k2-horizon.cpp llama_model_k2_horizon::graph::graph
            Architecture::K2Horizon => ArchTraits { dense_ffn: Some((false, false)), ..BASE },
            // hunyuan-dense: no biases, the tied output allowed, Q and K norms after RoPE, and the feed-forward's
            // scales.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/hunyuan-vl.cpp llama_model_hunyuan_vl::graph::graph: the
            // graph hunyuan-dense runs.
            Architecture::HunyuanDense => ArchTraits {
                qkv_bias: false,
                fused_qkv_bias: false,
                qk_norm: true,
                qk_norm_after_rope: true,
                dense_ffn: Some((false, true)),
                ..BASE
            },
            // inkling2_loop: output.weight required (no tied embedding) and the experts; its blocks are code of
            // their own (`model::inkling`), which reads none of the other fields.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2-loop.cpp llama_model_inkling2_loop::load_arch_tensors
            Architecture::Inkling2Loop => ArchTraits { output: Output::Required, dense_ffn: None, ..BASE },
            // deepseek4 (and deepseek41, glm5-next): output.weight required, the token embedding never in its place;
            // their blocks are code of their own (`model::deepseek4`, `model::glm5`).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_tensors
            // nemochonk too (`model::nemochonk`).
            // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::load_arch_tensors
            Architecture::Deepseek4 | Architecture::Deepseek41 | Architecture::Glm5Next | Architecture::Nemochonk => {
                ArchTraits { output: Output::Required, dense_ffn: None, ..BASE }
            }
            // nemotron_h_moe: output.weight optional (the token embedding in its place); its blocks are code of their
            // own (`model::nemotron_h`).
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_tensors
            Architecture::NemotronHMoe => ArchTraits { dense_ffn: None, ..BASE },
            // mellum: output.weight required, Q and K norms, experts in every block, and plain RoPE in the window
            // blocks (frequency scale 1, no YaRN).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/mellum.cpp llama_model_mellum::load_arch_tensors
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/mellum.cpp llama_model_mellum::get_rope_params
            Architecture::Mellum => ArchTraits {
                output: Output::Required,
                qk_norm: true,
                dense_ffn: None,
                swa_rope: SwaRope::OwnBasePlain,
                ..BASE
            },
            // flint: output.weight required, Q and K norms, an optional attention output bias, sinks in every block,
            // and window blocks rotating with the full blocks' RoPE base and frequency scale.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/flint.cpp llama_model_flint::load_arch_tensors
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/flint.cpp llama_model_flint::get_rope_params
            Architecture::Flint => ArchTraits {
                output: Output::Required,
                qk_norm: true,
                attn_out_bias: OutBias::Optional,
                sinks: true,
                swa_rope: SwaRope::Same,
                ..BASE
            },
            // muse-glimmer: output.weight required, no attention biases, Q and K norms, the full-width output gate,
            // both post-norms with epsilon 1e-8 (written into the graph), the feed-forward's scales, the embedding
            // normed, and a window block rotating with rope.freq_base_swa and a frequency scale of 1.
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::load_arch_tensors
            // UPSTREAM llama.cpp a9d9b7e28652 src/models/muse-glimmer.cpp llama_model_muse_glimmer::graph::graph
            Architecture::MuseGlimmer => ArchTraits {
                output: Output::Required,
                qkv_bias: false,
                fused_qkv_bias: false,
                qk_norm: true,
                head_gate: HeadGate::Full,
                post_norms: PostNorms::Required,
                dense_ffn: Some((false, true)),
                post_norm_eps: Some(1e-8),
                embd_norm: true,
                ..BASE
            },
        }
    }
}
