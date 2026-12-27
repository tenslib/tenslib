//! The architectures tenslib runs, as `general.architecture` names them, and what is fixed per architecture.

use super::*;

/// The architectures tenslib can run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Architecture {
    /// `llama` (also Mistral, Mixtral and other LlamaModel conversions).
    Llama,
    /// `qwen2`.
    Qwen2,
    /// `qwen3`.
    Qwen3,
    /// `qwen2vl`: the language model of Qwen2-VL and Qwen2.5-VL: qwen2's block with multi-section RoPE whose sections
    /// are contiguous (not interleaved), so that a picture's rows can have two-dimensional positions.
    Qwen2Vl,
    /// `qwen3vl`: the language model of Qwen3-VL: qwen3's block with Qwen 3.5's interleaved multi-section RoPE, and
    /// DeepStack (a picture's rows carry vision features that the first blocks add).
    Qwen3Vl,
    /// `gemma3`: the language model of Gemma 3, without its vision projector.
    Gemma3,
    /// `phi3`: Phi-3 mini, Phi-3.5 mini and Phi-4 mini.
    Phi3,
    /// `qwen35`: Qwen 3.5 (dense), and the models built on it. Blocks of linear attention with a
    /// recurrent state, every few of them one of full attention with an output gate.
    Qwen35,
    /// `qwen35moe`: Qwen 3.5 with a mixture of experts and a shared expert in place of the dense
    /// feed-forward (Qwen3.5-35B-A3B and the models built on it).
    Qwen35Moe,
    /// `gemma4`: the language model of Gemma 4, without its image and audio encoders. gemma3 with
    /// two head sizes, keys and values shared by the last blocks, and per-layer token embeddings.
    Gemma4,
    /// `lfm2`: Liquid AI's LFM2 and LFM2.5 (dense). Short-convolution blocks with a small recurrent
    /// state, and qwen3-style attention blocks between them.
    Lfm2,
    /// `lfm2moe`: LFM2 with a mixture of experts in place of the feed-forward after the first few
    /// blocks (LFM2-8B-A1B, LFM2.5-8B-A1B).
    Lfm2Moe,
    /// `spark2_5`: XHToken's Spark X2.5. Fused QKV, a sigmoid gate per head on the attention output,
    /// sliding-window blocks with their own RoPE, and a GELU feed-forward.
    Spark2_5,
    /// `qwen3moe`: qwen3's attention with a mixture of experts in every block (Qwen3-30B-A3B,
    /// Qwen3-235B-A22B): softmax router, weights renormalised, no shared expert.
    Qwen3Moe,
    /// `deepseek2`: DeepSeek-V2 and V3 class models: multi-head latent attention (keys and values from
    /// one compressed latent per token), YaRN in the attention scale, and a mixture of experts with shared
    /// experts after some leading dense blocks.
    Deepseek2,
    /// `gpt-oss`: OpenAI's gpt-oss. Biases everywhere, a learned sink logit per attention head, window
    /// attention on even blocks, and a mixture of experts chosen by raw router logit with the clamped
    /// `swiglu_oai` activation; the experts are MXFP4.
    GptOss,
    /// `granite`: IBM's Granite 3 and 4 (dense, GraniteForCausalLM). llama with four multipliers: on the
    /// embedding, the attention scale, before each residual add, and on the logits.
    Granite,
    /// `smollm3`: Hugging Face's SmolLM3. llama with no RoPE in every fourth block.
    Smollm3,
    /// `lfm3`: Liquid AI's LFM3 (dense). lfm2's convolution and attention blocks, with sliding-window and full
    /// attention blocks, a sigmoid gate per attention head, optional post-norms and partial RoPE.
    Lfm3,
    /// `k2-horizon`: IFM's K2-Horizon (dense). Grouped-query attention whose residual-stream norms are group RMS
    /// norms; the optional Q/K norms, output gate and experts are read, not run, and refused.
    K2Horizon,
    /// `mellum`: JetBrains' Mellum2. qwen3moe's attention and experts in every block, with sliding-window blocks
    /// of their own plain RoPE and YaRN on the full ones.
    Mellum,
    /// `flint`: RecursiveSI's flint. Attention with sinks in every block (as gpt-oss), RoPE and sliding windows
    /// chosen per block, and deepseek2-style experts with one ungated shared expert after leading dense blocks.
    Flint,
    /// `bailingmoe3`: inclusionAI's Ling 3.0. Mostly KDA blocks (linear attention whose state decays per key
    /// channel), every few of them deepseek2's latent attention with a sigmoid gate per head; deepseek2-style
    /// experts with one shared expert after leading dense blocks.
    BailingMoe3,
    /// `qwen3next`: Qwen3-Next, qwen35moe's predecessor. The same blocks (linear attention or gated attention,
    /// routed experts and a gated shared expert) with plain NEOX RoPE, beta and alpha in one tensor, and each key
    /// head shared by consecutive value heads.
    Qwen3Next,
    /// `qwen4exp`: Qwen3.8-Flash-Next. qwen35moe's blocks with hyper-connections (several residual streams and a mixer
    /// in place of every norm), QSA sparse attention in the full-attention blocks, and PLE (hashed n-gram embeddings)
    /// in one block.
    Qwen4Exp,
    /// `hunyuan-dense`: Tencent's Hunyuan dense models (Hy-MT2-7B, Hunyuan-7B). llama's blocks with NEOX RoPE and an
    /// RMSNorm over each query and key head applied after RoPE.
    HunyuanDense,
    /// `inkling2_loop`: Thinking Machines' Inkling 2 with a looped core (Inkling-2-Mini). No RoPE (a learned
    /// relative-position bias), short convolutions on K, V and both block outputs, attention over depth in place of
    /// the residual, sigmoid-routed experts with the SITU activation, and a core of layers run several times.
    Inkling2Loop,
    /// `deepseek4`: DeepSeek-V4 (Flash, Pro). Four copies of the hidden state mixed by hyper-connections, attention
    /// over a sliding window of one shared key-and-value vector plus compressed rows of earlier blocks (chosen by a
    /// lightning indexer where the ratio is 4), a learned sink per head, grouped low-rank output, and experts routed
    /// by the square root of softplus or by a token-hash table.
    Deepseek4,
    /// `deepseek41`: DeepSeek-V4.1 (Flash). deepseek4's blocks with the copies read one sublayer late, compressed rows
    /// made in listed source blocks and chosen by listed indexers (within candidate blocks), and Engram's hashed n-gram
    /// embeddings.
    Deepseek41,
    /// `glm5-next`: GLM-5.3-Flash. Four hyper-connection copies (deepseek4's mixing, read out by their mean), KDA
    /// linear-attention blocks and latent-attention blocks without RoPE over the positions a k-pool indexer selects,
    /// sigmoid-routed experts with clamped SwiGLU.
    Glm5Next,
    /// `muse-glimmer`: the language model of Meta's Muse Glimmer. A dense decoder: the token embedding RMS-normed
    /// without a weight, four norms in each block (the two after the sublayers with epsilon 1e-8), Q and K norms, three
    /// window blocks with RoPE in every four and a full block without positions, a sigmoid output gate of the block's
    /// normed input, SwiGLU, and the logits scaled and soft-capped.
    MuseGlimmer,
    /// Nemotron-H with experts (Nemotron 3.5 Lightning): Mamba-2, attention and feed-forward blocks, each one
    /// sublayer; run by `model::nemotron_h`.
    NemotronHMoe,
    /// NemoChonk (Mistral 5 Nano): several residual streams, a gated delta product with three updates a token or
    /// attention over chosen rows, and experts in a latent width; run by `model::nemochonk`.
    Nemochonk,
}

/// How a dense feed-forward's gate acts on its up values: `down(act(gate) * up)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseGate {
    /// SwiGLU, most models'.
    Silu,
    /// The tanh form of GELU (gemma3, gemma4).
    GeluTanh,
    /// The exact GELU (spark2_5).
    GeluErf,
}

impl Architecture {
    /// Whether this is one of the architectures of the Qwen 3.5 family, whose blocks are linear attention or
    /// gated attention (qwen35, qwen35moe, and qwen3next, which differs in four places).
    pub fn is_qwen35(self) -> bool {
        matches!(
            self,
            Architecture::Qwen35 | Architecture::Qwen35Moe | Architecture::Qwen3Next | Architecture::Qwen4Exp
        )
    }

    /// Whether this is DeepSeek-V4 or V4.1, which share `model::deepseek4`.
    pub fn is_deepseek4(self) -> bool {
        matches!(self, Architecture::Deepseek4 | Architecture::Deepseek41)
    }

    /// Whether this is lfm2, lfm2moe or lfm3, whose blocks are short convolutions or attention.
    pub fn is_lfm2(self) -> bool {
        matches!(self, Architecture::Lfm2 | Architecture::Lfm2Moe | Architecture::Lfm3)
    }

    /// Whether the feed-forward is `gelu(gate) * up` (gemma3, gemma4, spark2_5) rather than SwiGLU.
    pub fn uses_gelu(self) -> bool {
        self.dense_gate() != DenseGate::Silu
    }

    /// The dense feed-forward's gate.
    pub(crate) fn dense_gate(self) -> DenseGate {
        match self {
            _ if self.is_gemma() => DenseGate::GeluTanh,
            // The publisher's model has the exact GELU (its `hidden_act` is "gelu"), and llama.cpp since c67eecf646.
            // UPSTREAM llama.cpp 9835ebd03ce7 src/models/spark2-5.cpp llama_model_spark2_5::graph: LLM_FFN_GELU_ERF
            Architecture::Spark2_5 => DenseGate::GeluErf,
            _ => DenseGate::Silu,
        }
    }

    /// Whether this is llama or an architecture its graph serves with small additions (granite, smollm3):
    /// LlamaModel's conversion (its Q and K rows permuted for NORM RoPE), its tensors and its feed-forward.
    pub fn is_llama_like(self) -> bool {
        matches!(self, Architecture::Llama | Architecture::Granite | Architecture::Smollm3)
    }

    /// Whether this is gemma3 or gemma4, which share the embedding scale, the GELU feed-forward, the
    /// norms after each sublayer, the sliding window and the soft-capping of the logits.
    pub fn is_gemma(self) -> bool {
        matches!(self, Architecture::Gemma3 | Architecture::Gemma4)
    }

    /// The architecture a GGUF file declares in `general.architecture`.
    ///
    /// A caller that opens a model asks this first, before reading the tokenizer or anything else: a
    /// file of an architecture that is not supported should be told so, and not be told about some
    /// other detail of it that is not supported either.
    ///
    /// # Errors
    ///
    /// - [`Error::Malformed`] if the key is missing.
    /// - [`Error::Unsupported`] for an architecture tenslib does not run, and for a BERT encoder, which
    ///   `encoder::Encoder` opens instead.
    pub fn from_gguf(metadata: &Metadata, path: &Path) -> Result<Self> {
        let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
        let arch_name = metadata
            .get("general.architecture")
            .and_then(TypedValue::as_str)
            .ok_or_else(|| malformed("general.architecture is missing".into()))?;
        Ok(match arch_name {
            "llama" => Architecture::Llama,
            "qwen2" => Architecture::Qwen2,
            "qwen3" => Architecture::Qwen3,
            "qwen3vl" => Architecture::Qwen3Vl,
            "qwen2vl" => Architecture::Qwen2Vl,
            "gemma3" => Architecture::Gemma3,
            "phi3" => Architecture::Phi3,
            "qwen35" => Architecture::Qwen35,
            "qwen35moe" => Architecture::Qwen35Moe,
            "qwen3next" => Architecture::Qwen3Next,
            "qwen4exp" => Architecture::Qwen4Exp,
            "gemma4" => Architecture::Gemma4,
            "lfm2" => Architecture::Lfm2,
            "lfm2moe" => Architecture::Lfm2Moe,
            "spark2_5" => Architecture::Spark2_5,
            "qwen3moe" => Architecture::Qwen3Moe,
            "deepseek2" => Architecture::Deepseek2,
            "gpt-oss" => Architecture::GptOss,
            "granite" => Architecture::Granite,
            "smollm3" => Architecture::Smollm3,
            "lfm3" => Architecture::Lfm3,
            "k2-horizon" => Architecture::K2Horizon,
            "mellum" => Architecture::Mellum,
            "flint" => Architecture::Flint,
            "bailingmoe3" => Architecture::BailingMoe3,
            "hunyuan-dense" => Architecture::HunyuanDense,
            "inkling2_loop" => Architecture::Inkling2Loop,
            "deepseek4" => Architecture::Deepseek4,
            "deepseek41" => Architecture::Deepseek41,
            "glm5-next" => Architecture::Glm5Next,
            "muse-glimmer" => Architecture::MuseGlimmer,
            "nemotron_h_moe" => Architecture::NemotronHMoe,
            "nemochonk" => Architecture::Nemochonk,
            // A BERT encoder makes embeddings and does not chat: `encoder::Encoder` opens it.
            "bert" => {
                return Err(Error::Unsupported {
                    path: path.to_path_buf(),
                    detail: "this is a BERT encoder, a model that makes embeddings and does not chat: open it with \
                             tenslib::encoder::Encoder"
                        .into(),
                });
            }
            // A drafter's file (DFlash/DSpark, EAGLE-3) proposes tokens for another model and cannot run alone: said as
            // such, not as an architecture that is missing.
            "dflash" | "eagle3" => {
                return Err(Error::Unsupported {
                    path: path.to_path_buf(),
                    detail:
                        "this file is a draft model: it proposes tokens for the model it was made for to check, and \
                             does not run on its own. Give it as that model's draft"
                            .into(),
                });
            }
            other => {
                return Err(Error::Unsupported {
                    path: path.to_path_buf(),
                    // This is the first message many people will see, with a model that runs
                    // elsewhere. It says what does run, in the names models go by, before why.
                    detail: format!(
                        "this model's architecture is {other:?}, which is not supported yet. Supported: \
                         llama (Llama 2 and 3, Mistral, Mixtral, TinyLlama, SmolLM2 and models built on them), \
                         qwen2 (Qwen2, Qwen2.5), qwen3 and qwen3moe (Qwen3, Qwen3-30B-A3B), qwen3vl (Qwen3-VL), qwen2vl (Qwen2.5-VL), qwen35 and qwen35moe (Qwen 3.5 and the models built \
                         on it), qwen3next (Qwen3-Next), qwen4exp (Qwen3.8-Flash-Next), \
                         gemma3 and gemma4 (text), phi3 (Phi-3, Phi-3.5, Phi-4 mini), lfm2 and lfm2moe (LFM2, LFM2.5), spark2_5 (Spark X2.5), deepseek2 (DeepSeek-V2, V2-Lite, GLM-4.7-Flash), gpt-oss, granite (Granite 3 and 4, dense), smollm3 (SmolLM3), lfm3 (LFM3), k2-horizon (K2-Horizon, dense), mellum (Mellum2), flint, bailingmoe3 (Ling 3.0), hunyuan-dense (Hy-MT2), inkling2_loop (Inkling-2-Mini), deepseek4 and deepseek41 (DeepSeek-V4, V4.1) glm5-next \
                         (GLM-5.3-Flash), muse-glimmer (Muse Glimmer), nemotron_h_moe (Nemotron 3.5 Lightning) and nemochonk \
                         (NemoChonk, Mistral 5 Nano). \
                         Other architectures are not supported"
                    ),
                });
            }
        })
    }

    /// The `general.architecture` string.
    pub fn name(self) -> &'static str {
        match self {
            Architecture::Llama => "llama",
            Architecture::Qwen2 => "qwen2",
            Architecture::Qwen3 => "qwen3",
            Architecture::Qwen3Vl => "qwen3vl",
            Architecture::Qwen2Vl => "qwen2vl",
            Architecture::Gemma3 => "gemma3",
            Architecture::Phi3 => "phi3",
            Architecture::Qwen35 => "qwen35",
            Architecture::Qwen35Moe => "qwen35moe",
            Architecture::Qwen3Next => "qwen3next",
            Architecture::Qwen4Exp => "qwen4exp",
            Architecture::Gemma4 => "gemma4",
            Architecture::Lfm2 => "lfm2",
            Architecture::Lfm2Moe => "lfm2moe",
            Architecture::Spark2_5 => "spark2_5",
            Architecture::Qwen3Moe => "qwen3moe",
            Architecture::Deepseek2 => "deepseek2",
            Architecture::GptOss => "gpt-oss",
            Architecture::Granite => "granite",
            Architecture::Smollm3 => "smollm3",
            Architecture::Lfm3 => "lfm3",
            Architecture::K2Horizon => "k2-horizon",
            Architecture::Mellum => "mellum",
            Architecture::Flint => "flint",
            Architecture::BailingMoe3 => "bailingmoe3",
            Architecture::HunyuanDense => "hunyuan-dense",
            Architecture::Inkling2Loop => "inkling2_loop",
            Architecture::Deepseek4 => "deepseek4",
            Architecture::Deepseek41 => "deepseek41",
            Architecture::Glm5Next => "glm5-next",
            Architecture::MuseGlimmer => "muse-glimmer",
            Architecture::NemotronHMoe => "nemotron_h_moe",
            Architecture::Nemochonk => "nemochonk",
        }
    }

    /// The RoPE pairing, fixed per architecture: which values of a head are rotated together.
    pub fn rope_type(self) -> RopeType {
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_rope_type
        match self {
            // Adjacent pairs. deepseek2 always has a latent (kv_lora_rank above 0) here, and bailingmoe3's text files
            // carry no RoPE sections (its checkpoints set rope_interleave); deepseek4 and deepseek41 alike.
            Architecture::Llama
            | Architecture::Deepseek2
            | Architecture::Granite
            | Architecture::Smollm3
            | Architecture::BailingMoe3
            | Architecture::Deepseek4
            | Architecture::Deepseek41
            | Architecture::MuseGlimmer => RopeType::Norm,
            // qwen35's IMROPE turns NEOX pairs; which position each pair reads is the sections' business
            // (`ModelConfig::rope_sections`, `kernels::rope_table_multi`). qwen3vl's IMROPE and qwen2vl's MROPE pair
            // values as NEOX does; for text, whose position channels all hold the token's position, they are NEOX
            // RoPE.
            Architecture::Qwen2
            | Architecture::Qwen3
            | Architecture::Qwen3Vl
            | Architecture::Qwen2Vl
            | Architecture::Gemma3
            | Architecture::Phi3
            | Architecture::Qwen35
            | Architecture::Qwen35Moe
            | Architecture::Qwen3Next
            | Architecture::Qwen4Exp
            | Architecture::Gemma4
            | Architecture::Lfm2
            | Architecture::Lfm2Moe
            | Architecture::Lfm3
            | Architecture::K2Horizon
            | Architecture::Mellum
            | Architecture::Flint
            | Architecture::Spark2_5
            | Architecture::Qwen3Moe
            | Architecture::GptOss
            | Architecture::HunyuanDense
            // inkling2_loop, glm5-next and nemotron_h_moe rotate nothing (llama.cpp gives them no RoPE type), so the
            // pairing named here is never used.
            | Architecture::Inkling2Loop
            | Architecture::Glm5Next
            | Architecture::NemotronHMoe
            | Architecture::Nemochonk => RopeType::Neox,

        }
    }
}
