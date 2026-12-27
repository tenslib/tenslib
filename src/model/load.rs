//! Building a [`Model`] from a GGUF file or a Hugging Face directory described in GGUF terms: every tensor each
//! architecture reads, with the choices of [`super::traits`], checked against its shape ([`Loader`]).

use super::*;
use crate::canonical::{ArrayValue, CanonicalTensor, Metadata, TensorData, TypedValue};
use crate::model::config::SsmConfig;

impl Model {
    /// Builds a model from a GGUF file: reads the hyperparameters and finds every tensor the
    /// architecture reads, checking its shape.
    ///
    /// `n_ctx` is the context the model will run with; it picks the long or short longrope factors.
    ///
    /// # Errors
    ///
    /// - Errors of [`ModelConfig::from_gguf`].
    /// - [`Error::MissingTensor`] for a required tensor that is absent.
    /// - [`Error::RuleViolation`] for a tensor with the wrong shape.
    pub fn from_gguf(file: &CanonicalFile, n_ctx: usize) -> Result<Self> {
        Self::from_canonical(file, n_ctx, None)
    }

    /// As [`Model::from_gguf`], for any file that uses GGUF tensor names and `{arch}.*` keys: a GGUF
    /// file, or a Hugging Face checkpoint converted by [`hf_checkpoint::HfCheckpoint::load`].
    ///
    /// `n_vocab` is the vocabulary size when the metadata has no `tokenizer.ggml.tokens` to count
    /// (see [`ModelConfig::from_gguf_with_vocab`]).
    ///
    /// # Errors
    ///
    /// As [`Model::from_gguf`].
    pub fn from_canonical(file: &CanonicalFile, n_ctx: usize, n_vocab: Option<usize>) -> Result<Self> {
        let path = &file.provenance.source_path;
        let mut config = ModelConfig::from_gguf_with_vocab(&file.metadata, path, n_vocab)?;
        // deepseek4 counts its MTP blocks in n_nextn, but a file converted without them (only the trunk) still
        // says so; when blk.{n_layer}.nextn.eh_proj.weight is absent the count is taken as 0, as llama.cpp does.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_hparams
        if let Some(ds) = &config.deepseek4
            && ds.n_nextn > 0
            && file.tensor(&format!("blk.{}.nextn.eh_proj.weight", config.n_layer)).is_none()
        {
            let mut metadata = file.metadata.clone();
            metadata.insert("deepseek4.nextn_predict_layers".into(), crate::canonical::TypedValue::U32(0));
            config = ModelConfig::from_gguf_with_vocab(&metadata, path, n_vocab)?;
        }
        // Hadamard-folded weights: a file may store weights multiplied by a Hadamard transform (`hadamard.rs`).
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams_hadamard
        let folding = hadamard::Folding::read(&file.metadata, &config, path)?;
        // The tensors by name, the first of a name as `CanonicalFile::tensor` finds it: a file of many tensors is
        // loaded in time linear in their number, not in its square.
        let mut index = std::collections::HashMap::with_capacity(file.tensors.len());
        for tensor in &file.tensors {
            index.entry(tensor.name.as_str()).or_insert(tensor);
        }
        let loader = Loader { file, index, config: &config, path, read: Default::default(), folding: folding.as_ref() };
        let c = &config;
        let embd = c.n_embd as u64;
        let arch = c.arch;
        let gemma4 = arch == Architecture::Gemma4;
        // What this architecture's graph does differently (`traits.rs`, each choice with its reason).
        let traits = arch.traits();

        // inkling2_loop's token_embd and output are padded past the vocabulary: they have vocab_size rows, more
        // than the tokenizer's tokens.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_tensors
        let vocab = c.inkling.as_ref().map_or(c.n_vocab, |k| k.n_vocab_padded) as u64;
        // A file of the MTP head alone (an `mtp-*.gguf` beside the model, as unsloth publishes for Qwen4-35B-A3B): its
        // last `nextn_predict_layers` blocks and the embedding and output, without the language blocks before them;
        // with `d2t` a reduced draft vocabulary as well. It is not a model that runs by itself: given as its model's
        // draft, it drafts (`session.rs`); opened as a model it is refused with that said, before a missing tensor is.
        // UPSTREAM llama.cpp a9d9b7e28652 src/models/qwen35.cpp llama_model_qwen35::load_arch_tensors: d2t
        let n_nextn = file
            .metadata
            .get(&format!("{}.nextn_predict_layers", arch.name()))
            .and_then(crate::canonical::TypedValue::as_u64)
            .unwrap_or(0);
        let mtp_only = n_nextn > 0 && !loader.index.keys().any(|name| name.starts_with("blk.0."));
        if mtp_only || (loader.has("d2t") && arch.is_qwen35()) {
            return Err(Error::Unsupported {
                path: path.to_path_buf(),
                detail: "this file holds a model's MTP head alone, without its language blocks: it is not a model \
                         that runs by itself; give it as the draft of the model it belongs to"
                    .into(),
            });
        }
        let token_embd = loader.matrix("token_embd.weight", &[vocab, embd])?;
        let output_norm = match traits.final_norm {
            // qwen4exp has no output_norm: its last hyper-connection mixer does that work.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::load_arch_tensors
            _ if arch == Architecture::Qwen4Exp => Vec::new(),
            FinalNorm::OutputNorm => loader.vector("output_norm.weight", embd)?,
            FinalNorm::TokenEmbdNorm => loader.vector("token_embd_norm.weight", embd)?,
        };
        // OUTPUT: when absent the embedding is reused (tied embeddings), where the architecture allows it.
        let vocab_rows = [vocab, embd];
        let output_tensor = match traits.output {
            Output::Optional => loader.optional_matrix("output.weight", &vocab_rows)?,
            Output::Required => Some(loader.matrix("output.weight", &vocab_rows)?),
            Output::Ignored => None,
        };
        let has_output = output_tensor.is_some();
        let output = match output_tensor {
            Some(w) => Linear {
                w,
                bias: if traits.output_bias { loader.optional_vector("output.bias", c.n_vocab as u64)? } else { None },
                scale: if traits.output_scale { loader.optional_scale("output.scale")? } else { None },
            },
            None => Linear {
                // In a version 2 folded file the tied head is token_embd (stored folded) taken back through the
                // input transform.
                w: folding.as_ref().and_then(|f| f.tied_head(&token_embd)).unwrap_or_else(|| token_embd.clone()),
                bias: None,
                scale: None,
            },
        };

        // inkling2_loop's layers are its own (`inkling.rs`, read by `Loader::inkling_weights`).
        // deepseek4's blocks too (`deepseek4.rs`, `Loader::deepseek4_weights`).
        let n_blocks = if c.inkling.is_some()
            || c.deepseek4.is_some()
            || c.glm5.is_some()
            || c.nemotron.is_some()
            || c.nemochonk.is_some()
        {
            0
        } else {
            c.n_layer
        };
        let mut blocks = Vec::with_capacity(n_blocks);
        for il in 0..n_blocks {
            // The block's own sizes: in gemma4 they differ between blocks (head size, heads, feed-forward width).
            let shape = c.layers[il];
            let (qw, kvw, ff, d) = (shape.q_width() as u64, shape.kv_width() as u64, shape.n_ff as u64, shape.d as u64);
            // gemma4: the last shared_kv_layers blocks compute no K or V; they read an earlier block's cache.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_hparams
            let stores_kv = il < c.n_layer_kv;
            let name = |role: &str| format!("blk.{il}.{role}");
            // A block tensor's optional bias, for the projections that take one (`traits.rs` says which).
            let attn_bias = |role: &str, len: u64| loader.optional_vector(&name(&format!("{role}.bias")), len);
            let linear = |role: &str, shape: &[u64], bias_len: Option<u64>, scale: bool| -> Result<Linear> {
                Ok(Linear {
                    w: loader.matrix(&name(&format!("{role}.weight")), shape)?,
                    bias: match bias_len {
                        Some(len) => attn_bias(role, len)?,
                        None => None,
                    },
                    scale: if scale { loader.optional_scale(&name(&format!("{role}.scale")))? } else { None },
                })
            };

            let mixer = if c.is_recurrent(il) && arch == Architecture::BailingMoe3 {
                // bailingmoe3's KDA (linear attention) block. `ModelConfig` reads its sizes for every bailingmoe3
                // file.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::load_arch_tensors
                let ssm = c.ssm.ok_or_else(|| Error::Malformed {
                    path: path.to_path_buf(),
                    format: "gguf",
                    detail: "a KDA block without the kda.* sizes".into(),
                })?;
                let (hs, heads, taps) = (ssm.d_inner as u64, ssm.n_v_heads as u64, ssm.d_conv as u64);
                // Each of the three convolutions is stored as [1, n_head * d_kda, 1, d_conv]: one kernel of d_conv
                // taps per channel, whose last tap multiplies the current token.
                // No capacity from the sizes: the tensors read next are checked against the file first.
                let mut conv = Vec::new();
                for role in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    conv.extend(loader.matrix(&name(&format!("{role}.weight")), &[1, hs, 1, taps])?.to_vec()?);
                }
                Mixer::Kda(Box::new(Kda {
                    q: linear("attn_q", &[hs, embd], None, false)?,
                    k: linear("attn_k", &[hs, embd], None, false)?,
                    v: linear("attn_v", &[hs, embd], None, false)?,
                    conv,
                    f_a: linear("ssm_f_a", &[hs, embd], None, false)?,
                    dt_bias: loader.vector(&name("ssm_dt.bias"), hs)?,
                    // Stored as [n_head, 1], under the bare name ssm_a (no .weight suffix).
                    a: loader.matrix(&name("ssm_a"), &[heads, 1])?.to_vec()?,
                    beta: linear("ssm_beta", &[heads, embd], None, false)?,
                    g_a: linear("ssm_g_a", &[hs, embd], None, false)?,
                    norm: loader.vector(&name("ssm_norm.weight"), ssm.d_state as u64)?,
                    out: linear("attn_output", &[embd, hs], None, false)?,
                }))
            } else if let Some(ml) = c.mla {
                // Multi-head latent attention (deepseek2 and the architectures built on it). Of these projections
                // only attn_output takes a `.scale`, and none has a bias; a scale stored for another of them is
                // caught by `check_scales`.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::load_arch_tensors
                let (dk, dv, lora) = (ml.d_k as u64, ml.d_v as u64, ml.kv_lora_rank as u64);
                let heads = c.n_head as u64;
                let q_a = if ml.q_lora_rank > 0 {
                    let rank = ml.q_lora_rank as u64;
                    Some((
                        linear("attn_q_a", &[rank, embd], None, false)?,
                        loader.vector(&name("attn_q_a_norm.weight"), rank)?,
                    ))
                } else {
                    None
                };
                let q = match &q_a {
                    Some(_) => linear("attn_q_b", &[heads * dk, ml.q_lora_rank as u64], None, false)?,
                    None => linear("attn_q", &[heads * dk, embd], None, false)?,
                };
                Mixer::Mla(Box::new(Mla {
                    q_a,
                    q,
                    kv_a: linear("attn_kv_a_mqa", &[lora + ml.d_rope as u64, embd], None, false)?,
                    kv_a_norm: loader.vector(&name("attn_kv_a_norm.weight"), lora)?,
                    kv: if ml.absorbed {
                        MlaKv::Absorbed {
                            k_b: loader.matrix(&name("attn_k_b.weight"), &[heads, lora, ml.d_nope as u64])?,
                            v_b: loader.matrix(&name("attn_v_b.weight"), &[heads, dv, lora])?,
                        }
                    } else {
                        MlaKv::Decompressed(linear("attn_kv_b", &[heads * (ml.d_nope as u64 + dv), lora], None, false)?)
                    },
                    attn_out: linear("attn_output", &[embd, heads * dv], None, true)?,
                    // bailingmoe3 gates each head's output with a sigmoid: attn_gate has one row per head.
                    head_gate: match arch {
                        Architecture::BailingMoe3 => Some(linear("attn_gate", &[heads, embd], None, false)?),
                        _ => None,
                    },
                }))
            } else if c.is_recurrent(il) && arch.is_lfm2() {
                // lfm2's short-convolution block. Neither projection takes a bias or a scale.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2.cpp llama_model_lfm2::load_arch_tensors
                Mixer::ShortConv(ShortConv {
                    in_proj: linear("shortconv.in_proj", &[3 * embd, embd], None, false)?,
                    conv: loader.matrix(&name("shortconv.conv.weight"), &[embd, c.l_cache as u64])?.to_vec()?,
                    out_proj: linear("shortconv.out_proj", &[embd, embd], None, false)?,
                })
            } else if c.is_recurrent(il) {
                // The qwen35 family's linear-attention (gated delta net) block. `ModelConfig` reads its sizes for
                // every file of the family.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::load_arch_tensors
                let ssm = c.ssm.ok_or_else(|| Error::Malformed {
                    path: path.to_path_buf(),
                    format: "gguf",
                    detail: "a linear-attention block without the ssm.* sizes".into(),
                })?;
                let (cw, hv) = (ssm.conv_width() as u64, ssm.n_v_heads as u64);
                let grouped =
                    if arch == Architecture::Qwen3Next { Some(loader.qwen3next_linear(il, &ssm)?) } else { None };
                // qwen4exp files, and qwen35 files from llama.cpp's converter since f6d944f6d5d3 and qwen35moe files
                // since 9835ebd03ce7, join `attn_qkv` and `attn_gate` into one tensor `attn_qkv_gate` (the Q, K, V rows, then the z
                // rows), and `ssm_beta` and `ssm_alpha` into `ssm_beta_alpha` (all beta rows, then all alpha rows);
                // older files keep them apart. Both forms are read.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::load_arch_tensors
                let fused = match arch {
                    Architecture::Qwen4Exp | Architecture::Qwen35 | Architecture::Qwen35Moe => {
                        loader.fused_linear(il, &ssm)?
                    }
                    _ => None,
                };
                let plain = |m: &Matrix| Linear { w: m.clone(), bias: None, scale: None };
                let fused_part =
                    |pick: fn(&FusedLinear) -> &Option<Linear>| fused.as_ref().and_then(|f| pick(f).clone());
                Mixer::Linear(LinearAttention {
                    qkv: match (grouped.as_ref().map(|g| &g.qkv), fused_part(|f| &f.qkv)) {
                        (Some(m), _) => plain(m),
                        (None, Some(l)) => l,
                        (None, None) => linear("attn_qkv", &[cw, embd], None, true)?,
                    },
                    gate: match (grouped.as_ref().and_then(|g| g.gate.as_ref()), fused_part(|f| &f.gate)) {
                        (Some(m), _) => plain(m),
                        (None, Some(l)) => l,
                        (None, None) => linear("attn_gate", &[ssm.d_inner as u64, embd], None, true)?,
                    },
                    beta: match (grouped.as_ref().map(|g| &g.beta), fused_part(|f| &f.beta)) {
                        (Some(m), _) => plain(m),
                        (None, Some(l)) => l,
                        (None, None) => linear("ssm_beta", &[hv, embd], None, true)?,
                    },
                    alpha: match (grouped.as_ref().map(|g| &g.alpha), fused_part(|f| &f.alpha)) {
                        (Some(m), _) => plain(m),
                        (None, Some(l)) => l,
                        (None, None) => linear("ssm_alpha", &[hv, embd], None, true)?,
                    },
                    dt_bias: loader.vector(&name("ssm_dt.bias"), hv)?,
                    // Stored under the bare name ssm_a (no .weight suffix).
                    a: loader.vector(&name("ssm_a"), hv)?,
                    conv: match &grouped {
                        Some(g) => g.conv.clone(),
                        None => loader.matrix(&name("ssm_conv1d.weight"), &[cw, ssm.d_conv as u64])?.to_vec()?,
                    },
                    norm: loader.vector(&name("ssm_norm.weight"), ssm.d_state as u64)?,
                    out: linear("ssm_out", &[embd, ssm.d_inner as u64], None, true)?,
                    sigmoid_gate: arch == Architecture::Qwen4Exp,
                })
            } else {
                // qwen35's query projection holds a gate beside each head's query, so it has twice the rows.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::load_arch_tensors
                let gated = traits.gated_query;
                let q_rows = if gated { 2 * qw } else { qw };
                let fused_shape = [q_rows + 2 * kvw, embd];
                let fused_has_bias = traits.fused_qkv_bias;
                let qkv = if loader.has(&name("attn_qkv.weight")) {
                    let fused_bias = fused_has_bias.then_some(q_rows + 2 * kvw);
                    let mut fused = linear("attn_qkv", &fused_shape, fused_bias, true)?;
                    if fused.bias.is_none() && fused_has_bias {
                        // A file with a joint attn_qkv may still keep the three biases apart: they are joined
                        // here in the joint tensor's row order, Q, K, then V.
                        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::create_tensor_qkv
                        if let (Some(bq), Some(bk), Some(bv)) =
                            (attn_bias("attn_q", q_rows)?, attn_bias("attn_k", kvw)?, attn_bias("attn_v", kvw)?)
                        {
                            fused.bias = Some([bq, bk, bv].concat());
                        }
                    }
                    Qkv::Fused(fused)
                } else {
                    let bias = |len: u64| traits.qkv_bias.then_some(len);
                    // gemma4: without a joint attn_qkv, a block that stores K and V needs attn_k, and attn_v is
                    // optional (without it V is the K projection). A block that shares another's cache reads
                    // neither, even when the file has them, as Gemma 4 E2B's files do.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_tensors
                    let (k, v) = if !stores_kv {
                        (None, None)
                    } else if gemma4 {
                        let v = match loader.optional_matrix(&name("attn_v.weight"), &[kvw, embd])? {
                            Some(w) => {
                                Some(Linear { w, bias: None, scale: loader.optional_scale(&name("attn_v.scale"))? })
                            }
                            None => None,
                        };
                        (Some(linear("attn_k", &[kvw, embd], None, true)?), v)
                    } else {
                        (
                            Some(linear("attn_k", &[kvw, embd], bias(kvw), true)?),
                            Some(linear("attn_v", &[kvw, embd], bias(kvw), true)?),
                        )
                    };
                    Qkv::Separate { q: linear("attn_q", &[q_rows, embd], bias(q_rows), true)?, k, v }
                };
                let out_bias = (traits.attn_out_bias == OutBias::Optional).then_some(embd);
                let mut attn_out = linear("attn_output", &[embd, qw], out_bias, true)?;
                if traits.attn_out_bias == OutBias::Required {
                    attn_out.bias = Some(loader.vector(&name("attn_output.bias"), embd)?);
                }

                let (q_norm, k_norm) = if traits.qk_norm {
                    // gemma4: attn_k_norm is needed only by a block that stores K and V.
                    let k_norm = if stores_kv { Some(loader.vector(&name("attn_k_norm.weight"), d)?) } else { None };
                    (Some(loader.vector(&name("attn_q_norm.weight"), d)?), k_norm)
                } else {
                    (None, None)
                };
                // spark2_5's attn_gate has one row per query head, one gate value each, applied with no bias or
                // scale.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/spark2-5.cpp llama_model_spark2_5::load_arch_tensors
                // k2-horizon's optional Q/K norms and output gate are not run here: no model we could check has
                // them, so a file that holds them is refused until they can be compared with llama.cpp's results.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/k2-horizon.cpp llama_model_k2_horizon::load_arch_tensors
                if arch == Architecture::K2Horizon {
                    for part in ["attn_q_norm", "attn_k_norm", "attn_gate"] {
                        if loader.has(&name(&format!("{part}.weight"))) {
                            return Err(Error::Unsupported {
                                path: loader.path.to_path_buf(),
                                detail: format!(
                                    "block {il} has {part}: k2-horizon's Q/K norms and output gate have not yet been \
                                     checked against llama.cpp on any model, so tenslib does not run them yet"
                                ),
                            });
                        }
                    }
                }
                let gate_rows = [shape.n_head as u64, embd];
                let head_gate = match traits.head_gate {
                    HeadGate::None => None,
                    HeadGate::Plain => Some(linear("attn_gate", &gate_rows, None, false)?),
                    HeadGate::Scaled => Some(linear("attn_gate", &gate_rows, None, true)?),
                    HeadGate::Full => Some(linear("attn_gate", &[(shape.n_head * shape.d) as u64, embd], None, true)?),
                };
                let sinks = if traits.sinks {
                    Some(loader.vector(&name("attn_sinks.weight"), shape.n_head as u64)?)
                } else {
                    None
                };
                Mixer::Attention { qkv, q_norm, k_norm, attn_out, gated, head_gate, sinks }
            };

            // gemma4: a block with a router (ffn_gate_inp) is a mixture-of-experts block, with experts beside its
            // dense feed-forward. It then needs ffn_gate_inp.scale ([n_embd]), and its experts' gate and up come
            // either as one stack ffn_gate_up_exps or as two; ffn_down_exps.scale ([n_expert]) holds the
            // checkpoint's per-expert scale.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_tensors
            let experts = if gemma4 && loader.has(&name("ffn_gate_inp.weight")) {
                let (e, ffe) = (c.n_expert as u64, c.n_ff_exp as u64);
                if e == 0 || c.n_expert_used == 0 || c.n_expert_used > c.n_expert || ffe == 0 {
                    return Err(Error::Malformed {
                        path: path.to_path_buf(),
                        format: "gguf",
                        detail: format!(
                            "block {il} has a router, but gemma4.expert_count is {e}, expert_used_count {} and \
                             expert_feed_forward_length {ffe}",
                            c.n_expert_used
                        ),
                    });
                }
                let fused = loader.has(&name("ffn_gate_up_exps.weight"));
                let (gate, up) = if fused {
                    let mut up = linear("ffn_gate_up_exps", &[e, 2 * ffe, embd], None, false)?;
                    // The joint stack takes the scale stored for the up stack.
                    up.scale = loader.optional_scale(&name("ffn_up_exps.scale"))?;
                    (None, up)
                } else {
                    (
                        Some(linear("ffn_gate_exps", &[e, ffe, embd], None, true)?),
                        linear("ffn_up_exps", &[e, ffe, embd], None, true)?,
                    )
                };
                Some(Box::new(Gemma4Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_scale: loader.vector(&name("ffn_gate_inp.scale"), embd)?,
                    pre_norm: loader.vector(&name("pre_ffw_norm_2.weight"), embd)?,
                    post_norm_1: loader.vector(&name("post_ffw_norm_1.weight"), embd)?,
                    post_norm_2: loader.vector(&name("post_ffw_norm_2.weight"), embd)?,
                    gate,
                    up,
                    down: linear("ffn_down_exps", &[e, embd, ffe], None, true)?,
                    fused,
                }))
            } else {
                None
            };
            let ffn = if arch == Architecture::Phi3 {
                // phi3 stores gate and up as one tensor ffn_up of 2 * n_ff rows, with no separate gate; neither
                // projection takes a bias or a scale.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/phi3.cpp llama_model_phi3::load_arch_tensors
                Ffn::Split {
                    up: linear("ffn_up", &[2 * ff, embd], None, false)?,
                    down: linear("ffn_down", &[embd, ff], None, false)?,
                }
            } else if matches!(arch, Architecture::Qwen35Moe | Architecture::Qwen3Next | Architecture::Qwen4Exp) {
                // qwen35moe's experts and shared expert. When ffn_gate_up_exps is present it replaces the separate
                // gate and up stacks: the first half of each expert's rows is the gate, the second half the up.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::create_tensor_gate_up_exps
                // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
                let (e, ffe, ffs) = (c.n_expert as u64, c.n_ff_exp as u64, c.n_ff_shexp as u64);
                let fused = loader.has(&name("ffn_gate_up_exps.weight"));
                let (gate, up) = if fused {
                    let mut up = linear("ffn_gate_up_exps", &[e, 2 * ffe, embd], None, false)?;
                    // The joint stack takes the scale stored for the up stack.
                    up.scale = loader.optional_scale(&name("ffn_up_exps.scale"))?;
                    (None, up)
                } else {
                    (
                        Some(linear("ffn_gate_exps", &[e, ffe, embd], None, true)?),
                        linear("ffn_up_exps", &[e, ffe, embd], None, true)?,
                    )
                };
                // The shared expert's gate ffn_gate_inp_shexp is a vector of n_embd, but the converter writes it
                // as [1, n_embd]; both shapes are taken.
                let gate_inp_name = name("ffn_gate_inp_shexp.weight");
                let gate_inp = match loader.optional_vector(&gate_inp_name, embd) {
                    Ok(Some(v)) => v,
                    _ => loader.matrix(&gate_inp_name, &[1, embd])?.to_vec()?,
                };
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: None,
                    gate,
                    up,
                    down: linear("ffn_down_exps", &[e, embd, ffe], None, true)?,
                    fused,
                    selection_bias: None,
                    shared: Some(Box::new(SharedExpert {
                        gate_inp: Some(gate_inp),
                        gate: linear("ffn_gate_shexp", &[ffs, embd], None, true)?,
                        up: linear("ffn_up_shexp", &[ffs, embd], None, true)?,
                        down: linear("ffn_down_shexp", &[embd, ffs], None, true)?,
                    })),
                }
            } else if arch == Architecture::Lfm2Moe && il >= c.n_dense_lead {
                // lfm2moe's blocks from n_dense_lead on are mixtures of experts: each expert is silu(gate) * up,
                // then down, without biases, and there is no shared expert. A `.scale` stored for an expert stack
                // is applied; exp_probs_b is the bias used only to choose experts.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm2moe.cpp llama_model_lfm2moe::load_arch_tensors
                let (e, ffe) = (c.n_expert as u64, c.n_ff_exp as u64);
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: None,
                    gate: Some(linear("ffn_gate_exps", &[e, ffe, embd], None, true)?),
                    up: linear("ffn_up_exps", &[e, ffe, embd], None, true)?,
                    down: linear("ffn_down_exps", &[e, embd, ffe], None, true)?,
                    fused: false,
                    shared: None,
                    selection_bias: Some(loader.vector(&name("exp_probs_b.bias"), e)?),
                }
            } else if matches!(arch, Architecture::Deepseek2 | Architecture::BailingMoe3) && il < c.n_dense_lead {
                // The first n_dense_lead blocks have a dense SwiGLU feed-forward, without biases or scales.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::load_arch_tensors
                Ffn::Dense {
                    gate: linear("ffn_gate", &[ff, embd], None, false)?,
                    up: linear("ffn_up", &[ff, embd], None, false)?,
                    down: linear("ffn_down", &[embd, ff], None, false)?,
                }
            } else if matches!(arch, Architecture::Deepseek2 | Architecture::BailingMoe3) {
                // The other blocks: the routed experts plus the shared experts, both added to the residual, neither
                // with a scale. exp_probs_b is the optional selection bias: it is added to the router's scores to
                // choose the experts, and not to the weights they are mixed with.
                let (e, ffe, ffs) = (c.n_expert as u64, c.n_ff_exp as u64, c.n_ff_shexp as u64);
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: None,
                    gate: Some(linear("ffn_gate_exps", &[e, ffe, embd], None, false)?),
                    up: linear("ffn_up_exps", &[e, ffe, embd], None, false)?,
                    down: linear("ffn_down_exps", &[e, embd, ffe], None, false)?,
                    fused: false,
                    shared: Some(Box::new(SharedExpert {
                        gate_inp: None,
                        gate: linear("ffn_gate_shexp", &[ffs, embd], None, false)?,
                        up: linear("ffn_up_shexp", &[ffs, embd], None, false)?,
                        down: linear("ffn_down_shexp", &[embd, ffs], None, false)?,
                    })),
                    // bailingmoe3 requires the selection bias in every expert block.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp load_arch_tensors
                    selection_bias: match arch {
                        Architecture::BailingMoe3 => Some(loader.vector(&name("exp_probs_b.bias"), e)?),
                        _ => loader.optional_vector(&name("exp_probs_b.bias"), e)?,
                    },
                }
            } else if arch == Architecture::Flint && il >= c.n_dense_lead {
                // flint's blocks from n_dense_lead on: the experts plus a shared SwiGLU expert of width
                // expert_shared_feed_forward_length, added without a gate. The optional exp_probs_b only chooses
                // experts. Neither the experts nor the shared expert take a bias or a scale.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/flint.cpp llama_model_flint::load_arch_tensors
                let (e, ffe, ffs) = (c.n_expert as u64, c.n_ff_exp as u64, c.n_ff_shexp as u64);
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: None,
                    gate: Some(linear("ffn_gate_exps", &[e, ffe, embd], None, false)?),
                    up: linear("ffn_up_exps", &[e, ffe, embd], None, false)?,
                    down: linear("ffn_down_exps", &[e, embd, ffe], None, false)?,
                    fused: false,
                    shared: Some(Box::new(SharedExpert {
                        gate_inp: None,
                        gate: linear("ffn_gate_shexp", &[ffs, embd], None, false)?,
                        up: linear("ffn_up_shexp", &[ffs, embd], None, false)?,
                        down: linear("ffn_down_shexp", &[embd, ffs], None, false)?,
                    })),
                    selection_bias: loader.optional_vector(&name("exp_probs_b.bias"), e)?,
                }
            } else if arch == Architecture::GptOss {
                // gpt-oss: the router and each expert stack carry a required bias. An expert stack's bias is
                // [n_expert, rows], one value per weight row, so it is kept in `Linear::bias` and sliced with the
                // rows (`Model::moe`).
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/openai-moe.cpp llama_model_openai_moe::load_arch_tensors
                let (e, ffe) = (c.n_expert as u64, c.n_ff_exp as u64);
                let expert = |role: &str, shape: &[u64]| -> Result<Linear> {
                    let rows = shape[0] * shape[1];
                    let bias = loader.matrix(&name(&format!("{role}.bias")), &shape[..2])?.to_vec()?;
                    debug_assert_eq!(bias.len() as u64, rows);
                    Ok(Linear {
                        w: loader.matrix(&name(&format!("{role}.weight")), shape)?,
                        bias: Some(bias),
                        scale: None,
                    })
                };
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: Some(loader.vector(&name("ffn_gate_inp.bias"), e)?),
                    gate: Some(expert("ffn_gate_exps", &[e, ffe, embd])?),
                    up: expert("ffn_up_exps", &[e, ffe, embd])?,
                    down: expert("ffn_down_exps", &[e, embd, ffe])?,
                    fused: false,
                    shared: None,
                    selection_bias: None,
                }
            } else if matches!(arch, Architecture::Qwen3Moe | Architecture::Mellum) {
                // qwen3moe, and mellum, whose experts work as qwen3moe's: every block is a mixture of experts of
                // width n_ff_exp, with no leading dense blocks, no shared expert, no router bias and no selection
                // bias. A `.scale` stored for an expert stack is applied.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3moe.cpp llama_model_qwen3moe::load_arch_tensors
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/mellum.cpp llama_model_mellum::load_arch_tensors
                let (e, ffe) = (c.n_expert as u64, c.n_ff_exp as u64);
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: None,
                    gate: Some(linear("ffn_gate_exps", &[e, ffe, embd], None, true)?),
                    up: linear("ffn_up_exps", &[e, ffe, embd], None, true)?,
                    down: linear("ffn_down_exps", &[e, embd, ffe], None, true)?,
                    fused: false,
                    shared: None,
                    selection_bias: None,
                }
            } else if c.n_expert > 0
                && !matches!(arch, Architecture::Lfm2Moe | Architecture::Gemma4 | Architecture::Flint)
            {
                // (gemma4's experts sit beside its dense feed-forward: `experts` above.)
                // llama (Mixtral and the like): with expert_count > 0 the blocks hold expert stacks in place of
                // the dense feed-forward; the gate stack is optional.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/llama.cpp llama_model_llama::load_arch_tensors
                let e = c.n_expert as u64;
                Ffn::Experts {
                    router: loader.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    router_bias: None,
                    gate: match loader.optional_matrix(&name("ffn_gate_exps.weight"), &[e, ff, embd])? {
                        Some(w) => {
                            Some(Linear { w, bias: None, scale: loader.optional_scale(&name("ffn_gate_exps.scale"))? })
                        }
                        None => None,
                    },
                    up: linear("ffn_up_exps", &[e, ff, embd], None, true)?,
                    down: linear("ffn_down_exps", &[e, embd, ff], None, true)?,
                    fused: false,
                    shared: None,
                    selection_bias: None,
                }
            } else {
                // Dense: biases and `.scale` tensors as the architecture's graph passes them (`traits.rs`).
                let (bias, scale) = traits
                    .dense_ffn
                    .unwrap_or_else(|| unreachable!("{}'s blocks are split, or experts, or loaded above", arch.name()));
                Ffn::Dense {
                    gate: linear("ffn_gate", &[ff, embd], bias.then_some(ff), scale)?,
                    up: linear("ffn_up", &[ff, embd], bias.then_some(ff), scale)?,
                    down: linear("ffn_down", &[embd, ff], bias.then_some(embd), scale)?,
                }
            };

            // gemma4: the per-layer embedding's tensors, when n_embd_per_layer > 0, and the optional output scale.
            let per_layer = if gemma4 && c.n_embd_per_layer > 0 {
                let pl = c.n_embd_per_layer as u64;
                Some(PerLayerBlock {
                    inp_gate: linear("inp_gate", &[pl, embd], None, false)?,
                    proj: linear("proj", &[embd, pl], None, false)?,
                    post_norm: loader.vector(&name("post_norm.weight"), embd)?,
                })
            } else {
                None
            };
            let out_scale = if gemma4 {
                loader.optional_vector(&name("layer_output_scale.weight"), 1)?.map(|s| s[0])
            } else {
                None
            };
            // The post-norms (`PostNorms`). lfm3's are optional but come in pairs: llama.cpp refuses a block that
            // has only one of the two, and so does this loader.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm3.cpp llama_model_lfm3::load_arch_tensors
            let post_norms = match traits.post_norms {
                PostNorms::None => (None, None),
                PostNorms::Required => (
                    Some(loader.vector(&name("post_attention_norm.weight"), embd)?),
                    Some(loader.vector(&name("post_ffw_norm.weight"), embd)?),
                ),
                PostNorms::BothOrNeither => {
                    let pair = (
                        loader.optional_vector(&name("post_attention_norm.weight"), embd)?,
                        loader.optional_vector(&name("post_ffw_norm.weight"), embd)?,
                    );
                    if pair.0.is_some() != pair.1.is_some() {
                        return Err(Error::RuleViolation {
                            path: loader.path.to_path_buf(),
                            rule: &crate::rules::MODEL_TENSOR_SHAPES,
                            detail: format!("block {il} has only one of post_attention_norm and post_ffw_norm"),
                        });
                    }
                    pair
                }
            };
            // qwen4exp's norms are its hyper-connection mixers' (`hyper.rs`): the block has none of its own.
            let own_norms = arch != Architecture::Qwen4Exp;
            blocks.push(Block {
                attn_norm: if own_norms { loader.vector(&name("attn_norm.weight"), embd)? } else { Vec::new() },
                mixer,
                post_attn_norm: post_norms.0,
                ffn_norm: if own_norms { loader.vector(&name(traits.ffn_norm), embd)? } else { Vec::new() },
                ffn,
                post_ffn_norm: post_norms.1,
                per_layer,
                out_scale,
                experts,
            });
        }

        // Frequency factors (llama and phi3): rope_freqs.weight, or for longrope the long or short
        // factors, long when the context exceeds n_ctx_orig_yarn. qwen2, qwen3 and gemma3 load none.
        let half_rot = (c.n_rot / 2) as u64;
        let freq_factors = match (arch, c.rope_scaling) {
            // phi3 chooses its long or short frequency factors once for the context: long when the context per
            // sequence is longer than rope.scaling.original_context_length, short otherwise. The file need not
            // say longrope, and without the tensors no factor is applied.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model::get_rope_factors
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/phi3.cpp llama_model_phi3::load_arch_tensors
            (Architecture::Phi3, _) => {
                let name =
                    if n_ctx > c.n_ctx_orig_yarn { "rope_factors_long.weight" } else { "rope_factors_short.weight" };
                loader.optional_vector(name, half_rot)?
            }
            (Architecture::Llama, RopeScaling::LongRope) => {
                let name =
                    if n_ctx > c.n_ctx_orig_yarn { "rope_factors_long.weight" } else { "rope_factors_short.weight" };
                loader.optional_vector(name, half_rot)?
            }
            // smollm3, like llama, takes an optional rope_freqs.weight on the blocks that rotate. (llama.cpp's
            // smollm3 loader creates no rope_freqs, so it would not run a file that has one.)
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/smollm3.cpp llama_model_smollm3::load_arch_tensors
            (Architecture::Llama | Architecture::Smollm3, _) => {
                loader.optional_vector("rope_freqs.weight", half_rot)?
            }
            // lfm3: rope_freqs is required when the file has a full-attention block, whose rotation it makes
            // partial; the window blocks use no factors (`forward`).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm3.cpp llama_model_lfm3::load_arch_tensors
            (Architecture::Lfm3, _) => {
                let full = (0..c.n_layer).any(|il| !c.is_recurrent(il) && !c.swa_layers[il]);
                if full { Some(loader.vector("rope_freqs.weight", half_rot)?) } else { None }
            }
            // gemma4: rope_freqs, of d_full / 2 values, is required when any block attends to every earlier
            // token. ggml's rope applies factor i to rotated pair i, so when fewer values than d_full rotate only
            // the first n_rot_full / 2 factors act; `kernels::rope_table` indexes them the same way.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_tensors
            (Architecture::Gemma4, _) => {
                let len = (c.d / 2) as u64;
                if c.swa_layers.iter().any(|&w| !w) {
                    Some(loader.vector("rope_freqs.weight", len)?)
                } else {
                    loader.optional_vector("rope_freqs.weight", len)?
                }
            }
            _ => None,
        };
        // gemma4: the three per_layer_* tensors of the per-layer embedding, when n_embd_per_layer > 0.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_tensors
        let per_layer_input = if gemma4 && c.n_embd_per_layer > 0 {
            let width = (c.n_layer * c.n_embd_per_layer) as u64;
            Some(PerLayerInput {
                token_embd: loader.matrix("per_layer_token_embd.weight", &[c.n_vocab as u64, width])?,
                model_proj: Linear {
                    w: loader.matrix("per_layer_model_proj.weight", &[width, embd])?,
                    bias: None,
                    scale: None,
                },
                proj_norm: loader.vector("per_layer_proj_norm.weight", c.n_embd_per_layer as u64)?,
            })
        } else {
            None
        };

        let rope = c.rope_params();
        // gemma3: a window layer rotates with rope_freq_base_swa and a scale of 1.0; every other RoPE value is
        // the same for both kinds of layer.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::load_arch_hparams
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model::get_rope_freq_scale
        // lfm2's window, when a file has one, changes which tokens are seen and nothing about RoPE (its
        // graph passes the same p to every attention block).
        // spark2_5: a window block uses rope.freq_base_swa (rope.freq_base when the file has none) and the
        // file's scale.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/spark2-5.cpp llama_model_spark2_5::load_arch_hparams
        let rope_swa = match traits.swa_rope {
            SwaRope::Same => rope,
            SwaRope::OwnBase => RopeParams { freq_base: c.rope_freq_base_swa, ..rope },
            SwaRope::OwnBaseUnscaled => RopeParams { freq_base: c.rope_freq_base_swa, freq_scale: 1.0, ..rope },
            SwaRope::OwnBasePlain => RopeParams {
                freq_base: c.rope_freq_base_swa,
                freq_scale: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                ..rope
            },
        };
        let hyper = match &config.hyper {
            Some(h) => Some(Box::new(loader.hyper_weights(h)?)),
            None => None,
        };
        let inkling = match &config.inkling {
            Some(k) => Some(Box::new(loader.inkling_weights(k)?)),
            None => None,
        };
        let deepseek4 = match &config.deepseek4 {
            Some(ds) => Some(Box::new(loader.deepseek4_weights(ds)?)),
            None => None,
        };
        let glm5 = match &config.glm5 {
            Some(g) => Some(Box::new(loader.glm5_weights(g)?)),
            None => None,
        };
        let nemotron = match &config.nemotron {
            Some(nm) => Some(Box::new(loader.nemotron_weights(nm)?)),
            None => None,
        };
        let nemochonk = match &config.nemochonk {
            Some(ck) => Some(Box::new(loader.nemochonk_weights(ck)?)),
            None => None,
        };
        // A Qwen3 reranker's `cls.output` ([2, n_embd]: the "yes" row, then the "no" row) and its optional bias.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3.cpp llama_model_qwen3::load_arch_tensors
        let cls_output = match loader.tensor("cls.output.weight") {
            Some(t) if config.pooling == crate::embedding::Pooling::Rank && t.shape.len() == 2 => {
                let rows = t.shape[0];
                Some(Linear {
                    w: loader.matrix("cls.output.weight", &[rows, embd])?,
                    bias: loader.optional_vector("cls.output.bias", rows)?,
                    scale: None,
                })
            }
            _ => None,
        };
        let rerank_template = file
            .metadata
            .get("tokenizer.chat_template.rerank")
            .and_then(crate::canonical::TypedValue::as_str)
            .map(str::to_string);
        loader.check_scales()?;
        if let Some(folding) = &folding {
            folding.check_complete(has_output)?;
        }
        // The MTP block, as a drafter (`mtp.rs`). One that cannot be read leaves the model as it is, with a note.
        let mtp = match MtpHead::from_canonical(file, n_ctx, n_vocab) {
            Ok(head) => head.map(Box::new),
            Err(error) => {
                config.notes.push(format!("the file's MTP block cannot be used to draft ({error})"));
                None
            }
        };
        let mut model = Model {
            rope,
            rope_swa,
            config,
            token_embd,
            blocks,
            output_norm,
            output,
            cls_output,
            rerank_template,
            cache_types: Default::default(),
            freq_factors,
            per_layer_input,
            hyper,
            inkling,
            deepseek4,
            glm5,
            nemotron,
            nemochonk,
            #[cfg(gpu)]
            gpu_forward: None,
            #[cfg(feature = "cuda")]
            expert_cache_bytes: 0,
            #[cfg(feature = "cuda")]
            copy_room: 0,
            #[cfg(feature = "cuda")]
            planned_for: None,
            #[cfg(feature = "cuda")]
            measured_rates: None,
            precision: Precision::Exact,
            fp4_prompts: false,
            hadamard_folded: folding.is_some(),
            mtp,
        };
        mark_prec_a4(&mut model, &file.metadata);
        Ok(model)
    }
}

/// The tensors a file marks as not to take 4-bit activations: `general.tensor_extra.name` (strings) and
/// `general.tensor_extra.prec_a4` (bools) paired by position, false marking a tensor that keeps its products' input at
/// 8 bits or more (llama.cpp's llama_prec_policy::load, src/llama-model.cpp at a9d9b7e28652, which refuses the file when
/// they do not pair). The hint matters only to the 4-bit prompt mode, so a file whose pair is malformed loads, with a
/// note, and none of its matrices takes 4-bit activations.
fn mark_prec_a4(model: &mut Model, metadata: &Metadata) {
    let marked = match prec_a4_marked(metadata) {
        None => return,
        Some(marked) => marked,
    };
    if marked.is_none() {
        model.config.notes.push(
            "general.tensor_extra.name and .prec_a4 do not pair (strings and bools of one length): no matrix takes \
             4-bit activations"
                .to_string(),
        );
    }
    for m in model.matrices_mut() {
        if marked.as_ref().is_none_or(|marked| marked.contains(m.name())) {
            m.set_a4(false);
        }
    }
}

/// [`mark_prec_a4`]'s reading: None without the hint, `Some(None)` for names and values that do not pair, else the
/// names marked false.
fn prec_a4_marked(metadata: &Metadata) -> Option<Option<std::collections::HashSet<String>>> {
    let names = metadata.get("general.tensor_extra.name")?;
    let values = metadata.get("general.tensor_extra.prec_a4").and_then(TypedValue::as_array);
    Some(match (names.as_array(), values) {
        (Some(ArrayValue::String(names)), Some(ArrayValue::Bool(values))) if names.len() == values.len() => {
            Some(names.iter().zip(values).filter(|(_, allowed)| !**allowed).map(|(n, _)| n.clone()).collect())
        }
        _ => None,
    })
}

#[cfg(test)]
mod prec_a4_tests {
    use super::*;

    fn metadata(names: ArrayValue, values: Option<ArrayValue>) -> Metadata {
        let mut m = Metadata::new();
        m.insert("general.tensor_extra.name".into(), TypedValue::Array(names));
        if let Some(values) = values {
            m.insert("general.tensor_extra.prec_a4".into(), TypedValue::Array(values));
        }
        m
    }

    #[test]
    fn the_tensors_marked_false_keep_eight_bits() {
        assert_eq!(prec_a4_marked(&Metadata::new()), None);
        let names = ArrayValue::String(vec!["blk.0.attn_q.weight".into(), "blk.0.ffn_down.weight".into()]);
        let marked = prec_a4_marked(&metadata(names.clone(), Some(ArrayValue::Bool(vec![true, false]))));
        assert_eq!(marked, Some(Some(["blk.0.ffn_down.weight".to_string()].into_iter().collect())));
        // Not a pair: values of another type, of another length, or missing.
        assert_eq!(prec_a4_marked(&metadata(names.clone(), Some(ArrayValue::U8(vec![1, 0])))), Some(None));
        assert_eq!(prec_a4_marked(&metadata(names.clone(), Some(ArrayValue::Bool(vec![false])))), Some(None));
        assert_eq!(prec_a4_marked(&metadata(names, None)), Some(None));
    }
}

/// Finds tensors in a GGUF file by name and checks their shapes.
struct Loader<'a> {
    file: &'a CanonicalFile,
    /// `file`'s tensors by name ([`Loader::tensor`]).
    index: std::collections::HashMap<&'a str, &'a CanonicalTensor>,
    config: &'a ModelConfig,
    path: &'a Path,
    /// The names of the tensors read so far, for [`Loader::check_scales`].
    read: std::cell::RefCell<std::collections::HashSet<String>>,
    /// A Hadamard-folded file's transforms, given to the weights as they are read.
    folding: Option<&'a hadamard::Folding>,
}

/// The rows of qwen3next's tensors that make the step's inputs, for `hk` key heads, `hv` value heads and heads of
/// `s` values: the rows of the joint projection `attn_qkv` (and the channels of the
/// convolution) with each query head and each key head repeated for the `hv / hk` value heads that read it, and the
/// rows of `ssm_ba` that hold beta and alpha, which come in groups of `r = hv / hk` beta rows and then `r` alpha rows
/// for each key head.
fn qwen3next_rows(hk: usize, hv: usize, s: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (r, q_rows) = (hv / hk, hk * s);
    let repeat = (0..2)
        .flat_map(|part| (0..hv).flat_map(move |h| (0..s).map(move |i| (part * q_rows + (h / r) * s + i) as u32)))
        .chain((2 * q_rows..2 * q_rows + hv * s).map(|i| i as u32))
        .collect();
    let beta = (0..hv).map(|h| ((h / r) * 2 * r + h % r) as u32).collect();
    let alpha = (0..hv).map(|h| ((h / r) * 2 * r + r + h % r) as u32).collect();
    (repeat, beta, alpha)
}

/// The linear-attention tensors that the converter writes joined (qwen4exp, qwen35, qwen35moe), each split into
/// what the block reads; `None` for a part the file holds separately.
struct FusedLinear {
    qkv: Option<Linear>,
    gate: Option<Linear>,
    beta: Option<Linear>,
    alpha: Option<Linear>,
}

/// What a qwen3next linear-attention block's tensors become when its key heads are repeated for the value heads
/// and its beta and alpha are taken apart ([`Loader::qwen3next_linear`]).
struct Qwen3NextLinear {
    /// `attn_qkv` with each query head and each key head repeated for every value head that reads it.
    qkv: Matrix,
    /// The same repeat of the convolution's channels (`ssm_conv1d.weight`, one row of the kernel a channel).
    conv: Vec<f32>,
    beta: Matrix,
    alpha: Matrix,
    /// The z rows taken from `ssm_in` in a file that holds the input projection as one tensor; `None` when the file
    /// has `attn_gate`.
    gate: Option<Matrix>,
}

/// The rows of an older qwen3next file's `ssm_in` (the checkpoint's in_proj_qkvz) that make `attn_qkv` and
/// `attn_gate`, for `hk` key heads of `s` values and `r` value heads (of `dv` values) to a key head. `ssm_in` holds,
/// for each key head in turn, its query rows, its key rows, its r value heads and its r gate heads; `attn_qkv` is all
/// the query rows, then all the key rows, then all the value rows, and `attn_gate` all the gate rows, each in key
/// head order.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3next.cpp llama_model_qwen3next::graph::build_qkvz
fn qwen3next_split_rows(hk: usize, s: usize, r: usize, dv: usize) -> (Vec<u32>, Vec<u32>) {
    let group = 2 * s + 2 * r * dv;
    let rows =
        |offset: usize, len: usize| (0..hk).flat_map(move |g| (0..len).map(move |i| (g * group + offset + i) as u32));
    let qkv = rows(0, s).chain(rows(s, s)).chain(rows(2 * s, r * dv)).collect();
    let gate = rows(2 * s + r * dv, r * dv).collect();
    (qkv, gate)
}

impl<'a> Loader<'a> {
    /// A matrix of rows `ids` of the tensor `name` of the listed `shape`, the stored bytes gathered into a new
    /// tensor of the same type: a row of a quantised matrix is whole blocks, so whatever the type, rows can be
    /// chosen and repeated without being decoded.
    fn matrix_of_rows(&self, name: &str, shape: &[u64], ids: &[u32]) -> Result<Matrix> {
        let whole = self.matrix(name, shape)?;
        let tensor = self.tensor(name).expect("found by `matrix`");
        if tensor.shape.len() != 2 {
            return Err(Error::Unsupported {
                path: self.path.to_path_buf(),
                detail: format!("{name} has shape {:?}, not a matrix", tensor.shape),
            });
        }
        let new_shape = vec![ids.len() as u64, tensor.shape[1]];
        let data = TensorData::from_bytes(&kernels::stored_rows(&whole, ids)?)?;
        let matrix = Matrix::new(CanonicalTensor { shape: new_shape, data, ..tensor.clone() });
        match self.folding {
            Some(folding) => folding.attach(name, matrix, self.config),
            None => Ok(matrix),
        }
    }

    /// inkling2_loop's layers and their tensors, each checked against the shape the architecture gives it.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_tensors
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2-loop.cpp llama_model_inkling2_loop::load_arch_tensors
    fn inkling_weights(&self, k: &config::InklingConfig) -> Result<inkling::InklingWeights> {
        let c = self.config;
        let (embd, nc, nr) = (c.n_embd as u64, k.n_conv as u64, k.n_rel as u64);
        // Every matrix with its `.scale` when the file has one: each projection applies its weight's scale.
        let linear = |name: &str, shape: &[u64]| -> Result<Linear> {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            Ok(Linear {
                w: self.matrix(name, shape)?,
                bias: None,
                scale: self.optional_scale(&format!("{base}.scale"))?,
            })
        };
        let values = |name: &str, shape: &[u64]| -> Result<Vec<f32>> { self.matrix(name, shape)?.to_vec() };
        let mut layers = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let name = |n: &str| format!("blk.{il}.{n}");
            let shape = c.layers[il];
            let (nh, nkv, dh) = (shape.n_head as u64, shape.n_head_kv as u64, shape.d as u64);
            let swa = c.swa_layers[il];
            // A sliding-window layer has one input norm, attn_norm; a full-attention layer has three, one each for
            // the query, key and value inputs.
            let norms = if swa {
                vec![self.vector(&name("attn_norm.weight"), embd)?]
            } else {
                ["attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"]
                    .iter()
                    .map(|n| self.vector(&name(&format!("{n}.weight")), embd))
                    .collect::<Result<_>>()?
            };
            // The relative-position bias reaches n_swa tokens back in a sliding-window layer, rel_extent otherwise.
            let extent = if swa { c.n_swa } else { k.rel_extent } as u64;
            let taps = |n: &str| -> Result<Option<Linear>> {
                if swa { Ok(None) } else { linear(&name(n), &[nkv * nc, embd]).map(Some) }
            };
            // Every layer but the first has attn_res_query, with one query row in a sliding-window layer and three
            // in a full-attention layer.
            let attn_res_query = if il > 0 {
                Some(values(&name("attn_res_query.weight"), &[if swa { 1 } else { 3 }, embd])?)
            } else {
                None
            };
            let looped = if (k.loop_start..k.loop_end).contains(&il) {
                let rank = k.gate_rank as u64;
                let ctrl = |part: &str| -> Result<inkling::Controller> {
                    Ok(inkling::Controller {
                        down: linear(&name(&format!("loop_{part}_ctrl_down.weight")), &[rank, 2 * embd])?,
                        gain: linear(&name(&format!("loop_{part}_ctrl_gain.weight")), &[embd, rank])?,
                        forget: linear(&name(&format!("loop_{part}_ctrl_forget.weight")), &[embd, rank])?,
                    })
                };
                Some(inkling::Looped {
                    msg_query: values(&name("loop_msg_query.weight"), &[4, embd])?,
                    ctrl: [ctrl("q")?, ctrl("k")?, ctrl("v")?, ctrl("ffn")?],
                })
            } else {
                None
            };
            let (e, ff) = (c.n_expert as u64, c.n_ff_exp as u64);
            layers.push(inkling::InklingLayer {
                swa,
                norms,
                q: linear(&name("attn_q.weight"), &[nh * dh, embd])?,
                k: linear(&name("attn_k.weight"), &[nkv * dh, embd])?,
                v: linear(&name("attn_v.weight"), &[nkv * dh, embd])?,
                out: linear(&name("attn_output.weight"), &[embd, nh * dh])?,
                gate: linear(&name("attn_gate.weight"), &[nh * dh, embd])?,
                sink: linear(&name("attn_sink_proj.weight"), &[nh, embd])?,
                rel: linear(&name("attn_rel.weight"), &[nh * nr, embd])?,
                q_clip: values(&name("attn_q_clip.weight"), &[nh, dh])?,
                rel_bias: values(&name("attn_rel_bias.weight"), &[extent, nr])?,
                rel_clip: values(&name("attn_rel_clip.weight"), &[nh, nr])?,
                k_conv: values(&name("attn_k_conv.weight"), &[nkv * dh, nc])?,
                v_conv: values(&name("attn_v_conv.weight"), &[nkv * dh, nc])?,
                k_taps: taps("attn_k_conv_proj.weight")?,
                v_taps: taps("attn_v_conv_proj.weight")?,
                post_conv: values(&name("attn_post_conv.weight"), &[embd, nc])?,
                attn_res_query,
                ffn_res_query: self.vector(&name("ffn_res_query.weight"), embd)?,
                ffn_norm: self.vector(&name("ffn_norm.weight"), embd)?,
                router: self.matrix(&name("ffn_gate_inp.weight"), &[e, embd])?,
                selection_bias: self.optional_vector(&name("exp_probs_b.bias"), e)?,
                gate_up: linear(&name("ffn_gate_up_exps.weight"), &[e, 2 * ff, embd])?,
                down: linear(&name("ffn_down_exps.weight"), &[e, embd, ff])?,
                ffn_post_conv: values(&name("ffn_post_conv.weight"), &[embd, nc])?,
                looped,
            });
        }
        Ok(inkling::InklingWeights {
            embd_norm: self.vector("token_embd_norm.weight", embd)?,
            output_res_query: self.vector("output_res_query.weight", embd)?,
            layers,
        })
    }

    /// deepseek4's blocks and output head (and deepseek41's), each tensor checked against the shape the architecture
    /// gives it; every matrix with its `.scale` when the file has one.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_tensors
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::load_arch_tensors
    fn deepseek4_weights(&self, ds: &config::Deepseek4Config) -> Result<deepseek4::Deepseek4Weights> {
        let c = self.config;
        let (embd, hc) = (c.n_embd as u64, ds.hc as u64);
        let (h, d, e, ff) = (c.n_head as u64, c.d as u64, c.n_expert as u64, c.n_ff_exp as u64);
        let (ql, g, ro) = (ds.q_lora as u64, ds.n_out_groups as u64, ds.o_lora as u64);
        let (ih, id) = (ds.idx_heads as u64, ds.idx_d as u64);
        let linear = |name: &str, shape: &[u64]| -> Result<Linear> {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            Ok(Linear {
                w: self.matrix(name, shape)?,
                bias: None,
                scale: self.optional_scale(&format!("{base}.scale"))?,
            })
        };
        let values = |name: &str, shape: &[u64]| -> Result<Vec<f32>> { self.matrix(name, shape)?.to_vec() };
        let mixing = |prefix: &str, rows: u64| -> Result<deepseek4::HcMixing> {
            Ok(deepseek4::HcMixing {
                fn_: linear(&format!("{prefix}_fn.weight"), &[rows, hc * embd])?,
                base: self.vector(&format!("{prefix}_base.weight"), rows)?,
                scale: self.vector(&format!("{prefix}_scale.weight"), if rows == hc { 1 } else { 3 })?,
            })
        };
        let compressor = |prefix: &str, ratio: u64, width: u64, norm: u64| -> Result<deepseek4::Compressor> {
            Ok(deepseek4::Compressor {
                kv: linear(&format!("{prefix}_kv.weight"), &[width, embd])?,
                gate: linear(&format!("{prefix}_gate.weight"), &[width, embd])?,
                ape: values(&format!("{prefix}_ape.weight"), &[ratio, width])?,
                norm: self.vector(&format!("{prefix}_norm.weight"), norm)?,
            })
        };
        let mut blocks = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let name = |n: &str| format!("blk.{il}.{n}");
            let ratio = ds.compress[il] as u64;
            // deepseek41 keeps its compressors only in the blocks that are their own kv source (the others reuse
            // an earlier block's), its indexers only in the index sources, and Engram in the blocks it names.
            let v41 = ds.v41.as_deref();
            let is_kv_source = v41.is_some_and(|v| ratio > 0 && v.kv_source(il) == Some(il));
            let is_idx_source = v41.is_some_and(|v| ratio > 0 && v.idx_source(il) == Some(il));
            let comp = match ratio {
                _ if v41.is_some() => None,
                0 => None,
                r => Some(compressor(&name("attn_compressor"), r, if r == 4 { 2 * d } else { d }, d)?),
            };
            let comp41 = if is_kv_source {
                Some(deepseek4::Compressor41 {
                    kv: linear(&name("attn_compressor_kv.weight"), &[d, embd])?,
                    gate: if ratio == 2 {
                        Some(linear(&name("attn_compressor_gate.weight"), &[d, embd])?)
                    } else {
                        None
                    },
                    norm: self.vector(&name("attn_compressor_norm.weight"), d)?,
                    ik: linear(&name("indexer.attn_k.weight"), &[id, d])?,
                    k_norm: self.vector(&name("indexer.k_norm.weight"), id)?,
                })
            } else {
                None
            };
            let indexer = if (v41.is_none() && ratio == 4) || is_idx_source {
                Some(deepseek4::Indexer {
                    proj: linear(&name("indexer.proj.weight"), &[ih, embd])?,
                    q_b: linear(&name("indexer.attn_q_b.weight"), &[ih * id, ql])?,
                    comp: if v41.is_none() {
                        Some(compressor(&name("indexer_compressor"), 4, 2 * id, id)?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };
            let engram = match v41.and_then(|v| v.engram.as_ref()) {
                Some(eng) if eng.layers.contains(&il) => Some(deepseek4::Engram {
                    kv: linear(&name("engram_kv.weight"), &[(hc + 1) * embd, (eng.cols() * eng.dim) as u64])?,
                    gate: values(&name("engram_gate.weight"), &[hc, embd])?,
                }),
                _ => None,
            };
            // The first n_hash blocks route by token id: ffn_gate_tid2eid (I32) lists each token's n_expert_used
            // experts.
            let tid2eid = if il < ds.n_hash {
                let tid = name("ffn_gate_tid2eid.weight");
                let k = c.n_expert_used as u64;
                let t = self
                    .tensor(&tid)
                    .ok_or_else(|| Error::MissingTensor { path: self.path.to_path_buf(), name: tid.clone() })?;
                if t.dtype != crate::dtype::DTypeId::Int32 || t.shape != [c.n_vocab as u64, k] {
                    return Err(Error::RuleViolation {
                        path: self.path.to_path_buf(),
                        rule: &crate::rules::MODEL_TENSOR_SHAPES,
                        detail: format!("{tid} is {:?} {:?}; it should be I32 [n_vocab, {k}]", t.dtype, t.shape),
                    });
                }
                self.read.borrow_mut().insert(tid.clone());
                let ids: Vec<i32> = t.data.bytes()?.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
                if let Some(bad) = ids.iter().find(|&&x| x < 0 || x as usize >= c.n_expert) {
                    return Err(Error::Malformed {
                        path: self.path.to_path_buf(),
                        format: "gguf",
                        detail: format!("{tid} names expert {bad}, of {}", c.n_expert),
                    });
                }
                Some(ids)
            } else {
                None
            };
            blocks.push(deepseek4::Ds4Block {
                hc_attn: mixing(&name("hc_attn"), (2 + hc) * hc)?,
                hc_ffn: mixing(&name("hc_ffn"), (2 + hc) * hc)?,
                attn_norm: self.vector(&name("attn_norm.weight"), embd)?,
                ffn_norm: self.vector(&name("ffn_norm.weight"), embd)?,
                sinks: self.vector(&name("attn_sinks.weight"), h)?,
                q_a: linear(&name("attn_q_a.weight"), &[ql, embd])?,
                q_a_norm: self.vector(&name("attn_q_a_norm.weight"), ql)?,
                q_b: linear(&name("attn_q_b.weight"), &[h * d, ql])?,
                kv: linear(&name("attn_kv.weight"), &[d, embd])?,
                kv_norm: self.vector(&name("attn_kv_a_norm.weight"), d)?,
                // Stored as [G, Ro, H*D/G]; as in llama.cpp only the element count has to match.
                out_a: linear(&name("attn_output_a.weight"), &[ro * g, h * d / g])?,
                out_b: linear(&name("attn_output_b.weight"), &[embd, g * ro])?,
                comp,
                comp41,
                indexer,
                engram,
                router: linear(&name("ffn_gate_inp.weight"), &[e, embd])?,
                tid2eid,
                selection_bias: if il < ds.n_hash { None } else { Some(self.vector(&name("exp_probs_b.bias"), e)?) },
                gate_exps: linear(&name("ffn_gate_exps.weight"), &[e, ff, embd])?,
                up_exps: linear(&name("ffn_up_exps.weight"), &[e, ff, embd])?,
                down_exps: linear(&name("ffn_down_exps.weight"), &[e, embd, ff])?,
                gate_shexp: linear(&name("ffn_gate_shexp.weight"), &[c.n_ff_shexp as u64, embd])?,
                up_shexp: linear(&name("ffn_up_shexp.weight"), &[c.n_ff_shexp as u64, embd])?,
                down_shexp: linear(&name("ffn_down_shexp.weight"), &[embd, c.n_ff_shexp as u64])?,
            });
        }
        // deepseek41 has no output head over the copies; its Engram tables are one tensor, the blocks' tables one
        // after the other (their first rows in ple.head_offsets).
        let (head, engram_table) = match ds.v41.as_deref() {
            None => (Some(mixing("output_hc", hc)?), None),
            Some(v) => {
                let table = match &v.engram {
                    Some(eng) => {
                        let rows = eng.offsets.iter().zip(&eng.sizes).map(|(o, s)| o + s).max().unwrap_or(0);
                        Some(self.matrix("per_layer_token_embd.weight", &[rows, eng.dim as u64])?)
                    }
                    None => None,
                };
                (None, table)
            }
        };
        Ok(deepseek4::Deepseek4Weights { blocks, head, engram_table })
    }

    /// nemotron_h_moe's blocks, each tensor checked against the shape the architecture gives it; every matrix with
    /// its optional `.scale`.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_tensors
    fn nemotron_weights(&self, nm: &config::NemotronConfig) -> Result<nemotron_h::NemotronWeights> {
        use nemotron_h::{NemotronAttention, NemotronExperts, NemotronLayer, NemotronMamba, NemotronQkv};
        let c = &self.config;
        let embd = c.n_embd as u64;
        let linear = |name: &str, shape: &[u64], bias: Option<u64>| -> Result<Linear> {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            Ok(Linear {
                w: self.matrix(name, shape)?,
                bias: match bias {
                    Some(rows) => self.optional_vector(&format!("{base}.bias"), rows)?,
                    None => None,
                },
                scale: self.optional_scale(&format!("{base}.scale"))?,
            })
        };
        let (di, heads, groups, ns, taps) =
            (nm.d_inner as u64, nm.n_ssm_head as u64, nm.n_group as u64, nm.d_state as u64, nm.d_conv as u64);
        let ch = nm.conv_channels() as u64;
        let mut blocks = Vec::with_capacity(c.n_layer);
        for (il, &kind) in nm.blocks.iter().enumerate() {
            let name = |n: &str| format!("blk.{il}.{n}");
            let layer = match kind {
                config::NemotronBlock::Mamba => NemotronLayer::Mamba(Box::new(NemotronMamba {
                    in_proj: linear(&name("ssm_in.weight"), &[2 * di + 2 * groups * ns + heads, embd], None)?,
                    conv: self.matrix(&name("ssm_conv1d.weight"), &[ch, taps])?.to_vec()?,
                    conv_bias: self.optional_vector(&name("ssm_conv1d.bias"), ch)?,
                    dt_bias: self.vector(&name("ssm_dt.bias"), heads)?,
                    a: self.matrix(&name("ssm_a"), &[heads, 1])?.to_vec()?,
                    d: self.matrix(&name("ssm_d"), &[heads, 1])?.to_vec()?,
                    norm: self.matrix(&name("ssm_norm.weight"), &[groups, di / groups])?.to_vec()?,
                    out: linear(&name("ssm_out.weight"), &[embd, di], None)?,
                })),
                config::NemotronBlock::Attention => {
                    let shape = c.layers[il];
                    let (qw, kvw) = (shape.q_width() as u64, shape.kv_width() as u64);
                    let qkv = if self.tensor(&name("attn_qkv.weight")).is_some() {
                        NemotronQkv::Fused(Box::new(linear(&name("attn_qkv.weight"), &[qw + 2 * kvw, embd], None)?))
                    } else {
                        NemotronQkv::Separate(Box::new([
                            linear(&name("attn_q.weight"), &[qw, embd], None)?,
                            linear(&name("attn_k.weight"), &[kvw, embd], None)?,
                            linear(&name("attn_v.weight"), &[kvw, embd], None)?,
                        ]))
                    };
                    NemotronLayer::Attention(Box::new(NemotronAttention {
                        qkv,
                        out: linear(&name("attn_output.weight"), &[embd, qw], Some(embd))?,
                    }))
                }
                config::NemotronBlock::FeedForward if c.n_expert > 0 => {
                    let (e, ff, sh) = (c.n_expert as u64, c.n_ff_exp as u64, c.n_ff_shexp as u64);
                    NemotronLayer::Experts(Box::new(NemotronExperts {
                        router: linear(&name("ffn_gate_inp.weight"), &[e, embd], None)?,
                        selection_bias: self.vector(&name("exp_probs_b.bias"), e)?,
                        up_exps: linear(&name("ffn_up_exps.weight"), &[e, ff, embd], None)?,
                        down_exps: linear(&name("ffn_down_exps.weight"), &[e, embd, ff], None)?,
                        up_shexp: linear(&name("ffn_up_shexp.weight"), &[sh, embd], None)?,
                        down_shexp: linear(&name("ffn_down_shexp.weight"), &[embd, sh], None)?,
                    }))
                }
                config::NemotronBlock::FeedForward => {
                    let ff = c.layers[il].n_ff as u64;
                    NemotronLayer::Dense(Box::new([
                        linear(&name("ffn_up.weight"), &[ff, embd], Some(ff))?,
                        linear(&name("ffn_down.weight"), &[embd, ff], Some(embd))?,
                    ]))
                }
            };
            blocks.push(nemotron_h::NemotronBlock { norm: self.vector(&name("attn_norm.weight"), embd)?, layer });
        }
        Ok(nemotron_h::NemotronWeights { blocks })
    }

    /// nemochonk's blocks, each tensor checked against the shape the architecture gives it; every matrix with its optional
    /// `.scale`.
    // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::load_arch_tensors
    fn nemochonk_weights(&self, ck: &config::NemochonkConfig) -> Result<nemochonk::ChonkWeights> {
        use nemochonk::{
            ChonkAttention, ChonkBlock, ChonkDelta, ChonkExperts, ChonkFfnWeights, ChonkMixer, ChonkRead, ChonkWrite,
        };
        let c = &self.config;
        let (embd, streams) = (c.n_embd as u64, ck.streams as u64);
        let (heads, d, vd, ups) =
            (ck.delta.heads as u64, ck.delta.d as u64, ck.delta.v as u64, ck.delta.updates as u64);
        let (ih, id) = (ck.idx_heads as u64, ck.idx_d as u64);
        let (e, ff, latent) = (c.n_expert as u64, c.n_ff_exp as u64, ck.latent as u64);
        let mut blocks = Vec::with_capacity(c.n_layer);
        for (il, &ffn) in ck.ffn.iter().enumerate() {
            let name = |n: &str| format!("blk.{il}.{n}");
            let linear = |n: &str, shape: &[u64]| -> Result<Linear> {
                Ok(Linear {
                    w: self.matrix(&name(&format!("{n}.weight")), shape)?,
                    bias: None,
                    scale: self.optional_scale(&name(&format!("{n}.scale")))?,
                })
            };
            let vector = |n: &str, len: u64| self.vector(&name(n), len);
            let read = |weights: &str, norm: &str| -> Result<ChonkRead> {
                Ok(ChonkRead { weights: vector(weights, streams)?, norm: vector(norm, embd)? })
            };
            let write = |of: &str| -> Result<ChonkWrite> {
                Ok(ChonkWrite {
                    mix: self.matrix(&name(&format!("hc_{of}_mix.weight")), &[streams, streams])?.to_vec()?,
                    write: vector(&format!("hc_{of}_write.weight"), streams)?,
                })
            };
            let mixer = if c.is_recurrent(il) {
                ChonkMixer::Delta(Box::new(ChonkDelta {
                    q: linear("attn_q", &[heads * d, embd])?,
                    k: linear("attn_k", &[heads * d * ups, embd])?,
                    v: linear("attn_v", &[heads * vd * ups, embd])?,
                    out: linear("attn_output", &[embd, heads * vd])?,
                    gate: linear("attn_gate", &[heads * vd, embd])?,
                    conv: self
                        .matrix(&name("ssm_conv1d.weight"), &[ck.conv_channels() as u64, ck.d_conv as u64])?
                        .to_vec()?,
                    alpha: linear("ssm_alpha", &[heads, embd])?,
                    beta: linear("ssm_beta", &[heads * ups, embd])?,
                    a: vector("ssm_a.weight", heads)?,
                    dt_bias: vector("ssm_dt.bias", heads)?,
                    norm: vector("ssm_norm.weight", heads * vd)?,
                }))
            } else {
                let (qw, kvw) = (c.layers[il].q_width() as u64, c.layers[il].kv_width() as u64);
                ChonkMixer::Attention(Box::new(ChonkAttention {
                    q: linear("attn_q", &[qw, embd])?,
                    k: linear("attn_k", &[kvw, embd])?,
                    v: linear("attn_v", &[kvw, embd])?,
                    out: linear("attn_output", &[embd, qw])?,
                    idx_q_norm: [vector("indexer.q_norm.weight", embd)?, vector("indexer.q_norm.bias", embd)?],
                    idx_k_norm: [vector("indexer.k_norm.weight", id)?, vector("indexer.k_norm.bias", id)?],
                    idx_q: linear("indexer.attn_q_b", &[ih * id, embd])?,
                    idx_k: linear("indexer.attn_k", &[id, embd])?,
                    idx_proj: linear("indexer.proj", &[ih, embd])?,
                }))
            };
            let weights = match ffn {
                config::ChonkFfn::None => None,
                config::ChonkFfn::Dense => {
                    let w = c.layers[il].n_ff as u64;
                    Some(ChonkFfnWeights::Dense(Box::new([
                        linear("ffn_up", &[w, embd])?,
                        linear("ffn_down", &[embd, w])?,
                    ])))
                }
                config::ChonkFfn::Experts => Some(ChonkFfnWeights::Experts(Box::new((
                    ChonkExperts {
                        router: linear("ffn_gate_inp", &[e, embd])?,
                        selection_bias: vector("exp_probs_b.bias", e)?,
                        latent_down: linear("ffn_latent_down", &[latent, embd])?,
                        routed_norm: vector("ffn_routed_norm.weight", latent)?,
                        latent_up: linear("ffn_latent_up", &[embd, latent])?,
                        up_exps: linear("ffn_up_exps", &[e, ff, latent])?,
                        down_exps: linear("ffn_down_exps", &[e, latent, ff])?,
                        up_shexp: linear("ffn_up_shexp", &[ff, embd])?,
                        down_shexp: linear("ffn_down_shexp", &[embd, ff])?,
                    },
                    read("hc_moe_read.weight", "ffn_pre_exp_norm.weight")?,
                )))),
            };
            blocks.push(ChonkBlock {
                attn_read: read("hc_attn_read.weight", "attn_norm.weight")?,
                mixer,
                attn_write: write("attn")?,
                ffn: match weights {
                    Some(w) => Some((read("hc_ffn_read.weight", "ffn_norm.weight")?, w, write("ffn")?)),
                    None => None,
                },
            });
        }
        Ok(nemochonk::ChonkWeights { blocks, head_read: self.vector("hc_head_read.weight", streams)? })
    }

    /// glm5-next's blocks, each tensor checked against the shape the architecture gives it; every matrix with its
    /// `.scale` when the file has one.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::load_arch_tensors
    fn glm5_weights(&self, g: &config::Glm5Config) -> Result<glm5::Glm5Weights> {
        let c = self.config;
        let (embd, hc) = (c.n_embd as u64, g.hc as u64);
        let heads = c.n_head as u64;
        let linear = |name: &str, shape: &[u64]| -> Result<Linear> {
            let base = name.strip_suffix(".weight").unwrap_or(name);
            Ok(Linear {
                w: self.matrix(name, shape)?,
                bias: None,
                scale: self.optional_scale(&format!("{base}.scale"))?,
            })
        };
        let mixing = |prefix: &str| -> Result<deepseek4::HcMixing> {
            let rows = (2 + hc) * hc;
            Ok(deepseek4::HcMixing {
                fn_: linear(&format!("{prefix}_fn.weight"), &[rows, hc * embd])?,
                base: self.vector(&format!("{prefix}_base.weight"), rows)?,
                scale: self.vector(&format!("{prefix}_scale.weight"), 3)?,
            })
        };
        let mut blocks = Vec::with_capacity(c.n_layer);
        for il in 0..c.n_layer {
            let name = |n: &str| format!("blk.{il}.{n}");
            let mixer = if c.is_recurrent(il) {
                let ssm = c.ssm.expect("glm5-next has its KDA sizes");
                let (hs, hd, taps) = (ssm.d_inner as u64, ssm.d_state as u64, ssm.d_conv as u64);
                // No capacity from the sizes: the tensors read next are checked against the file first.
                let mut conv = Vec::new();
                for role in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    conv.extend(self.matrix(&name(&format!("{role}.weight")), &[1, hs, 1, taps])?.to_vec()?);
                }
                glm5::Glm5Mixer::Kda(Box::new(glm5::Glm5Kda {
                    q: linear(&name("attn_q.weight"), &[hs, embd])?,
                    k: linear(&name("attn_k.weight"), &[hs, embd])?,
                    v: linear(&name("attn_v.weight"), &[hs, embd])?,
                    conv,
                    f_a: linear(&name("ssm_f_a.weight"), &[hd, embd])?,
                    f_b: linear(&name("ssm_f_b.weight"), &[hs, hd])?,
                    dt_bias: self.vector(&name("ssm_dt.bias"), hs)?,
                    a: self.vector(&name("ssm_a"), heads)?,
                    beta: linear(&name("ssm_beta.weight"), &[heads, embd])?,
                    g_a: linear(&name("ssm_g_a.weight"), &[hd, embd])?,
                    g_b: linear(&name("ssm_g_b.weight"), &[hs, hd])?,
                    norm: self.vector(&name("ssm_norm.weight"), hd)?,
                    out: linear(&name("attn_output.weight"), &[embd, hs])?,
                }))
            } else {
                let (ql, r, dk, dv) = (g.q_lora as u64, g.kv_lora as u64, g.dk as u64, g.dv as u64);
                let (ih, id) = (g.idx_heads as u64, g.idx_d as u64);
                let indexer = if g.idx_types[il] {
                    Some(glm5::Glm5Indexer {
                        q_b: linear(&name("indexer.attn_q_b.weight"), &[ih * id, ql])?,
                        k: linear(&name("indexer.attn_k.weight"), &[id, embd])?,
                        k_norm: self.vector(&name("indexer.k_norm.weight"), id)?,
                        k_norm_bias: self.vector(&name("indexer.k_norm.bias"), id)?,
                        proj: linear(&name("indexer.proj.weight"), &[ih, embd])?,
                        gate: linear(&name("indexer_compressor_gate.weight"), &[id, embd])?,
                        ape: self.matrix(&name("indexer_compressor_ape.weight"), &[g.kpool as u64, id])?.to_vec()?,
                    })
                } else {
                    None
                };
                glm5::Glm5Mixer::Latent(Box::new(glm5::Glm5Latent {
                    q_a: linear(&name("attn_q_a.weight"), &[ql, embd])?,
                    q_a_norm: self.vector(&name("attn_q_a_norm.weight"), ql)?,
                    q_b: linear(&name("attn_q_b.weight"), &[heads * dk, ql])?,
                    kv_a: linear(&name("attn_kv_a_mqa.weight"), &[r, embd])?,
                    kv_a_norm: self.vector(&name("attn_kv_a_norm.weight"), r)?,
                    k_b: linear(&name("attn_k_b.weight"), &[heads, r, dk])?,
                    v_b: linear(&name("attn_v_b.weight"), &[heads, dv, r])?,
                    out: linear(&name("attn_output.weight"), &[embd, heads * dv])?,
                    indexer,
                }))
            };
            let ffn = if il < c.n_dense_lead {
                let ff = c.layers[il].n_ff as u64;
                glm5::Glm5Ffn::Dense(Box::new(glm5::Glm5Dense {
                    gate: linear(&name("ffn_gate.weight"), &[ff, embd])?,
                    up: linear(&name("ffn_up.weight"), &[ff, embd])?,
                    down: linear(&name("ffn_down.weight"), &[embd, ff])?,
                }))
            } else {
                let (e, ff, sh) = (c.n_expert as u64, c.n_ff_exp as u64, c.n_ff_shexp as u64);
                glm5::Glm5Ffn::Experts(Box::new(glm5::Glm5Experts {
                    router: linear(&name("ffn_gate_inp.weight"), &[e, embd])?,
                    selection_bias: self.vector(&name("exp_probs_b.bias"), e)?,
                    gate_exps: linear(&name("ffn_gate_exps.weight"), &[e, ff, embd])?,
                    up_exps: linear(&name("ffn_up_exps.weight"), &[e, ff, embd])?,
                    down_exps: linear(&name("ffn_down_exps.weight"), &[e, embd, ff])?,
                    gate_shexp: linear(&name("ffn_gate_shexp.weight"), &[sh, embd])?,
                    up_shexp: linear(&name("ffn_up_shexp.weight"), &[sh, embd])?,
                    down_shexp: linear(&name("ffn_down_shexp.weight"), &[embd, sh])?,
                }))
            };
            blocks.push(glm5::Glm5Block {
                hc_attn: mixing(&name("hc_attn"))?,
                hc_ffn: mixing(&name("hc_ffn"))?,
                attn_norm: self.vector(&name("attn_norm.weight"), embd)?,
                ffn_norm: self.vector(&name("ffn_norm.weight"), embd)?,
                mixer,
                ffn,
            });
        }
        Ok(glm5::Glm5Weights { blocks })
    }

    /// qwen4exp's tensors beside qwen35moe's: each block's two hyper-connection mixers (`hc_attn_*`, `hc_ffn_*`,
    /// with either the merged `down_inject` or `down` and `inject`), the indexer of a block that compresses, the
    /// per-layer embedding (`ple_*`, `per_layer_token_embd`) and the output mixer (`output_hc_*`).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::load_arch_tensors
    fn hyper_weights(&self, h: &config::HyperConfig) -> Result<hyper::HyperWeights> {
        let embd = self.config.n_embd as u64;
        let (hc, lr) = (h.streams as u64, h.low_rank as u64);
        let wide = hc * embd;
        let linear = |name: &str, rows: u64, cols: u64| -> Result<Linear> {
            Ok(Linear { w: self.matrix(name, &[rows, cols])?, bias: None, scale: None })
        };
        let mix =
            |norm: &str, merged: Option<&str>, down: &str, up: &str, inject: Option<&str>| -> Result<hyper::HcMix> {
                let has_merged = merged.is_some_and(|m| self.has(&format!("{m}.weight")));
                Ok(hyper::HcMix {
                    norm: self.vector(&format!("{norm}.weight"), wide)?,
                    down_inject: match merged.filter(|_| has_merged) {
                        Some(m) => Some(linear(&format!("{m}.weight"), lr + hc, wide)?),
                        None => None,
                    },
                    down: match has_merged {
                        true => None,
                        false => Some(linear(&format!("{down}.weight"), lr, wide)?),
                    },
                    inject: match (has_merged, inject) {
                        (false, Some(i)) => Some(linear(&format!("{i}.weight"), hc, wide)?),
                        _ => None,
                    },
                    up: linear(&format!("{up}.weight"), wide, lr)?,
                })
            };
        let mut blocks = Vec::with_capacity(self.config.n_layer);
        for il in 0..self.config.n_layer {
            let p = |role: &str| format!("blk.{il}.{role}");
            let indexer = if h.compress[il] > 0 {
                let (heads, d) = (h.indexer_heads as u64, h.indexer_d as u64);
                Some(hyper::Indexer {
                    q_proj: linear(&p("indexer.q_proj.weight"), heads * d, embd)?,
                    k_proj: linear(&p("indexer.k_proj.weight"), d, embd)?,
                    q_norm: self.vector(&p("indexer.q_norm.weight"), d)?,
                    k_norm: self.vector(&p("indexer.k_norm.weight"), d)?,
                })
            } else {
                None
            };
            let ple = match &h.ple {
                Some(cfg) if cfg.layer == il => {
                    let heads_d = (cfg.heads() * cfg.d) as u64;
                    Some(hyper::PleBlock {
                        key: linear(&p("ple_key.weight"), wide, heads_d)?,
                        value: linear(&p("ple_value.weight"), embd, heads_d)?,
                        norm_key: self.vector(&p("ple_norm_key.weight"), wide)?,
                        norm_query: self.vector(&p("ple_norm_query.weight"), wide)?,
                        norm_conv: self.vector(&p("ple_norm_conv.weight"), wide)?,
                        // [streams * n_embd, kernel], or the same values as [streams * n_embd, 1, kernel], which converters also write.
                        conv: {
                            let name = p("ple_conv1d.weight");
                            let k = cfg.kernel as u64;
                            let three = self.tensor(&name).is_some_and(|t| t.shape.len() == 3);
                            let shape: &[u64] = if three { &[wide, 1, k] } else { &[wide, k] };
                            self.matrix(&name, shape)?.to_vec()?
                        },
                    })
                }
                _ => None,
            };
            blocks.push(hyper::HyperBlock {
                attn: mix(
                    &p("hc_attn_norm"),
                    Some(&p("hc_attn_down_inject")),
                    &p("hc_attn_down"),
                    &p("hc_attn_up"),
                    Some(&p("hc_attn_inject")),
                )?,
                ffn: mix(
                    &p("hc_ffn_norm"),
                    Some(&p("hc_ffn_down_inject")),
                    &p("hc_ffn_down"),
                    &p("hc_ffn_up"),
                    Some(&p("hc_ffn_inject")),
                )?,
                indexer,
                ple,
            });
        }
        let head = mix("output_hc_norm", None, "output_hc_down", "output_hc_up", None)?;
        let ple_table = match &h.ple {
            Some(cfg) => {
                let rows = self.tensor("per_layer_token_embd.weight").map(|t| t.shape[0]).unwrap_or(0);
                let needed = (0..cfg.heads()).map(|i| cfg.offsets[i] + cfg.vocab[i]).max().unwrap_or(0);
                if rows < needed {
                    return Err(Error::RuleViolation {
                        path: self.path.to_path_buf(),
                        rule: &crate::rules::MODEL_TENSOR_SHAPES,
                        detail: format!("per_layer_token_embd has {rows} rows, the hash heads reach {needed}"),
                    });
                }
                Some(self.matrix("per_layer_token_embd.weight", &[rows, cfg.d as u64])?)
            }
            None => None,
        };
        Ok(hyper::HyperWeights { blocks, head, ple_table })
    }

    /// The fused `attn_qkv_gate` (the Q, K, V rows, then the z rows) and `ssm_beta_alpha` (all beta rows, then all
    /// alpha rows) of block `il`, split, each part with the fused tensor's `.scale`; `None` for a block whose file
    /// holds neither.
    ///
    /// The converters for qwen4exp, qwen35 and qwen35moe write these joined tensors; older files hold the parts
    /// separately, and either form is read. The joined product's first 2 * key_dim + d_inner columns are the mixed
    /// Q, K, V input and the rest is z. Each output row is its own dot
    /// product, so the split weights give the very values of the joined product.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::load_arch_tensors
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::load_arch_tensors
    fn fused_linear(&self, il: usize, ssm: &SsmConfig) -> Result<Option<FusedLinear>> {
        let name = |role: &str| format!("blk.{il}.{role}.weight");
        let embd = self.config.n_embd as u64;
        let (cw, di, hv) = (ssm.conv_width(), ssm.d_inner, ssm.n_v_heads);
        let rows = |from: usize, len: usize| (from..from + len).map(|r| r as u32).collect::<Vec<u32>>();
        let part = |role: &str, shape: &[u64], from: usize, len: usize| -> Result<Linear> {
            Ok(Linear {
                w: self.matrix_of_rows(&name(role), shape, &rows(from, len))?,
                bias: None,
                scale: self.optional_scale(&format!("blk.{il}.{role}.scale"))?,
            })
        };
        let mut out = FusedLinear { qkv: None, gate: None, beta: None, alpha: None };
        if self.has(&name("attn_qkv_gate")) {
            let shape = [(cw + di) as u64, embd];
            out.qkv = Some(part("attn_qkv_gate", &shape, 0, cw)?);
            out.gate = Some(part("attn_qkv_gate", &shape, cw, di)?);
        }
        if self.has(&name("ssm_beta_alpha")) {
            let shape = [2 * hv as u64, embd];
            out.beta = Some(part("ssm_beta_alpha", &shape, 0, hv)?);
            out.alpha = Some(part("ssm_beta_alpha", &shape, hv, hv)?);
        }
        Ok((out.qkv.is_some() || out.beta.is_some()).then_some(out))
    }

    /// qwen3next's linear-attention tensors of block `il`, for the step the other qwen35 architectures share.
    ///
    /// In qwen3next value head h reads key head h / r (r value heads to a key head), so each query head and each key
    /// head serves r value heads. Here each is repeated r times in the rows of `attn_qkv` and in the channels of the
    /// convolution, so that every key head has a value head's and the step reads key head h for value head h as it
    /// does for qwen35. A repeated row has the very values of the first, so the
    /// repeated heads are bit for bit the original's. beta and alpha come from one tensor `ssm_ba` of 2 * n_v_heads
    /// rows, for each key head r beta rows and then r alpha rows.
    ///
    /// DECISION: the repeat is in the weights (the projection is 50% wider for Qwen3-Next-80B-A3B's 16 key and 32
    /// value heads of 128) and not in the three recurrence kernels of each device, whose key-head index is
    /// `h % n_k_heads`; the kernels, which qwen35 and bailingmoe3 share, stay as they are.
    ///
    /// Files an older converter wrote hold `ssm_in` (the checkpoint's in_proj_qkvz, grouped by key head) instead of
    /// `attn_qkv` and `attn_gate`. Its rows are taken apart as they are read ([`qwen3next_split_rows`]), so the block
    /// is the same as a newer file's.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3next.cpp llama_model_qwen3next::graph::build_layer_attn_linear
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3next.cpp llama_model_qwen3next::load_arch_tensors
    fn qwen3next_linear(&self, il: usize, ssm: &SsmConfig) -> Result<Qwen3NextLinear> {
        let name = |role: &str| format!("blk.{il}.{role}");
        let embd = self.config.n_embd as u64;
        let (hv, s) = (ssm.n_v_heads, ssm.d_state);
        // The file's key heads: `ssm` has one per value head already.
        let hk = self
            .file
            .metadata
            .get("qwen3next.ssm.group_count")
            .and_then(TypedValue::as_u64)
            .map(|v| v as usize)
            .filter(|&hk| hk > 0 && hv.is_multiple_of(hk))
            .ok_or_else(|| Error::RuleViolation {
                path: self.path.to_path_buf(),
                rule: &crate::rules::MODEL_HYPERPARAMETERS,
                detail: "ssm.group_count is missing, 0, or does not divide ssm.time_step_rank".into(),
            })?;
        let (q_rows, v_rows) = (hk * s, hv * s);
        let (repeat, beta_rows, alpha_rows) = qwen3next_rows(hk, hv, s);
        let (qkv, gate) = if self.has(&name("ssm_in.weight")) {
            let (r, dv) = (hv / hk, ssm.d_inner / hv);
            let (split_qkv, split_gate) = qwen3next_split_rows(hk, s, r, dv);
            let ids: Vec<u32> = repeat.iter().map(|&i| split_qkv[i as usize]).collect();
            let shape = [(hk * (2 * s + 2 * r * dv)) as u64, embd];
            let ssm_in = name("ssm_in.weight");
            (self.matrix_of_rows(&ssm_in, &shape, &ids)?, Some(self.matrix_of_rows(&ssm_in, &shape, &split_gate)?))
        } else {
            let shape = [(2 * q_rows + v_rows) as u64, embd];
            (self.matrix_of_rows(&name("attn_qkv.weight"), &shape, &repeat)?, None)
        };
        let conv_whole = self.matrix(&name("ssm_conv1d.weight"), &[(2 * q_rows + v_rows) as u64, ssm.d_conv as u64])?;
        let conv_values = conv_whole.to_vec()?;
        let conv = repeat.iter().flat_map(|&c| conv_values[c as usize * ssm.d_conv..][..ssm.d_conv].to_vec()).collect();
        let ba = name("ssm_ba.weight");
        let shape = [2 * hv as u64, embd];
        Ok(Qwen3NextLinear {
            qkv,
            conv,
            beta: self.matrix_of_rows(&ba, &shape, &beta_rows)?,
            alpha: self.matrix_of_rows(&ba, &shape, &alpha_rows)?,
            gate,
        })
    }

    /// The tensor called `name`, as `CanonicalFile::tensor` gives it, from the index.
    fn tensor(&self, name: &str) -> Option<&'a CanonicalTensor> {
        self.index.get(name).copied()
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.tensor(name).is_some()
    }

    pub(super) fn optional_matrix(&self, name: &str, shape: &[u64]) -> Result<Option<Matrix>> {
        let Some(tensor) = self.tensor(name) else { return Ok(None) };
        self.read.borrow_mut().insert(name.to_owned());
        // F8_E4M3 and NVFP4 weights cannot be used without their weight scale, so such a weight whose .scale is
        // missing refuses the file, as llama.cpp does.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model-loader.cpp llama_model_loader::create_tensor
        if matches!(tensor.dtype, crate::dtype::DTypeId::Float8E4m3fn | crate::dtype::DTypeId::GgmlNvfp4)
            && let Some(base) = name.strip_suffix(".weight")
            && self.tensor(&format!("{base}.scale")).is_none()
        {
            return Err(Error::Malformed {
                path: self.path.to_path_buf(),
                format: "gguf",
                detail: format!(
                    "{name} is {} and has no {base}.scale, without which it cannot be used: convert the model \
                     again",
                    tensor.dtype.name()
                ),
            });
        }
        // A matrix with a dimension of 0 is never a model's: the file's sizes (a `feed_forward_length` of 0, say) would
        // make one, and the products would then divide their work into pieces of nothing.
        if shape.contains(&0) || tensor.shape.contains(&0) {
            return Err(Error::Malformed {
                path: self.path.to_path_buf(),
                format: "gguf",
                detail: format!(
                    "{name} would have a dimension of 0 (shape {:?}, the file's sizes giving {shape:?})",
                    tensor.shape
                ),
            });
        }
        // Every tensor must have exactly the shape the architecture expects. Two shapes that differ only by outer
        // dimensions of size 1 (trailing ones in ggml's ne order) count as the same, whatever their number of
        // dimensions: llama-quantize writes bailingmoe3's [1, n, 1, d_conv] convolutions as [n, 1, d_conv].
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model-loader.cpp llama_model_loader::check_tensor_dims
        let unit_free = |s: &[u64]| -> Vec<u64> { s.iter().copied().skip_while(|&d| d == 1).collect() };
        if unit_free(&tensor.shape) != unit_free(shape) {
            return Err(Error::RuleViolation {
                path: self.path.to_path_buf(),
                rule: &crate::rules::MODEL_TENSOR_SHAPES,
                detail: format!(
                    "{name} has shape {:?}; a {} model's is {shape:?}",
                    tensor.shape,
                    self.config.arch.name()
                ),
            });
        }
        let matrix = Matrix::new(tensor.clone());
        match self.folding {
            Some(folding) => folding.attach(name, matrix, self.config).map(Some),
            None => Ok(Some(matrix)),
        }
    }

    pub(super) fn matrix(&self, name: &str, shape: &[u64]) -> Result<Matrix> {
        self.optional_matrix(name, shape)?
            .ok_or_else(|| Error::MissingTensor { path: self.path.to_path_buf(), name: name.to_string() })
    }

    pub(super) fn optional_vector(&self, name: &str, len: u64) -> Result<Option<Vec<f32>>> {
        self.optional_matrix(name, &[len])?.map(|m| m.to_vec()).transpose()
    }

    pub(super) fn vector(&self, name: &str, len: u64) -> Result<Vec<f32>> {
        self.matrix(name, &[len])?.to_vec()
    }

    /// A `.scale` tensor: shape [1], or [n_expert] for an expert tensor.
    ///
    /// A file may also hold one value per output channel (and per expert and channel). The graph code
    /// multiplies by one value per weight or per expert, so such a scale is taken only when its values
    /// are all the same within each weight; otherwise the file is refused.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model-loader.cpp llama_model_loader::create_tensor: the scale shapes
    pub(super) fn optional_scale(&self, name: &str) -> Result<Option<Vec<f32>>> {
        let Some(tensor) = self.tensor(name) else { return Ok(None) };
        self.read.borrow_mut().insert(name.to_owned());
        let values = Matrix::new(tensor.clone()).to_vec()?;
        let base = name.strip_suffix(".scale").unwrap_or(name);
        let weight = self.tensor(&format!("{base}.weight"));
        // An expert stack's shape is [n_expert, rows, cols]; one value per expert is what the code applies.
        let groups = match weight.map(|w| w.shape.as_slice()) {
            Some([e, _, _]) => *e as usize,
            _ => 1,
        };
        if values.len() == groups || values.is_empty() {
            return Ok(Some(values));
        }
        let per = values.len() / groups;
        if values.len() % groups == 0 && values.chunks(per).all(|c| c.iter().all(|&v| v == c[0])) {
            return Ok(Some(values.chunks(per).map(|c| c[0]).collect()));
        }
        Err(Error::Unsupported {
            path: self.path.to_path_buf(),
            detail: format!(
                "{name} holds {} values that differ along the output channels; per-channel weight scales \
                 are not supported yet",
                values.len()
            ),
        })
    }

    /// A matrix weight `<w>.weight` may come with `<w>.scale`, which multiplies the product (x @ w.T), and with
    /// `<w>.input_scale`. A weight scale may come with every matrix weight of every architecture. Where this
    /// crate's graph for the architecture does not read a `.scale` the file has, the weight scale would be lost; a
    /// scale of exactly 1 changes nothing and is passed over, any other refuses the file. The input scale divides
    /// the input before it is quantised and multiplies the product after, so it cancels and changes nothing in
    /// exact arithmetic: `.input_scale` tensors are not read.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_lora_mm
    // UPSTREAM llama.cpp f6d944f6d5d3 ggml/include/ggml.h ggml_mul_mat_ext
    fn check_scales(&self) -> Result<()> {
        let read = self.read.borrow();
        for tensor in &self.file.tensors {
            let Some(base) = tensor.name.strip_suffix(".scale") else { continue };
            if read.contains(&tensor.name) || !read.contains(&format!("{base}.weight")) {
                continue;
            }
            let values = Matrix::new(tensor.clone()).to_vec()?;
            if values.iter().any(|&v| v != 1.0) {
                return Err(Error::Unsupported {
                    path: self.path.to_path_buf(),
                    detail: format!(
                        "{} scales {base}.weight, which this crate's {} graph does not scale yet",
                        tensor.name,
                        self.config.arch.name()
                    ),
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{qwen3next_rows, qwen3next_split_rows};

    /// Two key heads of 2 values and four value heads: value heads 0 and 1 read key head 0, 2 and 3 read key head 1
    /// (qwen35's would read 0, 1, 0, 1); ssm_ba rows go beta, beta, alpha, alpha for each key head.
    #[test]
    fn qwen3next_rows_repeat_each_key_head_for_its_value_heads() {
        let (repeat, beta, alpha) = qwen3next_rows(2, 4, 2);
        // q: heads 0, 0, 1, 1 (rows 0-1 and 2-3); k: the same from row 4; v: rows 8 to 15 as they are.
        assert_eq!(&repeat[..8], [0, 1, 0, 1, 2, 3, 2, 3]);
        assert_eq!(&repeat[8..16], [4, 5, 4, 5, 6, 7, 6, 7]);
        assert_eq!(&repeat[16..], [8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(beta, [0, 1, 4, 5]);
        assert_eq!(alpha, [2, 3, 6, 7]);
        // One value head to a key head: nothing is repeated, ssm_ba alternates beta and alpha.
        let (repeat, beta, alpha) = qwen3next_rows(2, 2, 1);
        assert_eq!(repeat, (0..6).collect::<Vec<u32>>());
        assert_eq!((beta, alpha), (vec![0, 2], vec![1, 3]));
    }

    /// An older file's ssm_in for two key heads of 2 values, each with two value heads of 1 value: rows go q q k k v v
    /// z z for key head 0 (rows 0-7), then the same for key head 1 (rows 8-15). The split takes all q, all k, all v,
    /// and the z rows apart. (Checked end to end on a tiny model rewritten in the older form: its logits are the same
    /// bits from the fused file as from the split one.)
    // llama.cpp's logits are the same bits from both files too.
    #[test]
    fn an_older_files_ssm_in_splits_by_key_head() {
        let (qkv, gate) = qwen3next_split_rows(2, 2, 2, 1);
        assert_eq!(qkv, [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13]);
        assert_eq!(gate, [6, 7, 14, 15]);
    }
}
