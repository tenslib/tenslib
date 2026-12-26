use super::*;

/// The keys of a small gemma3 model: 12 layers, a window of 512, no pattern key.
fn gemma() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("gemma3".into()));
    for (key, value) in [
        ("embedding_length", 640),
        ("block_count", 12),
        ("context_length", 32768),
        ("feed_forward_length", 2048),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.sliding_window", 512),
    ] {
        m.insert(format!("gemma3.{key}"), TypedValue::U32(value));
    }
    m.insert("gemma3.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("gemma3.rope.freq_base".into(), TypedValue::F32(1_000_000.0));
    m
}

fn read(m: &Metadata) -> Result<ModelConfig> {
    ModelConfig::from_gguf_with_vocab(m, Path::new("g.gguf"), Some(100))
}

#[test]
fn gemma3_window_layers_follow_the_pattern() {
    let c = read(&gemma()).unwrap();
    assert_eq!((c.arch, c.n_swa, c.d, c.q_width()), (Architecture::Gemma3, 512, 256, 1024));
    // The default pattern is 6: every sixth layer (5, 11) attends to everything.
    let global: Vec<usize> = (0..12).filter(|&il| !c.swa_layers[il]).collect();
    assert_eq!(global, [5, 11]);
    // The window layers' base is 10000 unless the file says otherwise; the others use rope.freq_base.
    assert_eq!((c.rope_freq_base, c.rope_freq_base_swa), (1_000_000.0, 10000.0));
    assert_eq!(c.final_logit_softcapping, 0.0);

    // A number n: layer il is a window layer when n is 0 or il % n < n - 1.
    let mut m = gemma();
    m.insert("gemma3.attention.sliding_window_pattern".into(), TypedValue::U32(2));
    assert_eq!(read(&m).unwrap().swa_layers, [true, false].repeat(6));
    m.insert("gemma3.attention.sliding_window_pattern".into(), TypedValue::U32(0));
    assert!(read(&m).unwrap().swa_layers.iter().all(|&w| w));
    // An array names the window layers one by one.
    let mut flags = vec![false; 12];
    flags[3] = true;
    m.insert("gemma3.attention.sliding_window_pattern".into(), TypedValue::Array(ArrayValue::Bool(flags.clone())));
    assert_eq!(read(&m).unwrap().swa_layers, flags);
    m.insert("gemma3.rope.freq_base_swa".into(), TypedValue::F32(123.0));
    m.insert("gemma3.final_logit_softcapping".into(), TypedValue::F32(30.0));
    let c = read(&m).unwrap();
    assert_eq!((c.rope_freq_base_swa, c.final_logit_softcapping), (123.0, 30.0));
}

#[test]
fn gemma3_without_the_window_key_attends_to_everything() {
    let mut m = gemma();
    m.remove("gemma3.attention.sliding_window");
    // The pattern and the second base are then not read at all.
    m.insert("gemma3.attention.sliding_window_pattern".into(), TypedValue::U32(2));
    m.insert("gemma3.rope.freq_base_swa".into(), TypedValue::F32(123.0));
    let c = read(&m).unwrap();
    assert_eq!(c.n_swa, 0);
    assert!(c.swa_layers.iter().all(|&w| !w));
    assert_eq!(c.rope_freq_base_swa, 10000.0);
}

#[test]
fn gemma3_refusals() {
    // Key and value head sizes must be equal.
    let mut m = gemma();
    m.insert("gemma3.attention.value_length".into(), TypedValue::U32(128));
    assert!(matches!(read(&m).unwrap_err(), Error::RuleViolation { .. }));
    // A _swa size key describes a layout the gemma3 graph does not have.
    let mut m = gemma();
    m.insert("gemma3.attention.key_length_swa".into(), TypedValue::U32(128));
    assert!(matches!(read(&m).unwrap_err(), Error::Unsupported { .. }));
}

/// The keys of Phi-4 mini: 24 heads of 128, 8 KV heads, 96 rotated values, and the window key
/// the converter writes.
fn phi() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("phi3".into()));
    for (key, value) in [
        ("embedding_length", 3072),
        ("block_count", 32),
        ("context_length", 131_072),
        ("feed_forward_length", 8192),
        ("attention.head_count", 24),
        ("attention.head_count_kv", 8),
        ("rope.dimension_count", 96),
        ("rope.scaling.original_context_length", 4096),
        ("attention.sliding_window", 262_144),
    ] {
        m.insert(format!("phi3.{key}"), TypedValue::U32(value));
    }
    m.insert("phi3.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-5));
    m.insert("phi3.rope.scaling.attn_factor".into(), TypedValue::F32(1.19));
    m
}

#[test]
fn phi3_rotates_part_of_a_head_and_ignores_the_window() {
    let c = read(&phi()).unwrap();
    // The head size is not stored: embedding_length // head_count. Fewer values are rotated.
    assert_eq!((c.arch, c.d, c.n_rot, c.n_head_kv), (Architecture::Phi3, 128, 96, 8));
    assert_eq!((c.n_ctx_orig_yarn, c.rope_attn_factor), (4096, 1.19));
    // The window is not used, and the user is told.
    assert_eq!(c.n_swa, 0);
    assert!(c.swa_layers.iter().all(|&w| !w));
    assert_eq!(c.notes.len(), 1);
    assert!(c.notes[0].contains("sliding_window") && c.notes[0].contains("is ignored"));
    // Without the key, or with 0, there is nothing to say.
    let mut m = phi();
    m.insert("phi3.attention.sliding_window".into(), TypedValue::U32(0));
    assert!(read(&m).unwrap().notes.is_empty());
}

#[test]
fn another_architecture_is_refused_by_name_with_what_does_run() {
    let mut m = phi();
    m.insert("general.architecture".into(), TypedValue::String("olmo3".into()));
    let message = Architecture::from_gguf(&m, Path::new("model.gguf")).unwrap_err().to_string();
    assert!(message.contains("\"olmo3\"") && message.contains("not supported yet"), "{message}");
    // Every architecture that runs is named, so the list cannot fall behind the code.
    for arch in [
        Architecture::Llama,
        Architecture::Qwen2,
        Architecture::Qwen3,
        Architecture::Gemma3,
        Architecture::Phi3,
        Architecture::Qwen35,
        Architecture::Qwen35Moe,
        Architecture::Gemma4,
        Architecture::Lfm2,
        Architecture::Lfm2Moe,
        Architecture::Spark2_5,
    ] {
        assert!(message.contains(arch.name()), "{message} lacks {}", arch.name());
        let mut m = phi();
        m.insert("general.architecture".into(), TypedValue::String(arch.name().into()));
        assert_eq!(Architecture::from_gguf(&m, Path::new("model.gguf")).unwrap(), arch);
    }
    assert!(Architecture::from_gguf(&Metadata::new(), Path::new("model.gguf")).is_err());
}

/// The keys of Qwen3.5-0.8B: 25 blocks of which the last is an MTP block, and every fourth of
/// the rest full attention.
fn qwen35() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("qwen35".into()));
    for (key, value) in [
        ("embedding_length", 1024),
        ("block_count", 25),
        ("nextn_predict_layers", 1),
        ("context_length", 262_144),
        ("feed_forward_length", 3584),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("rope.dimension_count", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 16),
        ("ssm.inner_size", 2048),
    ] {
        m.insert(format!("qwen35.{key}"), TypedValue::U32(value));
    }
    m.insert("qwen35.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("qwen35.rope.dimension_sections".into(), TypedValue::Array(ArrayValue::I32(vec![11, 11, 10, 0])));
    m
}

#[test]
fn qwen35_blocks_and_sizes() {
    let c = read(&qwen35()).unwrap();
    // The MTP block is not a language block.
    assert_eq!((c.arch, c.n_layer, c.n_rot, c.d), (Architecture::Qwen35, 24, 64, 256));
    // Every fourth block is full attention.
    let full: Vec<usize> = (0..24).filter(|&il| !c.is_recurrent(il)).collect();
    assert_eq!(full, [3, 7, 11, 15, 19, 23]);
    assert_eq!(c.rope_sections, [11, 11, 10, 0]);
    let ssm = c.ssm.unwrap();
    assert_eq!((ssm.conv_width(), ssm.d_inner, ssm.n_v_heads), (6144, 2048, 16));
    // An explicit pattern wins, a single bool covers every block.
    let mut m = qwen35();
    m.insert("qwen35.attention.recurrent_layers".into(), TypedValue::Bool(false));
    assert!(read(&m).unwrap().recurrent.iter().all(|&r| !r));
    // Value heads of another size than the state are refused, as are missing sections.
    let mut m = qwen35();
    m.insert("qwen35.ssm.inner_size".into(), TypedValue::U32(2000));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
    let mut m = qwen35();
    m.remove("qwen35.rope.dimension_sections");
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
}

/// The keys of Gemma 4 E2B as the converter writes them: 35 blocks, every fifth attending to
/// everything with heads of 512, the others heads of 256; the last 20 share K and V; their
/// feed-forward is twice as wide.
fn gemma4() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("gemma4".into()));
    for (key, value) in [
        ("block_count", 35),
        ("context_length", 131_072),
        ("embedding_length", 1536),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 512),
        ("attention.value_length", 512),
        ("attention.sliding_window", 512),
        ("attention.shared_kv_layers", 20),
        ("embedding_length_per_layer_input", 256),
        ("attention.key_length_swa", 256),
        ("attention.value_length_swa", 256),
        ("rope.dimension_count", 512),
        ("rope.dimension_count_swa", 256),
    ] {
        m.insert(format!("gemma4.{key}"), TypedValue::U32(value));
    }
    let widths = (0..35).map(|il| if il < 15 { 6144 } else { 12288 }).collect();
    m.insert("gemma4.feed_forward_length".into(), TypedValue::Array(ArrayValue::U32(widths)));
    let pattern = (0..35).map(|il| il % 5 != 4).collect();
    m.insert("gemma4.attention.sliding_window_pattern".into(), TypedValue::Array(ArrayValue::Bool(pattern)));
    m.insert("gemma4.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("gemma4.rope.freq_base".into(), TypedValue::F32(1_000_000.0));
    m.insert("gemma4.final_logit_softcapping".into(), TypedValue::F32(30.0));
    m
}

#[test]
fn gemma4_blocks_have_their_own_sizes_and_share_k_and_v() {
    let c = read(&gemma4()).unwrap();
    assert_eq!(
        (c.arch, c.n_layer, c.n_layer_kv, c.n_embd_per_layer, c.n_swa),
        (Architecture::Gemma4, 35, 15, 256, 512)
    );
    // A window block has heads of key_length_swa, a full block of key_length.
    let window = LayerShape { n_head: 8, n_head_kv: 1, d: 256, n_rot: 256, n_ff: 6144 };
    assert_eq!(c.layers[0], window);
    assert_eq!(c.layers[4], LayerShape { d: 512, n_rot: 512, ..window });
    assert_eq!(c.layers[15].n_ff, 12288);
    assert_eq!((c.rope_freq_base, c.rope_freq_base_swa, c.final_logit_softcapping), (1_000_000.0, 10000.0, 30.0));
    // The shared blocks read block 13 (the last window block that stores) or 14.
    assert_eq!((c.kv_layer(3), c.kv_layer(15), c.kv_layer(19), c.kv_layer(34)), (3, 13, 14, 14));
    let widths = c.kv_widths();
    assert_eq!((widths[0], widths[4], widths[15]), (256, 512, 0));
    // From the first shared block on, only the last token of a call is needed.
    assert_eq!(c.last_token_from(), Some(15));

    // Required keys, and the pattern as an array; at least two blocks that store K and V.
    for key in ["attention.sliding_window", "attention.key_length_swa", "embedding_length_per_layer_input"] {
        let mut m = gemma4();
        m.remove(&format!("gemma4.{key}"));
        assert!(matches!(read(&m), Err(Error::RuleViolation { .. })), "{key}");
    }
    let mut m = gemma4();
    m.insert("gemma4.attention.sliding_window_pattern".into(), TypedValue::U32(5));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
    let mut m = gemma4();
    m.insert("gemma4.attention.value_length_swa".into(), TypedValue::U32(128));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
    let mut m = gemma4();
    m.insert("gemma4.attention.shared_kv_layers".into(), TypedValue::U32(34));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
    // Without head_count_kv, every block has as many K/V heads as query heads.
    let mut m = gemma4();
    m.remove("gemma4.attention.head_count_kv");
    assert_eq!(read(&m).unwrap().layers[7].n_head_kv, 8);
}

/// The keys of LFM2.5-350M: 16 blocks, of which 6 are attention (head_count_kv 8) and the rest
/// short convolutions of 3 taps.
fn lfm2() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("lfm2".into()));
    for (key, value) in [
        ("block_count", 16),
        ("context_length", 128_000),
        ("embedding_length", 1024),
        ("feed_forward_length", 4608),
        ("attention.head_count", 16),
        ("shortconv.l_cache", 3),
    ] {
        m.insert(format!("lfm2.{key}"), TypedValue::U32(value));
    }
    let kv = vec![0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0];
    m.insert("lfm2.attention.head_count_kv".into(), TypedValue::Array(ArrayValue::U32(kv)));
    m.insert("lfm2.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-5));
    m
}

#[test]
fn lfm2_blocks_are_convolutions_where_head_count_kv_is_0() {
    let c = read(&lfm2()).unwrap();
    assert_eq!((c.arch, c.d, c.n_head_kv, c.l_cache, c.n_swa), (Architecture::Lfm2, 64, 8, 3, 0));
    // Block il is a convolution block exactly when its attention.head_count_kv entry is 0.
    let attention: Vec<usize> = (0..16).filter(|&il| !c.is_recurrent(il)).collect();
    assert_eq!(attention, [2, 5, 8, 10, 12, 14]);
    assert_eq!((c.kv_widths()[0], c.kv_widths()[2]), (0, 512));
    assert_eq!(c.recurrent_sizes(), Some((2 * 1024, 0)));
    // A window, when a file has one, covers every attention block.
    let mut m = lfm2();
    m.insert("lfm2.attention.sliding_window".into(), TypedValue::U32(64));
    let c = read(&m).unwrap();
    assert!(c.n_swa == 64 && c.swa_layers[2] && !c.swa_layers[0]);
    // l_cache is required and at least 2; the query width is the model width.
    let mut m = lfm2();
    m.insert("lfm2.shortconv.l_cache".into(), TypedValue::U32(1));
    assert!(matches!(read(&m), Err(Error::Malformed { .. })));
    let mut m = lfm2();
    m.insert("lfm2.attention.key_length".into(), TypedValue::U32(32));
    m.insert("lfm2.attention.value_length".into(), TypedValue::U32(32));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
}

#[test]
fn lfm2moe_reads_its_experts_and_dense_blocks() {
    let mut m = Metadata::new();
    for (key, value) in lfm2().iter() {
        m.insert(key.replace("lfm2.", "lfm2moe."), value.clone());
    }
    m.insert("general.architecture".into(), TypedValue::String("lfm2moe".into()));
    for (key, value) in [
        ("expert_count", 32),
        ("expert_used_count", 4),
        ("expert_feed_forward_length", 1792),
        ("leading_dense_block_count", 2),
        ("expert_gating_func", 2),
    ] {
        m.insert(format!("lfm2moe.{key}"), TypedValue::U32(value));
    }
    let c = read(&m).unwrap();
    assert_eq!((c.arch, c.n_expert, c.n_expert_used, c.n_ff_exp), (Architecture::Lfm2Moe, 32, 4, 1792));
    assert_eq!((c.n_dense_lead, c.gating, c.l_cache), (2, MoeGating::Sigmoid, 3));
    assert!(c.is_recurrent(0) && !c.is_recurrent(2));
    // The gating function is required, and only 1 and 2 are described.
    m.insert("lfm2moe.expert_gating_func".into(), TypedValue::U32(3));
    assert!(matches!(read(&m), Err(Error::Unsupported { .. })));
    m.remove("lfm2moe.expert_gating_func");
    assert!(matches!(read(&m), Err(Error::Malformed { .. })));
}

#[test]
fn spark2_5_window_blocks_have_their_own_rope() {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("spark2_5".into()));
    for (key, value) in [
        ("block_count", 4),
        ("context_length", 32768),
        ("embedding_length", 2048),
        ("feed_forward_length", 6144),
        ("attention.head_count", 8),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.sliding_window", 512),
        ("rope.dimension_count", 64),
        ("rope.dimension_count_swa", 256),
    ] {
        m.insert(format!("spark2_5.{key}"), TypedValue::U32(value));
    }
    m.insert("spark2_5.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("spark2_5.rope.freq_base".into(), TypedValue::F32(1_000_000.0));
    let pattern = vec![true, true, true, false];
    m.insert("spark2_5.attention.sliding_window_pattern".into(), TypedValue::Array(ArrayValue::Bool(pattern)));
    let c = read(&m).unwrap();
    assert_eq!((c.arch, c.n_swa, c.d), (Architecture::Spark2_5, 512, 256));
    assert_eq!((c.layers[0].n_rot, c.layers[3].n_rot), (256, 64));
    // The window's base defaults to rope.freq_base.
    assert_eq!(c.rope_freq_base_swa, 1_000_000.0);
    // One head size, and the window keys are required.
    let mut bad = m.clone();
    bad.insert("spark2_5.attention.key_length_swa".into(), TypedValue::U32(128));
    assert!(matches!(read(&bad), Err(Error::RuleViolation { .. })));
    let mut bad = m.clone();
    bad.remove("spark2_5.attention.sliding_window_pattern");
    assert!(matches!(read(&bad), Err(Error::RuleViolation { .. })));
}

#[test]
fn phi3_refusals() {
    // head_count * key_length must be the embedding length.
    let mut m = phi();
    m.insert("phi3.attention.key_length".into(), TypedValue::U32(64));
    m.insert("phi3.attention.value_length".into(), TypedValue::U32(64));
    assert!(matches!(read(&m).unwrap_err(), Error::RuleViolation { .. }));
    // More rotated values than a head has, or an odd count, cannot be rotated in pairs.
    for n_rot in [130, 95] {
        let mut m = phi();
        m.insert("phi3.rope.dimension_count".into(), TypedValue::U32(n_rot));
        assert!(matches!(read(&m).unwrap_err(), Error::Malformed { .. }), "{n_rot}");
    }
}

#[test]
fn the_other_architectures_do_not_read_the_window() {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("qwen3".into()));
    for (key, value) in [
        ("embedding_length", 64),
        ("block_count", 2),
        ("context_length", 128),
        ("attention.head_count", 4),
        ("attention.sliding_window", 16),
    ] {
        m.insert(format!("qwen3.{key}"), TypedValue::U32(value));
    }
    m.insert("qwen3.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    let c = read(&m).unwrap();
    assert_eq!((c.n_swa, c.swa_layers.clone()), (0, vec![false, false]));
}

/// deepseek2: a lite file of 27 blocks needs no q_lora_rank; without the MLA keys the heads are key_length
/// (multi-head, rotated part n_rot); with them, one cached head of kv_lora_rank + d_rope; key_length_mla alone is
/// refused; the YaRN log multiplier is divided by 0.1; an expert_weights_scale of 0 is no scaling; the gating
/// defaults to softmax.
#[test]
fn deepseek2_reads_its_attention_and_experts() {
    let file = |keys: &[(&str, u32)], blocks: u32| {
        let mut m = Metadata::new();
        m.insert("general.architecture".into(), TypedValue::String("deepseek2".into()));
        m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(vec!["a".into(); 8])));
        for (key, value) in [
            ("embedding_length", 64),
            ("block_count", blocks),
            ("context_length", 128),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 4),
            ("feed_forward_length", 96),
            ("rope.dimension_count", 8),
            ("attention.kv_lora_rank", 32),
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 16),
            ("expert_shared_count", 2),
            ("leading_dense_block_count", 1),
        ]
        .iter()
        .chain(keys)
        {
            m.insert(format!("deepseek2.{key}"), TypedValue::U32(*value));
        }
        m.insert("deepseek2.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
        m.insert("deepseek2.rope.scaling.yarn_log_multiplier".into(), TypedValue::F32(0.0707));
        m.insert("deepseek2.expert_weights_scale".into(), TypedValue::F32(0.0));
        m
    };
    let c = read(&file(&[("attention.key_length", 24), ("attention.value_length", 16)], 27)).unwrap();
    let ml = c.mla.unwrap();
    assert_eq!((ml.d_k, ml.d_nope, ml.d_rope, ml.d_v, ml.q_lora_rank, ml.absorbed), (24, 16, 8, 16, 0, false));
    assert_eq!((c.n_head_kv, c.d, c.n_rot, c.n_ff_shexp, c.n_dense_lead), (4, 24, 8, 32, 1));
    assert_eq!((c.gating, c.moe_renormalise, c.moe_weights_scale), (MoeGating::Softmax, false, 1.0));
    assert!((c.rope_yarn_log_mul - 0.707).abs() < 1e-6);
    let mla = [
        ("attention.key_length", 40),
        ("attention.value_length", 32),
        ("attention.key_length_mla", 24),
        ("attention.value_length_mla", 16),
    ];
    let c = read(&file(&mla, 27)).unwrap();
    assert!(c.mla.unwrap().absorbed);
    assert_eq!((c.n_head_kv, c.d), (1, 40));
    // Not lite (28 blocks): q_lora_rank is required.
    let error = read(&file(&mla, 28)).unwrap_err().to_string();
    assert!(error.contains("model-hyperparameters") && error.contains("q_lora_rank"), "{error}");
    let error = read(&file(&[("attention.key_length_mla", 24)], 27)).unwrap_err().to_string();
    assert!(error.contains("model-hyperparameters"), "{error}");
}

/// gpt-oss: the window is required and its pattern defaults to 2 (even blocks), its RoPE base to the file's; the
/// routing is SOFTMAX_WEIGHT; a file without expert_feed_forward_length or sliding_window is refused.
#[test]
fn gpt_oss_reads_its_window_and_experts() {
    let file = |keys: &[(&str, u32)]| {
        let mut m = Metadata::new();
        m.insert("general.architecture".into(), TypedValue::String("gpt-oss".into()));
        m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(vec!["a".into(); 8])));
        for (key, value) in [
            ("embedding_length", 64),
            ("block_count", 4),
            ("context_length", 128),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("feed_forward_length", 96),
            ("expert_count", 8),
            ("expert_used_count", 2),
        ]
        .iter()
        .chain(keys)
        {
            m.insert(format!("gpt-oss.{key}"), TypedValue::U32(*value));
        }
        m.insert("gpt-oss.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-5));
        m.insert("gpt-oss.rope.freq_base".into(), TypedValue::F32(150000.0));
        m
    };
    let c = read(&file(&[("expert_feed_forward_length", 24), ("attention.sliding_window", 128)])).unwrap();
    assert_eq!((c.arch, c.n_swa, c.n_ff_exp, c.gating), (Architecture::GptOss, 128, 24, MoeGating::SoftmaxWeight));
    assert_eq!(c.swa_layers, vec![true, false, true, false]);
    assert_eq!(c.rope_freq_base_swa, 150000.0);
    for keys in [&[("attention.sliding_window", 128)][..], &[("expert_feed_forward_length", 24)]] {
        let error = read(&file(keys)).unwrap_err().to_string();
        assert!(error.contains("model-hyperparameters"), "{error}");
    }
}

/// qwen3moe: the expert width defaults to n_ff // n_expert_used (a stored 0 too), and a file without experts is
/// refused.
#[test]
fn qwen3moe_reads_its_experts() {
    let file = |keys: &[(&str, u32)]| {
        let mut m = Metadata::new();
        m.insert("general.architecture".into(), TypedValue::String("qwen3moe".into()));
        m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(vec!["a".into(); 8])));
        for (key, value) in [
            ("embedding_length", 64),
            ("block_count", 2),
            ("context_length", 128),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 32),
            ("attention.value_length", 32),
            ("feed_forward_length", 96),
        ]
        .iter()
        .chain(keys)
        {
            m.insert(format!("qwen3moe.{key}"), TypedValue::U32(*value));
        }
        m.insert("qwen3moe.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
        m
    };
    let c = read(&file(&[("expert_count", 8), ("expert_used_count", 2), ("expert_feed_forward_length", 24)])).unwrap();
    assert_eq!((c.arch, c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp), (Architecture::Qwen3Moe, 8, 2, 24, 0));
    // The query width (4 x 32) need not be the embedding length (64); the rotation is the whole head.
    assert_eq!((c.d, c.n_rot), (32, 32));
    for stored in [None, Some(0)] {
        let mut keys = vec![("expert_count", 8), ("expert_used_count", 2)];
        keys.extend(stored.map(|v| ("expert_feed_forward_length", v)));
        assert_eq!(read(&file(&keys)).unwrap().n_ff_exp, 48);
    }
    for keys in
        [&[("expert_used_count", 2)][..], &[("expert_count", 8)], &[("expert_count", 8), ("expert_used_count", 0)]]
    {
        let error = read(&file(keys)).unwrap_err().to_string();
        assert!(error.contains("model-hyperparameters"), "{error}");
    }
}

#[test]
fn qwen3vl_reads_its_sections_and_deepstack() {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("qwen3vl".into()));
    for (key, value) in [
        ("embedding_length", 256),
        ("block_count", 4),
        ("context_length", 4096),
        ("feed_forward_length", 512),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("n_deepstack_layers", 3),
    ] {
        m.insert(format!("qwen3vl.{key}"), TypedValue::U32(value));
    }
    m.insert("qwen3vl.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    // rope.dimension_sections is required.
    let error = ModelConfig::from_gguf_with_vocab(&m, Path::new("m.gguf"), Some(1000)).unwrap_err();
    assert!(matches!(error, Error::RuleViolation { rule, .. } if rule.id == "model-hyperparameters"), "{error}");
    m.insert("qwen3vl.rope.dimension_sections".into(), TypedValue::Array(ArrayValue::I32(vec![12, 10, 10, 0])));
    let c = ModelConfig::from_gguf_with_vocab(&m, Path::new("m.gguf"), Some(1000)).unwrap();
    assert_eq!((c.rope_sections, c.n_deepstack, c.input_width()), ([12, 10, 10, 0], 3, 4 * 256));
    assert!(c.multi_section_rope());
}

/// The keys of Inkling-2-Mini, with a vocabulary of `n_vocab` tokens.
fn inkling(n_vocab: usize) -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("inkling2_loop".into()));
    let ints = [
        ("embedding_length", 2304),
        ("block_count", 24),
        ("context_length", 1048576),
        ("feed_forward_length", 1152),
        ("attention.head_count", 24),
        ("attention.head_count_kv", 8),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("rope.dimension_count", 0),
        ("expert_count", 128),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 1152),
        ("vocab_size", 201024),
        ("vocab_size_unpadded", 200058),
        ("attention.sliding_window", 1024),
        ("shortconv.l_cache", 4),
        ("attn_res.block_size", 6),
        ("attention.relative_length", 16),
        ("attention.relative_extent", 1024),
        ("attention.log_scale_floor", 8192),
        ("loop.start", 6),
        ("loop.end", 18),
        ("loop.count", 3),
        ("loop.gate_rank", 64),
    ];
    for (key, value) in ints {
        m.insert(format!("inkling2_loop.{key}"), TypedValue::U32(value));
    }
    let floats = [
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("attention.qk_clip", 22.627_417),
        ("attention.relative_clip", 8.0),
        ("attention.log_scale_alpha", 0.1),
        ("expert_weights_scale", 8.0),
        ("activation.situ_beta", 4.0),
        ("activation.situ_linear_beta", 25.0),
        ("final_logit_softcapping", 30.0),
    ];
    for (key, value) in floats {
        m.insert(format!("inkling2_loop.{key}"), TypedValue::F32(value));
    }
    // The pattern is true for the checkpoint's local layers: every sixth layer attends to everything.
    let pattern = (0..24).map(|il| il % 6 != 5).collect();
    m.insert("inkling2_loop.attention.sliding_window_pattern".into(), TypedValue::Array(ArrayValue::Bool(pattern)));
    m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(vec![String::new(); n_vocab])));
    m
}

#[test]
fn inkling_reads_its_keys_and_lays_out_a_slot_per_layer_and_pass() {
    let c = ModelConfig::from_gguf(&inkling(200058), Path::new("x.gguf")).unwrap();
    let k = c.inkling.as_ref().unwrap();
    // block_count + (loop.count - 1) * (loop.end - loop.start) slots: 48 for Inkling-2-Mini.
    assert_eq!(k.slots(), 48);
    assert_eq!(c.kv_widths(), vec![1024; 48]);
    assert_eq!((k.slot(0, 7), k.slot(1, 6), k.slot(2, 17)), (7, 24, 47));
    assert_eq!((k.slot_layer(24), k.slot_layer(47), k.slot_layer(20)), (6, 17, 20));
    assert_eq!((c.gating, c.moe_weights_scale, c.final_logit_softcapping), (MoeGating::Sigmoid, 8.0, 30.0));
    assert!(c.swa_layers[4] && !c.swa_layers[5]);
    // K, V (1024 each), the attention output and the MoE output (2304 each), three inputs of each.
    assert_eq!(c.recurrent_sizes(), Some((3 * (2 * 1024 + 2 * 2304), 0)));
}

#[test]
fn inkling_refuses_what_llama_cpp_refuses() {
    let refused = |m: Metadata| match ModelConfig::from_gguf(&m, Path::new("x.gguf")) {
        Err(Error::RuleViolation { rule, .. }) => assert_eq!(rule.id, "model-hyperparameters"),
        other => panic!("{other:?}"),
    };
    // The tokenizer must have exactly vocab_size_unpadded tokens.
    refused(inkling(201024));
    // The loop's ends must be multiples of attn_res.block_size.
    let mut m = inkling(200058);
    m.insert("inkling2_loop.loop.end".into(), TypedValue::U32(17));
    refused(m);
    // A fixed loop runs at least twice.
    let mut m = inkling(200058);
    m.insert("inkling2_loop.loop.count".into(), TypedValue::U32(1));
    refused(m);
    // shortconv.l_cache must be 2 to 64.
    let mut m = inkling(200058);
    m.insert("inkling2_loop.shortconv.l_cache".into(), TypedValue::U32(1));
    refused(m);
}

/// A Gemma 4 assistant's view (`model::assistant`): every block shares, so none stores K and V; a gemma4 file
/// that says the same is still refused.

#[test]
fn an_assistant_stores_no_k_and_v_and_reads_its_targets() {
    let mut m = gemma4();
    m.insert("gemma4.block_count".into(), TypedValue::U32(4));
    m.insert("gemma4.attention.shared_kv_layers".into(), TypedValue::U32(4));
    m.insert("gemma4.embedding_length_per_layer_input".into(), TypedValue::U32(0));
    m.insert("gemma4.feed_forward_length".into(), TypedValue::U32(2048));
    let pattern = vec![true, true, true, false];
    m.insert("gemma4.attention.sliding_window_pattern".into(), TypedValue::Array(ArrayValue::Bool(pattern)));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
    m.insert(super::ASSISTANT_KEY.into(), TypedValue::Bool(true));
    let mut c = read(&m).unwrap();
    assert_eq!((c.n_layer, c.n_layer_kv, c.reads_only()), (4, 0, false));
    // Paired with E2B: the window blocks read its block 13, the full one its block 14, with their sizes.
    let target = read(&gemma4()).unwrap();
    let foreign = super::ForeignKv { window: (13, target.layers[13]), full: (14, target.layers[14]) };
    c.foreign_kv = Some(foreign);
    assert!(c.reads_only());
    assert_eq!((c.kv_layer(0), c.kv_layer(3)), (13, 14));
    assert_eq!((c.kv_source_shape(0).d, c.kv_source_shape(3).d), (256, 512));
}

/// A file's YaRN keys reach the RoPE parameters (they are read for every architecture); without them the
/// parameters are the defaults in `yarn_defaults`. The attention factor a file gives counts only while YaRN is off.
#[test]
fn the_files_yarn_keys_reach_the_rope_parameters() {
    let plain = read(&gemma()).unwrap().rope_params();
    assert_eq!((plain.ext_factor, plain.attn_factor, plain.beta_fast, plain.beta_slow), (0.0, 1.0, 32.0, 1.0));

    let mut m = gemma();
    m.insert("gemma3.rope.scaling.type".into(), TypedValue::String("yarn".into()));
    m.insert("gemma3.rope.scaling.factor".into(), TypedValue::F32(4.0));
    m.insert("gemma3.rope.scaling.yarn_beta_fast".into(), TypedValue::F32(16.0));
    m.insert("gemma3.rope.scaling.yarn_beta_slow".into(), TypedValue::F32(2.0));
    m.insert("gemma3.rope.scaling.yarn_ext_factor".into(), TypedValue::F32(0.5));
    m.insert("gemma3.rope.scaling.yarn_attn_factor".into(), TypedValue::F32(3.0));
    let p = read(&m).unwrap().rope_params();
    assert_eq!((p.ext_factor, p.beta_fast, p.beta_slow), (0.5, 16.0, 2.0));
    // YaRN on: the factor comes from the scaling factor (mscale(4) / (1 + 0.1 ln 4) = 1), not from the file.
    assert!((p.attn_factor - 1.0).abs() < 1e-6, "{}", p.attn_factor);

    // YaRN turned off by the file's ext factor: its attention factor is used.
    m.insert("gemma3.rope.scaling.yarn_ext_factor".into(), TypedValue::F32(0.0));
    assert_eq!(read(&m).unwrap().rope_params().attn_factor, 3.0);
}

fn hostile_bases() -> Vec<(&'static str, Metadata)> {
    let mut bases = vec![
        ("gemma3", gemma()),
        ("phi3", phi()),
        ("qwen35", qwen35()),
        ("gemma4", gemma4()),
        ("lfm2", lfm2()),
        ("inkling2_loop", inkling(100)),
    ];
    let rename = |m: &Metadata, from: &str, to: &str| {
        let mut out = Metadata::new();
        for (k, v) in m.iter() {
            out.insert(k.replacen(&format!("{from}."), &format!("{to}."), 1), v.clone());
        }
        out.insert("general.architecture".into(), TypedValue::String(to.into()));
        out
    };
    // MoE / ssm relatives of qwen35.
    for arch in ["qwen35moe", "qwen3next", "qwen4exp"] {
        let mut m = rename(&qwen35(), "qwen35", arch);
        for (k, v) in [("expert_count", 8), ("expert_used_count", 2), ("expert_feed_forward_length", 64)] {
            m.insert(format!("{arch}.{k}"), TypedValue::U32(v));
        }
        if arch == "qwen4exp" {
            for (k, v) in [
                ("hyper_connection.count", 4),
                ("hyper_connection.low_rank", 4),
                ("attention.indexer.head_count", 2),
                ("attention.indexer.key_length", 16),
                ("attention.indexer.top_k", 8),
            ] {
                m.insert(format!("{arch}.{k}"), TypedValue::U32(v));
            }
        }
        bases.push((arch, m));
    }
    let mut lfm2moe = rename(&lfm2(), "lfm2", "lfm2moe");
    for (k, v) in [
        ("expert_count", 32),
        ("expert_used_count", 4),
        ("expert_feed_forward_length", 1792),
        ("leading_dense_block_count", 2),
        ("expert_gating_func", 2),
    ] {
        lfm2moe.insert(format!("lfm2moe.{k}"), TypedValue::U32(v));
    }
    bases.push(("lfm2moe", lfm2moe));
    let simple = |arch: &str, extra: &[(&str, u32)]| {
        let mut m = Metadata::new();
        m.insert("general.architecture".into(), TypedValue::String(arch.into()));
        for (key, value) in [
            ("embedding_length", 64),
            ("block_count", 4),
            ("context_length", 128),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("feed_forward_length", 96),
        ]
        .iter()
        .chain(extra)
        {
            m.insert(format!("{arch}.{key}"), TypedValue::U32(*value));
        }
        m.insert(format!("{arch}.attention.layer_norm_rms_epsilon"), TypedValue::F32(1e-6));
        m
    };
    for arch in ["llama", "qwen2", "qwen3", "granite", "smollm3", "k2-horizon", "hunyuan-dense", "lfm3", "mellum"] {
        bases.push((arch, simple(arch, &[("attention.sliding_window", 16)])));
    }
    bases.push((
        "qwen3moe",
        simple("qwen3moe", &[("expert_count", 8), ("expert_used_count", 2), ("expert_feed_forward_length", 24)]),
    ));
    bases.push((
        "gpt-oss",
        simple(
            "gpt-oss",
            &[
                ("expert_count", 8),
                ("expert_used_count", 2),
                ("expert_feed_forward_length", 24),
                ("attention.sliding_window", 16),
            ],
        ),
    ));
    let mut ds2 = simple(
        "deepseek2",
        &[
            ("rope.dimension_count", 8),
            ("attention.kv_lora_rank", 32),
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 16),
            ("expert_shared_count", 2),
            ("leading_dense_block_count", 1),
            ("attention.key_length", 24),
            ("attention.value_length", 16),
            ("attention.head_count_kv", 4),
        ],
    );
    ds2.insert("deepseek2.rope.scaling.yarn_log_multiplier".into(), TypedValue::F32(0.0707));
    bases.push(("deepseek2", ds2));
    let mut vl = simple("qwen3vl", &[("n_deepstack_layers", 3)]);
    vl.insert("qwen3vl.rope.dimension_sections".into(), TypedValue::Array(ArrayValue::I32(vec![2, 3, 3, 0])));
    bases.push(("qwen3vl", vl));
    bases
}

fn hostile_keys() -> Vec<&'static str> {
    "activation.situ_beta activation.situ_linear_beta attention.compress_ratios attention.compress_rope_freq_base \
     attention.group_norm_groups attention.head_count attention.head_count_kv attention.indexer.candidate_block_size \
     attention.indexer.candidate_source_layer attention.indexer.candidate_top_k_blocks attention.indexer.head_count \
     attention.indexer.key_length attention.indexer.kpool attention.indexer.kpool_select_tail \
     attention.indexer.source_layers attention.indexer.top_k attention.indexer.types attention.key_length \
     attention.key_length_mla attention.key_length_swa attention.kv_lora_rank attention.kv_source_layers \
     attention.layer_norm_epsilon attention.layer_norm_rms_epsilon attention.log_scale_alpha attention.log_scale_floor \
     attention.output_group_count attention.output_lora_rank attention.q_lora_rank attention.qk_clip \
     attention.recurrent_layers attention.relative_clip attention.relative_extent attention.relative_length \
     attention.rope_pattern attention.scale attention.shared_kv_layers attention.sliding_window \
     attention.sliding_window_pattern attention.temperature_scale attention.value_expert_count attention.value_length \
     attention.value_length_mla attention.value_length_swa attn_res.block_size block_count context_length \
     embedding_length embedding_length_per_layer_input embedding_scale engram.pad_token_id engram.token_map \
     expert_count expert_feed_forward_length expert_gating_func expert_group_count expert_group_used_count \
     expert_shared_count expert_shared_feed_forward_length expert_used_count expert_weights_norm expert_weights_scale \
     feed_forward_length final_logit_softcapping full_attention_interval hash_layer_count hyper_connection.count \
     hyper_connection.epsilon hyper_connection.low_rank hyper_connection.sinkhorn_iterations kda.gate_lower_bound \
     kda.head_dim kda.safe_gate leading_dense_block_count logit_scale loop.count loop.end loop.gate_rank loop.start \
     loop.varying n_deepstack_layers nextn_predict_layers ple.conv_kernel ple.eos_token_id ple.image_token_id ple.head_offsets \
     ple.head_vocab_sizes ple.heads_per_ngram ple.layer_multipliers ple.layers ple.ngram_size pooling_type \
     residual_scale rope.dimension_count rope.dimension_count_swa rope.freq_base rope.freq_base_swa rope.scale_linear \
     rope.scaling.alpha rope.scaling.attn_factor rope.scaling.factor rope.scaling.original_context_length \
     rope.scaling.type rope.scaling.yarn_attn_factor rope.scaling.yarn_beta_fast rope.scaling.yarn_beta_slow \
     rope.scaling.yarn_ext_factor rope.scaling.yarn_log_multiplier shortconv.l_cache ssm.conv_kernel ssm.group_count \
     ssm.inner_size ssm.state_size ssm.time_step_rank vocab_size vocab_size_unpadded rope.dimension_sections \
     swiglu_clamp_exp swiglu_clamp_shexp"
        .split_whitespace()
        .collect()
}

fn hostile_values(n_layer_all: usize) -> Vec<(String, TypedValue)> {
    let n = n_layer_all.max(1);
    vec![
        ("u32 0".into(), TypedValue::U32(0)),
        ("u32 1".into(), TypedValue::U32(1)),
        ("u32 3".into(), TypedValue::U32(3)),
        ("u32 max".into(), TypedValue::U32(u32::MAX)),
        ("u64 max".into(), TypedValue::U64(u64::MAX)),
        ("u64 2^62".into(), TypedValue::U64(1 << 62)),
        ("u64 2^32+1".into(), TypedValue::U64((1 << 32) + 1)),
        ("i32 -1".into(), TypedValue::I32(-1)),
        ("f32 nan".into(), TypedValue::F32(f32::NAN)),
        ("f32 inf".into(), TypedValue::F32(f32::INFINITY)),
        ("f32 -1".into(), TypedValue::F32(-1.0)),
        ("f32 0".into(), TypedValue::F32(0.0)),
        ("bool true".into(), TypedValue::Bool(true)),
        ("string".into(), TypedValue::String("x".into())),
        ("[] u32".into(), TypedValue::Array(ArrayValue::U32(vec![]))),
        ("[n] u32 max".into(), TypedValue::Array(ArrayValue::U32(vec![u32::MAX; n]))),
        ("[n] u64 max".into(), TypedValue::Array(ArrayValue::U64(vec![u64::MAX; n]))),
        ("[n] u32 0".into(), TypedValue::Array(ArrayValue::U32(vec![0; n]))),
        ("[n+1] u32 1".into(), TypedValue::Array(ArrayValue::U32(vec![1; n + 1]))),
        ("[n] i32 -1".into(), TypedValue::Array(ArrayValue::I32(vec![-1; n]))),
        ("[n] bool".into(), TypedValue::Array(ArrayValue::Bool(vec![true; n]))),
        ("[1] bool".into(), TypedValue::Array(ArrayValue::Bool(vec![true]))),
        ("[n] f32 nan".into(), TypedValue::Array(ArrayValue::F32(vec![f32::NAN; n]))),
        ("[4] u64 max".into(), TypedValue::Array(ArrayValue::U64(vec![u64::MAX; 4]))),
    ]
}

/// Metadata from a stranger: every key the hyperparameter reader looks at, on each architecture's fixture, set in
/// turn to extreme values (0, 2^32 - 1, 2^64 - 1, negative, NaN, the wrong type, arrays of the wrong length). Each is
/// read or refused; none panics (a debug build checks every sum and product) and none takes long.
#[test]
fn hostile_metadata_is_read_or_refused() {
    let mut panics = Vec::new();
    let mut slow = Vec::new();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    for (arch, base) in hostile_bases() {
        let n_layer_all = base.get(&format!("{arch}.block_count")).and_then(TypedValue::as_u64).unwrap_or(4) as usize;
        for key in hostile_keys() {
            for (label, value) in hostile_values(n_layer_all) {
                let mut m = base.clone();
                m.insert(format!("{arch}.{key}"), value);
                let started = std::time::Instant::now();
                let read = std::panic::catch_unwind(|| read(&m).map(|_| ()));
                if started.elapsed() > std::time::Duration::from_millis(200) {
                    slow.push(format!("{arch} {key} = {label}: {:?}", started.elapsed()));
                }
                if let Err(p) = read {
                    let message = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_default();
                    panics.push(format!("{arch} {key} = {label}: {message}"));
                }
            }
        }
    }
    std::panic::set_hook(hook);
    assert!(panics.is_empty() && slow.is_empty(), "panics:\n{}\nslow:\n{}", panics.join("\n"), slow.join("\n"));
}

/// The keys of a small nemotron_h_moe model as the converter writes them (Nemotron 3.5 Lightning's layout, smaller):
/// 6 blocks, Mamba-2 / experts / Mamba-2 / attention / experts / MTP-style trailing block, heads of 32 rows of a state of
/// 16, 4 groups, `rope.dimension_count` other than the head size (no block rotates).
fn nemotron() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("nemotron_h_moe".into()));
    for (key, value) in [
        ("embedding_length", 128),
        ("block_count", 6),
        ("nextn_predict_layers", 1),
        ("context_length", 1_048_576),
        ("attention.head_count", 4),
        ("attention.key_length", 32),
        ("attention.value_length", 32),
        ("rope.dimension_count", 20),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 16),
        ("ssm.group_count", 4),
        ("ssm.time_step_rank", 8),
        ("ssm.inner_size", 256),
        ("expert_count", 8),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 64),
        ("expert_shared_feed_forward_length", 96),
    ] {
        m.insert(format!("nemotron_h_moe.{key}"), TypedValue::U32(value));
    }
    m.insert(
        "nemotron_h_moe.attention.head_count_kv".into(),
        TypedValue::Array(ArrayValue::U32(vec![0, 0, 0, 2, 0, 2])),
    );
    m.insert("nemotron_h_moe.feed_forward_length".into(), TypedValue::Array(ArrayValue::U32(vec![0, 64, 0, 0, 64, 0])));
    m.insert("nemotron_h_moe.attention.layer_norm_epsilon".into(), TypedValue::F32(1e-5));
    m.insert("nemotron_h_moe.expert_weights_norm".into(), TypedValue::Bool(true));
    m.insert("nemotron_h_moe.expert_weights_scale".into(), TypedValue::F32(2.5));
    m
}

#[test]
fn nemotron_blocks_sizes_and_refusals() {
    let c = read(&nemotron()).unwrap();
    // The trailing MTP block is not a language block; the kinds come from the two per-layer arrays.
    assert_eq!((c.arch, c.n_layer), (Architecture::NemotronHMoe, 5));
    let nm = c.nemotron.as_ref().unwrap();
    use NemotronBlock::{Attention, FeedForward, Mamba};
    assert_eq!(nm.blocks, [Mamba, FeedForward, Mamba, Attention, FeedForward]);
    assert_eq!((nm.conv_channels(), nm.head_size()), (256 + 2 * 4 * 16, 32));
    let recurrent: Vec<usize> = (0..5).filter(|&il| c.is_recurrent(il)).collect();
    assert_eq!(recurrent, [0, 2]);
    // Only the attention block keeps K and V; nothing rotates.
    assert_eq!(c.kv_widths(), [0, 0, 0, 64, 0]);
    assert!(c.layers.iter().all(|l| l.n_rot == 0));
    // The state per Mamba-2 block: the convolution's last 3 inputs, and a head size by state size per head.
    assert_eq!(c.recurrent_sizes(), Some((3 * 384, 256 * 16)));
    // The rms epsilon defaults to layer_norm_epsilon; sigmoid gating with the scale and renormalisation read.
    assert_eq!((c.eps, c.gating, c.moe_renormalise, c.moe_weights_scale), (1e-5, MoeGating::Sigmoid, true, 2.5));
    assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp), (8, 2, 64, 96));
    // Refused: a missing Mamba-2 size, heads that do not divide into the groups, latent expert inputs.
    let mut m = nemotron();
    m.remove("nemotron_h_moe.ssm.state_size");
    assert!(matches!(read(&m), Err(Error::Malformed { .. })));
    let mut m = nemotron();
    m.insert("nemotron_h_moe.ssm.group_count".into(), TypedValue::U32(3));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
    let mut m = nemotron();
    m.insert("nemotron_h_moe.moe_latent_size".into(), TypedValue::U32(32));
    assert!(matches!(read(&m), Err(Error::Unsupported { .. })));
    let mut m = nemotron();
    m.remove("nemotron_h_moe.attention.layer_norm_epsilon");
    assert!(matches!(read(&m), Err(Error::Malformed { .. })));
}

/// The keys of a small nemochonk model as the converter writes them, with NemoChonk Nano's kinds of blocks: recurrent and
/// dense, recurrent alone, attention and experts, recurrent and experts, and the MTP block.
fn nemochonk() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("nemochonk".into()));
    for (key, value) in [
        ("embedding_length", 256),
        ("block_count", 5),
        ("nextn_predict_layers", 1),
        ("context_length", 1_048_576),
        ("attention.head_count", 4),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 32),
        ("attention.indexer.top_k", 2048),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 2),
        ("ssm.inner_size", 128),
        ("expert_count", 8),
        ("expert_used_count", 3),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", 64),
        ("hyper_connection.count", 3),
    ] {
        m.insert(format!("nemochonk.{key}"), TypedValue::U32(value));
    }
    for (key, values) in [
        ("attention.head_count_kv", vec![0, 0, 1, 0, 1]),
        ("feed_forward_length", vec![512, 0, 0, 0, 0]),
        ("expert_feed_forward_length", vec![0, 0, 128, 128, 128]),
    ] {
        m.insert(format!("nemochonk.{key}"), TypedValue::Array(ArrayValue::U32(values)));
    }
    m.insert("nemochonk.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-5));
    m.insert("nemochonk.attention.layer_norm_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("nemochonk.expert_weights_norm".into(), TypedValue::Bool(true));
    m.insert("nemochonk.expert_weights_scale".into(), TypedValue::F32(3.16));
    m.insert("nemochonk.router_bias_space".into(), TypedValue::String("score".into()));
    m
}

#[test]
fn nemochonk_blocks_sizes_and_refusals() {
    let c = read(&nemochonk()).unwrap();
    // The trailing MTP block is not a language block.
    assert_eq!((c.arch, c.n_layer), (Architecture::Nemochonk, 4));
    let ck = c.nemochonk.as_ref().unwrap();
    assert_eq!(ck.ffn, [ChonkFfn::Dense, ChonkFfn::None, ChonkFfn::Experts, ChonkFfn::Experts]);
    assert_eq!((0..4).filter(|&il| c.is_recurrent(il)).collect::<Vec<_>>(), [0, 1, 3]);
    assert_eq!(c.kv_widths(), [0, 0, 64, 0]);
    // The convolution's last 3 inputs of Q (2 heads of 128), three K and three V (of 64), and a 128 by 64 state a head.
    assert_eq!(ck.conv_channels(), 2 * (128 + 3 * (128 + 64)));
    assert_eq!(c.recurrent_sizes(), Some((3 * 1408, 2 * 128 * 64)));
    // The experts work in the latent width, the shared expert is as wide as one of them.
    assert_eq!((c.expert_embd(), c.n_embd, c.n_ff_exp, c.n_ff_shexp), (64, 256, 128, 128));
    assert_eq!((c.gating, c.moe_renormalise, c.moe_weights_scale), (MoeGating::Sigmoid, true, 3.16));
    assert_eq!((ck.bias_on_logits, ck.decay_min, ck.idx_top_k), (false, 0.0, 2048));
    // Refused: a missing size, another number of streams, an unknown space of the router's bias, two key heads.
    let mut m = nemochonk();
    m.remove("nemochonk.moe_latent_size");
    assert!(matches!(read(&m), Err(Error::Malformed { .. })));
    let mut m = nemochonk();
    m.insert("nemochonk.hyper_connection.count".into(), TypedValue::U32(4));
    assert!(matches!(read(&m), Err(Error::Unsupported { .. })));
    let mut m = nemochonk();
    m.insert("nemochonk.router_bias_space".into(), TypedValue::String("other".into()));
    assert!(matches!(read(&m), Err(Error::Unsupported { .. })));
    let mut m = nemochonk();
    m.insert("nemochonk.attention.head_count_kv".into(), TypedValue::Array(ArrayValue::U32(vec![0, 0, 2, 0, 1])));
    assert!(matches!(read(&m), Err(Error::RuleViolation { .. })));
}

/// The keys of a small muse-glimmer model: 8 blocks, a window of 64 without a pattern key (every fourth block attends
/// to everything), a logit multiplier and a final soft cap.
fn muse() -> Metadata {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("muse-glimmer".into()));
    for (key, value) in [
        ("embedding_length", 128),
        ("block_count", 8),
        ("context_length", 131_072),
        ("feed_forward_length", 256),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 32),
        ("attention.value_length", 32),
        ("attention.sliding_window", 64),
    ] {
        m.insert(format!("muse-glimmer.{key}"), TypedValue::U32(value));
    }
    m.insert("muse-glimmer.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("muse-glimmer.rope.freq_base".into(), TypedValue::F32(10_000.0));
    m.insert("muse-glimmer.logit_scale".into(), TypedValue::F32(0.25));
    m.insert("muse-glimmer.final_logit_softcapping".into(), TypedValue::F32(30.0));
    m
}

#[test]
fn muse_glimmer_windows_rotation_and_logits() {
    let c = read(&muse()).unwrap();
    assert_eq!(
        (c.arch, c.n_swa, c.logit_multiplier, c.final_logit_softcapping),
        (Architecture::MuseGlimmer, 64, 0.25, 30.0)
    );
    // Every fourth block attends to everything, without positions; the window blocks rotate.
    let full: Vec<usize> = (0..8).filter(|&il| !c.swa_layers[il]).collect();
    assert_eq!(full, [3, 7]);
    assert_eq!(c.rope_layers, c.swa_layers);
    // The norms after each sublayer have their own epsilon; the token embeddings are normed.
    let traits = c.arch.traits();
    assert_eq!((traits.post_norm_eps, traits.embd_norm), (Some(1e-8), true));
    // The window and the logit multiplier are required.
    let mut m = muse();
    m.remove("muse-glimmer.attention.sliding_window");
    assert!(read(&m).is_err());
    let mut m = muse();
    m.remove("muse-glimmer.logit_scale");
    assert!(matches!(read(&m), Err(Error::Malformed { .. })));
}
