use serde_json::json;

use super::*;

fn dict(config: Value) -> (Map<String, Value>, Converter) {
    let (dict, converter, warnings) = config_dict(&config, Path::new("config.json")).unwrap();
    assert_eq!(warnings.len(), 1, "the missing transformers is one warning");
    assert!(super::is_defaults_note(&warnings[0]), "which a session shows as a note");
    (dict, converter)
}

fn metadata(config: Value) -> Metadata {
    let (dict, converter) = dict(config);
    gguf_metadata(&dict, &converter, Path::new("config.json")).unwrap()
}

fn u32_of(metadata: &Metadata, key: &str) -> Option<u64> {
    metadata.get(key).and_then(TypedValue::as_u64)
}

/// LFM2.5-350M's config.json, cut to what the converter reads.
fn lfm2() -> Value {
    json!({
        "architectures": ["Lfm2ForCausalLM"], "model_type": "lfm2", "block_auto_adjust_ff_dim": true,
        "block_ff_dim": 6656, "block_ffn_dim_multiplier": 1.0, "block_multiple_of": 256, "conv_L_cache": 3,
        "hidden_size": 1024, "intermediate_size": 6656, "max_position_embeddings": 128000, "norm_eps": 1e-05,
        "num_attention_heads": 16, "num_hidden_layers": 4, "num_key_value_heads": 8, "vocab_size": 65536,
        "layer_types": ["conv", "conv", "full_attention", "conv"],
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"}
    })
}

#[test]
fn lfm2_keys_follow_the_class() {
    let m = metadata(lfm2());
    // LFM2.5-350M's 6656: two thirds is 4437, rounded up to a multiple of 256 is 4608.
    assert_eq!(u32_of(&m, "lfm2.feed_forward_length"), Some(4608));
    assert_eq!((u32_of(&m, "lfm2.shortconv.l_cache"), u32_of(&m, "lfm2.vocab_size")), (Some(3), Some(65536)));
    assert_eq!(
        m.get("lfm2.attention.head_count_kv"),
        Some(&TypedValue::Array(crate::canonical::ArrayValue::I32(vec![0, 0, 8, 0])))
    );
    assert_eq!(m.get("lfm2.attention.layer_norm_rms_epsilon"), Some(&TypedValue::F32(1e-5)));
    // Without layer_types, full_attn_idxs names the attention blocks, every block by default.
    let mut config = lfm2();
    config.as_object_mut().unwrap().remove("layer_types");
    config["full_attn_idxs"] = json!([1, 3]);
    let m = metadata(config.clone());
    assert_eq!(
        m.get("lfm2.attention.head_count_kv"),
        Some(&TypedValue::Array(crate::canonical::ArrayValue::I32(vec![0, 8, 0, 8])))
    );
    config.as_object_mut().unwrap().remove("full_attn_idxs");
    let m = metadata(config);
    assert_eq!(
        m.get("lfm2.attention.head_count_kv"),
        Some(&TypedValue::Array(crate::canonical::ArrayValue::I32(vec![8; 4])))
    );
}

/// Qwen3.5-0.8B's composite config, cut to what the converter reads and to 4 layers.
fn qwen35() -> Value {
    json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "tie_word_embeddings": true,
        "text_config": {
            "full_attention_interval": 4, "head_dim": 256, "hidden_size": 1024, "intermediate_size": 3584,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
            "linear_num_value_heads": 16, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
            "model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1, "num_attention_heads": 8,
            "num_hidden_layers": 4, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "vocab_size": 248320,
            "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "default",
                                "rope_theta": 10000000, "partial_rotary_factor": 0.25}
        },
        "vision_config": {"depth": 12, "hidden_size": 768}
    })
}

#[test]
fn the_v_head_permutation_tiles_the_value_heads() {
    // Two key heads of two value heads each: grouped order k0v0 k0v1 k1v0 k1v1 becomes tiled k0v0 k1v0 k0v1 k1v1.
    assert_eq!(v_head_perm(2, 2, 1), [0, 2, 1, 3]);
    assert_eq!(v_head_perm(2, 2, 2), [0, 1, 4, 5, 2, 3, 6, 7]);
}

/// Nemotron-H's blocks given as a letter each (Cascade 3) or as a list: as many as there are, not the four of the class's default list.
#[test]
fn nemotron_h_counts_the_blocks_of_either_form() {
    use crate::canonical::ArrayValue;
    let config = |blocks: (&str, Value)| {
        let mut c = json!({
            "architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", "hidden_size": 2688, "head_dim": 128, "intermediate_size": 1856,
            "num_attention_heads": 32, "num_key_value_heads": 2, "num_hidden_layers": 6, "vocab_size": 131072, "max_position_embeddings": 4096,
            "conv_kernel": 4, "ssm_state_size": 128, "mamba_num_heads": 64, "mamba_head_dim": 64, "n_groups": 8, "chunk_size": 128, "expand": 2,
            "moe_intermediate_size": 1856, "moe_shared_expert_intermediate_size": 3712, "n_routed_experts": 128, "n_shared_experts": 1,
            "num_experts_per_tok": 6, "n_group": 1, "topk_group": 1, "norm_topk_prob": true, "routed_scaling_factor": 2.5,
            "layer_norm_epsilon": 1e-5, "norm_eps": 1e-5, "rope_theta": 10000
        });
        c[blocks.0] = blocks.1;
        metadata(c)
    };
    let list = json!(["mamba", "moe", "mamba", "moe", "mamba", "attention"]);
    for m in [config(("hybrid_override_pattern", json!("MEMEM*"))), config(("layers_block_type", list))] {
        assert_eq!(u32_of(&m, "nemotron_h_moe.block_count"), Some(6));
        let kv = ArrayValue::I32(vec![0, 0, 0, 0, 0, 2]);
        assert_eq!(m.get("nemotron_h_moe.attention.head_count_kv"), Some(&TypedValue::Array(kv)));
    }
}

#[test]
fn qwen35_composite_config_and_keys() {
    use crate::canonical::ArrayValue;
    let m = metadata(qwen35());
    // The text config is merged over the top level; the MTP block counts in block_count.
    assert_eq!((u32_of(&m, "qwen35.block_count"), u32_of(&m, "qwen35.nextn_predict_layers")), (Some(5), Some(1)));
    assert_eq!(u32_of(&m, "qwen35.embedding_length"), Some(1024));
    assert_eq!(
        m.get("qwen35.attention.recurrent_layers"),
        Some(&TypedValue::Array(ArrayValue::Bool(vec![true, true, true, false, false])))
    );
    assert_eq!(
        (u32_of(&m, "qwen35.rope.dimension_count"), u32_of(&m, "qwen35.ssm.inner_size")),
        (Some(64), Some(2048))
    );
    assert_eq!(m.get("qwen35.rope.dimension_sections"), Some(&TypedValue::Array(ArrayValue::I32(vec![11, 11, 10, 0]))));
    // Without layer_types, every fourth block is full attention.
    let mut config = qwen35();
    config["text_config"].as_object_mut().unwrap().remove("layer_types");
    let m = metadata(config);
    assert_eq!(
        m.get("qwen35.attention.recurrent_layers"),
        Some(&TypedValue::Array(ArrayValue::Bool(vec![true, true, true, false, false])))
    );
}

#[test]
fn qwen35moe_keys_are_qwen35_s_under_its_prefix() {
    let mut config = qwen35();
    config["architectures"] = json!(["Qwen3_5MoeForConditionalGeneration"]);
    config["model_type"] = json!("qwen3_5_moe");
    let text = config["text_config"].as_object_mut().unwrap();
    text.insert("model_type".into(), json!("qwen3_5_moe_text"));
    text.remove("intermediate_size");
    for (key, value) in [("num_experts", 256), ("num_experts_per_tok", 8), ("moe_intermediate_size", 512)] {
        text.insert(key.into(), json!(value));
    }
    text.insert("shared_expert_intermediate_size".into(), json!(512));
    let m = metadata(config);
    assert_eq!(m.get("general.architecture"), Some(&TypedValue::String("qwen35moe".into())));
    assert_eq!(u32_of(&m, "qwen35moe.block_count"), Some(5));
    assert_eq!((u32_of(&m, "qwen35moe.expert_count"), u32_of(&m, "qwen35moe.expert_used_count")), (Some(256), Some(8)));
    assert_eq!(
        (u32_of(&m, "qwen35moe.expert_feed_forward_length"), u32_of(&m, "qwen35moe.expert_shared_feed_forward_length")),
        (Some(512), Some(512))
    );
    // feed_forward_length is written only when the config has intermediate_size.
    assert_eq!(u32_of(&m, "qwen35moe.feed_forward_length"), None);
    assert!(m.iter().all(|(key, _)| !key.starts_with("qwen35.")));
}

#[test]
fn lfm2moe_keys_follow_the_class() {
    use crate::canonical::ArrayValue;
    let config = json!({
        "architectures": ["Lfm2MoeForCausalLM"], "model_type": "lfm2_moe", "conv_L_cache": 3,
        "hidden_size": 2048, "intermediate_size": 7168, "max_position_embeddings": 128000,
        "layer_types": ["conv", "full_attention", "conv"], "moe_intermediate_size": 1792, "norm_eps": 1e-05,
        "num_attention_heads": 32, "num_dense_layers": 2, "num_experts": 32, "num_experts_per_tok": 4,
        "num_hidden_layers": 3, "num_key_value_heads": 8, "vocab_size": 128000,
        "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}, "tie_embedding": false
    });
    let (d, _) = dict(config.clone());
    // lfm2_moe takes tie_embedding as tie_word_embeddings.
    assert_eq!(d.get("tie_word_embeddings"), Some(&json!(false)));
    let m = metadata(config);
    assert_eq!(m.get("lfm2moe.attention.head_count_kv"), Some(&TypedValue::Array(ArrayValue::I32(vec![0, 8, 0]))));
    assert_eq!(u32_of(&m, "lfm2moe.feed_forward_length"), Some(7168));
    assert_eq!(m.get("lfm2moe.attention.layer_norm_rms_epsilon"), Some(&TypedValue::F32(1e-5)));
    for (key, value) in [
        ("expert_feed_forward_length", 1792),
        ("leading_dense_block_count", 2),
        ("expert_gating_func", 2),
        ("vocab_size", 128000),
        ("shortconv.l_cache", 3),
        ("expert_count", 32),
        ("expert_used_count", 4),
    ] {
        assert_eq!(u32_of(&m, &format!("lfm2moe.{key}")), Some(value), "{key}");
    }
}

/// XHToken/Spark-X2.5-1.7B's config, cut to 4 layers.
fn spark() -> Value {
    json!({
        "architectures": ["Spark2_5ForCausalLM"], "model_type": "spark2_5", "auto_map": {"AutoConfig": "x.Y"},
        "gate_attn_act_mode": "sigmoid", "head_dim": 256, "headwise_attn_output_gate": true, "hidden_act": "gelu",
        "hidden_size": 2048, "intermediate_size": 6656,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "max_position_embeddings": 1048576, "num_attention_heads": 8, "num_hidden_layers": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "sliding_window": 512, "vocab_size": 131072,
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 5000000},
                            "sliding_attention": {"partial_rotary_factor": 1.0, "rope_theta": 10000}}
    })
}

#[test]
fn an_unregistered_model_type_reads_config_json_unchanged() {
    use crate::canonical::ArrayValue;
    // transformers cannot load a model_type it does not register, so the converter reads config.json itself,
    // with no defaults and no warning.
    let (d, converter, warnings) = config_dict(&spark(), Path::new("config.json")).unwrap();
    assert!(warnings.is_empty());
    assert_eq!(Value::Object(d.clone()), spark());
    assert_eq!(converter.arch, Architecture::Spark2_5);
    let m = gguf_metadata(&d, &converter, Path::new("config.json")).unwrap();
    assert_eq!(
        (u32_of(&m, "spark2_5.rope.dimension_count"), u32_of(&m, "spark2_5.rope.dimension_count_swa")),
        (Some(64), Some(256))
    );
    assert_eq!(m.get("spark2_5.rope.freq_base"), Some(&TypedValue::F32(5_000_000.0)));
    assert_eq!(m.get("spark2_5.rope.freq_base_swa"), Some(&TypedValue::F32(10_000.0)));
    assert_eq!(
        m.get("spark2_5.attention.sliding_window_pattern"),
        Some(&TypedValue::Array(ArrayValue::Bool(vec![true, true, true, false])))
    );
    assert_eq!(
        (u32_of(&m, "spark2_5.attention.sliding_window"), u32_of(&m, "spark2_5.vocab_size")),
        (Some(512), Some(131072))
    );
    // The converter's checks.
    for (key, value) in [
        ("hidden_act", json!("silu")),
        ("layer_types", json!(["full_attention"])),
        ("gate_attn_act_mode", json!("tanh")),
    ] {
        let mut bad = spark();
        bad[key] = value;
        let (d, converter, _) = config_dict(&bad, Path::new("config.json")).unwrap();
        assert!(gguf_metadata(&d, &converter, Path::new("config.json")).is_err(), "{key}");
    }
}

#[test]
fn the_edge_cases_of_autoconfig_are_refused() {
    // A registered type without a defaults table, a mistral config that transformers reads as
    // ministral, and no model_type at all.
    let mut gpt2 = small_llama();
    gpt2["model_type"] = json!("gpt2");
    assert!(matches!(config_dict(&gpt2, Path::new("c")), Err(Error::Unsupported { .. })));
    let mut ministral = small_llama();
    ministral["model_type"] = json!("mistral");
    ministral["layer_types"] = json!(["full_attention"]);
    assert!(matches!(config_dict(&ministral, Path::new("c")), Err(Error::Unsupported { .. })));
    let mut none = small_llama();
    none.as_object_mut().unwrap().remove("model_type");
    assert!(config_dict(&none, Path::new("c")).is_err());
}

/// gemma-4-E2B-it's composite config, cut to what the converter reads and to 6 layers, 2 shared.
fn gemma4() -> Value {
    json!({
        "architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "tie_word_embeddings": true,
        "text_config": {
            "attention_k_eq_v": false, "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256,
            "hidden_size": 1536, "hidden_size_per_layer_input": 256, "intermediate_size": 6144,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
            "max_position_embeddings": 131072, "model_type": "gemma4_text", "num_attention_heads": 8,
            "num_global_key_value_heads": null, "num_hidden_layers": 6, "num_key_value_heads": 1,
            "num_kv_shared_layers": 2, "rms_norm_eps": 1e-06, "sliding_window": 512, "use_double_wide_mlp": true,
            "vocab_size": 262144,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            }
        }
    })
}

#[test]
fn gemma4_composite_config_and_keys() {
    use crate::canonical::ArrayValue;
    let (dict, converter) = dict(gemma4());
    let m = gguf_metadata(&dict, &converter, Path::new("config.json")).unwrap();
    // The last block is forced to full attention, whatever the file says.
    assert_eq!(
        m.get("gemma4.attention.sliding_window_pattern"),
        Some(&TypedValue::Array(ArrayValue::Bool(vec![true, true, false, true, true, false])))
    );
    // global_head_dim leaves the dict for per_layer_config, from which head_dim_full is read.
    assert!(!dict.contains_key("global_head_dim"));
    assert_eq!(
        (u32_of(&m, "gemma4.attention.key_length"), u32_of(&m, "gemma4.attention.key_length_swa")),
        (Some(512), Some(256))
    );
    assert_eq!(
        m.get("gemma4.feed_forward_length"),
        Some(&TypedValue::Array(ArrayValue::I32(vec![6144, 6144, 6144, 6144, 12288, 12288])))
    );
    // No kv_full: head_count_kv stays Gemma3Model's single value.
    assert_eq!(u32_of(&m, "gemma4.attention.head_count_kv"), Some(1));
    assert_eq!(
        (u32_of(&m, "gemma4.rope.dimension_count"), u32_of(&m, "gemma4.rope.dimension_count_swa")),
        (Some(512), Some(256))
    );
    assert_eq!(m.get("gemma4.rope.freq_base_swa"), Some(&TypedValue::F32(10000.0)));
    // rope_freqs.weight: a quarter of the 256 pairs rotate.
    let freqs = gemma4_rope_freqs(&dict, Path::new("config.json")).unwrap();
    assert_eq!((freqs.len(), freqs.iter().filter(|&&f| f == 1.0).count()), (256, 64));
}

/// SmolLM2-135M's shape: no head_dim in config.json.
fn small_llama() -> Value {
    json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 576,
        "intermediate_size": 1536, "num_attention_heads": 9, "num_key_value_heads": 3,
        "num_hidden_layers": 30, "max_position_embeddings": 8192, "rms_norm_eps": 1e-5,
        "rope_theta": 100000, "vocab_size": 49152
    })
}

#[test]
fn llama_gets_the_head_dim_transformers_would_add() {
    // A llama config without head_dim gets head_dim = hidden_size // num_attention_heads from transformers
    // (SmolLM2-135M: 64), so TextModel writes attention.key_length and value_length 64.
    let m = metadata(small_llama());
    assert_eq!(m.get("general.architecture").and_then(TypedValue::as_str), Some("llama"));
    assert_eq!(u32_of(&m, "llama.attention.key_length"), Some(64));
    assert_eq!(u32_of(&m, "llama.attention.value_length"), Some(64));
    assert_eq!(u32_of(&m, "llama.rope.dimension_count"), Some(64));
    assert_eq!(u32_of(&m, "llama.block_count"), Some(30));
    assert_eq!(u32_of(&m, "llama.context_length"), Some(8192));
    assert_eq!(u32_of(&m, "llama.embedding_length"), Some(576));
    assert_eq!(u32_of(&m, "llama.feed_forward_length"), Some(1536));
    assert_eq!(u32_of(&m, "llama.attention.head_count"), Some(9));
    assert_eq!(u32_of(&m, "llama.attention.head_count_kv"), Some(3));
    assert_eq!(u32_of(&m, "llama.vocab_size"), Some(49152));
    assert_eq!(m.get("llama.rope.freq_base").and_then(TypedValue::as_f64), Some(100000.0));
    assert_eq!(m.get("llama.attention.layer_norm_rms_epsilon").and_then(TypedValue::as_f64), Some(1e-5_f32 as f64));
    assert!(m.get("llama.rope.scaling.type").is_none());
}

#[test]
fn llama_without_kv_heads_uses_the_head_count() {
    // llama's config class sets num_key_value_heads to num_attention_heads when it is absent too.
    let mut config = small_llama();
    config.as_object_mut().unwrap().remove("num_key_value_heads");
    assert_eq!(u32_of(&metadata(config), "llama.attention.head_count_kv"), Some(9));
}

#[test]
fn qwen2_writes_no_head_size_and_qwen3_the_constant() {
    let qwen = |arch: &str, model_type: &str| {
        json!({
            "architectures": [arch], "model_type": model_type, "hidden_size": 896,
            "intermediate_size": 4864, "num_attention_heads": 14, "num_key_value_heads": 2,
            "num_hidden_layers": 24, "max_position_embeddings": 32768, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "vocab_size": 151936, "sliding_window": 32768,
            "use_sliding_window": false
        })
    };
    // Qwen2Config has no head_dim attribute, so a Qwen2 config without head_dim gets neither key.
    let m = metadata(qwen("Qwen2ForCausalLM", "qwen2"));
    assert!(m.get("qwen2.attention.key_length").is_none());
    assert!(m.get("qwen2.rope.dimension_count").is_none());
    assert!(m.get("qwen2.vocab_size").is_none(), "Qwen2Model does not write vocab_size");
    assert_eq!(u32_of(&m, "qwen2.attention.head_count_kv"), Some(2));
    // qwen3's head_dim default is the constant 128, not a formula.
    let m = metadata(qwen("Qwen3ForCausalLM", "qwen3"));
    assert_eq!(u32_of(&m, "qwen3.attention.key_length"), Some(128));
    // A qwen2 config with use_sliding_window false gets sliding_window null (Qwen2.5's 32768 becomes null).
    let (dict, _) = dict(qwen("Qwen2ForCausalLM", "qwen2"));
    assert_eq!(dict.get("sliding_window"), Some(&Value::Null));
}

#[test]
fn a_null_stops_find_hparam() {
    // A key whose value is null counts as present: it stops the search.
    let map = json!({"n_ctx": null, "n_positions": 5}).as_object().unwrap().clone();
    assert_eq!(find_hparam(&map, &["n_ctx", "n_positions"]), None);
    assert_eq!(find_hparam(&map, &["missing", "n_positions"]), Some(&json!(5)));
}

#[test]
fn rope_scaling_rows() {
    let with = |scaling: Value| {
        let mut config = small_llama();
        config.as_object_mut().unwrap().insert("rope_scaling".into(), scaling);
        let (dict, converter) = dict(config);
        gguf_metadata(&dict, &converter, Path::new("config.json"))
    };
    // A llama rope_scaling with `type` also gets `rope_type`.
    let m = with(json!({"type": "linear", "factor": 2.0})).unwrap();
    assert_eq!(m.get("llama.rope.scaling.type").and_then(TypedValue::as_str), Some("linear"));
    assert_eq!(m.get("llama.rope.scaling.factor").and_then(TypedValue::as_f64), Some(2.0));
    // Top-level rope_theta still fills P.rope_theta.
    assert_eq!(m.get("llama.rope.freq_base").and_then(TypedValue::as_f64), Some(100000.0));

    let m = with(json!({"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 4096})).unwrap();
    assert_eq!(m.get("llama.rope.scaling.type").and_then(TypedValue::as_str), Some("yarn"));
    assert_eq!(u32_of(&m, "llama.rope.scaling.original_context_length"), Some(4096));
    assert!(with(json!({"rope_type": "yarn", "factor": 4.0})).is_err(), "KeyError in the converter");

    // llama3 RoPE writes no scaling key; it is the rope_freqs tensor instead.
    let m = with(json!({"rope_type": "llama3", "factor": 32.0})).unwrap();
    assert!(m.get("llama.rope.scaling.type").is_none());
}

fn phi_config() -> Value {
    json!({
        "architectures": ["Phi3ForCausalLM"], "model_type": "phi3",
        "hidden_size": 3072, "intermediate_size": 8192, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 4096,
        "original_max_position_embeddings": 4096, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        "rope_scaling": null, "sliding_window": 2047, "vocab_size": 32064,
    })
}

/// Phi-3 mini 4k: only the class's own list of keys, and nothing computed.
#[test]
fn phi3_keys_are_those_the_converter_writes() {
    let (d, converter) = dict(phi_config());
    assert_eq!((converter.class, converter.arch), ("Phi3MiniModel", Architecture::Phi3));
    let m = gguf_metadata(&d, &converter, Path::new("config.json")).unwrap();
    let uint = |key: &str| m.get(&format!("phi3.{key}")).and_then(TypedValue::as_u64);
    assert_eq!(uint("context_length"), Some(4096));
    assert_eq!(uint("rope.scaling.original_context_length"), Some(4096));
    assert_eq!(uint("embedding_length"), Some(3072));
    assert_eq!(uint("feed_forward_length"), Some(8192));
    assert_eq!(uint("block_count"), Some(32));
    assert_eq!(uint("attention.head_count"), Some(32));
    // phi3's config class sets num_key_value_heads to num_attention_heads when it is null or absent.
    assert_eq!(uint("attention.head_count_kv"), Some(32));
    assert_eq!(uint("rope.dimension_count"), Some(96));
    assert_eq!(uint("attention.sliding_window"), Some(2047));
    assert_eq!(m.get("phi3.rope.freq_base").and_then(TypedValue::as_f64), Some(10000.0));
    // The class writes only its own keys, 11 of them, and the architecture.
    assert_eq!(m.len(), 12);
    assert_eq!(phi3_rope_factors(&d, Path::new("config.json")).unwrap(), None);

    // The sliding window is 0 when it is absent or null.
    let mut config = phi_config();
    config["sliding_window"] = Value::Null;
    let (d, converter) = dict(config);
    let m = gguf_metadata(&d, &converter, Path::new("config.json")).unwrap();
    assert_eq!(m.get("phi3.attention.sliding_window").and_then(TypedValue::as_u64), Some(0));

    // Phi-4 mini: 24 heads of 128 values, of which three quarters are rotated.
    let mut config = phi_config();
    config["num_attention_heads"] = json!(24);
    config["num_key_value_heads"] = json!(8);
    config["partial_rotary_factor"] = json!(0.75);
    let (d, converter) = dict(config);
    let m = gguf_metadata(&d, &converter, Path::new("config.json")).unwrap();
    assert_eq!(m.get("phi3.rope.dimension_count").and_then(TypedValue::as_u64), Some(96));
    assert_eq!(m.get("phi3.attention.head_count_kv").and_then(TypedValue::as_u64), Some(8));
}

/// The branches of the Phi RoPE factors that the Phi-3.5 mini checkpoint does not reach.
#[test]
fn phi3_rope_factor_branches() {
    let with = |scaling: Value, max_pos: u64| {
        let mut config = phi_config();
        config["rope_scaling"] = scaling;
        config["max_position_embeddings"] = json!(max_pos);
        let (d, _) = dict(config);
        phi3_rope_factors(&d, Path::new("config.json"))
    };
    let ones: Vec<f64> = vec![1.0; 48];
    // An empty or missing long factor list gives nothing, before the type is looked at.
    assert_eq!(with(json!({"long_factor": []}), 131072).unwrap(), None);
    assert_eq!(with(json!({"type": "nonsense", "long_factor": null}), 131072).unwrap(), None);
    // No stretch (scale 1) gives an attention factor of 1.
    let same = with(json!({"type": "su", "long_factor": ones, "short_factor": ones}), 4096).unwrap().unwrap();
    assert_eq!(same.attn_factor, 1.0);
    // sqrt(1 + ln 32 / ln 4096) = sqrt(1 + 5/12)
    let su = with(json!({"type": "su", "long_factor": ones, "short_factor": ones}), 131072).unwrap().unwrap();
    assert_eq!(su.attn_factor, (1.0f64 + 5.0 / 12.0).sqrt() as f32);
    // yarn: 0.1 * ln(scale) + 1.
    let yarn = with(json!({"type": "yarn", "long_factor": ones, "short_factor": ones}), 131072).unwrap().unwrap();
    assert_eq!(yarn.attn_factor, (0.1 * 32.0f64.ln() + 1.0) as f32);
    // The errors, in the converter's order.
    assert!(with(json!({"long_factor": ones, "short_factor": ones}), 131072).is_err(), "no type");
    assert!(with(json!({"type": "linear", "long_factor": ones, "short_factor": ones}), 131072).is_err());
    assert!(with(json!({"type": "su", "long_factor": ones}), 131072).is_err(), "no short_factor");
    assert!(with(json!({"type": "su", "long_factor": ones, "short_factor": [1.0]}), 131072).is_err());
    assert!(with(json!({"type": "su", "long_factor": [1.0], "short_factor": [1.0]}), 131072).is_err());
}

#[test]
fn qwen3_rerankers_are_recognised() {
    let config = |name: &str| {
        json!({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "_name_or_path": name,
               "hidden_size": 1024, "num_attention_heads": 16, "num_hidden_layers": 28, "vocab_size": 151669})
    };
    let test = |root: &str, name: &str| {
        let (dict, converter, _) = config_dict(&config(name), Path::new("config.json")).unwrap();
        qwen3_is_reranker(Path::new(root), &dict, &converter).unwrap()
    };
    assert!(!test("/models/Qwen3-0.6B", "Qwen/Qwen3-0.6B"));
    assert!(test("/models/Qwen3-Reranker-0.6B", ""));
    assert!(test("/models/some-name", "Qwen/Qwen3-Reranker-4B"));
    // Only the directory's own name counts, not the directories above it.
    assert!(!test("/models/qwen3-reranker/chat", ""));
}

#[test]
fn refusals() {
    let refuse = |change: fn(&mut Map<String, Value>)| {
        let mut config = small_llama();
        change(config.as_object_mut().unwrap());
        config_dict(&config, Path::new("config.json")).map(|_| ()).unwrap_err()
    };
    assert!(matches!(refuse(|c| drop(c.insert("text_config".into(), json!({})))), Error::Unsupported { .. }));
    assert!(matches!(refuse(|c| drop(c.insert("model_type".into(), json!("gemma2")))), Error::Unsupported { .. }));
    assert!(matches!(
        refuse(|c| drop(c.insert("architectures".into(), json!(["GemmaForCausalLM"])))),
        Error::Unsupported { .. }
    ));
    assert!(matches!(refuse(|c| drop(c.remove("architectures"))), Error::Malformed { .. }));

    // An EAGLE-3 draft: draft_vocab_size and one layer.
    let mut config = small_llama();
    config["draft_vocab_size"] = json!(32000);
    config["num_hidden_layers"] = json!(1);
    let (dict, converter) = dict(config);
    assert!(gguf_metadata(&dict, &converter, Path::new("config.json")).is_err());
}

fn names(hf_arch: &str) -> NameMap {
    let (_, class, arch) = HF_ARCHITECTURES.iter().find(|(name, _, _)| *name == hf_arch).unwrap();
    let arch = match *arch {
        "llama" => Architecture::Llama,
        "qwen2" => Architecture::Qwen2,
        _ => Architecture::Qwen3,
    };
    NameMap::new(&Converter { hf_arch: hf_arch.into(), class, arch }, 2)
}

/// The config.json of google/gemma-3-270m-it, without the keys nothing here reads.
fn gemma_config() -> Value {
    json!({
        "architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text",
        "_sliding_window_pattern": 6, "attn_logit_softcapping": null, "final_logit_softcapping": null,
        "head_dim": 256, "hidden_size": 640, "intermediate_size": 2048, "max_position_embeddings": 32768,
        "num_attention_heads": 4, "num_hidden_layers": 18, "num_key_value_heads": 1, "rms_norm_eps": 1e-6,
        "rope_local_base_freq": 10000.0, "rope_scaling": null, "rope_theta": 1000000.0, "sliding_window": 512,
        "vocab_size": 262144,
    })
}

#[test]
fn gemma3_keys_are_those_the_converter_writes() {
    // The twelve keys convert_hf_to_gguf.py wrote for google/gemma-3-270m-it, and
    // general.architecture.
    let m = metadata(gemma_config());
    let uint = |key: &str| m.get(&format!("gemma3.{key}")).and_then(TypedValue::as_u64);
    let float = |key: &str| m.get(&format!("gemma3.{key}")).and_then(TypedValue::as_f64).map(|v| v as f32);
    assert_eq!(m.get("general.architecture").and_then(TypedValue::as_str), Some("gemma3"));
    for (key, want) in [
        ("block_count", 18),
        ("context_length", 32768),
        ("embedding_length", 640),
        ("feed_forward_length", 2048),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.sliding_window", 512),
    ] {
        assert_eq!(uint(key), Some(want), "{key}");
    }
    assert_eq!(float("rope.freq_base"), Some(1_000_000.0));
    // The window layers' base comes from rope_local_base_freq (step (a) of `rope_parameters`).
    assert_eq!(float("rope.freq_base_swa"), Some(10000.0));
    assert_eq!(float("attention.layer_norm_rms_epsilon"), Some(1e-6));
    assert_eq!(m.iter().count(), 13);
}

#[test]
fn gemma3_defaults_and_conditions() {
    let with = |change: fn(&mut Value)| {
        let mut config = gemma_config();
        change(&mut config);
        config
    };
    // Soft-capping is written only when it is set and not 0.
    let m = metadata(with(|c| c["final_logit_softcapping"] = json!(30.0)));
    assert_eq!(m.get("gemma3.final_logit_softcapping").and_then(TypedValue::as_f64), Some(30.0));
    assert!(
        metadata(with(|c| c["final_logit_softcapping"] = json!(0.0))).get("gemma3.final_logit_softcapping").is_none()
    );
    // A pattern of 1 means no window key at all.
    let m = metadata(with(|c| c["sliding_window_pattern"] = json!(1)));
    assert!(m.get("gemma3.attention.sliding_window").is_none());
    // Bidirectional attention halves the window.
    let m = metadata(with(|c| c["use_bidirectional_attention"] = json!(true)));
    assert_eq!(m.get("gemma3.attention.sliding_window").and_then(TypedValue::as_u64), Some(257));
    // Absent keys take the class's defaults: the transformers table first (head count 8, KV 4, head
    // size 256, context 131072), which here agree with the converter's own.
    let (d, converter) = dict(json!({"architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text"}));
    let m = gguf_metadata(&d, &converter, Path::new("config.json")).unwrap();
    let uint = |key: &str| m.get(&format!("gemma3.{key}")).and_then(TypedValue::as_u64);
    assert_eq!((uint("attention.head_count"), uint("attention.head_count_kv")), (Some(8), Some(4)));
    assert_eq!((uint("attention.key_length"), uint("context_length")), (Some(256), Some(131_072)));
    assert_eq!(uint("attention.sliding_window"), Some(4096));

    // The converter refuses attention soft-capping, and a composite (vision) config is not followed.
    let (d, converter) = dict(with(|c| c["attn_logit_softcapping"] = json!(50.0)));
    assert!(gguf_metadata(&d, &converter, Path::new("config.json")).is_err());
    let vision =
        json!({"architectures": ["Gemma3ForConditionalGeneration"], "model_type": "gemma3", "text_config": {}});
    assert!(matches!(config_dict(&vision, Path::new("config.json")), Err(Error::Unsupported { .. })));
}

#[test]
fn hand_patterns_match_blocks_and_experts() {
    let expert = "layers.{N}.feed_forward.experts.{E}.w1.weight";
    assert_eq!(hand_match(expert, "layers.12.feed_forward.experts.31.w1.weight", 24), Some((Some(12), Some(31))));
    assert_eq!(hand_match(expert, "layers.12.feed_forward.experts.w1.weight", 24), None);
    assert_eq!(hand_match(expert, "layers.12.feed_forward.experts.3.w2.weight", 24), None);
    assert_eq!(hand_match("layers.{N}.ffn_norm.weight", "layers.7.ffn_norm.weight", 24), Some((Some(7), None)));
    assert_eq!(hand_match("layers.{N}.ffn_norm.weight", "layers.x7.ffn_norm.weight", 24), None);
    assert_eq!(hand_match("mtp.fc.weight", "mtp.fc.weight", 24), Some((None, None)));
    assert_eq!(hand_match("layers.{L}.x", "layers.24.x", 24), Some((None, None)));
}

/// A small tensor of the given values, stored as F32.
fn f32_tensor(name: &str, values: &[f32], shape: Vec<u64>) -> CanonicalTensor {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    CanonicalTensor {
        name: name.into(),
        dtype: DTypeId::Float32,
        shape,
        data: owned_data(&bytes).unwrap(),
        attrs: Metadata::new(),
    }
}

fn f32_values(t: &CanonicalTensor) -> Vec<f32> {
    t.data.bytes().unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

#[test]
fn experts_stack_on_a_new_outer_axis() {
    let root = Path::new("dir");
    let e0 = f32_tensor("e0", &[1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let e1 = f32_tensor("e1", &[5.0, 6.0, 7.0, 8.0], vec![2, 2]);
    // In memory, and written to a mapped file (the cache directory's, or in memory where there is none): the same.
    for spill in [false, true] {
        let out = stack_experts(root, "blk.0.ffn_up_exps.weight".into(), &[Some(&e0), Some(&e1)], spill).unwrap();
        assert_eq!(out.shape, [2, 2, 2]);
        assert_eq!(f32_values(&out), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }
    // Experts stored in different plain floats are stacked as F32.
    let half: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0].iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect();
    let f16 = CanonicalTensor { dtype: DTypeId::Float16, data: owned_data(&half).unwrap(), ..e1.clone() };
    let out = stack_experts(root, "x".into(), &[Some(&f16), Some(&e0)], false).unwrap();
    assert_eq!(out.dtype, DTypeId::Float32);
    assert_eq!(f32_values(&out), [5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0]);
    // A missing expert is the converter's failure.
    assert!(stack_experts(root, "x".into(), &[Some(&e0), None], false).is_err());
    let odd = f32_tensor("e1", &[5.0, 6.0], vec![1, 2]);
    assert!(stack_experts(root, "x".into(), &[Some(&e0), Some(&odd)], false).is_err());
}

#[test]
fn fused_experts_split_on_the_second_to_last_axis() {
    let root = Path::new("dir");
    // [2 experts, 2 * 2 rows, 1 column]: the gate rows come first in each expert.
    let fused = f32_tensor("gate_up", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 4, 1]);
    let gate = expert_half(root, &fused, false).unwrap();
    let up = expert_half(root, &fused, true).unwrap();
    assert_eq!((gate.shape.as_slice(), f32_values(&gate)), (&[2, 2, 1][..], vec![1.0, 2.0, 5.0, 6.0]));
    assert_eq!((up.shape.as_slice(), f32_values(&up)), (&[2, 2, 1][..], vec![3.0, 4.0, 7.0, 8.0]));
    // An odd axis, or fewer than 3 axes, is an error, as in the converter.
    assert!(expert_half(root, &f32_tensor("t", &[1.0; 6], vec![2, 3, 1]), false).is_err());
    assert!(expert_half(root, &f32_tensor("t", &[1.0; 4], vec![4, 1]), false).is_err());
}

/// A shapes-only load stacks and splits experts to the same shapes and dtypes, with zeros for bytes (nothing
/// copied), and the flag ends with its guard.
#[test]
fn a_shapes_only_load_gives_the_shapes_without_the_experts() {
    let root = Path::new("dir");
    let e0 = f32_tensor("e0", &[1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let e1 = f32_tensor("e1", &[5.0, 6.0, 7.0, 8.0], vec![2, 2]);
    let fused = f32_tensor("gate_up", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![2, 4, 1]);
    {
        let _shapes = super::tensors::ShapesOnly::set();
        for spill in [false, true] {
            let out = stack_experts(root, "s".into(), &[Some(&e0), Some(&e1)], spill).unwrap();
            assert_eq!((out.shape.as_slice(), out.dtype), (&[2, 2, 2][..], e0.dtype));
            assert_eq!(f32_values(&out), [0.0; 8]);
            // The tensors of a load share their zeros.
            let again = stack_experts(root, "t".into(), &[Some(&e1), Some(&e0)], spill).unwrap();
            assert!(Arc::ptr_eq(out.data.buffer(), again.data.buffer()));
        }
        let up = expert_half(root, &fused, true).unwrap();
        assert_eq!((up.shape.as_slice(), f32_values(&up)), (&[2, 2, 1][..], vec![0.0; 4]));
        // The checks still apply.
        assert!(stack_experts(root, "x".into(), &[Some(&e0), None], false).is_err());
    }
    let up = expert_half(root, &fused, true).unwrap();
    assert_eq!(f32_values(&up), [3.0, 4.0, 7.0, 8.0]);
}

#[test]
fn gemma3_norm_weights_gain_one() {
    let (d, _) = dict(gemma_config());
    let tensor = |dtype: DTypeId, bytes: &[u8], shape: Vec<u64>| CanonicalTensor {
        name: "model.norm.weight".into(),
        dtype,
        shape,
        data: owned_data(bytes).unwrap(),
        attrs: Metadata::new(),
    };
    let values = |t: &CanonicalTensor| -> Vec<f32> {
        t.data.bytes().unwrap().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
    };
    let root = Path::new("dir");
    // A BF16 source: widened exactly, then + 1 in F32, stored F32.
    let bf16: Vec<u8> = [0.5f32, -0.25].iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
    let out =
        gemma3_tensor(root, "model.norm.weight", "output_norm.weight", &tensor(DTypeId::Bfloat16, &bf16, vec![2]), &d)
            .unwrap()
            .unwrap();
    assert_eq!((out.dtype, out.name.as_str(), values(&out)), (DTypeId::Float32, "output_norm.weight", vec![1.5, 0.75]));
    // An F16 source: the sum is rounded to F16. 1 + 2^-12 does not fit its 11 bits and rounds to 1.
    let tiny = half::f16::from_f32(2.0f32.powi(-12)).to_le_bytes();
    let out = gemma3_tensor(
        root,
        "x.q_norm.weight",
        "blk.0.attn_q_norm.weight",
        &tensor(DTypeId::Float16, &tiny, vec![1]),
        &d,
    )
    .unwrap()
    .unwrap();
    assert_eq!(values(&out), [1.0]);
    // Another tensor is only renamed.
    let other = tensor(DTypeId::Bfloat16, &bf16, vec![1, 2]);
    assert!(
        gemma3_tensor(root, "model.layers.0.mlp.up_proj.weight", "blk.0.ffn_up.weight", &other, &d).unwrap().is_none()
    );
}

#[test]
fn renames_follow_the_name_table() {
    // The llama rows of the generated name table.
    let map = names("LlamaForCausalLM");
    let path = Path::new("dir");
    let gguf = |hf: &str| map.rename(hf, path).unwrap();
    for (hf, want) in [
        ("model.embed_tokens.weight", "token_embd.weight"),
        ("model.norm.weight", "output_norm.weight"),
        ("lm_head.weight", "output.weight"),
        ("model.layers.1.input_layernorm.weight", "blk.1.attn_norm.weight"),
        ("model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"),
        ("model.layers.0.self_attn.k_proj.weight", "blk.0.attn_k.weight"),
        ("model.layers.0.self_attn.v_proj.weight", "blk.0.attn_v.weight"),
        ("model.layers.0.self_attn.o_proj.weight", "blk.0.attn_output.weight"),
        ("model.layers.1.post_attention_layernorm.weight", "blk.1.ffn_norm.weight"),
        ("model.layers.1.mlp.gate_proj.weight", "blk.1.ffn_gate.weight"),
        ("model.layers.1.mlp.up_proj.weight", "blk.1.ffn_up.weight"),
        ("model.layers.1.mlp.down_proj.weight", "blk.1.ffn_down.weight"),
    ] {
        assert_eq!(gguf(hf), Renamed::Gguf(want.into()), "{hf}");
    }
    assert_eq!(gguf("model.layers.0.self_attn.rotary_emb.inv_freq"), Renamed::Dropped);
    assert_eq!(gguf("model.vision_tower.encoder.weight"), Renamed::Dropped);
    // A layer beyond block_count, and a name nobody lists, stop the conversion.
    assert!(map.rename("model.layers.2.mlp.up_proj.weight", path).is_err());
    assert!(map.rename("model.layers.0.block_sparse_moe.experts.0.w1.weight", path).is_err());
    // Qwen biases keep their suffix.
    assert_eq!(
        names("Qwen2ForCausalLM").rename("model.layers.0.self_attn.q_proj.bias", path).unwrap(),
        Renamed::Gguf("blk.0.attn_q.bias".into())
    );
    assert_eq!(
        names("Qwen3ForCausalLM").rename("model.layers.0.self_attn.q_norm.weight", path).unwrap(),
        Renamed::Gguf("blk.0.attn_q_norm.weight".into())
    );
}

#[test]
fn a_bare_model_class_gets_the_model_prefix() {
    // LlamaModel prefixes `model.` when architectures[0] is `LlamaModel`.
    let path = Path::new("dir");
    assert_eq!(
        names("LlamaModel").rename("layers.0.mlp.up_proj.weight", path).unwrap(),
        Renamed::Gguf("blk.0.ffn_up.weight".into())
    );
    assert_eq!(
        names("Qwen2Model").rename("embed_tokens.weight", path).unwrap(),
        Renamed::Gguf("token_embd.weight".into())
    );
    // LlamaModel removes every occurrence of `text_model.` from the name.
    assert_eq!(
        names("LlamaForCausalLM").rename("model.text_model.norm.weight", path).unwrap(),
        Renamed::Gguf("output_norm.weight".into())
    );
}

#[test]
fn permutation_matches_the_numpy_expression() {
    // w.reshape(n_head, 2, rows // n_head // 2, cols).swapaxes(1, 2).reshape(w.shape) for a weight
    // of 8 rows and 2 heads whose row r holds the bytes [r, r]: numpy gives rows 0 2 1 3 4 6 5 7.
    let bytes: Vec<u8> = (0..8u8).flat_map(|r| [r, r]).collect();
    let rows: Vec<u8> = permute_rows(&bytes, 8, 2).unwrap().chunks(2).map(|row| row[0]).collect();
    assert_eq!(rows, [0, 2, 1, 3, 4, 6, 5, 7]);
    // One head of six rows, as in the doc comment.
    let rows = permute_rows(&[0, 1, 2, 3, 4, 5], 6, 1).unwrap();
    assert_eq!(rows, [0, 3, 1, 4, 2, 5]);
    assert_eq!(permute_rows(&[0; 6], 6, 4), None, "6 rows are not 4 heads of pairs");
}

#[test]
fn only_llama_q_and_k_are_permuted() {
    let (dict, _) = dict(small_llama());
    let llama = names("LlamaForCausalLM");
    assert_eq!(llama.permuted_heads("model.layers.0.self_attn.q_proj.weight", &dict), Some(9));
    assert_eq!(llama.permuted_heads("model.layers.0.self_attn.k_proj.weight", &dict), Some(3));
    assert_eq!(llama.permuted_heads("model.layers.0.self_attn.v_proj.weight", &dict), None);
    assert_eq!(names("Qwen2ForCausalLM").permuted_heads("model.layers.0.self_attn.q_proj.weight", &dict), None);
}

#[test]
fn granite_pops_head_dim_and_writes_its_truthy_multipliers() {
    // GraniteModel: rope.dimension_count is hidden_size // heads, key_length is not written, and each
    // multiplier only when it is set and not 0.
    let m = metadata(json!({
        "architectures": ["GraniteForCausalLM"], "model_type": "granite", "hidden_size": 2048, "head_dim": 128,
        "num_attention_heads": 32, "num_hidden_layers": 2, "vocab_size": 100352, "intermediate_size": 8192,
        "attention_multiplier": 0.015625, "embedding_multiplier": 12.0, "residual_multiplier": 0, "logits_scaling": 8.0
    }));
    assert_eq!(u32_of(&m, "granite.rope.dimension_count"), Some(64));
    assert_eq!(m.get("granite.attention.key_length"), None);
    assert_eq!(m.get("granite.attention.scale"), Some(&TypedValue::F32(0.015625)));
    assert_eq!(m.get("granite.embedding_scale"), Some(&TypedValue::F32(12.0)));
    assert_eq!(m.get("granite.residual_scale"), None);
    assert_eq!(m.get("granite.logit_scale"), Some(&TypedValue::F32(8.0)));
}

#[test]
fn lfm3_rope_freqs_mask_the_unrotated_pairs() {
    // LFM3Model: 1 for the first int(partial_rotary_factor * head_dim) // 2 pairs, 1e30 for the rest.
    let config = json!({"head_dim": 8, "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.5}}});
    let freqs = lfm3_rope_freqs(config.as_object().unwrap(), Path::new("config.json")).unwrap();
    assert_eq!(freqs, vec![1.0, 1.0, 1e30, 1e30]);
    let none = json!({"head_dim": 8, "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.1}}});
    assert!(lfm3_rope_freqs(none.as_object().unwrap(), Path::new("config.json")).is_err());
}

#[test]
fn flint_keys_follow_the_class() {
    use crate::canonical::ArrayValue;
    let config = json!({
        "architectures": ["FlintForCausalLM"], "model_type": "flint", "hidden_size": 2048, "num_hidden_layers": 4,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128, "vocab_size": 150144,
        "num_experts": 256, "num_experts_per_tok": 6, "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 1024, "mlp_only_layers": [0, 1], "norm_topk_prob": true,
        "router_score_function": "sigmoid", "sliding_window": 513,
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "no_rope_layer_indices": [1, 3]
    });
    let m = metadata(config.clone());
    for (key, value) in [
        ("leading_dense_block_count", 2),
        ("expert_shared_count", 2),
        ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 1024),
        ("expert_gating_func", 2),
        ("attention.sliding_window", 513),
    ] {
        assert_eq!(u32_of(&m, &format!("flint.{key}")), Some(value), "{key}");
    }
    assert_eq!(m.get("flint.expert_weights_scale"), Some(&TypedValue::F32(1.0)));
    assert_eq!(
        m.get("flint.attention.rope_pattern"),
        Some(&TypedValue::Array(ArrayValue::Bool(vec![true, false, true, false])))
    );
    // mlp_only_layers must be exactly 0, 1, ..., n - 1.
    let mut gap = config;
    gap["mlp_only_layers"] = json!([0, 2]);
    let (d, c) = dict(gap);
    assert!(gguf_metadata(&d, &c, Path::new("config.json")).is_err());
}

/// Hy-MT2-7B's config.json, cut to what HunYuanModel and the base read: NTK-alpha RoPE ('dynamic', alpha 1000).
fn hunyuan() -> Value {
    json!({
        "architectures": ["HunYuanDenseV1ForCausalLM"], "model_type": "hunyuan_v1_dense", "hidden_size": 4096,
        "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 14336, "max_position_embeddings": 262144, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        "rope_scaling": {"alpha": 1000.0, "factor": 1.0, "type": "dynamic"}, "tie_word_embeddings": true,
        "vocab_size": 128167
    })
}

/// HunYuanModel.set_gguf_parameters, as the converter wrote Hy-MT2-7B (every key of tenslib's reading is equal to
/// the converter's BF16 file).
#[test]
fn hunyuan_keys_follow_the_class() {
    // Taken as config.json has it, without the defaults warning: no defaults are filled in.
    let keys = |config: Value| {
        let (d, c, warnings) = config_dict(&config, Path::new("config.json")).unwrap();
        assert!(warnings.is_empty());
        gguf_metadata(&d, &c, Path::new("config.json"))
    };
    let m = keys(hunyuan()).unwrap();
    // base * alpha^(dim / (dim - 2)): 10000 * 1000^(128 / 126), as f32.
    let scaled = (10000.0f64 * 1000.0f64.powf(128.0 / 126.0)) as f32;
    assert_eq!(m.get("hunyuan-dense.rope.freq_base"), Some(&TypedValue::F32(scaled)));
    assert_eq!(m.get("hunyuan-dense.rope.scaling.type"), Some(&TypedValue::String("none".into())));
    assert_eq!(m.get("hunyuan-dense.rope.scaling.factor"), Some(&TypedValue::F32(1.0)));
    assert_eq!(u32_of(&m, "hunyuan-dense.rope.scaling.original_context_length"), Some(262144));
    assert_eq!(u32_of(&m, "hunyuan-dense.context_length"), Some(262144));
    // num_experts is taken out before the common keys: no expert_count, whatever it is.
    let mut experts = hunyuan();
    experts["num_experts"] = json!(1);
    assert_eq!(u32_of(&keys(experts).unwrap(), "hunyuan-dense.expert_count"), None);
    // The converter asserts a base of 10000 and a max_position_embeddings of 32K or 256K.
    let mut context = hunyuan();
    context["max_position_embeddings"] = json!(65536);
    assert!(keys(context).is_err());
    // A config without head_dim is refused: tenslib has no hunyuan_v1_dense defaults to complete it.
    let mut no_head = hunyuan();
    no_head.as_object_mut().unwrap().remove("head_dim");
    assert!(config_dict(&no_head, Path::new("config.json")).is_err());
}

/// Qwen2MoeModel.set_gguf_parameters, which Qwen3MoeModel inherits: the expert sizes after TextModel's keys, each
/// only when config.json has it.
#[test]
fn qwen3moe_keys_follow_the_class() {
    let config = json!({
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe", "hidden_size": 2048,
        "num_hidden_layers": 48, "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
        "intermediate_size": 6144, "moe_intermediate_size": 768, "num_experts": 128, "num_experts_per_tok": 8,
        "vocab_size": 151936
    });
    let m = metadata(config);
    assert_eq!(u32_of(&m, "qwen3moe.expert_feed_forward_length"), Some(768));
    assert_eq!(u32_of(&m, "qwen3moe.expert_count"), Some(128));
    assert_eq!(u32_of(&m, "qwen3moe.expert_used_count"), Some(8));
    // shared_expert_intermediate_size is not a qwen3_moe default, so the key is not written.
    assert_eq!(u32_of(&m, "qwen3moe.expert_shared_feed_forward_length"), None);
}

/// Qwen/Qwen3-VL-8B-Instruct's config.json, cut: transformers 4.57's composite, the text model in text_config.
fn qwen3vl() -> Value {
    json!({
        "architectures": ["Qwen3VLForConditionalGeneration"], "model_type": "qwen3_vl", "tie_word_embeddings": false,
        "text_config": {
            "model_type": "qwen3_vl_text", "hidden_size": 4096, "num_hidden_layers": 36, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288, "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144, "rope_theta": 5000000, "vocab_size": 151936,
            "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"}
        },
        "vision_config": {"deepstack_visual_indexes": [8, 16, 24]}
    })
}

/// Qwen3VLTextModel.set_gguf_parameters and TextModel's mrope_section key, as the converter wrote
/// Qwen3-VL-8B-Instruct (every key equal to the converter's BF16 file).
#[test]
fn qwen3vl_keys_follow_the_class() {
    use crate::canonical::ArrayValue;
    let (d, c, warnings) = config_dict(&qwen3vl(), Path::new("config.json")).unwrap();
    assert!(warnings.is_empty());
    // The text config merged over the top level, its values winning.
    assert_eq!(d.get("model_type"), Some(&json!("qwen3_vl_text")));
    let m = gguf_metadata(&d, &c, Path::new("config.json")).unwrap();
    assert_eq!(u32_of(&m, "qwen3vl.n_deepstack_layers"), Some(3));
    assert_eq!(u32_of(&m, "qwen3vl.block_count"), Some(36));
    // mrope_section padded with 0 to 4 entries.
    assert_eq!(
        m.get("qwen3vl.rope.dimension_sections"),
        Some(&TypedValue::Array(ArrayValue::I32(vec![24, 20, 20, 0])))
    );
    // Without head_dim in text_config it is refused: tenslib has no qwen3_vl_text defaults.
    let mut no_head = qwen3vl();
    no_head["text_config"].as_object_mut().unwrap().remove("head_dim");
    assert!(config_dict(&no_head, Path::new("config.json")).is_err());
}

/// Ling-3.0-tiny's config.json, cut to what BailingMoeV3Model reads; 10 blocks in groups of 4, so that one block
/// follows the last whole group.
fn ling() -> Value {
    json!({
        "architectures": ["BailingMoeV3ForCausalLM"], "model_type": "bailing_hybrid", "hidden_size": 1536,
        "num_hidden_layers": 10, "num_attention_heads": 16, "num_key_value_heads": 16, "head_dim": 128,
        "intermediate_size": 4608, "max_position_embeddings": 131072, "rms_norm_eps": 1e-6, "rope_theta": 6000000,
        "vocab_size": 157184, "num_experts": 128, "num_experts_per_tok": 8, "n_group": 8, "topk_group": 4,
        "score_function": "sigmoid", "moe_intermediate_size": 512, "moe_shared_expert_intermediate_size": 512,
        "num_shared_experts": 1, "first_k_dense_replace": 1, "routed_scaling_factor": 2.5, "norm_topk_prob": true,
        "kv_lora_rank": 512, "q_lora_rank": 256, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "layer_group_size": 4, "short_conv_kernel_size": 4, "kda_lower_bound": -5, "kda_safe_gate": true,
        "no_kda_lora": true, "gated_attention_proj_granularity_type": "head_wise", "num_nextn_predict_layers": 0
    })
}

fn ling_metadata(config: &Value) -> Result<Metadata> {
    let path = Path::new("config.json");
    // bailing_hybrid is read as it stands, with no defaults and so no warning.
    let (dict, converter, warnings) = config_dict(config, path)?;
    assert!(warnings.is_empty());
    gguf_metadata(&dict, &converter, path)
}

#[test]
fn bailingmoe3_keys_follow_the_class() {
    use crate::canonical::ArrayValue;
    let m = ling_metadata(&ling()).unwrap();
    for (key, value) in [
        ("attention.key_length", 576),
        ("attention.value_length", 128),
        ("attention.key_length_mla", 192),
        ("attention.value_length_mla", 128),
        ("attention.kv_lora_rank", 512),
        ("attention.q_lora_rank", 256),
        ("rope.dimension_count", 64),
        ("kda.head_dim", 128),
        ("ssm.conv_kernel", 4),
        ("expert_group_count", 8),
        ("expert_group_used_count", 4),
        ("expert_gating_func", 2),
        ("expert_shared_count", 1),
        ("leading_dense_block_count", 1),
    ] {
        assert_eq!(u32_of(&m, &format!("bailingmoe3.{key}")), Some(value), "{key}");
    }
    assert_eq!(m.get("bailingmoe3.kda.gate_lower_bound"), Some(&TypedValue::F32(-5.0)));
    assert_eq!(m.get("bailingmoe3.expert_weights_scale"), Some(&TypedValue::F32(2.5)));
    // The last block of each group of 4, and the blocks after the last whole group, are full attention.
    assert_eq!(
        m.get("bailingmoe3.attention.head_count_kv"),
        Some(&TypedValue::Array(ArrayValue::I32(vec![0, 0, 0, 1, 0, 0, 0, 1, 1, 1])))
    );
    // The class's checks, and the multi-token-prediction blocks this reader refuses.
    for (name, value) in [
        ("no_kda_lora", json!(false)),
        ("kda_safe_gate", json!(false)),
        ("gated_attention_proj_granularity_type", json!("element_wise")),
        ("num_nextn_predict_layers", json!(1)),
    ] {
        let mut changed = ling();
        changed[name] = value;
        assert!(ling_metadata(&changed).is_err(), "{name}");
    }
}

#[test]
fn bailingmoe3_kv_b_is_split_as_the_converter_splits_it() {
    // Two heads, qk_nope 2, v_head 1, kv_lora 3: rows [k0, k1, v0] of each head, values numbered in storage order.
    let dict: Map<String, Value> =
        json!({"num_attention_heads": 2, "qk_nope_head_dim": 2, "v_head_dim": 1}).as_object().unwrap().clone();
    let values: Vec<f32> = (0..18).map(|i| i as f32).collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensor = CanonicalTensor {
        name: "kv_b_proj".into(),
        dtype: DTypeId::Float32,
        shape: vec![6, 3],
        data: super::tensors::owned_data(&bytes).unwrap(),
        attrs: Default::default(),
    };
    let floats = |t: &CanonicalTensor| -> Vec<f32> {
        t.data.bytes().unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    // The key part, transposed: per head [kv_lora, qk_nope].
    let k = super::tensors::mla_split(Path::new("."), &tensor, &dict, true).unwrap();
    assert_eq!(k.shape, vec![2, 3, 2]);
    assert_eq!(floats(&k), vec![0., 3., 1., 4., 2., 5., 9., 12., 10., 13., 11., 14.]);
    // The value part, as stored: per head [v_head, kv_lora].
    let v = super::tensors::mla_split(Path::new("."), &tensor, &dict, false).unwrap();
    assert_eq!(v.shape, vec![2, 1, 3]);
    assert_eq!(floats(&v), vec![6., 7., 8., 15., 16., 17.]);
}

/// Qwen3-Next's `in_proj_qkvz` (transforms `qkvz_qkv` and `qkvz_z`): per key head the rows are q, k, v, z; the converter
/// writes all q, then all k, then all v, and the z rows apart. Two key heads of 2 values, four value heads of 3 values
/// (so two value heads a key head): a group is 2 + 2 + 6 + 6 rows. Each row's value is its own index.
#[test]
fn qkvz_rows_are_regrouped_as_the_converter_does() {
    let config = json!({
        "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_key_head_dim": 2, "linear_value_head_dim": 3
    });
    let dict = config.as_object().unwrap().clone();
    let values: Vec<f32> = (0..32).flat_map(|r| [r as f32, 0.5]).collect();
    let tensor = f32_tensor("in_proj_qkvz.weight", &values, vec![32, 2]);
    let rows = |t: &CanonicalTensor| -> Vec<u32> {
        let mut v = Vec::new();
        crate::dtype::to_f32(t.dtype, t.data.bytes().unwrap(), &mut v).unwrap();
        v.chunks(2).map(|r| r[0] as u32).collect()
    };
    let qkv = tensors::qkvz_rows(Path::new("."), &tensor, &dict, false).unwrap();
    assert_eq!(qkv.shape, vec![20, 2]);
    let want: Vec<u32> = [0, 1, 16, 17, 2, 3, 18, 19].into_iter().chain(4..10).chain(20..26).collect();
    assert_eq!(rows(&qkv), want);
    let z = tensors::qkvz_rows(Path::new("."), &tensor, &dict, true).unwrap();
    assert_eq!(z.shape, vec![12, 2]);
    assert_eq!(rows(&z), (10..16).chain(26..32).collect::<Vec<u32>>());
    // A tensor of another size is refused.
    let short = f32_tensor("x", &values[..60], vec![30, 2]);
    assert!(tensors::qkvz_rows(Path::new("."), &short, &dict, false).is_err());
}

/// The linear-attention projections of a Qwen3.5 directory, dense or a mixture: the converter now joins qkv with z and beta with
/// alpha, and its table lists both forms. Each checkpoint tensor gives one tensor, the separate one, its value heads
/// in the tiled order: the rows that the joined tensors hold one after the other. Two key heads and four value heads of
/// one value each; a row's first value is its own index.
#[test]
fn qwen35_linear_attention_is_read_unjoined() {
    let projections = [
        ("in_proj_qkv", 8, "attn_qkv"),
        ("in_proj_z", 4, "attn_gate"),
        ("in_proj_b", 4, "ssm_beta"),
        ("in_proj_a", 4, "ssm_alpha"),
    ];
    for (hf_arch, model_type) in
        [("Qwen3_5ForConditionalGeneration", "qwen3_5"), ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe")]
    {
        let mut config = qwen35();
        config["architectures"] = json!([hf_arch]);
        config["model_type"] = json!(model_type);
        let text = config["text_config"].as_object_mut().unwrap();
        text.insert("model_type".into(), json!(format!("{model_type}_text")));
        for (key, value) in [
            ("hidden_size", 2),
            ("linear_key_head_dim", 1),
            ("linear_num_key_heads", 2),
            ("linear_num_value_heads", 4),
            ("linear_value_head_dim", 1),
        ] {
            text.insert(key.into(), json!(value));
        }

        let root = std::env::temp_dir().join(format!("tenslib-{model_type}-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let (mut header, mut data) = (Map::new(), Vec::new());
        for (name, rows, _) in projections {
            let start = data.len();
            data.extend((0..rows).flat_map(|r| [r as f32, 0.5]).flat_map(f32::to_le_bytes));
            let entry = json!({"dtype": "F32", "shape": [rows, 2], "data_offsets": [start, data.len()]});
            header.insert(format!("model.language_model.layers.1.linear_attn.{name}.weight"), entry);
        }
        let header = serde_json::to_vec(&header).unwrap();
        let file = [&(header.len() as u64).to_le_bytes()[..], &header, &data].concat();
        std::fs::write(root.join("model.safetensors"), file).unwrap();
        std::fs::write(root.join("config.json"), config.to_string()).unwrap();

        let weights = HfDirectory::open(&root).unwrap().read_weights(&ReadOptions::default()).unwrap();
        let (dict, converter) = dict(config);
        let tensors = tensors::convert_tensors(
            &root,
            &weights.tensors().collect::<Vec<_>>(),
            &dict,
            &converter,
            &Default::default(),
        )
        .unwrap();
        for file in ["model.safetensors", "config.json"] {
            std::fs::remove_file(root.join(file)).unwrap();
        }
        std::fs::remove_dir(&root).unwrap();
        assert_eq!(tensors.len(), 4, "{hf_arch}");
        for (_, rows, name) in projections {
            let name = format!("blk.1.{name}.weight");
            let tensor = tensors.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{hf_arch}: no {name}"));
            // The value heads are the last four rows: grouped k0v0 k0v1 k1v0 k1v1, tiled k0v0 k1v0 k0v1 k1v1.
            let v = rows - 4;
            let want: Vec<f32> = (0..v).chain([v, v + 2, v + 1, v + 3]).flat_map(|r| [r as f32, 0.5]).collect();
            assert_eq!(f32_values(tensor), want, "{hf_arch}: {name}");
        }
    }
}

/// Mage-VL's language model is a Qwen3 under another name: its tensors take Qwen3's names, and the picture part is left out.
#[test]
fn mage_vl_is_read_as_qwen3() {
    let path = Path::new("dir");
    let map = names("MageVLForConditionalGeneration");
    for prefix in ["model.language_model.", "model."] {
        assert_eq!(
            map.rename(&format!("{prefix}layers.1.self_attn.q_norm.weight"), path).unwrap(),
            Renamed::Gguf("blk.1.attn_q_norm.weight".into())
        );
    }
    assert_eq!(map.rename("model.visual.blocks.0.norm1.weight", path).unwrap(), Renamed::Dropped);
}

/// gpt-oss's experts: the gate's rows are the even ones, the up projection's the odd ones,
/// and each MXFP4 block of the checkpoint (value 2k in the low nibble of byte k, 2k + 1 in the high one) becomes GGUF's
/// (value j low, j + 16 high, after the scale byte); the bias's values the same way along their last axis.
#[test]
fn gpt_oss_experts_are_repacked_as_the_converter_does() {
    let u8_tensor = |name: &str, bytes: Vec<u8>, shape: Vec<u64>| CanonicalTensor {
        name: name.into(),
        dtype: DTypeId::Uint8,
        shape,
        data: owned_data(&bytes).unwrap(),
        attrs: Metadata::new(),
    };
    // One expert, two interleaved rows (gate, up), one block of 32 values each: value v of row r is (v + r) % 16.
    let value = |r: usize, v: usize| ((v + r) % 16) as u8;
    let blocks: Vec<u8> =
        (0..2).flat_map(|r| (0..16).map(move |k| value(r, 2 * k) | (value(r, 2 * k + 1) << 4))).collect();
    let blocks = u8_tensor("gate_up_proj_blocks", blocks, vec![1, 2, 1, 16]);
    let scales = u8_tensor("gate_up_proj_scales", vec![120, 130], vec![1, 2, 1]);
    for (transform, r) in [("rows_even", 0), ("rows_odd", 1)] {
        let out =
            tensors::gpt_oss_experts(Path::new("."), &blocks, &[&scales], "x".into(), &[transform, "mxfp4_repack"])
                .unwrap();
        assert_eq!((out.dtype, out.shape.clone()), (DTypeId::GgmlMxfp4, vec![1, 1, 32]));
        let bytes = out.data.bytes().unwrap();
        assert_eq!(bytes[0], [120, 130][r]);
        for j in 0..16 {
            assert_eq!(bytes[1 + j], value(r, j) | (value(r, j + 16) << 4), "{transform} byte {j}");
        }
    }
    // The bias: [1, 4] values gate, up, gate, up (BF16 bytes kept as they are).
    let bias: Vec<u8> = (0..4u16).flat_map(|i| (i + 1).to_le_bytes()).collect();
    let bias = CanonicalTensor { dtype: DTypeId::Bfloat16, ..u8_tensor("gate_up_proj_bias", bias, vec![1, 4]) };
    let odd = tensors::gpt_oss_experts(Path::new("."), &bias, &[], "b".into(), &["last_odd"]).unwrap();
    assert_eq!((odd.shape.clone(), odd.data.bytes().unwrap().to_vec()), (vec![1, 2], vec![2, 0, 4, 0]));
}

fn hostile_pipeline(config: &Value) -> std::result::Result<(), String> {
    let path = Path::new("config.json");
    let (dict, converter, _) = config_dict(config, path).map_err(|e| e.to_string())?;
    let metadata = gguf_metadata(&dict, &converter, path).map_err(|e| e.to_string())?;
    let n_vocab = dict.get("vocab_size").and_then(Value::as_u64).unwrap_or(1000) as usize;
    crate::model::config::ModelConfig::from_gguf_with_vocab(&metadata, path, Some(n_vocab))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

fn hostile_bases() -> Vec<(String, Value)> {
    let mut bases: Vec<(String, Value)> = vec![
        ("lfm2".into(), lfm2()),
        ("qwen35".into(), qwen35()),
        ("spark".into(), spark()),
        ("gemma4".into(), gemma4()),
        ("small_llama".into(), small_llama()),
        ("phi".into(), phi_config()),
        ("gemma3".into(), gemma_config()),
        ("hunyuan".into(), hunyuan()),
        ("qwen3vl".into(), qwen3vl()),
        ("ling".into(), ling()),
    ];
    let defaults = HF_CONFIG_DEFAULTS.iter().chain(HF_CONFIG_DEFAULTS_5.iter());
    for (model_type, json) in defaults {
        let mut found = false;
        let preferred: &[&str] = match *model_type {
            "deepseek_v4" => &["DeepseekV4ForCausalLM"],
            "glm5_next_text" => &["Glm5NextForConditionalGeneration"],
            "glm4_moe_lite" => &["Glm4MoeLiteForCausalLM"],
            "flint" => &["FlintForCausalLM"],
            "mellum" => &["MellumForCausalLM"],
            "qwen3_5_moe_text" => &["Qwen3_5MoeForCausalLM"],
            "lfm2_moe" => &["Lfm2MoeForCausalLM"],
            "gemma4_text" => &["Gemma4ForCausalLM"],
            "qwen3_5_text" => &["Qwen3_5ForCausalLM"],
            "deepseek_v2" => &["DeepseekV2ForCausalLM"],
            "gpt_oss" => &["GptOssForCausalLM"],
            "smollm3" => &["SmolLM3ForCausalLM"],
            "granite" => &["GraniteForCausalLM"],
            "phi3" => &["Phi3ForCausalLM"],
            "gemma3_text" => &["Gemma3ForCausalLM"],
            "qwen3_moe" => &["Qwen3MoeForCausalLM"],
            "qwen3" => &["Qwen3ForCausalLM"],
            "qwen2" => &["Qwen2ForCausalLM"],
            "lfm2" => &["Lfm2ForCausalLM"],
            "mistral" => &["MistralForCausalLM"],
            _ => &["LlamaForCausalLM"],
        };
        for name in preferred {
            let mut config: Value = serde_json::from_str(json).unwrap();
            config["architectures"] = json!([name]);
            config["model_type"] = json!(model_type);
            if config.get("vocab_size").is_none_or(Value::is_null) {
                config["vocab_size"] = json!(1000);
            }
            if hostile_pipeline(&config).is_ok() {
                bases.push((format!("{model_type}/{name}"), config));
                found = true;
                break;
            }
        }
        if !found {
            eprintln!("no architecture name makes defaults of {model_type} load");
        }
    }
    bases
}

fn hostile_values(n_layer: usize) -> Vec<(&'static str, Value)> {
    vec![
        ("0", json!(0)),
        ("1", json!(1)),
        ("-1", json!(-1)),
        ("2^32", json!(1u64 << 32)),
        ("2^40", json!(1u64 << 40)),
        ("u64max", json!(u64::MAX)),
        ("1e300", json!(1e300)),
        ("2.5", json!(2.5)),
        ("-2.5", json!(-2.5)),
        ("0.0", json!(0.0)),
        ("null", Value::Null),
        ("str", json!("x")),
        ("[]", json!([])),
        ("[n x 0]", json!(vec![0; n_layer])),
        ("[n x 2^40]", json!(vec![1u64 << 40; n_layer])),
        ("[n x -1]", json!(vec![-1; n_layer])),
        ("[n+5 x 1]", json!(vec![1; n_layer + 5])),
        ("{}", json!({})),
    ]
}

/// config.json from a stranger: each key of every model type's defaults (and of the fixtures above), in turn set to
/// extreme values (0, -1, 2^32, 2^64 - 1, 1e300, NaN-like strings, null, wrong types, arrays of every length), read
/// through to the hyperparameters. Each is read or refused; none panics, aborts or takes long.
#[test]
fn hostile_config_json_is_read_or_refused() {
    let mut panics = Vec::new();
    let mut slow = Vec::new();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    for (name, base) in &hostile_bases() {
        let mut keys: Vec<(Option<String>, String)> =
            base.as_object().unwrap().keys().map(|k| (None, k.clone())).collect();
        for nested in ["text_config", "rope_parameters", "rope_scaling"] {
            if let Some(obj) = base.get(nested).and_then(Value::as_object) {
                keys.extend(obj.keys().map(|k| (Some(nested.to_string()), k.clone())));
            }
        }
        let n_layer = base
            .get("num_hidden_layers")
            .or_else(|| base.get("text_config").and_then(|t| t.get("num_hidden_layers")))
            .and_then(Value::as_u64)
            .unwrap_or(4)
            .min(256) as usize;
        for (parent, key) in &keys {
            if key == "architectures" || key == "model_type" {
                continue;
            }
            for (label, value) in hostile_values(n_layer) {
                let id = format!("{name}|{}{key}|{label}", parent.as_ref().map_or(String::new(), |p| format!("{p}.")));
                let mut config = base.clone();
                match parent {
                    None => config[key.as_str()] = value,
                    Some(p) => config[p.as_str()][key.as_str()] = value,
                }
                let started = std::time::Instant::now();
                let read = std::panic::catch_unwind(|| hostile_pipeline(&config));
                if started.elapsed() > std::time::Duration::from_millis(500) {
                    slow.push(format!("{id}: {:?}", started.elapsed()));
                }
                if let Err(p) = read {
                    let message = p
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_default();
                    panics.push(format!("{id}: {message}"));
                }
            }
        }
    }
    std::panic::set_hook(hook);
    assert!(panics.is_empty() && slow.is_empty(), "panics:\n{}\nslow:\n{}", panics.join("\n"), slow.join("\n"));
}
