//! The GGUF keys each converter class writes beyond TextModel's common ones: gemma4, qwen35, lfm2, lfm2moe,
//! spark2_5, gemma3, phi3 and the newer classes after them.

use super::*;

/// Gemma 4's head size and K/V head count of the blocks that attend to everything (`head_dim_full`,
/// `kv_full`).
///
/// The head size is `global_head_dim`; when that is absent or null, it is the `head_dim` of the first entry of
/// `per_layer_config` (in the file's order) whose index is below the length of `layer_types`, whose block is a
/// full_attention one and which has a `head_dim`. The converter asserts that one is found. The K/V head count
/// is found the same way from `num_global_key_value_heads` and the entries' `num_key_value_heads`, and may be
/// missing.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4Model.set_gguf_parameters
pub(super) fn gemma4_full_sizes(dict: &Map<String, Value>, path: &Path) -> Result<(u64, Option<u64>)> {
    let types: Vec<&str> = dict
        .get("layer_types")
        .and_then(Value::as_array)
        .map_or(Vec::new(), |t| t.iter().filter_map(Value::as_str).collect());
    let first_full = |field: &str| -> Option<u64> {
        let entries = dict.get("per_layer_config")?.as_object()?;
        entries.iter().find_map(|(index, entry)| {
            let i: usize = index.parse().ok()?;
            (i < types.len() && types[i] == "full_attention").then(|| entry.get(field)?.as_u64())?
        })
    };
    let head = not_none(dict.get("global_head_dim")).and_then(Value::as_u64).or_else(|| first_full("head_dim"));
    let head = head.ok_or_else(|| malformed(path, "no full-attention head size; the converter asserts one".into()))?;
    let kv = not_none(dict.get("num_global_key_value_heads"))
        .and_then(Value::as_u64)
        .or_else(|| first_full("num_key_value_heads"));
    Ok((head, kv))
}

/// The keys Gemma4Model.set_gguf_parameters writes after Gemma3Model's.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4Model.set_gguf_parameters
// gguf-py writes a list of Python ints as an array of INT32 (GGUFWriter.add_array: "int" -> INT32), so the
// per-block counts below are i32 arrays, as in the converter's files.
pub(super) fn gemma4_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    use crate::canonical::ArrayValue;
    let key = |name: &str| format!("gemma4.{name}");
    let required = |name: &str| -> Result<&Value> {
        dict.get(name).ok_or_else(|| malformed(path, format!("{name} is missing; the converter fails here")))
    };
    let count = |name: &str| -> Result<u64> {
        required(name)?.as_u64().ok_or_else(|| malformed(path, format!("{name} is not a count")))
    };
    let u32_of = |name: &str, v: u64| -> Result<TypedValue> {
        u32::try_from(v).map(TypedValue::U32).map_err(|_| malformed(path, format!("{name} is {v}, too large")))
    };
    let layers = count("num_hidden_layers")?;
    // attention.shared_kv_layers is always written; the converter fails without num_kv_shared_layers.
    let shared = count("num_kv_shared_layers")?;
    metadata.insert(key("attention.shared_kv_layers"), u32_of("num_kv_shared_layers", shared)?);
    // The per-layer input width is 0 when hidden_size_per_layer_input is absent, null or 0.
    let per_layer = not_none(dict.get("hidden_size_per_layer_input")).and_then(Value::as_u64).unwrap_or(0);
    metadata.insert(key("embedding_length_per_layer_input"), u32_of("hidden_size_per_layer_input", per_layer)?);
    // One flag per block, true for a sliding_attention block; layer_types is required.
    let types =
        required("layer_types")?.as_array().ok_or_else(|| malformed(path, "layer_types is not a list".into()))?;
    let pattern: Vec<bool> = types.iter().map(|t| t.as_str() == Some("sliding_attention")).collect();
    metadata.insert(key("attention.sliding_window_pattern"), TypedValue::Array(ArrayValue::Bool(pattern)));
    // The full-attention head size replaces the key and value lengths Gemma3Model wrote.
    let (head_full, kv_full) = gemma4_full_sizes(dict, path)?;
    metadata.insert(key("attention.key_length"), u32_of("head_dim_full", head_full)?);
    metadata.insert(key("attention.value_length"), u32_of("head_dim_full", head_full)?);
    // The sliding blocks' key and value lengths are head_dim, which is required.
    let head = count("head_dim")?;
    metadata.insert(key("attention.key_length_swa"), u32_of("head_dim", head)?);
    metadata.insert(key("attention.value_length_swa"), u32_of("head_dim", head)?);
    // The expert width, from the first of expert_intermediate_size and moe_intermediate_size that is
    // present, written only when that one is not null.
    if let Some(v) = find_hparam(dict, &["expert_intermediate_size", "moe_intermediate_size"]) {
        let v = v.as_u64().ok_or_else(|| malformed(path, "expert_intermediate_size is not a count".into()))?;
        metadata.insert(key("expert_feed_forward_length"), u32_of("expert_intermediate_size", v)?);
    }
    // With use_double_wide_mlp, the blocks that share another block's K/V (the last num_kv_shared_layers) have
    // twice the feed-forward width, so the width is written per block.
    if dict.get("use_double_wide_mlp").is_some_and(|v| v.as_bool() == Some(true)) {
        let ff = count("intermediate_size")?;
        let widths: Vec<u32> = (0..layers)
            .map(|il| u32::try_from(if il < layers.saturating_sub(shared) { ff } else { 2 * ff }))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| malformed(path, "intermediate_size is too large".into()))?;
        metadata.insert(
            key("feed_forward_length"),
            TypedValue::Array(ArrayValue::I32(widths.iter().map(|&v| v as i32).collect())),
        );
    }
    // The K/V head count per block (num_key_value_heads for a sliding block, the full-attention count for the
    // others), written only when both counts are known.
    if let (Some(kv_full), Some(kv)) = (kv_full, not_none(dict.get("num_key_value_heads")).and_then(Value::as_u64)) {
        let heads: Vec<u32> = types
            .iter()
            .map(|t| u32::try_from(if t.as_str() == Some("sliding_attention") { kv } else { kv_full }))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| malformed(path, "num_key_value_heads is too large".into()))?;
        metadata.insert(
            key("attention.head_count_kv"),
            TypedValue::Array(ArrayValue::I32(heads.iter().map(|&v| v as i32).collect())),
        );
    }
    // Full-attention blocks rotate their whole head: partial rotation is expressed by rope_freqs.weight instead.
    metadata.insert(key("rope.dimension_count"), u32_of("head_dim_full", head_full)?);
    // The sliding blocks rotate head_dim times the top-level partial_rotary_factor of the RoPE parameters (1.0
    // when absent, as it is for a Gemma 4 config, whose RoPE parameters hold only full_attention and
    // sliding_attention).
    let p = rope_parameters(dict, path)?;
    let factor = match p.get("partial_rotary_factor") {
        None => 1.0,
        Some(v) => v.as_f64().ok_or_else(|| malformed(path, "partial_rotary_factor is not a number".into()))?,
    };
    metadata
        .insert(key("rope.dimension_count_swa"), u32_of("rope.dimension_count_swa", (head as f64 * factor) as u64)?);
    Ok(())
}

/// `rope_freqs.weight` as convert_hf_to_gguf generates it for Gemma 4.
///
/// Gemma 4's full-attention blocks use "proportional" RoPE, which rotates only part of each head but spreads
/// the rotated dimensions in a layout no GGUF RoPE mode has. The converter rotates the whole head instead
/// and masks the pairs that must stay unrotated with a frequency factor of 1e30: with `head` the full-attention
/// head size and `p` the full-attention `partial_rotary_factor`, the first `int(head * p / 2)` pairs get 1.0
/// and the rest of the `head / 2` pairs get 1e30.
///
/// # Errors
///
/// [`Error::Malformed`] where the converter fails or asserts: no full-attention RoPE parameters, a
/// rope_type other than 'proportional', no full-attention head size or partial_rotary_factor.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4Model.generate_extra_tensors
pub fn gemma4_rope_freqs(dict: &Map<String, Value>, path: &Path) -> Result<Vec<f32>> {
    let full =
        dict.get("rope_parameters").and_then(|p| p.get("full_attention")).and_then(Value::as_object).ok_or_else(
            || malformed(path, "rope_parameters.full_attention is missing; the converter fails here".into()),
        )?;
    if full.get("rope_type").and_then(Value::as_str) != Some("proportional") {
        return Err(malformed(
            path,
            "the full-attention rope_type is not 'proportional'; the converter asserts it".into(),
        ));
    }
    let (head, _) = gemma4_full_sizes(dict, path)?;
    let factor = full
        .get("partial_rotary_factor")
        .and_then(Value::as_f64)
        .ok_or_else(|| malformed(path, "partial_rotary_factor of full_attention is missing".into()))?;
    // The list has a value for each pair of a head: a config's head size makes it, so a size no model has (above
    // 2^16) is refused before it is made, and so is a factor that would rotate more than the whole head.
    if head > 1 << 16 {
        return Err(malformed(path, format!("a full-attention head of {head} values")));
    }
    let n_rot = (head as f64 * factor / 2.0) as usize;
    let n_unrot = ((head as f64 / 2.0) as usize)
        .checked_sub(n_rot)
        .ok_or_else(|| malformed(path, format!("partial_rotary_factor {factor} rotates more than the head")))?;
    Ok([vec![1.0f32; n_rot], vec![1e30f32; n_unrot]].concat())
}

/// The number of MTP blocks the converter exports for a Qwen 3.5 checkpoint (`n_mtp`).
///
/// None when MTP is not exported: with the converter's --no-mtp option, or for a checkpoint whose architecture
/// is `Qwen3_5TextModel`, for which the text-only class switches MTP off itself. Otherwise it is
/// `mtp_num_hidden_layers`; when that is absent or 0 the converter counts the `mtp.layers.N` groups it saw
/// while indexing the checkpoint's tensors.
///
/// DECISION: the last case (no mtp_num_hidden_layers) is refused rather than counted: every published
/// config states it, and the count would need the tensor index before the keys.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _QwenMtpMixin.__init__, Qwen3_5TextModel.__init__
pub(super) fn qwen35_mtp_blocks(dict: &Map<String, Value>, converter: &Converter, path: &Path) -> Result<u64> {
    // Qwen3-Next's config has no mtp_num_hidden_layers, so the converter counts the checkpoint's mtp.layers.N
    // groups and asserts the count is not 0 unless --no-mtp is given. DECISION: read as with --no-mtp, so n_mtp is
    // 0 and the checkpoint's `mtp.*` tensors are left out (`convert_tensors`): tenslib does not run the MTP head.
    if matches!(converter.hf_arch.as_str(), "Qwen3_5TextModel" | "Qwen3NextForCausalLM") {
        return Ok(0);
    }
    dict.get("mtp_num_hidden_layers").and_then(Value::as_u64).filter(|&n| n > 0).ok_or_else(|| {
        unsupported(
            path,
            "mtp_num_hidden_layers is absent or 0; the converter would count the checkpoint's MTP layers, which \
             tenslib does not"
                .into(),
        )
    })
}

/// The keys Qwen3_5TextModel's chain of classes writes after the common keys. Qwen3_5MoeTextModel writes the
/// same keys, with the same values and conditions, under the qwen35moe prefix, except pooling_type, and
/// Qwen3NextModel all of them but rope.dimension_sections. Pooling is for embedding models and is written
/// elsewhere.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3NextModel.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _QwenMtpMixin.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2MoeModel.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _Qwen35MRopeMixin.set_gguf_parameters
pub(super) fn qwen35_keys(
    dict: &Map<String, Value>,
    converter: &Converter,
    path: &Path,
    metadata: &mut Metadata,
) -> Result<()> {
    use crate::canonical::ArrayValue;
    let arch = converter.arch.name();
    let key = |name: &str| format!("{arch}.{name}");
    let count = |name: &str| -> Result<u64> {
        dict.get(name)
            .and_then(Value::as_u64)
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a count; the converter fails here")))
    };
    let u32_of = |name: &str, v: u64| -> Result<TypedValue> {
        u32::try_from(v).map(TypedValue::U32).map_err(|_| malformed(path, format!("{name} is {v}, too large")))
    };
    let layers = count("num_hidden_layers")?;
    let n_mtp = qwen35_mtp_blocks(dict, converter, path)?;
    // The MTP blocks are counted in block_count.
    let blocks = layers
        .checked_add(n_mtp)
        .ok_or_else(|| malformed(path, format!("{layers} blocks and {n_mtp} MTP blocks overflow")))?;
    metadata.insert(key("block_count"), u32_of("block_count", blocks)?);
    // The expert and shared-expert widths, each written when its key is present and not null; a dense config
    // has neither.
    for (gguf, name) in [
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_feed_forward_length", "shared_expert_intermediate_size"),
    ] {
        if let Some(value) = not_none(dict.get(name)) {
            let v = value.as_u64().ok_or_else(|| malformed(path, format!("{name} is not a count")))?;
            metadata.insert(key(gguf), u32_of(name, v)?);
        }
    }
    // The number of MTP blocks, written when there are any.
    if n_mtp > 0 {
        metadata.insert(key("nextn_predict_layers"), u32_of("mtp_num_hidden_layers", n_mtp)?);
    }
    // The ssm.* keys of the linear-attention blocks, always written; each source key is required.
    metadata.insert(key("ssm.conv_kernel"), u32_of("linear_conv_kernel_dim", count("linear_conv_kernel_dim")?)?);
    metadata.insert(key("ssm.state_size"), u32_of("linear_key_head_dim", count("linear_key_head_dim")?)?);
    metadata.insert(key("ssm.group_count"), u32_of("linear_num_key_heads", count("linear_num_key_heads")?)?);
    let value_heads = count("linear_num_value_heads")?;
    metadata.insert(key("ssm.time_step_rank"), u32_of("linear_num_value_heads", value_heads)?);
    let head = count("linear_value_head_dim")?;
    let inner = head
        .checked_mul(value_heads)
        .ok_or_else(|| malformed(path, format!("{value_heads} value heads of {head} overflow")))?;
    metadata.insert(key("ssm.inner_size"), u32_of("ssm.inner_size", inner)?);
    // One flag per block, true for a linear_attention block, then false for each MTP block; written when
    // layer_types is present and not null, which must then have one entry per language block.
    if let Some(types) = not_none(dict.get("layer_types")) {
        let types = types.as_array().ok_or_else(|| malformed(path, "layer_types is not a list".into()))?;
        if types.len() as u64 != layers {
            return Err(malformed(path, format!("layer_types has {} entries for {layers} layers", types.len())));
        }
        let mut flags: Vec<bool> = types.iter().map(|t| t.as_str() == Some("linear_attention")).collect();
        flags.extend((0..n_mtp).map(|_| false));
        metadata.insert(key("attention.recurrent_layers"), TypedValue::Array(ArrayValue::Bool(flags)));
    }
    // full_attention_interval, 4 when absent.
    let interval = match dict.get("full_attention_interval") {
        None => 4,
        Some(v) => v.as_u64().ok_or_else(|| malformed(path, "full_attention_interval is not a count".into()))?,
    };
    metadata.insert(key("full_attention_interval"), u32_of("full_attention_interval", interval)?);
    // Only part of each head is rotated: the head size (head_dim, else hidden_size // num_attention_heads)
    // times partial_rotary_factor, 0.25 when absent.
    let p = rope_parameters(dict, path)?;
    let h = match not_none(dict.get("head_dim")) {
        Some(v) => v.as_u64().ok_or_else(|| malformed(path, "head_dim is not a count".into()))?,
        None => count("hidden_size")? / count("num_attention_heads")?.max(1),
    };
    let factor = match p.get("partial_rotary_factor") {
        None => 0.25,
        Some(v) => v.as_f64().ok_or_else(|| malformed(path, "partial_rotary_factor is not a number".into()))?,
    };
    metadata.insert(key("rope.dimension_count"), u32_of("rope.dimension_count", (h as f64 * factor) as u64)?);
    // Qwen3-Next has no `_Qwen35MRopeMixin`: no rope.dimension_sections.
    if converter.class == "Qwen3NextModel" {
        return Ok(());
    }
    // Qwen 3.5 always uses interleaved multi-axis RoPE: without an mrope_section the default sections
    // [11, 11, 10, 0] are written; with one, the common keys have already written it padded with 0 to four
    // entries ([`super::rope::rope_keys`]).
    if p.get("mrope_section").is_none() {
        metadata.insert(key("rope.dimension_sections"), TypedValue::Array(ArrayValue::I32(vec![11, 11, 10, 0])));
    }
    Ok(())
}

/// The keys LFM2Model.set_gguf_parameters writes, replacing what the common keys wrote. A key the converter
/// reads without a default is an error here when it is missing.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2Model.set_gguf_parameters, lfm2_feed_forward_length
pub(super) fn lfm2_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let key = |name: &str| format!("lfm2.{name}");
    let required = |name: &str| -> Result<&Value> {
        dict.get(name).ok_or_else(|| malformed(path, format!("{name} is missing; the converter fails here")))
    };
    let count = |name: &str| -> Result<u64> {
        required(name)?.as_u64().ok_or_else(|| malformed(path, format!("{name} is not a count")))
    };
    let u32_of = |name: &str, v: u64| -> Result<TypedValue> {
        u32::try_from(v).map(TypedValue::U32).map_err(|_| malformed(path, format!("{name} is {v}, too large")))
    };
    // The K/V head count per block: num_key_value_heads, or 0 for a conv block. layer_types is required.
    let kv = count("num_key_value_heads")?;
    let types =
        required("layer_types")?.as_array().ok_or_else(|| malformed(path, "layer_types is not a list".into()))?;
    let heads: Vec<u32> = types
        .iter()
        .map(|t| if t.as_str() == Some("conv") { Ok(0) } else { u32::try_from(kv).map_err(|_| ()) })
        .collect::<std::result::Result<_, _>>()
        .map_err(|()| malformed(path, format!("num_key_value_heads {kv} is too large")))?;
    metadata.insert(
        key("attention.head_count_kv"),
        TypedValue::Array(crate::canonical::ArrayValue::I32(heads.iter().map(|&v| v as i32).collect())),
    );
    // vocab_size and the short convolution's cache length are always written.
    metadata.insert(key("vocab_size"), u32_of("vocab_size", count("vocab_size")?)?);
    metadata.insert(key("shortconv.l_cache"), u32_of("conv_L_cache", count("conv_L_cache")?)?);
    // The norm epsilon comes from norm_eps, which is required, and replaces any value the common keys wrote.
    let eps = required("norm_eps")?.as_f64().ok_or_else(|| malformed(path, "norm_eps is not a number".into()))?;
    metadata.insert(key("attention.layer_norm_rms_epsilon"), TypedValue::F32(eps as f32));
    // The feed-forward width starts from block_ff_dim (else intermediate_size). When block_auto_adjust_ff_dim
    // is true it becomes two thirds of that, then times block_ffn_dim_multiplier when that is not null, then
    // rounded up to a multiple of block_multiple_of. block_auto_adjust_ff_dim is required here; the other two
    // block_* keys only when it is true (the converter reads all three unconditionally).
    let ff = find_hparam(dict, &["block_ff_dim", "intermediate_size"])
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(path, "block_ff_dim and intermediate_size are missing".into()))?;
    let mut ff = ff;
    if required("block_auto_adjust_ff_dim")?.as_bool() == Some(true) {
        // Python's int(2 * ff / 3): a float division, truncated.
        ff = (2.0 * ff as f64 / 3.0) as u64;
        if let Some(m) = required("block_ffn_dim_multiplier")?.as_f64() {
            ff = (m * ff as f64) as u64;
        }
        let multiple = count("block_multiple_of")?;
        if multiple == 0 {
            return Err(malformed(path, "block_multiple_of is 0; the converter divides by it".into()));
        }
        // Python's integers do not overflow; a width beyond 64 bits is no width the GGUF key can hold either.
        ff = ff.div_ceil(multiple).checked_mul(multiple).ok_or_else(|| {
            malformed(path, format!("the feed-forward width overflows ({ff} rounded up to {multiple})"))
        })?;
    }
    metadata.insert(key("feed_forward_length"), u32_of("feed_forward_length", ff)?);
    Ok(())
}

/// The keys LFM2MoeModel.set_gguf_parameters writes after the common keys. Unlike LFM2Model it takes the norm
/// epsilon and the feed-forward width from the common keys, unchanged.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2MoeModel.set_gguf_parameters
pub(super) fn lfm2moe_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let key = |name: &str| format!("lfm2moe.{name}");
    let required = |name: &str| -> Result<&Value> {
        dict.get(name).ok_or_else(|| malformed(path, format!("{name} is missing; the converter fails here")))
    };
    let count = |name: &str| -> Result<u32> {
        required(name)?
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| malformed(path, format!("{name} is not a count that fits 32 bits")))
    };
    // The K/V head count per block: num_key_value_heads for a full_attention block, 0 for the others.
    let kv = count("num_key_value_heads")?;
    let types =
        required("layer_types")?.as_array().ok_or_else(|| malformed(path, "layer_types is not a list".into()))?;
    let heads: Vec<u32> = types.iter().map(|t| if t.as_str() == Some("full_attention") { kv } else { 0 }).collect();
    metadata.insert(
        key("attention.head_count_kv"),
        TypedValue::Array(crate::canonical::ArrayValue::I32(heads.iter().map(|&v| v as i32).collect())),
    );
    // The other keys are always written from required config keys, but the gating function, always sigmoid (2).
    metadata.insert(key("expert_feed_forward_length"), TypedValue::U32(count("moe_intermediate_size")?));
    metadata.insert(key("leading_dense_block_count"), TypedValue::U32(count("num_dense_layers")?));
    metadata.insert(key("expert_gating_func"), TypedValue::U32(2));
    metadata.insert(key("vocab_size"), TypedValue::U32(count("vocab_size")?));
    metadata.insert(key("shortconv.l_cache"), TypedValue::U32(count("conv_L_cache")?));
    Ok(())
}

/// The keys Spark2_5Model.set_gguf_parameters writes after the common keys, and the checks it makes first. A
/// key the converter reads without a default is an error here when it is missing.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/spark2_5.py Spark2_5Model.set_gguf_parameters
pub(super) fn spark2_5_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    use crate::canonical::ArrayValue;
    let key = |name: &str| format!("spark2_5.{name}");
    let required = |name: &str| -> Result<&Value> {
        dict.get(name).ok_or_else(|| malformed(path, format!("{name} is missing; the converter fails here")))
    };
    let count = |name: &str| -> Result<u64> {
        required(name)?.as_u64().ok_or_else(|| malformed(path, format!("{name} is not a count")))
    };
    let u32_of = |name: &str, v: u64| -> Result<TypedValue> {
        u32::try_from(v).map(TypedValue::U32).map_err(|_| malformed(path, format!("{name} is {v}, too large")))
    };
    // The converter accepts only one sliding_attention or full_attention entry per block, head-wise sigmoid
    // attention gates and the gelu activation.
    let layers = count("num_hidden_layers")?;
    let types =
        required("layer_types")?.as_array().ok_or_else(|| malformed(path, "layer_types is not a list".into()))?;
    let sliding: Vec<bool> = types
        .iter()
        .map(|t| match t.as_str() {
            Some("sliding_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            _ => Err(malformed(
                path,
                format!("layer_types has {t}; the converter accepts only sliding_attention and full_attention"),
            )),
        })
        .collect::<Result<_>>()?;
    if sliding.len() as u64 != layers {
        return Err(malformed(path, format!("layer_types has {} entries for {layers} layers", sliding.len())));
    }
    for (name, want) in [
        ("gate_attn_act_mode", Value::from("sigmoid")),
        ("headwise_attn_output_gate", Value::from(true)),
        ("hidden_act", Value::from("gelu")),
    ] {
        if dict.get(name) != Some(&want) {
            return Err(malformed(path, format!("{name} is not {want}; the converter raises ValueError")));
        }
    }
    // vocab_size and the sliding window.
    metadata.insert(key("vocab_size"), u32_of("vocab_size", count("vocab_size")?)?);
    metadata.insert(key("attention.sliding_window"), u32_of("sliding_window", count("sliding_window")?)?);
    // One flag per block, true for a sliding_attention block.
    metadata.insert(key("attention.sliding_window_pattern"), TypedValue::Array(ArrayValue::Bool(sliding)));
    // The rotated part of the head for each kind of block: head_dim times that kind's partial_rotary_factor,
    // both required.
    let head_dim = count("head_dim")?;
    let p = rope_parameters(dict, path)?;
    for (gguf, kind) in [("rope.dimension_count", "full_attention"), ("rope.dimension_count_swa", "sliding_attention")]
    {
        let factor = p
            .get(kind)
            .and_then(|k| k.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .ok_or_else(|| malformed(path, format!("rope_parameters.{kind}.partial_rotary_factor is missing")))?;
        metadata.insert(key(gguf), u32_of(gguf, (head_dim as f64 * factor) as u64)?);
    }
    Ok(())
}

/// The keys Gemma3Model.set_gguf_parameters writes after the base rows, replacing what those wrote.
///
/// They are written after the common keys, and the converter's writer keeps the later value of a key. Each default
/// below is Python's `hparams.get(X, D)`: it applies to an absent key, and a null stays null, which the writer
/// cannot store, so a null is an error here.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma3Model.set_gguf_parameters
pub(super) fn gemma3_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    gemma3_keys_as("gemma3", dict, path, metadata)
}

/// [`gemma3_keys`] under another prefix: Gemma4Model, a subclass of Gemma3Model, writes Gemma3Model's keys
/// under the gemma4 prefix before its own.
pub(super) fn gemma3_keys_as(
    arch: &str,
    dict: &Map<String, Value>,
    path: &Path,
    metadata: &mut Metadata,
) -> Result<()> {
    let key = |name: &str| format!("{arch}.{name}");
    let get = |name: &str, default: Value| -> Result<Value> {
        match dict.get(name) {
            None => Ok(default),
            Some(Value::Null) => Err(malformed(path, format!("{name} is null; the converter fails here"))),
            Some(value) => Ok(value.clone()),
        }
    };
    let uint = |name: &str, default: u64| -> Result<TypedValue> {
        let value = get(name, default.into())?;
        value
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(TypedValue::U32)
            .ok_or_else(|| malformed(path, format!("{name} is {value}, not a count that fits 32 bits")))
    };
    let float = |name: &str, value: &Value| -> Result<TypedValue> {
        value
            .as_f64()
            .map(|v| TypedValue::F32(v as f32))
            .ok_or_else(|| malformed(path, format!("{name} is {value}, not a number")))
    };
    // The defaults: context 131072, 8 heads, epsilon 1e-6, head size 256, RoPE base 1000000, 4 K/V heads.
    metadata.insert(key("context_length"), uint("max_position_embeddings", 131_072)?);
    metadata.insert(key("attention.head_count"), uint("num_attention_heads", 8)?);
    metadata
        .insert(key("attention.layer_norm_rms_epsilon"), float("rms_norm_eps", &get("rms_norm_eps", 1e-6.into())?)?);
    metadata.insert(key("attention.key_length"), uint("head_dim", 256)?);
    metadata.insert(key("attention.value_length"), uint("head_dim", 256)?);
    // The RoPE base is the full-attention one where the parameters are keyed by layer type.
    let p = rope_parameters(dict, path)?;
    let theta = match rope_r(&p, path)?.get("rope_theta") {
        None => Value::from(1_000_000.0),
        Some(Value::Null) => return Err(malformed(path, "rope_theta is null; the converter fails here".into())),
        Some(value) => value.clone(),
    };
    metadata.insert(key("rope.freq_base"), float("rope_theta", &theta)?);
    // The final logit soft cap is written when it is set and not 0. The converter asserts that the attention
    // logit soft cap of Gemma 2 is not set.
    if not_none(dict.get("attn_logit_softcapping")).is_some() {
        return Err(malformed(
            path,
            "attn_logit_softcapping is set; the converter refuses such a Gemma 3 config, and the gemma3 graph has \
             no attention soft-capping"
                .into(),
        ));
    }
    if let Some(cap) = not_none(dict.get("final_logit_softcapping"))
        && cap.as_f64() != Some(0.0)
    {
        metadata.insert(key("final_logit_softcapping"), float("final_logit_softcapping", cap)?);
    }
    // The sliding window, unless sliding_window_pattern is 1 (every block global); an absent pattern counts
    // as not 1.
    if dict.get("sliding_window_pattern").and_then(Value::as_u64) != Some(1) {
        let window =
            dict.get("sliding_window").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(
                || malformed(path, "sliding_window is missing or not a count; the converter fails here".into()),
            )?;
        metadata.insert(key("attention.sliding_window"), TypedValue::U32(window));
    }
    metadata.insert(key("attention.head_count_kv"), uint("num_key_value_heads", 4)?);
    Ok(())
}

/// The keys Phi3MiniModel.set_gguf_parameters writes. They are all of the `phi3.*` keys: this class
/// does not write the common keys, so it writes no rope.scaling.type and no rope.scaling.factor either.
///
/// `find(a, b)` is the converter's `find_hparam` without `optional`: the first name present (a null counts as
/// present), and an error when none is. A null then fails when the converter writes it, so both cases are an error
/// here.
///
/// `phi3.rope.scaling.attn_factor`, the one key the class writes elsewhere, is added by
/// [`HfCheckpoint::load`] with the two tensors it belongs to ([`phi3_rope_factors`]).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/phi.py Phi3MiniModel.set_gguf_parameters
pub(super) fn phi3_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let key = |name: &str| format!("phi3.{name}");
    let find = |names: &[&str]| -> Result<&Value> {
        find_hparam(dict, names)
            .ok_or_else(|| malformed(path, format!("{} is missing or null; the converter fails here", names[0])))
    };
    let count = |name: &str, value: &Value| -> Result<u32> {
        value
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| malformed(path, format!("{name} is {value}, not a count that fits 32 bits")))
    };
    let float = |name: &str, value: &Value| -> Result<TypedValue> {
        value
            .as_f64()
            .map(|v| TypedValue::F32(v as f32))
            .ok_or_else(|| malformed(path, format!("{name} is {value}, not a number")))
    };
    let p = rope_parameters(dict, path)?;
    let r = rope_r(&p, path)?;

    // The context length prefers n_positions over max_position_embeddings.
    let context = find(&["n_positions", "max_position_embeddings"])?;
    metadata.insert(key("context_length"), TypedValue::U32(count("the context length", context)?));
    // The original context length, always written; the converter fails without it.
    let original = p.get("original_max_position_embeddings").ok_or_else(|| {
        malformed(path, "original_max_position_embeddings is missing; the converter fails here".into())
    })?;
    metadata.insert(
        key("rope.scaling.original_context_length"),
        TypedValue::U32(count("original_max_position_embeddings", original)?),
    );
    let n_embd = count("hidden_size", find(&["hidden_size", "n_embd"])?)?;
    metadata.insert(key("embedding_length"), TypedValue::U32(n_embd));
    let n_ff = find(&["intermediate_size"])?;
    metadata.insert(key("feed_forward_length"), TypedValue::U32(count("intermediate_size", n_ff)?));
    let layers = find(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?;
    metadata.insert(key("block_count"), TypedValue::U32(count("the layer count", layers)?));
    let n_head = count("num_attention_heads", find(&["num_attention_heads", "n_head"])?)?;
    metadata.insert(key("attention.head_count"), TypedValue::U32(n_head));
    let n_head_kv = find(&["num_key_value_heads", "n_head_kv"])?;
    metadata.insert(key("attention.head_count_kv"), TypedValue::U32(count("num_key_value_heads", n_head_kv)?));
    let eps = find(&["rms_norm_eps"])?;
    metadata.insert(key("attention.layer_norm_rms_epsilon"), float("rms_norm_eps", eps)?);
    metadata.insert(key("rope.dimension_count"), TypedValue::U32(phi3_rope_dims(&p, n_embd, n_head, path)?));
    // The RoPE base, always written; the converter fails without it.
    let theta =
        r.get("rope_theta").ok_or_else(|| malformed(path, "rope_theta is missing; the converter fails here".into()))?;
    metadata.insert(key("rope.freq_base"), float("rope_theta", theta)?);
    // The sliding window is always written, 0 when it is absent or null: 0 tells llama.cpp that the model
    // (Phi-4) has none.
    let window = match not_none(dict.get("sliding_window")) {
        Some(window) => count("sliding_window", window)?,
        None => 0,
    };
    metadata.insert(key("attention.sliding_window"), TypedValue::U32(window));
    Ok(())
}

/// `phi3.rope.dimension_count`: how many values of each head RoPE rotates.
///
/// It is `int(partial_rotary_factor * n_embd) // n_head`, the factor 1.0 when absent. The product is a float64
/// product cut off towards zero, as Python's `int` does. Phi-4 mini has a factor of 0.75: 0.75 * 3072 = 2304,
/// over 24 heads 96 of the 128 values of a head.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/phi.py Phi3MiniModel.set_gguf_parameters
pub(super) fn phi3_rope_dims(p: &Map<String, Value>, n_embd: u32, n_head: u32, path: &Path) -> Result<u32> {
    let part = match p.get("partial_rotary_factor") {
        None => 1.0,
        Some(value) => value
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| malformed(path, format!("partial_rotary_factor is {value}, not a number")))?,
    };
    if n_head == 0 {
        return Err(malformed(path, "num_attention_heads is 0".into()));
    }
    let rotated = (part * f64::from(n_embd)).trunc();
    if rotated > f64::from(u32::MAX) {
        return Err(malformed(path, format!("partial_rotary_factor {part} is too large")));
    }
    Ok(rotated as u32 / n_head)
}

/// What the converter computes from a Phi config with RoPE factor lists.
#[derive(Debug, Clone, PartialEq)]
pub struct Phi3RopeFactors {
    /// `phi3.rope.scaling.attn_factor`: the queries are multiplied by it when the long factors are in
    /// use.
    pub attn_factor: f32,
    /// `rope_factors_long.weight`: one divisor per RoPE frequency, for contexts beyond the original.
    pub long: Vec<f32>,
    /// `rope_factors_short.weight`: the same for contexts within the original length.
    pub short: Vec<f32>,
}

/// The two RoPE factor tensors and the attention factor of a Phi checkpoint (Phi-3.5 mini, Phi-4
/// mini), or `None` for a config without the lists (Phi-3 mini 4k).
///
/// Phi models trained for a 4,096 token context are stretched to 131,072 by dividing each RoPE
/// frequency by a factor found by search. config.json carries two lists of them, and the converter
/// copies both into tensors unchanged, each number rounded once to float32.
///
/// The attention factor is computed in float64, as Python computes it, and rounded once to float32. The
/// logarithms are tensmath's `math::ln64`, within a few 2^-53 of the exact value, where Python uses the C
/// library's. Reproduced bit for bit: the converter's own output for Phi-3.5 mini and Phi-4 mini.
///
/// # Errors
///
/// [`Error::Malformed`] where the converter raises: no original context length, no RoPE type, a type
/// other than `su`, `longrope` and `yarn`, no `short_factor`, or lists whose length is not half of
/// `phi3.rope.dimension_count`.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/phi.py Phi3MiniModel.generate_extra_tensors
pub fn phi3_rope_factors(dict: &Map<String, Value>, path: &Path) -> Result<Option<Phi3RopeFactors>> {
    let p = rope_parameters(dict, path)?;
    let find = |names: &[&str]| -> Result<f64> {
        find_hparam(dict, names)
            .and_then(Value::as_f64)
            .filter(|v| *v > 0.0)
            .ok_or_else(|| malformed(path, format!("{} is missing or not a positive number", names[0])))
    };
    // The comments below follow the converter's steps in order.
    let (n_embd, n_head) = (find(&["hidden_size", "n_embd"])?, find(&["num_attention_heads", "n_head"])?);
    let max_pos = find(&["n_positions", "max_position_embeddings"])?;
    // The original context length is required.
    let orig =
        p.get("original_max_position_embeddings").and_then(Value::as_f64).filter(|v| *v > 0.0).ok_or_else(|| {
            malformed(path, "original_max_position_embeddings is missing or not a positive number".into())
        })?;
    let rope_dims = phi3_rope_dims(&p, n_embd as u32, n_head as u32, path)?;

    // Without a long factor list (absent, null or empty) nothing is generated; this test comes before the RoPE
    // type is looked at.
    let list = |name: &str| -> Result<Option<Vec<f32>>> {
        match p.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Array(values)) => values
                .iter()
                // Each number rounded once to float32.
                .map(|v| v.as_f64().map(|x| x as f32))
                .collect::<Option<Vec<f32>>>()
                .map(Some)
                .ok_or_else(|| malformed(path, format!("rope_scaling.{name} holds something that is not a number"))),
            Some(other) => Err(malformed(path, format!("rope_scaling.{name} is {other}, not a list"))),
        }
    };
    let Some(long) = list("long_factor")?.filter(|values| !values.is_empty()) else { return Ok(None) };

    // The context stretch, in float64 as in Python.
    let scale = max_pos / orig;
    // The RoPE type, lowercased, is required once there are factor lists.
    let kind = match p.get("rope_type") {
        Some(Value::String(kind)) if !kind.is_empty() => kind.to_lowercase(),
        None => return Err(malformed(path, "rope_scaling has factor lists and no type".into())),
        Some(other) => return Err(malformed(path, format!("the rope type is {other}, not a name"))),
    };
    let attn = match kind.as_str() {
        // su and longrope: sqrt(1 + ln(scale) / ln(orig)) for a stretched context.
        "su" | "longrope" if scale > 1.0 => {
            (1.0 + crate::kernels::math::ln64(scale) / crate::kernels::math::ln64(orig)).sqrt()
        }
        // yarn: 0.1 * ln(scale) + 1 for a stretched context.
        "yarn" if scale > 1.0 => 0.1 * crate::kernels::math::ln64(scale) + 1.0,
        "su" | "longrope" | "yarn" => 1.0,
        // Any other type the converter refuses.
        other => {
            return Err(unsupported(path, format!("rope type {other:?} with factor lists; the converter refuses it")));
        }
    };
    // The short list is required once there is a long one.
    let short = list("short_factor")?
        .ok_or_else(|| malformed(path, "rope_scaling has long_factor and no short_factor".into()))?;
    // Both lists must have one value per rotated pair; Python compares with rope_dims / 2 as a float, so an
    // odd rope_dims never passes.
    if long.len() != short.len() || !rope_dims.is_multiple_of(2) || long.len() != (rope_dims / 2) as usize {
        return Err(malformed(
            path,
            format!(
                "long_factor has {} values and short_factor {}; each must have {rope_dims} / 2",
                long.len(),
                short.len()
            ),
        ));
    }
    Ok(Some(Phi3RopeFactors { attn_factor: attn as f32, long, short }))
}

/// Readers of one config.json value, for the class rows below, with the converter's failures as errors.
struct Hparams<'a> {
    dict: &'a Map<String, Value>,
    path: &'a Path,
}

impl Hparams<'_> {
    /// `hparams[name]`: KeyError when absent.
    fn required(&self, name: &str) -> Result<&Value> {
        self.dict.get(name).ok_or_else(|| malformed(self.path, format!("{name} is missing; the converter fails here")))
    }
    /// `hparams.get(name)`, with null as absent.
    fn get(&self, name: &str) -> Option<&Value> {
        not_none(self.dict.get(name))
    }
    fn u32_of(&self, name: &str, value: &Value) -> Result<TypedValue> {
        value
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(TypedValue::U32)
            .ok_or_else(|| malformed(self.path, format!("{name} is {value}, not a count that fits 32 bits")))
    }
    fn f32_of(&self, name: &str, value: &Value) -> Result<TypedValue> {
        value
            .as_f64()
            .map(|v| TypedValue::F32(v as f32))
            .ok_or_else(|| malformed(self.path, format!("{name} is {value}, not a number")))
    }
    fn count(&self, name: &str) -> Result<u64> {
        let value = self.required(name)?;
        value.as_u64().ok_or_else(|| malformed(self.path, format!("{name} is {value}, not a count")))
    }
    /// `layer_types` as strings, one per block.
    fn layer_types(&self) -> Result<Vec<&str>> {
        let types = self.required("layer_types")?;
        types
            .as_array()
            .and_then(|types| types.iter().map(Value::as_str).collect::<Option<Vec<_>>>())
            .ok_or_else(|| malformed(self.path, "layer_types is not a list of strings".into()))
    }
}

/// Python's truth value of a config value: absent, null, false, 0 and 0.0 are false.
fn truthy(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    })
}

/// The keys GraniteModel.set_gguf_parameters writes beyond LlamaModel's.
///
/// `vocab_size` and `rope.dimension_count` are LlamaModel's keys, written by the caller from the dict without
/// head_dim.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/granite.py GraniteModel.set_gguf_parameters
pub(super) fn granite_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    // Granite's four multipliers become scale keys, each written only when it is set and not 0.
    for (key, name) in [
        ("attention.scale", "attention_multiplier"),
        ("embedding_scale", "embedding_multiplier"),
        ("residual_scale", "residual_multiplier"),
        ("logit_scale", "logits_scaling"),
    ] {
        if let Some(value) = truthy(dict.get(name)) {
            metadata.insert(format!("granite.{key}"), h.f32_of(name, value)?);
        }
    }
    // Granite 4 Vision's text model (spatial_target_layers or deepstack_layer_map set) gets a deepstack mapping
    // key. DECISION: refused; tenslib runs the text models, and has no graph for the vision model that reads the
    // key. The test is the converter's: either value set and not empty (null or [] is a text model).
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/granite.py GraniteModel.set_gguf_parameters
    if truthy(dict.get("spatial_target_layers")).is_some() || truthy(dict.get("deepstack_layer_map")).is_some() {
        return Err(unsupported(
            path,
            "this is a Granite 4 Vision checkpoint; tenslib runs Granite's text models only".into(),
        ));
    }
    Ok(())
}

/// The keys LFM3Model.set_gguf_parameters writes beyond the common keys. Unlike LFM2's, its feed-forward width is
/// the common key (intermediate_size) unchanged, and its RoPE bases are the common keys read from RoPE parameters
/// keyed by layer type.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm3.py LFM3Model.set_gguf_parameters
pub(super) fn lfm3_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("lfm3.{name}");
    let types = h.layer_types()?;
    // The K/V head count per block: num_key_value_heads, or 0 for a conv block. The converter puts this list in
    // place of num_key_value_heads before the common keys, which then write it.
    let kv = h.count("num_key_value_heads")?;
    let kv = u32::try_from(kv).map_err(|_| malformed(path, format!("num_key_value_heads {kv} is too large")))?;
    let heads: Vec<u32> = types.iter().map(|t| if *t == "conv" { 0 } else { kv }).collect();
    metadata.insert(
        key("attention.head_count_kv"),
        TypedValue::Array(crate::canonical::ArrayValue::I32(heads.iter().map(|&v| v as i32).collect())),
    );
    // RoPE covers the whole head here (partial rotation is rope_freqs.weight's job); head_dim is required.
    metadata.insert(key("rope.dimension_count"), h.u32_of("head_dim", h.required("head_dim")?)?);
    // One flag per block, true for a sliding_attention block, and the sliding window, which is required.
    let pattern: Vec<bool> = types.iter().map(|t| *t == "sliding_attention").collect();
    metadata.insert(
        key("attention.sliding_window_pattern"),
        TypedValue::Array(crate::canonical::ArrayValue::Bool(pattern)),
    );
    metadata.insert(key("attention.sliding_window"), h.u32_of("sliding_window", h.required("sliding_window")?)?);
    // The short convolution's cache length, required.
    metadata.insert(key("shortconv.l_cache"), h.u32_of("conv_L_cache", h.required("conv_L_cache")?)?);
    Ok(())
}

/// The `rope_freqs.weight` values LFM3Model.generate_extra_tensors writes.
///
/// Partial RoPE in the full-attention blocks is expressed by masking the unrotated frequency pairs: the first
/// `int(partial_rotary_factor * head_dim) // 2` pairs get 1.0 and the rest of the `head_dim / 2` pairs 1e30.
/// The factor is the full-attention one, 1.0 when absent, and the converter asserts that at least one pair and
/// no more than all of them are rotated.
///
/// # Errors
///
/// [`Error::Malformed`] where the converter fails: no `rope_parameters.full_attention` or `head_dim`, a factor
/// that is not a number, or a number of rotated pairs outside `1..=head_dim / 2`.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm3.py LFM3Model.generate_extra_tensors
pub fn lfm3_rope_freqs(dict: &Map<String, Value>, path: &Path) -> Result<Vec<f32>> {
    let h = Hparams { dict, path };
    let full =
        dict.get("rope_parameters").and_then(|p| p.get("full_attention")).and_then(Value::as_object).ok_or_else(
            || malformed(path, "rope_parameters.full_attention is missing; the converter fails here".into()),
        )?;
    let partial = match full.get("partial_rotary_factor") {
        None => 1.0,
        Some(value) => {
            value.as_f64().ok_or_else(|| malformed(path, format!("partial_rotary_factor is {value}, not a number")))?
        }
    };
    let head = h.count("head_dim")?;
    // Python: int(partial * head_dim) // 2, and head_dim // 2.
    if head > 1 << 16 {
        return Err(malformed(path, format!("a head of {head} values")));
    }
    let angles = (partial * head as f64) as u64 / 2;
    let pairs = head / 2;
    if angles == 0 || angles > pairs {
        return Err(malformed(
            path,
            format!("{angles} rotated pairs of {pairs}; the converter asserts 0 < n <= pairs"),
        ));
    }
    Ok([vec![1.0f32; angles as usize], vec![1e30f32; (pairs - angles) as usize]].concat())
}

/// The keys K2HorizonModel.set_gguf_parameters writes beyond the common keys.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/k2_horizon.py K2HorizonModel.set_gguf_parameters
pub(super) fn k2_horizon_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("k2-horizon.{name}");
    // The converter accepts only the softplus attention gate (or none named).
    if let Some(gate) = h.get("attention_gate_func")
        && gate.as_str() != Some("softplus")
    {
        return Err(malformed(path, format!("attention_gate_func is {gate}; the converter raises")));
    }
    // The group norm's group count, 1 when absent, always written.
    let groups = match dict.get("layernorm_num_groups") {
        None => Value::from(1),
        Some(value) => value.clone(),
    };
    metadata.insert(key("attention.group_norm_groups"), h.u32_of("layernorm_num_groups", &groups)?);
    // The rotated part of the head, when rope_head_dim is set.
    if let Some(dim) = h.get("rope_head_dim") {
        metadata.insert(key("rope.dimension_count"), h.u32_of("rope_head_dim", dim)?);
    }
    // The expert and value-expert keys (num_experts > 0; mova_num_experts > 0). DECISION: refused here, before
    // the weights are read, as the model loader refuses those keys: no published model uses them, so there is
    // nothing to check an implementation against.
    let positive = |name: &str| h.get(name).and_then(Value::as_f64).is_some_and(|v| v > 0.0);
    if positive("num_experts") || positive("mova_num_experts") {
        return Err(unsupported(
            path,
            "this K2-Horizon checkpoint has experts or value experts, which tenslib does not run yet".into(),
        ));
    }
    Ok(())
}

/// The keys MellumModel.set_gguf_parameters writes beyond the common keys. YaRN and rope.freq_base_swa are the
/// common keys, read from RoPE parameters keyed by layer type.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/mellum.py MellumModel.__init__, MellumModel.set_gguf_parameters
pub(super) fn mellum_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("mellum.{name}");
    // The MTP block count comes from num_nextn_predict_layers or num_mtp_layers (0 when neither is set, or with
    // --no-mtp). DECISION: a checkpoint with MTP blocks is refused: the converter renames them in its tensor
    // filter, which the name table here does not follow, and tenslib does not run them.
    let mtp = find_hparam(dict, &["num_nextn_predict_layers", "num_mtp_layers"]).and_then(Value::as_u64).unwrap_or(0);
    if mtp > 0 {
        return Err(unsupported(
            path,
            format!("this Mellum checkpoint has {mtp} MTP blocks, which tenslib does not read"),
        ));
    }
    // The expert width, when set.
    if let Some(value) = h.get("moe_intermediate_size") {
        metadata.insert(key("expert_feed_forward_length"), h.u32_of("moe_intermediate_size", value)?);
    }
    // The sliding window, when use_sliding_window is true or unset and sliding_window is set, and with it one
    // flag per block, true for a sliding_attention block (no MTP blocks here).
    let use_window = dict.get("use_sliding_window");
    if matches!(use_window, None | Some(Value::Null) | Some(Value::Bool(true)))
        && let Some(window) = h.get("sliding_window")
    {
        metadata.insert(key("attention.sliding_window"), h.u32_of("sliding_window", window)?);
        let pattern: Vec<bool> = h.layer_types()?.iter().map(|t| *t == "sliding_attention").collect();
        metadata.insert(
            key("attention.sliding_window_pattern"),
            TypedValue::Array(crate::canonical::ArrayValue::Bool(pattern)),
        );
    }
    // Whether the chosen experts' weights are normalised, when set.
    if let Some(value) = h.get("norm_topk_prob") {
        let norm =
            value.as_bool().ok_or_else(|| malformed(path, format!("norm_topk_prob is {value}, not true or false")))?;
        metadata.insert(key("expert_weights_norm"), TypedValue::Bool(norm));
    }
    Ok(())
}

/// The keys FlintModel and its base Qwen2MoeModel write beyond the common keys.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/flint.py FlintModel.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2MoeModel.set_gguf_parameters
pub(super) fn flint_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("flint.{name}");
    // Qwen2MoeModel's expert and shared-expert widths, each when set.
    for (name, gguf) in [
        ("moe_intermediate_size", "expert_feed_forward_length"),
        ("shared_expert_intermediate_size", "expert_shared_feed_forward_length"),
    ] {
        if let Some(value) = h.get(name) {
            metadata.insert(key(gguf), h.u32_of(name, value)?);
        }
    }
    // The dense blocks must come first: mlp_only_layers must be exactly 0, 1, ..., n - 1, and n is the count.
    let dense = h
        .required("mlp_only_layers")?
        .as_array()
        .ok_or_else(|| malformed(path, "mlp_only_layers is not a list".into()))?;
    if dense.iter().enumerate().any(|(i, v)| v.as_u64() != Some(i as u64)) {
        return Err(malformed(path, "mlp_only_layers is not 0, 1, ..., n - 1; the converter raises".into()));
    }
    metadata.insert(key("leading_dense_block_count"), h.u32_of("mlp_only_layers", &Value::from(dense.len()))?);
    // The shared expert is as wide as this many routed experts.
    let shared = h.count("shared_expert_intermediate_size")?;
    let expert = h.count("moe_intermediate_size")?;
    if expert == 0 {
        return Err(malformed(path, "moe_intermediate_size is 0; the converter divides by it".into()));
    }
    metadata.insert(key("expert_shared_count"), h.u32_of("expert_shared_count", &Value::from(shared / expert))?);
    // Weight normalisation (required) and a weight scale of 1.
    let norm = h.required("norm_topk_prob")?;
    let norm = norm.as_bool().ok_or_else(|| malformed(path, format!("norm_topk_prob is {norm}, not true or false")))?;
    metadata.insert(key("expert_weights_norm"), TypedValue::Bool(norm));
    metadata.insert(key("expert_weights_scale"), TypedValue::F32(1.0));
    // The sliding window (required) and one flag per block, true for a sliding_attention block.
    metadata.insert(key("attention.sliding_window"), h.u32_of("sliding_window", h.required("sliding_window")?)?);
    let pattern: Vec<bool> = h.layer_types()?.iter().map(|t| *t == "sliding_attention").collect();
    metadata.insert(
        key("attention.sliding_window_pattern"),
        TypedValue::Array(crate::canonical::ArrayValue::Bool(pattern)),
    );
    // One flag per block, false for the blocks no_rope_layer_indices lists, which use no RoPE.
    let blocks = find_hparam(dict, &["n_layers", "num_hidden_layers", "n_layer", "num_layers"])
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(path, "config.json has no layer count".into()))?;
    let no_rope: Vec<u64> = h
        .required("no_rope_layer_indices")?
        .as_array()
        .and_then(|v| v.iter().map(Value::as_u64).collect())
        .ok_or_else(|| malformed(path, "no_rope_layer_indices is not a list of block numbers".into()))?;
    let rope: Vec<bool> = (0..blocks).map(|i| !no_rope.contains(&i)).collect();
    metadata.insert(key("attention.rope_pattern"), TypedValue::Array(crate::canonical::ArrayValue::Bool(rope)));
    Ok(())
}

/// Whether block `bid` of a BailingMoeV3Model checkpoint is a full-attention (MLA) block.
///
/// An MTP block (at or after `n_layer`), the last block of each group of `group` blocks, and every block after
/// the last whole group are full-attention blocks; the others are KDA (linear attention) blocks.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bailingmoe3.py BailingMoeV3Model.is_full_attention
pub(super) fn bailingmoe3_full_attention(bid: u64, n_layer: u64, group: u64) -> bool {
    bid >= n_layer || (bid + 1).is_multiple_of(group) || bid >= n_layer / group * group
}

/// The keys BailingMoeV3Model writes beyond the common keys, and its refusals. The common keys have already
/// written head_count_kv (the scalar 1, as the class sets num_key_value_heads to 1 first), key_length and
/// value_length from head_dim, the expert counts, gating and groups, and rope.freq_base; the keys here replace
/// head_count_kv and key_length.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bailingmoe3.py BailingMoeV3Model.set_gguf_parameters
pub(super) fn bailingmoe3_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("bailingmoe3.{name}");
    // The converter accepts only KDA without LoRA projections, safe KDA gates and head-wise attention gates.
    if h.get("no_kda_lora").and_then(Value::as_bool) != Some(true) {
        return Err(unsupported(path, "no_kda_lora is not true: KDA LoRA projections are not supported".into()));
    }
    let safe_gate = h.required("kda_safe_gate")?;
    if safe_gate.as_bool() != Some(true) {
        return Err(unsupported(path, "kda_safe_gate is not true: non-safe KDA gates are not supported".into()));
    }
    if h.get("gated_attention_proj_granularity_type").and_then(Value::as_str) != Some("head_wise") {
        return Err(unsupported(path, "gated_attention_proj_granularity_type is not 'head_wise'".into()));
    }
    // DECISION: a checkpoint with multi-token-prediction blocks is refused. The converter writes them as blocks
    // after the language blocks (counted in block_count), which this reader would have to rename apart from the
    // language blocks; Ling-3.0-tiny has none, and no graph runs them.
    if let Some(nextn) = h.get("num_nextn_predict_layers").and_then(Value::as_u64).filter(|&v| v > 0) {
        return Err(unsupported(
            path,
            format!("num_nextn_predict_layers is {nextn}: multi-token-prediction blocks are not read from a directory"),
        ));
    }
    let n_layer = h.count("num_hidden_layers")?;
    let group = h.count("layer_group_size")?;
    if group == 0 {
        return Err(malformed(path, "layer_group_size is 0; the converter divides by it".into()));
    }
    // The K/V head count per block, replacing the common key: 1 for a full-attention (MLA) block, 0 for a KDA one.
    let kv: Vec<u32> = (0..n_layer).map(|bid| u32::from(bailingmoe3_full_attention(bid, n_layer, group))).collect();
    metadata.insert(
        key("attention.head_count_kv"),
        TypedValue::Array(crate::canonical::ArrayValue::I32(kv.iter().map(|&v| v as i32).collect())),
    );
    // The keys always written from required config keys, then those with defaults or conditions.
    for (gguf, name) in [
        ("vocab_size", "vocab_size"),
        ("ssm.conv_kernel", "short_conv_kernel_size"),
        ("kda.head_dim", "head_dim"),
        ("attention.kv_lora_rank", "kv_lora_rank"),
        ("rope.dimension_count", "qk_rope_head_dim"),
        ("attention.value_length_mla", "v_head_dim"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_feed_forward_length", "moe_shared_expert_intermediate_size"),
        ("leading_dense_block_count", "first_k_dense_replace"),
    ] {
        metadata.insert(key(gguf), h.u32_of(name, h.required(name)?)?);
    }
    metadata.insert(key("kda.safe_gate"), TypedValue::Bool(true));
    metadata.insert(key("kda.gate_lower_bound"), h.f32_of("kda_lower_bound", h.required("kda_lower_bound")?)?);
    // The query LoRA rank, when set.
    if let Some(rank) = h.get("q_lora_rank") {
        metadata.insert(key("attention.q_lora_rank"), h.u32_of("q_lora_rank", rank)?);
    }
    // The key length of the compressed (MLA) attention replaces the common one (head_dim); key_length_mla is
    // the key length of the decompressed heads.
    let (lora, rope, nope) = (h.count("kv_lora_rank")?, h.count("qk_rope_head_dim")?, h.count("qk_nope_head_dim")?);
    // Sums of counts the converter adds as Python integers: one beyond 64 bits is no GGUF key either.
    let sum = |a: u64, b: u64, name: &str| {
        a.checked_add(b).map(Value::from).ok_or_else(|| malformed(h.path, format!("{name} overflows ({a} + {b})")))
    };
    metadata.insert(key("attention.key_length"), h.u32_of("key_length", &sum(lora, rope, "key_length")?)?);
    metadata.insert(key("attention.key_length_mla"), h.u32_of("key_length_mla", &sum(nope, rope, "key_length_mla")?)?);
    // One shared expert when num_shared_experts is absent.
    let shared = h.get("num_shared_experts").cloned().unwrap_or(Value::from(1));
    metadata.insert(key("expert_shared_count"), h.u32_of("num_shared_experts", &shared)?);
    metadata
        .insert(key("expert_weights_scale"), h.f32_of("routed_scaling_factor", h.required("routed_scaling_factor")?)?);
    let norm = h.required("norm_topk_prob")?;
    let norm = norm.as_bool().ok_or_else(|| malformed(path, format!("norm_topk_prob is {norm}, not true or false")))?;
    metadata.insert(key("expert_weights_norm"), TypedValue::Bool(norm));
    // The SwiGLU clamp limits of the routed and of the shared experts, when their list is set: one per block,
    // null read as 0.0, cut or padded with 0.0 to the block count. A file with a clamp is refused when the model is
    // loaded, as a GGUF file with one is.
    for (gguf, name) in
        [("swiglu_clamp_exp", "expert_swiglu_limit_list"), ("swiglu_clamp_shexp", "share_expert_swiglu_limit_list")]
    {
        if let Some(list) = h.get(name) {
            let list = list.as_array().ok_or_else(|| malformed(path, format!("{name} is not a list")))?;
            let mut values: Vec<f32> =
                list.iter().take(n_layer as usize).map(|v| v.as_f64().map_or(0.0, |v| v as f32)).collect();
            values.resize(n_layer as usize, 0.0);
            metadata.insert(key(gguf), TypedValue::Array(crate::canonical::ArrayValue::F32(values)));
        }
    }
    Ok(())
}

/// The keys HunYuanModel.set_gguf_parameters writes after TextModel's: for NTK-alpha RoPE, the scaled base and, for
/// 'dynamic', the 256K context.
///
/// For the RoPE types 'dynamic' and 'xdrope' (HunYuan's NTK-alpha scaling) the class writes the RoPE base as
/// `rope_theta * alpha ^ (head_dim / (head_dim - 2))`, no scaling type and a factor of 1; for 'dynamic' also an
/// original context and a context of 256K. alpha and rope_theta come from the RoPE parameters (rope_type filled
/// from the config's `type`), 50 and 10000.0 when absent, and head_dim is required. For 'dynamic' the converter
/// asserts a base of 10000 and a max_position_embeddings of 32K or 256K, after the writes, so no file is made.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/hunyuan.py HunYuanModel.set_gguf_parameters
pub(super) fn hunyuan_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let p = rope_parameters(dict, path)?;
    let kind = p.get("rope_type").and_then(Value::as_str);
    if !matches!(kind, Some("dynamic" | "xdrope")) {
        return Ok(());
    }
    let number = |name: &str, default: f64| -> Result<f64> {
        match not_none(p.get(name)) {
            None => Ok(default),
            Some(v) => v.as_f64().ok_or_else(|| malformed(path, format!("rope {name} is {v}, not a number"))),
        }
    };
    let alpha = number("alpha", 50.0)?;
    let base = number("rope_theta", 10000.0)?;
    let dim = dict
        .get("head_dim")
        .and_then(Value::as_f64)
        .ok_or_else(|| malformed(path, "head_dim is missing; the converter fails here".into()))?;
    // gguf-py writes the f64 product as f32.
    let scaled = base * crate::kernels::math::pow64(alpha, dim / (dim - 2.0));
    metadata.insert("hunyuan-dense.rope.freq_base".into(), TypedValue::F32(scaled as f32));
    metadata.insert("hunyuan-dense.rope.scaling.type".into(), TypedValue::String("none".into()));
    metadata.insert("hunyuan-dense.rope.scaling.factor".into(), TypedValue::F32(1.0));
    if kind == Some("dynamic") {
        let context = dict.get("max_position_embeddings").and_then(Value::as_u64);
        if base != 10000.0 || !matches!(context, Some(32768 | 262144)) {
            return Err(malformed(
                path,
                format!(
                    "dynamic NTK RoPE with base {base} and max_position_embeddings {context:?}: the converter asserts \
                     a base of 10000 and a context of 32K or 256K"
                ),
            ));
        }
        metadata.insert("hunyuan-dense.rope.scaling.original_context_length".into(), TypedValue::U32(256 * 1024));
        metadata.insert("hunyuan-dense.context_length".into(), TypedValue::U32(256 * 1024));
    }
    Ok(())
}

/// The keys Qwen2MoeModel.set_gguf_parameters writes after TextModel's (Qwen3MoeModel inherits it unchanged).
///
/// The expert width from moe_intermediate_size and the shared-expert width from shared_expert_intermediate_size,
/// each when set. The converter writes the value as it is (a list would be an array); tenslib takes a count and
/// refuses anything else.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2MoeModel.set_gguf_parameters
pub(super) fn qwen2moe_keys(arch: &str, dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    for (gguf, name) in [
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_feed_forward_length", "shared_expert_intermediate_size"),
    ] {
        if let Some(value) = not_none(dict.get(name)) {
            let v = value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| malformed(path, format!("{name} is {value}, not a count")))?;
            metadata.insert(format!("{arch}.{gguf}"), TypedValue::U32(v));
        }
    }
    Ok(())
}

/// The key Qwen3VLTextModel.set_gguf_parameters writes after Qwen3Model's: the number of DeepStack layers.
///
/// It is always written: the length of the vision config's `deepstack_visual_indexes` (0 when absent). The vision
/// config is `thinker_config.vision_config` when there is a `thinker_config` (omni models), else `vision_config`.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen3vl.py Qwen3VLTextModel.set_gguf_parameters, _vision_config
pub(super) fn qwen3vl_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let vision = match dict.get("thinker_config") {
        Some(thinker) => thinker.get("vision_config"),
        None => dict.get("vision_config"),
    };
    let count = match vision.and_then(|v| v.get("deepstack_visual_indexes")) {
        None => 0,
        Some(Value::Array(indexes)) => indexes.len(),
        Some(other) => return Err(malformed(path, format!("deepstack_visual_indexes is {other}, not a list"))),
    };
    let count = u32::try_from(count).map_err(|_| malformed(path, "too many deepstack_visual_indexes".into()))?;
    metadata.insert("qwen3vl.n_deepstack_layers".into(), TypedValue::U32(count));
    Ok(())
}

/// The keys GptOssModel.set_gguf_parameters writes after TextModel's.
///
/// The sliding window and the expert width (from intermediate_size), both always written and both required.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gpt_oss.py GptOssModel.set_gguf_parameters
pub(super) fn gpt_oss_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    for (key, name) in
        [("attention.sliding_window", "sliding_window"), ("expert_feed_forward_length", "intermediate_size")]
    {
        let value = not_none(dict.get(name))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a count; the converter fails here")))?;
        metadata.insert(format!("gpt-oss.{key}"), TypedValue::U32(value));
    }
    Ok(())
}

/// The keys DeepseekV2Model.set_gguf_parameters writes after TextModel's (and Glm4MoeLiteModel's one more).
///
/// - The leading dense blocks: first_k_dense_replace when set; otherwise every block of a model without routed
///   experts, and none of one with them.
/// - vocab_size, the query LoRA rank when set, and the key-value LoRA rank (512 when absent).
/// - The attention is written as compressed (MLA): key_length is the key-value LoRA rank plus the RoPE part of
///   the head, value_length the LoRA rank, and the `_mla` lengths those of the decompressed heads.
/// - The expert width (moe_intermediate_size, else intermediate_size), the routed expert count when set, the
///   shared expert count (0 when absent), the routed weights' scale when set, weight normalisation when it is
///   true, and the RoPE dimension count (qk_rope_head_dim).
/// - The YaRN log multiplier, 0.1 times the RoPE parameters' mscale_all_dim, when that is set.
/// - For Glm4MoeLiteModel, the MTP block count when there are MTP blocks.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV2Model.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/glm.py Glm4MoeLiteModel.set_gguf_parameters
pub(super) fn deepseek2_keys(
    dict: &Map<String, Value>,
    class: &str,
    path: &Path,
    metadata: &mut Metadata,
) -> Result<()> {
    let get = |name: &str| not_none(dict.get(name));
    let count = |name: &str, value: Option<&Value>| -> Result<u32> {
        value
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a count; the converter fails here")))
    };
    let key = |name: &str| format!("deepseek2.{name}");
    let has_moe = get("n_routed_experts").is_some();
    let dense = match get("first_k_dense_replace") {
        Some(v) => count("first_k_dense_replace", Some(v))?,
        None if has_moe => 0,
        None => count("num_hidden_layers", get("num_hidden_layers"))?,
    };
    metadata.insert(key("leading_dense_block_count"), TypedValue::U32(dense));
    metadata.insert(key("vocab_size"), TypedValue::U32(count("vocab_size", get("vocab_size"))?));
    if let Some(rank) = get("q_lora_rank") {
        metadata.insert(key("attention.q_lora_rank"), TypedValue::U32(count("q_lora_rank", Some(rank))?));
    }
    let kv_lora = match get("kv_lora_rank") {
        Some(v) => count("kv_lora_rank", Some(v))?,
        None => 512,
    };
    let rope = count("qk_rope_head_dim", get("qk_rope_head_dim"))?;
    let nope = count("qk_nope_head_dim", get("qk_nope_head_dim"))?;
    metadata.insert(key("attention.kv_lora_rank"), TypedValue::U32(kv_lora));
    metadata.insert(key("attention.key_length"), TypedValue::U32(kv_lora + rope));
    metadata.insert(key("attention.value_length"), TypedValue::U32(kv_lora));
    metadata.insert(key("attention.key_length_mla"), TypedValue::U32(nope + rope));
    metadata.insert(key("attention.value_length_mla"), TypedValue::U32(count("v_head_dim", get("v_head_dim"))?));
    let moe_ff = find_hparam(dict, &["moe_intermediate_size", "intermediate_size"]);
    metadata.insert(key("expert_feed_forward_length"), TypedValue::U32(count("moe_intermediate_size", moe_ff)?));
    if let Some(n) = get("n_routed_experts") {
        metadata.insert(key("expert_count"), TypedValue::U32(count("n_routed_experts", Some(n))?));
    }
    let shared = match get("n_shared_experts") {
        Some(v) => count("n_shared_experts", Some(v))?,
        None => 0,
    };
    metadata.insert(key("expert_shared_count"), TypedValue::U32(shared));
    if let Some(scale) = get("routed_scaling_factor").and_then(Value::as_f64) {
        metadata.insert(key("expert_weights_scale"), TypedValue::F32(scale as f32));
    }
    if get("norm_topk_prob").and_then(Value::as_bool) == Some(true) {
        metadata.insert(key("expert_weights_norm"), TypedValue::Bool(true));
    }
    metadata.insert(key("rope.dimension_count"), TypedValue::U32(rope));
    // The converter's RoPE parameters: rope_parameters when present, else rope_scaling; null counts as none.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.__init__
    let rope_parameters = match dict.get("rope_parameters") {
        Some(given) => not_none(Some(given)),
        None => not_none(dict.get("rope_scaling")),
    };
    if let Some(mscale_all) = rope_parameters.and_then(|p| not_none(p.get("mscale_all_dim"))).and_then(Value::as_f64) {
        metadata.insert(key("rope.scaling.yarn_log_multiplier"), TypedValue::F32((0.1 * mscale_all) as f32));
    }
    if class == "Glm4MoeLiteModel" {
        // Without MTP layers (or with --no-mtp) the converter skips them and writes no count.
        if let Some(n) = get("num_nextn_predict_layers").and_then(Value::as_u64).filter(|&n| n > 0) {
            let n = u32::try_from(n)
                .map_err(|_| malformed(path, "num_nextn_predict_layers does not fit 32 bits".into()))?;
            metadata.insert(key("nextn_predict_layers"), TypedValue::U32(n));
        }
    }
    Ok(())
}

/// The keys Inkling2Model.set_gguf_parameters and Inkling2LoopModel.set_gguf_parameters write, after TextModel's.
///
/// Before the common keys, the class makes the head and K/V head counts per block: a sliding block takes
/// `swa_num_attention_heads` (and `swa_num_key_value_heads`) when set, the others the plain counts. Which blocks
/// slide comes from layer_types (`hybrid_sliding`) or, without it, from local_layer_ids. The checks below (q_bias,
/// o_bias, n_shared_experts, use_value_norm_no_gamma, attn_res_normalize_values, scoring_func) refuse what the
/// converter refuses.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2Model.__init__, Inkling2Model.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2LoopModel.__init__
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2LoopModel.set_gguf_parameters
pub(super) fn inkling2_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    use crate::canonical::ArrayValue;
    let get = |name: &str| not_none(dict.get(name));
    let fail = |name: &str| malformed(path, format!("{name} is missing or not a number; the converter fails here"));
    let count = |name: &str| -> Result<u32> {
        get(name).and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| fail(name))
    };
    let float =
        |name: &str| -> Result<f32> { get(name).and_then(Value::as_f64).map(|v| v as f32).ok_or_else(|| fail(name)) };
    let key = |name: &str| format!("inkling2_loop.{name}");
    for (name, default) in [
        ("q_bias", Value::Bool(false)),
        ("o_bias", Value::Bool(false)),
        ("n_shared_experts", Value::from(0)),
        ("use_value_norm_no_gamma", Value::Bool(true)),
        ("attn_res_normalize_values", Value::Bool(true)),
        ("scoring_func", Value::from("sigmoid")),
    ] {
        if let Some(value) = dict.get(name)
            && *value != default
        {
            return Err(unsupported(path, format!("Inkling-2 with {name} {value}, which the converter refuses")));
        }
    }
    let n_layer = count("num_hidden_layers")? as usize;
    let is_swa: Vec<bool> = match get("layer_types").and_then(Value::as_array) {
        Some(types) => types.iter().map(|t| t.as_str() == Some("hybrid_sliding")).collect(),
        None => {
            let local: Vec<u64> = get("local_layer_ids")
                .and_then(Value::as_array)
                .ok_or_else(|| fail("local_layer_ids"))?
                .iter()
                .filter_map(Value::as_u64)
                .collect();
            (0..n_layer as u64).map(|i| local.contains(&i)).collect()
        }
    };
    if is_swa.len() != n_layer {
        return Err(malformed(
            path,
            "layer_types does not have a type for every block; the converter fails here".into(),
        ));
    }
    let per_block = |swa_name: &str, name: &str| -> Result<TypedValue> {
        let (all, swa) = (count(name)?, get(swa_name).map_or_else(|| count(name), |_| count(swa_name))?);
        Ok(TypedValue::Array(ArrayValue::I32(is_swa.iter().map(|&s| if s { swa } else { all } as i32).collect())))
    };
    metadata.insert(key("attention.head_count"), per_block("swa_num_attention_heads", "num_attention_heads")?);
    metadata.insert(key("attention.head_count_kv"), per_block("swa_num_key_value_heads", "num_key_value_heads")?);
    metadata.insert(key("vocab_size"), TypedValue::U32(count("vocab_size")?));
    metadata.insert(key("vocab_size_unpadded"), TypedValue::U32(count("unpadded_vocab_size")?));
    let ff =
        find_hparam(dict, &["moe_intermediate_size", "intermediate_size"]).ok_or_else(|| fail("intermediate_size"))?;
    let ff = ff.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| fail("intermediate_size"))?;
    metadata.insert(key("expert_feed_forward_length"), TypedValue::U32(ff));
    let swa_d = if get("swa_head_dim").is_some() { count("swa_head_dim")? } else { count("head_dim")? };
    metadata.insert(key("attention.key_length_swa"), TypedValue::U32(swa_d));
    metadata.insert(key("attention.value_length_swa"), TypedValue::U32(swa_d));
    metadata.insert(key("rope.dimension_count"), TypedValue::U32(0));
    metadata.insert(key("attention.sliding_window"), TypedValue::U32(count("sliding_window_size")?));
    metadata.insert(key("attention.sliding_window_pattern"), TypedValue::Array(ArrayValue::Bool(is_swa.clone())));
    let conv =
        find_hparam(dict, &["conv_kernel_size", "sconv_kernel_size"]).ok_or_else(|| fail("sconv_kernel_size"))?;
    let conv = conv.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| fail("sconv_kernel_size"))?;
    metadata.insert(key("shortconv.l_cache"), TypedValue::U32(conv));
    metadata.insert(key("expert_weights_scale"), TypedValue::F32(float("route_scale")?));
    metadata.insert(key("activation.situ_beta"), TypedValue::F32(float("mlp_gate_softcap")?));
    metadata.insert(key("activation.situ_linear_beta"), TypedValue::F32(float("mlp_up_softcap")?));
    metadata.insert(key("attn_res.block_size"), TypedValue::U32(count("n_layers_per_attn_res_block")?));
    metadata.insert(key("final_logit_softcapping"), TypedValue::F32(float("final_logit_softcapping")?));
    metadata.insert(key("attention.relative_length"), TypedValue::U32(count("d_rel")?));
    metadata.insert(key("attention.relative_extent"), TypedValue::U32(count("rel_extent")?));
    metadata.insert(key("attention.qk_clip"), TypedValue::F32(float("qk_l2_clip_threshold")?));
    metadata.insert(key("attention.relative_clip"), TypedValue::F32(float("rel_l2_clip_threshold")?));
    metadata.insert(key("attention.log_scale_floor"), TypedValue::U32(count("log_scaling_n_floor")?));
    metadata.insert(key("attention.log_scale_alpha"), TypedValue::F32(float("log_scaling_alpha")?));
    // Inkling2LoopModel's five loop keys, from the required loop_config.
    let lp = get("loop_config").and_then(Value::as_object).ok_or_else(|| fail("loop_config"))?;
    let loop_count = |name: &str| -> Result<u32> {
        lp.get(name)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| fail(&format!("loop_config.{name}")))
    };
    metadata.insert(key("loop.start"), TypedValue::U32(loop_count("core_start")?));
    metadata.insert(key("loop.end"), TypedValue::U32(loop_count("core_end")?));
    metadata.insert(key("loop.count"), TypedValue::U32(loop_count("num_passes")?));
    metadata.insert(key("loop.gate_rank"), TypedValue::U32(loop_count("gate_rank")?));
    let varying = lp.get("is_varloop").and_then(Value::as_bool).ok_or_else(|| fail("loop_config.is_varloop"))?;
    metadata.insert(key("loop.varying"), TypedValue::Bool(varying));
    Ok(())
}

/// The keys DeepseekV4Model.set_gguf_parameters writes after TextModel's (and DeepseekV41Model's share of them: `v41`).
///
/// All are always written: the RoPE dimension count (qk_rope_head_dim), the query LoRA rank, the sliding window,
/// the expert width, the shared expert count, the routed weights' scale and normalisation, the SwiGLU clamps
/// (swiglu_limit repeated once per block), the indexer's head count, key length and top k, the output group count
/// and LoRA rank, the compression ratios (a list of Python ints, so INT32), the compressed RoPE base, the
/// hyper-connection count, Sinkhorn iterations and epsilon, and the hash-routed layer count (0 when absent, as
/// DeepseekV41Model sets it). Only deepseek4 also writes embedding_length_out, hidden_size times hc_mult.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV4Model.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model.__init__: num_hash_layers defaults to 0
pub(super) fn deepseek4_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata, v41: bool) -> Result<()> {
    let arch = if v41 { "deepseek41" } else { "deepseek4" };
    let key = |name: &str| format!("{arch}.{name}");
    let get = |name: &str| not_none(dict.get(name));
    let count = |name: &str| -> Result<u32> {
        get(name)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a count; the converter fails here")))
    };
    let float = |name: &str| -> Result<f32> {
        get(name)
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a number; the converter fails here")))
    };
    for (gguf, hf) in [
        ("rope.dimension_count", "qk_rope_head_dim"),
        ("attention.q_lora_rank", "q_lora_rank"),
        ("attention.sliding_window", "sliding_window"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_count", "n_shared_experts"),
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("attention.output_group_count", "o_groups"),
        ("attention.output_lora_rank", "o_lora_rank"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"),
    ] {
        metadata.insert(key(gguf), TypedValue::U32(count(hf)?));
    }
    metadata.insert(key("expert_weights_scale"), TypedValue::F32(float("routed_scaling_factor")?));
    let norm = get("norm_topk_prob")
        .and_then(Value::as_bool)
        .ok_or_else(|| malformed(path, "norm_topk_prob is missing; the converter fails here".into()))?;
    metadata.insert(key("expert_weights_norm"), TypedValue::Bool(norm));
    let blocks = count("num_hidden_layers")? as usize;
    let limit = float("swiglu_limit")?;
    for name in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        metadata.insert(key(name), TypedValue::Array(crate::canonical::ArrayValue::F32(vec![limit; blocks])));
    }
    let ratios: Vec<i32> = get("compress_ratios")
        .and_then(Value::as_array)
        .and_then(|a| a.iter().map(|v| v.as_i64().and_then(|v| i32::try_from(v).ok())).collect())
        .ok_or_else(|| malformed(path, "compress_ratios is missing or not a list of integers".into()))?;
    metadata.insert(key("attention.compress_ratios"), TypedValue::Array(crate::canonical::ArrayValue::I32(ratios)));
    metadata.insert(key("attention.compress_rope_freq_base"), TypedValue::F32(float("compress_rope_theta")?));
    metadata.insert(key("hyper_connection.epsilon"), TypedValue::F32(float("hc_eps")?));
    let hash = if get("num_hash_layers").is_none() { 0 } else { count("num_hash_layers")? };
    metadata.insert(key("hash_layer_count"), TypedValue::U32(hash));
    if !v41 {
        metadata.insert(key("embedding_length_out"), TypedValue::U32(count("hidden_size")? * count("hc_mult")?));
    }
    Ok(())
}

/// The keys Glm5NextModel.set_gguf_parameters writes after TextModel's.
///
/// The K/V head count per block replaces the common key: 0 for a linear_attention block, 1 for the others and for
/// each MTP block. Then vocab_size, a layer norm epsilon of 1e-6 (a constant, for the indexer's LayerNorm), the MTP
/// block count when MTP blocks are kept and there are some, the KDA sizes from linear_attn_config, the latent
/// attention's sizes, the indexer's, the hyper-connections', the leading dense blocks, the experts', and the SwiGLU
/// limits when swiglu_limit is set. The class takes head_dim out of the config first, so the common keys hold no
/// key or value length from it.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/glm.py Glm5NextModel.__init__, Glm5NextModel.set_gguf_parameters
pub(super) fn glm5_next_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let key = |name: &str| format!("glm5-next.{name}");
    let get = |name: &str| not_none(dict.get(name));
    let as_count = |name: &str, v: Option<&Value>| -> Result<u32> {
        v.and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a count; the converter fails here")))
    };
    let count = |name: &str| as_count(name, get(name));
    let float = |name: &str, v: Option<&Value>| -> Result<f32> {
        v.and_then(Value::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| malformed(path, format!("{name} is missing or not a number; the converter fails here")))
    };
    // The base wrote key_length / value_length from head_dim, which this class pops first.
    metadata.remove(&key("attention.key_length"));
    metadata.remove(&key("attention.value_length"));
    let layer_types = get("layer_types")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed(path, "layer_types is missing; the converter fails here".into()))?;
    let nextn = get("num_nextn_predict_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
    let mut kv: Vec<i32> =
        layer_types.iter().map(|t| if t.as_str() == Some("linear_attention") { 0 } else { 1 }).collect();
    kv.extend(std::iter::repeat_n(1, nextn));
    metadata.insert(key("attention.head_count_kv"), TypedValue::Array(crate::canonical::ArrayValue::I32(kv)));
    metadata.insert(key("vocab_size"), TypedValue::U32(count("vocab_size")?));
    metadata.insert(key("attention.layer_norm_epsilon"), TypedValue::F32(1e-6));
    if nextn > 0 {
        metadata.insert(key("nextn_predict_layers"), TypedValue::U32(nextn as u32));
    }
    let linear = get("linear_attn_config")
        .and_then(Value::as_object)
        .ok_or_else(|| malformed(path, "linear_attn_config is missing; the converter fails here".into()))?;
    metadata.insert(
        key("ssm.conv_kernel"),
        TypedValue::U32(as_count("short_conv_kernel_size", linear.get("short_conv_kernel_size"))?),
    );
    metadata.insert(key("kda.head_dim"), TypedValue::U32(as_count("head_dim", linear.get("head_dim"))?));
    if let Some(lb) = not_none(linear.get("gate_lower_bound")) {
        metadata.insert(key("kda.gate_lower_bound"), TypedValue::F32(float("gate_lower_bound", Some(lb))?));
    }
    let (kv_lora, rope, nope) = (count("kv_lora_rank")?, count("qk_rope_head_dim")?, count("qk_nope_head_dim")?);
    metadata.insert(key("attention.q_lora_rank"), TypedValue::U32(count("q_lora_rank")?));
    metadata.insert(key("attention.kv_lora_rank"), TypedValue::U32(kv_lora));
    metadata.insert(key("rope.dimension_count"), TypedValue::U32(rope));
    metadata.insert(key("attention.key_length"), TypedValue::U32(kv_lora + rope));
    metadata.insert(key("attention.value_length"), TypedValue::U32(kv_lora));
    metadata.insert(key("attention.key_length_mla"), TypedValue::U32(nope + rope));
    metadata.insert(key("attention.value_length_mla"), TypedValue::U32(count("v_head_dim")?));
    for (gguf, hf) in [
        ("attention.indexer.head_count", "index_n_heads"),
        ("attention.indexer.key_length", "index_head_dim"),
        ("attention.indexer.top_k", "index_topk"),
        ("attention.indexer.kpool", "index_kpool"),
        ("hyper_connection.count", "hc_mult"),
        ("hyper_connection.sinkhorn_iterations", "hc_sinkhorn_iters"),
        ("leading_dense_block_count", "first_k_dense_replace"),
        ("expert_feed_forward_length", "moe_intermediate_size"),
        ("expert_shared_count", "n_shared_experts"),
    ] {
        metadata.insert(key(gguf), TypedValue::U32(count(hf)?));
    }
    let tail = get("index_kpool_always_select_tail").and_then(Value::as_bool).unwrap_or(true);
    metadata.insert(key("attention.indexer.kpool_select_tail"), TypedValue::Bool(tail));
    if let Some(types) = get("indexer_types").and_then(Value::as_array) {
        let flags = types.iter().map(|t| t.as_str() == Some("full")).collect();
        metadata.insert(key("attention.indexer.types"), TypedValue::Array(crate::canonical::ArrayValue::Bool(flags)));
    }
    metadata.insert(key("hyper_connection.epsilon"), TypedValue::F32(float("hc_eps", get("hc_eps"))?));
    metadata.insert(
        key("expert_weights_scale"),
        TypedValue::F32(float("routed_scaling_factor", get("routed_scaling_factor"))?),
    );
    let norm = get("norm_topk_prob")
        .and_then(Value::as_bool)
        .ok_or_else(|| malformed(path, "norm_topk_prob is missing; the converter fails here".into()))?;
    metadata.insert(key("expert_weights_norm"), TypedValue::Bool(norm));
    if let Some(limit) = get("swiglu_limit") {
        let blocks = count("num_hidden_layers")? as usize + nextn;
        let limit = float("swiglu_limit", Some(limit))?;
        for name in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
            metadata.insert(key(name), TypedValue::Array(crate::canonical::ArrayValue::F32(vec![limit; blocks])));
        }
    }
    Ok(())
}

/// The keys DeepseekV41Model.set_gguf_parameters writes: DeepseekV4Model's (without embedding_length_out), then its
/// sources, candidate blocks and Engram.
///
/// The K/V and indexer source layers are arrays of u32; the candidate keys are written when
/// candidate_source_layer_id is 0 or more; the ple.* and engram.* keys when engram_layer_ids is not empty, computed
/// as in `engram.rs`. A gate_temp other than 1 is refused, and the converter checks that each layer's table sizes
/// sum to its engram_num_embeddings entry and that the token map has vocab_size entries and
/// engram_compressed_vocab_size distinct values.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model.__init__
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model.set_gguf_parameters
pub(super) fn deepseek41_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    deepseek4_keys(dict, path, metadata, true)?;
    let key = |name: &str| format!("deepseek41.{name}");
    let get = |name: &str| not_none(dict.get(name));
    let list = |name: &str| -> Result<Vec<u64>> {
        get(name).and_then(Value::as_array).and_then(|a| a.iter().map(Value::as_u64).collect()).ok_or_else(|| {
            malformed(path, format!("{name} is missing or not a list of counts; the converter fails here"))
        })
    };
    let count = |name: &str| -> Result<u64> {
        get(name).and_then(Value::as_u64).ok_or_else(|| malformed(path, format!("{name} is missing or not a count")))
    };
    if let Some(t) = get("gate_temp").and_then(Value::as_f64).filter(|&t| t != 1.0) {
        return Err(unsupported(path, format!("gate_temp is {t}; DeepseekV41Model refuses any other than 1")));
    }
    let u32s = |v: Vec<u64>| crate::canonical::ArrayValue::U32(v.into_iter().map(|x| x as u32).collect());
    metadata.insert(key("attention.kv_source_layers"), TypedValue::Array(u32s(list("kv_source_layer_ids")?)));
    metadata.insert(key("attention.indexer.source_layers"), TypedValue::Array(u32s(list("index_source_layer_ids")?)));
    if let Some(c) = get("candidate_source_layer_id").and_then(Value::as_i64).filter(|&c| c >= 0) {
        metadata.insert(key("attention.indexer.candidate_source_layer"), TypedValue::I32(c as i32));
        metadata.insert(
            key("attention.indexer.candidate_top_k_blocks"),
            TypedValue::U32(count("candidate_topk_blocks")? as u32),
        );
        metadata.insert(
            key("attention.indexer.candidate_block_size"),
            TypedValue::U32(count("candidate_block_size")? as u32),
        );
    }
    let layers = match get("engram_layer_ids") {
        Some(_) => list("engram_layer_ids")?,
        None => Vec::new(),
    };
    if layers.is_empty() {
        return Ok(());
    }
    let (ngram, heads, vocab) =
        (count("engram_max_ngram_size")? as usize, count("engram_n_heads")? as usize, count("engram_vocab_size")?);
    let sizes = super::engram::sizes(layers.len(), ngram, heads, vocab);
    let per = sizes.len() / layers.len();
    let sums: Vec<u64> = sizes.chunks(per.max(1)).map(|c| c.iter().sum()).collect();
    if get("engram_num_embeddings").is_some() && sums != list("engram_num_embeddings")? {
        return Err(malformed(path, format!("the Engram tables' sizes sum to {sums:?}, not engram_num_embeddings")));
    }
    let root = path.parent().unwrap_or(Path::new("."));
    let (map, compressed) = super::engram::token_map(root)?;
    if let Some(v) = get("vocab_size").and_then(Value::as_u64).filter(|&v| v as usize != map.len()) {
        return Err(malformed(path, format!("the Engram token map has {} entries, not vocab_size {v}", map.len())));
    }
    if let Some(c) = get("engram_compressed_vocab_size").and_then(Value::as_u64).filter(|&c| c != compressed) {
        return Err(malformed(
            path,
            format!("the Engram token map has {compressed} ids, not engram_compressed_vocab_size {c}"),
        ));
    }
    let pad = count("engram_pad_token_id")?;
    let u64s = crate::canonical::ArrayValue::U64;
    metadata.insert(key("ple.layers"), TypedValue::Array(u32s(layers.clone())));
    metadata.insert(key("ple.ngram_size"), TypedValue::U32(ngram as u32));
    metadata.insert(key("ple.heads_per_ngram"), TypedValue::U32(heads as u32));
    metadata.insert(key("embedding_length_per_layer_input"), TypedValue::U32(count("engram_head_dim")? as u32));
    metadata.insert(
        key("ple.layer_multipliers"),
        TypedValue::Array(u64s(super::engram::multipliers(&layers, ngram, compressed))),
    );
    metadata.insert(key("ple.head_offsets"), TypedValue::Array(u64s(super::engram::offsets(&sizes))));
    metadata.insert(key("ple.head_vocab_sizes"), TypedValue::Array(u64s(sizes)));
    metadata.insert(key("engram.pad_token_id"), TypedValue::U32(pad as u32));
    metadata.insert(key("engram.token_map"), TypedValue::Array(crate::canonical::ArrayValue::I32(map)));
    Ok(())
}

/// The keys MuseGlimmerModel writes after TextModel's: the final soft cap, `logit_scale` from `output_multiplier`
/// (the logits' multiplier), the sliding window, and one flag per block, true for a `sliding_attention` block.
// UPSTREAM llama.cpp a9d9b7e28652 conversion/muse_glimmer.py MuseGlimmerModel.set_gguf_parameters
pub(super) fn muse_glimmer_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("muse-glimmer.{name}");
    let cap = h.required("final_logit_softcapping")?;
    metadata.insert(key("final_logit_softcapping"), h.f32_of("final_logit_softcapping", cap)?);
    let scale = h.required("output_multiplier")?;
    metadata.insert(key("logit_scale"), h.f32_of("output_multiplier", scale)?);
    let window = h.required("sliding_window")?;
    metadata.insert(key("attention.sliding_window"), h.u32_of("sliding_window", window)?);
    let pattern: Vec<bool> = h.layer_types()?.iter().map(|t| *t == "sliding_attention").collect();
    metadata.insert(
        key("attention.sliding_window_pattern"),
        TypedValue::Array(crate::canonical::ArrayValue::Bool(pattern)),
    );
    Ok(())
}

/// The keys NemotronHModel writes (with GraniteHybridModel's, which it builds on), read as with --no-mtp: the Mamba-2
/// sizes, per block its key/value heads (attention blocks) and feed-forward width (feed-forward blocks), the head size,
/// and the experts' keys. A block's kind is from `hybrid_override_pattern` (`M` Mamba-2, `*` attention, `E` experts,
/// `-` a dense feed-forward) or `layers_block_type` ("mamba", "attention", "moe").
// UPSTREAM llama.cpp a9d9b7e28652 conversion/nemotron.py NemotronHModel.__init__, NemotronHModel.set_gguf_parameters
// UPSTREAM llama.cpp a9d9b7e28652 conversion/granite.py GraniteHybridModel.__init__, GraniteHybridModel.set_gguf_parameters
pub(super) fn nemotron_h_keys(dict: &Map<String, Value>, path: &Path, metadata: &mut Metadata) -> Result<()> {
    let h = Hparams { dict, path };
    let key = |name: &str| format!("nemotron_h_moe.{name}");
    let number = |names: &[&str]| -> Result<u64> {
        find_hparam(dict, names)
            .and_then(Value::as_u64)
            .ok_or_else(|| malformed(path, format!("config.json has none of {names:?}")))
    };
    let u32_key = |v: u64| TypedValue::U32(v as u32);
    // The kinds of the blocks.
    let kinds: Vec<char> = match (dict.get("hybrid_override_pattern"), dict.get("layers_block_type")) {
        (Some(Value::String(p)), _) => p.chars().collect(),
        (_, Some(Value::Array(types))) => types
            .iter()
            .map(|t| match t.as_str() {
                Some("mamba" | "linear_attention") => Ok('M'),
                Some("attention" | "full_attention") => Ok('*'),
                Some("moe") => Ok('E'),
                Some("mlp") => Ok('-'),
                _ => Err(malformed(path, format!("layers_block_type has {t}"))),
            })
            .collect::<Result<_>>()?,
        _ => return Err(malformed(path, "config.json has no hybrid_override_pattern or layers_block_type".into())),
    };
    let moe = dict.contains_key("num_experts_per_tok");
    let mlp = if moe { 'E' } else { '-' };
    // The Mamba-2 sizes: the heads (mamba_num_heads) times their size (mamba_head_dim) is the inner size.
    let heads = number(&["mamba_num_heads", "num_heads"])?;
    let head_size = number(&["mamba_head_dim", "hidden_size", "d_model"])?;
    metadata.insert(key("ssm.conv_kernel"), u32_key(number(&["conv_kernel", "d_conv", "mamba_conv_kernel"])?));
    metadata.insert(
        key("ssm.state_size"),
        u32_key(number(&["state_size", "d_state", "state_dim", "ssm_state_size", "mamba_state_size"])?),
    );
    metadata.insert(key("ssm.group_count"), u32_key(number(&["n_groups", "num_groups", "mamba_n_groups"])?));
    metadata.insert(key("ssm.inner_size"), u32_key(heads * head_size));
    metadata.insert(key("ssm.time_step_rank"), u32_key(heads));
    // Per block: the key/value heads of an attention block, the feed-forward width of a feed-forward block.
    let kv = number(&["num_key_value_heads", "n_head_kv"])?;
    let ff = if moe {
        number(&["moe_intermediate_size"])?
    } else {
        number(&["intermediate_size", "n_inner", "hidden_dim"])?
    };
    // Python ints in a list: written as INT32.
    let per_block = |of: char, value: u64| -> TypedValue {
        TypedValue::Array(crate::canonical::ArrayValue::I32(
            kinds.iter().map(|&k| if k == of { value as i32 } else { 0 }).collect(),
        ))
    };
    metadata.insert(key("attention.head_count_kv"), per_block('*', kv));
    metadata.insert(key("feed_forward_length"), per_block(mlp, ff));
    // The head size, of keys and of values.
    let head_dim = number(&["head_dim", "attention_head_dim"])?;
    metadata.insert(key("attention.key_length"), u32_key(head_dim));
    metadata.insert(key("attention.value_length"), u32_key(head_dim));
    // rope.dimension_count: GraniteModel drops head_dim from the config, so LlamaModel writes hidden_size //
    // num_attention_heads (84 for Lightning, whose heads have 128 values); attn_rotary_emb, where the config has it,
    // is written after and wins. No block rotates, so the value is not used.
    // UPSTREAM llama.cpp a9d9b7e28652 conversion/granite.py GraniteModel.__init__: head_dim popped
    // UPSTREAM llama.cpp a9d9b7e28652 conversion/llama.py LlamaModel.set_gguf_parameters: vocab_size, rope_dim
    let rope = match h.get("attn_rotary_emb").filter(|v| !v.is_null()) {
        Some(rope) => h.u32_of("attn_rotary_emb", rope)?,
        None => u32_key(number(&["hidden_size"])? / number(&["num_attention_heads"])?),
    };
    metadata.insert(key("rope.dimension_count"), rope);
    metadata.insert(key("vocab_size"), u32_key(number(&["vocab_size"])?));
    // TextModel's layer-norm epsilon, beside the RMS one the common keys write.
    // UPSTREAM llama.cpp a9d9b7e28652 conversion/base.py TextModel.set_gguf_parameters: f_norm_eps
    if let Some(eps) = ["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"].iter().find_map(|k| h.get(k)) {
        metadata.insert(key("attention.layer_norm_epsilon"), h.f32_of("layer_norm_epsilon", eps)?);
    }
    // RoPE is not used by a hybrid model (GraniteHybridModel's use_rope is false with Mamba-2 blocks).
    metadata.insert(key("rope.scaling.finetuned"), TypedValue::Bool(!kinds.contains(&'M')));
    if moe {
        metadata.insert(key("expert_used_count"), u32_key(number(&["num_experts_per_tok"])?));
        metadata.insert(key("expert_feed_forward_length"), u32_key(number(&["moe_intermediate_size"])?));
        metadata.insert(
            key("expert_shared_feed_forward_length"),
            u32_key(number(&["moe_shared_expert_intermediate_size"])?),
        );
        metadata.insert(key("expert_count"), u32_key(number(&["n_routed_experts"])?));
        metadata.insert(key("expert_shared_count"), u32_key(number(&["n_shared_experts"])?));
        let norm = h.required("norm_topk_prob")?;
        let norm = norm.as_bool().ok_or_else(|| malformed(path, format!("norm_topk_prob is {norm}")))?;
        metadata.insert(key("expert_weights_norm"), TypedValue::Bool(norm));
        let scale = h.required("routed_scaling_factor")?;
        metadata.insert(key("expert_weights_scale"), h.f32_of("routed_scaling_factor", scale)?);
        metadata.insert(key("expert_group_count"), u32_key(number(&["n_group"])?));
        if let Some(latent) = h.get("moe_latent_size").filter(|v| !v.is_null()) {
            metadata.insert(key("moe_latent_size"), h.u32_of("moe_latent_size", latent)?);
        }
    }
    Ok(())
}
