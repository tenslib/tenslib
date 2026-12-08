//! RoPE in GGUF terms: the rope keys, `rope_parameters`, and the tensors the converter computes from them
//! (llama3's frequency factors, phi3's long and short factors, gemma4's).

use super::*;

/// A one-dimensional F32 tensor the converter computes from config.json. Such tensors are F32 in the
/// converter's file whatever output type is asked for.
pub(super) fn generated_tensor(name: &str, values: &[f32]) -> Result<CanonicalTensor> {
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    Ok(CanonicalTensor {
        name: name.into(),
        dtype: DTypeId::Float32,
        shape: vec![values.len() as u64],
        data: owned_data(&bytes)?,
        attrs: Metadata::new(),
    })
}

/// The converter's `self.rope_parameters`, called `P` in these comments.
///
/// The converter builds `P` from `rope_parameters` (else `rope_scaling`) and fills gaps in it from top-level
/// keys. The RoPE keys are then read from `R`, which is `P.full_attention` when present and `P` otherwise
/// ([`rope_r`]).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.__init__
pub(super) fn rope_parameters(dict: &Map<String, Value>, path: &Path) -> Result<Map<String, Value>> {
    // (1) rope_parameters when the key is there, else rope_scaling. A rope_parameters key whose value is null
    // gives an empty P and does not fall back to rope_scaling.
    let source = match dict.get("rope_parameters") {
        Some(value) => Some(value),
        None => dict.get("rope_scaling"),
    };
    let mut p = match source {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(other) => return Err(malformed(path, format!("the rope parameters are {other}, not an object"))),
    };
    // (2) The gaps are filled only when P is not keyed by layer type (no full_attention, no sliding_attention).
    if !p.contains_key("full_attention") && !p.contains_key("sliding_attention") {
        // (a) A top-level local (sliding-window) RoPE base, under any of five names, becomes
        // P.sliding_attention.rope_theta, so rope.freq_base_swa is written from it.
        if let Some(theta) = find_hparam(
            dict,
            &["local_rope_theta", "rope_local_theta", "rope_theta_local", "swa_rope_theta", "rope_local_base_freq"],
        ) {
            let mut sliding = Map::new();
            sliding.insert("rope_theta".into(), theta.clone());
            p.insert("sliding_attention".into(), Value::Object(sliding));
        }
        // (b) A top-level RoPE base, under any of five names, when P has none.
        if !p.contains_key("rope_theta")
            && let Some(theta) = find_hparam(
                dict,
                &["global_rope_theta", "rope_global_theta", "rope_theta_global", "rope_theta", "rotary_emb_base"],
            )
        {
            p.insert("rope_theta".into(), theta.clone());
        }
        // (c) The older `type` is copied to `rope_type` when P has no rope_type.
        if !p.contains_key("rope_type")
            && let Some(kind) = not_none(p.get("type")).cloned()
        {
            p.insert("rope_type".into(), kind);
        }
        // (d) A top-level partial_rotary_factor (or rope_pct, rope_percent) when P has none.
        if !p.contains_key("partial_rotary_factor")
            && let Some(part) = find_hparam(dict, &["partial_rotary_factor", "rope_pct", "rope_percent"])
        {
            p.insert("partial_rotary_factor".into(), part.clone());
        }
        // (e) A top-level original_max_position_embeddings when P has none.
        if !p.contains_key("original_max_position_embeddings")
            && let Some(original) = not_none(dict.get("original_max_position_embeddings")).cloned()
        {
            p.insert("original_max_position_embeddings".into(), original);
        }
    }
    Ok(p)
}

/// `R`: `P.full_attention` when present, else `P`.
pub(super) fn rope_r<'a>(p: &'a Map<String, Value>, path: &Path) -> Result<&'a Map<String, Value>> {
    match p.get("full_attention") {
        Some(Value::Object(full)) => Ok(full),
        Some(other) => Err(malformed(path, format!("rope full_attention is {other}, not an object"))),
        None => Ok(p),
    }
}

/// The values of `rope_freqs.weight`, which the converter computes for a llama checkpoint whose RoPE
/// type is `llama3` (Llama 3.1 and 3.2). `None` for any other checkpoint.
///
/// Llama 3 stretches the wavelength of its low RoPE frequencies by `factor`, leaves the high ones
/// alone, and blends in between. The tensor holds, for each of the `head_dim / 2` frequencies, the
/// number the frequency is divided by.
///
/// LlamaModel writes the tensor only when the RoPE type, lowercased, is `llama3`. This follows its computation
/// step for step.
///
/// Every step is a single-precision operation, as in the converter, which works on float32 torch
/// tensors. The order of operations matters for the last bit and must not be rearranged.
///
/// One step is not exact: the converter's float32 power function (torch.pow) is not correctly rounded, so its
/// last bit can differ from tensmath's `math::powf` used here (a float64 power rounded once). Llama-3.2-1B's
/// values are reproduced bit for bit; for another config a value could differ from the converter's in its last
/// bit.
///
/// # Errors
///
/// [`Error::Malformed`] when a parameter is not a number, or the head size cannot be worked out.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.generate_extra_tensors
pub fn llama3_rope_freqs(dict: &Map<String, Value>, path: &Path) -> Result<Option<Vec<f32>>> {
    let p = rope_parameters(dict, path)?;
    let r = rope_r(&p, path)?;
    // Nothing for an empty R or a RoPE type other than llama3 (in any case).
    let rope_type = match r.get("rope_type") {
        None => "",
        Some(Value::String(kind)) => kind,
        Some(other) => return Err(malformed(path, format!("rope_type is {other}, not a string"))),
    };
    if rope_type.to_lowercase() != "llama3" {
        return Ok(None);
    }
    let number = |map: &Map<String, Value>, name: &str, default: f64| -> Result<f64> {
        match map.get(name) {
            None => Ok(default),
            Some(value) => {
                value.as_f64().ok_or_else(|| malformed(path, format!("rope {name} is {value}, not a number")))
            }
        }
    };
    let positive_int = |name: &str| -> Result<Option<u64>> {
        match dict.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .filter(|&v| v > 0)
                .map(Some)
                .ok_or_else(|| malformed(path, format!("{name} is {value}, not a positive whole number"))),
        }
    };
    // The RoPE base, 10000 when absent. (ExaoneModel, not followed here, reads it from P instead.)
    let base = number(r, "rope_theta", 10000.0)?;
    // The head size: head_dim, else hidden_size // num_attention_heads.
    let dim = match positive_int("head_dim")? {
        Some(dim) => dim,
        None => {
            let need = |name: &str| {
                positive_int(name)?.ok_or_else(|| malformed(path, format!("{name} is missing; llama3 RoPE needs it")))
            };
            need("hidden_size")? / need("num_attention_heads")?
        }
    };
    // The stretch factor, 8 when absent (Exaone4Model, not followed here, uses 16), and the other three.
    let factor = number(r, "factor", 8.0)? as f32;
    let low = number(r, "low_freq_factor", 1.0)?;
    let high = number(r, "high_freq_factor", 4.0)?;
    let old = number(r, "original_max_position_embeddings", 8192.0)?;
    // The two wavelength limits are Python floats (f64).
    let (low_wavelen, high_wavelen) = (old / low, old / high);

    let mut out = Vec::with_capacity(dim.div_ceil(2) as usize);
    // One factor per pair of the head.
    for i in (0..dim).step_by(2) {
        // freq = 1 / base^(i / dim) in float32; i and dim are exact in float32.
        let exponent = (i as f64 / dim as f64) as f32;
        let freq = 1.0f32 / crate::kernels::math::powf(base as f32, exponent);
        // torch computes `2 * math.pi / freq` as the float32 reciprocal of freq times 2 pi rounded to float32.
        let wavelen = (1.0f32 / freq) * (2.0 * std::f64::consts::PI) as f32;
        out.push(if wavelen < high_wavelen as f32 {
            // High frequencies are left alone.
            1.0
        } else if wavelen > low_wavelen as f32 {
            // Low frequencies are stretched by the whole factor.
            factor
        } else {
            // In between, the factor is blended; each operation is rounded to float32, in this order.
            let smooth = ((1.0f32 / wavelen) * old as f32 - low as f32) / (high - low) as f32;
            1.0f32 / ((1.0f32 - smooth) / factor + smooth)
        });
    }
    Ok(Some(out))
}

/// The RoPE keys: `rope.freq_base` and `rope.scaling.*`, read from `R` ([`rope_parameters`], [`rope_r`]).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.set_gguf_parameters
pub(super) fn rope_keys(
    dict: &Map<String, Value>,
    converter: &Converter,
    path: &Path,
    metadata: &mut Metadata,
) -> Result<()> {
    let arch = converter.arch.name();
    let p = rope_parameters(dict, path)?;
    let r = rope_r(&p, path)?;
    let float = |name: &str, value: &Value| -> Result<TypedValue> {
        value
            .as_f64()
            .map(|v| TypedValue::F32(v as f32))
            .ok_or_else(|| malformed(path, format!("rope {name} is {value}, not a number")))
    };

    // The scaling keys are written only when R has a RoPE type.
    let rope_type = not_none(r.get("rope_type")).and_then(Value::as_str);
    let factor = not_none(r.get("factor"));
    let scaling = |name: &str| format!("{arch}.rope.scaling.{name}");
    match (rope_type, factor) {
        (Some("linear"), Some(factor)) => {
            metadata.insert(scaling("type"), TypedValue::String("linear".into()));
            metadata.insert(scaling("factor"), float("factor", factor)?);
        }
        (Some("yarn"), Some(factor)) => {
            metadata.insert(scaling("type"), TypedValue::String("yarn".into()));
            metadata.insert(scaling("factor"), float("factor", factor)?);
            // YaRN needs the original context length; the converter fails without it.
            let original = r
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| malformed(path, "yarn rope scaling needs original_max_position_embeddings".into()))?;
            metadata.insert(scaling("original_context_length"), TypedValue::U32(original));
            // The optional YaRN keys, each when set: truncate, extrapolation_factor, attention_factor (else
            // attn_factor), beta_fast and beta_slow, which the model's RoPE then uses.
            if let Some(truncate) = not_none(r.get("truncate")).and_then(Value::as_bool) {
                metadata.insert(scaling("yarn_truncate"), TypedValue::Bool(truncate));
            }
            let attention = r.get("attention_factor").or_else(|| r.get("attn_factor"));
            for (key, value) in [
                ("yarn_ext_factor", r.get("extrapolation_factor")),
                ("yarn_attn_factor", attention),
                ("yarn_beta_fast", r.get("beta_fast")),
                ("yarn_beta_slow", r.get("beta_slow")),
            ] {
                if let Some(value) = not_none(value) {
                    metadata.insert(scaling(key), float(key, value)?);
                }
            }
        }
        (Some("su" | "longrope"), _) => {
            metadata.insert(scaling("type"), TypedValue::String("longrope".into()));
        }
        _ => {}
    }
    // llama3 RoPE writes no scaling key but the rope_freqs tensor: see [`llama3_rope_freqs`].

    // The RoPE base, when R has one.
    if let Some(theta) = not_none(r.get("rope_theta")) {
        metadata.insert(format!("{arch}.rope.freq_base"), float("rope_theta", theta)?);
    }
    // The sliding-window RoPE base, from P.sliding_attention, when present.
    // DECISION: written for gemma3, gemma4, spark2_5, lfm3 and mellum only, the loaders here that read it. For
    // the others it would be a key nothing uses.
    if (converter.arch.is_gemma()
        || matches!(converter.arch, Architecture::Spark2_5 | Architecture::Lfm3 | Architecture::Mellum))
        && let Some(theta) = p.get("sliding_attention").and_then(|s| s.get("rope_theta")).filter(|v| !v.is_null())
    {
        metadata.insert(format!("{arch}.rope.freq_base_swa"), float("the window rope_theta", theta)?);
    }
    // The multi-axis RoPE sections, when P has mrope_section: padded with 0 to four entries, and the first four.
    if let Some(sections) = p.get("mrope_section") {
        metadata.insert(format!("{arch}.rope.dimension_sections"), mrope_sections(sections, path)?);
    }
    Ok(())
}

/// `mrope_section` as TextModel writes it: padded with 0 to four entries, and its first four.
pub(super) fn mrope_sections(sections: &Value, path: &Path) -> Result<TypedValue> {
    let values = sections.as_array().ok_or_else(|| malformed(path, "mrope_section is not a list".into()))?;
    let mut v: Vec<i32> = values
        .iter()
        .map(|x| x.as_i64().and_then(|x| i32::try_from(x).ok()))
        .collect::<Option<_>>()
        .ok_or_else(|| malformed(path, "mrope_section is not a list of integers".into()))?;
    v.resize(4, 0);
    Ok(TypedValue::Array(crate::canonical::ArrayValue::I32(v)))
}
