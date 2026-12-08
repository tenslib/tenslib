//! Inkling-2's checkpoint tensors in GGUF form: its quantised experts, their outer scales, and the loop's message
//! queries.
//!
//! The file is read as `convert_hf_to_gguf.py --outtype auto` writes it: the NVFP4 experts kept as GGUF NVFP4 with a
//! per-expert `.scale`, the MXFP8 ones decoded. The gate and up halves come from the interleaved w13 rows (even rows
//! gate, odd rows up).

use super::*;

/// The value of an E8M0 scale byte, `2^(byte - 127)`: its exponent field set directly (byte 0 is the subnormal
/// `2^-127`). Byte 255 is a NaN, which the caller refuses.
fn e8m0(byte: u8) -> f32 {
    if byte == 0 { f32::from_bits(0x0040_0000) } else { f32::from_bits(u32::from(byte) << 23) }
}

/// The rows of an expert in GGUF order: for `w13` (gate and up interleaved, gate on the even rows) the even rows,
/// then the odd ones; otherwise as stored.
fn row_order(rows: usize, w13: bool) -> Vec<usize> {
    if w13 { (0..rows).step_by(2).chain((1..rows).step_by(2)).collect() } else { (0..rows).collect() }
}

/// Inkling-2's routed experts: `w13_weight` or `w2_weight` with its companions (`_weight_scale`, `_weight_amax`,
/// `_weight_outer_scale_denominator`, in that order), as one GGUF expert tensor.
///
/// The two stored schemes:
/// - NVFP4: two 4-bit values a byte, `[E, rows, cols / 2]` (column 2k in the low nibble), an E4M3 scale per 16
///   columns, and an amax and a denominator per expert.
/// - MXFP8: E4M3 values `[E, rows, cols]` and a UE8M0 scale per 32 columns, with no amax or denominator.
///
/// The w13 (gate and up) rows interleave gate (even) and up (odd); values and scales alike are taken even rows
/// first, then odd. A GGUF NVFP4 tensor holds per 64 columns a block of the 4 scale bytes as stored and 32 bytes
/// `qs`, where `qs[8s + j]` holds column `16s + j` in its low nibble and column `16s + j + 8` in its high one. A
/// decoded MXFP8 value is the E4M3 value times `2^(scale - 127)`.
///
/// DECISION: the stored types tell the two schemes apart (NVFP4: bytes with E4M3 scales; MXFP8: E4M3 values with byte
/// scales), which the converter requires to agree with hf_quant_config.json; an NVFP4 expert is kept as NVFP4, as
/// `--outtype auto` keeps it, and an MXFP8 one decoded to BF16, which holds every such value exactly, as that file
/// holds it.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2Model.dequant_model
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py _repack_nvfp4_rows, _dequant_expert_chunk
pub(super) fn experts(
    root: &Path,
    tensor: &CanonicalTensor,
    companions: &[Option<&CanonicalTensor>],
    gguf_name: String,
) -> Result<CanonicalTensor> {
    let bad = |detail: String| malformed(root, format!("{}: {detail}", tensor.name));
    let scale = companions.first().copied().flatten().ok_or_else(|| bad("its _weight_scale is missing".into()))?;
    let w13 = tensor.name.ends_with(".w13_weight");
    let [experts, rows, stored] = tensor.shape[..] else { return Err(bad(format!("shape {:?}", tensor.shape))) };
    let (experts, rows, stored) = (experts as usize, rows as usize, stored as usize);
    let bytes = tensor.data.bytes()?;
    let scales = scale.data.bytes()?;
    let fp8 = DTypeId::Float8E4m3fn;
    if tensor.dtype == DTypeId::Uint8 && scale.dtype == fp8 {
        // NVFP4: two values a byte, a scale per 16 columns.
        let cols = 2 * stored;
        if !cols.is_multiple_of(64) || scale.shape[..] != [experts as u64, rows as u64, (cols / 16) as u64] {
            return Err(unsupported(
                root,
                format!("{}: NVFP4 of {cols} columns and scales {:?}", tensor.name, scale.shape),
            ));
        }
        if scales.iter().any(|&s| s & 0x80 != 0 || s == 0x7F) {
            return Err(bad("NVFP4 block scales must be finite and nonnegative; the converter fails here".into()));
        }
        let (row_bytes, row_scales, supers) = (stored, cols / 16, cols / 64);
        let mut out = Vec::with_capacity(experts * rows * supers * 36);
        for e in 0..experts {
            for r in row_order(rows, w13) {
                let at = e * rows + r;
                let packed = &bytes[at * row_bytes..(at + 1) * row_bytes];
                let row_scale = &scales[at * row_scales..(at + 1) * row_scales];
                let nibble = |c: usize| (packed[c / 2] >> (4 * (c % 2))) & 0xF;
                for s in 0..supers {
                    out.extend_from_slice(&row_scale[4 * s..4 * s + 4]);
                    for b in 0..4 {
                        let base = 64 * s + 16 * b;
                        out.extend((0..8).map(|j| nibble(base + j) | (nibble(base + j + 8) << 4)));
                    }
                }
            }
        }
        let shape = vec![experts as u64, rows as u64, cols as u64];
        return Ok(CanonicalTensor {
            name: gguf_name,
            dtype: DTypeId::GgmlNvfp4,
            shape,
            data: owned_data(&out)?,
            attrs: tensor.attrs.clone(),
        });
    }
    if tensor.dtype == fp8 && scale.dtype == DTypeId::Uint8 {
        // MXFP8: an E4M3 value a byte, an E8M0 scale per 32 columns.
        let cols = stored;
        if !cols.is_multiple_of(32) || scale.shape[..] != [experts as u64, rows as u64, (cols / 32) as u64] {
            return Err(unsupported(
                root,
                format!("{}: MXFP8 of {cols} columns and scales {:?}", tensor.name, scale.shape),
            ));
        }
        if scales.contains(&255) {
            return Err(bad("an MXFP8 scale byte is 255 (NaN); the converter fails here".into()));
        }
        let mut out = Vec::with_capacity(experts * rows * cols * 2);
        for e in 0..experts {
            for r in row_order(rows, w13) {
                let at = e * rows + r;
                for c in 0..cols {
                    let value = crate::dtype::small_float_to_f32(fp8, bytes[at * cols + c]).unwrap_or(f32::NAN);
                    if value.is_nan() {
                        return Err(bad("an E4M3 value is NaN; the converter fails here".into()));
                    }
                    let v = value * e8m0(scales[at * (cols / 32) + c / 32]);
                    out.extend(crate::dtype::f32_to_bf16_bits(v).to_le_bytes());
                }
            }
        }
        let shape = vec![experts as u64, rows as u64, cols as u64];
        return Ok(CanonicalTensor {
            name: gguf_name,
            dtype: DTypeId::Bfloat16,
            shape,
            data: owned_data(&out)?,
            attrs: tensor.attrs.clone(),
        });
    }
    Err(unsupported(
        root,
        format!(
            "{}: experts of {:?} with scales of {:?} are neither NVFP4 nor MXFP8",
            tensor.name, tensor.dtype, scale.dtype
        ),
    ))
}

/// The outer scale of an NVFP4 expert tensor, one a expert: its `_weight_amax` over its
/// `_weight_outer_scale_denominator`, in float32.
///
/// It becomes the `.scale` of the NVFP4 expert tensor, which only `--outtype auto` writes.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2Model.dequant_model
pub(super) fn outer_scale(
    root: &Path,
    amax: &CanonicalTensor,
    companions: &[Option<&CanonicalTensor>],
    gguf_name: String,
) -> Result<CanonicalTensor> {
    let bad = |detail: &str| malformed(root, format!("{}: {detail}", amax.name));
    let denominator = companions.first().copied().flatten().ok_or_else(|| bad("its denominator is missing"))?;
    let (mut a, mut d) = (Vec::new(), Vec::new());
    crate::dtype::to_f32(amax.dtype, amax.data.bytes()?, &mut a)?;
    crate::dtype::to_f32(denominator.dtype, denominator.data.bytes()?, &mut d)?;
    let &[d] = d.as_slice() else { return Err(bad("the denominator is not one value")) };
    if !d.is_finite() || d <= 0.0 || a.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(bad("amax and its denominator must be finite, the denominator positive; the converter fails here"));
    }
    let values: Vec<u8> = a.iter().flat_map(|a| (a / d).to_le_bytes()).collect();
    Ok(CanonicalTensor {
        name: gguf_name,
        dtype: DTypeId::Float32,
        shape: vec![a.len() as u64],
        data: owned_data(&values)?,
        attrs: amax.attrs.clone(),
    })
}

/// The loop's message queries, one tensor for each core block.
///
/// The checkpoint holds two global tensors, `middle_cycle_cross_pass_queries` (q) and
/// `middle_cycle_cross_pass_kv_queries` (kv), each `[2 * (loop.end - loop.start), n_embd]`. Core block
/// `loop.start + i` gets the 4-row tensor of `q[2i]`, `kv[2i]`, `kv[2i + 1]` and `q[2i + 1]` (for Q, K, V and the
/// feed-forward part). `pattern` is the row's GGUF name, `{L}` standing for the block.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2LoopModel.modify_tensors
pub(super) fn message_queries(
    root: &Path,
    q: &CanonicalTensor,
    companions: &[Option<&CanonicalTensor>],
    dict: &Map<String, Value>,
    pattern: &str,
) -> Result<Vec<CanonicalTensor>> {
    let bad = |detail: String| malformed(root, format!("{}: {detail}", q.name));
    let kv = companions.first().copied().flatten().ok_or_else(|| bad("its kv queries are missing".into()))?;
    let lp = dict.get("loop_config").and_then(Value::as_object);
    let bound = |name: &str| {
        lp.and_then(|l| l.get(name)).and_then(Value::as_u64).ok_or_else(|| bad(format!("loop_config.{name}")))
    };
    let (start, end) = (bound("core_start")? as usize, bound("core_end")? as usize);
    let [n, width] = q.shape[..] else { return Err(bad(format!("shape {:?}", q.shape))) };
    if n as usize != 2 * (end - start) || kv.shape != q.shape || kv.dtype != q.dtype {
        return Err(bad(format!(
            "{:?} and {:?} do not match the loop core; the converter fails here",
            q.shape, kv.shape
        )));
    }
    let row = q.data.len() / n as usize;
    let (qb, kb) = (q.data.bytes()?, kv.data.bytes()?);
    let at = |b: &[u8], i: usize| b[i * row..(i + 1) * row].to_vec();
    (0..end - start)
        .map(|i| {
            let mut bytes = at(qb, 2 * i);
            bytes.extend(at(kb, 2 * i));
            bytes.extend(at(kb, 2 * i + 1));
            bytes.extend(at(qb, 2 * i + 1));
            Ok(CanonicalTensor {
                name: pattern.replace("{L}", &(start + i).to_string()),
                dtype: q.dtype,
                shape: vec![4, width],
                data: owned_data(&bytes)?,
                attrs: q.attrs.clone(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, dtype: DTypeId, shape: Vec<u64>, bytes: &[u8]) -> CanonicalTensor {
        CanonicalTensor { name: name.into(), dtype, shape, data: owned_data(bytes).unwrap(), attrs: Metadata::new() }
    }

    #[test]
    fn e8m0_and_the_row_order() {
        assert_eq!((e8m0(127), e8m0(128), e8m0(126)), (1.0, 2.0, 0.5));
        assert_eq!(e8m0(0), 2f32.powi(-127));
        assert_eq!(row_order(4, true), [0, 2, 1, 3]);
        assert_eq!(row_order(3, false), [0, 1, 2]);
    }

    /// One NVFP4 expert of two interleaved rows of 64 columns: value c of row r is (c + r) % 16, stored two a byte
    /// (column 2k low); GGUF's block holds the 4 scale bytes, then qs[8 s + j] = column 16 s + j | column 16 s + j + 8
    /// high, the gate's row (even) first.
    #[test]
    fn nvfp4_experts_are_repacked_as_the_converter_does() {
        let value = |r: usize, c: usize| ((c + r) % 16) as u8;
        let packed: Vec<u8> =
            (0..2).flat_map(|r| (0..32).map(move |k| value(r, 2 * k) | (value(r, 2 * k + 1) << 4))).collect();
        let w = tensor("model.llm.layers.0.mlp.experts.w13_weight", DTypeId::Uint8, vec![1, 2, 32], &packed);
        let scales: Vec<u8> = (0..8).map(|i| 0x30 + i).collect();
        let s = tensor("s", DTypeId::Float8E4m3fn, vec![1, 2, 4], &scales);
        let out = experts(Path::new("."), &w, &[Some(&s), None, None], "x".into()).unwrap();
        assert_eq!((out.dtype, out.shape.clone()), (DTypeId::GgmlNvfp4, vec![1, 2, 64]));
        let bytes = out.data.bytes().unwrap();
        assert_eq!(bytes.len(), 2 * 36);
        for (r, block) in [0, 1].iter().zip(bytes.chunks(36)) {
            assert_eq!(block[..4], scales[4 * r..4 * r + 4]);
            for sb in 0..4 {
                for j in 0..8 {
                    let c = 16 * sb + j;
                    assert_eq!(block[4 + 8 * sb + j], value(*r, c) | (value(*r, c + 8) << 4), "row {r} sub-block {sb}");
                }
            }
        }
    }
}
