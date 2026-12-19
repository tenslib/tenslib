//! A quantised KV cache (q8_0, q4_0) on an Apple GPU (`kv.metal`): NVIDIA's kernels' arithmetic, so the CPU's bits.

use tensmath_metal::pool::PooledBuffer;
use tensmath_metal::{Gpu, GpuBuffer};

use super::attention::kernels;
use crate::error::{Error, Result};
use crate::model::kv_cache::CacheType;

/// The bytes of the kernels' KvShape.
fn shape(rows: usize, width: usize, ty: CacheType, first: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(16);
    for v in [rows, width, ty.code() as usize, first] {
        bytes.extend(super::u32_of(v)?.to_le_bytes());
    }
    Ok(bytes)
}

/// The error of a cache row that is not whole blocks of 32 or a type that is not quantised.
fn check(width: usize, ty: CacheType) -> Result<()> {
    if !ty.is_quantised() || !width.is_multiple_of(32) {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("a {ty:?} cache's rows of {width} values (quantised types, whole blocks of 32)"),
        });
    }
    Ok(())
}

/// `rows` rows of `width` floats of `src` (from element 0) stored as `ty` into `dst` from cache row `dst_row`.
pub(super) fn store(
    gpu: &Gpu,
    src: &GpuBuffer,
    dst: &mut GpuBuffer,
    dst_row: usize,
    rows: usize,
    width: usize,
    ty: CacheType,
) -> Result<()> {
    check(width, ty)?;
    let row_bytes = ty.row_bytes(width);
    src.check_range(0, 4 * rows * width)?;
    dst.check_range(dst_row * row_bytes, rows * row_bytes)?;
    if rows == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let blocks = rows * width / 32;
    let bytes = shape(rows, width, ty, 0)?;
    // SAFETY: kv_store_quant(const float* src, uchar* dst, KvShape), a thread a block of 32, the rest return: it reads
    // rows * width floats of src and writes `rows` rows of kv_row_bytes(width, type) bytes of dst from the offset
    // (CacheType::row_bytes, the same size; both inside, checked above).
    unsafe {
        gpu.enqueue(
            &lib.0,
            "kv_store_quant",
            [blocks.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(src, 0), (dst, dst_row * row_bytes)],
            &bytes,
        )
    }?;
    Ok(())
}

/// Rows `first .. rows` of the `ty` cache `src` (rows of `width` values) as half precision, at their own places of
/// working memory for `rows` rows (the rows before `first` left as they are).
pub(super) fn dequant_half(
    gpu: &Gpu,
    src: &GpuBuffer,
    first: usize,
    rows: usize,
    width: usize,
    ty: CacheType,
) -> Result<PooledBuffer> {
    check(width, ty)?;
    src.check_range(0, rows * ty.row_bytes(width))?;
    let first = first.min(rows);
    let count = (rows - first) * width;
    let out = gpu.scratch((rows * width).div_ceil(2).max(1))?;
    if count > 0 {
        let lib = kernels(gpu)?;
        let bytes = shape(rows, width, ty, first)?;
        // SAFETY: kv_dequant_half(const uchar* src, half* dst, KvShape), a thread a value of rows first .. rows: it
        // reads those rows of src (inside, checked above) and writes their halves at the same places of `out` (taken
        // for rows * width halves).
        unsafe {
            gpu.enqueue(
                &lib.0,
                "kv_dequant_half",
                [count.div_ceil(256), 1, 1],
                [256, 1, 1],
                &[(src, 0), (out.buffer(), 0)],
                &bytes,
            )
        }?;
    }
    Ok(out)
}
