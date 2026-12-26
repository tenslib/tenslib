//! nemochonk's steps on an NVIDIA GPU, each the bits of its CPU function in `crate::model::nemochonk`: the residual streams'
//! read and write, the clamped activation, and the delta product with its gates.

use tensmath_cuda::{GpuBuffer, KernelArg};

use super::{BLOCK, Gpu, GpuVec, grid, kernels_of, need, u32_of};
use crate::error::{Error, Result};
use crate::model::nemochonk::DeltaSizes;

/// The most residual streams [`streams_write`] takes (`STREAMS_MAX` in forward.cu).
const STREAMS_MAX: usize = 4;

/// `nemochonk::relu2_clamped` on the first `count` values of `x`, in place.
pub(crate) fn relu_sqr_clamped(gpu: &Gpu, x: &mut GpuBuffer, count: usize, limit: f32) -> Result<()> {
    need(x, 0, count, 4)?;
    if count == 0 {
        return Ok(());
    }
    let mut arguments =
        [KernelArg::Out(x), KernelArg::F32(limit), KernelArg::F32(1.0 / limit), KernelArg::U64(count as u64)];
    // SAFETY: relu_sqr_clamped(float* x, float limit, float inv, u64 count) touches x[0 .. count], which the buffer
    // holds (checked above).
    unsafe { kernels_of(gpu)?.relu_sqr_clamped.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
    Ok(())
}

/// `Model::chonk_read` before its norm: `count` values from `from` of the weighted sum of the streams, which lie `stride`
/// values apart in `streams`; a weight a stream in `w`.
pub(crate) fn streams_read(
    gpu: &Gpu,
    streams: &GpuBuffer,
    w: &GpuVec,
    out: &mut GpuBuffer,
    stride: usize,
    from: usize,
    count: usize,
) -> Result<()> {
    let hc = w.len();
    assert!(hc > 0 && from + count <= stride, "rows of the streams");
    need(streams, 0, hc * stride, 4)?;
    need(out, 0, count, 4)?;
    if count == 0 {
        return Ok(());
    }
    let mut arguments = [
        KernelArg::In(streams),
        KernelArg::In(w.buffer()),
        KernelArg::Out(out),
        KernelArg::U32(u32_of(hc)?),
        KernelArg::U64(stride as u64),
        KernelArg::U64(from as u64),
        KernelArg::U64(count as u64),
    ];
    // SAFETY: streams_read(const float* streams, const float* w, float* out, u32 hc, u64 stride, u64 from, u64 count)
    // reads `count` values from s stride + from of each of the hc streams, hc values of w, and writes out[0 .. count]
    // (all inside, checked above).
    unsafe { kernels_of(gpu)?.streams_read.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
    Ok(())
}

/// `Model::chonk_write`, in place on `hc` streams of `count` values that lie one after another; `m` holds the mix, row by
/// row, and then each stream's weight of `y`.
pub(crate) fn streams_write(
    gpu: &Gpu,
    streams: &mut GpuBuffer,
    y: &GpuBuffer,
    m: &GpuVec,
    hc: usize,
    count: usize,
) -> Result<()> {
    assert!((1..=STREAMS_MAX).contains(&hc) && m.len() == hc * (hc + 1), "a mix of the streams");
    need(streams, 0, hc * count, 4)?;
    need(y, 0, count, 4)?;
    if count == 0 {
        return Ok(());
    }
    let mut arguments = [
        KernelArg::Out(streams),
        KernelArg::In(y),
        KernelArg::In(m.buffer()),
        KernelArg::U32(u32_of(hc)?),
        KernelArg::U64(count as u64),
        KernelArg::U64(count as u64),
    ];
    // SAFETY: streams_write(float* streams, const float* y, const float* m, u32 hc, u64 stride, u64 count) touches hc runs
    // of `count` values `count` apart, y[0 .. count] and hc (hc + 1) values of m (all inside, checked above); hc is at
    // most STREAMS_MAX, the size of its array.
    unsafe { kernels_of(gpu)?.streams_write.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
    Ok(())
}

/// `Model::chonk_delta`'s gates for `n` tokens, in place: the log decay of each head from `alpha`, and the sigmoid of `beta`
/// (a value for each head and update).
pub(crate) fn delta_product_gates(
    gpu: &Gpu,
    alpha: &mut GpuBuffer,
    beta: &mut GpuBuffer,
    dt: &GpuVec,
    a: &GpuVec,
    n: usize,
    sizes: DeltaSizes,
) -> Result<()> {
    let (heads, count_a) = (sizes.heads, n * sizes.heads);
    let count_b = count_a * sizes.updates;
    assert!(heads > 0 && dt.len() == heads && a.len() == heads, "a value a head");
    need(alpha, 0, count_a, 4)?;
    need(beta, 0, count_b, 4)?;
    if n == 0 {
        return Ok(());
    }
    let mut arguments = [
        KernelArg::Out(alpha),
        KernelArg::Out(beta),
        KernelArg::In(dt.buffer()),
        KernelArg::In(a.buffer()),
        KernelArg::U32(u32_of(heads)?),
        KernelArg::U64(count_a as u64),
        KernelArg::U64(count_b as u64),
    ];
    // SAFETY: delta_product_gates(float* alpha, float* beta, const float* dt, const float* a, u32 heads, u64 count_a, u64
    // count_b) touches alpha[0 .. count_a], beta[0 .. count_b] and dt and a below heads (all inside, checked above).
    unsafe { kernels_of(gpu)?.delta_product_gates.launch(grid(count_a.max(count_b))?, [BLOCK, 1, 1], &mut arguments) }?;
    Ok(())
}

/// `nemochonk::delta_product` for `n` tokens from `at` of the call's rows: `conv` rows of `width` values (Q, the updates'
/// K, the updates' V, with Q and K normed), `g` and `beta` as [`delta_product_gates`] leaves them, `state` updated in
/// place, `out` rows of `heads * v` values. `snap`: the window's states and the slot of the first token's, for the
/// state after each token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_product(
    gpu: &Gpu,
    conv: &GpuBuffer,
    g: &GpuBuffer,
    beta: &GpuBuffer,
    state: &mut GpuBuffer,
    out: &mut GpuBuffer,
    n: usize,
    width: usize,
    sizes: DeltaSizes,
    snap: Option<(&mut GpuBuffer, usize)>,
    at: usize,
) -> Result<()> {
    let DeltaSizes { heads, d, v, updates } = sizes;
    if (d, v, updates) != (128, 64, 3) || width != heads * (d + updates * (d + v)) {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("a delta product of {updates} updates with keys of {d} and values of {v} on the GPU"),
        });
    }
    let size = heads * d * v;
    need(conv, at * width, n * width, 4)?;
    need(g, at * heads, n * heads, 4)?;
    need(beta, at * heads * updates, n * heads * updates, 4)?;
    need(state, 0, size, 4)?;
    need(out, at * heads * v, n * heads * v, 4)?;
    if let Some((snaps, first)) = &snap {
        need(snaps, first * size, n * size, 4)?;
    }
    if n == 0 || heads == 0 {
        return Ok(());
    }
    let snapping = snap.is_some();
    // Without a window the pointer is not used; `conv` stands in for it.
    let snaps = match snap {
        Some((snaps, first)) => KernelArg::OutAt(snaps, 4 * first * size),
        None => KernelArg::In(conv),
    };
    let mut arguments = [
        KernelArg::InAt(conv, 4 * at * width),
        KernelArg::InAt(g, 4 * at * heads),
        KernelArg::InAt(beta, 4 * at * heads * updates),
        KernelArg::Out(state),
        KernelArg::OutAt(out, 4 * at * heads * v),
        KernelArg::U32(u32_of(n)?),
        KernelArg::U32(u32_of(heads)?),
        KernelArg::U32(u32_of(width)?),
        KernelArg::F32((d as f32).sqrt()),
        snaps,
        KernelArg::U32(u32::from(snapping)),
    ];
    // SAFETY: delta_product(const float* conv, const float* g, const float* beta, float* state, float* out, u32 n, u32
    // heads, u32 width, float root, float* snaps, u32 snap), a block of 64 threads a head: it reads n rows of `width`
    // values of conv, n heads of g and n heads 3 of beta, touches heads 128 64 values of state, writes n heads 64 of out
    // and with snap 1 n states of snaps (all inside, checked above; the sizes are the kernel's own, checked above).
    unsafe { kernels_of(gpu)?.delta_product.launch([u32_of(heads)?, 1, 1], [64, 1, 1], &mut arguments) }?;
    Ok(())
}
