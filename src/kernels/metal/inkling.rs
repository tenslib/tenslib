//! inkling2_loop's steps on an Apple GPU (`inkling.metal`): NVIDIA's kernels' arithmetic (`kernels/cuda/graph/
//! inkling.rs`), each the bits of its CPU function in `crate::model::inkling`.

use tensmath_metal::{Gpu, GpuBuffer};

use super::attention::kernels;
use super::{MAX_CONV, u32_of};
use crate::error::{Error, Result};

/// The most states `ink_mix` takes (INK_MIX_MAX there).
const INK_MIX_MAX: usize = 64;

fn unsupported(detail: String) -> Error {
    Error::Unsupported { path: Default::default(), detail }
}

/// Little-endian bytes of 32-bit values.
fn words(values: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(4 * values.len());
    for &v in values {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    Ok(bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ink_mix(
    gpu: &Gpu,
    states: &GpuBuffer,
    count: usize,
    stride: usize,
    t0: usize,
    n: usize,
    query: &GpuBuffer,
    nq: usize,
    embd: usize,
    out: &mut GpuBuffer,
) -> Result<()> {
    if count == 0 || count > INK_MIX_MAX {
        return Err(unsupported(format!("a depth mix of {count} states on the GPU (at most {INK_MIX_MAX})")));
    }
    states.check_range(0, 4 * ((count - 1) * stride + (t0 + n) * embd))?;
    query.check_range(0, 4 * nq * embd)?;
    out.check_range(0, 4 * nq * n * embd)?;
    if n == 0 || nq == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // InkMix: count, t0, stride (u64), nq, embd, root, n.
    let mut bytes = words(&[count, t0])?;
    bytes.extend((stride as u64).to_le_bytes());
    bytes.extend(words(&[nq, embd])?);
    bytes.extend((embd as f32).sqrt().to_le_bytes());
    bytes.extend(u32_of(n)?.to_le_bytes());
    // SAFETY: ink_mix(states, query, out, InkMix), grid (n, nq) of 128 threads: reads rows t0 .. t0 + n of `count`
    // states `stride` floats apart and nq queries (checked), writes nq * n rows of embd of out (checked); count is at
    // most INK_MIX_MAX, the kernel's room.
    unsafe {
        Ok(gpu.enqueue(&lib.0, "ink_mix", [n, nq, 1], [128, 1, 1], &[(states, 0), (query, 0), (out, 0)], &bytes)?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ink_clip(
    gpu: &Gpu,
    x: &mut GpuBuffer,
    x_at: usize,
    scale: Option<&GpuBuffer>,
    tau: Option<&GpuBuffer>,
    rows: usize,
    heads: usize,
    width: usize,
    limit: f32,
) -> Result<()> {
    x.check_range(4 * x_at, 4 * rows * heads * width)?;
    if let Some(s) = scale {
        s.check_range(0, 4 * heads * width)?;
    }
    if let Some(t) = tau {
        t.check_range(0, 4 * rows)?;
    }
    let units = rows * heads;
    if units == 0 || width == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let mut bytes = words(&[usize::from(scale.is_some()), usize::from(tau.is_some()), rows, heads, width])?;
    bytes.extend(limit.to_le_bytes());
    let placeholder: &GpuBuffer = x;
    // SAFETY: ink_clip(x, scale, tau, InkClip), a SIMD group a (token, head), four to a threadgroup: touches rows *
    // heads * width floats of x from the offset (checked), reads heads * width of scale and rows of tau only where given
    // (checked; x in their place, unread).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ink_clip",
            [units.div_ceil(4), 1, 1],
            [128, 1, 1],
            &[(placeholder, 4 * x_at), (scale.unwrap_or(placeholder), 0), (tau.unwrap_or(placeholder), 0)],
            &bytes,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ink_conv(
    gpu: &Gpu,
    x: &GpuBuffer,
    kernel: &GpuBuffer,
    taps: Option<(&GpuBuffer, usize)>,
    hist: &mut GpuBuffer,
    hist_at: usize,
    out: &mut GpuBuffer,
    n: usize,
    width: usize,
    nc: usize,
    snaps: Option<(&mut GpuBuffer, usize, usize)>,
) -> Result<()> {
    if nc == 0 || nc > MAX_CONV {
        return Err(unsupported(format!("a short convolution of {nc} taps on the GPU (at most {MAX_CONV})")));
    }
    x.check_range(0, 4 * n * width)?;
    out.check_range(0, 4 * n * width)?;
    kernel.check_range(0, 4 * width * nc)?;
    hist.check_range(4 * hist_at, 4 * (nc - 1) * width)?;
    let heads = match taps {
        Some((t, heads)) => {
            if heads == 0 || !width.is_multiple_of(heads) {
                return Err(unsupported(format!("taps of {heads} heads over {width} channels")));
            }
            t.check_range(0, 4 * n * heads * nc)?;
            heads
        }
        None => 1,
    };
    if width == 0 {
        return Ok(());
    }
    let root = (((if taps.is_some() { 2 } else { 1 }) * nc + 1) as f32).sqrt();
    let (snap, snap_stride, first) = match &snaps {
        Some((buffer, first, stride)) => {
            buffer.check_range(4 * hist_at, 4 * ((first + n.max(1) - 1) * stride + (nc - 1) * width))?;
            (1, *stride, *first)
        }
        None => (0, 0, 0),
    };
    let lib = kernels(gpu)?;
    // InkConv: has_taps, n, width, nc, heads, root, snap, (pad), snap_stride (u64), first (u64).
    let mut bytes = words(&[usize::from(taps.is_some()), n, width, nc, heads])?;
    bytes.extend(root.to_le_bytes());
    bytes.extend(u32_of(snap)?.to_le_bytes());
    bytes.extend([0u8; 4]);
    bytes.extend((snap_stride as u64).to_le_bytes());
    bytes.extend((first as u64).to_le_bytes());
    let taps_buffer = taps.map_or(x, |(t, _)| t);
    let snaps_buffer: &GpuBuffer = match &snaps {
        Some((buffer, ..)) => buffer,
        None => out,
    };
    // SAFETY: ink_conv(x, kernel, taps, hist, out, snaps, InkConv), a thread a channel: reads n * width of x, width * nc
    // of kernel, n * heads * nc of taps only with taps (x in its place, unread), rewrites (nc - 1) * width of hist from
    // hist_at, writes n * width of out, and with snap (nc - 1) * width at each of copies first .. first + n of snaps from
    // hist_at (all checked); nc <= MAX_CONV, the window's size. `out` is not `x` (the callers' buffers differ).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ink_conv",
            [width.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(x, 0), (kernel, 0), (taps_buffer, 0), (hist, 4 * hist_at), (out, 0), (snaps_buffer, 4 * hist_at)],
            &bytes,
        )?)
    }
}

pub(super) fn ink_control(
    gpu: &Gpu,
    forget: &mut GpuBuffer,
    cur: &GpuBuffer,
    gain: &GpuBuffer,
    msg: &GpuBuffer,
    msg_at: usize,
    count: usize,
) -> Result<()> {
    forget.check_range(0, 4 * count)?;
    cur.check_range(0, 4 * count)?;
    gain.check_range(0, 4 * count)?;
    msg.check_range(4 * msg_at, 4 * count)?;
    if count == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // SAFETY: ink_control(forget, cur, gain, msg, InkCount), a thread a value: `count` floats of each (checked).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ink_control",
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(forget, 0), (cur, 0), (gain, 0), (msg, 4 * msg_at)],
            &words(&[count])?,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ink_scores(
    gpu: &Gpu,
    q: &GpuBuffer,
    kc: &GpuBuffer,
    r: &GpuBuffer,
    sink: &GpuBuffer,
    rel_bias: &GpuBuffer,
    positions: &GpuBuffer,
    cpos_at: usize,
    pos_at: usize,
    bounds_at: usize,
    scores: &mut GpuBuffer,
    (n, n_head, n_head_kv, d): (usize, usize, usize, usize),
    (n_rel, extent, cached, stride): (usize, usize, usize, usize),
) -> Result<()> {
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) {
        return Err(unsupported(format!("{n_head} query heads over {n_head_kv} key heads")));
    }
    q.check_range(0, 4 * n * n_head * d)?;
    kc.check_range(0, 2 * cached * n_head_kv * d)?;
    r.check_range(0, 4 * n * n_head * n_rel)?;
    sink.check_range(0, 4 * n * n_head)?;
    rel_bias.check_range(0, 4 * extent * n_rel)?;
    positions.check_range(4 * cpos_at, 4 * cached)?;
    positions.check_range(4 * pos_at, 4 * n)?;
    positions.check_range(4 * bounds_at, 8 * n)?;
    scores.check_range(0, 4 * n * n_head * stride)?;
    if n * n_head == 0 || stride == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // InkScores: n_head, n_head_kv, d, n_rel, extent, root, stride (u64).
    let mut bytes = words(&[n_head, n_head_kv, d, n_rel, extent])?;
    bytes.extend((d as f32).sqrt().to_le_bytes());
    bytes.extend((stride as u64).to_le_bytes());
    // SAFETY: ink_scores(q, kc, r, sink, rel_bias, cpos, pos, range, scores, InkScores), grid (n * n_head, ceil(stride /
    // 128)) of 128 threads: reads n * n_head rows of q, r and sink, the keys of each token's run (below `cached`, the
    // caller's runs end there and are at most `stride` long), their positions, n positions and 2 n run ends (all
    // checked), and writes each run's scores inside the n * n_head * stride floats of `scores` (checked); the distances
    // below `extent` index rel_bias (checked long enough).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ink_scores",
            [n * n_head, stride.div_ceil(128), 1],
            [128, 1, 1],
            &[
                (q, 0),
                (kc, 0),
                (r, 0),
                (sink, 0),
                (rel_bias, 0),
                (positions, 4 * cpos_at),
                (positions, 4 * pos_at),
                (positions, 4 * bounds_at),
                (scores, 0),
            ],
            &bytes,
        )?)
    }
}
