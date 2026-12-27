//! A vision tower's steps on an Apple GPU (`vision.metal`): NVIDIA's kernels' arithmetic (`kernels/cuda/graph/
//! vision.rs`), so a picture's embeddings are the CPU's bits on either GPU. The attention is every patch with every
//! patch, a tile of queries at a time, each row softmaxed by the language model's `attention_softmax`; its scores and
//! weighted sums by the kernels that reduce 32 sums together (`vision_*_rows`), the same bits as NVIDIA's.

use tensmath_metal::{Gpu, GpuBuffer};

use super::attention::kernels;
use super::{MAX_HEAD, u32_of};
use crate::error::{Error, Result};

/// The most floats a tile's scores may take, 128 MiB: the tile is as many queries as fit.
pub(super) const SCORE_FLOATS: usize = 32 << 20;

/// Checks that `buffer` holds `floats` values from its start.
fn need(buffer: &GpuBuffer, floats: usize) -> Result<()> {
    Ok(buffer.check_range(0, 4 * floats)?)
}

/// VisionCount's bytes.
fn count_bytes(count: usize, width: usize, a: f32, b: f32) -> Result<Vec<u8>> {
    let mut bytes = u32_of(count)?.to_le_bytes().to_vec();
    bytes.extend(u32_of(width)?.to_le_bytes());
    bytes.extend(a.to_le_bytes());
    bytes.extend(b.to_le_bytes());
    Ok(bytes)
}

/// Queues `name` on `count` threads in threadgroups of 256 with `buffers` and `bytes`.
///
/// # Safety
///
/// The kernel takes those buffers then `bytes`, and touches what the caller checked for `count` threads.
unsafe fn each(
    gpu: &Gpu,
    name: &'static str,
    count: usize,
    buffers: &[(&GpuBuffer, usize)],
    bytes: &[u8],
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // SAFETY: the caller's promise; threads past `count` return.
    unsafe { Ok(gpu.enqueue(&lib.0, name, [count.div_ceil(256), 1, 1], [256, 1, 1], buffers, bytes)?) }
}

pub(super) fn add_bias(gpu: &Gpu, y: &mut GpuBuffer, bias: &GpuBuffer, count: usize, width: usize) -> Result<()> {
    need(y, count)?;
    need(bias, width)?;
    if width == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "a bias of no values".into() });
    }
    // SAFETY: vision_add_bias(y, bias, VisionCount): `count` floats of y and `width` of bias (checked).
    unsafe { each(gpu, "vision_add_bias", count, &[(y, 0), (bias, 0)], &count_bytes(count, width, 0.0, 0.0)?) }
}

pub(super) fn clamp(gpu: &Gpu, x: &GpuBuffer, y: &GpuBuffer, count: usize, low: f32, high: f32) -> Result<()> {
    need(x, count)?;
    need(y, count)?;
    // SAFETY: vision_clamp(x, y, VisionCount): `count` floats of each (checked); x and y may be one buffer.
    unsafe { each(gpu, "vision_clamp", count, &[(x, 0), (y, 0)], &count_bytes(count, 1, low, high)?) }
}

pub(super) fn geglu_erf(gpu: &Gpu, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()> {
    need(g, count)?;
    need(u, count)?;
    // SAFETY: geglu_erf(g, u, VisionCount): `count` floats of each (checked).
    unsafe { each(gpu, "geglu_erf", count, &[(g, 0), (u, 0)], &count_bytes(count, 1, 0.0, 0.0)?) }
}

pub(super) fn gelu_exact(gpu: &Gpu, x: &mut GpuBuffer, count: usize) -> Result<()> {
    need(x, count)?;
    // SAFETY: vision_gelu_exact(x, VisionCount): `count` floats of x (checked).
    unsafe { each(gpu, "vision_gelu_exact", count, &[(x, 0)], &count_bytes(count, 1, 0.0, 0.0)?) }
}

pub(super) fn gelu_tanh(gpu: &Gpu, x: &mut GpuBuffer, count: usize) -> Result<()> {
    need(x, count)?;
    let k = (2.0 / std::f32::consts::PI).sqrt();
    // SAFETY: vision_gelu_tanh(x, VisionCount): `count` floats of x (checked).
    unsafe { each(gpu, "vision_gelu_tanh", count, &[(x, 0)], &count_bytes(count, 1, k, 0.0)?) }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn layer_norm(
    gpu: &Gpu,
    x: &GpuBuffer,
    y: &mut GpuBuffer,
    w: &GpuBuffer,
    b: &GpuBuffer,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<()> {
    need(x, rows * width)?;
    need(y, rows * width)?;
    need(w, width)?;
    need(b, width)?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // SAFETY: vision_layer_norm(x, y, w, b, VisionCount), a SIMD group a row: `rows` rows of `width` floats of x and y,
    // `width` of w and b (checked).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "vision_layer_norm",
            [rows, 1, 1],
            [32, 1, 1],
            &[(x, 0), (y, 0), (w, 0), (b, 0)],
            &count_bytes(rows * width, width, eps, 0.0)?,
        )?)
    }
}

/// ops::rms_norm of `rows` rows of x into y (which may be x).
pub(super) fn rms_norm(
    gpu: &Gpu,
    x: &GpuBuffer,
    y: &GpuBuffer,
    w: &GpuBuffer,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<()> {
    need(x, rows * width)?;
    need(y, rows * width)?;
    need(w, width)?;
    if rows == 0 || width == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // SAFETY: vision_rms_norm(x, out, w, VisionCount), a threadgroup a row: `rows` rows of `width` floats of x and y
    // (checked; each value read before the thread that reads it writes it, where they are one buffer), `width` of w.
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "vision_rms_norm",
            [rows, 1, 1],
            [256, 1, 1],
            &[(x, 0), (y, 0), (w, 0)],
            &count_bytes(rows * width, width, eps, 0.0)?,
        )?)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn by_head(
    gpu: &Gpu,
    src: &GpuBuffer,
    stride: usize,
    off: usize,
    dst: &mut GpuBuffer,
    turns: Option<&GpuBuffer>,
    n: usize,
    heads: usize,
    d: usize,
    part: usize,
) -> Result<()> {
    if n == 0 || heads == 0 || d == 0 {
        return Ok(());
    }
    need(src, (n - 1) * stride + off + heads * d)?;
    need(dst, heads * n * d)?;
    if let Some(turns) = turns {
        need(turns, n * d)?;
    }
    if !d.is_multiple_of(2) || part == 0 || !part.is_multiple_of(2) || !d.is_multiple_of(part) {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("heads of {d} in parts of {part}"),
        });
    }
    let mut bytes = (stride as u64).to_le_bytes().to_vec();
    for v in [off, n, heads, d, part, usize::from(turns.is_some())] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    bytes.extend([0u8; 4]);
    let count = n * heads * (d / 2);
    // SAFETY: vision_by_head(src, dst, turns, ByHead): reads the n rows of src and writes heads * n * d floats of dst
    // (checked); turns, read only when given (checked long enough), else src in its place, unread.
    unsafe { each(gpu, "vision_by_head", count, &[(src, 0), (dst, 0), (turns.unwrap_or(src), 0)], &bytes) }
}

/// VisionScores' bytes.
fn scores_bytes(n: usize, heads: usize, d: usize, q_first: usize, stride: usize, divisor: f32) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(32);
    for v in [n, heads, d, q_first] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    bytes.extend((stride as u64).to_le_bytes());
    bytes.extend(divisor.to_le_bytes());
    bytes.extend([0u8; 4]);
    Ok(bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention_in_tiles(
    gpu: &Gpu,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &mut GpuBuffer,
    n: usize,
    heads: usize,
    d: usize,
    divisor: f32,
    score_floats: usize,
) -> Result<()> {
    need(q, heads * n * d)?;
    need(k, heads * n * d)?;
    need(v, heads * n * d)?;
    need(out, n * heads * d)?;
    if n == 0 || heads == 0 {
        return Ok(());
    }
    if d > MAX_HEAD || d > 1024 {
        return Err(Error::Unsupported { path: Default::default(), detail: format!("vision heads of {d} values") });
    }
    let lib = kernels(gpu)?;
    let tile = (score_floats / (heads * n).max(1)).clamp(1, n);
    let stride = n;
    let scores = gpu.scratch(tile * heads * stride)?;
    // Every query sees all of the keys: the run [0, n).
    let n32 = u32_of(n)?;
    let range: Vec<f32> = (0..tile).flat_map(|_| [f32::from_bits(0), f32::from_bits(n32)]).collect();
    let mut ranges = gpu.scratch(range.len())?;
    gpu.upload_f32(&range, ranges.buffer_mut(), 0)?;
    let mut first = 0;
    while first < n {
        let t = tile.min(n - first);
        let bytes = scores_bytes(n, heads, d, first, stride, divisor)?;
        let mut rows_bytes = bytes.clone();
        rows_bytes.extend(u32_of(t)?.to_le_bytes());
        // SAFETY: vision_scores_rows(q, k, scores, VisionScores, tile), a SIMD group a threadgroup, grid (ceil(n / 8),
        // ceil(t / 4), heads): reads q and k ([heads, n, d], checked) for the keys below n and the queries below t of
        // the tile, and writes t * heads rows of `stride` >= n floats of scores (sized for a full tile).
        unsafe {
            gpu.enqueue(
                &lib.0,
                "vision_scores_rows",
                [n.div_ceil(8), t.div_ceil(4), heads],
                [32, 1, 1],
                &[(q, 0), (k, 0), (scores.buffer(), 0)],
                &rows_bytes,
            )?
        };
        // The language model's softmax of each (query, head) row over its run [0, n): AttentionShape with t tokens of
        // `heads` heads, the scores' stride, no sinks.
        let mut shape = Vec::with_capacity(28);
        for v in [t, heads, heads, d, stride] {
            shape.extend(u32_of(v)?.to_le_bytes());
        }
        shape.extend(1.0f32.to_le_bytes());
        shape.extend(0u32.to_le_bytes());
        // SAFETY: attention_softmax(scores, bounds, sinks, AttentionShape), grid (heads, t) of 256 threads: each
        // rewrites the n <= stride scores of its row in place (the run [0, n) the bounds give every query); no sinks
        // (the scores in their place, unread).
        unsafe {
            gpu.enqueue(
                &lib.0,
                "attention_softmax",
                [heads, t, 1],
                [256, 1, 1],
                &[(scores.buffer(), 0), (ranges.buffer(), 0), (scores.buffer(), 0)],
                &shape,
            )?
        };
        // SAFETY: vision_weighted_rows(scores, v, out, VisionScores, tile), a SIMD group a threadgroup, grid (ceil(d /
        // 8), ceil(t / 4), heads): reads the tile's t * heads softmaxed rows and v's columns below d, writes the t
        // queries' rows of `out` ([n, heads * d]), inside (checked above).
        unsafe {
            gpu.enqueue(
                &lib.0,
                "vision_weighted_rows",
                [d.div_ceil(8), t.div_ceil(4), heads],
                [32, 1, 1],
                &[(scores.buffer(), 0), (v, 0), (out, 0)],
                &rows_bytes,
            )?
        };
        first += t;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::steps::VisionGpu;
    use crate::vision::qwen3vl::{gelu_tanh as cpu_gelu_tanh, layer_norm as cpu_layer_norm};

    /// Floats of mixed size and sign from an LCG: the same on every run.
    fn floats(seed: u64, n: usize, range: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * range
            })
            .collect()
    }

    fn put(gpu: &Gpu, values: &[f32]) -> tensmath_metal::pool::PooledBuffer {
        let mut buffer = gpu.scratch(values.len().max(1)).unwrap();
        gpu.upload_f32(values, buffer.buffer_mut(), 0).unwrap();
        buffer
    }

    fn back(gpu: &Gpu, buffer: &GpuBuffer, len: usize) -> Vec<f32> {
        let mut out = vec![0.0; len];
        gpu.download_f32(buffer, 0, &mut out).unwrap();
        out
    }

    fn assert_same_bits(what: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.to_bits() == w.to_bits(), "{what}: value {i}: {g} against {w}");
        }
    }

    /// The layer norm, RMS norm, GELU, bias and clamp give the bits of the CPU tower's, for widths that are and are not
    /// whole SIMD groups.
    #[test]
    fn the_towers_elementwise_steps_give_the_bits_of_the_cpu() {
        let Some((gpu, _turn)) = super::super::testing::gpu() else { return };
        for width in [768, 770, 64, 31] {
            let rows = 5;
            let x = floats(width as u64, rows * width, 3.0);
            let (w, b) = (floats(7, width, 2.0), floats(8, width, 1.0));
            let mut want = x.clone();
            cpu_layer_norm(&mut want, width, &w, &b, 1e-6);
            let (xg, wg, bg) = (put(&gpu, &x), put(&gpu, &w), put(&gpu, &b));
            let mut yg = gpu.scratch(x.len()).unwrap();
            gpu.vision_layer_norm(xg.buffer(), yg.buffer_mut(), wg.buffer(), bg.buffer(), rows, width, 1e-6).unwrap();
            assert_same_bits(&format!("layer norm of width {width}"), &back(&gpu, yg.buffer(), x.len()), &want);
            let mut want = x.clone();
            tensmath::ops::rms_norm(&mut want, width, 1e-6, &w);
            let mut zg = gpu.scratch(x.len()).unwrap();
            gpu.vision_rms_norm_to(xg.buffer(), zg.buffer_mut(), wg.buffer(), rows, width, 1e-6).unwrap();
            assert_same_bits(&format!("rms norm of width {width}"), &back(&gpu, zg.buffer(), x.len()), &want);
            let mut ig = put(&gpu, &x);
            gpu.vision_rms_norm(ig.buffer_mut(), wg.buffer(), rows, width, 1e-6).unwrap();
            assert_same_bits(&format!("rms norm in place, width {width}"), &back(&gpu, ig.buffer(), x.len()), &want);
        }
        let x = floats(3, 5000, 6.0);
        let mut want = x.clone();
        cpu_gelu_tanh(&mut want);
        let mut xg = put(&gpu, &x);
        gpu.vision_gelu_tanh(xg.buffer_mut(), x.len()).unwrap();
        assert_same_bits("gelu", &back(&gpu, xg.buffer(), x.len()), &want);
        let u = floats(5, 5000, 2.0);
        let mut want = x.clone();
        crate::kernels::geglu_erf(&mut want, &u);
        let (mut xg, ug) = (put(&gpu, &x), put(&gpu, &u));
        gpu.geglu_erf(xg.buffer_mut(), ug.buffer(), x.len()).unwrap();
        assert_same_bits("exact gelu", &back(&gpu, xg.buffer(), x.len()), &want);
        let (mut want, mut xg) = (x.clone(), put(&gpu, &x));
        crate::kernels::gelu_exact(&mut want);
        gpu.vision_gelu_exact(xg.buffer_mut(), x.len()).unwrap();
        assert_same_bits("exact gelu, no gate", &back(&gpu, xg.buffer(), x.len()), &want);
        let bias = floats(4, 100, 1.0);
        let want: Vec<f32> = x.iter().enumerate().map(|(i, v)| v + bias[i % 100]).collect();
        let mut xg = put(&gpu, &x);
        gpu.vision_add_bias(xg.buffer_mut(), put(&gpu, &bias).buffer(), x.len(), 100).unwrap();
        assert_same_bits("bias", &back(&gpu, xg.buffer(), x.len()), &want);
        let want: Vec<f32> = x.iter().map(|v| v.clamp(-1.5, 2.0)).collect();
        let (xg, mut yg) = (put(&gpu, &x), gpu.scratch(x.len()).unwrap());
        gpu.vision_clamp(xg.buffer(), yg.buffer_mut(), x.len(), -1.5, 2.0).unwrap();
        assert_same_bits("clamp", &back(&gpu, yg.buffer(), x.len()), &want);
        let mut xg = put(&gpu, &x);
        gpu.vision_clamp_in_place(xg.buffer_mut(), x.len(), -1.5, 2.0).unwrap();
        assert_same_bits("clamp in place", &back(&gpu, xg.buffer(), x.len()), &want);
    }

    /// Laying a product out by head, with and without the rotary turns, and the attention over every patch give the
    /// bits of the CPU's (`vision::by_head`, `vision::attend`): patch counts that are not whole SIMD groups or key
    /// tiles, head sizes with a tail past 32 values, and tiles of few queries.
    #[test]
    fn attention_over_every_patch_gives_the_bits_of_the_cpu() {
        let Some((gpu, _turn)) = super::super::testing::gpu() else { return };
        for (n, heads, d) in [(77, 3, 64), (130, 2, 40), (5, 4, 32), (257, 2, 64)] {
            let width = heads * d;
            let stride = 3 * width;
            let qkv = floats(n as u64 + d as u64, n * stride, 2.0);
            let turns: Vec<f32> = floats(9, n * d, 1.0);
            let qkv_g = put(&gpu, &qkv);
            let turns_g = put(&gpu, &turns);
            let qkv_ref = &qkv;
            let part = |off: usize| move |p: usize| &qkv_ref[p * stride + off..p * stride + off + width];
            let copy = |from: &[f32], to: &mut [f32], _: usize| to.copy_from_slice(from);
            let want_v = crate::vision::by_head(part(2 * width), n, heads, d, copy);
            let mut vg = gpu.scratch(heads * n * d).unwrap();
            gpu.vision_by_head(qkv_g.buffer(), stride, 2 * width, vg.buffer_mut(), None, n, heads, d, d).unwrap();
            assert_same_bits("by head", &back(&gpu, vg.buffer(), heads * n * d), &want_v);
            for parts in [1usize, 2] {
                let size = d / parts;
                let half = size / 2;
                let turned = |from: &[f32], to: &mut [f32], p: usize| {
                    for j in 0..d / 2 {
                        let (c, s) =
                            (turns[(p * (d / 2) + j) * 2 % (n * d)], turns[(p * (d / 2) + j) * 2 % (n * d) + 1]);
                        let (a, b) = ((j / half) * size + j % half, (j / half) * size + j % half + half);
                        to[a] = from[a] * c - from[b] * s;
                        to[b] = from[a] * s + from[b] * c;
                    }
                };
                let want = crate::vision::by_head(part(0), n, heads, d, turned);
                let mut qg = gpu.scratch(heads * n * d).unwrap();
                gpu.vision_by_head(
                    qkv_g.buffer(),
                    stride,
                    0,
                    qg.buffer_mut(),
                    Some(turns_g.buffer()),
                    n,
                    heads,
                    d,
                    size,
                )
                .unwrap();
                assert_same_bits(
                    &format!("turned by head, {parts} parts"),
                    &back(&gpu, qg.buffer(), heads * n * d),
                    &want,
                );
            }
            let (q, k) = (
                crate::vision::by_head(part(0), n, heads, d, copy),
                crate::vision::by_head(part(width), n, heads, d, copy),
            );
            let divisor = (d as f32).sqrt();
            let want = crate::vision::attend(&q, &k, &want_v, n, heads, d, divisor);
            let (qg, kg, vg) = (put(&gpu, &q), put(&gpu, &k), put(&gpu, &want_v));
            for score_floats in [1 << 20, 3 * heads * n] {
                let mut out = gpu.scratch(n * width).unwrap();
                gpu.vision_attention_in_tiles(
                    qg.buffer(),
                    kg.buffer(),
                    vg.buffer(),
                    out.buffer_mut(),
                    n,
                    heads,
                    d,
                    divisor,
                    score_floats,
                )
                .unwrap();
                assert_same_bits(
                    &format!("attention of {n} patches, {heads} heads of {d}, tiles of {score_floats}"),
                    &back(&gpu, out.buffer(), n * width),
                    &want,
                );
            }
        }
    }
}
