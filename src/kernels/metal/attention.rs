//! Attention over the KV cache on an Apple GPU (`attention.metal`): the CPU's bits in both modes (the CPU's fast mode
//! keeps the exact attention too), for caches of half-precision rows.

use tensmath_metal::{Gpu, GpuBuffer, GpuVec, Library};

use super::not_yet;
use crate::error::{Error, Result};

/// tenslib's own kernels on an Apple GPU (attention, the quantised cache), compiled once a GPU.
pub(super) struct Kernels(pub(super) Library);

const SOURCE: &str = concat!(
    include_str!("attention.metal"),
    include_str!("kv.metal"),
    include_str!("recurrent.metal"),
    include_str!("inkling.metal"),
    include_str!("moe.metal"),
    include_str!("nemochonk.metal"),
    include_str!("vision.metal")
);

/// The kernels for `gpu`, compiled on first use.
pub(super) fn kernels(gpu: &Gpu) -> Result<std::sync::Arc<Kernels>> {
    Ok(gpu.extension(|gpu| Ok(Kernels(gpu.compile(SOURCE)?)))?)
}

/// The attention of `ranges.len()` tokens of `n_head` heads of `d` values of `q` (from element `q_at`) over the
/// cached keys `kc` and values `vc` (rows of `n_head_kv * d` halves), token t over the run `ranges[t]`, whose bounds
/// `bounds` holds from element `bounds_at` (two u32 a token), into `out` from element `out_at`.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    gpu: &Gpu,
    q: &GpuBuffer,
    q_at: usize,
    kc: &GpuBuffer,
    vc: &GpuBuffer,
    ranges: &[(usize, usize)],
    bounds: &GpuBuffer,
    bounds_at: usize,
    out: &mut GpuBuffer,
    out_at: usize,
    (n_head, n_head_kv, d): (usize, usize, usize),
    kq_scale: f32,
    sinks: Option<&GpuVec>,
    kv_type: crate::model::kv_cache::CacheType,
) -> Result<()> {
    if kv_type.is_quantised() {
        return Err(not_yet("attention over a quantised cache"));
    }
    let n = ranges.len();
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) || d == 0 {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("attention of {n_head} heads over {n_head_kv} key heads of {d}"),
        });
    }
    if let Some(s) = sinks
        && s.len() < n_head
    {
        return Err(Error::Unsupported { path: Default::default(), detail: "a sink per query head".into() });
    }
    let longest = ranges.iter().map(|&(lo, hi)| hi.saturating_sub(lo)).max().unwrap_or(0);
    let cached = ranges.iter().map(|&(_, hi)| hi).max().unwrap_or(0);
    let kvw = n_head_kv * d;
    q.check_range(4 * q_at, 4 * n * n_head * d)?;
    out.check_range(4 * out_at, 4 * n * n_head * d)?;
    bounds.check_range(4 * bounds_at, 8 * n)?;
    kc.check_range(0, 2 * cached * kvw)?;
    vc.check_range(0, 2 * cached * kvw)?;
    if n * n_head == 0 {
        return Ok(());
    }
    let kernels = kernels(gpu)?;
    let stride = longest.max(1).next_multiple_of(4);
    let scores = gpu.scratch(n * n_head * stride)?;
    let mut shape = Vec::with_capacity(28);
    for v in [n, n_head, n_head_kv, d, stride] {
        shape.extend(super::u32_of(v)?.to_le_bytes());
    }
    shape.extend(kq_scale.to_le_bytes());
    shape.extend(u32::from(sinks.is_some()).to_le_bytes());
    let lib = &kernels.0;
    let b = 4 * bounds_at;
    // Heads of a multiple of 32 values: the kernels that reduce 32 sums together (the same bits).
    //
    // DECISION: for every call, one token too. On the M6 (32 tokens after 2,032, one at a time): Llama-3.1-8B 1,268 ms
    // with the kernels that reduce each sum alone, 1,243 with these; LFM2.5-8B-A1B 338 and 326; after 20 tokens the
    // same within 1%. A 511-token prompt's attention 183 ms to 86 (the 8B).
    let rows = d.is_multiple_of(32);
    let group = n_head / n_head_kv;
    // Heads a SIMD group of the rows kernels takes: the largest power of two up to the group, at most 8.
    let h = [8, 4, 2, 1].into_iter().find(|&h| h <= group).unwrap_or(1);
    let scores_name = match h {
        8 => "attention_scores_rows8",
        4 => "attention_scores_rows4",
        2 => "attention_scores_rows2",
        _ => "attention_scores_rows1",
    };
    if rows {
        // SAFETY: attention_scores_rows<h>(q, kc, bounds, scores, AttentionShape), grid (ceil(longest / (32 / h)),
        // n_head_kv * ceil(group / h), n) of 32 threads: a SIMD group of token t reads its bounds (inside, checked),
        // keys lo + p < hi <= cached of kc (clamped below hi; inside, checked) and its heads' q (heads of its key head,
        // below n_head), and writes scores p < len <= stride of those (token, head) rows.
        unsafe {
            gpu.enqueue(
                lib,
                scores_name,
                [longest.div_ceil(32 / h).max(1), n_head_kv * group.div_ceil(h), n],
                [32, 1, 1],
                &[(q, 4 * q_at), (kc, 0), (bounds, b), (scores.buffer(), 0)],
                &shape,
            )
        }?;
    } else {
        // SAFETY: attention_scores(q, kc, bounds, scores, AttentionShape), grid (ceil(longest / 64), n_head, n) of 256
        // threads: token t's SIMD groups read its two bounds (the caller's `bounds` holds `ranges`, checked inside), the
        // head's d values of q and keys lo + p < hi <= cached of kc (inside, checked), and write scores p < len <= stride
        // of the (token, head)'s row, inside the n * n_head * stride floats of `scores`.
        unsafe {
            gpu.enqueue(
                lib,
                "attention_scores",
                [longest.div_ceil(64).max(1), n_head, n],
                [256, 1, 1],
                &[(q, 4 * q_at), (kc, 0), (bounds, b), (scores.buffer(), 0)],
                &shape,
            )
        }?;
    }
    weigh(gpu, scores.buffer(), stride, bounds, bounds_at, sinks, vc, out, out_at, (n, n_head, n_head_kv, d))
}

/// The last two steps of [`attention`] on scores already written (`stride` floats a (token, head) row, the runs'
/// bounds in `bounds` from element `bounds_at`): the softmax of each row in place (with the sinks where given), then the
/// weighted sum of the values `vc` into `out` from element `out_at`. The caller has checked the buffers' ranges.
#[allow(clippy::too_many_arguments)]
fn weigh(
    gpu: &Gpu,
    scores: &GpuBuffer,
    stride: usize,
    bounds: &GpuBuffer,
    bounds_at: usize,
    sinks: Option<&GpuVec>,
    vc: &GpuBuffer,
    out: &mut GpuBuffer,
    out_at: usize,
    (n, n_head, n_head_kv, d): (usize, usize, usize, usize),
) -> Result<()> {
    let kernels = kernels(gpu)?;
    let lib = &kernels.0;
    let b = 4 * bounds_at;
    let mut shape = Vec::with_capacity(28);
    for v in [n, n_head, n_head_kv, d, stride] {
        shape.extend(super::u32_of(v)?.to_le_bytes());
    }
    shape.extend(1.0f32.to_le_bytes());
    shape.extend(u32::from(sinks.is_some()).to_le_bytes());
    let sink_buffer = sinks.map_or(scores, |s| &s.buffer);
    let rows = d.is_multiple_of(32);
    let group = n_head / n_head_kv;
    let h = [8, 4, 2, 1].into_iter().find(|&h| h <= group).unwrap_or(1);
    let weigh_name = match h {
        8 => "attention_weigh_rows8",
        4 => "attention_weigh_rows4",
        2 => "attention_weigh_rows2",
        _ => "attention_weigh_rows1",
    };
    // SAFETY: attention_softmax(scores, bounds, sinks, AttentionShape), grid (n_head, n) of 256 threads: each
    // rewrites the len <= stride scores of its row in place, and reads sinks[h] only with has_sinks (checked long
    // enough above).
    unsafe {
        gpu.enqueue(
            lib,
            "attention_softmax",
            [n_head, n, 1],
            [256, 1, 1],
            &[(scores, 0), (bounds, b), (sink_buffer, 0)],
            &shape,
        )
    }?;
    if rows {
        // SAFETY: attention_weigh_rows<h>(scores, vc, bounds, out, AttentionShape), grid (d / (32 / h), n_head_kv *
        // ceil(group / h), n) of 32 threads: it reads its heads' scores below len, value rows lo .. hi <= cached
        // (inside, checked) and writes those (token, head)'s d values of out from the offset (inside, checked).
        unsafe {
            gpu.enqueue(
                lib,
                weigh_name,
                [d / (32 / h), n_head_kv * group.div_ceil(h), n],
                [32, 1, 1],
                &[(scores, 0), (vc, 0), (bounds, b), (out, 4 * out_at)],
                &shape,
            )
        }?;
        return Ok(());
    }
    // SAFETY: attention_weigh(scores, vc, bounds, out, AttentionShape), grid (ceil(d / 8), n_head_kv, n) of 32
    // threads: it reads the rows' scores, value rows below hi <= cached (inside, checked) and writes the (token,
    // head)'s d values of out from the offset (inside, checked).
    unsafe {
        gpu.enqueue(
            lib,
            "attention_weigh",
            [d.div_ceil(8), n_head_kv, n],
            [32, 1, 1],
            &[(scores, 0), (vc, 0), (bounds, b), (out, 4 * out_at)],
            &shape,
        )
    }?;
    Ok(())
}

/// [`attention`]'s softmax and weighted sum on scores another kernel wrote (inkling2_loop's, with its relative-position
/// bias): `GraphGpu::attention_weigh`.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_weigh(
    gpu: &Gpu,
    bounds: &GpuBuffer,
    bounds_at: usize,
    scores: &GpuBuffer,
    stride: usize,
    vc: &GpuBuffer,
    cached: usize,
    out: &mut GpuBuffer,
    out_at: usize,
    (n, n_head, n_head_kv, d): (usize, usize, usize, usize),
    sinks: Option<&GpuVec>,
) -> Result<()> {
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) || d == 0 {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("attention of {n_head} heads over {n_head_kv} key heads of {d}"),
        });
    }
    if sinks.is_some_and(|s| s.len() < n_head) {
        return Err(Error::Unsupported { path: Default::default(), detail: "a sink per query head".into() });
    }
    vc.check_range(0, 2 * cached * n_head_kv * d)?;
    bounds.check_range(4 * bounds_at, 8 * n)?;
    scores.check_range(0, 4 * n * n_head * stride)?;
    out.check_range(4 * out_at, 4 * n * n_head * d)?;
    if n * n_head == 0 {
        return Ok(());
    }
    weigh(gpu, scores, stride, bounds, bounds_at, sinks, vc, out, out_at, (n, n_head, n_head_kv, d))
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::*;
    use crate::model::kv_cache::CacheType;

    /// Values near 1 of both signs, the same on every run.
    fn values(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
            })
            .collect()
    }

    /// The CPU's attention (model/attention.rs) of each token over its run, written out with tensmath's functions.
    #[allow(clippy::too_many_arguments)]
    fn cpu(
        q: &[f32],
        kc: &[f16],
        vc: &[f16],
        ranges: &[(usize, usize)],
        (n_head, n_head_kv, d): (usize, usize, usize),
        scale: f32,
        sinks: Option<&[f32]>,
    ) -> Vec<f32> {
        let kvw = n_head_kv * d;
        let mut out = vec![0.0f32; ranges.len() * n_head * d];
        for (t, &(lo, hi)) in ranges.iter().enumerate() {
            for h in 0..n_head {
                let kv = h / (n_head / n_head_kv);
                let qh = &q[(t * n_head + h) * d..(t * n_head + h + 1) * d];
                let mut scores: Vec<f32> = (lo..hi)
                    .map(|j| {
                        let k: Vec<f32> =
                            kc[j * kvw + kv * d..j * kvw + (kv + 1) * d].iter().map(|v| v.to_f32()).collect();
                        scale * tensmath::dot::dot(qh, &k)
                    })
                    .collect();
                match sinks {
                    Some(s) => tensmath::ops::softmax_with_sink(&mut scores, s[h]),
                    None => tensmath::ops::softmax(&mut scores),
                }
                let o = &mut out[(t * n_head + h) * d..(t * n_head + h + 1) * d];
                let terms = (lo..hi).zip(&scores).map(|(j, &w)| (j, w, &vc[j * kvw + kv * d..j * kvw + (kv + 1) * d]));
                tensmath::dot::weighted_sum_halves(o, terms, &mut Vec::new());
            }
        }
        out
    }

    /// Several tokens, each over its own run (a prompt's growing runs, a window, an empty run), grouped heads, heads of
    /// 128 and of other sizes, with and without sinks: the CPU's bits.
    #[test]
    fn attention_on_the_gpu_is_the_cpus() {
        let Some((gpu, _turn)) = super::super::testing::gpu() else { return };
        for ((n_head, n_head_kv, d), many) in
            [(8, 2, 128), (4, 4, 64), (6, 2, 80), (2, 1, 40), (12, 2, 64), (16, 2, 64), (4, 2, 32)]
                .into_iter()
                .flat_map(|shape| [(shape, false), (shape, true)])
        {
            let cached = 300;
            let kvw = n_head_kv * d;
            let kc: Vec<f16> = values(d as u64, cached * kvw).iter().map(|v| f16::from_f32(*v)).collect();
            let vc: Vec<f16> = values(d as u64 + 1, cached * kvw).iter().map(|v| f16::from_f32(*v)).collect();
            // Six tokens, then a prompt's many.
            let mut ranges = vec![(0, 1), (0, 37), (5, 290), (200, 300), (7, 7), (31, 33)];
            if many {
                ranges.extend((0..14).map(|i| (3 + i, 70 + 9 * i)));
                ranges.extend([(64, 96), (95, 97), (0, 300)]);
            }
            let n = ranges.len();
            let q = values(d as u64 + 2, n * n_head * d);
            let sinks = values(d as u64 + 3, n_head);
            let halves = |v: &[f16]| -> Vec<u8> { v.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect() };
            let mut kb = gpu.zeroed(2 * cached * kvw).unwrap();
            gpu.upload_bytes(&halves(&kc), &mut kb, 0).unwrap();
            let mut vb = gpu.zeroed(2 * cached * kvw).unwrap();
            gpu.upload_bytes(&halves(&vc), &mut vb, 0).unwrap();
            let mut qb = gpu.zeroed(4 * (3 + q.len())).unwrap();
            gpu.upload_f32(&q, &mut qb, 3).unwrap();
            let bounds: Vec<u8> =
                ranges.iter().flat_map(|&(lo, hi)| [lo as u32, hi as u32]).flat_map(u32::to_le_bytes).collect();
            let mut bb = gpu.zeroed(8 + bounds.len()).unwrap();
            gpu.upload_bytes(&bounds, &mut bb, 8).unwrap();
            let sinks_v = gpu.upload_vector(&sinks).unwrap().unwrap();
            let scale = 1.0 / (d as f32).sqrt();
            for with_sinks in [false, true] {
                let mut out = gpu.zeroed(4 * (5 + n * n_head * d)).unwrap();
                let s = with_sinks.then_some(&sinks_v);
                let shape = (n_head, n_head_kv, d);
                attention(&gpu, &qb, 3, &kb, &vb, &ranges, &bb, 2, &mut out, 5, shape, scale, s, CacheType::default())
                    .unwrap();
                let mut got = vec![0.0f32; n * n_head * d];
                gpu.download_f32(&out, 5, &mut got).unwrap();
                let want = cpu(&q, &kc, &vc, &ranges, shape, scale, with_sinks.then_some(&sinks[..]));
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        g.to_bits() == w.to_bits(),
                        "{shape:?} sinks {with_sinks}, {n} tokens: value {i}: {g} against {w}"
                    );
                }
            }
        }
    }
}
