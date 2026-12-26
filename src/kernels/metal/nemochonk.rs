//! nemochonk's steps on an Apple GPU (`nemochonk.metal`), with the names and arguments of NVIDIA's
//! (`cuda/graph/nemochonk.rs`), each the bits of its CPU function in `crate::model::nemochonk`.

use tensmath_metal::{Gpu, GpuBuffer, GpuVec};

use super::attention::kernels;
use super::u32_of;
use crate::error::{Error, Result};
use crate::model::nemochonk::DeltaSizes;

/// The most residual streams [`streams_write`] takes (`STREAMS_MAX` in nemochonk.metal).
const STREAMS_MAX: usize = 4;

/// The u32 values of a kernel's shape, as bytes.
fn shape(values: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(4 * values.len());
    for &v in values {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    Ok(bytes)
}

fn unsupported(detail: String) -> Error {
    Error::Unsupported { path: Default::default(), detail }
}

/// Queues `name`, a thread for each of `count` values.
///
/// # Safety
///
/// The kernel takes `buffers` and then `bytes`, touches what the caller checked for `count` threads, and returns above it.
unsafe fn each(
    gpu: &Gpu,
    name: &'static str,
    buffers: &[(&GpuBuffer, usize)],
    count: usize,
    bytes: &[u8],
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    // SAFETY: the caller's promise.
    unsafe { Ok(gpu.enqueue(&lib.0, name, [count.div_ceil(256), 1, 1], [256, 1, 1], buffers, bytes)?) }
}

/// `nemochonk::relu2_clamped` on the first `count` values of `x`, in place.
pub(crate) fn relu_sqr_clamped(gpu: &Gpu, x: &mut GpuBuffer, count: usize, limit: f32) -> Result<()> {
    x.check_range(0, 4 * count)?;
    let mut bytes = limit.to_le_bytes().to_vec();
    bytes.extend((1.0 / limit).to_le_bytes());
    bytes.extend(u32_of(count)?.to_le_bytes());
    // SAFETY: relu_sqr_clamped(x, ClampShape): count values of x (checked).
    unsafe { each(gpu, "relu_sqr_clamped", &[(x, 0)], count, &bytes) }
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
    if hc == 0 || from + count > stride {
        return Err(unsupported(format!("{count} values from {from} of {hc} streams of {stride}")));
    }
    streams.check_range(0, 4 * hc * stride)?;
    out.check_range(0, 4 * count)?;
    // SAFETY: streams_read(streams, w, out, ChonkStreams): reads values from .. from + count of hc streams (checked) and hc
    // weights, writes count values of out (checked).
    unsafe {
        let buffers = [(streams, 0), (w.buffer(), 0), (&*out, 0)];
        each(gpu, "streams_read", &buffers, count, &shape(&[hc, stride, from, count])?)
    }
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
    if !(1..=STREAMS_MAX).contains(&hc) || m.len() != hc * (hc + 1) {
        return Err(unsupported(format!("a mix of {hc} streams in {} weights", m.len())));
    }
    streams.check_range(0, 4 * hc * count)?;
    y.check_range(0, 4 * count)?;
    // SAFETY: streams_write(streams, y, m, ChonkStreams): touches hc runs of count values (checked), reads count of y
    // (checked) and hc (hc + 1) of m (checked); hc is at most STREAMS_MAX, its array's size.
    unsafe {
        let buffers = [(&*streams, 0), (y, 0), (m.buffer(), 0)];
        each(gpu, "streams_write", &buffers, count, &shape(&[hc, count, 0, count])?)
    }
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
    if heads == 0 || dt.len() != heads || a.len() != heads {
        return Err(unsupported(format!("{} and {} values for {heads} heads", dt.len(), a.len())));
    }
    alpha.check_range(0, 4 * count_a)?;
    beta.check_range(0, 4 * count_b)?;
    // SAFETY: delta_product_gates(alpha, beta, dt, a, ChonkGates): count_a values of alpha and count_b of beta (checked),
    // and heads of dt and a (checked).
    unsafe {
        let buffers = [(&*alpha, 0), (&*beta, 0), (dt.buffer(), 0), (a.buffer(), 0)];
        each(gpu, "delta_product_gates", &buffers, count_a.max(count_b), &shape(&[heads, count_a, count_b])?)
    }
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
        return Err(unsupported(format!(
            "a delta product of {updates} updates with keys of {d} and values of {v} on the GPU"
        )));
    }
    let size = heads * d * v;
    conv.check_range(4 * at * width, 4 * n * width)?;
    g.check_range(4 * at * heads, 4 * n * heads)?;
    beta.check_range(4 * at * heads * updates, 4 * n * heads * updates)?;
    state.check_range(0, 4 * size)?;
    out.check_range(4 * at * heads * v, 4 * n * heads * v)?;
    if let Some((snaps, first)) = &snap {
        snaps.check_range(4 * first * size, 4 * n * size)?;
    }
    if n == 0 || heads == 0 {
        return Ok(());
    }
    let mut bytes = shape(&[n, heads, width])?;
    bytes.extend((d as f32).sqrt().to_le_bytes());
    bytes.extend(u32::from(snap.is_some()).to_le_bytes());
    // Without a window the pointer is not used; `conv` stands in for it.
    let (snaps, snaps_at) = match &snap {
        Some((snaps, first)) => (&**snaps, 4 * first * size),
        None => (conv, 0),
    };
    let lib = kernels(gpu)?;
    let buffers = [
        (conv, 4 * at * width),
        (g, 4 * at * heads),
        (beta, 4 * at * heads * updates),
        (&*state, 0),
        (&*out, 4 * at * heads * v),
        (snaps, snaps_at),
    ];
    // SAFETY: delta_product(conv, g, beta, state, out, snaps, ProductShape), a threadgroup of 64 threads a head: it reads n
    // rows of `width` values of conv, n heads of g and n heads 3 of beta, touches heads 128 64 values of state, writes n
    // heads 64 of out and with a window n states of snaps (all checked; the sizes are the kernel's own, checked).
    unsafe { Ok(gpu.enqueue(&lib.0, "delta_product", [heads, 1, 1], [64, 1, 1], &buffers, &bytes)?) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::math;
    use crate::model::nemochonk::{delta_product as on_cpu, relu2_clamped};

    /// Values of both signs up to `scale`, the same on every run.
    fn values(seed: u64, n: usize, scale: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    fn same(what: &str, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{what}");
        let at = got.iter().zip(want).position(|(a, b)| a.to_bits() != b.to_bits());
        assert!(at.is_none(), "{what}: value {at:?} is {:?}, not {:?}", got[at.unwrap()], want[at.unwrap()]);
    }

    /// Each kernel against its CPU function, bit for bit: the bounded activation, the streams' read and write, the gates, and
    /// the delta product over three calls (the state carried between them), with and without the state after each token.
    #[test]
    fn the_kernels_give_the_bits_of_the_cpu() {
        let Some((gpu, _turn)) = super::super::testing::gpu() else { return };
        let vector = |v: &[f32]| gpu.upload_vector(v).unwrap().unwrap();
        let upload = |v: &[f32]| {
            let mut buffer = gpu.zeroed(4 * v.len()).unwrap();
            gpu.upload_f32(v, &mut buffer, 0).unwrap();
            buffer
        };
        let back = |b: &GpuBuffer, n: usize| {
            let mut v = vec![0.0f32; n];
            gpu.download_f32(b, 0, &mut v).unwrap();
            v
        };
        let x = values(210, 1000, 40.0);
        let mut want = x.clone();
        relu2_clamped(&mut want, 16.0);
        let mut x_gpu = upload(&x);
        relu_sqr_clamped(&gpu, &mut x_gpu, x.len(), 16.0).unwrap();
        same("bounded relu2", &back(&x_gpu, x.len()), &want);
        // Three streams of 300 values: read from value 40 on; written with a mix that is diagonal but for one weight.
        let (hc, len, from) = (3usize, 300usize, 40usize);
        let (streams, y, w) = (values(211, hc * len, 3.0), values(212, len, 3.0), values(213, hc, 1.0));
        let want: Vec<f32> =
            (from..len).map(|i| (0..hc).fold(0.0f32, |acc, s| acc + streams[s * len + i] * w[s])).collect();
        let (mut s_gpu, mut out) = (upload(&streams), upload(&vec![0.0; len - from]));
        streams_read(&gpu, &s_gpu, &vector(&w), &mut out, len, from, len - from).unwrap();
        same("streams read", &back(&out, len - from), &want);
        let m = [0.98f32, 0.0, 0.0, 0.0, 0.97, 0.1, 0.0, 0.0, 0.99, 0.3, 0.2, 0.7];
        let want: Vec<f32> = (0..hc * len)
            .map(|at| {
                let (s, i) = (at / len, at % len);
                let mixed = (0..hc)
                    .filter(|r| m[s * hc + r] != 0.0)
                    .fold(0.0f32, |acc, r| acc + streams[r * len + i] * m[s * hc + r]);
                mixed + y[i] * m[hc * hc + s]
            })
            .collect();
        streams_write(&gpu, &mut s_gpu, &upload(&y), &vector(&m), hc, len).unwrap();
        same("streams write", &back(&s_gpu, hc * len), &want);
        let sizes = DeltaSizes { heads: 3, d: 128, v: 64, updates: 3 };
        let (heads, width, size) = (3usize, 3 * (128 + 3 * (128 + 64)), 3 * 128 * 64);
        let (dt, a) = (values(214, heads, 1.0), values(215, heads, 1.0).iter().map(|v| -v.abs()).collect::<Vec<_>>());
        let mut state = values(216, size, 0.1);
        let mut state_gpu = upload(&state);
        for (call, n) in [1usize, 5, 2].into_iter().enumerate() {
            let seed = 220 + 10 * call as u64;
            let conv = values(seed, n * width, 0.2);
            let (alpha, beta) = (values(seed + 1, n * heads, 2.0), values(seed + 2, n * heads * 3, 2.0));
            let (mut a_gpu, mut b_gpu) = (upload(&alpha), upload(&beta));
            delta_product_gates(&gpu, &mut a_gpu, &mut b_gpu, &vector(&dt), &vector(&a), n, sizes).unwrap();
            let g: Vec<f32> =
                alpha.iter().enumerate().map(|(i, v)| math::softplus(v + dt[i % heads]) * a[i % heads]).collect();
            let beta: Vec<f32> = beta.iter().map(|&v| math::sigmoid(v)).collect();
            same("decays", &back(&a_gpu, n * heads), &g);
            same("betas", &back(&b_gpu, n * heads * 3), &beta);
            // A token at a time on the CPU, for the state after each.
            let (mut want, mut states) = (Vec::new(), Vec::new());
            for t in 0..n {
                let row = &conv[t * width..(t + 1) * width];
                let decay: Vec<f32> = g[t * heads..(t + 1) * heads].iter().map(|&g| math::exp(g)).collect();
                let beta = &beta[t * heads * 3..(t + 1) * heads * 3];
                want.extend(on_cpu(&row[..384], &row[384..1536], &row[1536..], &decay, beta, &mut state, 1, sizes));
                states.extend_from_slice(&state);
            }
            let conv_gpu = upload(&conv);
            let mut plain_state = upload(&back(&state_gpu, size));
            let (mut out, mut plain) = (upload(&vec![0.0; want.len()]), upload(&vec![0.0; want.len()]));
            let mut snaps = upload(&vec![0.0; (n + 1) * size]);
            // In two parts, as a checkpoint cuts a call, without the states kept.
            let first = n / 2;
            for (from, count) in [(0, first), (first, n - first)] {
                let (state, out) = (&mut plain_state, &mut plain);
                delta_product(&gpu, &conv_gpu, &a_gpu, &b_gpu, state, out, count, width, sizes, None, from).unwrap();
            }
            let snap = Some((&mut snaps, 1));
            let (state_on, out_on) = (&mut state_gpu, &mut out);
            delta_product(&gpu, &conv_gpu, &a_gpu, &b_gpu, state_on, out_on, n, width, sizes, snap, 0).unwrap();
            same("delta product", &back(&out, want.len()), &want);
            same("delta product in two parts", &back(&plain, want.len()), &want);
            same("its state", &back(&state_gpu, size), &state);
            same("its state in two parts", &back(&plain_state, size), &state);
            same("states after each token", &back(&snaps, (n + 1) * size)[size..], &states);
        }
    }
}
