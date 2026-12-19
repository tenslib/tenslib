//! The recurrent blocks' steps on an Apple GPU (`recurrent.metal`): NVIDIA's kernels' arithmetic, so the CPU's bits.

use tensmath_metal::{Gpu, GpuBuffer, GpuVec};

use super::attention::kernels;
use super::{MAX_CONV, u32_of};
use crate::error::{Error, Result};

/// The bytes of the kernels' ConvShape.
fn conv_shape(n: usize, width: usize, taps: usize, silu: bool, first: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(20);
    for v in [n, width, taps, usize::from(silu), first] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    Ok(bytes)
}

/// The error of a convolution the kernels do not take.
fn taps_error(taps: usize) -> Error {
    Error::Unsupported {
        path: Default::default(),
        detail: format!("a convolution of {taps} taps; the GPU takes 1 to {MAX_CONV}"),
    }
}

/// conv_window of `n` rows of `width` channels of `x` over the history `state` (taps - 1 rows), with the kernel `w`,
/// into `y` (silu of each sum with `silu`); `state` becomes the new history. With `snap`, the histories after each
/// token into slots `first ..` of a window first.
#[allow(clippy::too_many_arguments)]
pub(super) fn ssm_conv(
    gpu: &Gpu,
    x: &GpuBuffer,
    state: &mut GpuBuffer,
    w: &GpuVec,
    y: &mut GpuBuffer,
    n: usize,
    width: usize,
    taps: usize,
    silu: bool,
    snap: Option<(&mut GpuBuffer, usize)>,
) -> Result<()> {
    if taps == 0 || taps > MAX_CONV {
        return Err(taps_error(taps));
    }
    x.check_range(0, 4 * n * width)?;
    y.check_range(0, 4 * n * width)?;
    state.check_range(0, 4 * (taps - 1) * width)?;
    if w.len() != width * taps {
        return Err(Error::Unsupported { path: Default::default(), detail: "a kernel per channel".into() });
    }
    if width == 0 || n == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let groups = width.div_ceil(256);
    if let Some((snaps, first)) = snap {
        let size = (taps - 1) * width;
        snaps.check_range(4 * first * size, 4 * n * size)?;
        let bytes = conv_shape(n, width, taps, silu, 0)?;
        // SAFETY: ssm_conv_history(x, state, snaps, ConvShape) with first 0, a thread a channel: it reads what ssm_conv
        // reads of x and state (checked above) and writes n histories of (taps - 1) * width from slot `first`
        // (checked above).
        unsafe {
            gpu.enqueue(
                &lib.0,
                "ssm_conv_history",
                [groups, 1, 1],
                [256, 1, 1],
                &[(x, 0), (state, 0), (snaps, 4 * first * size)],
                &bytes,
            )
        }?;
    }
    let bytes = conv_shape(n, width, taps, silu, 0)?;
    if n > 1 {
        // SAFETY: ssm_conv_tokens(x, state, w, y, ConvShape), grid (ceil(width / 256), n), a thread a (token,
        // channel): it reads the rows of x and state the token's sum needs (inside, checked above) and width * taps
        // weights (checked), and writes the token's row of y.
        unsafe {
            gpu.enqueue(
                &lib.0,
                "ssm_conv_tokens",
                [groups, n, 1],
                [256, 1, 1],
                &[(x, 0), (state, 0), (&w.buffer, 0), (y, 0)],
                &bytes,
            )
        }?;
        // SAFETY: ssm_conv_keep(x, state, ConvShape), a thread a channel: it reads the last rows of x and of state and
        // writes taps - 1 rows of state (inside, checked above), after the sums above have read them (in queue order).
        return unsafe {
            Ok(gpu.enqueue(&lib.0, "ssm_conv_keep", [groups, 1, 1], [256, 1, 1], &[(x, 0), (state, 0)], &bytes)?)
        };
    }
    // SAFETY: ssm_conv(x, state, w, y, ConvShape), a thread a channel: it reads n rows of x, writes as many of y,
    // reads and writes taps - 1 rows of state and reads width * taps weights (all inside, checked above); taps <=
    // MAX_CONV, the size of its local array.
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ssm_conv",
            [groups, 1, 1],
            [256, 1, 1],
            &[(x, 0), (state, 0), (&w.buffer, 0), (y, 0)],
            &bytes,
        )?)
    }
}

/// The history conv_window leaves after token `t` of `x` (over `state`), into `dst` from element `dst_at`.
#[allow(clippy::too_many_arguments)]
pub(super) fn conv_history_at(
    gpu: &Gpu,
    x: &GpuBuffer,
    state: &GpuBuffer,
    dst: &mut GpuBuffer,
    dst_at: usize,
    t: usize,
    width: usize,
    taps: usize,
) -> Result<()> {
    if taps == 0 || taps > MAX_CONV || width == 0 {
        return Ok(());
    }
    let size = (taps - 1) * width;
    x.check_range(0, 4 * (t + 1) * width)?;
    state.check_range(0, 4 * size)?;
    dst.check_range(4 * dst_at, 4 * size)?;
    let lib = kernels(gpu)?;
    let bytes = conv_shape(t + 1, width, taps, false, t)?;
    // SAFETY: ssm_conv_history(x, state, snaps, ConvShape) with first t and n t + 1, a thread a channel: it reads rows
    // up to t of x and the history in state (checked above) and writes one history at dst_at (checked above).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ssm_conv_history",
            [width.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(x, 0), (state, 0), (dst, 4 * dst_at)],
            &bytes,
        )?)
    }
}

/// Model::linear_attention's gates, in place on `count` values of `heads` heads a token: beta = sigmoid(beta), alpha =
/// softplus(alpha + dt[h]) * a[h].
pub(super) fn ssm_gates(
    gpu: &Gpu,
    beta: &mut GpuBuffer,
    alpha: &mut GpuBuffer,
    dt: &GpuVec,
    a: &GpuVec,
    heads: usize,
    count: usize,
) -> Result<()> {
    beta.check_range(0, 4 * count)?;
    alpha.check_range(0, 4 * count)?;
    if dt.len() < heads || a.len() < heads || heads == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "a gate's values a head".into() });
    }
    if count == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let mut bytes = u32_of(heads)?.to_le_bytes().to_vec();
    bytes.extend(u32_of(count)?.to_le_bytes());
    // SAFETY: ssm_gates(beta, alpha, dt, a, GateShape), a thread a value: count values of beta and alpha (checked) and
    // dt[h], a[h] for h < heads (checked).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "ssm_gates",
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(beta, 0), (alpha, 0), (&dt.buffer, 0), (&a.buffer, 0)],
            &bytes,
        )?)
    }
}

/// The largest state (threads of a threadgroup) of the gated delta steps.
const MAX_STATE: usize = 1024;

/// The bytes of the kernels' DeltaShape.
fn delta_shape(n: usize, hv: usize, hk: usize, width: usize, s: usize, snap: bool) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(24);
    for v in [n, hv, hk, width] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    bytes.extend((s as f32).sqrt().to_le_bytes());
    bytes.extend(u32::from(snap).to_le_bytes());
    Ok(bytes)
}

/// Model::linear_attention's gated delta step of tokens `at .. at + n` (`gated_delta` in recurrent.metal): `hv` value
/// heads over `hk` key heads, states of `s`, rows of `width`; with `snap`, the states after each token into slots
/// `first ..` of a window. Exact in both modes (NVIDIA's fast mode has a chunked kernel of its own for prompts).
#[allow(clippy::too_many_arguments)]
pub(super) fn gated_delta(
    gpu: &Gpu,
    conv: &GpuBuffer,
    g: &GpuBuffer,
    beta: &GpuBuffer,
    state: &mut GpuBuffer,
    out: &mut GpuBuffer,
    (n, hv, hk, s, width): (usize, usize, usize, usize, usize),
    snap: Option<(&mut GpuBuffer, usize)>,
    at: usize,
) -> Result<()> {
    if s == 0 || s > MAX_STATE || hk == 0 || !hv.is_multiple_of(hk) || width < 2 * hk * s + hv * s {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("a gated delta step with state {s}, {hv} value and {hk} key heads, rows of {width}"),
        });
    }
    delta(gpu, "gated_delta", conv, (g, at * hv, n * hv), beta, state, out, (n, hv, hk, s, width), snap, at)
}

/// Model::kda_attention's delta rule of tokens `at .. at + n` (`gated_delta_kda`): as [`gated_delta`] with as many key
/// heads as value heads and a decay a state row.
#[allow(clippy::too_many_arguments)]
pub(super) fn gated_delta_kda(
    gpu: &Gpu,
    conv: &GpuBuffer,
    decay: &GpuBuffer,
    beta: &GpuBuffer,
    state: &mut GpuBuffer,
    out: &mut GpuBuffer,
    (n, hv, s, width): (usize, usize, usize, usize),
    snap: Option<(&mut GpuBuffer, usize)>,
    at: usize,
) -> Result<()> {
    if s == 0 || s > MAX_STATE || width < 3 * hv * s {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("a KDA delta step with state {s} and {hv} heads, rows of {width}"),
        });
    }
    let dec = (decay, at * hv * s, n * hv * s);
    delta(gpu, "gated_delta_kda", conv, dec, beta, state, out, (n, hv, hv, s, width), snap, at)
}

/// Queues `kernel` (gated_delta or gated_delta_kda) after checking every range.
#[allow(clippy::too_many_arguments)]
fn delta(
    gpu: &Gpu,
    kernel: &'static str,
    conv: &GpuBuffer,
    (gate, gate_at, gate_len): (&GpuBuffer, usize, usize),
    beta: &GpuBuffer,
    state: &mut GpuBuffer,
    out: &mut GpuBuffer,
    (n, hv, hk, s, width): (usize, usize, usize, usize, usize),
    snap: Option<(&mut GpuBuffer, usize)>,
    at: usize,
) -> Result<()> {
    conv.check_range(4 * at * width, 4 * n * width)?;
    gate.check_range(4 * gate_at, 4 * gate_len)?;
    beta.check_range(4 * at * hv, 4 * n * hv)?;
    state.check_range(0, 4 * hv * s * s)?;
    out.check_range(4 * at * hv * s, 4 * n * hv * s)?;
    let size = hv * s * s;
    if let Some((snaps, first)) = &snap {
        snaps.check_range(4 * first * size, 4 * n * size)?;
    }
    if n == 0 || hv == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let bytes = delta_shape(n, hv, hk, width, s, snap.is_some())?;
    // Without a window the pointer is not read; `conv` stands in for it.
    let (snaps, snaps_at) = match &snap {
        Some((snaps, first)) => (&**snaps, 4 * first * size),
        None => (conv, 0),
    };
    // SAFETY: gated_delta and gated_delta_kda(conv, gate, beta, state, out, snaps, DeltaShape), a threadgroup of s
    // threads a value head: they read n rows of width of conv from token `at` (q, k and v inside them), n * hv gates
    // (n * hv * s decays) and betas, touch hv states of s x s, write n * hv * s values of out, and with snap n * hv * s
    // * s of snaps (all inside, checked above; snaps not read without snap).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            kernel,
            [hv, 1, 1],
            [s, 1, 1],
            &[
                (conv, 4 * at * width),
                (gate, 4 * gate_at),
                (beta, 4 * at * hv),
                (&*state, 0),
                (&*out, 4 * at * hv * s),
                (snaps, snaps_at),
            ],
            &bytes,
        )?)
    }
}

/// Model::kda_attention's gates, in place (`kda_gates`).
#[allow(clippy::too_many_arguments)]
pub(super) fn kda_gates(
    gpu: &Gpu,
    f: &mut GpuBuffer,
    beta: &mut GpuBuffer,
    dt: &GpuVec,
    a: &GpuVec,
    heads: usize,
    s: usize,
    lower: f32,
    count_f: usize,
    count_beta: usize,
) -> Result<()> {
    f.check_range(0, 4 * count_f)?;
    beta.check_range(0, 4 * count_beta)?;
    if dt.len() != heads * s || a.len() != heads || s == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "a dt a channel and an a a head".into() });
    }
    let count = count_f.max(count_beta);
    if count == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let mut bytes = Vec::with_capacity(20);
    bytes.extend(u32_of(heads)?.to_le_bytes());
    bytes.extend(u32_of(s)?.to_le_bytes());
    bytes.extend(lower.to_le_bytes());
    bytes.extend(u32_of(count_f)?.to_le_bytes());
    bytes.extend(u32_of(count_beta)?.to_le_bytes());
    // SAFETY: kda_gates(f, beta, dt, a, KdaGates), a thread a value: count_f values of f and count_beta of beta
    // (checked above), dt below heads * s and a below heads (checked).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "kda_gates",
            [count.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(f, 0), (beta, 0), (&dt.buffer, 0), (&a.buffer, 0)],
            &bytes,
        )?)
    }
}

/// Queues one of the elementwise kernels (relu_sqr, silu_inplace, bias_silu, head_gate) on `count` values of
/// `buffers`' first, with `width` (a bias's columns, or a head's values).
///
/// # Safety
///
/// The kernel takes the buffers then EachShape, touches values below `count` of the first and reads the second (if
/// any) below `count / width` (head_gate) or `width` (bias_silu), which the callers check.
unsafe fn each(
    gpu: &Gpu,
    name: &'static str,
    buffers: &[(&GpuBuffer, usize)],
    count: usize,
    width: usize,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    let mut bytes = u32_of(count)?.to_le_bytes().to_vec();
    bytes.extend(u32_of(width)?.to_le_bytes());
    // SAFETY: the caller's promise.
    unsafe { each_with(gpu, name, buffers, count, &bytes) }
}

/// As [`each`], with the kernel's shape bytes given.
///
/// # Safety
///
/// The kernel takes the buffers then `bytes`, and touches what the caller checked for `count` threads.
unsafe fn each_with(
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
    // SAFETY: the caller's promise; the grid covers `count` threads and the kernels return above it.
    unsafe { Ok(gpu.enqueue(&lib.0, name, [count.div_ceil(256), 1, 1], [256, 1, 1], buffers, bytes)?) }
}

/// nemotron_h::relu2 in place on `count` values.
pub(super) fn relu_sqr(gpu: &Gpu, x: &mut GpuBuffer, count: usize) -> Result<()> {
    x.check_range(0, 4 * count)?;
    // SAFETY: relu_sqr(x, EachShape): count values of x (checked).
    unsafe { each(gpu, "relu_sqr", &[(x, 0)], count, 1) }
}

/// kernels::silu in place on `count` values.
pub(super) fn silu_inplace(gpu: &Gpu, x: &mut GpuBuffer, count: usize) -> Result<()> {
    x.check_range(0, 4 * count)?;
    // SAFETY: silu_inplace(x, EachShape): count values of x (checked).
    unsafe { each(gpu, "silu_inplace", &[(x, 0)], count, 1) }
}

/// y = silu(y + b[c]) in place on `count` values, rows of `width`.
pub(super) fn bias_silu(gpu: &Gpu, y: &mut GpuBuffer, b: &GpuVec, width: usize, count: usize) -> Result<()> {
    y.check_range(0, 4 * count)?;
    if b.len() < width || width == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "a bias a column".into() });
    }
    // SAFETY: bias_silu(y, b, EachShape): count values of y (checked) and b below width (checked).
    unsafe { each(gpu, "bias_silu", &[(y, 0), (&b.buffer, 0)], count, width) }
}

/// a = a * sigmoid(g[i / d]) in place on `count` values, a gate value a head of `d`.
pub(super) fn head_gate(gpu: &Gpu, a: &mut GpuBuffer, g: &GpuBuffer, count: usize, d: usize) -> Result<()> {
    a.check_range(0, 4 * count)?;
    if d == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "heads of no values".into() });
    }
    g.check_range(0, 4 * count.div_ceil(d))?;
    // SAFETY: head_gate(a, g, EachShape): count values of a and count / d of g (checked).
    unsafe { each(gpu, "head_gate", &[(a, 0), (g, 0)], count, d) }
}

/// nemotron_h's scan and skip (`mamba2_scan`), tokens t0 .. t0 + n of the rows `xbc` (x, B, C) and `zx` (whose
/// columns from `dt_at` are dt), the state [head][j][row] carried in place, into `y`'s rows t0 ..
#[allow(clippy::too_many_arguments)]
pub(super) fn mamba2_scan(
    gpu: &Gpu,
    xbc: &GpuBuffer,
    zx: &GpuBuffer,
    dt_bias: &GpuVec,
    a: &GpuVec,
    d: &GpuVec,
    state: &mut GpuBuffer,
    y: &mut GpuBuffer,
    n: usize,
    (heads, p, groups, ns): (usize, usize, usize, usize),
    ch: usize,
    zw: usize,
    dt_at: usize,
    t0: usize,
) -> Result<()> {
    let di = heads * p;
    let unsupported = |detail: String| Error::Unsupported { path: Default::default(), detail };
    if groups == 0 || !heads.is_multiple_of(groups) || p == 0 || ns == 0 {
        return Err(unsupported(format!("{heads} heads in {groups} groups, rows of {p}, states of {ns}")));
    }
    if ch != di + 2 * groups * ns || dt_at + heads > zw {
        return Err(unsupported("rows that do not hold x, B, C and dt".into()));
    }
    if dt_bias.len() < heads || a.len() < heads || d.len() < heads {
        return Err(unsupported("a value a head of dt_bias, a and d".into()));
    }
    xbc.check_range(0, 4 * (t0 + n) * ch)?;
    zx.check_range(0, 4 * (t0 + n) * zw)?;
    state.check_range(0, 4 * di * ns)?;
    y.check_range(0, 4 * (t0 + n) * di)?;
    if n == 0 {
        return Ok(());
    }
    let lib = kernels(gpu)?;
    let mut bytes = Vec::with_capacity(36);
    for v in [n, heads, p, groups, ns, ch, zw, dt_at, t0] {
        bytes.extend(u32_of(v)?.to_le_bytes());
    }
    // SAFETY: mamba2_scan(xbc, zx, dt_bias, a, d, state, y, ScanShape), a thread a row (heads * p): reads xbc's and
    // zx's rows t0 .. t0 + n (checked; dt_at + heads <= zw checked), heads values of dt_bias, a and d (checked), and
    // writes state[0 .. heads p ns] and y's rows t0 .. t0 + n (checked).
    unsafe {
        Ok(gpu.enqueue(
            &lib.0,
            "mamba2_scan",
            [di.div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(xbc, 0), (zx, 0), (&dt_bias.buffer, 0), (&a.buffer, 0), (&d.buffer, 0), (state, 0), (y, 0)],
            &bytes,
        )?)
    }
}

/// StreamShape's bytes.
fn stream_bytes(hc: usize, d: usize, inv: f32, count: usize) -> Result<Vec<u8>> {
    let mut bytes = u32_of(hc)?.to_le_bytes().to_vec();
    bytes.extend(u32_of(d)?.to_le_bytes());
    bytes.extend(inv.to_le_bytes());
    bytes.extend(u32_of(count)?.to_le_bytes());
    Ok(bytes)
}

/// qwen4exp's mean of the streams: `n` tokens of `hc` streams of `d` values of `g` into `out` (n * d), times `inv`.
pub(super) fn hc_mean(
    gpu: &Gpu,
    g: &GpuBuffer,
    out: &mut GpuBuffer,
    n: usize,
    hc: usize,
    d: usize,
    inv: f32,
) -> Result<()> {
    if hc == 0 || d == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "streams of no values".into() });
    }
    g.check_range(0, 4 * n * hc * d)?;
    out.check_range(0, 4 * n * d)?;
    let count = n * d;
    // SAFETY: hc_mean(g, out, StreamShape): reads g[0 .. count hc] and writes out[0 .. count] (checked).
    unsafe { each_with(gpu, "hc_mean", &[(g, 0), (out, 0)], count, &stream_bytes(hc, d, inv, count)?) }
}

/// qwen4exp's `Model::hc_combine` in place on `r`.
pub(super) fn hc_combine(
    gpu: &Gpu,
    r: &mut GpuBuffer,
    o: &GpuBuffer,
    inject: &GpuBuffer,
    n: usize,
    hc: usize,
    d: usize,
) -> Result<()> {
    if hc == 0 || d == 0 {
        return Err(Error::Unsupported { path: Default::default(), detail: "streams of no values".into() });
    }
    r.check_range(0, 4 * n * hc * d)?;
    o.check_range(0, 4 * n * d)?;
    inject.check_range(0, 4 * n * hc)?;
    let count = n * hc * d;
    // SAFETY: hc_combine(r, o, inject, StreamShape): touches r[0 .. count], o[0 .. count / hc] and inject[0 .. count /
    // d] (checked).
    unsafe { each_with(gpu, "hc_combine", &[(r, 0), (o, 0), (inject, 0)], count, &stream_bytes(hc, d, 1.0, count)?) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values near 1 of both signs, the same on every run.
    fn values(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
            })
            .collect()
    }

    /// The scan with its skip against the CPU's (`model::nemotron_h::ssm_scan`, then `y + x D`), bit for bit: the outputs
    /// and the state after, a prompt at once and then a token at a time from that state. A model's logits miss a
    /// rounding of the state where the skip term is larger, so this checks the kernel alone.
    #[test]
    fn the_scan_on_the_gpu_is_the_cpus() {
        let Some((gpu, _turn)) = super::super::testing::gpu() else { return };
        for (heads, p, groups, ns) in [(8, 16, 2, 16), (4, 8, 1, 32), (6, 4, 3, 8)] {
            let (n, di, gns) = (37, heads * p, groups * ns);
            let ch = di + 2 * gns;
            // zx: per token z (di), the convolution's input (ch), then dt (heads); dt at di + ch.
            let zw = di + ch + heads;
            let xbc = values(heads as u64, n * ch);
            let zx = values(p as u64 + 7, n * zw);
            let (dt_bias, d) = (values(11, heads), values(13, heads));
            // Negative, as a model's A is (-exp(A_log)).
            let a: Vec<f32> = values(17, heads).iter().map(|v| -(v.abs() + 0.1)).collect();
            let start = values(19, di * ns);
            // The CPU's operands and state ([head][row of p][ns]).
            let (mut x, mut b, mut c, mut dt) = (vec![], vec![], vec![], vec![]);
            for t in 0..n {
                let row = &xbc[t * ch..(t + 1) * ch];
                x.extend_from_slice(&row[..di]);
                b.extend_from_slice(&row[di..di + gns]);
                c.extend_from_slice(&row[di + gns..]);
                dt.extend(zx[t * zw + di + ch..(t + 1) * zw].iter().zip(&dt_bias).map(|(v, b)| v + b));
            }
            let mut cpu_state = start.clone();
            let mut want =
                crate::model::nemotron_h::ssm_scan(&x, &dt, &a, &b, &c, &mut cpu_state, n, heads, p, groups, ns);
            for (i, (yv, xv)) in want.iter_mut().zip(&x).enumerate() {
                *yv += xv * d[(i % di) / p];
            }
            // The GPU's state is [head][ns][row of p].
            let gpu_layout = |s: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; s.len()];
                for h in 0..heads {
                    for i in 0..p {
                        for j in 0..ns {
                            out[(h * ns + j) * p + i] = s[(h * p + i) * ns + j];
                        }
                    }
                }
                out
            };
            let upload = |v: &[f32]| {
                let mut buffer = gpu.zeroed(4 * v.len()).unwrap();
                gpu.upload_f32(v, &mut buffer, 0).unwrap();
                buffer
            };
            let (xb, zb) = (upload(&xbc), upload(&zx));
            let vector = |v: &[f32]| gpu.upload_vector(v).unwrap().unwrap();
            let (bias_v, a_v, d_v) = (vector(&dt_bias), vector(&a), vector(&d));
            let sizes = (heads, p, groups, ns);
            for one_at_a_time in [false, true] {
                let mut state = upload(&gpu_layout(&start));
                let mut y = gpu.zeroed(4 * n * di).unwrap();
                if one_at_a_time {
                    for t in 0..n {
                        mamba2_scan(
                            &gpu,
                            &xb,
                            &zb,
                            &bias_v,
                            &a_v,
                            &d_v,
                            &mut state,
                            &mut y,
                            1,
                            sizes,
                            ch,
                            zw,
                            di + ch,
                            t,
                        )
                        .unwrap();
                    }
                } else {
                    mamba2_scan(&gpu, &xb, &zb, &bias_v, &a_v, &d_v, &mut state, &mut y, n, sizes, ch, zw, di + ch, 0)
                        .unwrap();
                }
                let (mut got, mut got_state) = (vec![0.0f32; n * di], vec![0.0f32; di * ns]);
                gpu.download_f32(&y, 0, &mut got).unwrap();
                gpu.download_f32(&state, 0, &mut got_state).unwrap();
                let shape = (heads, p, groups, ns);
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(g.to_bits() == w.to_bits(), "{shape:?} {one_at_a_time}: output {i}: {g} against {w}");
                }
                for (i, (g, w)) in got_state.iter().zip(&gpu_layout(&cpu_state)).enumerate() {
                    assert!(g.to_bits() == w.to_bits(), "{shape:?} {one_at_a_time}: state {i}: {g} against {w}");
                }
            }
        }
    }
}
