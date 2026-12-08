//! The recurrent mixers: qwen35's linear attention, bailingmoe3's KDA blocks and lfm2's short convolution, with
//! the gated delta rule the first two share (`gated_delta`) and the convolution window all three do
//! (`conv_window`).

use super::*;

impl Model {
    /// One linear-attention block of qwen35 (`build_layer_attn_linear`), for the `n` tokens of `h`
    /// (already normed): its output, before the residual. Reads and updates the block's recurrent
    /// state in `cache`.
    ///
    /// The block's projections, a causal convolution ([`conv_window`]), L2 norms of Q and K and the gated delta rule
    /// ([`gated_delta`]), run token by token in float32. The order of every sum is fixed here, so that a GPU can
    /// repeat it: the convolution and the state products add their terms in index order, one rounding for the
    /// product and one for the sum, never fused.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::graph::build_layer_attn_linear
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/delta-net-base.cpp llm_build_delta_net_base::build_delta_net
    pub(super) fn linear_attention(
        &self,
        la: &LinearAttention,
        h: &[f32],
        n: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let ssm = c.ssm.expect("qwen35 has the ssm sizes");
        let (cw, kd, hv, hk, s_size, taps) =
            (ssm.conv_width(), ssm.n_k_heads * ssm.d_state, ssm.n_v_heads, ssm.n_k_heads, ssm.d_state, ssm.d_conv);

        // The joint Q, K, V projection, the output gate z, beta (through a sigmoid) and alpha, all from h.
        let [mixed, z, beta, alpha] = apply_group(h, n, [&la.qkv, &la.gate, &la.beta, &la.alpha])?;
        let beta: Vec<f32> = beta.iter().map(|&b| kernels::math::sigmoid(b)).collect();
        // The log decay, one per value head and token: softplus(alpha + ssm_dt's bias) times ssm_a.
        let g: Vec<f32> = alpha
            .chunks_exact(hv)
            .flat_map(|row| {
                row.iter().zip(&la.dt_bias).zip(&la.a).map(|((&x, &b), &a)| kernels::math::softplus(x + b) * a)
            })
            .collect();

        let state = cache.recurrent_mut(il);
        // The joint projection through ssm_conv1d, over the rows kept from the last call, then SiLU.
        let mut conv = conv_window(&mut state.conv, &mixed, &la.conv, n, cw, taps);
        kernels::silu(&mut conv);

        // Each row is cut into Q, K (key_dim values each) and V; Q and K are L2-normed per head.
        let mut q = Vec::with_capacity(n * kd);
        let mut k = Vec::with_capacity(n * kd);
        let mut v = Vec::with_capacity(n * ssm.d_inner);
        for row in conv.chunks_exact(cw) {
            q.extend_from_slice(&row[..kd]);
            k.extend_from_slice(&row[kd..2 * kd]);
            v.extend_from_slice(&row[2 * kd..]);
        }
        kernels::l2_norm(&mut q, s_size, c.eps);
        kernels::l2_norm(&mut k, s_size, c.eps);

        // The gated delta rule, each head's whole state decayed by exp(g) before each token.
        let decay: Vec<f32> = g.iter().map(|&g| kernels::math::exp(g)).collect();
        let mut out = gated_delta(&q, &k, &v, Decay::PerHead(&decay), &beta, &mut state.matrices, n, hv, hk, s_size);
        // The output is RMS-normed per value head with ssm_norm, gated by silu(z), and projected by ssm_out.
        kernels::rms_norm(&mut out, s_size, c.eps, &la.norm);
        let mut gate = z;
        if la.sigmoid_gate {
            // qwen4exp gates with sigmoid(z) where qwen35 uses silu(z).
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_norm_gated
            gate.iter_mut().for_each(|g| *g = kernels::math::sigmoid(*g));
        } else {
            kernels::silu(&mut gate);
        }
        out.iter_mut().zip(&gate).for_each(|(o, g)| *o *= g);
        la.out.apply(&out, n)
    }

    /// One KDA block of bailingmoe3 (`kda_block`), for the `n` tokens of `h` (already normed): its output, before
    /// the residual. Reads and updates the block's recurrent state in `cache`.
    ///
    /// Like [`Model::linear_attention`], with the order of every sum fixed the same way, but with a decay per key
    /// channel. Q, K and V each have a causal convolution of their own; here the three are one, over the rows
    /// [Q, K, V] side by side, since each channel's convolution is its own, and the state keeps their histories
    /// side by side the same way.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::graph::graph
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::graph::build_causal_conv1d
    pub(super) fn kda_attention(
        &self,
        kda: &Kda,
        h: &[f32],
        n: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let ssm = c.ssm.expect("bailingmoe3 has its KDA sizes");
        let (hs, heads, s_size, cw, taps) = (ssm.d_inner, ssm.n_v_heads, ssm.d_state, ssm.conv_width(), ssm.d_conv);
        // The block's projections of its normed input: Q, K, V, ssm_f_a, ssm_beta and ssm_g_a.
        let [q, k, v, f, beta, gate] = apply_group(h, n, [&kda.q, &kda.k, &kda.v, &kda.f_a, &kda.beta, &kda.g_a])?;
        let mut mixed = Vec::with_capacity(n * cw);
        for t in 0..n {
            for part in [&q, &k, &v] {
                mixed.extend_from_slice(&part[t * hs..(t + 1) * hs]);
            }
        }
        // Q, K and V each through their causal convolution, then SiLU.
        let state = cache.recurrent_mut(il);
        let mut conv = conv_window(&mut state.conv, &mixed, &kda.conv, n, cw, taps);
        kernels::silu(&mut conv);
        let (mut q, mut k, mut v) =
            (Vec::with_capacity(n * hs), Vec::with_capacity(n * hs), Vec::with_capacity(n * hs));
        for row in conv.chunks_exact(cw) {
            q.extend_from_slice(&row[..hs]);
            k.extend_from_slice(&row[hs..2 * hs]);
            v.extend_from_slice(&row[2 * hs..]);
        }
        // The log decay of each key channel: ssm_f_a's projection plus ssm_dt's bias, times the head's ssm_a, through
        // a sigmoid, times kda_gate_lower_bound (which is negative). Its exp multiplies that channel's row of the
        // state.
        let lower = c.kda_gate_lower_bound;
        let decay: Vec<f32> = f
            .chunks_exact(hs)
            .flat_map(|row| {
                row.iter().zip(&kda.dt_bias).enumerate().map(|(i, (&x, &b))| {
                    kernels::math::exp(kernels::math::sigmoid((x + b) * kda.a[i / s_size]) * lower)
                })
            })
            .collect();
        // beta through a sigmoid; Q and K L2-normed per head.
        let beta: Vec<f32> = beta.iter().map(|&b| kernels::math::sigmoid(b)).collect();
        kernels::l2_norm(&mut q, s_size, c.eps);
        kernels::l2_norm(&mut k, s_size, c.eps);
        // The gated delta rule with the per-channel decay.
        let mut out =
            gated_delta(&q, &k, &v, Decay::PerChannel(&decay), &beta, &mut state.matrices, n, heads, heads, s_size);
        // The output is RMS-normed per head with ssm_norm, gated by the sigmoid of ssm_g_a's projection, and
        // projected by attn_output.
        kernels::rms_norm(&mut out, s_size, c.eps, &kda.norm);
        out.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= kernels::math::sigmoid(g));
        kda.out.apply(&out, n)
    }

    /// One convolution block of lfm2 (`build_lfm_shortconv`), for the `n` tokens of `h` (already
    /// normed): its output, before the residual. Reads and updates the block's state in `cache`.
    ///
    /// `shortconv.in_proj` gives three parts of `n_embd` values, B, C and X in that order. B * X goes through the
    /// causal convolution (no bias, no activation); its output is multiplied by C and projected by
    /// `shortconv.out_proj`.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/lfm-base.cpp llm_build_lfm_base::build_lfm_shortconv
    pub(super) fn short_conv(
        &self,
        sc: &ShortConv,
        h: &[f32],
        n: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let embd = c.n_embd;
        let bcx = sc.in_proj.apply(h, n)?;
        // The convolution's input is B * X.
        let mut bx = Vec::with_capacity(n * embd);
        for row in bcx.chunks_exact(3 * embd) {
            bx.extend(row[..embd].iter().zip(&row[2 * embd..]).map(|(b, x)| b * x));
        }
        // Through shortconv.conv, over the rows kept from the last call.
        let state = cache.recurrent_mut(il);
        let mut y = conv_window(&mut state.conv, &bx, &sc.conv, n, embd, c.l_cache);
        // Multiplied by C, then through shortconv.out_proj.
        for (t, row) in y.chunks_exact_mut(embd).enumerate() {
            row.iter_mut().zip(&bcx[t * 3 * embd + embd..t * 3 * embd + 2 * embd]).for_each(|(y, c)| *y *= c);
        }
        sc.out_proj.apply(&y, n)
    }
}

/// A causal convolution of the `n` rows of `input`
/// (`width` channels) over `history` (the `taps - 1` rows before them) and `input`, one kernel of
/// `taps` values per channel in `kernel`, the last tap on the current row; no bias. Returns the `n`
/// output rows and leaves the last `taps - 1` rows in `history`.
///
/// The sum of each output starts from 0 and adds `row * weight` in tap order, one rounding for the
/// product and one for the sum, never fused, so that the GPU (`ssm_conv` in `forward.cu`) repeats it.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml.c ggml_ssm_conv
pub(crate) fn conv_window(
    history: &mut Vec<f32>,
    input: &[f32],
    kernel: &[f32],
    n: usize,
    width: usize,
    taps: usize,
) -> Vec<f32> {
    let mut full = std::mem::take(history);
    full.extend_from_slice(input);
    let mut out = vec![0.0f32; n * width];
    // Each output's sum as defined, from 0 adding tap 0's product, then tap 1's, ...; computed a token at a time
    // tap by tap across the channels (the kernel laid out by tap), so that the channels' sums go side by side,
    // and the tokens spread over the thread pool. A channel at a time, on one thread, it took a tenth of a
    // Qwen3.5 prompt's time on the CPU.
    let by_tap: Vec<f32> = (0..taps).flat_map(|i| (0..width).map(move |ch| kernel[ch * taps + i])).collect();
    let per_task = (16_384 / (width * taps).max(1)).max(1);
    kernels::pool::global().for_each_chunk_mut(&mut out, per_task * width, |task, piece| {
        for (j, row) in piece.chunks_exact_mut(width).enumerate() {
            let t = task * per_task + j;
            for i in 0..taps {
                let (x, w) = (&full[(t + i) * width..(t + i + 1) * width], &by_tap[i * width..(i + 1) * width]);
                for ((o, &x), &w) in row.iter_mut().zip(x).zip(w) {
                    *o += x * w;
                }
            }
        }
    });
    *history = full[full.len() - (taps - 1) * width..].to_vec();
    out
}

/// How [`gated_delta`] decays the state before each token: the exp of the log decay, computed by the caller with
/// `kernels::math::exp`.
pub(crate) enum Decay<'a> {
    /// qwen35: one factor per token and value head (`n * hv` values), which multiplies the head's whole state.
    PerHead(&'a [f32]),
    /// bailingmoe3: one factor per token, value head and key channel (`n * hv * s` values), for that channel's row
    /// of the head's state.
    PerChannel(&'a [f32]),
}

/// The gated delta rule for `n` tokens, in qwen35's form and in bailingmoe3's per-channel form:
/// q and k of `hk` heads of `s` values per token, v of `hv` heads (value head `h` reads key head `h % hk`), `beta`
/// one per token and value head, and `matrices` the `hv` states (`s` by `s` each, [key][value]), updated in place.
/// Returns the output, `n * hv * s` values.
///
/// For each token in order, per head: the decay; then what the state recalls for the key, k times the state, is
/// taken from v and the difference scaled by beta; the state gains the outer product of k and that difference; and
/// the output is q times the state, divided by sqrt(S). Every sum adds its terms in key order from 0, one
/// rounding for each product and one for each sum, never fused, so that the GPU (`gated_delta` in forward.cu)
/// repeats it. The value heads are independent, so they run in parallel.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml.c ggml_gated_delta_net
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_delta(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: Decay<'_>,
    beta: &[f32],
    matrices: &mut [f32],
    n: usize,
    hv: usize,
    hk: usize,
    s_size: usize,
) -> Vec<f32> {
    let mut by_head = vec![0.0f32; hv * n * s_size];
    let root = (s_size as f32).sqrt();
    let heads = std::sync::Mutex::new(matrices.chunks_exact_mut(s_size * s_size).collect::<Vec<_>>());
    kernels::pool::global().for_each_chunk_mut(&mut by_head, n * s_size, |head, o| {
        let st: &mut [f32] = std::mem::take(&mut heads.lock().unwrap_or_else(|p| p.into_inner())[head]);
        let kh = head % hk;
        let mut read = vec![0.0f32; s_size];
        for t in 0..n {
            let kk = &k[(t * hk + kh) * s_size..(t * hk + kh + 1) * s_size];
            let qq = &q[(t * hk + kh) * s_size..(t * hk + kh + 1) * s_size];
            let vv = &v[(t * hv + head) * s_size..(t * hv + head + 1) * s_size];
            match decay {
                // The head's whole state by one factor.
                Decay::PerHead(d) => {
                    let factor = d[t * hv + head];
                    st.iter_mut().for_each(|x| *x *= factor);
                }
                // Row i (key channel i) by its own factor.
                Decay::PerChannel(d) => {
                    let factors = &d[(t * hv + head) * s_size..(t * hv + head + 1) * s_size];
                    for (row, &factor) in st.chunks_exact_mut(s_size).zip(factors) {
                        row.iter_mut().for_each(|x| *x *= factor);
                    }
                }
            }
            // What the state recalls for this key (k times the state, key index in order), taken from v and
            // scaled by beta.
            read.fill(0.0);
            for (i, &ki) in kk.iter().enumerate() {
                for (r, &x) in read.iter_mut().zip(&st[i * s_size..(i + 1) * s_size]) {
                    *r += ki * x;
                }
            }
            let b = beta[t * hv + head];
            let delta: Vec<f32> = vv.iter().zip(&read).map(|(&vj, &rj)| (vj - rj) * b).collect();
            // The state gains the outer product of k and that difference.
            for (i, &ki) in kk.iter().enumerate() {
                for (x, &dj) in st[i * s_size..(i + 1) * s_size].iter_mut().zip(&delta) {
                    *x += ki * dj;
                }
            }
            // The output: q times the updated state, divided by sqrt(S).
            read.fill(0.0);
            for (i, &qi) in qq.iter().enumerate() {
                for (r, &x) in read.iter_mut().zip(&st[i * s_size..(i + 1) * s_size]) {
                    *r += qi * x;
                }
            }
            for (dst, &r) in o[t * s_size..(t + 1) * s_size].iter_mut().zip(&read) {
                *dst = r / root;
            }
        }
    });
    let mut out = vec![0.0f32; n * hv * s_size];
    for t in 0..n {
        for head in 0..hv {
            out[(t * hv + head) * s_size..(t * hv + head + 1) * s_size]
                .copy_from_slice(&by_head[(head * n + t) * s_size..(head * n + t + 1) * s_size]);
        }
    }
    out
}
