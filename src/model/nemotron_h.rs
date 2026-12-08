//! # nemotron_h_moe: Nemotron-H's own pass
//!
//! Nemotron 3.5 Lightning (architecture `nemotron_h_moe`) has blocks of three kinds, each one norm and one
//! sublayer added to the residual. This file runs them on the CPU:
//!
//! ```text
//!   x -> the token embedding (not scaled)
//!   per block:   x += f(RMSNorm(x))   with f a Mamba-2 mixer, attention without positions, or the experts
//!   logits = output(RMSNorm(x))
//! ```
//!
//! - The Mamba-2 mixer: [`Model::nemotron_mamba`], with [`ssm_scan`] for the state.
//! - Attention: [`Model::nemotron_attention`]; no block rotates anything.
//! - The feed-forward: [`Model::nemotron_ffn`]: sigmoid-routed experts with squared ReLU and a shared expert, or a
//!   dense squared-ReLU feed-forward in a model without experts.
//!
//! The kind of each block is read from the file ([`config::NemotronConfig::blocks`]). The MTP block is not run. The
//! GPU does not run this architecture's pass: only its matrix products can go there.

// UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::graph
// UPSTREAM llama.cpp a9d9b7e28652 src/models/mamba-base.cpp build_mamba2_layer

use super::*;
use crate::model::config::NemotronConfig;
use crate::model::ffn::ExpertAct;
use crate::model::kv_cache::KvCache;
use crate::model::recurrent::conv_window;

/// A Mamba-2 block's tensors.
#[derive(Debug, Clone)]
pub(super) struct NemotronMamba {
    /// `ssm_in`: z (`d_inner` rows), then x, B and C (the convolution's channels), then dt (one row per head).
    pub(super) in_proj: Linear,
    /// `ssm_conv1d.weight`: `d_conv` taps per channel, the last on the current token (`conv_window`).
    pub(super) conv: Vec<f32>,
    /// `ssm_conv1d.bias`, added after the convolution.
    pub(super) conv_bias: Option<Vec<f32>>,
    /// `ssm_dt.bias`: added to dt before softplus.
    pub(super) dt_bias: Vec<f32>,
    /// `ssm_a`: -exp(A_log), one per head.
    pub(super) a: Vec<f32>,
    /// `ssm_d`: the skip weight of each head.
    pub(super) d: Vec<f32>,
    /// `ssm_norm.weight`: the grouped norm's weight, `d_inner / n_group` values per group.
    pub(super) norm: Vec<f32>,
    /// `ssm_out`.
    pub(super) out: Linear,
}

/// An attention block's projections.
#[derive(Debug, Clone)]
pub(super) enum NemotronQkv {
    /// `attn_q`, `attn_k`, `attn_v`.
    Separate(Box<[Linear; 3]>),
    /// `attn_qkv`: the query rows, then the key rows, then the value rows.
    Fused(Box<Linear>),
}

/// An attention block's tensors.
#[derive(Debug, Clone)]
pub(super) struct NemotronAttention {
    pub(super) qkv: NemotronQkv,
    /// `attn_output`, with its optional bias.
    pub(super) out: Linear,
}

/// A feed-forward block's routed and shared experts.
#[derive(Debug, Clone)]
pub(super) struct NemotronExperts {
    pub(super) router: Linear,
    /// `exp_probs_b.bias`: added to the scores for choosing the experts only.
    pub(super) selection_bias: Vec<f32>,
    pub(super) up_exps: Linear,
    pub(super) down_exps: Linear,
    pub(super) up_shexp: Linear,
    pub(super) down_shexp: Linear,
}

/// A block's sublayer.
#[derive(Debug, Clone)]
pub(super) enum NemotronLayer {
    Mamba(Box<NemotronMamba>),
    Attention(Box<NemotronAttention>),
    Experts(Box<NemotronExperts>),
    /// The dense feed-forward of a model without experts: `ffn_up` and `ffn_down`, with their optional biases.
    Dense(Box<[Linear; 2]>),
}

/// One block's tensors.
#[derive(Debug, Clone)]
pub(super) struct NemotronBlock {
    /// `attn_norm`: the block's one norm, whatever its kind.
    pub(super) norm: Vec<f32>,
    pub(super) layer: NemotronLayer,
}

/// Everything nemotron_h_moe has beside the embedding, the output norm and the output.
#[derive(Debug, Clone)]
pub(super) struct NemotronWeights {
    pub(super) blocks: Vec<NemotronBlock>,
}

impl NemotronWeights {
    /// Every matrix of a product, the experts' in a group per block (as `Model::matrices_split_mut`).
    pub(super) fn matrices_split_mut(&mut self) -> (Vec<&mut Matrix>, Vec<Vec<&mut Matrix>>) {
        let (mut all, mut experts) = (Vec::new(), Vec::new());
        for b in &mut self.blocks {
            match &mut b.layer {
                NemotronLayer::Mamba(m) => all.extend([&mut m.in_proj.w, &mut m.out.w]),
                NemotronLayer::Attention(a) => {
                    match &mut a.qkv {
                        NemotronQkv::Separate(qkv) => all.extend(qkv.iter_mut().map(|l| &mut l.w)),
                        NemotronQkv::Fused(f) => all.push(&mut f.w),
                    }
                    all.push(&mut a.out.w);
                }
                NemotronLayer::Experts(e) => {
                    all.extend([&mut e.router.w, &mut e.up_shexp.w, &mut e.down_shexp.w]);
                    experts.push(vec![&mut e.up_exps.w, &mut e.down_exps.w]);
                }
                NemotronLayer::Dense(ud) => all.extend(ud.iter_mut().map(|l| &mut l.w)),
            }
        }
        (all, experts)
    }
}

/// Squared ReLU, in place: `max(x, 0)^2`.
pub(crate) fn relu2(x: &mut [f32]) {
    for v in x {
        let r = v.max(0.0);
        *v = r * r;
    }
}

/// The Mamba-2 state update and output, for `n` tokens.
///
/// `x`: per token `heads * p` values; `dt`: per token one value per head, the bias added; `a`: per head; `b` and `c`:
/// per token `groups * d_state` values; `state`: per head `p` rows of `d_state` values. Head h reads group
/// `h / (heads / groups)`. Per token and head, with `s = softplus(dt)`, each state row becomes
/// `row * exp(s a) + B (x s)`, and the output is the row's dot product with C, summed in order from 0. Returns the
/// outputs, `heads * p` per token, and leaves the last token's state in `state`.
// UPSTREAM llama.cpp a9d9b7e28652 ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_ssm_scan_f32 (the Mamba-2 branch)
#[allow(clippy::too_many_arguments)]
pub(crate) fn ssm_scan(
    x: &[f32],
    dt: &[f32],
    a: &[f32],
    b: &[f32],
    c: &[f32],
    state: &mut [f32],
    n: usize,
    heads: usize,
    p: usize,
    groups: usize,
    d_state: usize,
) -> Vec<f32> {
    let per_group = heads / groups;
    // The heads are independent: each runs on a thread of its own with its part of the state, and its outputs are
    // put in place after. Each value is computed as with one thread.
    let mut work: Vec<(&mut [f32], Vec<f32>)> =
        state.chunks_exact_mut(p * d_state).map(|st| (st, vec![0.0f32; n * p])).collect();
    kernels::pool::global().for_each_chunk_mut(&mut work, 1, |h, item| {
        let (st_h, out) = &mut item[0];
        let g = h / per_group;
        for t in 0..n {
            let s = kernels::math::softplus(dt[t * heads + h]);
            let decay = kernels::math::exp(s * a[h]);
            let bt = &b[(t * groups + g) * d_state..(t * groups + g + 1) * d_state];
            let ct = &c[(t * groups + g) * d_state..(t * groups + g + 1) * d_state];
            for i in 0..p {
                let xs = x[(t * heads + h) * p + i] * s;
                let row = &mut st_h[i * d_state..(i + 1) * d_state];
                let mut sum = 0.0f32;
                for ((st, &bj), &cj) in row.iter_mut().zip(bt).zip(ct) {
                    *st = *st * decay + bj * xs;
                    sum += *st * cj;
                }
                out[t * p + i] = sum;
            }
        }
    });
    let mut y = vec![0.0f32; n * heads * p];
    for (h, (_, out)) in work.iter().enumerate() {
        for t in 0..n {
            y[(t * heads + h) * p..(t * heads + h + 1) * p].copy_from_slice(&out[t * p..(t + 1) * p]);
        }
    }
    y
}

impl Model {
    fn nemotron(&self) -> &NemotronConfig {
        self.config.nemotron.as_ref().expect("a nemotron_h_moe model")
    }

    /// A Mamba-2 block, from its normed input `h`.
    ///
    /// `ssm_in` gives z, the convolution's input (x, B and C) and dt. The input passes through the causal
    /// convolution (the last `d_conv - 1` inputs carried over to the next batch), its bias and SiLU; the scan
    /// ([`ssm_scan`]) runs with dt plus `ssm_dt.bias`, and x times `ssm_d` is added. The result, gated by `silu(z)`,
    /// is RMS-normed in `n_group` groups with `ssm_norm` and projected by `ssm_out`.
    fn nemotron_mamba(
        &self,
        m: &NemotronMamba,
        h: &[f32],
        n: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let nm = self.nemotron();
        let (di, groups, ns, heads) = (nm.d_inner, nm.n_group, nm.d_state, nm.n_ssm_head);
        let (ch, p) = (nm.conv_channels(), nm.head_size());
        let width = di + ch + heads;
        let all = m.in_proj.apply(h, n)?;
        let (mut z, mut xbc, mut dt) =
            (Vec::with_capacity(n * di), Vec::with_capacity(n * ch), Vec::with_capacity(n * heads));
        for row in all.chunks_exact(width) {
            z.extend_from_slice(&row[..di]);
            xbc.extend_from_slice(&row[di..di + ch]);
            dt.extend(row[di + ch..].iter().zip(&m.dt_bias).map(|(v, b)| v + b));
        }
        let state = cache.recurrent_mut(il);
        let mut conv = conv_window(&mut state.conv, &xbc, &m.conv, n, ch, nm.d_conv);
        if let Some(bias) = &m.conv_bias {
            for row in conv.chunks_exact_mut(ch) {
                row.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
            }
        }
        kernels::silu(&mut conv);
        let (mut x, mut b, mut c) =
            (Vec::with_capacity(n * di), Vec::with_capacity(n * groups * ns), Vec::with_capacity(n * groups * ns));
        for row in conv.chunks_exact(ch) {
            x.extend_from_slice(&row[..di]);
            b.extend_from_slice(&row[di..di + groups * ns]);
            c.extend_from_slice(&row[di + groups * ns..]);
        }
        let mut y = ssm_scan(&x, &dt, &m.a, &b, &c, &mut state.matrices, n, heads, p, groups, ns);
        for (i, (yv, xv)) in y.iter_mut().zip(&x).enumerate() {
            *yv += xv * m.d[(i % di) / p];
        }
        kernels::swiglu(&mut z, &y);
        let gs = di / groups;
        for (i, part) in z.chunks_exact_mut(gs).enumerate() {
            let g = i % groups;
            kernels::rms_norm(part, gs, self.config.eps, &m.norm[g * gs..(g + 1) * gs]);
        }
        m.out.apply(&z, n)
    }

    /// An attention block, from its normed input `h`: Q, K and V as they come from the projections (no RoPE, no
    /// norms), the keys and values stored in the cache, the scores scaled by `attention.scale` (else
    /// 1 / sqrt(key_length)), then `attn_output`.
    fn nemotron_attention(
        &self,
        a: &NemotronAttention,
        h: &[f32],
        n: usize,
        start: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let shape = c.layers[il];
        let (qw, kvw) = (shape.q_width(), shape.kv_width());
        let (q, k, v) = match &a.qkv {
            NemotronQkv::Separate(qkv) => {
                let [q, k, v] = apply_group(h, n, [&qkv[0], &qkv[1], &qkv[2]])?;
                (q, k, v)
            }
            NemotronQkv::Fused(f) => {
                let y = f.apply(h, n)?;
                let width = qw + 2 * kvw;
                let part = |from: usize, len: usize| -> Vec<f32> {
                    y.chunks_exact(width).flat_map(|r| r[from..from + len].iter().copied()).collect()
                };
                (part(0, qw), part(qw, kvw), part(qw + kvw, kvw))
            }
        };
        cache.append(il, &k, &v);
        let kq_scale = if c.attention_scale != 0.0 { c.attention_scale } else { 1.0 / (shape.d as f64).sqrt() as f32 };
        let pos: Vec<usize> = (start..start + n).collect();
        let o = self.attention(&q, &pos, cache, il, shape, kq_scale, None, None, None);
        a.out.apply(&o, n)
    }

    /// A feed-forward block, from its normed input `h`.
    ///
    /// The experts: sigmoid scores, the top `expert_used_count` of score plus `exp_probs_b`, the chosen scores
    /// divided by max(sum, 6.1e-5) when `expert_weights_norm`, times `expert_weights_scale` (`Model::route`); each
    /// expert `down(relu2(up h))`; plus the shared expert, the same without a weight. The dense form is
    /// `ffn_down(relu2(ffn_up h))`.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::graph::build_ffn_layer
    fn nemotron_ffn(&self, layer: &NemotronLayer, h: &[f32], n: usize) -> Result<Vec<f32>> {
        match layer {
            NemotronLayer::Experts(e) => {
                let mut probs = e.router.apply(h, n)?;
                let routed = self.route(&mut probs, n, Some(&e.selection_bias));
                let mut f = self.moe(
                    h,
                    None,
                    n,
                    &e.router.w,
                    None,
                    None,
                    &e.up_exps,
                    &e.down_exps,
                    false,
                    None,
                    ExpertAct::Relu2,
                    Some(routed),
                )?;
                let mut u = e.up_shexp.apply(h, n)?;
                relu2(&mut u);
                let sh = e.down_shexp.apply(&u, n)?;
                add(&mut f, &sh);
                Ok(f)
            }
            NemotronLayer::Dense(ud) => {
                let mut u = ud[0].apply(h, n)?;
                relu2(&mut u);
                ud[1].apply(&u, n)
            }
            _ => Err(Error::Unsupported {
                path: Default::default(),
                detail: "a feed-forward was asked of a block without one".into(),
            }),
        }
    }

    /// The pass over `x`, the tokens' embeddings: the logits (or with `hidden`, the rows the output reads) of the last
    /// `keep` tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_nemotron(
        &self,
        w: &NemotronWeights,
        x: &[f32],
        n: usize,
        start: usize,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
    ) -> Result<Vec<Logits>> {
        let c = &self.config;
        let e = c.n_embd;
        let mut x = x.to_vec();
        for (il, b) in w.blocks.iter().enumerate() {
            let mut h = x.clone();
            kernels::rms_norm(&mut h, e, c.eps, &b.norm);
            let f = match &b.layer {
                NemotronLayer::Mamba(m) => self.nemotron_mamba(m, &h, n, il, cache)?,
                NemotronLayer::Attention(a) => self.nemotron_attention(a, &h, n, start, il, cache)?,
                layer => self.nemotron_ffn(layer, &h, n)?,
            };
            add(&mut x, &f);
        }
        let mut y = x[(n - keep) * e..].to_vec();
        kernels::rms_norm(&mut y, e, c.eps, &self.output_norm);
        if hidden {
            return Ok(y.chunks_exact(e).map(|row| Logits::from_vec(row.to_vec())).collect());
        }
        let logits = self.output.apply(&y, keep)?;
        Ok(logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One head, one group, two state values: the state decays by exp(softplus(dt) a) and takes B x softplus(dt);
    /// the output is its dot product with C.
    #[test]
    fn scan_follows_the_recurrence() {
        let (a, b, c) = ([-1.0f32], [1.0f32, 2.0], [0.5f32, 0.25]);
        let mut state = vec![0.0f32; 2];
        let y = ssm_scan(&[2.0, 2.0], &[0.0, 0.0], &a, &[b, b].concat(), &[c, c].concat(), &mut state, 2, 1, 1, 1, 2);
        let s = kernels::math::softplus(0.0);
        let decay = kernels::math::exp(-s);
        let first = [b[0] * 2.0 * s, b[1] * 2.0 * s];
        assert_eq!(y[0], first[0] * c[0] + first[1] * c[1]);
        let second = [first[0] * decay + b[0] * 2.0 * s, first[1] * decay + b[1] * 2.0 * s];
        assert_eq!(y[1], second[0] * c[0] + second[1] * c[1]);
        assert_eq!(state, second);
    }

    #[test]
    fn relu2_squares_the_positive_part() {
        let mut x = [-2.0f32, 0.0, 3.0];
        relu2(&mut x);
        assert_eq!(x, [0.0, 0.0, 9.0]);
    }
}
