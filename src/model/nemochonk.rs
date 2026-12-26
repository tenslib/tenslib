//! # nemochonk: NemoChonk's own pass
//!
//! NemoChonk Nano (Mistral 5 Nano, architecture `nemochonk`) keeps several residual streams of the model's width. Each
//! sublayer reads a weighted sum of them, normed, and writes its output back to each with a weight of its own. This file
//! runs it on the CPU:
//!
//! ```text
//!   s[0..S] = the token embedding, S times
//!   per block:   a = mixer(read(s, attn))                 a gated delta product, or attention over chosen rows
//!                r = read(s, moe)                         a block with experts: what its router reads, before the write
//!                s = mix s + write_attn a
//!                f = ffn(read(s, ffn), r)                 dense, or experts; a block may have none
//!                s = mix s + write_ffn f
//!   logits = output(read(s, head))
//! ```
//!
//! - The recurrent mixer: [`Model::chonk_delta`], a gated delta rule with several updates a token ([`delta_product`]).
//! - Attention: [`Model::chonk_attention`], several query heads over one key and value head, without positions, and
//!   from `indexer.top_k` tokens on over the rows its indexer chooses ([`Model::chonk_choose`]).
//! - The experts: [`Model::chonk_experts`]: they work in a latent width, below the model's, beside a shared expert.
//!
//! The MTP block and pictures are not run. The GPU does not run this architecture's pass: only its matrix products can go
//! there.

// UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::graph

use super::*;
use crate::model::config::NemochonkConfig;
use crate::model::ffn::ExpertAct;
use crate::model::kv_cache::KvCache;
use crate::model::recurrent::conv_window;

/// How a sublayer's output goes back to the streams.
#[derive(Debug, Clone)]
pub(super) struct ChonkWrite {
    /// `hc_*_mix`: what each stream (a row) keeps of each stream before the write.
    pub(super) mix: Vec<f32>,
    /// `hc_*_write`: each stream's weight of the output.
    pub(super) write: Vec<f32>,
}

/// A read of the streams: each one's weight, and the norm of their sum.
#[derive(Debug, Clone)]
pub(super) struct ChonkRead {
    pub(super) weights: Vec<f32>,
    pub(super) norm: Vec<f32>,
}

/// A recurrent block's tensors (`build_gdp`).
#[derive(Debug, Clone)]
pub(super) struct ChonkDelta {
    pub(super) q: Linear,
    /// `attn_k` and `attn_v`: the rows of every head's first update, then of the second, and so on.
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) out: Linear,
    /// `attn_gate`: the output gate, through SiLU.
    pub(super) gate: Linear,
    /// `ssm_conv1d.weight`: `d_conv` taps for each channel of [Q, K, V].
    pub(super) conv: Vec<f32>,
    pub(super) alpha: Linear,
    /// `ssm_beta`: a row for each head of each update, as `attn_k`.
    pub(super) beta: Linear,
    /// `ssm_a`: -exp(A_log), and `ssm_dt.bias`, one a head.
    pub(super) a: Vec<f32>,
    pub(super) dt_bias: Vec<f32>,
    /// `ssm_norm.weight`: a weight for each value of the output.
    pub(super) norm: Vec<f32>,
}

/// An attention block's tensors (`build_mqa`), its indexer's among them.
#[derive(Debug, Clone)]
pub(super) struct ChonkAttention {
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) out: Linear,
    /// `indexer.q_norm` and `indexer.k_norm`: LayerNorms' weight and bias.
    pub(super) idx_q_norm: [Vec<f32>; 2],
    pub(super) idx_k_norm: [Vec<f32>; 2],
    pub(super) idx_q: Linear,
    pub(super) idx_k: Linear,
    /// `indexer.proj`: each query head's weight.
    pub(super) idx_proj: Linear,
}

#[derive(Debug, Clone)]
pub(super) enum ChonkMixer {
    Delta(Box<ChonkDelta>),
    Attention(Box<ChonkAttention>),
}

/// A block's experts, and the shared expert beside them.
#[derive(Debug, Clone)]
pub(super) struct ChonkExperts {
    pub(super) router: Linear,
    /// `exp_probs_b.bias`: added for choosing the experts only.
    pub(super) selection_bias: Vec<f32>,
    /// `ffn_latent_down`, `ffn_routed_norm`, `ffn_latent_up`: into the experts' width, the norm of their sum, and back.
    pub(super) latent_down: Linear,
    pub(super) routed_norm: Vec<f32>,
    pub(super) latent_up: Linear,
    pub(super) up_exps: Linear,
    pub(super) down_exps: Linear,
    pub(super) up_shexp: Linear,
    pub(super) down_shexp: Linear,
}

#[derive(Debug, Clone)]
pub(super) enum ChonkFfnWeights {
    /// `ffn_up` and `ffn_down`.
    Dense(Box<[Linear; 2]>),
    /// The experts, and the read their router and latent input take (`hc_moe_read`, `ffn_pre_exp_norm`).
    Experts(Box<(ChonkExperts, ChonkRead)>),
}

#[derive(Debug, Clone)]
pub(super) struct ChonkBlock {
    pub(super) attn_read: ChonkRead,
    pub(super) mixer: ChonkMixer,
    pub(super) attn_write: ChonkWrite,
    pub(super) ffn: Option<(ChonkRead, ChonkFfnWeights, ChonkWrite)>,
}

/// Everything nemochonk has beside the embedding, the output norm and the output.
#[derive(Debug, Clone)]
pub(super) struct ChonkWeights {
    pub(super) blocks: Vec<ChonkBlock>,
    /// `hc_head_read`: the streams' weights in what the output norm reads.
    pub(super) head_read: Vec<f32>,
}

impl ChonkWeights {
    /// The experts of every block that has them.
    #[cfg(feature = "cuda")]
    pub(super) fn experts(&self) -> impl Iterator<Item = &ChonkExperts> {
        self.blocks.iter().filter_map(|b| match &b.ffn {
            Some((_, ChonkFfnWeights::Experts(e), _)) => Some(&e.0),
            _ => None,
        })
    }

    /// Every matrix of a product, the experts' in a group per block (as `Model::matrices_split_mut`).
    pub(super) fn matrices_split_mut(&mut self) -> (Vec<&mut Matrix>, Vec<Vec<&mut Matrix>>) {
        let (mut all, mut experts) = (Vec::new(), Vec::new());
        for b in &mut self.blocks {
            match &mut b.mixer {
                ChonkMixer::Delta(d) => all.extend(
                    [&mut d.q, &mut d.k, &mut d.v, &mut d.out, &mut d.gate, &mut d.alpha, &mut d.beta]
                        .map(|l| &mut l.w),
                ),
                ChonkMixer::Attention(a) => all.extend(
                    [&mut a.q, &mut a.k, &mut a.v, &mut a.out, &mut a.idx_q, &mut a.idx_k, &mut a.idx_proj]
                        .map(|l| &mut l.w),
                ),
            }
            match b.ffn.as_mut().map(|f| &mut f.1) {
                Some(ChonkFfnWeights::Dense(ud)) => all.extend(ud.iter_mut().map(|l| &mut l.w)),
                Some(ChonkFfnWeights::Experts(e)) => {
                    let e = &mut e.0;
                    all.extend(
                        [&mut e.router, &mut e.latent_down, &mut e.latent_up, &mut e.up_shexp, &mut e.down_shexp]
                            .map(|l| &mut l.w),
                    );
                    experts.push(vec![&mut e.up_exps.w, &mut e.down_exps.w]);
                }
                None => {}
            }
        }
        (all, experts)
    }
}

/// NemoChonk's activation, in place: `max(L tanh(x / L), 0)^2`.
// UPSTREAM llama.cpp b3c4781 src/llama-graph.cpp build_relu_clamp, LLM_FFN_RELU_SQR
pub(crate) fn relu2_clamped(x: &mut [f32], limit: f32) {
    let inv = 1.0 / limit;
    for v in x {
        let r = (kernels::math::tanh(*v * inv) * limit).max(0.0);
        *v = r * r;
    }
}

/// A LayerNorm of each row of `width` values, with a weight and a bias.
///
/// The mean and the variance are sums in f64 over the row in order.
// UPSTREAM llama.cpp b3c4781 ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_norm_f32
fn layer_norm(x: &mut [f32], width: usize, eps: f32, [weight, bias]: &[Vec<f32>; 2]) {
    for row in x.chunks_exact_mut(width) {
        let mean = (row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64) as f32;
        row.iter_mut().for_each(|v| *v -= mean);
        let variance = (row.iter().map(|&v| f64::from(v * v)).sum::<f64>() / width as f64) as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(weight).zip(bias) {
            *v = *v * scale * w + b;
        }
    }
}

/// The sizes of [`delta_product`]: heads, a key's values, a value's values, and the updates a token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaSizes {
    pub(crate) heads: usize,
    pub(crate) d: usize,
    pub(crate) v: usize,
    pub(crate) updates: usize,
}

/// The gated delta rule with several updates a token, for `n` tokens: `q` of `heads` keys a token; `k`, `v` and `beta`
/// with, for each token, every head's first update, then every head's second, and so on; `decay` one a token and head;
/// `state` a `d` by `v` matrix a head ([key][value]), updated in place. Returns `n * heads * v` values.
///
/// For each token and head: the state times the decay; then for each update what the state recalls for its key is taken
/// from its value, the difference scaled by beta, and the state gains the outer product of the key and that; and the
/// output is q times the state after the last update, divided by sqrt(d). The sums are [`recurrent::gated_delta`]'s:
/// terms in key order from 0, one rounding a product and one a sum. The heads are independent and run in parallel.
// UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::graph::build_gdp
#[allow(clippy::too_many_arguments)]
pub(crate) fn delta_product(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    state: &mut [f32],
    n: usize,
    sizes: DeltaSizes,
) -> Vec<f32> {
    let DeltaSizes { heads, d, v: vd, updates } = sizes;
    let root = (d as f32).sqrt();
    let mut work: Vec<(&mut [f32], Vec<f32>)> =
        state.chunks_exact_mut(d * vd).map(|st| (st, vec![0.0f32; n * vd])).collect();
    kernels::pool::global().for_each_chunk_mut(&mut work, 1, |h, item| {
        let (st, out) = &mut item[0];
        let mut read = vec![0.0f32; vd];
        for t in 0..n {
            let factor = decay[t * heads + h];
            st.iter_mut().for_each(|x| *x *= factor);
            for u in 0..updates {
                let at = (t * updates + u) * heads + h;
                let (kk, vv, b) = (&k[at * d..(at + 1) * d], &v[at * vd..(at + 1) * vd], beta[at]);
                read.fill(0.0);
                for (&ki, row) in kk.iter().zip(st.chunks_exact(vd)) {
                    read.iter_mut().zip(row).for_each(|(r, &x)| *r += ki * x);
                }
                read.iter_mut().zip(vv).for_each(|(r, &vj)| *r = (vj - *r) * b);
                for (&ki, row) in kk.iter().zip(st.chunks_exact_mut(vd)) {
                    row.iter_mut().zip(&read).for_each(|(x, &dj)| *x += ki * dj);
                }
            }
            let qq = &q[(t * heads + h) * d..(t * heads + h + 1) * d];
            read.fill(0.0);
            for (&qi, row) in qq.iter().zip(st.chunks_exact(vd)) {
                read.iter_mut().zip(row).for_each(|(r, &x)| *r += qi * x);
            }
            out[t * vd..(t + 1) * vd].iter_mut().zip(&read).for_each(|(o, &r)| *o = r / root);
        }
    });
    let mut out = vec![0.0f32; n * heads * vd];
    for (h, (_, by_head)) in work.iter().enumerate() {
        for t in 0..n {
            out[(t * heads + h) * vd..(t * heads + h + 1) * vd].copy_from_slice(&by_head[t * vd..(t + 1) * vd]);
        }
    }
    out
}

impl Model {
    fn chonk(&self) -> &NemochonkConfig {
        self.config.nemochonk.as_ref().expect("a nemochonk model")
    }

    /// The streams' weighted sum, stream by stream in order, normed.
    fn chonk_read(&self, streams: &[Vec<f32>], weights: &[f32], norm: &[f32]) -> Vec<f32> {
        let mut sum = vec![0.0f32; streams[0].len()];
        for (s, &w) in streams.iter().zip(weights) {
            sum.iter_mut().zip(s).for_each(|(o, &x)| *o += x * w);
        }
        kernels::rms_norm(&mut sum, self.config.n_embd, self.config.eps, norm);
        sum
    }

    /// Each stream becomes its row of `mix` times the streams, plus its weight of `y`.
    fn chonk_write(streams: &mut Vec<Vec<f32>>, w: &ChonkWrite, y: &[f32]) {
        let count = streams.len();
        let next = (0..count)
            .map(|i| {
                let mut out = vec![0.0f32; y.len()];
                for (s, &m) in streams.iter().zip(&w.mix[i * count..(i + 1) * count]) {
                    // The published models mix nothing between the streams: a zero adds nothing.
                    if m != 0.0 {
                        out.iter_mut().zip(s).for_each(|(o, &x)| *o += x * m);
                    }
                }
                out.iter_mut().zip(y).for_each(|(o, &v)| *o += v * w.write[i]);
                out
            })
            .collect();
        *streams = next;
    }

    /// A recurrent block, from its normed input `h`: Q, K and V side by side through a causal convolution and SiLU, Q and
    /// K L2-normed a head, the delta product ([`delta_product`]), its output gated by `silu(attn_gate h)`, RMS-normed a
    /// head, weighted by `ssm_norm` and projected.
    // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::graph::build_gdp
    fn chonk_delta(&self, m: &ChonkDelta, h: &[f32], n: usize, il: usize, cache: &mut KvCache) -> Result<Vec<f32>> {
        let ck = self.chonk();
        let DeltaSizes { heads, d, v: vd, updates } = ck.delta;
        let (qw, kw, vw, ch) = (heads * d, heads * d * updates, heads * vd * updates, ck.conv_channels());
        let [q, k, v, alpha, beta, mut gate] = apply_group(h, n, [&m.q, &m.k, &m.v, &m.alpha, &m.beta, &m.gate])?;
        let mut mixed = Vec::with_capacity(n * ch);
        for t in 0..n {
            for (part, w) in [(&q, qw), (&k, kw), (&v, vw)] {
                mixed.extend_from_slice(&part[t * w..(t + 1) * w]);
            }
        }
        let state = cache.recurrent_mut(il);
        let mut conv = conv_window(&mut state.conv, &mixed, &m.conv, n, ch, ck.d_conv);
        kernels::silu(&mut conv);
        let (mut q, mut k, mut v) =
            (Vec::with_capacity(n * qw), Vec::with_capacity(n * kw), Vec::with_capacity(n * vw));
        for row in conv.chunks_exact(ch) {
            q.extend_from_slice(&row[..qw]);
            k.extend_from_slice(&row[qw..qw + kw]);
            v.extend_from_slice(&row[qw + kw..]);
        }
        kernels::l2_norm(&mut q, d, 1e-6);
        kernels::l2_norm(&mut k, d, 1e-6);
        let beta: Vec<f32> = beta.iter().map(|&b| kernels::math::sigmoid(b)).collect();
        let decay: Vec<f32> = alpha
            .chunks_exact(heads)
            .flat_map(|row| row.iter().zip(&m.dt_bias).zip(&m.a))
            .map(|((&x, &b), &a)| {
                let g = kernels::math::softplus(x + b) * a;
                kernels::math::exp(if ck.decay_min < 0.0 { g.clamp(ck.decay_min, 0.0) } else { g })
            })
            .collect();
        let mut out = delta_product(&q, &k, &v, &decay, &beta, &mut state.matrices, n, ck.delta);
        kernels::silu(&mut gate);
        out.iter_mut().zip(&gate).for_each(|(o, g)| *o *= g);
        kernels::rms_norm(&mut out, vd, self.config.eps, &vec![1.0; vd]);
        for row in out.chunks_exact_mut(heads * vd) {
            row.iter_mut().zip(&m.norm).for_each(|(o, w)| *o *= w);
        }
        m.out.apply(&out, n)
    }

    /// The rows each of the `n` tokens of `h` attends to once the sequence is longer than `indexer.top_k`: the best of
    /// those up to itself, in order; `None` while it is not. The indexer's keys of these tokens are added to `keys` in
    /// any case, rounded to F16 as the cache holds them.
    ///
    /// A row's score is the sum over the query heads of `max(q . key, 0)` times the head's weight. Equal scores at the
    /// boundary go to the lower row (llama.cpp leaves them open).
    // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::graph::build_indexer_top_k
    // UPSTREAM llama.cpp b3c4781 ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_lightning_indexer
    pub(super) fn chonk_choose(
        &self,
        a: &ChonkAttention,
        h: &[f32],
        n: usize,
        keys: &mut Vec<f32>,
    ) -> Result<Option<Vec<Vec<usize>>>> {
        let ck = self.chonk();
        let (heads, d) = (ck.idx_heads, ck.idx_d);
        let mut k = a.idx_k.apply(h, n)?;
        layer_norm(&mut k, d, ck.ln_eps, &a.idx_k_norm);
        keys.extend(k.iter().map(|&v| f32::from(half::f16::from_f32(v))));
        let total = keys.len() / d;
        if total <= ck.idx_top_k {
            return Ok(None);
        }
        let mut q = h.to_vec();
        layer_norm(&mut q, self.config.n_embd, ck.ln_eps, &a.idx_q_norm);
        let q = a.idx_q.apply(&q, n)?;
        let scale = 1.0 / ((d * heads) as f32).sqrt();
        let weights: Vec<f32> = a.idx_proj.apply(h, n)?.iter().map(|w| w * scale).collect();
        let keys = &*keys;
        let mut keep: Vec<Vec<usize>> = vec![Vec::new(); n];
        kernels::pool::global().for_each_chunk_mut(&mut keep, 1, |t, slot| {
            let visible = total - n + t + 1;
            let mut rows: Vec<usize> = (0..visible).collect();
            if visible > ck.idx_top_k {
                let scores: Vec<f32> = keys[..visible * d]
                    .chunks_exact(d)
                    .map(|key| {
                        (0..heads).fold(0.0f32, |sum, hh| {
                            let at = t * heads + hh;
                            sum + kernels::dot::dot(&q[at * d..(at + 1) * d], key).max(0.0) * weights[at]
                        })
                    })
                    .collect();
                let best = |&a: &usize, &b: &usize| scores[b].total_cmp(&scores[a]).then(a.cmp(&b));
                rows.select_nth_unstable_by(ck.idx_top_k - 1, best);
                rows.truncate(ck.idx_top_k);
                rows.sort_unstable();
            }
            slot[0] = rows;
        });
        Ok(Some(keep))
    }

    /// An attention block, from its normed input `h`: no positions and no norms of Q and K, over every row before a token
    /// or those its indexer chooses ([`Model::chonk_choose`]).
    // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::graph::build_mqa
    fn chonk_attention(
        &self,
        a: &ChonkAttention,
        h: &[f32],
        n: usize,
        start: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let shape = self.config.layers[il];
        let [q, k, v] = apply_group(h, n, [&a.q, &a.k, &a.v])?;
        cache.append(il, &k, &v);
        let keep = self.chonk_choose(a, h, n, &mut cache.hyper_mut().indexer_keys[il])?;
        let scale = 1.0 / (shape.d as f32).sqrt();
        let o = match keep {
            Some(keep) => {
                let (keys, values, _) = cache.layer(il);
                self.attend_rows(&q, (keys, values), il, &keep, scale)
            }
            None => {
                let pos: Vec<usize> = (start..start + n).collect();
                self.attention(&q, &pos, cache, il, shape, scale, None, None, None)
            }
        };
        a.out.apply(&o, n)
    }

    /// A block's experts: chosen by the router from `routed`, which `ffn_latent_down` takes to their width; their weighted
    /// sum normed and taken back by `ffn_latent_up`; plus the shared expert of `h`.
    // UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::graph::build_moe
    fn chonk_experts(&self, e: &ChonkExperts, h: &[f32], routed: &[f32], n: usize) -> Result<Vec<f32>> {
        let ck = self.chonk();
        let [mut probs, latent] = apply_group(routed, n, [&e.router, &e.latent_down])?;
        let choice = self.route(&mut probs, n, Some(&e.selection_bias));
        let act = ExpertAct::Relu2Clamped(ck.relu_clamp);
        let mut sum = self.moe(
            &latent,
            None,
            n,
            &e.router.w,
            None,
            None,
            &e.up_exps,
            &e.down_exps,
            false,
            None,
            act,
            Some(choice),
        )?;
        kernels::rms_norm(&mut sum, ck.latent, self.config.eps, &e.routed_norm);
        let mut out = e.latent_up.apply(&sum, n)?;
        add(&mut out, &self.chonk_dense(&e.up_shexp, &e.down_shexp, h, n)?);
        Ok(out)
    }

    /// `down(act(up h))`: the dense feed-forward, and the shared expert.
    fn chonk_dense(&self, up: &Linear, down: &Linear, h: &[f32], n: usize) -> Result<Vec<f32>> {
        let mut u = up.apply(h, n)?;
        relu2_clamped(&mut u, self.chonk().relu_clamp);
        down.apply(&u, n)
    }

    /// The pass over `x`, the tokens' embeddings: the logits (or with `hidden`, the rows the output reads) of the last
    /// `keep` tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_nemochonk(
        &self,
        w: &ChonkWeights,
        x: &[f32],
        n: usize,
        start: usize,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
    ) -> Result<Vec<Logits>> {
        let c = &self.config;
        let mut streams = vec![x.to_vec(); self.chonk().streams];
        for (il, b) in w.blocks.iter().enumerate() {
            let h = self.chonk_read(&streams, &b.attn_read.weights, &b.attn_read.norm);
            // The experts' router reads the streams as they are before the mixer's write.
            let routed = match &b.ffn {
                Some((_, ChonkFfnWeights::Experts(e), _)) => self.chonk_read(&streams, &e.1.weights, &e.1.norm),
                _ => Vec::new(),
            };
            let y = match &b.mixer {
                ChonkMixer::Delta(d) => self.chonk_delta(d, &h, n, il, cache)?,
                ChonkMixer::Attention(a) => self.chonk_attention(a, &h, n, start, il, cache)?,
            };
            Self::chonk_write(&mut streams, &b.attn_write, &y);
            if let Some((read, ffn, write)) = &b.ffn {
                let h = self.chonk_read(&streams, &read.weights, &read.norm);
                let y = match ffn {
                    ChonkFfnWeights::Dense(ud) => self.chonk_dense(&ud[0], &ud[1], &h, n)?,
                    ChonkFfnWeights::Experts(e) => self.chonk_experts(&e.0, &h, &routed, n)?,
                };
                Self::chonk_write(&mut streams, write, &y);
            }
        }
        let last: Vec<Vec<f32>> = streams.iter().map(|s| s[(n - keep) * c.n_embd..].to_vec()).collect();
        let y = self.chonk_read(&last, &w.head_read, &self.output_norm);
        if hidden {
            return Ok(y.chunks_exact(c.n_embd).map(|row| Logits::from_vec(row.to_vec())).collect());
        }
        let logits = self.output.apply(&y, keep)?;
        Ok(logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::recurrent::{Decay, gated_delta};

    /// Numbers in [-1, 1) from a seed.
    fn values(seed: u32, count: usize) -> Vec<f32> {
        let mut x = seed;
        (0..count)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// One update a token with square states is qwen35's rule, bit for bit.
    #[test]
    fn one_update_is_the_gated_delta_rule() {
        let (heads, s, n) = (3, 8, 5);
        let (q, k, v) = (values(1, n * heads * s), values(2, n * heads * s), values(3, n * heads * s));
        let (decay, beta) = (values(4, n * heads), values(5, n * heads));
        let (mut a, mut b) = (values(6, heads * s * s), values(6, heads * s * s));
        let want = gated_delta(&q, &k, &v, Decay::PerHead(&decay), &beta, &mut a, n, heads, heads, s);
        let got = delta_product(&q, &k, &v, &decay, &beta, &mut b, n, DeltaSizes { heads, d: s, v: s, updates: 1 });
        assert_eq!((got, b), (want, a));
    }

    /// Three updates a token are three tokens of one update, of which the first decays and the last is read.
    #[test]
    fn three_updates_are_three_steps() {
        let (heads, d, vd, n) = (2, 8, 4, 3);
        let sizes = DeltaSizes { heads, d, v: vd, updates: 3 };
        let (q, k, v) = (values(1, n * heads * d), values(2, n * 3 * heads * d), values(3, n * 3 * heads * vd));
        let (decay, beta) = (values(4, n * heads), values(5, n * 3 * heads));
        let mut a = vec![0.0f32; heads * d * vd];
        let got = delta_product(&q, &k, &v, &decay, &beta, &mut a, n, sizes);
        let mut b = vec![0.0f32; heads * d * vd];
        let (mut steps, mut each) = (Vec::new(), Vec::new());
        for t in 0..n {
            for u in 0..3 {
                steps.extend_from_slice(&q[t * heads * d..(t + 1) * heads * d]);
                each.extend((0..heads).map(|h| if u == 0 { decay[t * heads + h] } else { 1.0 }));
            }
        }
        let out = delta_product(&steps, &k, &v, &each, &beta, &mut b, n * 3, DeltaSizes { updates: 1, ..sizes });
        let last: Vec<f32> =
            (0..n).flat_map(|t| out[(3 * t + 2) * heads * vd..(3 * t + 3) * heads * vd].to_vec()).collect();
        assert_eq!((got, a), (last, b));
    }

    #[test]
    fn the_activation_is_bounded() {
        let mut x = [-3.0f32, 0.0, 0.5, 1e6];
        relu2_clamped(&mut x, 16.0);
        assert_eq!((x[0], x[1], x[3]), (0.0, 0.0, 256.0));
        assert!((x[2] - 0.25).abs() < 1e-3);
    }
}
