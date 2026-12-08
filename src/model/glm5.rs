//! # glm5-next: GLM-5.3-Flash's own pass
//!
//! GLM-5.3-Flash (architecture `glm5-next`) keeps four copies of each token's hidden state, mixed
//! as deepseek4's (`deepseek4.rs`: the same mixing, read and write), and has two kinds of blocks, which this file runs
//! on the CPU:
//!
//! ```text
//!   X -> the token embedding, copied hc = 4 times
//!   per block:   h = norm(read(X));  a = KDA(h)  or  latent attention(h) over the positions a k-pool indexer selects
//!                X = write(a);  h = norm(read(X));  f = dense SwiGLU (leading blocks) or sigmoid-routed experts
//!   logits = output(norm(mean of the copies))
//! ```
//!
//! No block rotates anything (no RoPE). Everything is computed in float32. Where each part is done:
//!
//! - The hyperparameters: `config::archs::glm5_next`.
//! - The KDA blocks: [`Model::glm5_kda`].
//! - The k-pool indexer: [`Model::glm5_select`]; ties at the boundary go to the lower pool.
//! - The latent-attention blocks and the feed-forward: [`Model::glm5_latent`] and [`Model::glm5_ffn`], and the
//!   output's mean of the copies.
//!
//! The MTP block and the vision path are not run. The GPU does not run this architecture's pass:
//! only its matrix products can go there.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::graph::graph

use super::*;
use crate::model::deepseek4::HcMixing;
use crate::model::ffn::{ExpertAct, swiglu_clamp};
use crate::model::kv_cache::KvCache;
use crate::model::recurrent::{Decay, conv_window, gated_delta};
use half::f16;

/// A KDA block's tensors.
#[derive(Debug, Clone)]
pub(super) struct Glm5Kda {
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    /// `ssm_conv1d_q`, `_k`, `_v`: `d_conv` taps per channel, the three joined in Q, K, V order (`conv_window`).
    pub(super) conv: Vec<f32>,
    /// `ssm_f_a` then `ssm_f_b`: the forget gate's two projections.
    pub(super) f_a: Linear,
    pub(super) f_b: Linear,
    pub(super) dt_bias: Vec<f32>,
    /// `ssm_a`: -exp(A_log), one per head.
    pub(super) a: Vec<f32>,
    pub(super) beta: Linear,
    /// `ssm_g_a` then `ssm_g_b`: the output gate's.
    pub(super) g_a: Linear,
    pub(super) g_b: Linear,
    pub(super) norm: Vec<f32>,
    pub(super) out: Linear,
}

/// A latent-attention block's k-pool indexer, when it runs its own.
#[derive(Debug, Clone)]
pub(super) struct Glm5Indexer {
    /// `indexer.attn_q_b`: `[idx_heads idx_d, q_lora]`.
    pub(super) q_b: Linear,
    /// `indexer.attn_k`: `[idx_d, n_embd]`, then the LayerNorm `indexer.k_norm` (weight and bias).
    pub(super) k: Linear,
    pub(super) k_norm: Vec<f32>,
    pub(super) k_norm_bias: Vec<f32>,
    /// `indexer.proj`: `[idx_heads, n_embd]`.
    pub(super) proj: Linear,
    /// `indexer_compressor_gate`: `[idx_d, n_embd]`, and `indexer_compressor_ape`: `[kpool, idx_d]`.
    pub(super) gate: Linear,
    pub(super) ape: Vec<f32>,
}

/// A latent-attention block's tensors.
#[derive(Debug, Clone)]
pub(super) struct Glm5Latent {
    pub(super) q_a: Linear,
    pub(super) q_a_norm: Vec<f32>,
    pub(super) q_b: Linear,
    pub(super) kv_a: Linear,
    pub(super) kv_a_norm: Vec<f32>,
    /// `attn_k_b`: `[n_head, kv_lora, dk]`; `attn_v_b`: `[n_head, dv, kv_lora]`.
    pub(super) k_b: Linear,
    pub(super) v_b: Linear,
    pub(super) out: Linear,
    pub(super) indexer: Option<Glm5Indexer>,
}

/// A block's mixer.
#[derive(Debug, Clone)]
pub(super) enum Glm5Mixer {
    Kda(Box<Glm5Kda>),
    Latent(Box<Glm5Latent>),
}

/// A block's feed-forward.
#[derive(Debug, Clone)]
pub(super) enum Glm5Ffn {
    Dense(Box<Glm5Dense>),
    Experts(Box<Glm5Experts>),
}

/// The dense SwiGLU of a leading block.
#[derive(Debug, Clone)]
pub(super) struct Glm5Dense {
    pub(super) gate: Linear,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

/// The routed and shared experts of a block.
#[derive(Debug, Clone)]
pub(super) struct Glm5Experts {
    pub(super) router: Linear,
    pub(super) selection_bias: Vec<f32>,
    pub(super) gate_exps: Linear,
    pub(super) up_exps: Linear,
    pub(super) down_exps: Linear,
    pub(super) gate_shexp: Linear,
    pub(super) up_shexp: Linear,
    pub(super) down_shexp: Linear,
}

/// One block's tensors.
#[derive(Debug, Clone)]
pub(super) struct Glm5Block {
    pub(super) hc_attn: HcMixing,
    pub(super) hc_ffn: HcMixing,
    pub(super) attn_norm: Vec<f32>,
    pub(super) ffn_norm: Vec<f32>,
    pub(super) mixer: Glm5Mixer,
    pub(super) ffn: Glm5Ffn,
}

/// Everything glm5-next has beside the embedding, the output norm and the output.
#[derive(Debug, Clone)]
pub(super) struct Glm5Weights {
    pub(super) blocks: Vec<Glm5Block>,
}

impl Glm5Weights {
    /// Every matrix of a product, the experts' in a group per block (as `Model::matrices_split_mut`).
    pub(super) fn matrices_split_mut(&mut self) -> (Vec<&mut Matrix>, Vec<Vec<&mut Matrix>>) {
        let (mut all, mut experts) = (Vec::new(), Vec::new());
        for b in &mut self.blocks {
            all.extend([&mut b.hc_attn.fn_.w, &mut b.hc_ffn.fn_.w]);
            match &mut b.mixer {
                Glm5Mixer::Kda(k) => all.extend([
                    &mut k.q.w,
                    &mut k.k.w,
                    &mut k.v.w,
                    &mut k.f_a.w,
                    &mut k.f_b.w,
                    &mut k.beta.w,
                    &mut k.g_a.w,
                    &mut k.g_b.w,
                    &mut k.out.w,
                ]),
                Glm5Mixer::Latent(l) => {
                    all.extend([&mut l.q_a.w, &mut l.q_b.w, &mut l.kv_a.w, &mut l.k_b.w, &mut l.v_b.w, &mut l.out.w]);
                    if let Some(i) = &mut l.indexer {
                        all.extend([&mut i.q_b.w, &mut i.k.w, &mut i.proj.w, &mut i.gate.w]);
                    }
                }
            }
            match &mut b.ffn {
                Glm5Ffn::Dense(d) => all.extend([&mut d.gate.w, &mut d.up.w, &mut d.down.w]),
                Glm5Ffn::Experts(e) => {
                    all.extend([&mut e.router.w, &mut e.gate_shexp.w, &mut e.up_shexp.w, &mut e.down_shexp.w]);
                    experts.push(vec![&mut e.gate_exps.w, &mut e.up_exps.w, &mut e.down_exps.w]);
                }
            }
        }
        (all, experts)
    }
}

impl Model {
    fn glm5(&self) -> &config::Glm5Config {
        self.config.glm5.as_ref().expect("a glm5-next model")
    }

    /// The indexer's cache state of each block: per position its key and gate (F16 values, kept widened) and per pool
    /// its pooled key, in the blocks that run their own indexer; none elsewhere.
    pub(super) fn glm5_cache_layers(&self) -> Vec<crate::model::kv_cache::Ds4Layer> {
        let g = self.glm5();
        (0..self.config.n_layer)
            .map(|il| {
                if !self.config.is_recurrent(il) && g.idx_types[il] {
                    crate::model::kv_cache::Ds4Layer {
                        ratio: g.kpool,
                        width: g.idx_d,
                        d: g.idx_d,
                        ..Default::default()
                    }
                } else {
                    crate::model::kv_cache::Ds4Layer::default()
                }
            })
            .collect()
    }

    /// A KDA block, from its normed input `h`.
    ///
    /// The q, k and v projections each pass through a causal depthwise convolution of width `ssm.conv_kernel` (the last
    /// width - 1 positions carried over to the next batch) and SiLU, and q and k are L2-normalised with 1e-6 inside the
    /// root. The forget gate's logit g is `f_b(f_a h) + dt_bias`; its log decay per channel is `lb * sigmoid(exp(A_log)
    /// g)` when the file gives a lower bound lb, else `softplus(g) * -exp(A_log)`. beta is `sigmoid(ssm_beta h)`. Per
    /// head the state S (key by value) decays by exp of that, then takes the delta-rule update with beta, and the
    /// output is `S^T q / sqrt(head_dim)`, RMS-normed with `ssm_norm`, gated by `sigmoid(g_b(g_a h))` and projected by
    /// `attn_output`.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::graph::build_kda_layer
    fn glm5_kda(&self, kda: &Glm5Kda, h: &[f32], n: usize, il: usize, cache: &mut KvCache) -> Result<Vec<f32>> {
        let c = &self.config;
        let ssm = c.ssm.expect("glm5-next has its KDA sizes");
        let (hs, heads, s, taps) = (ssm.d_inner, ssm.n_v_heads, ssm.d_state, ssm.d_conv);
        let [q, k, v, fa, beta, ga] = apply_group(h, n, [&kda.q, &kda.k, &kda.v, &kda.f_a, &kda.beta, &kda.g_a])?;
        let mut mixed = Vec::with_capacity(n * 3 * hs);
        for t in 0..n {
            for part in [&q, &k, &v] {
                mixed.extend_from_slice(&part[t * hs..(t + 1) * hs]);
            }
        }
        let state = cache.recurrent_mut(il);
        let mut conv = conv_window(&mut state.conv, &mixed, &kda.conv, n, 3 * hs, taps);
        kernels::silu(&mut conv);
        let (mut q, mut k, mut v) =
            (Vec::with_capacity(n * hs), Vec::with_capacity(n * hs), Vec::with_capacity(n * hs));
        for row in conv.chunks_exact(3 * hs) {
            q.extend_from_slice(&row[..hs]);
            k.extend_from_slice(&row[hs..2 * hs]);
            v.extend_from_slice(&row[2 * hs..]);
        }
        // ssm_a holds A = -exp(A_log), so -(g * A) is exp(A_log) g.
        let f = kda.f_b.apply(&fa, n)?;
        let lb = self.glm5().kda_lb;
        let decay: Vec<f32> = f
            .chunks_exact(hs)
            .flat_map(|row| {
                row.iter().zip(&kda.dt_bias).enumerate().map(|(i, (&x, &b))| {
                    let (g, a) = (x + b, kda.a[i / s]);
                    let log = match lb {
                        Some(lb) => lb * kernels::math::sigmoid(-(g * a)),
                        None => kernels::math::softplus(g) * a,
                    };
                    kernels::math::exp(log)
                })
            })
            .collect();
        let beta: Vec<f32> = beta.iter().map(|&b| kernels::math::sigmoid(b)).collect();
        kernels::l2_norm(&mut q, s, 1e-6);
        kernels::l2_norm(&mut k, s, 1e-6);
        let mut out =
            gated_delta(&q, &k, &v, Decay::PerChannel(&decay), &beta, &mut state.matrices, n, heads, heads, s);
        kernels::rms_norm(&mut out, s, c.eps, &kda.norm);
        let gate = kda.g_b.apply(&ga, n)?;
        out.iter_mut().zip(&gate).for_each(|(o, &g)| *o *= kernels::math::sigmoid(g));
        kda.out.apply(&out, n)
    }

    /// The k-pool indexer's selection for each token of the batch: the cache positions it attends.
    ///
    /// Each position stores, as F16 (the cache's type), its key `LayerNorm(indexer.attn_k h)` (with
    /// `attention.layer_norm_epsilon`) and its gate `indexer_compressor_gate h`. Pools are `kpool` consecutive
    /// positions counted from the sequence's first, pooled when the last arrives: per feature, a softmax over the
    /// members of `gate + ape[member]` weights their keys. The query's head weights are `indexer.proj h / sqrt(d_idx
    /// n_head_idx)`; a complete pool ending at or before the query's position scores the sum over heads of `max(q_h .
    /// pooled, 0) w_h`, q being `indexer.attn_q_b` times the normalised query latent. Attention then sees only the
    /// members of the best `top_k / kpool` pools and, with `kpool_select_tail`, the positions of the query's unfinished
    /// pool. Equal scores at the boundary go to the lower pool, as in deepseek4.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::graph::build_kpool_select
    #[allow(clippy::too_many_arguments)]
    fn glm5_select(
        &self,
        ix: &Glm5Indexer,
        h: &[f32],
        qr: &[f32],
        n: usize,
        start: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<Vec<usize>>> {
        let g = self.glm5();
        let (heads, d, kp) = (g.idx_heads, g.idx_d, g.kpool);
        let iq = ix.q_b.apply(qr, n)?;
        let [mut ik, ig, mut iw] = apply_group(h, n, [&ix.k, &ix.gate, &ix.proj])?;
        kernels::layer_norm(&mut ik, d, g.ln_eps, &ix.k_norm, &ix.k_norm_bias);
        let round = |x: f32| f32::from(f16::from_f32(x));
        let state = cache.ds4_mut(il);
        state.kv.extend(ik.iter().map(|&x| round(x)));
        state.score.extend(ig.iter().map(|&x| round(x)));
        for pos in start..start + n {
            if (pos + 1) % kp != 0 {
                continue;
            }
            let pool = pos / kp;
            let mut pooled = vec![0.0f32; d];
            for (f, out) in pooled.iter_mut().enumerate() {
                let lg: Vec<f32> = (0..kp).map(|m| state.score[(pool * kp + m) * d + f] + ix.ape[m * d + f]).collect();
                let max = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = lg.iter().map(|&x| kernels::math::exp(x - max)).collect();
                let sum = e.iter().fold(0.0f32, |a, x| a + x);
                *out = (0..kp).fold(0.0f32, |acc, m| acc + (e[m] / sum) * state.kv[(pool * kp + m) * d + f]);
            }
            debug_assert_eq!(state.comp.len(), pool * d);
            state.comp.extend(pooled.iter().map(|&x| f16::from_f32(x)));
        }
        let s = 1.0f32 / ((d * heads) as f64).sqrt() as f32;
        iw.iter_mut().for_each(|x| *x *= s);
        let pooled = &cache.ds4(il).comp;
        let keep = g.idx_top_k / kp;
        let mut selection = Vec::with_capacity(n);
        for t in 0..n {
            let p = start + t;
            let vis: Vec<usize> = (0..(p + 1) / kp).collect();
            let scores: Vec<f32> = vis
                .iter()
                .map(|&pool| {
                    let key: Vec<f32> = pooled[pool * d..(pool + 1) * d].iter().map(|&x| f32::from(x)).collect();
                    (0..heads).fold(0.0f32, |acc, hh| {
                        let q = &iq[(t * heads + hh) * d..(t * heads + hh + 1) * d];
                        acc + kernels::dot(q, &key).max(0.0) * iw[t * heads + hh]
                    })
                })
                .collect();
            let kept: Vec<usize> = if vis.len() > keep {
                let mut order: Vec<usize> = (0..vis.len()).collect();
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(vis[a].cmp(&vis[b])));
                order[..keep].iter().map(|&i| vis[i]).collect()
            } else {
                vis
            };
            let mut cells: Vec<usize> = kept.iter().flat_map(|&pool| pool * kp..(pool + 1) * kp).collect();
            if g.kpool_tail {
                cells.extend((0..(p + 1) % kp).map(|j| p - j));
            }
            cells.sort_unstable();
            selection.push(cells);
        }
        Ok(selection)
    }

    /// A latent-attention block, from its normed input `h`; `selection` is the latest block's choice, replaced when
    /// this block runs its own indexer.
    ///
    /// The query is `attn_q_b(RMSNorm(attn_q_a h))`, `dk` values a head; the latent is `RMSNorm(attn_kv_a_mqa h)`
    /// (`kv_lora_rank` values, cached as F16). Each head scores `(attn_k_b[h] q) . c / sqrt(dk)` over the selected
    /// positions, takes the softmax, and its output is `attn_v_b[h]` times the weighted sum of the latents; then
    /// `attn_output`.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::graph::build_dsa_layer
    #[allow(clippy::too_many_arguments)]
    fn glm5_latent(
        &self,
        l: &Glm5Latent,
        h: &[f32],
        n: usize,
        start: usize,
        il: usize,
        cache: &mut KvCache,
        selection: &mut Option<Vec<Vec<usize>>>,
    ) -> Result<Vec<f32>> {
        let (c, g) = (&self.config, self.glm5());
        let (heads, r, dk, dv) = (c.n_head, g.kv_lora, g.dk, g.dv);
        let mut qr = l.q_a.apply(h, n)?;
        kernels::rms_norm(&mut qr, g.q_lora, c.eps, &l.q_a_norm);
        let q = l.q_b.apply(&qr, n)?;
        let mut lat = l.kv_a.apply(h, n)?;
        kernels::rms_norm(&mut lat, r, c.eps, &l.kv_a_norm);
        cache.append(il, &lat, &[]);
        if let Some(ix) = &l.indexer
            && g.idx_types[il]
        {
            *selection = Some(self.glm5_select(ix, h, &qr, n, start, il, cache)?);
        }
        let sel = selection.as_ref().ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: format!("block {il} reuses a selection no earlier block made"),
        })?;
        let (latents, _, _) = cache.layer(il);
        let scale = 1.0f32 / (dk as f64).sqrt() as f32;
        // Per head: the query in latent space (attn_k_b[h] q) for every token, then the weighted latents.
        let mut weighted = vec![0.0f32; heads * n * r];
        for hh in 0..heads {
            let qh: Vec<f32> =
                (0..n).flat_map(|t| q[(t * heads + hh) * dk..(t * heads + hh + 1) * dk].iter().copied()).collect();
            let ql = kernels::linear_rows(&qh, n, &l.k_b.w, hh * r, r, None, None)?;
            for t in 0..n {
                let rows: Vec<Vec<f32>> = sel[t]
                    .iter()
                    .map(|&p| latents[p * r..(p + 1) * r].iter().map(|&x| f32::from(x)).collect())
                    .collect();
                let mut s: Vec<f32> = rows.iter().map(|lp| kernels::dot(lp, &ql[t * r..(t + 1) * r]) * scale).collect();
                kernels::softmax(&mut s);
                let out = &mut weighted[(hh * n + t) * r..(hh * n + t + 1) * r];
                for (lp, &w) in rows.iter().zip(&s) {
                    for (o, x) in out.iter_mut().zip(lp) {
                        *o += w * x;
                    }
                }
            }
        }
        let mut o = vec![0.0f32; n * heads * dv];
        for hh in 0..heads {
            let y =
                kernels::linear_rows(&weighted[hh * n * r..(hh + 1) * n * r], n, &l.v_b.w, hh * dv, dv, None, None)?;
            for t in 0..n {
                o[(t * heads + hh) * dv..(t * heads + hh + 1) * dv].copy_from_slice(&y[t * dv..(t + 1) * dv]);
            }
        }
        l.out.apply(&o, n)
    }

    /// A block's feed-forward: the dense SwiGLU with swiglu_clamp_shexp's limit, or sigmoid scores,
    /// the top expert_used_count of score + exp_probs_b, the chosen scores divided by max(sum, 6.1e-5) when
    /// expert_weights_norm, times expert_weights_scale (`Model::route`), the experts and the shared expert clamped.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::graph::graph
    fn glm5_ffn(&self, ffn: &Glm5Ffn, h: &[f32], n: usize, il: usize) -> Result<Vec<f32>> {
        let g = self.glm5();
        match ffn {
            Glm5Ffn::Dense(d) => {
                let [mut a, u] = apply_group(h, n, [&d.gate, &d.up])?;
                swiglu_clamp(&mut a, &u, g.clamp_shexp[il]);
                d.down.apply(&a, n)
            }
            Glm5Ffn::Experts(e) => {
                let mut probs = e.router.apply(h, n)?;
                let routed = self.route(&mut probs, n, Some(&e.selection_bias));
                let mut f = self.moe(
                    h,
                    None,
                    n,
                    &e.router.w,
                    None,
                    Some(&e.gate_exps),
                    &e.up_exps,
                    &e.down_exps,
                    false,
                    None,
                    ExpertAct::SwigluClamp(g.clamp_exp[il]),
                    Some(routed),
                )?;
                let [mut a, u] = apply_group(h, n, [&e.gate_shexp, &e.up_shexp])?;
                swiglu_clamp(&mut a, &u, g.clamp_shexp[il]);
                let sh = e.down_shexp.apply(&a, n)?;
                add(&mut f, &sh);
                Ok(f)
            }
        }
    }

    /// The pass over `x`, the tokens' embeddings: the logits (or with `hidden`, the rows the output reads) of the last
    /// `keep` tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_glm5(
        &self,
        w: &Glm5Weights,
        x: &[f32],
        n: usize,
        start: usize,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
    ) -> Result<Vec<Logits>> {
        let c = &self.config;
        let (hc, e) = (self.glm5().hc, c.n_embd);
        let mut xs = Vec::with_capacity(n * hc * e);
        for row in x.chunks_exact(e) {
            for _ in 0..hc {
                xs.extend_from_slice(row);
            }
        }
        let mut selection = None;
        for (il, b) in w.blocks.iter().enumerate() {
            let mix = self.ds4_mixes(&b.hc_attn, &xs, n)?;
            let mut h = self.ds4_read(&xs, &mix.pre, n);
            kernels::rms_norm(&mut h, e, c.eps, &b.attn_norm);
            let a = match &b.mixer {
                Glm5Mixer::Kda(kda) => self.glm5_kda(kda, &h, n, il, cache)?,
                Glm5Mixer::Latent(l) => self.glm5_latent(l, &h, n, start, il, cache, &mut selection)?,
            };
            xs = self.ds4_write(&a, &xs, &mix, n);
            let mix = self.ds4_mixes(&b.hc_ffn, &xs, n)?;
            let mut h = self.ds4_read(&xs, &mix.pre, n);
            kernels::rms_norm(&mut h, e, c.eps, &b.ffn_norm);
            let f = self.glm5_ffn(&b.ffn, &h, n, il)?;
            xs = self.ds4_write(&f, &xs, &mix, n);
        }
        // The output: the mean of the copies (their sum times the float32 1 / hc), RMS-normed with output_norm.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::graph::build_hc_mean
        let inv = 1.0f32 / hc as f32;
        let mut y = Vec::with_capacity(keep * e);
        for copies in xs[(n - keep) * hc * e..].chunks_exact(hc * e) {
            let mut row = copies[..e].to_vec();
            for cp in 1..hc {
                row.iter_mut().zip(&copies[cp * e..(cp + 1) * e]).for_each(|(a, b)| *a += b);
            }
            y.extend(row.iter().map(|v| v * inv));
        }
        kernels::rms_norm(&mut y, e, c.eps, &self.output_norm);
        if hidden {
            return Ok(y.chunks_exact(e).map(|row| Logits::from_vec(row.to_vec())).collect());
        }
        let logits = self.output.apply(&y, keep)?;
        Ok(logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect())
    }
}
