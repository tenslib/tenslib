//! # deepseek4: DeepSeek-V4's own pass
//!
//! DeepSeek-V4 (architecture `deepseek4`) keeps four copies of each token's hidden state and has
//! blocks of its own, which this file runs on the CPU:
//!
//! ```text
//!   X -> the token embedding, copied hc = 4 times                                    [n, hc, n_embd]
//!   per block:   pre, post, comb = mixes(X)      a read vector, a write vector, a 4 x 4 Sinkhorn matrix
//!                h = norm(sum_c pre[c] X[c])
//!                a = attention(h)                window keys + compressed rows (+ the indexer's choice), sinks
//!                X[dst] = a post[dst] + sum_src X[src] comb[src, dst]
//!                the same around the experts: routed (sqrt softplus, or a token's hash row) + shared, clamped SwiGLU
//!   logits = output(norm(sum_c w[c] X[c]))      w from the output head's own mixing
//! ```
//!
//! Everything is computed in float32. Where each part is done:
//!
//! - The hyperparameters: `config::archs::deepseek4`.
//! - The compressed rows: [`Model::ds4_compress`]; a query at position p sees the blocks `j < (p + 1) / ratio`.
//! - The indexer: [`Model::ds4_attention`]; equal scores at the boundary go to the lower row.
//! - The experts: [`Model::ds4_ffn`].
//! - The window keys and compressed rows are stored as F16, the compressor's rows as float32
//!   (`kv_cache::Ds4Layer`).
//! - DeepSeek-V4.1 (architecture `deepseek41`) is [`Model::forward_deepseek41`]: its hyperparameters in
//!   `config::archs::deepseek4`, its compressed rows [`Model::ds41_compress`], its index sources
//!   [`Model::ds41_choose`], Engram [`Model::ds41_engram`], its experts [`Model::ds4_ffn`].
//! - The simulated FP8 and FP4 roundings of DeepSeek's reference code are not reproduced.
//!
//! The MTP block, picture tokens and DSpark drafts are not run. The GPU does not run this
//! architecture's pass: only its matrix products can go there.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::graph::graph
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::graph::graph

use super::*;
use crate::model::ffn::{ExpertAct, swiglu_clamp};
use crate::model::kv_cache::KvCache;
use half::f16;

/// One hyper-connection mixing (`hc_*_fn`, `hc_*_base`, `hc_*_scale`).
#[derive(Debug, Clone)]
pub(super) struct HcMixing {
    /// `[(2 + hc) hc, hc n_embd]` in a block, `[hc, hc n_embd]` for the output head.
    pub(super) fn_: Linear,
    pub(super) base: Vec<f32>,
    pub(super) scale: Vec<f32>,
}

/// A compressor (`attn_compressor_*`, `indexer_compressor_*`).
#[derive(Debug, Clone)]
pub(super) struct Compressor {
    pub(super) kv: Linear,
    pub(super) gate: Linear,
    /// `[ratio, width]`: row `p % ratio` is added to the scores of position `p`.
    pub(super) ape: Vec<f32>,
    pub(super) norm: Vec<f32>,
}

/// deepseek41's compressor of a kv source: no position embedding, a gate only for ratio 2, and the index key made from
/// the pooled row (`indexer.attn_k`, `indexer.k_norm`).
#[derive(Debug, Clone)]
pub(super) struct Compressor41 {
    pub(super) kv: Linear,
    pub(super) gate: Option<Linear>,
    pub(super) norm: Vec<f32>,
    /// `indexer.attn_k`: `[idx_d, d]`.
    pub(super) ik: Linear,
    pub(super) k_norm: Vec<f32>,
}

/// The lightning indexer: of a block of ratio 4 (deepseek4, with its own compressor), or of an index source
/// (deepseek41, which reads its kv source's rows).
#[derive(Debug, Clone)]
pub(super) struct Indexer {
    /// `indexer.proj`: `[idx_heads, n_embd]`.
    pub(super) proj: Linear,
    /// `indexer.attn_q_b`: `[idx_heads idx_d, q_lora]`.
    pub(super) q_b: Linear,
    pub(super) comp: Option<Compressor>,
}

/// deepseek41's Engram tensors of one block.
#[derive(Debug, Clone)]
pub(super) struct Engram {
    /// `engram_kv`: `[(hc + 1) n_embd, cols ple_dim]`: a key per copy, then the value.
    pub(super) kv: Linear,
    /// `engram_gate`: `[hc, n_embd]`.
    pub(super) gate: Vec<f32>,
}

/// One block's tensors.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_tensors
#[derive(Debug, Clone)]
pub(super) struct Ds4Block {
    pub(super) hc_attn: HcMixing,
    pub(super) hc_ffn: HcMixing,
    pub(super) attn_norm: Vec<f32>,
    pub(super) ffn_norm: Vec<f32>,
    pub(super) sinks: Vec<f32>,
    pub(super) q_a: Linear,
    pub(super) q_a_norm: Vec<f32>,
    pub(super) q_b: Linear,
    pub(super) kv: Linear,
    pub(super) kv_norm: Vec<f32>,
    /// `attn_output_a`: `[G Ro, H d / G]`, group g's rows `g Ro ..`.
    pub(super) out_a: Linear,
    pub(super) out_b: Linear,
    pub(super) comp: Option<Compressor>,
    /// deepseek41, in a kv source.
    pub(super) comp41: Option<Compressor41>,
    pub(super) indexer: Option<Indexer>,
    /// deepseek41, in an Engram block.
    pub(super) engram: Option<Engram>,
    pub(super) router: Linear,
    /// `ffn_gate_tid2eid` in a hash block: each token's experts, `n_expert_used` a token.
    pub(super) tid2eid: Option<Vec<i32>>,
    /// `exp_probs_b.bias` in the other blocks.
    pub(super) selection_bias: Option<Vec<f32>>,
    pub(super) gate_exps: Linear,
    pub(super) up_exps: Linear,
    pub(super) down_exps: Linear,
    pub(super) gate_shexp: Linear,
    pub(super) up_shexp: Linear,
    pub(super) down_shexp: Linear,
}

/// Everything deepseek4 has beside the embedding, the output norm and the output.
#[derive(Debug, Clone)]
pub(super) struct Deepseek4Weights {
    pub(super) blocks: Vec<Ds4Block>,
    /// `output_hc_*` (deepseek4; deepseek41 reads the copies with the last block's read vector).
    pub(super) head: Option<HcMixing>,
    /// deepseek41's `per_layer_token_embd`: every Engram block's tables, read a row at a time.
    pub(super) engram_table: Option<Matrix>,
}

impl Deepseek4Weights {
    /// Every matrix of a product, the experts' in a group per block (as `Model::matrices_split_mut`).
    pub(super) fn matrices_split_mut(&mut self) -> (Vec<&mut Matrix>, Vec<Vec<&mut Matrix>>) {
        let (mut all, mut experts) = (Vec::new(), Vec::new());
        if let Some(head) = &mut self.head {
            all.push(&mut head.fn_.w);
        }
        for b in &mut self.blocks {
            all.extend([
                &mut b.hc_attn.fn_.w,
                &mut b.hc_ffn.fn_.w,
                &mut b.q_a.w,
                &mut b.q_b.w,
                &mut b.kv.w,
                &mut b.out_a.w,
                &mut b.out_b.w,
                &mut b.router.w,
                &mut b.gate_shexp.w,
                &mut b.up_shexp.w,
                &mut b.down_shexp.w,
            ]);
            if let Some(c) = &mut b.comp {
                all.extend([&mut c.kv.w, &mut c.gate.w]);
            }
            if let Some(c) = &mut b.comp41 {
                all.extend([&mut c.kv.w, &mut c.ik.w]);
                all.extend(c.gate.as_mut().map(|g| &mut g.w));
            }
            if let Some(e) = &mut b.engram {
                all.push(&mut e.kv.w);
            }
            if let Some(i) = &mut b.indexer {
                all.extend([&mut i.proj.w, &mut i.q_b.w]);
                if let Some(c) = &mut i.comp {
                    all.extend([&mut c.kv.w, &mut c.gate.w]);
                }
            }
            experts.push(vec![&mut b.gate_exps.w, &mut b.up_exps.w, &mut b.down_exps.w]);
        }
        (all, experts)
    }
}

/// RMSNorm of each `width` values without a weight.
pub(super) fn norm_plain(x: &mut [f32], width: usize, eps: f32) {
    let ones = vec![1.0f32; width];
    kernels::rms_norm(x, width, eps, &ones);
}

/// Rotates the last `r` values of each head of `d` (the first `d - r` are left as they are; NORM pairs), with the cos
/// and sin of `table` (one row of `r / 2` pairs per token); `back` turns the other way (the sines negated, which is
/// the rotation at the negated positions).
// The same as ggml_rope_set_offset(d - r) and, for back, ggml_rope_ext_back.
fn rope_tail(x: &mut [f32], table: &[f32], heads: usize, d: usize, r: usize, back: bool) {
    let keep = d - r;
    let sign = if back { -1.0f32 } else { 1.0 };
    for (t, cos_sin) in table.chunks_exact(r).enumerate() {
        for h in 0..heads {
            let head = &mut x[(t * heads + h) * d + keep..(t * heads + h + 1) * d];
            for i0 in (0..r).step_by(2) {
                let (c, s) = (cos_sin[i0], sign * cos_sin[i0 + 1]);
                let (x0, x1) = (head[i0], head[i0 + 1]);
                head[i0] = x0 * c - x1 * s;
                head[i0 + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/// The Hadamard rotation: each `nb` values times the orthonormal Sylvester matrix, every output its row's dot product
/// with the input.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-impl.h llama_mul_mat_hadamard
fn hadamard(x: &mut [f32], nb: usize) {
    // The matrix starts as the 1 x 1 matrix 1 / sqrt(nb) (in float32) and doubles as [[H, H], [H, -H]]: entry (i, j)
    // is 1 / sqrt(nb) with the sign of the parity of the bits of i & j.
    let v = 1.0f32 / ((nb as f64).sqrt() as f32);
    let h: Vec<f32> =
        (0..nb * nb).map(|ij| if ((ij / nb) & (ij % nb)).count_ones().is_multiple_of(2) { v } else { -v }).collect();
    for block in x.chunks_exact_mut(nb) {
        let input = block.to_vec();
        for (i, out) in block.iter_mut().enumerate() {
            *out = kernels::dot(&input, &h[i * nb..(i + 1) * nb]);
        }
    }
}

/// The mixes of one hyper-connection (`hc_mixes`): for each token, `pre` and `post` (hc each) and `comb`
/// (`[src, dst]`, hc x hc).
pub(super) struct Mixes {
    pub(super) pre: Vec<f32>,
    pub(super) post: Vec<f32>,
    pub(super) comb: Vec<f32>,
}

impl Model {
    fn ds4(&self) -> &config::Deepseek4Config {
        self.config.deepseek4.as_ref().expect("a deepseek4 model")
    }

    /// The hyper-connections' copies, Sinkhorn passes and epsilon (deepseek4, deepseek41 and glm5-next).
    pub(super) fn hc_params(&self) -> (usize, usize, f32) {
        match (&self.config.deepseek4, &self.config.glm5) {
            (Some(ds), _) => (ds.hc, ds.sinkhorn_iters, ds.hc_eps),
            (None, Some(g)) => (g.hc, g.sinkhorn_iters, g.hc_eps),
            (None, None) => unreachable!("a model with hyper-connections"),
        }
    }

    /// `hc_mixes(X, fn, scale, base)`: the read and write vectors and the Sinkhorn-normalised matrix of each token.
    pub(super) fn ds4_mixes(&self, mix: &HcMixing, x: &[f32], n: usize) -> Result<Mixes> {
        let c = &self.config;
        let (hc, sinkhorn_iters, eps) = self.hc_params();
        let mut xn = x.to_vec();
        norm_plain(&mut xn, hc * c.n_embd, c.eps);
        let m = mix.fn_.apply(&xn, n)?;
        let width = (2 + hc) * hc;
        let (mut pre, mut post, mut comb) =
            (Vec::with_capacity(n * hc), Vec::with_capacity(n * hc), Vec::with_capacity(n * hc * hc));
        let sigmoid = kernels::math::sigmoid;
        for row in m.chunks_exact(width) {
            for i in 0..hc {
                pre.push(sigmoid(row[i] * mix.scale[0] + mix.base[i]) + eps);
            }
            for i in 0..hc {
                post.push(2.0 * sigmoid(row[hc + i] * mix.scale[1] + mix.base[hc + i]));
            }
            // comb[src, dst]: a softmax over dst, plus eps; then the columns (over src); then rows and columns again
            // until sinkhorn_iterations passes in all.
            let mut cm: Vec<f32> =
                (0..hc * hc).map(|i| row[2 * hc + i] * mix.scale[2] + mix.base[2 * hc + i]).collect();
            for src in 0..hc {
                let r = &mut cm[src * hc..(src + 1) * hc];
                let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                r.iter_mut().for_each(|v| *v = kernels::math::exp(*v - max));
                let sum = r.iter().fold(0.0f32, |a, v| a + v);
                r.iter_mut().for_each(|v| *v = *v / sum + eps);
            }
            let columns = |cm: &mut [f32]| {
                for dst in 0..hc {
                    let sum = (0..hc).fold(0.0f32, |a, src| a + cm[src * hc + dst]) + eps;
                    (0..hc).for_each(|src| cm[src * hc + dst] /= sum);
                }
            };
            columns(&mut cm);
            for _ in 1..sinkhorn_iters {
                for src in 0..hc {
                    let r = &mut cm[src * hc..(src + 1) * hc];
                    let sum = r.iter().fold(0.0f32, |a, v| a + v) + eps;
                    r.iter_mut().for_each(|v| *v /= sum);
                }
                columns(&mut cm);
            }
            comb.extend(cm);
        }
        Ok(Mixes { pre, post, comb })
    }

    /// `hc_pre(X, w)`: each token's copies weighted by its `hc` values of `w`, added in order.
    pub(super) fn ds4_read(&self, x: &[f32], w: &[f32], n: usize) -> Vec<f32> {
        let (hc, e) = (self.hc_params().0, self.config.n_embd);
        let mut y = vec![0.0f32; n * e];
        for t in 0..n {
            let out = &mut y[t * e..(t + 1) * e];
            for c in 0..hc {
                let (wc, row) = (w[t * hc + c], &x[(t * hc + c) * e..(t * hc + c + 1) * e]);
                for (o, v) in out.iter_mut().zip(row) {
                    *o = if c == 0 { v * wc } else { *o + v * wc };
                }
            }
        }
        y
    }

    /// `hc_post(y, R, post, comb)`: copy `dst` becomes `y post[dst] + sum_src R[src] comb[src, dst]`.
    pub(super) fn ds4_write(&self, y: &[f32], r: &[f32], mixes: &Mixes, n: usize) -> Vec<f32> {
        let (hc, e) = (self.hc_params().0, self.config.n_embd);
        let mut out = vec![0.0f32; n * hc * e];
        for t in 0..n {
            for dst in 0..hc {
                let post = mixes.post[t * hc + dst];
                let o = &mut out[(t * hc + dst) * e..(t * hc + dst + 1) * e];
                for (oi, yi) in o.iter_mut().zip(&y[t * e..(t + 1) * e]) {
                    *oi = yi * post;
                }
                for src in 0..hc {
                    let w = mixes.comb[(t * hc + src) * hc + dst];
                    for (oi, ri) in o.iter_mut().zip(&r[(t * hc + src) * e..(t * hc + src + 1) * e]) {
                        *oi += ri * w;
                    }
                }
            }
        }
        out
    }

    /// The RoPE of a block of compress ratio `ratio`: the window-only blocks use
    /// rope.freq_base, scale 1 and no YaRN; the others compress_rope_freq_base with the context's YaRN and the
    /// magnitude `dsv4_rope_attn_factor`, `1 / (1 + 0.1 ln(1 / freq_scale))` when YaRN is on.
    ///
    /// The YaRN correction range is always truncated (its ends taken to floor and ceil), as `kernels::rope_table` does:
    /// no key turns that off.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::graph::build_attention_impl
    // UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml.c ggml_rope_yarn_corr_dims
    fn ds4_rope(&self, ratio: usize) -> kernels::RopeParams {
        let p = self.rope;
        if ratio == 0 {
            return kernels::RopeParams {
                freq_base: self.config.rope_freq_base,
                freq_scale: 1.0,
                ext_factor: 0.0,
                attn_factor: 1.0,
                ..p
            };
        }
        let attn_factor =
            if p.ext_factor == 0.0 { 1.0 } else { 1.0 / (1.0 + 0.1 * kernels::math::ln(1.0 / p.freq_scale)) };
        kernels::RopeParams { freq_base: self.ds4().compress_base, attn_factor, ..p }
    }

    /// The compressor (for the attention's compressed rows, and for the indexer's keys): the batch's
    /// compressor rows, then the compressed row of every block of `ratio` positions the batch completes: a softmax
    /// over the block's positions per value (ratio 4: over 8, the previous block's first halves and this block's
    /// second halves, block 0's previous ones counting as score -inf), weighting the rows; RMSNorm with the
    /// compressor's norm; RoPE at the block's first position on the last `n_rot` values; for the indexer the
    /// Hadamard rotation; stored F16.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp
    // llama_model_deepseek4::graph::build_overlap_compressed_kv_from_state: ratio 4.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp
    // llama_model_deepseek4::graph::build_hca_compressed_kv_from_state: the other ratios.
    #[allow(clippy::too_many_arguments)]
    fn ds4_compress(
        &self,
        comp: &Compressor,
        h: &[f32],
        n: usize,
        start: usize,
        ratio: usize,
        width: usize,
        hadamard_block: usize,
        cache: &mut KvCache,
        il: usize,
        indexer: bool,
    ) -> Result<()> {
        let c = &self.config;
        let [kvp, sc] = apply_group(h, n, [&comp.kv, &comp.gate])?;
        let wide = if ratio == 4 { 2 * width } else { width };
        let state = cache.ds4_mut(il);
        let (rows, scores, out) = if indexer {
            (&mut state.ikv, &mut state.iscore, &mut state.icomp)
        } else {
            (&mut state.kv, &mut state.score, &mut state.comp)
        };
        rows.extend_from_slice(&kvp);
        for t in 0..n {
            let ape = &comp.ape[((start + t) % ratio) * wide..((start + t) % ratio + 1) * wide];
            scores.extend(sc[t * wide..(t + 1) * wide].iter().zip(ape).map(|(s, a)| s + a));
        }
        let p = self.ds4_rope(ratio);
        for pos in start..start + n {
            if (pos + 1) % ratio != 0 {
                continue;
            }
            let j = pos / ratio;
            // The entries pooled: (row, offset of its half) pairs; None for block 0's missing previous rows.
            let entries: Vec<Option<(usize, usize)>> = if ratio == 4 {
                (0..4)
                    .map(|i| (j > 0).then(|| ((j - 1) * 4 + i, 0)))
                    .chain((0..4).map(|i| Some((j * 4 + i, width))))
                    .collect()
            } else {
                (0..ratio).map(|i| Some((j * ratio + i, 0))).collect()
            };
            let mut pooled = vec![0.0f32; width];
            for (f, out_f) in pooled.iter_mut().enumerate() {
                let s: Vec<f32> = entries
                    .iter()
                    .map(|e| e.map_or(f32::NEG_INFINITY, |(row, off)| scores[row * wide + off + f]))
                    .collect();
                let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> =
                    s.iter().map(|&v| if v == f32::NEG_INFINITY { 0.0 } else { kernels::math::exp(v - max) }).collect();
                let sum = e.iter().fold(0.0f32, |a, v| a + v);
                *out_f = entries.iter().zip(&e).fold(0.0f32, |acc, (entry, &ei)| match entry {
                    Some((row, off)) => acc + rows[row * wide + off + f] * (ei / sum),
                    None => acc + 0.0 * (ei / sum),
                });
            }
            kernels::rms_norm(&mut pooled, width, c.eps, &comp.norm);
            let table = kernels::rope_table(&[j * ratio], c.n_rot, &p, None);
            rope_tail(&mut pooled, &table, 1, width, c.n_rot, false);
            if hadamard_block > 0 {
                hadamard(&mut pooled, hadamard_block);
            }
            debug_assert_eq!(out.len(), j * width);
            out.extend(pooled.iter().map(|&v| f16::from_f32(v)));
        }
        Ok(())
    }

    /// The indexer's Hadamard block: 64, doubled while the head size allows.
    fn ds4_hadamard_block(&self) -> usize {
        let d_idx = self.ds4().idx_d;
        let mut nb = 64;
        while d_idx.is_multiple_of(2 * nb) {
            nb *= 2;
        }
        nb
    }

    /// A block's attention, from its mixed input `h`.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::graph::build_attention_impl
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::graph::build_lid_top_k
    fn ds4_attention(
        &self,
        b: &Ds4Block,
        h: &[f32],
        n: usize,
        start: usize,
        il: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let (c, ds) = (&self.config, self.ds4());
        let (heads, d, r) = (c.n_head, c.d, c.n_rot);
        let ratio = ds.compress[il];
        let p = self.ds4_rope(ratio);
        let pos: Vec<usize> = (start..start + n).collect();
        let table = kernels::rope_table(&pos, r, &p, None);

        let mut qr = b.q_a.apply(h, n)?;
        kernels::rms_norm(&mut qr, ds.q_lora, c.eps, &b.q_a_norm);
        // Each head of the query is RMS-normed without a weight.
        let mut q = b.q_b.apply(&qr, n)?;
        norm_plain(&mut q, d, c.eps);
        rope_tail(&mut q, &table, heads, d, r, false);
        let mut k = b.kv.apply(h, n)?;
        kernels::rms_norm(&mut k, d, c.eps, &b.kv_norm);
        rope_tail(&mut k, &table, 1, d, r, false);
        // The window cache, F16; the values are the keys.
        cache.append(il, &k, &[]);
        if let Some(comp) = &b.comp {
            self.ds4_compress(comp, h, n, start, ratio, d, 0, cache, il, false)?;
        }
        // The lightning indexer (ratio 4): its keys, then the queries and head weights.
        let (idx_heads, d_idx) = (ds.idx_heads, ds.idx_d);
        let indexer = match &b.indexer {
            Some(ix) => {
                let nb = self.ds4_hadamard_block();
                let comp = ix.comp.as_ref().expect("a deepseek4 indexer has its compressor");
                self.ds4_compress(comp, h, n, start, 4, d_idx, nb, cache, il, true)?;
                let mut iq = ix.q_b.apply(&qr, n)?;
                let itable = kernels::rope_table(&pos, r, &self.ds4_rope(4), None);
                rope_tail(&mut iq, &itable, idx_heads, d_idx, r, false);
                hadamard(&mut iq, nb);
                let mut iw = ix.proj.apply(h, n)?;
                let s = 1.0f32 / ((d_idx * idx_heads) as f64).sqrt() as f32;
                iw.iter_mut().for_each(|v| *v *= s);
                Some((iq, iw))
            }
            None => None,
        };

        let scale = 1.0f32 / (d as f64).sqrt() as f32;
        let (window, _, _) = cache.layer(il);
        let state = cache.ds4(il);
        let (comp, icomp) = (&state.comp, &state.icomp);
        let widen = |row: &[f16]| -> Vec<f32> { row.iter().map(|&v| f32::from(v)).collect() };
        let mut o = vec![0.0f32; n * heads * d];
        for t in 0..n {
            let p_t = start + t;
            // The window: positions p0 <= p_t with p_t - p0 < n_swa, in order; then the compressed rows j < (p + 1) /
            // ratio, or the indexer's top_k of them (equal scores to the lower row), in order.
            let first = (p_t + 1).saturating_sub(ds.n_swa);
            let mut keys: Vec<Vec<f32>> = (first..=p_t).map(|i| widen(&window[i * d..(i + 1) * d])).collect();
            if let Some(blocks) = (p_t + 1).checked_div(ratio) {
                let mut vis: Vec<usize> = (0..blocks).collect();
                if let Some((iq, iw)) = &indexer
                    && vis.len() > ds.idx_top_k
                {
                    let scores: Vec<f32> = vis
                        .iter()
                        .map(|&j| {
                            let kj = widen(&icomp[j * d_idx..(j + 1) * d_idx]);
                            (0..idx_heads).fold(0.0f32, |acc, hh| {
                                let q = &iq[(t * idx_heads + hh) * d_idx..(t * idx_heads + hh + 1) * d_idx];
                                acc + kernels::dot(q, &kj).max(0.0) * iw[t * idx_heads + hh]
                            })
                        })
                        .collect();
                    let mut order: Vec<usize> = (0..vis.len()).collect();
                    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(vis[a].cmp(&vis[b])));
                    let mut kept: Vec<usize> = order[..ds.idx_top_k].iter().map(|&i| vis[i]).collect();
                    kept.sort_unstable();
                    vis = kept;
                }
                keys.extend(vis.iter().map(|&j| widen(&comp[j * d..(j + 1) * d])));
            }
            for hh in 0..heads {
                let qh = &q[(t * heads + hh) * d..(t * heads + hh + 1) * d];
                let mut s: Vec<f32> = keys.iter().map(|kj| kernels::dot(qh, kj) * scale).collect();
                kernels::softmax_with_sink(&mut s, b.sinks[hh]);
                let out = &mut o[(t * heads + hh) * d..(t * heads + hh + 1) * d];
                for (kj, &w) in keys.iter().zip(&s) {
                    for (oi, ki) in out.iter_mut().zip(kj) {
                        *oi += w * ki;
                    }
                }
            }
        }
        // Rotated back, then the grouped low-rank output: group g's heads through attn_output_a's rows g Ro ...
        rope_tail(&mut o, &table, heads, d, r, true);
        self.ds4_grouped_output(b, &o, n)
    }

    /// The grouped low-rank output: group g's heads through attn_output_a's rows g Ro .., then attn_output_b.
    fn ds4_grouped_output(&self, b: &Ds4Block, o: &[f32], n: usize) -> Result<Vec<f32>> {
        let (c, ds) = (&self.config, self.ds4());
        let (heads, d) = (c.n_head, c.d);
        let (groups, ro) = (ds.n_out_groups, ds.o_lora);
        let per = heads / groups * d;
        let mut oa = vec![0.0f32; n * groups * ro];
        for g in 0..groups {
            let input: Vec<f32> = (0..n)
                .flat_map(|t| o[t * heads * d + g * per..t * heads * d + (g + 1) * per].iter().copied())
                .collect();
            let y = kernels::linear_rows(&input, n, &b.out_a.w, g * ro, ro, None, None)?;
            for t in 0..n {
                oa[t * groups * ro + g * ro..t * groups * ro + (g + 1) * ro].copy_from_slice(&y[t * ro..(t + 1) * ro]);
            }
        }
        b.out_b.apply(&oa, n)
    }

    /// A block's experts (the routed experts and the shared expert): `sqrt(softplus(router h))`; a hash
    /// block's experts are the token's row of ffn_gate_tid2eid, the others' the top n_expert_used of the scores plus
    /// exp_probs_b (ties to the lower expert); the weights the chosen scores, divided by max(their sum, 6.1e-5) when
    /// expert_weights_norm, times expert_weights_scale unless 0 or 1; both FFNs with the block's clamped SwiGLU.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::graph::graph
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
    fn ds4_ffn(&self, b: &Ds4Block, h: &[f32], tokens: &[u32], n: usize, il: usize) -> Result<Vec<f32>> {
        let (c, ds) = (&self.config, self.ds4());
        let k = c.n_expert_used;
        let mut probs = b.router.apply(h, n)?;
        probs.iter_mut().for_each(|v| *v = kernels::math::softplus(*v).sqrt());
        let (mut chosen, mut weights) = (Vec::with_capacity(n * k), Vec::with_capacity(n * k));
        for t in 0..n {
            let p = &probs[t * c.n_expert..(t + 1) * c.n_expert];
            let selected: Vec<usize> = match &b.tid2eid {
                Some(table) => {
                    table[tokens[t] as usize * k..(tokens[t] as usize + 1) * k].iter().map(|&e| e as usize).collect()
                }
                None => {
                    let by: Vec<f32> = match &b.selection_bias {
                        Some(bias) => p.iter().zip(bias).map(|(s, b)| s + b).collect(),
                        None => p.to_vec(),
                    };
                    let mut order: Vec<usize> = (0..c.n_expert).collect();
                    order.sort_by(|&a, &b| by[b].total_cmp(&by[a]));
                    order[..k].to_vec()
                }
            };
            let sum: f32 = selected.iter().map(|&e| p[e]).fold(0.0, |a, v| a + v);
            for &e in &selected {
                // deepseek41 normalises the chosen weights only when more than one expert is used, and divides by
                // sum + 1e-20 as DeepSeek's model.py does, where deepseek4 has the lower bound of 6.1e-5.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::graph::graph
                let w = match (c.moe_renormalise, ds.v41.is_some()) {
                    (false, _) => p[e],
                    (true, false) => p[e] / sum.max(MOE_WEIGHT_FLOOR),
                    (true, true) if k > 1 => p[e] / (sum + 1e-20),
                    (true, true) => p[e],
                };
                weights.push(if c.moe_weights_scale != 1.0 { w * c.moe_weights_scale } else { w });
            }
            chosen.extend(selected);
        }
        let mut f = self.moe(
            h,
            None,
            n,
            &b.router.w,
            None,
            Some(&b.gate_exps),
            &b.up_exps,
            &b.down_exps,
            false,
            None,
            ExpertAct::SwigluClamp(ds.clamp_exp[il]),
            Some((chosen, weights)),
        )?;
        let [mut g, u] = apply_group(h, n, [&b.gate_shexp, &b.up_shexp])?;
        swiglu_clamp(&mut g, &u, ds.clamp_shexp[il]);
        let sh = b.down_shexp.apply(&g, n)?;
        add(&mut f, &sh);
        Ok(f)
    }

    /// The pass over `x`, the tokens' embeddings: the logits (or with `hidden`, the rows the output reads) of the last
    /// `keep` tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_deepseek4(
        &self,
        w: &Deepseek4Weights,
        x: &[f32],
        tokens: &[u32],
        start: usize,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
    ) -> Result<Vec<Logits>> {
        let c = &self.config;
        let (hc, e, n) = (self.ds4().hc, c.n_embd, tokens.len());
        let mut xs = Vec::with_capacity(n * hc * e);
        for row in x.chunks_exact(e) {
            for _ in 0..hc {
                xs.extend_from_slice(row);
            }
        }
        for (il, b) in w.blocks.iter().enumerate() {
            let mixes = self.ds4_mixes(&b.hc_attn, &xs, n)?;
            let mut h = self.ds4_read(&xs, &mixes.pre, n);
            kernels::rms_norm(&mut h, e, c.eps, &b.attn_norm);
            let a = self.ds4_attention(b, &h, n, start, il, cache)?;
            xs = self.ds4_write(&a, &xs, &mixes, n);
            let mixes = self.ds4_mixes(&b.hc_ffn, &xs, n)?;
            let mut h = self.ds4_read(&xs, &mixes.pre, n);
            kernels::rms_norm(&mut h, e, c.eps, &b.ffn_norm);
            let f = self.ds4_ffn(b, &h, tokens, n, il)?;
            xs = self.ds4_write(&f, &xs, &mixes, n);
        }
        // The output head, for the last `keep` tokens only: the copies of a token, RMS-normed together without a
        // weight, go through hc_head_fn; scaled by hc_head_scale, offset by hc_head_base, through a sigmoid and plus
        // hc_eps, these are the weights with which the copies are read into one row.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::graph::build_hc_head
        let last = &xs[(n - keep) * hc * e..];
        let head = w.head.as_ref().expect("a deepseek4 model has its output head");
        let mut xn = last.to_vec();
        norm_plain(&mut xn, hc * e, c.eps);
        let m = head.fn_.apply(&xn, keep)?;
        let read: Vec<f32> = m
            .chunks_exact(hc)
            .flat_map(|row| {
                (0..hc).map(|i| kernels::math::sigmoid(row[i] * head.scale[0] + head.base[i]) + self.ds4().hc_eps)
            })
            .collect();
        let mut y = self.ds4_read(last, &read, keep);
        kernels::rms_norm(&mut y, e, c.eps, &self.output_norm);
        if hidden {
            return Ok(y.chunks_exact(e).map(|row| Logits::from_vec(row.to_vec())).collect());
        }
        let logits = self.output.apply(&y, keep)?;
        Ok(logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect())
    }
}

/// What deepseek41's index sources chose in one pass: for each block that is an index source, each token's kept rows;
/// and for each token, the candidate blocks the candidate source kept.
#[derive(Default)]
struct Chosen41 {
    rows: Vec<Option<Vec<Vec<usize>>>>,
    candidates: Vec<Option<Vec<usize>>>,
}

impl Model {
    /// The cache state of each block: deepseek4's compressed blocks; deepseek41's kv sources, whose compressed rows are
    /// `d + idx_d` wide ([lat, ik]), and none for the blocks that read another block's rows.
    pub(super) fn ds4_cache_layers(&self) -> Vec<crate::model::kv_cache::Ds4Layer> {
        let (c, ds) = (&self.config, self.ds4());
        (0..c.n_layer)
            .map(|il| {
                let ratio = ds.compress[il];
                match &ds.v41 {
                    None => crate::model::kv_cache::Ds4Layer {
                        ratio,
                        width: if ratio == 4 { 2 * c.d } else { c.d },
                        d: c.d,
                        d_idx: if ratio == 4 { ds.idx_d } else { 0 },
                        ..Default::default()
                    },
                    Some(v) if ratio > 0 && v.kv_source(il) == Some(il) => {
                        crate::model::kv_cache::Ds4Layer { ratio, width: c.d, d: c.d + ds.idx_d, ..Default::default() }
                    }
                    Some(_) => crate::model::kv_cache::Ds4Layer::default(),
                }
            })
            .collect()
    }

    /// Engram: each copy plus the n-gram embedding's value, gated by its own key.
    ///
    /// A token's context is its compressed id (through `engram.token_map`) and those of the ngram - 1 tokens before it.
    /// A slot before the start of the sequence, or a token the map does not hold, stops the context there: it and every
    /// older slot take the pad token's id. For each order o from 1 to ngram - 1 the ids up to o, each multiplied by its
    /// multiplier, are joined by xor in wrapping 64-bit arithmetic, and each head reads row `rolling % size + offset`.
    /// Each copy h then takes `dot = sum(rms_norm(x_h) * rms_norm(key_h) * engram_gate_h) / sqrt(E)` and adds the value
    /// times `sigmoid(sign(dot) sqrt(max(|dot|, 1e-6)))`, where the sign of 0 is +1.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::engram_hash
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::graph::build_engram
    #[allow(clippy::too_many_arguments)]
    fn ds41_engram(
        &self,
        w: &Deepseek4Weights,
        eng: &Engram,
        xs: &mut [f32],
        il: usize,
        start: usize,
        n: usize,
        history: &[u32],
    ) -> Result<()> {
        let (c, ds) = (&self.config, self.ds4());
        let cfg = ds.v41.as_ref().and_then(|v| v.engram.as_ref()).expect("an Engram block has its configuration");
        let (hc, e) = (ds.hc, c.n_embd);
        let block = cfg.layers.iter().position(|&l| l == il).expect("an Engram block is listed");
        let (cols, ngram) = (cfg.cols(), cfg.ngram);
        let mult = &cfg.mult[block * ngram..(block + 1) * ngram];
        let cid = |t: u32| cfg.map.get(t as usize).map(|&v| i64::from(v));
        let mut ids = Vec::with_capacity(n * cols);
        for t in 0..n {
            let p = start + t;
            let mut toks = Vec::with_capacity(ngram);
            let mut blocked = false;
            for s in 0..ngram {
                let id = p.checked_sub(s).and_then(|q| cid(history[q]));
                blocked = blocked || id.is_none();
                toks.push(if blocked { cfg.pad } else { id.unwrap_or(cfg.pad) });
            }
            let mut rolling = (toks[0] as u64).wrapping_mul(mult[0]);
            for o in 1..ngram {
                rolling ^= (toks[o] as u64).wrapping_mul(mult[o]);
                for hh in 0..cfg.heads {
                    let col = block * cols + (o - 1) * cfg.heads + hh;
                    ids.push((rolling % cfg.sizes[col] + cfg.offsets[col]) as u32);
                }
            }
        }
        let table = w.engram_table.as_ref().expect("an Engram model has its table");
        let rows = kernels::rows(table, &ids)?;
        let kvv = eng.kv.apply(&rows, n)?;
        let mut xn = xs.to_vec();
        norm_plain(&mut xn, e, c.eps);
        let inv = 1.0f32 / (e as f64).sqrt() as f32;
        for t in 0..n {
            let row = &kvv[t * (hc + 1) * e..(t + 1) * (hc + 1) * e];
            let mut key = row[..hc * e].to_vec();
            norm_plain(&mut key, e, c.eps);
            let value = &row[hc * e..];
            for h in 0..hc {
                let at = (t * hc + h) * e;
                let prod: Vec<f32> = xn[at..at + e].iter().zip(&key[h * e..(h + 1) * e]).map(|(a, b)| a * b).collect();
                let dot = kernels::dot(&prod, &eng.gate[h * e..(h + 1) * e]) * inv;
                let sign = if dot < 0.0 { -1.0f32 } else { 1.0 };
                let g = kernels::math::sigmoid(dot.abs().max(1e-6).sqrt() * sign);
                for (x, v) in xs[at..at + e].iter_mut().zip(value) {
                    *x += v * g;
                }
            }
        }
        Ok(())
    }

    /// deepseek41's compressed rows, in a kv source.
    ///
    /// Each position has its row `attn_compressor_kv h` and its score `attn_compressor_gate h` (ratio 2) or 0 (ratio 1,
    /// with no position embedding and no overlap). Block j is pooled when its last position arrives: a softmax over its
    /// r positions per feature weights the rows, then RMSNorm with `attn_compressor_norm` gives the latent; the index
    /// key is `RMSNorm(indexer.attn_k latent) * indexer.k_norm`. Both are rotated at position j r and stored as one F16
    /// row, the latent then the index key.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::graph::build_attention41
    #[allow(clippy::too_many_arguments)]
    fn ds41_compress(
        &self,
        comp: &Compressor41,
        h: &[f32],
        n: usize,
        start: usize,
        ratio: usize,
        cache: &mut KvCache,
        il: usize,
    ) -> Result<()> {
        let (c, ds) = (&self.config, self.ds4());
        let (d, d_idx, r) = (c.d, ds.idx_d, c.n_rot);
        let kvp = comp.kv.apply(h, n)?;
        let sc = match &comp.gate {
            Some(g) if ratio > 1 => g.apply(h, n)?,
            _ => vec![0.0f32; n * d],
        };
        let p = self.ds4_rope(ratio);
        let state = cache.ds4_mut(il);
        state.kv.extend_from_slice(&kvp);
        state.score.extend_from_slice(&sc);
        for pos in start..start + n {
            if (pos + 1) % ratio != 0 {
                continue;
            }
            let j = pos / ratio;
            let mut lat = vec![0.0f32; d];
            for (f, out) in lat.iter_mut().enumerate() {
                let s: Vec<f32> = (0..ratio).map(|i| state.score[(j * ratio + i) * d + f]).collect();
                let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = s.iter().map(|&v| kernels::math::exp(v - max)).collect();
                let sum = ex.iter().fold(0.0f32, |a, v| a + v);
                *out = (0..ratio).fold(0.0f32, |acc, i| acc + state.kv[(j * ratio + i) * d + f] * (ex[i] / sum));
            }
            kernels::rms_norm(&mut lat, d, c.eps, &comp.norm);
            let mut ik = comp.ik.apply(&lat, 1)?;
            kernels::rms_norm(&mut ik, d_idx, c.eps, &comp.k_norm);
            let table = kernels::rope_table(&[j * ratio], r, &p, None);
            rope_tail(&mut ik, &table, 1, d_idx, r, false);
            rope_tail(&mut lat, &table, 1, d, r, false);
            debug_assert_eq!(state.comp.len(), j * (d + d_idx));
            state.comp.extend(lat.iter().chain(&ik).map(|&v| f16::from_f32(v)));
        }
        Ok(())
    }

    /// An index source's choice for each token of the batch.
    ///
    /// The index query is `indexer.attn_q_b qr` per head, rotated as the keys are; the head weights are `indexer.proj h
    /// / sqrt(d_idx n_head_idx)`; a visible row j scores the sum over heads of `max(iq_h . ik_j, 0) w_h` (V4.1 has no
    /// Hadamard rotation here). The candidate source also keeps `candidate_top_k_blocks` blocks of
    /// `candidate_block_size` rows, ranked by their largest score, the block holding the newest visible row always kept
    /// (its score raised by 1e30); the index sources after it score only rows inside those blocks. Each source keeps
    /// its best `indexer.top_k` rows, equal scores at the boundary going to the lower row, as in deepseek4.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::graph::build_attention41
    #[allow(clippy::too_many_arguments)]
    fn ds41_choose(
        &self,
        ix: &Indexer,
        qr: &[f32],
        h: &[f32],
        n: usize,
        start: usize,
        il: usize,
        src: usize,
        cache: &KvCache,
        chosen: &mut Chosen41,
    ) -> Result<()> {
        let (c, ds) = (&self.config, self.ds4());
        let v = ds.v41.as_ref().expect("a deepseek41 model");
        let (d, d_idx, heads, r) = (c.d, ds.idx_d, ds.idx_heads, c.n_rot);
        let ratio = ds.compress[il];
        let pos: Vec<usize> = (start..start + n).collect();
        let mut iq = ix.q_b.apply(qr, n)?;
        let table = kernels::rope_table(&pos, r, &self.ds4_rope(ratio), None);
        rope_tail(&mut iq, &table, heads, d_idx, r, false);
        let mut iw = ix.proj.apply(h, n)?;
        let s = 1.0f32 / ((d_idx * heads) as f64).sqrt() as f32;
        iw.iter_mut().for_each(|x| *x *= s);
        let comp = &cache.ds4(src).comp;
        let width = d + d_idx;
        // Best first, ties to the lower row.
        let top = |scores: &[f32], rows: &[usize], k: usize| -> Vec<usize> {
            let mut order: Vec<usize> = (0..rows.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(rows[a].cmp(&rows[b])));
            order.iter().take(k).map(|&i| rows[i]).collect()
        };
        if chosen.candidates.len() < n {
            chosen.candidates.resize(n, None);
        }
        let mut kept = Vec::with_capacity(n);
        for t in 0..n {
            let all: Vec<usize> = (0..(start + t + 1) / ratio).collect();
            let score = |j: usize| -> f32 {
                let kj: Vec<f32> = comp[j * width + d..(j + 1) * width].iter().map(|&x| f32::from(x)).collect();
                (0..heads).fold(0.0f32, |acc, hh| {
                    let q = &iq[(t * heads + hh) * d_idx..(t * heads + hh + 1) * d_idx];
                    acc + kernels::dot(q, &kj).max(0.0) * iw[t * heads + hh]
                })
            };
            let scores: Vec<f32> = all.iter().map(|&j| score(j)).collect();
            let bs = v.cand_bs;
            if v.cand_src == Some(il) && !all.is_empty() {
                let newest = (all.len() - 1) / bs;
                let blocks: Vec<usize> = (0..=newest).collect();
                let best: Vec<f32> = blocks
                    .iter()
                    .map(|&b| {
                        let m = all
                            .iter()
                            .zip(&scores)
                            .filter(|(j, _)| **j / bs == b)
                            .map(|(_, &s)| s)
                            .fold(f32::NEG_INFINITY, f32::max);
                        if b == newest { m + 1e30 } else { m }
                    })
                    .collect();
                chosen.candidates[t] = Some(top(&best, &blocks, v.cand_top_k));
            }
            let (vis, vis_scores): (Vec<usize>, Vec<f32>) = match v.cand_src {
                Some(cs) if cs < il => {
                    let blocks = chosen.candidates[t].clone().unwrap_or_default();
                    all.iter().zip(&scores).filter(|(j, _)| blocks.contains(&(**j / bs))).map(|(&j, &s)| (j, s)).unzip()
                }
                _ => (all, scores),
            };
            kept.push(if vis.len() > ds.idx_top_k { top(&vis_scores, &vis, ds.idx_top_k) } else { vis });
        }
        if chosen.rows.len() < c.n_layer {
            chosen.rows.resize(c.n_layer, None);
        }
        chosen.rows[il] = Some(kept);
        Ok(())
    }

    /// A deepseek41 block's attention, from its input `h`: deepseek4's without the per-head query norm, attending to the
    /// window and to the rows of its kv source that its index source kept.
    #[allow(clippy::too_many_arguments)]
    fn ds41_attention(
        &self,
        b: &Ds4Block,
        h: &[f32],
        n: usize,
        start: usize,
        il: usize,
        cache: &mut KvCache,
        chosen: &mut Chosen41,
    ) -> Result<Vec<f32>> {
        let (c, ds) = (&self.config, self.ds4());
        let v = ds.v41.as_ref().expect("a deepseek41 model");
        let (heads, d, r) = (c.n_head, c.d, c.n_rot);
        let ratio = ds.compress[il];
        let p = self.ds4_rope(ratio);
        let pos: Vec<usize> = (start..start + n).collect();
        let table = kernels::rope_table(&pos, r, &p, None);
        let mut qr = b.q_a.apply(h, n)?;
        kernels::rms_norm(&mut qr, ds.q_lora, c.eps, &b.q_a_norm);
        let mut q = b.q_b.apply(&qr, n)?;
        rope_tail(&mut q, &table, heads, d, r, false);
        let mut k = b.kv.apply(h, n)?;
        kernels::rms_norm(&mut k, d, c.eps, &b.kv_norm);
        rope_tail(&mut k, &table, 1, d, r, false);
        cache.append(il, &k, &[]);
        let src = if ratio > 0 { v.kv_source(il) } else { None };
        if let Some(comp) = &b.comp41 {
            self.ds41_compress(comp, h, n, start, ratio, cache, il)?;
        }
        if let (Some(ix), Some(src)) = (&b.indexer, src) {
            self.ds41_choose(ix, &qr, h, n, start, il, src, cache, chosen)?;
        }
        let rows = match (src, v.idx_source(il)) {
            (Some(_), Some(is)) => chosen.rows.get(is).and_then(Option::as_ref),
            _ => None,
        };
        let scale = 1.0f32 / (d as f64).sqrt() as f32;
        let (window, _, _) = cache.layer(il);
        let width = d + ds.idx_d;
        let widen = |row: &[f16]| -> Vec<f32> { row.iter().map(|&x| f32::from(x)).collect() };
        let mut o = vec![0.0f32; n * heads * d];
        for t in 0..n {
            let p_t = start + t;
            let first = (p_t + 1).saturating_sub(ds.n_swa);
            let mut keys: Vec<Vec<f32>> = (first..=p_t).map(|i| widen(&window[i * d..(i + 1) * d])).collect();
            if let (Some(src), Some(rows)) = (src, rows) {
                let comp = &cache.ds4(src).comp;
                let mut sel = rows[t].clone();
                sel.sort_unstable();
                keys.extend(sel.iter().map(|&j| widen(&comp[j * width..j * width + d])));
            }
            for hh in 0..heads {
                let qh = &q[(t * heads + hh) * d..(t * heads + hh + 1) * d];
                let mut s: Vec<f32> = keys.iter().map(|kj| kernels::dot(qh, kj) * scale).collect();
                kernels::softmax_with_sink(&mut s, b.sinks[hh]);
                let out = &mut o[(t * heads + hh) * d..(t * heads + hh + 1) * d];
                for (kj, &wt) in keys.iter().zip(&s) {
                    for (oi, ki) in out.iter_mut().zip(kj) {
                        *oi += wt * ki;
                    }
                }
            }
        }
        rope_tail(&mut o, &table, heads, d, r, true);
        self.ds4_grouped_output(b, &o, n)
    }

    /// The pass of deepseek41: the copies are read one sublayer late (a block's attention with the previous block's FFN
    /// read vector, the first block's with copy 0; the FFN with the attention's, on the new copies; the output with the
    /// last FFN read vector), Engram before the mixing of its blocks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_deepseek41(
        &self,
        w: &Deepseek4Weights,
        x: &[f32],
        tokens: &[u32],
        start: usize,
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
    ) -> Result<Vec<Logits>> {
        let c = &self.config;
        let (hc, e, n) = (self.ds4().hc, c.n_embd, tokens.len());
        // The first block's cache keeps the token history Engram hashes.
        let history = {
            let state = cache.ds4_mut(0);
            debug_assert_eq!(state.tokens.len(), start);
            state.tokens.extend_from_slice(tokens);
            state.tokens.clone()
        };
        let mut xs = Vec::with_capacity(n * hc * e);
        for row in x.chunks_exact(e) {
            for _ in 0..hc {
                xs.extend_from_slice(row);
            }
        }
        let mut chosen = Chosen41::default();
        let mut pre_prev: Option<Vec<f32>> = None;
        for (il, b) in w.blocks.iter().enumerate() {
            if let Some(eng) = &b.engram {
                self.ds41_engram(w, eng, &mut xs, il, start, n, &history)?;
            }
            let a_mix = self.ds4_mixes(&b.hc_attn, &xs, n)?;
            let mut h = match &pre_prev {
                Some(pre) => self.ds4_read(&xs, pre, n),
                None => xs.chunks_exact(hc * e).flat_map(|copies| copies[..e].iter().copied()).collect(),
            };
            kernels::rms_norm(&mut h, e, c.eps, &b.attn_norm);
            let a = self.ds41_attention(b, &h, n, start, il, cache, &mut chosen)?;
            xs = self.ds4_write(&a, &xs, &a_mix, n);
            let f_mix = self.ds4_mixes(&b.hc_ffn, &xs, n)?;
            let mut h = self.ds4_read(&xs, &a_mix.pre, n);
            kernels::rms_norm(&mut h, e, c.eps, &b.ffn_norm);
            let f = self.ds4_ffn(b, &h, tokens, n, il)?;
            xs = self.ds4_write(&f, &xs, &f_mix, n);
            pre_prev = Some(f_mix.pre);
        }
        let pre = pre_prev.expect("a model has blocks");
        let mut y = self.ds4_read(&xs[(n - keep) * hc * e..], &pre[(n - keep) * hc..], keep);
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

    /// The orthonormal Sylvester matrix is symmetric and its own inverse: two rotations give the input back (to rounding).
    #[test]
    fn hadamard_twice_is_the_identity() {
        let x: Vec<f32> = (0..256).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
        let mut y = x.clone();
        hadamard(&mut y, 128);
        assert!(x.iter().zip(&y).any(|(a, b)| (a - b).abs() > 1e-3), "the rotation changes the values");
        hadamard(&mut y, 128);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }

    /// Rotating back undoes the rotation of the last `r` values and leaves the first ones.
    #[test]
    fn rope_back_undoes_rope() {
        let (heads, d, r) = (2, 8, 4);
        let p = kernels::RopeParams {
            freq_base: 10000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: 4096,
        };
        let table = kernels::rope_table(&[3, 7], r, &p, None);
        let x: Vec<f32> = (0..2 * heads * d).map(|i| i as f32 / 10.0).collect();
        let mut y = x.clone();
        rope_tail(&mut y, &table, heads, d, r, false);
        for t in 0..2 * heads {
            assert_eq!(y[t * d..t * d + d - r], x[t * d..t * d + d - r]);
        }
        rope_tail(&mut y, &table, heads, d, r, true);
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }
}
