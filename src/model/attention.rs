//! Attention: the scales each architecture uses, multi-head attention over the cache, and deepseek2's
//! latent attention.

use super::*;

impl Model {
    /// The query scale (multiplied after RoPE; `None` when the query is not scaled) and the scale of the
    /// attention scores, for the CPU's and the GPU's forward pass alike.
    pub(super) fn attention_scales(&self) -> (Option<f32>, f32) {
        let c = &self.config;
        let gemma = c.arch.is_gemma();
        let gemma4 = c.arch == Architecture::Gemma4;
        let phi = c.arch == Architecture::Phi3;
        let embd = c.n_embd;
        // gemma3 and phi3 multiply the query by a scale after RoPE and leave the scores as they are. The scale is
        // 1 / sqrt(key_length) (in float32), except in gemma3's 27B model (62 blocks), where llama.cpp uses
        // 1 / sqrt(embedding_length / head_count) with the division in integers. gemma4 scales neither the query
        // nor the scores: its attention scale is 1. The other architectures scale the scores by 1 / sqrt(d).
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::load_arch_hparams
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/phi3.cpp llama_model_phi3::graph
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_hparams
        if let (Some(ml), Architecture::BailingMoe3) = (c.mla, c.arch) {
            // bailingmoe3 scales the scores by 1 / sqrt(key_length_mla) alone, without deepseek2's YaRN magnitude
            // factor.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::graph::graph
            (None, 1.0 / (ml.d_k as f32).sqrt())
        } else if let Some(ml) = c.mla {
            // deepseek2 folds YaRN's magnitude into the score scale. The RoPE attention factor first has the
            // loader's YaRN adjustment taken back out (times 1 + 0.1 ln(1 / freq_scale)); the magnitude is that
            // times 1 + 0.1 rope_yarn_log_mul ln(1 / freq_scale), and the scale is its square over sqrt(d_k), all
            // in float32.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::graph::graph
            let ln = crate::kernels::math::ln(1.0 / self.rope.freq_scale);
            let attn_org = self.rope.attn_factor * (1.0 + 0.1 * ln);
            let mscale = attn_org * (1.0 + 0.1 * c.rope_yarn_log_mul * ln);
            (None, mscale * mscale / (ml.d_k as f32).sqrt())
        } else if gemma4 {
            (None, 1.0)
        } else if gemma || phi {
            let size = if gemma && c.n_layer == 62 { embd / c.n_head } else { c.d };
            (Some(1.0 / (size as f32).sqrt()), 1.0)
        } else if c.attention_scale != 0.0 {
            // granite's attention.scale, when the file gives one, takes the place of 1 / sqrt(head size); smollm3
            // does the same.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/granite.cpp llama_model_granite::graph::build_attention_layer
            // UPSTREAM llama.cpp f6d944f6d5d3 src/models/smollm3.cpp llama_model_smollm3::graph::graph
            (None, c.attention_scale)
        } else {
            (None, 1.0 / (c.d as f32).sqrt())
        }
    }

    /// deepseek2's attention in an older file, one with the joined `attn_kv_b`, for the `n` tokens of `h`,
    /// before `attn_output`: `n * n_head * d_v` values.
    ///
    /// The model's query head is [d_nope unrotated, d_rope rotated] and its key head [the head's d_nope
    /// key values from the latent, the shared rotated part]. Here both are laid out with the rotated part
    /// first, so that RoPE's NORM pairs are the first `d_rope` values of a head as everywhere else
    /// (`kernels::rope`); each score is then the same dot product with its terms added in another order, which
    /// may change its last bits but not its meaning. The value
    /// heads are padded with zeros to `d_k`, so that keys and values share the cache's head size; each
    /// output value is its own weighted sum, so the padding changes none of the first `d_v`, which are
    /// kept. The shared rotated part is copied to every head before RoPE, which rotates each copy as it
    /// would the one.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::graph::graph: the branch
    // without is_mla.
    pub(super) fn latent_attention(
        &self,
        m: &Mla,
        h: &[f32],
        pos: &[usize],
        il: usize,
        cache: &mut KvCache,
        kq_scale: f32,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let ml = c.mla.expect("a latent-attention block has its sizes");
        let n = pos.len();
        let (heads, dk, dn, dr, dv, lora) = (c.n_head, ml.d_k, ml.d_nope, ml.d_rope, ml.d_v, ml.kv_lora_rank);
        let qq = match &m.q_a {
            Some((a, norm)) => {
                let mut t = a.apply(h, n)?;
                kernels::rms_norm(&mut t, ml.q_lora_rank, c.eps, norm);
                m.q.apply(&t, n)?
            }
            None => m.q.apply(h, n)?,
        };
        let ckv = m.kv_a.apply(h, n)?;
        let mut latent: Vec<f32> = ckv.chunks_exact(lora + dr).flat_map(|r| r[..lora].iter().copied()).collect();
        kernels::rms_norm(&mut latent, lora, c.eps, &m.kv_a_norm);
        let kv_b = match &m.kv {
            MlaKv::Decompressed(kv_b) => kv_b,
            MlaKv::Absorbed { k_b, v_b } => {
                return self.absorbed_attention(k_b, v_b, &qq, &ckv, &latent, pos, il, cache, kq_scale);
            }
        };
        let kvb = kv_b.apply(&latent, n)?;
        let (mut q, mut k, mut v) = (
            Vec::with_capacity(n * heads * dk),
            Vec::with_capacity(n * heads * dk),
            Vec::with_capacity(n * heads * dk),
        );
        for t in 0..n {
            let k_pe = &ckv[t * (lora + dr) + lora..(t + 1) * (lora + dr)];
            for hd in 0..heads {
                let qh = &qq[(t * heads + hd) * dk..(t * heads + hd + 1) * dk];
                q.extend_from_slice(&qh[dn..]);
                q.extend_from_slice(&qh[..dn]);
                let b = &kvb[(t * heads + hd) * (dn + dv)..(t * heads + hd + 1) * (dn + dv)];
                k.extend_from_slice(k_pe);
                k.extend_from_slice(&b[..dn]);
                v.extend_from_slice(&b[dn..]);
                v.resize(v.len() + dk - dv, 0.0);
            }
        }
        kernels::rope(&mut q, pos, heads, dk, dr, false, &self.rope, None);
        kernels::rope(&mut k, pos, heads, dk, dr, false, &self.rope, None);
        cache.append(il, &k, &v);
        let a = self.attention(&q, pos, cache, il, c.layers[il], kq_scale, None, None, None);
        Ok(a.chunks_exact(dk).flat_map(|head| head[..dv].iter().copied()).collect())
    }

    /// [`Model::latent_attention`] in a file with the split `attn_k_b` and `attn_v_b` (the absorbed form), from the
    /// query `qq` (`n * n_head * d_k`), `attn_kv_a_mqa`'s output `ckv` and the normed latent: each head's
    /// unrotated query is taken into latent space by its rows of `attn_k_b`; every head attends to one cached
    /// row per token, [rotated key, latent], whose latent is also the value; each head's output goes back
    /// through its rows of `attn_v_b`. As in the decompressed branch, the rotated part comes first in the
    /// query and the key (the model has it last: the same dot products, their terms added in another order),
    /// and the value row is the latent padded with zeros to the row's size; the padding changes none of the
    /// latent's outputs, which are kept.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::graph::graph: the is_mla
    // branch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn absorbed_attention(
        &self,
        k_b: &Matrix,
        v_b: &Matrix,
        qq: &[f32],
        ckv: &[f32],
        latent: &[f32],
        pos: &[usize],
        il: usize,
        cache: &mut KvCache,
        kq_scale: f32,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let ml = c.mla.expect("a latent-attention block has its sizes");
        let n = pos.len();
        let (heads, dk, dn, dr, dv, lora) = (c.n_head, ml.d_k, ml.d_nope, ml.d_rope, ml.d_v, ml.kv_lora_rank);
        let row = dr + lora;
        // Each head's unrotated query, taken into latent space by that head's rows of attn_k_b.
        let mut q = vec![0.0f32; n * heads * row];
        for hd in 0..heads {
            let q_nope: Vec<f32> =
                (0..n).flat_map(|t| qq[(t * heads + hd) * dk..(t * heads + hd) * dk + dn].iter().copied()).collect();
            let q_abs = kernels::linear_rows(&q_nope, n, k_b, hd * lora, lora, None, None)?;
            for t in 0..n {
                let dst = &mut q[(t * heads + hd) * row..(t * heads + hd + 1) * row];
                dst[..dr].copy_from_slice(&qq[(t * heads + hd) * dk + dn..(t * heads + hd + 1) * dk]);
                dst[dr..].copy_from_slice(&q_abs[t * lora..(t + 1) * lora]);
            }
        }
        let (mut k, mut v) = (Vec::with_capacity(n * row), Vec::with_capacity(n * row));
        for t in 0..n {
            k.extend_from_slice(&ckv[t * row + lora..(t + 1) * row]);
            k.extend_from_slice(&latent[t * lora..(t + 1) * lora]);
            v.extend_from_slice(&latent[t * lora..(t + 1) * lora]);
            v.resize(v.len() + dr, 0.0);
        }
        kernels::rope(&mut q, pos, heads, row, dr, false, &self.rope, None);
        kernels::rope(&mut k, pos, 1, row, dr, false, &self.rope, None);
        cache.append(il, &k, &v);
        let o = self.attention(&q, pos, cache, il, c.layers[il], kq_scale, None, None, None);
        // Each head's output, its latent part taken back out of latent space by that head's rows of attn_v_b.
        let mut a = vec![0.0f32; n * heads * dv];
        for hd in 0..heads {
            let o_h: Vec<f32> =
                (0..n).flat_map(|t| o[(t * heads + hd) * row..(t * heads + hd) * row + lora].iter().copied()).collect();
            let a_h = kernels::linear_rows(&o_h, n, v_b, hd * dv, dv, None, None)?;
            for t in 0..n {
                a[(t * heads + hd) * dv..(t * heads + hd + 1) * dv].copy_from_slice(&a_h[t * dv..(t + 1) * dv]);
            }
        }
        Ok(a)
    }

    /// Causal attention of the queries `q` (at positions `pos`) over the cache. Query head h reads
    /// KV head `h / (n_head / n_head_kv)`; a cached token is visible when its position is not after
    /// the query's.
    ///
    /// `window` is a sliding window such as gemma3's: with `Some(n_swa)`, a cached token at position p0 is
    /// hidden from a query at p1 when p1 - p0 >= n_swa.
    ///
    /// `block_end` is the last position of a picture's rows, when this pass is one picture's and the model's
    /// window layers read it in both directions (`Model::picture_block_end`): a query then also sees the later
    /// keys up to it, the window still bounding the past from the query's own position.
    ///
    /// `layer` is the cache layer to read, which in gemma4 may be an earlier block's
    /// ([`config::ModelConfig::kv_layer`]); `shape` holds the querying block's head counts and size.
    ///
    /// Each value is `kq_scale * dot(q, k)` for every visible key (the defined [`kernels::dot`]),
    /// [`kernels::softmax`] of those, and their weighted sum of the value rows ([`kernels::dot::weighted_sum`]:
    /// 32 running sums by the key's index in the cache, then the dot product's fixed tree). The work is shared out in tasks
    /// of up to [`ATTENTION_QUERIES`] queries and the query heads of one KV head (or one query head
    /// when that would leave threads idle). A task widens the f16 keys and values its queries see once,
    /// for all its heads and queries, where widening them for every query and head took most of the
    /// time of a long prompt. The order of every sum is as before, so the bits are.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-kv-cache.cpp llama_kv_cache::set_input_attn_mask: gemma4's
    // picture rows are read both ways on the window layers only (LLAMA_NON_CAUSAL_TYPE_SWA_ONLY).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &self,
        q: &[f32],
        pos: &[usize],
        cache: &KvCache,
        layer: usize,
        shape: config::LayerShape,
        kq_scale: f32,
        window: Option<usize>,
        block_end: Option<usize>,
        sinks: Option<&[f32]>,
    ) -> Vec<f32> {
        let (n_head, n_head_kv, d) = (shape.n_head, shape.n_head_kv, shape.d);
        let group = n_head / n_head_kv;
        let (ck, cv, cpos) = cache.layer(layer);
        let kvw = n_head_kv * d;
        let n = pos.len();
        let dot = kernels::dot::implementation();
        let pool = kernels::pool::global();
        let blocks = n.div_ceil(ATTENTION_QUERIES);
        // A whole group of heads per task when that still gives every thread two tasks.
        let heads_per_task = if blocks * n_head_kv >= 2 * pool.threads() { group } else { 1 };
        let tasks_per_block = n_head / heads_per_task;
        let mut results: Vec<Vec<f32>> = vec![Vec::new(); blocks * tasks_per_block];
        pool.for_each_chunk_mut(&mut results, 1, |task, slot| {
            let (b, part) = (task / tasks_per_block, task % tasks_per_block);
            let heads = part * heads_per_task..(part + 1) * heads_per_task;
            let kv_head = heads.start / group;
            let queries = b * ATTENTION_QUERIES..(n.min((b + 1) * ATTENTION_QUERIES));
            let visible: Vec<Vec<usize>> = queries
                .clone()
                .map(|t| {
                    (0..cpos.len())
                        .filter(|&j| {
                            (cpos[j] <= pos[t] || block_end.is_some_and(|end| cpos[j] <= end))
                                && window.is_none_or(|n_swa| pos[t] < cpos[j] + n_swa)
                        })
                        .collect()
                })
                .collect();
            // The keys and values any of these queries sees.
            let lo = visible.iter().filter_map(|v| v.first()).copied().min().unwrap_or(0);
            let hi = visible.iter().filter_map(|v| v.last()).map(|&j| j + 1).max().unwrap_or(lo);
            let (nq, nh) = (queries.len(), heads.len());
            // The scores, the keys widened SCORE_KEYS at a time and scored by every query and head of the task
            // while they are in the processor's nearest cache; each query's scores in key order, as before.
            // Widened all at once and read again for every query and head, a prompt's keys (256 KB a task at 500
            // tokens of 128 values) did not stay in the cache, and a score took about 19 ns (Qwen3-0.6B).
            const SCORE_KEYS: usize = 32;
            let mut scores: Vec<Vec<f32>> = (0..nq * nh).map(|i| Vec::with_capacity(visible[i / nh].len())).collect();
            let mut next = vec![0usize; nq];
            let mut chunk = vec![0.0f32; SCORE_KEYS * d];
            for c0 in (lo..hi).step_by(SCORE_KEYS) {
                let c1 = (c0 + SCORE_KEYS).min(hi);
                for j in c0..c1 {
                    let at = j * kvw + kv_head * d;
                    crate::dtype::halves_to_f32(&ck[at..at + d], &mut chunk[(j - c0) * d..(j - c0 + 1) * d]);
                }
                for (qi, t) in queries.clone().enumerate() {
                    let seen = &visible[qi][next[qi]..];
                    let here = seen.partition_point(|&j| j < c1);
                    next[qi] += here;
                    for (hi_, h) in heads.clone().enumerate() {
                        let qh = &q[(t * n_head + h) * d..(t * n_head + h + 1) * d];
                        let row = &mut scores[qi * nh + hi_];
                        row.extend(
                            seen[..here].iter().map(|&j| kq_scale * dot(qh, &chunk[(j - c0) * d..(j - c0 + 1) * d])),
                        );
                    }
                }
            }
            let mut out = vec![0.0f32; nq * nh * d];
            let mut lanes = Vec::new();
            for qi in 0..nq {
                for (hi_, h) in heads.clone().enumerate() {
                    let scores = &mut scores[qi * nh + hi_];
                    // gpt-oss: the head's sink joins the softmax as one more score that has no value row.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/openai-moe.cpp llama_model_openai_moe::graph::graph
                    match sinks {
                        Some(sinks) => kernels::softmax_with_sink(scores, sinks[h]),
                        None => kernels::softmax(scores),
                    }
                    // The weighted sum of the values, each key's terms in the running sum of its index in the cache,
                    // the values read from the cache as halves (`kernels::dot::weighted_sum_halves`: widened as
                    // they are read, half the bytes of a widened copy).
                    let o = &mut out[(qi * nh + hi_) * d..(qi * nh + hi_ + 1) * d];
                    let value = |j: usize| &cv[j * kvw + kv_head * d..j * kvw + (kv_head + 1) * d];
                    let terms = visible[qi].iter().zip(scores.iter()).map(|(&j, &s)| (j, s, value(j)));
                    kernels::dot::weighted_sum_halves(o, terms, &mut lanes);
                }
            }
            slot[0] = out;
        });
        // Each task's rows to their places: query t, head h at (t * n_head + h) * d.
        let mut out = vec![0.0f32; n * n_head * d];
        for (task, rows) in results.iter().enumerate() {
            let (b, part) = (task / tasks_per_block, task % tasks_per_block);
            for (i, row) in rows.chunks_exact(d).enumerate() {
                let (t, h) = (b * ATTENTION_QUERIES + i / heads_per_task, part * heads_per_task + i % heads_per_task);
                out[(t * n_head + h) * d..(t * n_head + h + 1) * d].copy_from_slice(row);
            }
        }
        out
    }
}
