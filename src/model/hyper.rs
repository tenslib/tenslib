//! # qwen4exp: hyper-connections, QSA and PLE
//!
//! Qwen3.8-Flash-Next (architecture `qwen4exp`) is qwen35moe's blocks with three additions, which
//! this file runs on the CPU:
//!
//! ```text
//!   x -> token embedding, copied into `streams` residual streams R [n, streams, n_embd]
//!   per block:   PLE (one block): R += gated n-gram embeddings + convolution
//!                h, inject = mixer(R)        norms of each stream, a low-rank gate, the mean
//!                a = linear attention | gated attention (QSA: the indexer keeps the best blocks)
//!                R += a * 2 * sigmoid(inject) for every stream
//!                h, inject = mixer(R);  f = routed experts + gated shared expert;  R += f * 2 * sigmoid(inject)
//!   logits = output(mixer(R))       the last mixer is the output norm
//! ```
//!
//! The blocks' own mixers are qwen35's (`Model::linear_attention` with a sigmoid output gate, and gated attention), their
//! feed-forward qwen35moe's (`Model::experts_ffn`); the weights of the additions are [`HyperWeights`].
//!
//! Everything is computed in float32. Where each part is done:
//!
//! - The MTP block (the last `nextn_predict_layers` blocks) is not run by the model: it drafts as a model of its own
//!   (`mtp.rs`), which gives this pass its input as rows of all the streams and reads the streams after the last block.
//! - The state between passes is the cache's ([`KvCache`]): K and V, the indexers' raw keys, PLE's tokens and
//!   convolution history; none of it can be cut back, so a cache that is asked for fewer tokens empties itself.
//! - The hyper-connection mixers: [`Model::hc_mix`] and [`Model::hc_combine`].
//! - The linear-attention block is qwen35's with a sigmoid output gate (`LinearAttention::sigmoid_gate`).
//! - QSA's selection: [`Model::qsa_keep`] and [`Model::attend_rows`]; ties between blocks of equal score go to the
//!   lower block.
//! - PLE: [`Model::ple_block`] and [`Model::ple_rows`].
//! - Gated attention: [`Model::hyper_attention`]; a block without a compress ratio attends densely.
//! - The feed-forward: [`Model::experts_ffn`], qwen35moe's.
//! - The n-gram hash's end token is the file's `ple.eos_token_id`.
//!
//! The GPU does not run this architecture: its products are the CPU's and every other step is here.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::graph

use super::*;
use crate::model::kv_cache::{HyperState, KvCache};
use half::slice::HalfFloatSliceExt;

/// The most GPU memory QSA's attention gathers chosen keys and values into at a time (`Model::qsa_attention_gpu`): a
/// call's tokens are taken in parts that fit.
pub(crate) const QSA_GATHER_BYTES: usize = 64 << 20;

/// One hyper-connection mixer (`build_hc_mix`): the streams' norm weights, the low-rank gate (down then up) and, in a
/// block's mixers, the inject projection that says how much of the block's output each stream takes.
#[derive(Debug, Clone)]
pub(super) struct HcMix {
    /// `hc_*_norm`: `streams * n_embd` values, stream `s`'s at `s * n_embd`.
    pub(super) norm: Vec<f32>,
    /// `hc_*_down_inject`: `low_rank + streams` rows, the down projection and the inject one merged.
    pub(super) down_inject: Option<Linear>,
    /// `hc_*_down`: `low_rank` rows, when the file holds the two apart.
    pub(super) down: Option<Linear>,
    /// `hc_*_inject`: `streams` rows, with `down`.
    pub(super) inject: Option<Linear>,
    /// `hc_*_up`: `streams * n_embd` rows from the `low_rank` values.
    pub(super) up: Linear,
}

/// QSA's indexer projections of a full-attention block.
#[derive(Debug, Clone)]
pub(super) struct Indexer {
    /// `indexer.q_proj`: `heads * d` rows.
    pub(super) q_proj: Linear,
    /// `indexer.k_proj`: `d` rows, the raw key.
    pub(super) k_proj: Linear,
    /// `indexer.q_norm`, `indexer.k_norm`: `d` values each.
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
}

/// The tensors of the block that adds PLE.
#[derive(Debug, Clone)]
pub(super) struct PleBlock {
    /// `ple_key`: `heads * d` values to `streams * n_embd`.
    pub(super) key: Linear,
    /// `ple_value`: `heads * d` values to `n_embd`.
    pub(super) value: Linear,
    /// `ple_norm_key`, `ple_norm_query`, `ple_norm_conv`: `streams * n_embd` values each.
    pub(super) norm_key: Vec<f32>,
    pub(super) norm_query: Vec<f32>,
    pub(super) norm_conv: Vec<f32>,
    /// `ple_conv1d`: `streams * n_embd` kernels of `kernel` taps, row-major.
    pub(super) conv: Vec<f32>,
}

/// One block's additions.
#[derive(Debug, Clone)]
pub(super) struct HyperBlock {
    /// The mixer before the token mixer and before the feed-forward.
    pub(super) attn: HcMix,
    pub(super) ffn: HcMix,
    /// QSA's indexer, in a full-attention block with a compress ratio.
    pub(super) indexer: Option<Indexer>,
    /// PLE, in the one block that has it.
    pub(super) ple: Option<PleBlock>,
}

/// Everything qwen4exp has beside qwen35moe's tensors.
#[derive(Debug, Clone)]
pub(super) struct HyperWeights {
    pub(super) blocks: Vec<HyperBlock>,
    /// `output_hc_*`: the last mixer, the output norm.
    pub(super) head: HcMix,
    /// `per_layer_token_embd`: the n-gram table, `ple.d` values a row.
    pub(super) ple_table: Option<Matrix>,
}

impl HcMix {
    fn matrices_mut(&mut self) -> impl Iterator<Item = &mut Matrix> {
        [self.down_inject.as_mut(), self.down.as_mut(), self.inject.as_mut(), Some(&mut self.up)]
            .into_iter()
            .flatten()
            .map(|l| &mut l.w)
    }
}

impl HyperWeights {
    /// Every matrix of a product (`Model::matrices_split_mut`): the mixers', the indexers' and PLE's projections. The
    /// n-gram table is read a row at a time, not multiplied.
    pub(super) fn matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut all: Vec<&mut Matrix> = Vec::new();
        for b in &mut self.blocks {
            all.extend(b.attn.matrices_mut());
            all.extend(b.ffn.matrices_mut());
            if let Some(ix) = &mut b.indexer {
                all.extend([&mut ix.q_proj.w, &mut ix.k_proj.w]);
            }
            if let Some(ple) = &mut b.ple {
                all.extend([&mut ple.key.w, &mut ple.value.w]);
            }
        }
        all.extend(self.head.matrices_mut());
        all
    }
}

impl Model {
    /// The streams' RMS norm (`stream_norm`): each stream of each token normalised by its own values and multiplied by its
    /// own `n_embd` weights. `r` holds `n * streams * n_embd` values.
    fn stream_norm(&self, r: &[f32], weights: &[f32]) -> Vec<f32> {
        let (hc, d) = (self.hyper_streams(), self.config.n_embd);
        let mut out = r.to_vec();
        // Each row on its own (spread over the threads; each row's values as on one).
        kernels::pool::global().for_each_chunk_mut(&mut out, d, |i, row| {
            let s = i % hc;
            kernels::rms_norm(row, d, self.config.eps, &weights[s * d..(s + 1) * d]);
        });
        out
    }

    pub(super) fn hyper_streams(&self) -> usize {
        self.config.hyper.as_ref().map_or(1, |h| h.streams)
    }

    /// `hc_mix`: the block's input `[n, n_embd]` from the streams, and the inject logits `[n, streams]` (none for the
    /// output mixer).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_hc_mix
    fn hc_mix(&self, mix: &HcMix, r: &[f32], n: usize) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let hyper = self.config.hyper.as_ref().expect("a qwen4exp model");
        let (hc, d, lr) = (hyper.streams, self.config.n_embd, hyper.low_rank);
        let inv = 1.0 / hc as f32;
        let xn = self.stream_norm(r, &mix.norm);
        let (mut lo, inject) = if let Some(di) = &mix.down_inject {
            let y = di.apply(&xn, n)?;
            let (mut lo, mut inj) = (Vec::with_capacity(n * lr), Vec::with_capacity(n * hc));
            for row in y.chunks_exact(lr + hc) {
                lo.extend(row[..lr].iter().map(|v| v * inv));
                inj.extend(row[lr..].iter().map(|v| v * inv));
            }
            (lo, Some(inj))
        } else {
            let down = mix.down.as_ref().expect("a mixer has a down projection");
            let mut lo = down.apply(&xn, n)?;
            lo.iter_mut().for_each(|v| *v *= inv);
            let inject = match &mix.inject {
                Some(inject) => {
                    let mut inj = inject.apply(&xn, n)?;
                    inj.iter_mut().for_each(|v| *v *= inv);
                    Some(inj)
                }
                None => None,
            };
            (lo, inject)
        };
        kernels::silu(&mut lo);
        let gate = mix.up.apply(&lo, n)?;
        // g = xn * sigmoid(gate), then the mean over the streams, summed in order.
        // A token at a time, spread over the threads.
        let mut mixed = vec![0.0f32; n * d];
        kernels::pool::global().for_each_chunk_mut(&mut mixed, d, |t, out| {
            for s in 0..hc {
                let base = (t * hc + s) * d;
                for i in 0..d {
                    let g = xn[base + i] * kernels::math::sigmoid(gate[base + i]);
                    out[i] = if s == 0 { g } else { out[i] + g };
                }
            }
            out.iter_mut().for_each(|v| *v *= inv);
        });
        Ok((mixed, inject))
    }

    /// `hc_combine`: every stream adds the block's output, scaled by `2 * sigmoid` of its own inject value.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_hc_combine
    fn hc_combine(&self, r: &mut [f32], out: &[f32], inject: &[f32], n: usize) {
        let (hc, d) = (self.hyper_streams(), self.config.n_embd);
        // A token's streams at a time, spread over the threads.
        kernels::pool::global().for_each_chunk_mut(&mut r[..n * hc * d], hc * d, |t, streams| {
            for s in 0..hc {
                let scale = 2.0 * kernels::math::sigmoid(inject[t * hc + s]);
                let row = &mut streams[s * d..(s + 1) * d];
                for (v, o) in row.iter_mut().zip(&out[t * d..(t + 1) * d]) {
                    *v += o * scale;
                }
            }
        });
    }

    /// The rows of the n-gram table each token reads, one for each hash head (`ple_rows`).
    ///
    /// A token's context is itself and its `ple.ngram_size - 1` predecessors, nearest first. A missing predecessor
    /// (before the start of the sequence) or one that is `ple.eos_token_id` cuts the context there: it and everything
    /// further back read as the end token. A picture's places are its image token (`ple.image_token_id`). The token's own being the end token cuts nothing. For each n-gram length n
    /// from 2 up, the first n tokens of the context, each multiplied by its multiplier, are joined by xor in wrapping
    /// unsigned 64-bit arithmetic; each of that length's `heads_per_ngram` hash heads (length 2 first) reads row `mixed
    /// mod vocab[h] + offset[h]`.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llm_graph_input_qwen4exp_ple::set_input
    pub(super) fn ple_rows(ple: &config::PleConfig, sequence: &[u32], first: usize) -> Vec<u32> {
        let mut rows = Vec::with_capacity((sequence.len() - first) * ple.heads());
        for r in first..sequence.len() {
            let mut ctx = vec![u64::from(sequence[r])];
            let mut cut = false;
            for s in 1..ple.ngram {
                let t = r.checked_sub(s).map(|i| sequence[i]);
                cut = cut || t.is_none_or(|t| t == ple.eos);
                ctx.push(u64::from(if cut { ple.eos } else { t.unwrap_or(ple.eos) }));
            }
            for ng in 2..=ple.ngram {
                let mut mixed = ctx[0].wrapping_mul(ple.multipliers[0]);
                for j in 1..ng {
                    mixed ^= ctx[j].wrapping_mul(ple.multipliers[j]);
                }
                for g in 0..ple.per_gram {
                    let h = (ng - 2) * ple.per_gram + g;
                    rows.push((mixed % ple.vocab[h] + ple.offsets[h]) as u32);
                }
            }
        }
        rows
    }

    /// PLE (`ple_block`): the streams plus the gated n-gram embedding and its dilated causal convolution.
    ///
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_ple
    pub(super) fn ple_block(
        &self,
        hw: &HyperWeights,
        ple: &PleBlock,
        r: &mut [f32],
        tokens: &[u32],
        state: &mut HyperState,
    ) -> Result<()> {
        let hyper = self.config.hyper.as_ref().expect("a qwen4exp model");
        let cfg = hyper.ple.as_ref().expect("the PLE block has its configuration");
        let (hc, d, n) = (hyper.streams, self.config.n_embd, tokens.len());
        let table = hw.ple_table.as_ref().expect("PLE has its table");
        let first = state.tokens.len();
        state.tokens.extend_from_slice(tokens);
        let ids = Self::ple_rows(cfg, &state.tokens, first);
        // heads slowest: a token's rows one after the other.
        let emb = kernels::rows(table, &ids)?;
        let key = self.stream_norm(&ple.key.apply(&emb, n)?, &ple.norm_key);
        let value = ple.value.apply(&emb, n)?;
        let query = self.stream_norm(r, &ple.norm_query);
        let scale = 1.0 / (d as f32).sqrt();
        let mut gated = vec![0.0f32; n * hc * d];
        for t in 0..n {
            for s in 0..hc {
                let at = (t * hc + s) * d;
                let dot = kernels::dot::dot(&key[at..at + d], &query[at..at + d]) * scale;
                let sign = if dot > 0.0 {
                    1.0f32
                } else if dot < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = kernels::math::sigmoid(sign * dot.abs().max(1e-6).sqrt());
                for i in 0..d {
                    gated[at + i] = value[t * d + i] * gate;
                }
            }
        }
        let x = self.stream_norm(&gated, &ple.norm_conv);
        // The depthwise causal convolution, dilated by `ngram`: tap k reads (kernel - 1 - k) * ngram tokens back.
        let width = hc * d;
        let hist = (cfg.kernel - 1) * cfg.ngram;
        (state.history_rows, state.history_width) = (hist, width);
        if state.history.is_empty() {
            state.history = vec![0.0; hist * width];
        }
        // The history holds at least the `hist` rows before this call's first token (and any spare rows before them).
        let before = state.history.len() / width;
        let mut full = std::mem::take(&mut state.history);
        full.extend_from_slice(&x);
        for t in 0..n {
            for ch in 0..width {
                let mut sum = 0.0f32;
                for k in 0..cfg.kernel {
                    let row = before + t - (cfg.kernel - 1 - k) * cfg.ngram;
                    sum = if k == 0 {
                        full[row * width + ch] * ple.conv[ch * cfg.kernel + k]
                    } else {
                        sum + full[row * width + ch] * ple.conv[ch * cfg.kernel + k]
                    };
                }
                let conv = sum;
                let silu = conv / (1.0 + kernels::math::exp(-conv));
                r[t * width + ch] += gated[t * width + ch] + silu;
            }
        }
        // The last `hist` rows are what the next call needs; more are kept for going back (`HyperState::rows_to_keep`).
        let kept = state.rows_to_keep(first + n).min(full.len() / width);
        state.history = full[full.len() - kept * width..].to_vec();
        Ok(())
    }

    /// The pooled keys of every complete block of layer `il`'s raw keys (`Model::qsa_keep`), those from block `trusted` on made
    /// again.
    pub(super) fn pool_index_keys(&self, indexer: &Indexer, il: usize, trusted: usize, state: &mut HyperState) {
        let c = &self.config;
        let hyper = c.hyper.as_ref().expect("a qwen4exp model");
        let (kp, idx_d) = (hyper.compress[il], hyper.indexer_d);
        let keys = &state.indexer_keys[il];
        let blocks = keys.len() / idx_d / kp;
        // Each complete block's pooled key, made once: those kept from earlier calls are the blocks complete before a
        // call's tokens (any after them were another sequence's, cut back), and the rest are made now.
        let inv = 1.0 / kp as f32;
        let pooled = &mut state.indexer_pooled[il];
        let kept = (pooled.len() / idx_d).min(trusted);
        pooled.truncate(kept * idx_d);
        for b in kept..blocks {
            let mut m = keys[b * kp * idx_d..(b * kp + 1) * idx_d].to_vec();
            for i in 1..kp {
                for (acc, v) in m.iter_mut().zip(&keys[(b * kp + i) * idx_d..(b * kp + i + 1) * idx_d]) {
                    *acc += v;
                }
            }
            m.iter_mut().for_each(|v| *v *= inv);
            kernels::rms_norm(&mut m, idx_d, c.eps, &indexer.k_norm);
            // Its first token's place, row and column included where that is a picture's.
            // UPSTREAM llama.cpp b3c4781 src/llama-memory-hybrid-idx.cpp llama_memory_hybrid_idx_context::set_input_kpool
            let [t, row, col, _] = state.places[b * kp];
            let place = [[t, row, col, t]];
            let table = kernels::rope_table_multi(&place, c.n_rot, c.rope_sections, &self.rope, c.rope_interleaved());
            kernels::rope_apply(&mut m, &table, 1, idx_d, c.n_rot, true);
            m.iter_mut().for_each(|v| *v = f32::from(half::f16::from_f32(*v)));
            pooled.extend_from_slice(&m);
        }
    }

    /// QSA's selection (`qsa_keep`): for each token of the batch, the cache rows its attention reads.
    ///
    /// The tokens of a sequence form blocks of `k` consecutive
    /// tokens (only complete blocks count); a block's pooled key is the mean of its `k` raw keys (the indexer cache
    /// holds them rounded to F16), RMS-normalised with `indexer.k_norm`, then rotated at its first token's place;
    /// the query heads are RMS-normalised with `indexer.q_norm` and rotated at the token's position; the token at rank
    /// `r` sees the `(r + 1) / k` blocks that end at or before it, each scoring the sum over the query heads of
    /// `max(q . pooled, 0)` divided by `sqrt(key_length)`, keeps the `top_k / k` best (all while there are no more) and
    /// its tail, the `(r + 1) mod k` tokens of the unfinished block ending at itself.
    ///
    /// Where the kept set depends on a tie, or a near-tie within rounding, two correct implementations attend to
    /// different tokens, as with routing near-ties; ties here go to the lower block.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_qsa_sel
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qsa_keep(
        &self,
        indexer: &Indexer,
        h: &[f32],
        il: usize,
        n: usize,
        rope4: &[[usize; 4]],
        state: &mut HyperState,
    ) -> Result<Vec<Vec<usize>>> {
        let c = &self.config;
        let hyper = c.hyper.as_ref().expect("a qwen4exp model");
        let (kp, idx_d, heads) = (hyper.compress[il], hyper.indexer_d, hyper.indexer_heads);
        // The raw keys, before any norm, rounded to F16 as the cache holds them.
        let mut raw = indexer.k_proj.apply(h, n)?;
        raw.iter_mut().for_each(|v| *v = f32::from(half::f16::from_f32(*v)));
        state.indexer_keys[il].extend_from_slice(&raw);
        let total = state.indexer_keys[il].len() / idx_d;
        self.pool_index_keys(indexer, il, (total - n) / kp, state);
        let pooled = &*state.indexer_pooled[il];
        let mut q = indexer.q_proj.apply(h, n)?;
        kernels::rms_norm(&mut q, idx_d, c.eps, &indexer.q_norm);
        let table = kernels::rope_table_multi(rope4, c.n_rot, c.rope_sections, &self.rope, c.rope_interleaved());
        kernels::rope_apply(&mut q, &table, heads, idx_d, c.n_rot, true);
        let (n_top, first, scale) = (hyper.indexer_top_k / kp, total - n, 1.0 / (idx_d as f32).sqrt());
        // Each token's choice on its own, spread over the threads.
        let mut keep: Vec<Vec<usize>> = vec![Vec::new(); n];
        kernels::pool::global().for_each_chunk_mut(&mut keep, 1, |t, slot| {
            let r = first + t;
            let visible = (r + 1) / kp;
            let scores: Vec<f32> = (0..visible)
                .map(|b| {
                    (0..heads)
                        .map(|hh| {
                            let key = &pooled[b * idx_d..(b + 1) * idx_d];
                            kernels::dot::dot(&q[(t * heads + hh) * idx_d..(t * heads + hh + 1) * idx_d], key).max(0.0)
                                * scale
                        })
                        .fold(0.0f32, |acc, v| acc + v)
                })
                .collect();
            let mut order: Vec<usize> = (0..visible).collect();
            // Best first; equal scores keep the lower block first.
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            let mut rows: Vec<usize> =
                order.iter().take(n_top).flat_map(|&b| (0..kp).map(move |i| b * kp + i)).collect();
            rows.extend((0..(r + 1) % kp).map(|k| r - k));
            rows.sort_unstable();
            slot[0] = rows;
        });
        Ok(keep)
    }

    /// Attention over the rows `keep` names for each query (`attend_rows`): ordinary softmax attention, the softmax over
    /// the kept rows only, with `Model::attention`'s arithmetic (the same scores, softmax and weighted sum), so that a
    /// query keeping every row it sees gets ordinary causal attention's bits.
    pub(super) fn attend_rows(
        &self,
        q: &[f32],
        (keys, values): (&[half::f16], &[half::f16]),
        il: usize,
        keep: &[Vec<usize>],
        scale: f32,
    ) -> Vec<f32> {
        let shape = self.config.layers[il];
        let (n_head, n_head_kv, d) = (shape.n_head, shape.n_head_kv, shape.d);
        let group = n_head / n_head_kv;
        let kvw = n_head_kv * d;
        let dot = kernels::dot::implementation();
        let mut out = vec![0.0f32; keep.len() * n_head * d];
        // The keys in F32, unpacked once for every token and head that reads them: a row of the table for each row a lone
        // token keeps, or for each row of the cache. DECISION: unpacked for each head by itself, one value after another,
        // they were most of a token's time past 2,048 tokens (NemoChonk Nano: 16 heads read the same keys). None where the
        // table would be large: the keys are then unpacked as they are read.
        const TABLE_VALUES: usize = 16 << 20;
        let alone = keep.len() == 1;
        let rows = if alone { keep[0].len() } else { keep.iter().flatten().max().map_or(0, |&j| j + 1) };
        let mut table = vec![0.0f32; if rows * kvw <= TABLE_VALUES { rows * kvw } else { 0 }];
        kernels::pool::global().for_each_chunk_mut(&mut table, kvw, |i, row| {
            let j = if alone { keep[0][i] } else { i };
            keys[j * kvw..(j + 1) * kvw].convert_to_f32_slice(row);
        });
        let table = &table;
        // Each (token, head) on its own, spread over the threads.
        kernels::pool::global().for_each_chunk_mut(&mut out, d, |i, o| {
            let (t, h) = (i / n_head, i % n_head);
            let rows = &keep[t];
            {
                let qh = &q[(t * n_head + h) * d..(t * n_head + h + 1) * d];
                let kv_head = h / group;
                let mut scores: Vec<f32> = rows
                    .iter()
                    .enumerate()
                    .map(|(at, &j)| {
                        if table.is_empty() {
                            let mut k = vec![0.0f32; d];
                            keys[j * kvw + kv_head * d..j * kvw + (kv_head + 1) * d].convert_to_f32_slice(&mut k);
                            return scale * dot(qh, &k);
                        }
                        let row = if alone { at } else { j };
                        scale * dot(qh, &table[row * kvw + kv_head * d..row * kvw + (kv_head + 1) * d])
                    })
                    .collect();
                kernels::softmax(&mut scores);
                // The weighted sum as `Model::attention`'s (`weighted_sum_halves`: each key's terms in the running
                // sum of its index in the cache), so that keeping every row is ordinary attention, bit for bit.
                let value = |j: usize| &values[j * kvw + kv_head * d..j * kvw + (kv_head + 1) * d];
                let terms = rows.iter().zip(&scores).map(|(&j, &w)| (j, w, value(j)));
                kernels::dot::weighted_sum_halves(o, terms, &mut Vec::new());
            }
        });
        out
    }

    /// A full-attention block (gated attention): qwen35's, over the block's mixed input `h`, with QSA's selection when
    /// the block has a compress ratio.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::graph::build_layer_attn
    #[allow(clippy::too_many_arguments)]
    fn hyper_attention(
        &self,
        mixer: &Mixer,
        indexer: Option<&Indexer>,
        h: &[f32],
        n: usize,
        il: usize,
        pos: &[usize],
        rope4: &[[usize; 4]],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        let Mixer::Attention { qkv, q_norm, k_norm, attn_out, .. } = mixer else {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("block {il} of a qwen4exp model is neither linear attention nor gated attention"),
            });
        };
        let c = &self.config;
        let shape = c.layers[il];
        let (qw, kvw, d) = (shape.q_width(), shape.kv_width(), shape.d);
        let keep = match indexer {
            Some(indexer) => Some(self.qsa_keep(indexer, h, il, n, rope4, cache.hyper_mut())?),
            None => None,
        };
        let (mut q, mut k, v) = match qkv {
            Qkv::Separate { q, k: Some(k), v: Some(v) } => {
                let [q, k, v] = apply_group(h, n, [q, k, v])?;
                (q, k, v)
            }
            Qkv::Fused(fused) => {
                let y = fused.apply(h, n)?;
                let width = 2 * qw + 2 * kvw;
                let part = |from: usize, len: usize| -> Vec<f32> {
                    y.chunks_exact(width).flat_map(|r| r[from..from + len].iter().copied()).collect()
                };
                (part(0, 2 * qw), part(2 * qw, kvw), part(2 * qw + kvw, kvw))
            }
            Qkv::Separate { .. } => {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a qwen4exp attention block without K or V".into(),
                });
            }
        };
        // Each head's rows are its d query values, then its d gate values.
        let (mut query, mut gate) = (Vec::with_capacity(n * qw), Vec::with_capacity(n * qw));
        for head in q.chunks_exact(2 * d) {
            query.extend_from_slice(&head[..d]);
            gate.extend_from_slice(&head[d..]);
        }
        q = query;
        if let Some(qn) = q_norm {
            kernels::rms_norm(&mut q, d, c.eps, qn);
        }
        if let Some(kn) = k_norm {
            kernels::rms_norm(&mut k, d, c.eps, kn);
        }
        let table = kernels::rope_table_multi(rope4, c.n_rot, c.rope_sections, &self.rope, c.rope_interleaved());
        kernels::rope_apply(&mut q, &table, shape.n_head, d, shape.n_rot, true);
        kernels::rope_apply(&mut k, &table, shape.n_head_kv, d, shape.n_rot, true);
        cache.append(il, &k, &v);
        let (_, kq_scale) = self.attention_scales();
        let mut a = match &keep {
            Some(keep) => {
                let (keys, values, _) = cache.layer(il);
                self.attend_rows(&q, (keys, values), il, keep, kq_scale)
            }
            None => self.attention(&q, pos, cache, il, shape, kq_scale, None, None, None),
        };
        a.iter_mut().zip(&gate).for_each(|(v, g)| *v *= kernels::math::sigmoid(*g));
        attn_out.apply(&a, n)
    }

    #[allow(clippy::too_many_arguments)]
    /// The pass over `x`, the tokens' embeddings (or with `placed`, rows of all `streams` streams, an MTP head's input),
    /// with hyper-connections: the logits (or with `hidden`, the output mixer's rows) of the last `keep` tokens, and the
    /// streams after the last block (`streams * n_embd` values, before the output mixer) of the last `extra_hidden`,
    /// which an MTP head reads.
    pub(super) fn forward_hyper(
        &self,
        hw: &HyperWeights,
        x: &[f32],
        (tokens, placed): (&[u32], bool),
        pos: &[usize],
        rope4: &[[usize; 4]],
        cache: &mut KvCache,
        (keep, hidden, extra_hidden): (usize, bool, usize),
    ) -> Result<(Vec<Logits>, Vec<Logits>)> {
        let c = &self.config;
        let (hc, d, n) = (self.hyper_streams(), c.n_embd, tokens.len());
        // hc identical streams, or the streams as given.
        let mut r = Vec::with_capacity(n * hc * d);
        if placed {
            r.extend_from_slice(&x[..n * hc * d]);
        } else {
            for row in x.chunks_exact(d) {
                for _ in 0..hc {
                    r.extend_from_slice(row);
                }
            }
        }
        for (il, block) in self.blocks.iter().enumerate() {
            let hb = &hw.blocks[il];
            if let Some(ple) = &hb.ple {
                self.ple_block(hw, ple, &mut r, tokens, cache.hyper_mut())?;
            }
            let (h, inject) = self.hc_mix(&hb.attn, &r, n)?;
            let a = match &block.mixer {
                Mixer::Linear(la) => self.linear_attention(la, &h, n, il, cache)?,
                mixer => self.hyper_attention(mixer, hb.indexer.as_ref(), &h, n, il, pos, rope4, cache)?,
            };
            self.hc_combine(&mut r, &a, &inject.expect("a block's mixer has an inject projection"), n);
            let (h, inject) = self.hc_mix(&hb.ffn, &r, n)?;
            let f = self.experts_ffn(&block.ffn, &h, n)?;
            self.hc_combine(&mut r, &f, &inject.expect("a block's mixer has an inject projection"), n);
        }
        let extra: Vec<Logits> =
            r[(n - extra_hidden) * hc * d..].chunks_exact(hc * d).map(|row| Logits::from_vec(row.to_vec())).collect();
        // The last mixer is the output norm; only the last `keep` tokens' rows are needed.
        let last = &r[(n - keep) * hc * d..];
        let (h, _) = self.hc_mix(&hw.head, last, keep)?;
        if hidden {
            return Ok((h.chunks_exact(d).map(|row| Logits::from_vec(row.to_vec())).collect(), extra));
        }
        let logits = self.output.apply(&h, keep)?;
        Ok((logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect(), extra))
    }
}
