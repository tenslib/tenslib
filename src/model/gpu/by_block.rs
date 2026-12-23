//! A prompt read block by block: every part of it through a block before any goes on to the next, for a model whose
//! weights do not all fit on the GPU.
//!
//! A prompt is run in calls of up to 1024 tokens, whose working memory is planned for. Each call copies in every
//! weight that stayed in CPU memory, so a long prompt crossed the link with the same bytes once a call: on
//! gemma-4-26B with 7 GiB of the GPU free, a prompt of 4,000 tokens copied 4 GiB of experts six times, about four
//! fifths of its time. Here the calls become the parts of one pass, and a block's copies serve all of them
//! ([`Streaming::copy`]): the bytes cross the link once.
//!
//! What it takes is each part's x between blocks (`4 * n_embd` bytes a token), and the room for a block's copies while
//! its parts use them. That room is what is free on the GPU when the prompt begins ([`Model::forward_by_block`]);
//! nothing is left for it when the model is placed, so generation is what it was. Where there is too little, the prompt
//! is read in calls as before.
//!
//! Each part's steps are those of its own call, on the same values in the same order (a part's keys and values are in
//! the cache before the next part of the block reads them, a recurrent state goes from part to part within a block), so
//! the results are the same in both modes.

use super::*;
use crate::model::Logits;
use crate::model::kv_cache::Checkpoint;
use std::sync::atomic::AtomicBool;

/// What the parts' x may take together: a longer prompt is read in several passes, each copying once.
/// Past a few parts there is little left to save (with p parts the copies are 1/p of what they were).
const STATE_BYTES: usize = 64 << 20;

/// GPU memory left free beside what a pass is known to need.
const SPARE_BYTES: u64 = 32 << 20;

/// How much less than planned may be kept in the end, when a pass is weighed against calls ([`Fitting::copied`]): the
/// pools' buffers of sizes no longer used take room that no plan counts. DECISION: gemma-4-26B Q4_K_M with 7 GiB free,
/// its experts partly in stores, planned to keep 141 of 576 MiB and filled the GPU to the last 2 MiB: with buffers freed
/// and made again all the time it read 3,490 tokens at 250 tokens/s, against 411 in calls.
const UNSURE_BYTES: u64 = 64 << 20;

/// The most a pass may copy, as a share of what the same tokens copy in calls; with less to save the prompt is read in
/// calls, whose copies are all queued ahead of their use. DECISION: measured on gemma-4-26B and Qwen3.5-35B-A3B with
/// little of the GPU free: at 0.70 to 0.83 a pass was 1.1 to 1.4 times as fast as calls, at 0.88 to 0.98 slower (0.83 to
/// 0.96). Keeping half of the copies, the rule before, let ten parts of 350 tokens copy as much as five calls did.
const COPIED_AT_MOST: f64 = 0.85;

/// The fewest tokens of a part where the parts are made smaller for want of memory.
const SHORTEST_PART: usize = 192;

/// What [`Model::forward_by_block`] came to.
pub(crate) enum ReadByBlock {
    /// The first so many tokens are read; the logits after the last of them, and the checkpoint asked for.
    Read(Logits, usize, Option<Checkpoint>),
    /// Stopped before the end; the cache went back to a point at or before the start (its length says which).
    Stopped,
    /// The pass failed; the cache went back likewise.
    Failed(Error),
    /// These tokens are not for it: nothing was done.
    NotHere,
}

/// A cut of a prompt into the parts of one pass ([`Model::parts_that_fit`]).
struct Fitting {
    /// `(first token, tokens)` of each.
    parts: Vec<(usize, usize)>,
    /// The tokens of all of them.
    tokens: usize,
    /// The bytes of a block's copies there is room to keep.
    keep: u64,
    /// What a block's copies come to, as a share of those of the same tokens in calls: what is kept (taken as
    /// [`UNSURE_BYTES`] less than there is room for) is copied once, the rest for every part.
    copied: f64,
}

/// Whether prompts are read block by block where that saves copies: always, unless the environment sets
/// TENSLIB_BY_BLOCK to 0 (to compare; the same results).
fn by_block() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TENSLIB_BY_BLOCK").is_none_or(|v| v != "0"))
}

/// What a block's copies of `missing` bytes come to in a pass of `parts` parts that keeps `keep` of them (copied once;
/// the rest for every part), as a share of what they come to in `calls` calls.
fn copied_share(keep: u64, missing: u64, parts: usize, calls: usize) -> f64 {
    (keep + parts as u64 * (missing - keep)) as f64 / (calls as u64 * missing) as f64
}

impl Model {
    /// Reads the first tokens of a prompt block by block (the module's docs), in the parts of `part` tokens that would
    /// otherwise be calls: as many of them as [`STATE_BYTES`] allows. With `checkpoint_at`, a length the cache reaches
    /// in these tokens, the checkpoint there is made on the way (`KvCache::checkpoint_within`). `stop` ends it between
    /// blocks. A pass that does not finish leaves the cache at its start, or at `back_to` or empty where some blocks
    /// had already moved on (`KvCache::back_from_by_block`).
    pub(crate) fn forward_by_block(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        part: usize,
        checkpoint_at: Option<usize>,
        back_to: Option<&Checkpoint>,
        stop: &AtomicBool,
    ) -> ReadByBlock {
        let c = &self.config;
        let Some(g) = self.gpu_forward.as_deref() else { return ReadByBlock::NotHere };
        let start = cache.len();
        let room = cache.capacity().saturating_sub(start);
        let fits = tokens.len() <= room && tokens.iter().all(|&t| (t as usize) < c.n_vocab);
        if part == 0
            || tokens.len() <= part
            || !fits
            || !by_block()
            || !cache.is_on_gpu()
            || cache.feature_taps().is_some()
            || !self.reads_by_block()
        {
            return ReadByBlock::NotHere;
        }
        let Some(streaming) = &g.streaming else { return ReadByBlock::NotHere };
        let missing = self.most_copied_of_a_block(g);
        if missing == 0 {
            return ReadByBlock::NotHere;
        }
        // Measured before the parts are cut, not when the pass begins: a part of fewer tokens than it says is computed
        // by the CPU.
        if let Err(error) = streaming.refine(self.precision) {
            return ReadByBlock::Failed(error);
        }
        let gpu = &g.gpu;
        // What is free as it is, first: the memory the session holds against other programs
        // (`Gpu::hold_working_memory`) is let go only where the room is not there without it, with what the pools keep.
        let free = || gpu.info().free_bytes.unwrap_or(0);
        let mut chosen = self.parts_that_fit(streaming, cache, tokens.len(), part, missing, free());
        if chosen.as_ref().is_none_or(|c| c.keep < missing || c.parts.len() > 1 && c.parts[0].1 < part) {
            gpu.give_up_held();
            gpu.trim_pools();
            chosen = self.parts_that_fit(streaming, cache, tokens.len(), part, missing, free());
        }
        let Some(Fitting { parts, tokens: n, keep, .. }) = chosen.filter(|c| c.copied <= COPIED_AT_MOST) else {
            log::debug!("the prompt is read in calls: there is too little room to keep a block's copies");
            return ReadByBlock::NotHere;
        };
        let next = cache.rope_next();
        let rope4: Vec<[usize; 4]> = (next..next + n).map(|p| [p, p, p, 0]).collect();
        cache.push_positions(&(start..start + n).collect::<Vec<_>>());
        let checkpoint_at = checkpoint_at.filter(|&at| at > start && at < start + n);
        let Some(moves) = cache.window_moves(start, &parts, checkpoint_at) else {
            cache.truncate(start);
            return ReadByBlock::NotHere;
        };
        let inside = checkpoint_at.is_some_and(|at| cache.checkpoint_within(at));
        let touched = cache.has_recurrent_state() || moves.iter().any(|m| m.1 > 0);
        let base = moves.last().map_or(0, |m| m.2);
        let plan = ByBlock { parts, moves, keep, stop };
        if self.copy_room > 0 {
            gpu.set_staging_budget(self.copy_room + keep);
        }
        let rows = crate::model::Rows::Tokens(&tokens[..n]);
        let result = kernels::pool::wide(|| {
            self.forward_gpu(g, rows, &rope4, start, cache, 1, false, 0, None, Some(&plan)).map(|(rows, _)| rows)
        });
        gpu.set_staging_budget(self.copy_room);
        let failed = match result {
            Ok(mut rows) => match rows.pop() {
                Some(logits) => {
                    cache.set_window_base(base);
                    let checkpoint = if inside { cache.take_checkpoint_within() } else { None };
                    return ReadByBlock::Read(logits, n, checkpoint);
                }
                None => ReadByBlock::Stopped,
            },
            Err(error) => ReadByBlock::Failed(error),
        };
        if inside {
            cache.forget_checkpoint_within();
        }
        cache.back_from_by_block(start, touched, back_to);
        failed
    }

    /// How the first of `tokens` tokens are cut so that `free` bytes of the GPU hold a part's working memory and a
    /// block's copies (`missing` bytes): in parts of `part` tokens, or of a half or a quarter of that where they do
    /// not. With the copies made once, smaller parts cost little. The cut that copies the least; `None` for fewer than
    /// two parts.
    fn parts_that_fit(
        &self,
        streaming: &Streaming,
        cache: &KvCache,
        tokens: usize,
        part: usize,
        missing: u64,
        free: u64,
    ) -> Option<Fitting> {
        let copy_from = streaming.copy_from(self.precision);
        let start = cache.len();
        let mut best: Option<Fitting> = None;
        for size in [part, part.div_ceil(2), part.div_ceil(4)] {
            if size != part && size < copy_from.max(SHORTEST_PART) {
                break;
            }
            let parts = self.parts_of(tokens, size, copy_from);
            if parts.len() < 2 {
                continue;
            }
            let n = parts.iter().map(|p| p.1).sum::<usize>();
            let ffn = self.ffn_tokens_within(size, start + n).unwrap_or(size);
            // An eighth more for the pools' size classes, which round up by a quarter at most.
            let working =
                (self.call_bytes(size, ffn, start + n) as u64).min(crate::session::PROMPT_WORKING_BYTES as u64);
            let needs = working / 8 * 9
                + self.copy_room
                + (4 * n * self.config.n_embd) as u64
                + self.half_cache_bytes(cache, start + n)
                + SPARE_BYTES;
            let keep = free.saturating_sub(needs).min(missing);
            let sure = free.saturating_sub(needs + UNSURE_BYTES).min(missing);
            let copied = copied_share(sure, missing, parts.len(), n.div_ceil(part));
            log::debug!(
                "{n} tokens of a prompt in {} parts of {size}: {} of {} MiB of a block's copies could be kept ({} MiB \
                 of the GPU free, {} MiB needed), {copied:.2} of the copies of calls",
                parts.len(),
                keep >> 20,
                missing >> 20,
                free >> 20,
                needs >> 20
            );
            if best.as_ref().is_none_or(|b| copied < b.copied) {
                best = Some(Fitting { parts, tokens: n, keep, copied });
            }
            if keep == missing {
                break;
            }
        }
        best
    }

    /// The parts, `(first token, tokens)`, of the first of `tokens` tokens that one pass reads, `size` in each: as many
    /// as [`STATE_BYTES`] allows, without a last one too short for its weights to be copied (`copy_from`), which is
    /// left to a call of its own.
    fn parts_of(&self, tokens: usize, size: usize, copy_from: usize) -> Vec<(usize, usize)> {
        let most = (STATE_BYTES / (4 * self.config.n_embd * size.max(1))).max(1);
        let mut parts: Vec<(usize, usize)> =
            (0..tokens).step_by(size.max(1)).take(most).map(|at| (at, size.min(tokens - at))).collect();
        while parts.last().is_some_and(|&(_, n)| n < copy_from) {
            parts.pop();
        }
        parts
    }

    /// Whether this model's pass can be run block by block: the pass of `Model::forward_gpu` itself (some families have
    /// their own), for blocks that take nothing but the token's x from the blocks before them, with weights copied in
    /// for a prompt.
    fn reads_by_block(&self) -> bool {
        self.hyper.is_none()
            && self.inkling.is_none()
            && self.nemotron.is_none()
            && self.per_layer_input.is_none()
            && self.config.last_token_from().is_none()
            && !self.config.reads_only()
    }

    /// The most GPU memory that a prompt's copies for one block take: its streamed matrices, less the experts a store
    /// on the GPU holds; 0 for experts whose biases or scales keep them on the CPU (`Model::experts_on_gpu`).
    fn most_copied_of_a_block(&self, g: &GpuForward) -> u64 {
        let of = |(block, gb): (&crate::model::Block, &GpuBlock)| -> u64 {
            let streamed: u64 = Self::block_matrices(block)
                .iter()
                .filter(|m| m.streamed_to().is_some())
                .map(|m| m.byte_len() as u64)
                .sum();
            match &gb.experts {
                None => streamed,
                Some(x) if x.gate_scales.is_some() || x.up_scales.is_some() || x.gate_bias.is_some() => 0,
                Some(x) => {
                    let held = x.cache.as_ref().map_or(0, |store| {
                        store.lock().unwrap_or_else(|e| e.into_inner()).banks().3.min(self.config.n_expert)
                    });
                    let n_expert = self.config.n_expert.max(1);
                    streamed / n_expert as u64 * (n_expert - held) as u64
                }
            }
        };
        // The pool of copies rounds each up to its size class, by a quarter at most.
        self.blocks.iter().zip(&g.blocks).map(of).max().unwrap_or(0) / 4 * 5
    }

    /// The working memory the attention of a block takes to read a quantised cache of `tokens` tokens as F16.
    fn half_cache_bytes(&self, cache: &KvCache, tokens: usize) -> u64 {
        let Some(kv) = cache.gpu_kv() else { return 0 };
        let widest = self.config.kv_widths().into_iter().max().unwrap_or(0);
        let quantised = usize::from(kv.types.0.is_quantised()) + usize::from(kv.types.1.is_quantised());
        (quantised * 2 * widest * tokens) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Everything kept is copied once for all the calls; nothing kept, once a part. The case that was slower than calls:
    /// more than half kept, and twice as many parts as calls.
    #[test]
    fn a_pass_is_weighed_by_what_it_copies() {
        assert_eq!(copied_share(548, 548, 5, 5), 0.2);
        assert_eq!(copied_share(0, 548, 5, 5), 1.0);
        assert_eq!(copied_share(0, 548, 10, 5), 2.0);
        assert!(copied_share(303, 548, 10, 5) > COPIED_AT_MOST);
        assert!(copied_share(172, 548, 5, 5) < COPIED_AT_MOST);
    }
}
