//! # qwen4exp's additions in the GPU pass
//!
//! qwen4exp (`model::hyper`) is qwen35moe's blocks with several residual streams, a mixer in place of every norm, QSA's
//! sparse attention in some full-attention blocks and PLE in one block. In [`Model::forward_gpu`] the streams are
//! `x_gpu` (`streams * n_embd` values a token) and the blocks run as qwen35moe's do there; this file has the rest, each
//! step giving the bits of the CPU code it replaces:
//!
//! - the mixer ([`Model::hc_mix_gpu`]): the streams' norm (`rms_norm_groups`, exactly the stream norm), the low-rank
//!   gate's two products, the steps between them (`hc_split`) and after them (`hc_gate_mean`); the combine after a
//!   sublayer is `Gpu::hc_combine`;
//! - QSA in the fast mode, for a prompt on a GPU with tensor cores (`Model::qsa_pass`): the indexer's keys, the choice and
//!   the attention over what it chose all on the GPU ([`QsaPass`]);
//! - PLE's block, and QSA's choice elsewhere, run on the CPU (`Model::ple_block`, `Model::qsa_keep`), with the CPU-side state the
//!   cache keeps for them lent to the pass ([`HyperState`]); QSA's attention over the chosen rows on the GPU in the
//!   fast mode (each token's rows gathered from the cache into a run of their own, then the ordinary attention over
//!   the runs), and on the CPU in the exact mode (`Model::attend_rows`, the cache copied down), whose weighted sum
//!   groups keys by their index in the cache.

use super::*;
use crate::kernels::gpu::GpuVec;
use crate::kernels::gpu::pool::PooledBuffer;
use crate::model::hyper::{HcMix, HyperWeights};
use crate::model::kv_cache::HyperState;

/// The mixers' norm weights on the GPU, per block (before the token mixer and before the feed-forward) and the head's.
#[derive(Debug)]
pub(super) struct GpuHyper {
    pub(super) blocks: Vec<[GpuVec; 2]>,
    pub(super) head: GpuVec,
    /// The indexers' norm weights (queries, keys), for a block with QSA.
    pub(super) indexers: Vec<Option<[GpuVec; 2]>>,
    /// PLE's norm weights (key, query, convolution) and its convolution's taps.
    pub(super) ple: Option<[GpuVec; 4]>,
}

/// PLE on the GPU for one forward call ([`Model::ple_on_gpu`]).
#[derive(Debug, Default)]
pub(super) struct PlePass {
    /// The convolution's input of the tokens before the next part: the rows it reads, on the GPU.
    history: Option<PooledBuffer>,
    /// The rows of the call's tokens that the cache's state keeps after it, copied down.
    kept: Vec<f32>,
}

/// The inputs of the layers with an indexer that chose every row in this forward call ([`Model::qsa_attention_gpu`]): their
/// keys are made at its end, from one copy down ([`Model::qsa_later_done`]).
#[derive(Debug)]
pub(super) struct QsaLater {
    /// A row for each of the `n` tokens: the inputs of the layers with an indexer, side by side in their order.
    inputs: Option<PooledBuffer>,
    n: usize,
    /// Whether every token of the call goes through a layer together. A prompt read block by block does not: its later parts
    /// choose among the keys of its earlier ones, which cannot wait for the end.
    whole: bool,
    /// The layers with an indexer, and those of them that have been here.
    slots: Vec<usize>,
    waiting: Vec<usize>,
}

impl QsaLater {
    pub(super) fn new(w: Option<&HyperWeights>, whole: bool) -> Self {
        let slots =
            w.map_or(Vec::new(), |w| (0..w.blocks.len()).filter(|&il| w.blocks[il].indexer.is_some()).collect());
        QsaLater { inputs: None, n: 0, whole, slots, waiting: Vec::new() }
    }

    fn add(&mut self, gpu: &Gpu, h: &crate::kernels::gpu::GpuBuffer, il: usize, n: usize, embd: usize) -> Result<()> {
        let stride = self.slots.len() * embd;
        if self.inputs.is_none() {
            self.inputs = Some(gpu.scratch(n * stride)?);
            self.n = n;
        }
        // Every token of the call goes through every block of this family: the next call needs all their keys.
        assert_eq!(n, self.n, "the tokens of a call in each layer with an indexer");
        let slot = self.slots.iter().position(|&l| l == il).expect("a layer with an indexer");
        let inputs = self.inputs.as_mut().expect("made above").buffer_mut();
        gpu.copy_cols(h, embd, 0, 1, inputs, stride, slot * embd, embd, n, false)?;
        self.waiting.push(il);
        Ok(())
    }
}

/// QSA on the GPU for one forward call ([`Model::qsa_pass`]).
#[derive(Debug)]
pub(super) struct QsaPass {
    /// For each layer of `layers` in turn, the raw keys of the unfinished block before the call (`tail` rows) and of the call's
    /// tokens: copied to the cache's state at the end, once.
    raw: PooledBuffer,
    layers: Vec<usize>,
    tail: usize,
    /// The tokens cached before the call, and the call's.
    start: usize,
    all: usize,
    /// The pooled keys of the layer in progress, F16.
    pooled: Option<(usize, PooledBuffer)>,
}

/// The tokens in a block of QSA's keys, as `flash.cu`'s kernels have them.
const QSA_BLOCK: usize = 4;

/// The fewest tokens of a part that QSA runs on the GPU for: those flash attention takes.
const QSA_FROM: usize = 16;

/// The mixers' products have no bias.
const NO_BIAS: GpuLinear = GpuLinear { bias: None };

impl GpuHyper {
    /// Copies the mixers' norm weights of `w` to `gpu`; None where they do not fit.
    pub(super) fn new(w: &HyperWeights, gpu: &Gpu) -> Result<Option<Self>> {
        let mut blocks = Vec::with_capacity(w.blocks.len());
        for b in &w.blocks {
            let (Some(a), Some(f)) = (vector(gpu, &b.attn.norm)?, vector(gpu, &b.ffn.norm)?) else { return Ok(None) };
            blocks.push([a, f]);
        }
        let Some(head) = vector(gpu, &w.head.norm)? else { return Ok(None) };
        let mut indexers = Vec::with_capacity(w.blocks.len());
        for b in &w.blocks {
            indexers.push(match &b.indexer {
                Some(i) => match (vector(gpu, &i.q_norm)?, vector(gpu, &i.k_norm)?) {
                    (Some(q), Some(k)) => Some([q, k]),
                    _ => return Ok(None),
                },
                None => None,
            });
        }
        let ple = match w.blocks.iter().find_map(|b| b.ple.as_ref()) {
            Some(p) => {
                let made = [&p.norm_key, &p.norm_query, &p.norm_conv, &p.conv].map(|v| vector(gpu, v));
                match made {
                    [Ok(Some(key)), Ok(Some(query)), Ok(Some(conv)), Ok(Some(taps))] => Some([key, query, conv, taps]),
                    _ => return Ok(None),
                }
            }
            None => None,
        };
        Ok(Some(GpuHyper { blocks, head, indexers, ple }))
    }
}

impl Model {
    /// `Model::hc_mix` on the GPU: the block input `h` (`n` rows of `n_embd`) from the streams `r` (from token
    /// `first`), and with `inject` the mixer's inject values (`n` rows of `streams`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn hc_mix_gpu(
        &self,
        gpu: &Gpu,
        mix: &HcMix,
        norm: &GpuVec,
        r: &crate::kernels::gpu::GpuBuffer,
        first: usize,
        n: usize,
        h: &mut crate::kernels::gpu::GpuBuffer,
        inject: Option<&mut crate::kernels::gpu::GpuBuffer>,
    ) -> Result<()> {
        let c = &self.config;
        let hyper = c.hyper.as_ref().expect("a qwen4exp model");
        let (hc, d, lr) = (hyper.streams, c.n_embd, hyper.low_rank);
        let width = hc * d;
        let inv = 1.0 / hc as f32;
        // The streams' norm: each stream of each token with its own weights.
        let mut xn = gpu.scratch(n * width)?;
        gpu.rms_norm_groups(r, first * width, xn.buffer_mut(), 0, norm, n, width, hc, c.eps)?;
        // The low-rank gate's input and the inject values, both times 1 / streams.
        let mut lo = gpu.scratch(n * lr)?;
        let mut split = false;
        match (&mix.down_inject, &mix.down) {
            (Some(di), _) => {
                let mut y = gpu.scratch(n * (lr + hc))?;
                self.linear_on_gpu(gpu, di, &NO_BIAS, xn.buffer(), n, y.buffer_mut(), 0, 0)?;
                if let Some(inject) = inject {
                    gpu.hc_split(y.buffer(), lo.buffer_mut(), inject, n, (lr, hc), inv)?;
                    split = true;
                } else {
                    gpu.copy_cols(y.buffer(), lr + hc, 0, 1, lo.buffer_mut(), lr, 0, lr, n, false)?;
                }
            }
            (None, Some(down)) => {
                self.linear_on_gpu(gpu, down, &NO_BIAS, xn.buffer(), n, lo.buffer_mut(), 0, 0)?;
                if let (Some(inject), Some(lin)) = (inject, &mix.inject) {
                    self.linear_on_gpu(gpu, lin, &NO_BIAS, xn.buffer(), n, inject, 0, 0)?;
                    gpu.scale(inject, 0, n * hc, inv)?;
                }
            }
            (None, None) => {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "a hyper-connection mixer without a down projection".into(),
                });
            }
        }
        if !split {
            gpu.scale(lo.buffer_mut(), 0, n * lr, inv)?;
            gpu.silu_inplace(lo.buffer_mut(), n * lr)?;
        }
        let mut gate = gpu.scratch(n * width)?;
        self.linear_on_gpu(gpu, &mix.up, &NO_BIAS, lo.buffer(), n, gate.buffer_mut(), 0, 0)?;
        // g = xn * sigmoid(gate), then the mean over the streams, summed in order.
        gpu.hc_gate_mean(xn.buffer_mut(), gate.buffer(), h, n, (hc, d), inv)?;
        Ok(())
    }

    /// PLE's block on the CPU (`Model::ple_block`): the streams copied down, changed there, and copied back.
    pub(super) fn ple_gpu(
        &self,
        gpu: &Gpu,
        hw: &HyperWeights,
        ple: &crate::model::hyper::PleBlock,
        r: &mut crate::kernels::gpu::GpuBuffer,
        tokens: &[u32],
        state: &mut HyperState,
    ) -> Result<()> {
        let c = &self.config;
        let width = c.hyper.as_ref().expect("a qwen4exp model").streams * c.n_embd;
        let mut rows = vec![0.0f32; tokens.len() * width];
        gpu.download_f32(r, 0, &mut rows)?;
        self.ple_block(hw, ple, &mut rows, tokens, state)?;
        gpu.upload_f32(&rows, r, 0)?;
        Ok(())
    }

    /// PLE's block on the GPU, for a prompt in the fast mode: the embedding's rows come from the CPU (the table is not on the GPU),
    /// the rest is `Model::ple_block`'s arithmetic there. The part's `tokens` begin at token `first` of the sequence, and the call
    /// ends at `end`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ple_on_gpu(
        &self,
        gpu: &Gpu,
        pass: &mut PlePass,
        (hw, ple, vectors): (&HyperWeights, &crate::model::hyper::PleBlock, &[GpuVec; 4]),
        r: &mut crate::kernels::gpu::GpuBuffer,
        tokens: &[u32],
        end: usize,
        state: &mut HyperState,
    ) -> Result<()> {
        let c = &self.config;
        let hyper = c.hyper.as_ref().expect("a qwen4exp model");
        let cfg = hyper.ple.as_ref().expect("the PLE block has its configuration");
        let (hc, d, n) = (hyper.streams, c.n_embd, tokens.len());
        let (width, hist) = (hc * d, (cfg.kernel - 1) * cfg.ngram);
        let table = hw.ple_table.as_ref().expect("PLE has its table");
        let first = state.tokens.len();
        state.tokens.extend_from_slice(tokens);
        (state.history_rows, state.history_width) = (hist, width);
        let rows = Self::ple_rows(cfg, &state.tokens, first);
        let [norm_key, norm_query, norm_conv, taps] = vectors;
        let mut emb = gpu.scratch(n * cfg.heads() * table.cols())?;
        gpu.decode_rows(table, &rows, emb.buffer_mut(), 0)?;
        let (mut key, mut query) = (gpu.scratch(n * width)?, gpu.scratch(n * width)?);
        let mut value = gpu.scratch(n * d)?;
        self.linear_on_gpu(gpu, &ple.key, &NO_BIAS, emb.buffer(), n, query.buffer_mut(), 0, 0)?;
        gpu.rms_norm_groups(query.buffer(), 0, key.buffer_mut(), 0, norm_key, n, width, hc, c.eps)?;
        self.linear_on_gpu(gpu, &ple.value, &NO_BIAS, emb.buffer(), n, value.buffer_mut(), 0, 0)?;
        gpu.rms_norm_groups(r, 0, query.buffer_mut(), 0, norm_query, n, width, hc, c.eps)?;
        let mut gated = gpu.scratch(n * width)?;
        gpu.ple_gate(key.buffer(), query.buffer(), value.buffer(), gated.buffer_mut(), n, (hc, d))?;
        // The convolution's input: the rows before the part, then the part's gated embedding, normed.
        let mut full = gpu.scratch((hist + n) * width)?;
        match &pass.history {
            Some(before) => gpu.copy_f32(before.buffer(), 0, full.buffer_mut(), 0, hist * width)?,
            None if state.history.is_empty() => {
                gpu.upload_f32(&vec![0.0; hist * width], full.buffer_mut(), 0)?;
            }
            None => {
                let from = state.history.len() - hist * width;
                gpu.upload_f32(&state.history[from..], full.buffer_mut(), 0)?;
            }
        }
        let at = hist * width;
        gpu.rms_norm_groups(gated.buffer(), 0, full.buffer_mut(), at, norm_conv, n, width, hc, c.eps)?;
        gpu.ple_conv(full.buffer(), gated.buffer(), taps, r, n, width, (cfg.kernel, cfg.ngram))?;
        let mut last = gpu.scratch(hist * width)?;
        gpu.copy_f32(full.buffer(), n * width, last.buffer_mut(), 0, hist * width)?;
        pass.history = Some(last);
        // Of the part's rows, those the state keeps after the call.
        let from = (end - state.rows_to_keep(end).min(end)).max(first);
        if from < first + n {
            let (skip, before) = (from - first, pass.kept.len());
            pass.kept.resize(before + (n - skip) * width, 0.0);
            gpu.download_f32(full.buffer(), (hist + skip) * width, &mut pass.kept[before..])?;
        }
        if first + n == end {
            // The state's rows: those from before the call that are still kept, then the call's.
            let keep = state.rows_to_keep(end) * width;
            let mut history = std::mem::take(&mut state.history);
            if history.is_empty() {
                history = vec![0.0; hist * width];
            }
            history.append(&mut pass.kept);
            let spare = history.len().saturating_sub(keep);
            state.history = history.split_off(spare);
        }
        Ok(())
    }

    /// QSA on the GPU for a call of `all` tokens after `start`, in `parts`: in the fast mode, where the GPU has the kernels and
    /// every part is long enough for them; `None` where the choice is made on the CPU (`Model::qsa_attention_gpu`).
    pub(super) fn qsa_pass(
        &self,
        gpu: &Gpu,
        start: usize,
        all: usize,
        shortest: usize,
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    ) -> Result<Option<QsaPass>> {
        let c = &self.config;
        let (Some(hyper), Some(w)) = (&c.hyper, &self.hyper) else { return Ok(None) };
        let layers: Vec<usize> = (0..w.blocks.len()).filter(|&il| w.blocks[il].indexer.is_some()).collect();
        let fits = layers.iter().all(|&il| hyper.compress[il] == QSA_BLOCK && c.layers[il].d == 256)
            && hyper.indexer_d.is_multiple_of(32)
            && hyper.indexer_top_k >= QSA_BLOCK;
        let wanted = self.precision == crate::model::Precision::Fast
            && shortest >= QSA_FROM
            && types == Default::default()
            && !layers.is_empty();
        if !wanted || !fits || !qsa_on_card() || !gpu.qsa_takes() {
            return Ok(None);
        }
        let tail = start % QSA_BLOCK;
        let raw = gpu.scratch(layers.len() * (tail + all) * hyper.indexer_d)?;
        Ok(Some(QsaPass { raw, layers, tail, start, all, pooled: None }))
    }

    /// [`Model::qsa_attention_gpu`] by `pass`, for the call's tokens from `first` (their number in the cache) on.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qsa_on_gpu(
        &self,
        gpu: &Gpu,
        pass: &mut QsaPass,
        (indexer, norms): (&crate::model::hyper::Indexer, &[GpuVec; 2]),
        h: &crate::kernels::gpu::GpuBuffer,
        q: &crate::kernels::gpu::GpuBuffer,
        (kc, vc): (&crate::kernels::gpu::GpuBuffer, &crate::kernels::gpu::GpuBuffer),
        a: &mut crate::kernels::gpu::GpuBuffer,
        (il, first): (usize, usize),
        ranges: &[(usize, usize)],
        (cs, cs_at, bounds_at): (&crate::kernels::gpu::GpuBuffer, usize, usize),
        state: &mut HyperState,
        kq_scale: f32,
    ) -> Result<bool> {
        let c = &self.config;
        let hyper = c.hyper.as_ref().expect("a qwen4exp model");
        let (d, heads, n) = (hyper.indexer_d, hyper.indexer_heads, ranges.len());
        let (start, tail) = (pass.start, pass.tail);
        let nth = pass.layers.iter().position(|&l| l == il).expect("a layer with an indexer");
        let base = nth * (tail + pass.all) * d;
        if pass.pooled.as_ref().is_none_or(|(of, _)| *of != il) {
            // The layer's first part: what the calls before left, the pooled keys of their complete blocks and the raw keys of
            // the one they left unfinished.
            self.pool_index_keys(indexer, il, start / QSA_BLOCK, state);
            let before = &state.indexer_pooled[il];
            let mut pooled = gpu.scratch(((start + pass.all) / QSA_BLOCK).max(1) * d / 2)?;
            let halves: Vec<f32> = (before.as_chunks::<2>().0.iter())
                .map(|&[a, b]| [a, b].map(|v| u32::from(half::f16::from_f32(v).to_bits())))
                .map(|[a, b]| f32::from_bits(a | b << 16))
                .collect();
            if !halves.is_empty() {
                gpu.upload_f32(&halves, pooled.buffer_mut(), 0)?;
            }
            if tail > 0 {
                let keys = &state.indexer_keys[il];
                gpu.upload_f32(&keys[(start - tail) * d..start * d], pass.raw.buffer_mut(), base)?;
            }
            pass.pooled = Some((il, pooled));
        }
        let pooled = &mut pass.pooled.as_mut().expect("made above").1;
        // The tokens' raw keys, rounded to F16 as the cache holds them, and the pooled keys of the blocks they complete: the mean,
        // the norm, and the rotation of each block's first token.
        let at = base + (first - start + tail) * d;
        self.linear_on_gpu(gpu, &indexer.k_proj, &NO_BIAS, h, n, pass.raw.buffer_mut(), at, 0)?;
        let (from, to) = (first / QSA_BLOCK, (first + n) / QSA_BLOCK);
        let blocks = to - from;
        let mut new = gpu.scratch(blocks.max(1) * d)?;
        let keys_at = base + (from * QSA_BLOCK + tail - start) * d;
        gpu.qsa_pool(pass.raw.buffer_mut(), (at, n * d), keys_at, new.buffer_mut(), blocks, d)?;
        if blocks > 0 {
            gpu.rms_norm_in_place(new.buffer_mut(), 0, &norms[1], blocks, d, c.eps)?;
            let places: Vec<[usize; 4]> =
                (from..to).map(|b| state.places[b * QSA_BLOCK]).map(|[t, row, col, _]| [t, row, col, t]).collect();
            let table = kernels::rope_table_multi(&places, c.n_rot, c.rope_sections, &self.rope, c.rope_interleaved());
            let mut turns = gpu.scratch(table.len())?;
            gpu.upload_f32(&table, turns.buffer_mut(), 0)?;
            gpu.rope(new.buffer_mut(), 0, turns.buffer(), 0, blocks, 1, d, c.n_rot, true)?;
            gpu.kv_store(new.buffer(), 0, pooled.buffer_mut(), from * d, blocks * d)?;
        }
        // While every token sees all the blocks before it, this is ordinary attention.
        let top = hyper.indexer_top_k / QSA_BLOCK;
        if to <= top {
            return Ok(false);
        }
        let mut index_q = gpu.scratch(n * heads * d)?;
        self.linear_on_gpu(gpu, &indexer.q_proj, &NO_BIAS, h, n, index_q.buffer_mut(), 0, 0)?;
        gpu.rms_norm_in_place(index_q.buffer_mut(), 0, &norms[0], n * heads, d, c.eps)?;
        gpu.rope(index_q.buffer_mut(), 0, cs, cs_at, n, heads, d, c.n_rot, true)?;
        // A bit for every block of the last tile of 16 keys, too.
        let words = (first + n).div_ceil(16) * 4 / 32 + 1;
        let scale = 1.0 / (d as f32).sqrt();
        let keep = gpu.qsa_choose(index_q.buffer(), pooled.buffer(), n, first, (heads, d), top, scale, words)?;
        let shape = c.layers[il];
        let (bounds, counts) = ((cs, bounds_at), (shape.n_head, shape.n_head_kv));
        gpu.attention_kept(q, kc, vc, ranges, bounds, a, counts, kq_scale, (keep.buffer(), words))?;
        Ok(true)
    }

    /// Ends `pass`: the call's raw keys copied down and added to the cache's state, whose pooled keys are made from them when a
    /// call wants them (`Model::pool_index_keys`).
    pub(super) fn qsa_pass_done(&self, gpu: &Gpu, pass: &QsaPass, state: &mut HyperState) -> Result<()> {
        let d = self.config.hyper.as_ref().expect("a qwen4exp model").indexer_d;
        let rows = pass.tail + pass.all;
        let mut raw = vec![0.0f32; pass.layers.len() * rows * d];
        gpu.download_f32(pass.raw.buffer(), 0, &mut raw)?;
        for (of_layer, &il) in raw.chunks(rows * d).zip(&pass.layers) {
            state.indexer_keys[il].extend_from_slice(&of_layer[pass.tail * d..]);
        }
        Ok(())
    }

    /// The raw keys of the layers in `later`, as `Model::qsa_keep` adds them to the cache's state.
    pub(super) fn qsa_later_done(&self, gpu: &Gpu, later: &QsaLater, state: &mut HyperState) -> Result<()> {
        let Some(inputs) = &later.inputs else { return Ok(()) };
        let c = &self.config;
        let (hyper, w) = (c.hyper.as_ref().expect("a qwen4exp model"), self.hyper.as_ref().expect("its weights"));
        let (d, stride) = (hyper.indexer_d, later.slots.len() * c.n_embd);
        let mut rows = vec![0.0f32; later.n * stride];
        gpu.download_f32(inputs.buffer(), 0, &mut rows)?;
        for &il in &later.waiting {
            let slot = later.slots.iter().position(|&l| l == il).expect("a layer with an indexer");
            let h: Vec<f32> = rows.chunks(stride).flat_map(|r| &r[slot * c.n_embd..][..c.n_embd]).copied().collect();
            let indexer = w.blocks[il].indexer.as_ref().expect("a layer with an indexer");
            let mut raw = indexer.k_proj.apply(&h, later.n)?;
            raw.iter_mut().for_each(|v| *v = f32::from(half::f16::from_f32(*v)));
            // Pooled keys past the blocks complete before these tokens are another sequence's, cut back since.
            let before = state.indexer_keys[il].len() / d / hyper.compress[il];
            state.indexer_pooled[il].truncate(before * d);
            state.indexer_keys[il].extend_from_slice(&raw);
        }
        Ok(())
    }

    /// QSA's choice and its attention, for a block with an indexer: the choice from the block's input `h`
    /// (`Model::qsa_keep`, on the CPU). Where it keeps every row each token sees (no block dropped: a context within
    /// the indexer's top_k), the attention is ordinary causal attention, and false is returned for the caller to run it
    /// on the GPU. Otherwise the query `q` attends over the chosen cached rows (`n * n_head * d` values into `a`), and
    /// true is returned. In the fast mode on the GPU: each token's rows, in the order `qsa_keep` gives them, are
    /// gathered from the cache's keys and values (F16) into a run of their own, and `Gpu::attention` runs over those
    /// runs. In the exact mode, and in both modes on an Apple GPU, `Model::attend_rows` on the CPU, from the cache's keys
    /// and values copied down, so that the bits are the CPU pass's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn qsa_attention_gpu(
        &self,
        gpu: &Gpu,
        indexer: &crate::model::hyper::Indexer,
        h: &crate::kernels::gpu::GpuBuffer,
        q: &crate::kernels::gpu::GpuBuffer,
        (kc, vc): (&crate::kernels::gpu::GpuBuffer, &crate::kernels::gpu::GpuBuffer),
        a: &mut crate::kernels::gpu::GpuBuffer,
        (il, n, cached): (usize, usize, usize),
        rope4: &[[usize; 4]],
        state: &mut HyperState,
        kq_scale: f32,
        later: &mut QsaLater,
    ) -> Result<bool> {
        let c = &self.config;
        let shape = c.layers[il];
        let (qw, kvw) = (shape.q_width(), shape.kv_width());
        let hyper = c.hyper.as_ref().expect("a qwen4exp model");
        // No more blocks than are kept: the choice is every row, whatever the scores, so the input is only needed for its
        // keys, which wait for the end of the call. (Asking for it here made the GPU and the CPU wait for each other in every
        // layer with an indexer, for every token written.)
        if later.whole && cached / hyper.compress[il] <= hyper.indexer_top_k / hyper.compress[il] {
            later.add(gpu, h, il, n, c.n_embd)?;
            return Ok(false);
        }
        let mut h_cpu = vec![0.0f32; n * c.n_embd];
        gpu.download_f32(h, 0, &mut h_cpu)?;
        let keep = self.qsa_keep(indexer, &h_cpu, il, n, rope4, state)?;
        // Token t is cached row cached - n + t, and sees the rows up to it. `attend_rows` computes as `Model::attention`
        // does, whose bits the GPU's attention gives in the exact mode, so this holds in both modes.
        if keep.iter().enumerate().all(|(t, rows)| rows.len() == cached - n + t + 1) {
            return Ok(false);
        }
        // The exact mode: `Model::attend_rows` itself, from the cache copied down. Its weighted sum keeps a running sum
        // for each key's index in the cache modulo 32, which the GPU's kernels take from a row's place in the buffer
        // they read: gathered rows would be summed in other groups, and the bits would not be the CPU's. On an Apple GPU
        // the fast mode is the CPU's bits too, so it takes this way as well.
        if self.precision == crate::model::Precision::Exact || cfg!(all(feature = "metal", not(feature = "cuda"))) {
            let mut q_cpu = vec![0.0f32; n * qw];
            gpu.download_f32(q, 0, &mut q_cpu)?;
            let halves = |buffer: &crate::kernels::gpu::GpuBuffer| -> Result<Vec<half::f16>> {
                let mut bytes = vec![0u8; 2 * cached * kvw];
                crate::kernels::gpu::download_bytes(gpu, buffer, 0, &mut bytes)?;
                Ok(bytes.as_chunks::<2>().0.iter().map(|&b| half::f16::from_le_bytes(b)).collect())
            };
            let (keys, values) = (halves(kc)?, halves(vc)?);
            let out = self.attend_rows(&q_cpu, (&keys, &values), il, &keep, kq_scale);
            gpu.upload_f32(&out, a, 0)?;
            return Ok(true);
        }
        self.attend_gathered_gpu(gpu, q, (kc, vc), a, (il, cached), &keep, kq_scale)?;
        Ok(true)
    }

    /// The fast mode's attention over the rows `keep` names for each token, in the order given: the rows gathered from the
    /// cache's F16 keys and values (`cached` rows of them) into a run a token, and `Gpu::attention` over those runs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend_gathered_gpu(
        &self,
        gpu: &Gpu,
        q: &crate::kernels::gpu::GpuBuffer,
        (kc, vc): (&crate::kernels::gpu::GpuBuffer, &crate::kernels::gpu::GpuBuffer),
        a: &mut crate::kernels::gpu::GpuBuffer,
        (il, cached): (usize, usize),
        keep: &[Vec<usize>],
        kq_scale: f32,
    ) -> Result<()> {
        let shape = self.config.layers[il];
        let (qw, kvw, n) = (shape.q_width(), shape.kv_width(), keep.len());
        // A row of F16 keys or values is kvw halves, kvw / 2 four-byte words, which `gather_rows` copies unchanged.
        debug_assert!(kvw.is_multiple_of(2) && keep.iter().flatten().all(|&r| r < cached));
        let words = kvw / 2;
        // Tokens in chunks whose gathered keys and values take at most QSA_GATHER_BYTES together (counted in a prompt
        // call's working memory: `Model::ffn_tokens_within`).
        let widest = keep.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let per_chunk = (crate::model::hyper::QSA_GATHER_BYTES / (2 * 4 * widest * words)).clamp(1, n);
        let fast = self.precision == crate::model::Precision::Fast;
        let mut first = 0;
        while first < n {
            let chunk = &keep[first..(first + per_chunk).min(n)];
            // Token i of the chunk reads rows [i * widest, i * widest + its count) of the gathered keys and values.
            let mut index = Vec::with_capacity(chunk.len() * widest);
            let mut ranges = Vec::with_capacity(chunk.len());
            for (i, rows) in chunk.iter().enumerate() {
                index.extend(rows.iter().map(|&r| f32::from_bits(r as u32)));
                index.resize((i + 1) * widest, 0.0);
                ranges.push((i * widest, i * widest + rows.len()));
            }
            let mut inputs = index;
            let bounds_at = inputs.len();
            inputs.extend(Gpu::attention_bounds(&ranges)?.into_iter().map(f32::from_bits));
            let mut table = gpu.scratch(inputs.len())?;
            gpu.upload_f32(&inputs, table.buffer_mut(), 0)?;
            let rows = chunk.len() * widest;
            let (mut keys, mut values) = (gpu.scratch(rows * words)?, gpu.scratch(rows * words)?);
            gpu.gather_rows(kc, keys.buffer_mut(), table.buffer(), 0, rows, words, cached)?;
            gpu.gather_rows(vc, values.buffer_mut(), table.buffer(), 0, rows, words, cached)?;
            gpu.attention(
                q,
                first * qw,
                keys.buffer(),
                values.buffer(),
                &ranges,
                table.buffer(),
                bounds_at,
                a,
                first * qw,
                shape.n_head,
                shape.n_head_kv,
                shape.d,
                kq_scale,
                fast,
                None,
                Default::default(),
            )?;
            first += chunk.len();
        }
        Ok(())
    }
}

impl Model {
    /// A qwen4exp block's second half on the GPU, after its token mixer's output `o`: the streams take `o` (with the
    /// mixer's `inject_attn`), the feed-forward's mixer gives its input and inject values, the feed-forward runs as
    /// qwen35moe's (`feed_forward_on_gpu` from its input), and the streams take its output. Without `inject_attn` the streams
    /// have the token mixer's output already.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn hyper_feed_forward_gpu(
        &self,
        gpu: &Gpu,
        g: &GpuForward,
        block: &crate::model::Block,
        gb: &GpuBlock,
        (r, h, by, gt, up, o): (
            &mut crate::kernels::gpu::pool::PooledBuffer,
            &mut crate::kernels::gpu::pool::PooledBuffer,
            &mut crate::kernels::gpu::pool::PooledBuffer,
            &mut crate::kernels::gpu::pool::PooledBuffer,
            &mut crate::kernels::gpu::pool::PooledBuffer,
            &mut crate::kernels::gpu::pool::PooledBuffer,
        ),
        n: usize,
        il: usize,
        inject_attn: Option<crate::kernels::gpu::pool::PooledBuffer>,
    ) -> Result<()> {
        let c = &self.config;
        let (hw, gh) = (self.hyper.as_ref().expect("a qwen4exp model"), g.hyper.as_ref().expect("its GPU vectors"));
        let (hc, d) = (c.hyper.as_ref().expect("a qwen4exp model").streams, c.n_embd);
        if let Some(inject) = inject_attn {
            gpu.hc_combine(r.buffer_mut(), o.buffer(), inject.buffer(), n, hc, d)?;
        }
        let mut inject_ffn = gpu.scratch(n * hc)?;
        let (mix, norm) = (&hw.blocks[il].ffn, &gh.blocks[il][1]);
        self.hc_mix_gpu(gpu, mix, norm, r.buffer(), 0, n, h.buffer_mut(), Some(inject_ffn.buffer_mut()))?;
        self.feed_forward_on_gpu(gpu, block, gb, r, h, by, gt, up, o, n, il, super::ffn::Begun::Normed)?;
        gpu.hc_combine(r.buffer_mut(), o.buffer(), inject_ffn.buffer(), n, hc, d)?;
        Ok(())
    }
}

/// Whether QSA may run on the GPU: always, unless the environment sets TENSLIB_QSA_ON_CARD to 0 (to compare).
fn qsa_on_card() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TENSLIB_QSA_ON_CARD").is_none_or(|v| v != "0"))
}
