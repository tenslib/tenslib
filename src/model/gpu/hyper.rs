//! # qwen4exp's additions in the GPU pass
//!
//! qwen4exp (`model::hyper`) is qwen35moe's blocks with several residual streams, a mixer in place of every norm, QSA's
//! sparse attention in some full-attention blocks and PLE in one block. In [`Model::forward_gpu`] the streams are
//! `x_gpu` (`streams * n_embd` values a token) and the blocks run as qwen35moe's do there; this file has the rest, each
//! step giving the bits of the CPU code it replaces:
//!
//! - the mixer ([`Model::hc_mix_gpu`]): the streams' norm (`rms_norm_groups`, exactly the stream norm), the low-rank
//!   gate's two products, the scale, silu, `sigmoid_mul` and the mean over the streams (`hc_mean`); the combine after a
//!   sublayer is `Gpu::hc_combine`;
//! - PLE's block and QSA's choice run on the CPU (`Model::ple_block`, `Model::qsa_keep`), with the CPU-side state the
//!   cache keeps for them lent to the pass ([`HyperState`]); QSA's attention over the chosen rows on the GPU in the
//!   fast mode (each token's rows gathered from the cache into a run of their own, then the ordinary attention over
//!   the runs), and on the CPU in the exact mode (`Model::attend_rows`, the cache copied down), whose weighted sum
//!   groups keys by their index in the cache.

use super::*;
use crate::kernels::gpu::GpuVec;
use crate::model::hyper::{HcMix, HyperWeights};
use crate::model::kv_cache::HyperState;

/// The mixers' norm weights on the GPU, per block (before the token mixer and before the feed-forward) and the head's.
#[derive(Debug)]
pub(super) struct GpuHyper {
    pub(super) blocks: Vec<[GpuVec; 2]>,
    pub(super) head: GpuVec,
}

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
        Ok(Some(GpuHyper { blocks, head }))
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
        match (&mix.down_inject, &mix.down) {
            (Some(di), _) => {
                let mut y = gpu.scratch(n * (lr + hc))?;
                self.linear_on_gpu(gpu, di, &NO_BIAS, xn.buffer(), n, y.buffer_mut(), 0, 0)?;
                gpu.copy_cols(y.buffer(), lr + hc, 0, 1, lo.buffer_mut(), lr, 0, lr, n, false)?;
                if let Some(inject) = inject {
                    gpu.copy_cols(y.buffer(), lr + hc, lr, 1, inject, hc, 0, hc, n, false)?;
                    gpu.scale(inject, 0, n * hc, inv)?;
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
        gpu.scale(lo.buffer_mut(), 0, n * lr, inv)?;
        gpu.silu_inplace(lo.buffer_mut(), n * lr)?;
        let mut gate = gpu.scratch(n * width)?;
        self.linear_on_gpu(gpu, &mix.up, &NO_BIAS, lo.buffer(), n, gate.buffer_mut(), 0, 0)?;
        // g = xn * sigmoid(gate), then the mean over the streams, summed in order.
        gpu.sigmoid_mul(xn.buffer_mut(), 0, gate.buffer(), 0, n * width)?;
        gpu.hc_mean(xn.buffer(), h, n, hc, d, inv)?;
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
    ) -> Result<bool> {
        let c = &self.config;
        let shape = c.layers[il];
        let (qw, kvw) = (shape.q_width(), shape.kv_width());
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
    /// qwen35moe's (`feed_forward_on_gpu` from its input), and the streams take its output.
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
        inject_attn: crate::kernels::gpu::pool::PooledBuffer,
    ) -> Result<()> {
        let c = &self.config;
        let (hw, gh) = (self.hyper.as_ref().expect("a qwen4exp model"), g.hyper.as_ref().expect("its GPU vectors"));
        let (hc, d) = (c.hyper.as_ref().expect("a qwen4exp model").streams, c.n_embd);
        gpu.hc_combine(r.buffer_mut(), o.buffer(), inject_attn.buffer(), n, hc, d)?;
        let mut inject_ffn = gpu.scratch(n * hc)?;
        let (mix, norm) = (&hw.blocks[il].ffn, &gh.blocks[il][1]);
        self.hc_mix_gpu(gpu, mix, norm, r.buffer(), 0, n, h.buffer_mut(), Some(inject_ffn.buffer_mut()))?;
        self.feed_forward_on_gpu(gpu, block, gb, r, h, by, gt, up, o, n, il, true)?;
        gpu.hc_combine(r.buffer_mut(), o.buffer(), inject_ffn.buffer(), n, hc, d)?;
        Ok(())
    }
}
