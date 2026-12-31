//! # nemochonk's pass on an NVIDIA GPU
//!
//! [`Model::forward_nemochonk`]'s steps (`model::nemochonk`) with the activations in GPU memory, in the same order, each
//! step giving the bits of the CPU code it replaces, so the logits are the CPU's in the exact mode:
//!
//! - the residual streams lie one after another, `n * n_embd` values each; a sublayer reads their weighted sum
//!   (`streams_read`) through its norm and writes back to all of them at once (`streams_write`);
//! - a recurrent block: Q, K and V laid side by side, the convolution with SiLU (`ssm_conv`), the L2 norms of Q and K,
//!   the gates and the delta product (`delta_product`), the output's gate, its norm and its projection;
//! - an attention block: K and V stored in F16; its indexer's keys and choice on the CPU (`Model::chonk_choose`), where the
//!   cache's [`HyperState`] keeps them; attention over every row (`Gpu::attention`) until rows are chosen, then over the
//!   chosen ones, gathered in the fast mode and on the CPU in the exact mode and on an Apple GPU, as qwen4exp's (`hyper.rs`);
//! - the experts on the device that holds their weights ([`Model::experts_on_gpu`]), in their latent width, with the
//!   router reading the streams as they were before the block's mixer wrote to them.

use super::*;
#[cfg(feature = "cuda")]
pub(super) use crate::kernels::cuda::graph::nemochonk as steps;
use crate::kernels::gpu::{GpuBuffer, GpuVec};
#[cfg(not(feature = "cuda"))]
pub(super) use crate::kernels::metal::nemochonk as steps;
use crate::model::kv_cache::HyperState;
use crate::model::nemochonk::{
    ChonkAttention, ChonkDelta, ChonkExperts, ChonkFfnWeights, ChonkMixer, ChonkRead, ChonkWeights, ChonkWrite,
};

/// No projection of this architecture has a bias.
const NO_BIAS: GpuLinear = GpuLinear { bias: None };

/// A read of the streams: their weights and the norm's.
#[derive(Debug)]
struct GpuRead {
    weights: GpuVec,
    norm: GpuVec,
}

/// A recurrent block's small tensors.
#[derive(Debug)]
struct GpuDelta {
    conv: GpuVec,
    a: GpuVec,
    dt_bias: GpuVec,
    norm: GpuVec,
}

/// A block's experts' small tensors, and the read their router takes.
#[derive(Debug)]
struct GpuChonkExperts {
    experts: GpuExperts,
    routed_norm: GpuVec,
    read: GpuRead,
}

#[derive(Debug)]
struct GpuChonkBlock {
    attn_read: GpuRead,
    /// The mix, row by row, then each stream's weight of the output (`streams_write`).
    attn_write: GpuVec,
    delta: Option<GpuDelta>,
    ffn: Option<(GpuRead, GpuVec)>,
    experts: Option<Box<GpuChonkExperts>>,
}

/// nemochonk's small tensors on the GPU, beside [`GpuForward`]'s output norm and output.
#[derive(Debug)]
pub(super) struct GpuChonk {
    blocks: Vec<GpuChonkBlock>,
    head_read: GpuVec,
}

impl GpuChonk {
    /// Copies the small tensors of `w` to `gpu`, with a store of experts for each block `store` gives one; None where they
    /// do not fit.
    pub(super) fn new(
        w: &ChonkWeights,
        gpu: &Gpu,
        #[cfg(feature = "cuda")] store: &MakeStore<'_>,
    ) -> Result<Option<Self>> {
        macro_rules! fit {
            ($values:expr) => {
                match vector(gpu, $values)? {
                    Some(v) => v,
                    None => return Ok(None),
                }
            };
        }
        macro_rules! read {
            ($r:expr) => {{
                let r: &ChonkRead = $r;
                GpuRead { weights: fit!(&r.weights), norm: fit!(&r.norm) }
            }};
        }
        macro_rules! write {
            ($w:expr) => {{
                let w: &ChonkWrite = $w;
                fit!(&[&w.mix[..], &w.write[..]].concat())
            }};
        }
        let mut blocks = Vec::with_capacity(w.blocks.len());
        for b in &w.blocks {
            let delta = match &b.mixer {
                ChonkMixer::Delta(m) => Some(GpuDelta {
                    conv: fit!(&m.conv),
                    a: fit!(&m.a),
                    dt_bias: fit!(&m.dt_bias),
                    norm: fit!(&m.norm),
                }),
                ChonkMixer::Attention(_) => None,
            };
            let ffn = match &b.ffn {
                Some((r, _, w)) => Some((read!(r), write!(w))),
                None => None,
            };
            let experts = match &b.ffn {
                Some((_, ChonkFfnWeights::Experts(e), _)) => {
                    let (e, r) = &**e;
                    let scales = |l: &Linear| -> Result<Option<Option<GpuVec>>> {
                        Ok(match &l.scale {
                            Some(s) => vector(gpu, s)?.map(Some),
                            None => Some(None),
                        })
                    };
                    let (Some(up_scales), Some(down_scales)) = (scales(&e.up_exps)?, scales(&e.down_exps)?) else {
                        return Ok(None);
                    };
                    Some(Box::new(GpuChonkExperts {
                        experts: GpuExperts {
                            bias: Some(fit!(&e.selection_bias)),
                            gate_scales: None,
                            up_scales,
                            down_scales,
                            part_scales: match super::part_scales(gpu, &e.up_exps)? {
                                Some(v) => v,
                                None => return Ok(None),
                            },
                            router_bias: None,
                            gate_bias: None,
                            up_bias: None,
                            down_bias: None,
                            #[cfg(feature = "cuda")]
                            cache: store(None, &e.up_exps, &e.down_exps, false)?,
                        },
                        routed_norm: fit!(&e.routed_norm),
                        read: read!(r),
                    }))
                }
                _ => None,
            };
            let (attn_read, attn_write) = (read!(&b.attn_read), write!(&b.attn_write));
            blocks.push(GpuChonkBlock { attn_read, attn_write, delta, ffn, experts });
        }
        Ok(Some(GpuChonk { blocks, head_read: fit!(&w.head_read) }))
    }

    /// The experts' small tensors of every block that has them.
    #[cfg(feature = "cuda")]
    pub(super) fn experts(&self) -> Vec<&GpuExperts> {
        self.blocks.iter().filter_map(|b| Some(&b.experts.as_ref()?.experts)).collect()
    }
}

impl Model {
    /// [`Model::forward_nemochonk`] on the GPU, with the cache there and the indexers' keys in `state`: the logits of the
    /// last `keep` rows, or with `hidden` their rows after the output norm. With `by_block`, its parts each through a block
    /// before any goes on to the next (`by_block.rs`); no rows where it was stopped.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_nemochonk_gpu(
        &self,
        g: &GpuForward,
        gk: &GpuChonk,
        w: &ChonkWeights,
        given: super::super::Rows<'_>,
        n: usize,
        start: usize,
        cache: &KvCache,
        keep: usize,
        hidden: bool,
        state: &mut HyperState,
        by_block: Option<&ByBlock<'_>>,
    ) -> Result<Vec<super::super::Logits>> {
        let mut kv = cache.gpu_kv().ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: "the GPU forward pass needs a KV cache in GPU memory".into(),
        })?;
        if kv.types.0.is_quantised() || kv.types.1.is_quantised() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "nemochonk's GPU pass keeps its keys and values in F16 only".into(),
            });
        }
        // A cache emptied since the last call starts its states from zero.
        if kv.stale {
            kv.zero_recurrent()?;
            kv.stale = false;
        }
        let kv = &mut *kv;
        // A checkpoint inside this call (`KvCache::checkpoint_within`): each recurrent block's states copied as they are
        // after its first `split` tokens, as in `forward_gpu`.
        let split = kv.within.take().filter(|&p| p > start && p < start + n).map(|p| p - start);
        let mut made = match split {
            Some(_) => kv.checkpoint_buffer()?,
            None => None,
        };
        let split = split.filter(|_| made.is_some());
        let at = split.zip(made.as_mut().map(|m| &mut m.0));
        let rows = self.nemochonk_parts_gpu(g, gk, w, kv, given, n, start, cache, keep, hidden, state, by_block, at)?;
        if let (Some(at), Some((copy, reservation)), false) = (split, made, rows.is_empty()) {
            kv.made = Some((start + at, kv.saved(copy, reservation)));
        }
        Ok(rows)
    }

    /// `Model::chonk_read` on the GPU: `rows` rows of the streams from row `from`, into `h`.
    #[allow(clippy::too_many_arguments)]
    fn chonk_read_gpu(
        &self,
        gpu: &Gpu,
        streams: &GpuBuffer,
        n: usize,
        (from, rows): (usize, usize),
        (weights, norm): (&GpuVec, &GpuVec),
        h: &mut GpuBuffer,
    ) -> Result<()> {
        let embd = self.config.n_embd;
        let mut sum = gpu.scratch(rows * embd)?;
        steps::streams_read(gpu, streams, weights, sum.buffer_mut(), n * embd, from * embd, rows * embd)?;
        gpu.rms_norm(sum.buffer(), 0, h, 0, norm, rows, embd, self.config.eps)?;
        Ok(())
    }

    /// [`Model::forward_nemochonk_gpu`]'s blocks: `given`'s `whole` rows (tokens, or a picture's) at positions `start ..`, which the cache's positions hold
    /// already; `split`: a checkpoint's place among them, and the buffer its states are copied to.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_parts_gpu(
        &self,
        g: &GpuForward,
        gk: &GpuChonk,
        w: &ChonkWeights,
        kv: &mut kernels::gpu::GpuKv,
        given: super::super::Rows<'_>,
        whole: usize,
        start: usize,
        cache: &KvCache,
        keep: usize,
        hidden: bool,
        state: &mut HyperState,
        by_block: Option<&ByBlock<'_>>,
        mut split: Option<(usize, &mut GpuBuffer)>,
    ) -> Result<Vec<super::super::Logits>> {
        let c = &self.config;
        let ck = c.nemochonk.as_ref().expect("a nemochonk model has its sizes");
        let gpu = &*g.gpu;
        let (embd, hc) = (c.n_embd, ck.streams);
        let parts: Vec<(usize, usize)> = by_block.map_or_else(|| vec![(0, whole)], |b| b.parts.clone());
        // Each part's streams, one after another, and its tokens' runs of cached positions with their bounds, as in
        // `forward_gpu`.
        let mut all_streams = Vec::with_capacity(parts.len());
        let mut runs = Vec::with_capacity(parts.len());
        for &(first, n) in &parts {
            let mut streams = gpu.scratch(hc * n * embd)?;
            let mut x = gpu.scratch(n * embd)?;
            match given {
                super::super::Rows::Tokens(tokens) => {
                    gpu.decode_rows(&self.token_embd, &tokens[first..first + n], x.buffer_mut(), 0)?;
                }
                // A picture's rows, as they are.
                super::super::Rows::Placed { values, .. } => {
                    gpu.upload_f32(&values[first * embd..(first + n) * embd], x.buffer_mut(), 0)?;
                }
            }
            for s in 0..hc {
                gpu.copy_f32(x.buffer(), 0, streams.buffer_mut(), s * n * embd, n * embd)?;
            }
            all_streams.push(streams);
            let at = start + first;
            let ranges: Vec<(usize, usize)> = super::visible_runs(cache.positions(), at..at + n, None, None)?;
            let bounds: Vec<f32> = Gpu::attention_bounds(&ranges)?.into_iter().map(f32::from_bits).collect();
            let mut on_gpu = gpu.scratch(bounds.len().max(1))?;
            gpu.upload_f32(&bounds, on_gpu.buffer_mut(), 0)?;
            runs.push((ranges, on_gpu));
        }
        // Where a speculative check keeps the states after each token: the first slot of this call's. A call with a
        // checkpoint, or read block by block, keeps none (it closes the window).
        let snap = if split.is_some() || by_block.is_some() {
            kv.window_slot(0, usize::MAX)
        } else {
            kv.window_slot(start, whole)
        };
        let widest = parts.iter().map(|p| p.1).max().unwrap_or(0);
        let (mut h, mut f, mut routed) = (gpu.scratch(widest * embd)?, gpu.scratch(widest * embd)?, None);
        for (il, (b, gb)) in w.blocks.iter().zip(&gk.blocks).enumerate() {
            if let Some(b) = by_block {
                #[cfg(feature = "cuda")]
                if let Some(s) = &g.streaming {
                    s.next_block(&g.gpu, (b.keep, b.spare))?;
                }
                if b.stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok(Vec::new());
                }
            }
            for ((&(first, n), streams), (ranges, bounds)) in parts.iter().zip(&mut all_streams).zip(&runs) {
                let read = (&gb.attn_read.weights, &gb.attn_read.norm);
                self.chonk_read_gpu(gpu, streams.buffer(), n, (0, n), read, h.buffer_mut())?;
                // The experts' router reads the streams as they are before the mixer's write.
                if let Some(ge) = &gb.experts {
                    if routed.is_none() {
                        routed = Some(gpu.scratch(widest * embd)?);
                    }
                    let r = routed.as_mut().expect("just made").buffer_mut();
                    self.chonk_read_gpu(gpu, streams.buffer(), n, (0, n), (&ge.read.weights, &ge.read.norm), r)?;
                }
                match (&b.mixer, &gb.delta) {
                    (ChonkMixer::Delta(m), Some(gm)) => {
                        // The checkpoint's place among this part's tokens; before its first token, the states are as
                        // the part before left them.
                        let within = match &mut split {
                            Some((at, copy)) if *at == first && first > 0 => {
                                let (conv_at, matrices_at) = kv.saved_offsets();
                                for (state, to) in [(&kv.conv[il], conv_at[il]), (&kv.matrices[il], matrices_at[il])] {
                                    gpu.copy_f32(state, 0, copy, to, state.len() / 4)?;
                                }
                                None
                            }
                            Some((at, copy)) if *at > first && *at < first + n => Some((*at - first, &mut **copy)),
                            _ => None,
                        };
                        self.chonk_delta_gpu(gpu, m, gm, h.buffer(), f.buffer_mut(), n, il, kv, snap, within)?;
                    }
                    (ChonkMixer::Attention(a), _) => {
                        let keys = &mut state.indexer_keys[il];
                        let (runs, at) = ((&ranges[..], bounds.buffer()), (n, start + first, il));
                        self.chonk_attention_gpu(gpu, a, h.buffer(), f.buffer_mut(), at, kv, runs, keys)?;
                    }
                    _ => unreachable!("GpuChonk::new copies each block as the weights have it"),
                }
                steps::streams_write(gpu, streams.buffer_mut(), f.buffer(), &gb.attn_write, hc, n * embd)?;
                let (Some((_, ffn, _)), Some((read, write))) = (&b.ffn, &gb.ffn) else { continue };
                self.chonk_read_gpu(gpu, streams.buffer(), n, (0, n), (&read.weights, &read.norm), h.buffer_mut())?;
                match ffn {
                    ChonkFfnWeights::Dense(ud) => {
                        self.chonk_dense_gpu(gpu, &ud[0], &ud[1], c.layers[il].n_ff, h.buffer(), f.buffer_mut(), n)?;
                    }
                    ChonkFfnWeights::Experts(e) => {
                        let ge = gb.experts.as_ref().expect("a block with experts");
                        let r = routed.as_ref().expect("read above").buffer();
                        self.chonk_experts_gpu(gpu, &e.0, ge, h.buffer(), r, f.buffer_mut(), n)?;
                    }
                }
                steps::streams_write(gpu, streams.buffer_mut(), f.buffer(), write, hc, n * embd)?;
            }
        }
        // The rows asked for are the last part's (a session asks a prompt's last row alone).
        let (n, streams) = (parts.last().map_or(0, |p| p.1), all_streams.last().expect("a part"));
        if keep > n {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{keep} rows asked of a prompt whose last part has {n}"),
            });
        }
        let mut y = gpu.scratch(keep.max(1) * embd)?;
        let read = (&gk.head_read, &g.output_norm);
        self.chonk_read_gpu(gpu, streams.buffer(), n, (n - keep, keep), read, y.buffer_mut())?;
        let (values, width) = if hidden {
            let mut rows = vec![0.0f32; keep * embd];
            gpu.download_f32(y.buffer(), 0, &mut rows)?;
            (rows, embd)
        } else {
            let mut logits = gpu.scratch(keep * c.n_vocab)?;
            self.linear_on_gpu(gpu, &self.output, &g.output, y.buffer(), keep, logits.buffer_mut(), 0, 0)?;
            let mut values = vec![0.0f32; keep * c.n_vocab];
            gpu.download_f32(logits.buffer(), 0, &mut values)?;
            (values, c.n_vocab)
        };
        Ok(values.chunks_exact(width).map(|row| super::super::Logits::from_vec(row.to_vec())).collect())
    }

    /// `Model::chonk_dense` on the GPU, from `h` into `f`.
    #[allow(clippy::too_many_arguments)]
    fn chonk_dense_gpu(
        &self,
        gpu: &Gpu,
        up: &Linear,
        down: &Linear,
        width: usize,
        h: &GpuBuffer,
        f: &mut GpuBuffer,
        n: usize,
    ) -> Result<()> {
        let limit = self.config.nemochonk.as_ref().expect("a nemochonk model").relu_clamp;
        let mut u = gpu.scratch(n * width)?;
        self.linear_on_gpu(gpu, up, &NO_BIAS, h, n, u.buffer_mut(), 0, 0)?;
        steps::relu_sqr_clamped(gpu, u.buffer_mut(), n * width, limit)?;
        self.linear_on_gpu(gpu, down, &NO_BIAS, u.buffer(), n, f, 0, 0)
    }

    /// `Model::chonk_experts` on the GPU, from the feed-forward's input `h` and the router's `routed` into `f`.
    #[allow(clippy::too_many_arguments)]
    fn chonk_experts_gpu(
        &self,
        gpu: &Gpu,
        e: &ChonkExperts,
        ge: &GpuChonkExperts,
        h: &GpuBuffer,
        routed: &GpuBuffer,
        f: &mut GpuBuffer,
        n: usize,
    ) -> Result<()> {
        let c = &self.config;
        let (embd, latent) = (c.n_embd, c.expert_embd());
        let (mut x, mut sum) = (gpu.scratch(n * latent)?, gpu.scratch(n * latent)?);
        self.linear_on_gpu(gpu, &e.latent_down, &NO_BIAS, routed, n, x.buffer_mut(), 0, 0)?;
        // The shared expert, queued before the CPU's part of the experts where they have one.
        let mut shared = gpu.scratch(n * embd)?;
        self.experts_on_gpu(
            gpu,
            &e.router.w,
            None,
            None,
            &e.up_exps,
            &e.down_exps,
            false,
            Some(&e.selection_bias),
            x.buffer(),
            Some(routed),
            sum.buffer_mut(),
            n,
            false,
            Some(&ge.experts),
            &mut || self.chonk_dense_gpu(gpu, &e.up_shexp, &e.down_shexp, c.n_ff_shexp, h, shared.buffer_mut(), n),
        )?;
        gpu.rms_norm(sum.buffer(), 0, x.buffer_mut(), 0, &ge.routed_norm, n, latent, c.eps)?;
        self.linear_on_gpu(gpu, &e.latent_up, &NO_BIAS, x.buffer(), n, f, 0, 0)?;
        gpu.add(f, 0, shared.buffer(), 0, n * embd)?;
        Ok(())
    }

    /// `Model::chonk_delta` on the GPU, from its normed input `h` into `f`; `within`: the tokens before a checkpoint, and the
    /// buffer the block's states after them are copied to.
    #[allow(clippy::too_many_arguments)]
    fn chonk_delta_gpu(
        &self,
        gpu: &Gpu,
        m: &ChonkDelta,
        gm: &GpuDelta,
        h: &GpuBuffer,
        f: &mut GpuBuffer,
        n: usize,
        il: usize,
        kv: &mut kernels::gpu::GpuKv,
        snap: Option<usize>,
        within: Option<(usize, &mut GpuBuffer)>,
    ) -> Result<()> {
        let c = &self.config;
        let ck = c.nemochonk.as_ref().expect("a nemochonk model");
        let sizes = ck.delta;
        let (heads, d, vd, updates) = (sizes.heads, sizes.d, sizes.v, sizes.updates);
        let (qw, kw, vw, ch, ow) =
            (heads * d, heads * d * updates, heads * vd * updates, ck.conv_channels(), heads * vd);
        // Q, K and V side by side.
        let mut mixed = gpu.scratch(n * ch)?;
        for (l, width, at) in [(&m.q, qw, 0), (&m.k, kw, qw), (&m.v, vw, qw + kw)] {
            let mut part = gpu.scratch(n * width)?;
            self.linear_on_gpu(gpu, l, &NO_BIAS, h, n, part.buffer_mut(), 0, 0)?;
            gpu.copy_cols(part.buffer(), width, 0, 1, mixed.buffer_mut(), ch, at, width, n, false)?;
        }
        let (conv_at, matrices_at) = kv.saved_offsets();
        let mut within = within;
        if let Some((at, copy)) = &mut within {
            gpu.conv_history_at(mixed.buffer(), &kv.conv[il], copy, conv_at[il], *at - 1, ch, ck.d_conv)?;
        }
        let mut conv = gpu.scratch(n * ch)?;
        let conv_snap = snap.and_then(|first| kv.window.as_mut().map(|w| (&mut w.conv[il], first)));
        gpu.ssm_conv(mixed.buffer(), &mut kv.conv[il], &gm.conv, conv.buffer_mut(), n, ch, ck.d_conv, true, conv_snap)?;
        // Q and every update's K, which lie side by side, normed a head.
        gpu.l2_norm_rows(conv.buffer_mut(), 0, n, heads * (1 + updates), d, ch, 1e-6)?;
        let (mut alpha, mut beta) = (gpu.scratch(n * heads)?, gpu.scratch(n * heads * updates)?);
        self.linear_on_gpu(gpu, &m.alpha, &NO_BIAS, h, n, alpha.buffer_mut(), 0, 0)?;
        self.linear_on_gpu(gpu, &m.beta, &NO_BIAS, h, n, beta.buffer_mut(), 0, 0)?;
        steps::delta_product_gates(gpu, alpha.buffer_mut(), beta.buffer_mut(), &gm.dt_bias, &gm.a, n, sizes)?;
        let mut out = gpu.scratch(n * ow)?;
        let states = snap.and_then(|first| kv.window.as_mut().map(|w| (&mut w.matrices[il], first)));
        let (cb, ab, bb) = (conv.buffer(), alpha.buffer(), beta.buffer());
        let (matrices, done) = (&mut kv.matrices[il], within.as_ref().map_or(0, |w| w.0));
        if let Some((at, copy)) = within {
            steps::delta_product(gpu, cb, ab, bb, matrices, out.buffer_mut(), at, ch, sizes, None, 0)?;
            gpu.copy_f32(matrices, 0, copy, matrices_at[il], heads * d * vd)?;
        }
        steps::delta_product(gpu, cb, ab, bb, matrices, out.buffer_mut(), n - done, ch, sizes, states, done)?;
        // The gate out * silu(attn_gate h), the norm a head with a weight a value, and the output projection.
        let mut gate = gpu.scratch(n * ow)?;
        self.linear_on_gpu(gpu, &m.gate, &NO_BIAS, h, n, gate.buffer_mut(), 0, 0)?;
        gpu.silu_mul(out.buffer_mut(), 0, gate.buffer(), 0, n * ow)?;
        gpu.rms_norm_groups(out.buffer(), 0, gate.buffer_mut(), 0, &gm.norm, n, ow, heads, c.eps)?;
        self.linear_on_gpu(gpu, &m.out, &NO_BIAS, gate.buffer(), n, f, 0, 0)
    }

    /// `Model::chonk_attention` on the GPU, from its normed input `h` into `f`; `runs`: each token's run of cached rows, and
    /// their bounds on the GPU; `keys`: the indexer's.
    #[allow(clippy::too_many_arguments)]
    fn chonk_attention_gpu(
        &self,
        gpu: &Gpu,
        a: &ChonkAttention,
        h: &GpuBuffer,
        f: &mut GpuBuffer,
        (n, start, il): (usize, usize, usize),
        kv: &mut kernels::gpu::GpuKv,
        (ranges, bounds): (&[(usize, usize)], &GpuBuffer),
        keys: &mut Vec<f32>,
    ) -> Result<()> {
        let c = &self.config;
        let shape = c.layers[il];
        let (qw, kvw, d, cached) = (shape.q_width(), shape.kv_width(), shape.d, start + n);
        let (mut q, mut k, mut v) = (gpu.scratch(n * qw)?, gpu.scratch(n * kvw)?, gpu.scratch(n * kvw)?);
        self.linear_on_gpu(gpu, &a.q, &NO_BIAS, h, n, q.buffer_mut(), 0, 0)?;
        self.linear_on_gpu(gpu, &a.k, &NO_BIAS, h, n, k.buffer_mut(), 0, 0)?;
        self.linear_on_gpu(gpu, &a.v, &NO_BIAS, h, n, v.buffer_mut(), 0, 0)?;
        gpu.kv_store2(k.buffer(), v.buffer(), &mut kv.k[il], &mut kv.v[il], start * kvw, n * kvw)?;
        let mut h_cpu = vec![0.0f32; n * c.n_embd];
        gpu.download_f32(h, 0, &mut h_cpu)?;
        let keep = self.chonk_choose(a, &h_cpu, n, keys)?;
        let fast = self.precision == crate::model::Precision::Fast;
        let scale = 1.0 / (d as f32).sqrt();
        let mut att = gpu.scratch(n * qw)?;
        match keep {
            Some(keep) if fast && cfg!(feature = "cuda") => {
                let rows = (&kv.k[il], &kv.v[il]);
                self.attend_gathered_gpu(gpu, q.buffer(), rows, att.buffer_mut(), (il, cached), &keep, scale)?;
            }
            // The exact mode on the CPU, from the cache copied down: the sums follow each row's place in the cache. Both
            // modes on an Apple GPU, where the fast mode is the CPU's bits too (`Model::qsa_attention_gpu`).
            Some(keep) => {
                let mut q_cpu = vec![0.0f32; n * qw];
                gpu.download_f32(q.buffer(), 0, &mut q_cpu)?;
                let halves = |buffer: &GpuBuffer| -> Result<Vec<half::f16>> {
                    let mut bytes = vec![0u8; 2 * cached * kvw];
                    crate::kernels::gpu::download_bytes(gpu, buffer, 0, &mut bytes)?;
                    Ok(bytes.as_chunks::<2>().0.iter().map(|&b| half::f16::from_le_bytes(b)).collect())
                };
                let (keys, values) = (halves(&kv.k[il])?, halves(&kv.v[il])?);
                gpu.upload_f32(&self.attend_rows(&q_cpu, (&keys, &values), il, &keep, scale), att.buffer_mut(), 0)?;
            }
            None => {
                let (kc, vc, heads) = (&kv.k[il], &kv.v[il], (shape.n_head, shape.n_head_kv));
                gpu.attention(
                    q.buffer(),
                    0,
                    kc,
                    vc,
                    ranges,
                    bounds,
                    0,
                    att.buffer_mut(),
                    0,
                    heads.0,
                    heads.1,
                    d,
                    scale,
                    fast,
                    None,
                    Default::default(),
                )?;
            }
        }
        self.linear_on_gpu(gpu, &a.out, &NO_BIAS, att.buffer(), n, f, 0, 0)
    }
}
