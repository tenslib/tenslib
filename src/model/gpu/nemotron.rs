//! # nemotron_h_moe's pass on the GPU
//!
//! [`Model::forward_nemotron`]'s steps (`model::nemotron_h`) with the activations in GPU memory, in the same order,
//! each step giving the bits of the CPU code it replaces, so the logits are the CPU's in the exact mode:
//!
//! - a Mamba-2 block: the input projection, its z and its convolution input lifted out (`copy_cols`), the
//!   convolution (`ssm_conv`, then `bias_silu`), the scan with its skip (`mamba2_scan`), the gate (`silu_mul`), the
//!   grouped norm (`rms_norm_groups`) and the output projection;
//! - an attention block: Q, K and V as they come from the projections (no RoPE), K and V stored, the attention of
//!   the main pass (`Gpu::attention`), the output projection;
//! - a feed-forward block: the experts on the device that holds their weights ([`Model::experts_on_gpu`], relu2 as
//!   their activation), and the shared expert.
//!
//! The cache keeps the attention blocks' keys and values (F16, or quantised as in `forward_gpu`) and the Mamba-2 blocks' convolution
//! histories and states in GPU memory; the states are each head's CPU state transposed (`Gpu::mamba2_scan`). Where
//! a speculative check keeps the states after each token (`GpuKv::window_slot`), the convolution writes its
//! histories and the scan runs a token at a time, its state copied after each.

use super::*;
use crate::kernels::gpu::GpuVec;
use crate::model::nemotron_h::{NemotronLayer, NemotronQkv, NemotronWeights};

/// A Mamba-2 block's small tensors on the GPU.
#[derive(Debug)]
struct GpuMamba {
    in_proj: GpuLinear,
    out: GpuLinear,
    conv: GpuVec,
    conv_bias: Option<GpuVec>,
    dt_bias: GpuVec,
    a: GpuVec,
    d: GpuVec,
    norm: GpuVec,
}

/// A block's sublayer on the GPU, beside the matrices its [`NemotronLayer`] holds.
#[derive(Debug)]
enum GpuLayer {
    Mamba(Box<GpuMamba>),
    /// Q, K and V (or the fused projection), then the output projection with its bias.
    Attention(Vec<GpuLinear>),
    Experts(Box<GpuExpertsBlock>),
    /// `ffn_up` and `ffn_down`, with their biases.
    Dense([GpuLinear; 2]),
}

/// A feed-forward block's small vectors: the experts' and the shared expert's biases.
#[derive(Debug)]
struct GpuExpertsBlock {
    experts: GpuExperts,
    up_shexp: GpuLinear,
    down_shexp: GpuLinear,
}

/// One block on the GPU: its norm and its sublayer.
#[derive(Debug)]
struct GpuBlock {
    norm: GpuVec,
    layer: GpuLayer,
}

/// nemotron_h_moe's small tensors on the GPU, beside [`GpuForward`]'s output norm and output.
#[derive(Debug)]
pub(super) struct GpuNemotron {
    blocks: Vec<GpuBlock>,
}

impl GpuNemotron {
    /// Copies the small tensors of `w` to `gpu`, with a store of experts for each block `store` gives one; None where they
    /// do not fit.
    pub(super) fn new(
        w: &NemotronWeights,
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
        macro_rules! fit_optional {
            ($values:expr) => {
                match $values {
                    Some(v) => Some(fit!(v)),
                    None => None,
                }
            };
        }
        macro_rules! linear {
            ($l:expr) => {
                GpuLinear { bias: fit_optional!(&$l.bias) }
            };
        }
        let mut blocks = Vec::with_capacity(w.blocks.len());
        for b in &w.blocks {
            let layer = match &b.layer {
                NemotronLayer::Mamba(m) => GpuLayer::Mamba(Box::new(GpuMamba {
                    in_proj: linear!(m.in_proj),
                    out: linear!(m.out),
                    conv: fit!(&m.conv),
                    conv_bias: fit_optional!(&m.conv_bias),
                    dt_bias: fit!(&m.dt_bias),
                    a: fit!(&m.a),
                    d: fit!(&m.d),
                    norm: fit!(&m.norm),
                })),
                NemotronLayer::Attention(a) => {
                    let mut linears = Vec::with_capacity(4);
                    match &a.qkv {
                        NemotronQkv::Separate(qkv) => {
                            for l in qkv.iter() {
                                linears.push(linear!(l));
                            }
                        }
                        NemotronQkv::Fused(l) => linears.push(linear!(l)),
                    }
                    linears.push(linear!(a.out));
                    GpuLayer::Attention(linears)
                }
                NemotronLayer::Experts(e) => GpuLayer::Experts(Box::new(GpuExpertsBlock {
                    experts: GpuExperts {
                        bias: Some(fit!(&e.selection_bias)),
                        gate_scales: None,
                        up_scales: fit_optional!(&e.up_exps.scale),
                        down_scales: fit_optional!(&e.down_exps.scale),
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
                    up_shexp: linear!(e.up_shexp),
                    down_shexp: linear!(e.down_shexp),
                })),
                NemotronLayer::Dense(ud) => GpuLayer::Dense([linear!(ud[0]), linear!(ud[1])]),
            };
            blocks.push(GpuBlock { norm: fit!(&b.norm), layer });
        }
        Ok(Some(GpuNemotron { blocks }))
    }

    /// The experts' small tensors of every block that has them.
    #[cfg(feature = "cuda")]
    pub(super) fn experts(&self) -> impl Iterator<Item = &GpuExperts> {
        self.blocks.iter().filter_map(|b| match &b.layer {
            GpuLayer::Experts(e) => Some(&e.experts),
            _ => None,
        })
    }
}

impl Model {
    /// [`Model::forward_nemotron`] on the GPU, with the cache there: the logits of the last `keep` rows, or with
    /// `hidden` their rows after the output norm. With `by_block`, its parts each through a block before any goes on to the
    /// next (`by_block.rs`); no rows where it was stopped.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_nemotron_gpu(
        &self,
        g: &GpuForward,
        gn: &GpuNemotron,
        w: &NemotronWeights,
        tokens: &[u32],
        start: usize,
        cache: &KvCache,
        keep: usize,
        hidden: bool,
        by_block: Option<&ByBlock<'_>>,
    ) -> Result<Vec<super::super::Logits>> {
        let n = tokens.len();
        let mut kv = cache.gpu_kv().ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: "the GPU forward pass needs a KV cache in GPU memory".into(),
        })?;
        // A cache emptied since the last call starts its states from zero.
        if kv.stale {
            kv.zero_recurrent()?;
            kv.stale = false;
        }
        let kv = &mut *kv;
        // A checkpoint inside this call (`KvCache::checkpoint_within`): the tokens before it as a call of their own,
        // the states copied, then the rest, as the two calls of a prompt cut there would run (`Session`). Where the
        // logits asked for reach before it, the call is not cut and no checkpoint is made.
        let split = kv.within.take().filter(|&p| p > start && p < start + n).map(|p| p - start);
        if let Some(b) = by_block {
            let mut made = match split {
                Some(_) => kv.checkpoint_buffer()?,
                None => None,
            };
            let split = split.filter(|_| made.is_some());
            let parts = b.parts_cut_at(split);
            let copy = split.zip(made.as_mut().map(|m| &mut m.0));
            kv.window_slot(0, usize::MAX);
            let rows =
                self.nemotron_parts_gpu(g, gn, w, kv, tokens, start, cache, keep, hidden, &parts, Some(b), copy)?;
            if let (Some(at), Some((copy, reservation)), false) = (split, made, rows.is_empty()) {
                kv.made = Some((start + at, kv.saved(copy, reservation)));
            }
            return Ok(rows);
        }
        if let Some(at) = split.filter(|&at| keep <= n - at) {
            // A call cut for a checkpoint keeps no window of states (it closes the window), as in `forward_gpu`.
            kv.window_slot(0, usize::MAX);
            let (before, rest) = tokens.split_at(at);
            self.nemotron_parts_gpu(g, gn, w, kv, before, start, cache, 0, false, &[(0, at)], None, None)?;
            kv.made = Some((start + at, kv.save_recurrent()?));
            let parts = [(0, n - at)];
            return self.nemotron_parts_gpu(g, gn, w, kv, rest, start + at, cache, keep, hidden, &parts, None, None);
        }
        self.nemotron_parts_gpu(g, gn, w, kv, tokens, start, cache, keep, hidden, &[(0, n)], None, None)
    }

    /// The blocks of [`Model::forward_nemotron_gpu`]: `tokens` at positions `start ..`, which the cache's positions
    /// hold already, in `parts` (first token, tokens), more than one only `by_block`. `split`: a checkpoint's place among
    /// the tokens, where a part begins, and the buffer the states are copied to.
    #[allow(clippy::too_many_arguments)]
    fn nemotron_parts_gpu(
        &self,
        g: &GpuForward,
        gn: &GpuNemotron,
        w: &NemotronWeights,
        kv: &mut kernels::gpu::GpuKv,
        tokens: &[u32],
        start: usize,
        cache: &KvCache,
        keep: usize,
        hidden: bool,
        parts: &[(usize, usize)],
        by_block: Option<&ByBlock<'_>>,
        mut split: Option<(usize, &mut crate::kernels::gpu::GpuBuffer)>,
    ) -> Result<Vec<super::super::Logits>> {
        let c = &self.config;
        let gpu = &*g.gpu;
        let embd = c.n_embd;
        // Each part's x, and its attention blocks' runs of cached positions with their bounds, as in `forward_gpu`.
        let mut all = Vec::with_capacity(parts.len());
        for &(first, n) in parts {
            let mut x = gpu.scratch(n * embd)?;
            gpu.decode_rows(&self.token_embd, &tokens[first..first + n], x.buffer_mut(), 0)?;
            let at = start + first;
            let ranges: Vec<(usize, usize)> = super::visible_runs(cache.positions(), at..at + n, None, None)?;
            let bounds: Vec<f32> = Gpu::attention_bounds(&ranges)?.into_iter().map(f32::from_bits).collect();
            let mut cs = gpu.scratch(bounds.len().max(1))?;
            gpu.upload_f32(&bounds, cs.buffer_mut(), 0)?;
            all.push((first, n, x, ranges, cs));
        }
        // Where a speculative check keeps the states after each token: the first slot of this call's (none of a prompt read
        // block by block, for which the caller closed the window).
        let snap = if by_block.is_some() { None } else { kv.window_slot(start, tokens.len()) };
        let widest = parts.iter().map(|p| p.1).max().unwrap_or(0);
        let (mut h, mut f) = (gpu.scratch(widest * embd)?, gpu.scratch(widest * embd)?);
        for (il, (b, gb)) in w.blocks.iter().zip(&gn.blocks).enumerate() {
            if let Some(b) = by_block {
                #[cfg(feature = "cuda")]
                if let Some(s) = &g.streaming {
                    s.next_block(&g.gpu, (b.keep, b.spare))?;
                }
                if b.stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok(Vec::new());
                }
            }
            for (first, n, x, ranges, cs) in &mut all {
                let (n, start) = (*n, start + *first);
                if let Some((at, copy)) = &mut split
                    && *at == *first
                {
                    // The states as the parts before the checkpoint left them.
                    let (conv_at, matrices_at) = kv.saved_offsets();
                    for (state, to) in [(&kv.conv[il], conv_at[il]), (&kv.matrices[il], matrices_at[il])] {
                        if !state.is_empty() {
                            gpu.copy_f32(state, 0, copy, to, state.len() / 4)?;
                        }
                    }
                }
                gpu.rms_norm(x.buffer(), 0, h.buffer_mut(), 0, &gb.norm, n, embd, c.eps)?;
                match (&b.layer, &gb.layer) {
                    (NemotronLayer::Mamba(m), GpuLayer::Mamba(gm)) => {
                        self.nemotron_mamba_gpu(gpu, m, gm, h.buffer(), f.buffer_mut(), n, il, kv, snap)?;
                    }
                    (NemotronLayer::Attention(a), GpuLayer::Attention(gl)) => {
                        let shape = c.layers[il];
                        let (qw, kvw) = (shape.q_width(), shape.kv_width());
                        let (mut q, mut k, mut v) =
                            (gpu.scratch(n * qw)?, gpu.scratch(n * kvw)?, gpu.scratch(n * kvw)?);
                        match &a.qkv {
                            NemotronQkv::Separate(qkv) => {
                                self.linear_on_gpu(gpu, &qkv[0], &gl[0], h.buffer(), n, q.buffer_mut(), 0, 0)?;
                                self.linear_on_gpu(gpu, &qkv[1], &gl[1], h.buffer(), n, k.buffer_mut(), 0, 0)?;
                                self.linear_on_gpu(gpu, &qkv[2], &gl[2], h.buffer(), n, v.buffer_mut(), 0, 0)?;
                            }
                            NemotronQkv::Fused(l) => {
                                let width = qw + 2 * kvw;
                                let mut all = gpu.scratch(n * width)?;
                                self.linear_on_gpu(gpu, l, &gl[0], h.buffer(), n, all.buffer_mut(), 0, 0)?;
                                gpu.copy_cols(all.buffer(), width, 0, 1, q.buffer_mut(), qw, 0, qw, n, false)?;
                                gpu.copy_cols(all.buffer(), width, qw, 1, k.buffer_mut(), kvw, 0, kvw, n, false)?;
                                gpu.copy_cols(all.buffer(), width, qw + kvw, 1, v.buffer_mut(), kvw, 0, kvw, n, false)?;
                            }
                        }
                        // A quantised cache as in `forward_gpu`: Q and K rotated (a Hadamard transform of each head's
                        // chunks), V before it is stored and the output back; stored as blocks of 32, read back as F16
                        // for the attention unless the decode kernels read the blocks themselves.
                        // UPSTREAM llama.cpp a9d9b7e28652 src/llama-graph.cpp llm_graph_context::build_attn
                        let d = shape.d;
                        let (kt, vt) = kv.types;
                        let (rot_k, rot_v) = (kt.rotation(d, true), vt.rotation(d, false));
                        if rot_k > 0 {
                            gpu.fwht(q.buffer_mut(), 0, n * qw, rot_k)?;
                            gpu.fwht(k.buffer_mut(), 0, n * kvw, rot_k)?;
                        }
                        if rot_v > 0 {
                            gpu.fwht(v.buffer_mut(), 0, n * kvw, rot_v)?;
                        }
                        let (kd, vd) = (&mut kv.k[il], &mut kv.v[il]);
                        if kt.is_quantised() || vt.is_quantised() {
                            for (x, dst, ty) in [(k.buffer(), kd, kt), (v.buffer(), vd, vt)] {
                                if ty.is_quantised() {
                                    gpu.kv_store_quant(x, dst, start, n, kvw, ty)?;
                                } else {
                                    gpu.kv_store(x, 0, dst, start * kvw, n * kvw)?;
                                }
                            }
                        } else {
                            gpu.kv_store2(k.buffer(), v.buffer(), kd, vd, start * kvw, n * kvw)?;
                        }
                        let kq_scale =
                            if c.attention_scale != 0.0 { c.attention_scale } else { 1.0 / (d as f64).sqrt() as f32 };
                        let cached = ranges.iter().map(|&(_, hi)| hi).max().unwrap_or(0);
                        // Only the rows from the least start of the runs on are converted (`kv_dequant_half`).
                        let first = ranges.iter().filter(|&&(lo, hi)| lo < hi).map(|&(lo, _)| lo).min().unwrap_or(0);
                        let fast = self.precision == crate::model::Precision::Fast;
                        let group = shape.n_head / shape.n_head_kv.max(1);
                        let direct = kt.is_quantised() && kt == vt && Gpu::reads_quantised(fast, n, d, group);
                        let k_half = if kt.is_quantised() && !direct {
                            Some(gpu.kv_dequant_half(&kv.k[il], first, cached, kvw, kt)?)
                        } else {
                            None
                        };
                        let v_half = if vt.is_quantised() && !direct {
                            Some(gpu.kv_dequant_half(&kv.v[il], first, cached, kvw, vt)?)
                        } else {
                            None
                        };
                        let mut att = gpu.scratch(n * qw)?;
                        gpu.attention(
                            q.buffer(),
                            0,
                            k_half.as_ref().map_or(&kv.k[il], |b| b.buffer()),
                            v_half.as_ref().map_or(&kv.v[il], |b| b.buffer()),
                            ranges,
                            cs.buffer(),
                            0,
                            att.buffer_mut(),
                            0,
                            shape.n_head,
                            shape.n_head_kv,
                            d,
                            kq_scale,
                            fast,
                            None,
                            if direct { kt } else { Default::default() },
                        )?;
                        if rot_v > 0 {
                            gpu.fwht(att.buffer_mut(), 0, n * qw, rot_v)?;
                        }
                        let out = gl.last().expect("an attention block's output projection");
                        self.linear_on_gpu(gpu, &a.out, out, att.buffer(), n, f.buffer_mut(), 0, 0)?;
                    }
                    (NemotronLayer::Experts(e), GpuLayer::Experts(ge)) => {
                        let GpuExpertsBlock { experts, up_shexp, down_shexp } = &**ge;
                        self.experts_on_gpu(
                            gpu,
                            &e.router.w,
                            None,
                            None,
                            &e.up_exps,
                            &e.down_exps,
                            false,
                            Some(&e.selection_bias),
                            h.buffer(),
                            None,
                            f.buffer_mut(),
                            n,
                            false,
                            Some(experts),
                            &mut || Ok(()),
                        )?;
                        // The shared expert, added after the routed experts' sum, as `Model::nemotron_ffn`.
                        let sh = c.n_ff_shexp;
                        let mut u = gpu.scratch(n * sh)?;
                        self.linear_on_gpu(gpu, &e.up_shexp, up_shexp, h.buffer(), n, u.buffer_mut(), 0, 0)?;
                        gpu.relu_sqr(u.buffer_mut(), n * sh)?;
                        let mut s = gpu.scratch(n * embd)?;
                        self.linear_on_gpu(gpu, &e.down_shexp, down_shexp, u.buffer(), n, s.buffer_mut(), 0, 0)?;
                        gpu.add(f.buffer_mut(), 0, s.buffer(), 0, n * embd)?;
                    }
                    (NemotronLayer::Dense(ud), GpuLayer::Dense([gu, gd])) => {
                        let ff = c.layers[il].n_ff;
                        let mut u = gpu.scratch(n * ff)?;
                        self.linear_on_gpu(gpu, &ud[0], gu, h.buffer(), n, u.buffer_mut(), 0, 0)?;
                        gpu.relu_sqr(u.buffer_mut(), n * ff)?;
                        self.linear_on_gpu(gpu, &ud[1], gd, u.buffer(), n, f.buffer_mut(), 0, 0)?;
                    }
                    _ => unreachable!("GpuNemotron::new copies each block as the weights have it"),
                }
                gpu.add(x.buffer_mut(), 0, f.buffer(), 0, n * embd)?;
            }
        }
        // No rows asked for (the first part of a call cut for a checkpoint): nothing more to compute.
        if keep == 0 {
            return Ok(Vec::new());
        }
        // The rows asked for are the last part's (a session asks a prompt's last row alone).
        let (_, n, x, ..) = all.pop().expect("a call has tokens");
        if keep > n {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{keep} rows asked of a prompt whose last part has {n}"),
            });
        }
        let first = n - keep;
        let mut y = gpu.scratch(keep * embd)?;
        gpu.rms_norm(x.buffer(), first * embd, y.buffer_mut(), 0, &g.output_norm, keep, embd, c.eps)?;
        if hidden {
            let mut rows = vec![0.0f32; keep * embd];
            gpu.download_f32(y.buffer(), 0, &mut rows)?;
            return Ok(rows.chunks_exact(embd).map(|row| super::super::Logits::from_vec(row.to_vec())).collect());
        }
        let mut logits = gpu.scratch(keep * c.n_vocab)?;
        self.linear_on_gpu(gpu, &self.output, &g.output, y.buffer(), keep, logits.buffer_mut(), 0, 0)?;
        let mut values = vec![0.0f32; keep * c.n_vocab];
        gpu.download_f32(logits.buffer(), 0, &mut values)?;
        Ok(values.chunks_exact(c.n_vocab).map(|row| super::super::Logits::from_vec(row.to_vec())).collect())
    }

    /// A Mamba-2 block on the GPU, from its normed input `h` into `f`, as `Model::nemotron_mamba`.
    #[allow(clippy::too_many_arguments)]
    fn nemotron_mamba_gpu(
        &self,
        gpu: &Gpu,
        m: &crate::model::nemotron_h::NemotronMamba,
        gm: &GpuMamba,
        h: &crate::kernels::gpu::GpuBuffer,
        f: &mut crate::kernels::gpu::GpuBuffer,
        n: usize,
        il: usize,
        kv: &mut kernels::gpu::GpuKv,
        snap: Option<usize>,
    ) -> Result<()> {
        let c = &self.config;
        let nm = c.nemotron.as_ref().expect("a nemotron_h_moe model has its sizes");
        let (di, groups, ns, heads) = (nm.d_inner, nm.n_group, nm.d_state, nm.n_ssm_head);
        let (ch, p) = (nm.conv_channels(), nm.head_size());
        let zw = di + ch + heads;
        let mut zx = gpu.scratch(n * zw)?;
        self.linear_on_gpu(gpu, &m.in_proj, &gm.in_proj, h, n, zx.buffer_mut(), 0, 0)?;
        let (mut z, mut xbc) = (gpu.scratch(n * di)?, gpu.scratch(n * ch)?);
        gpu.copy_cols(zx.buffer(), zw, 0, 1, z.buffer_mut(), di, 0, di, n, false)?;
        gpu.copy_cols(zx.buffer(), zw, di, 1, xbc.buffer_mut(), ch, 0, ch, n, false)?;
        // The convolution, then its bias and silu (silu in the convolution where there is no bias).
        let mut conv = gpu.scratch(n * ch)?;
        let conv_snap = snap.and_then(|first| kv.window.as_mut().map(|w| (&mut w.conv[il], first)));
        let silu = gm.conv_bias.is_none();
        gpu.ssm_conv(xbc.buffer(), &mut kv.conv[il], &gm.conv, conv.buffer_mut(), n, ch, nm.d_conv, silu, conv_snap)?;
        if let Some(bias) = &gm.conv_bias {
            gpu.bias_silu(conv.buffer_mut(), bias, ch, n * ch)?;
        }
        // The scan and its skip; a token at a time where the state after each is kept.
        let mut y = gpu.scratch(n * di)?;
        let sizes = (heads, p, groups, ns);
        let (cb, zb) = (conv.buffer(), zx.buffer());
        let state_len = di * ns;
        match snap {
            Some(first) => {
                for t in 0..n {
                    let state = &mut kv.matrices[il];
                    gpu.mamba2_scan(
                        cb,
                        zb,
                        &gm.dt_bias,
                        &gm.a,
                        &gm.d,
                        state,
                        y.buffer_mut(),
                        1,
                        sizes,
                        ch,
                        zw,
                        di + ch,
                        t,
                    )?;
                    if let Some(w) = kv.window.as_mut() {
                        gpu.copy_f32(&kv.matrices[il], 0, &mut w.matrices[il], (first + t) * state_len, state_len)?;
                    }
                }
            }
            None => {
                let state = &mut kv.matrices[il];
                gpu.mamba2_scan(
                    cb,
                    zb,
                    &gm.dt_bias,
                    &gm.a,
                    &gm.d,
                    state,
                    y.buffer_mut(),
                    n,
                    sizes,
                    ch,
                    zw,
                    di + ch,
                    0,
                )?;
            }
        }
        // The gate y * silu(z) (the CPU's silu(z) * y, the same product), the grouped norm, the output projection.
        gpu.silu_mul(y.buffer_mut(), 0, z.buffer(), 0, n * di)?;
        let mut yn = gpu.scratch(n * di)?;
        gpu.rms_norm_groups(y.buffer(), 0, yn.buffer_mut(), 0, &gm.norm, n, di, groups, c.eps)?;
        self.linear_on_gpu(gpu, &m.out, &gm.out, yn.buffer(), n, f, 0, 0)
    }
}
