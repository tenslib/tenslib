//! # inkling2_loop's pass on the GPU
//!
//! [`Model::forward_inkling`]'s steps (`model::inkling`) with the activations in GPU memory, in the same order,
//! each kernel giving the bits of the CPU function it replaces (`kernels::cuda::Gpu::ink_*`, tested against those
//! functions in `model::inkling`), so the logits are the CPU's. The experts run where their weights are
//! ([`Model::experts_on_gpu`], with SITU as their activation and the weights' `sum + 1e-20`): on the GPU, or the rows
//! go to the CPU for a block whose experts stayed there, or for a long prompt they are copied in.
//!
//! The depth mixes read normalised states. The CPU normalises every earlier block's stream at each mix; here each is
//! normalised once, when it is pushed, into `states` (the same values), and the current stream into the slot after
//! them before each mix. A later pass of the loop reads the bank of the pass before it, copied out of `states` before
//! the new pass overwrites them.
//!
//! A long prompt whose experts are copied in is read block by block (`by_block.rs`): every part of it, each with its own
//! streams, states and bank ([`Part`]), through a layer visit before any goes on to the next, so that a visit's copies
//! serve all of them. A call is one part.
//!
//! The cache keeps every slot's keys, values and convolution history in GPU memory ([`Gpu::new_kv`] with both), and,
//! where a speculative check opened a window, the histories after each token, to go back past refused proposals.

use super::*;
use crate::kernels::gpu::GpuVec;
use crate::model::inkling::{Controller, InklingWeights, MIX_EPS};

/// One layer's small tensors on the GPU (the matrices hold their own).
#[derive(Debug)]
struct GpuInklingLayer {
    norms: Vec<GpuVec>,
    q_clip: GpuVec,
    rel_bias: GpuVec,
    rel_clip: GpuVec,
    k_conv: GpuVec,
    v_conv: GpuVec,
    post_conv: GpuVec,
    ffn_post_conv: GpuVec,
    attn_res_query: Option<GpuVec>,
    ffn_res_query: GpuVec,
    ffn_norm: GpuVec,
    msg_query: Option<GpuVec>,
    /// The experts' selection bias and per-expert scales, for routing and running them on the GPU.
    experts: GpuExperts,
}

/// inkling2_loop's small tensors on the GPU, beside [`GpuForward`]'s output norm and output.
#[derive(Debug)]
pub(super) struct GpuInkling {
    embd_norm: GpuVec,
    output_res_query: GpuVec,
    layers: Vec<GpuInklingLayer>,
    /// Weights of ones, for the norms without a weight: the model width's and each head size's.
    ones: Vec<(usize, GpuVec)>,
    /// A sink of 0 per query head: the attention's extra logit (the sink itself is in the bias).
    zeros: GpuVec,
}

/// The linears' biases: inkling2_loop's have none, which this pass relies on.
const NO_BIAS: GpuLinear = GpuLinear { bias: None };

impl GpuInkling {
    /// Copies the small tensors of `w` to `gpu`, with a store of experts for each layer `store` gives one; None where they
    /// do not fit, or a linear has a bias.
    pub(super) fn new(
        model: &Model,
        w: &InklingWeights,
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
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            let mut linears = vec![&l.q, &l.k, &l.v, &l.out, &l.gate, &l.sink, &l.rel];
            linears.extend(l.k_taps.iter().chain(l.v_taps.iter()));
            if let Some(lp) = &l.looped {
                linears.extend(lp.ctrl.iter().flat_map(|c| [&c.down, &c.gain, &c.forget]));
            }
            if linears.iter().any(|x| x.bias.is_some()) {
                return Ok(None);
            }
            let mut norms = Vec::with_capacity(l.norms.len());
            for norm in &l.norms {
                norms.push(fit!(norm));
            }
            layers.push(GpuInklingLayer {
                norms,
                q_clip: fit!(&l.q_clip),
                rel_bias: fit!(&l.rel_bias),
                rel_clip: fit!(&l.rel_clip),
                k_conv: fit!(&l.k_conv),
                v_conv: fit!(&l.v_conv),
                post_conv: fit!(&l.post_conv),
                ffn_post_conv: fit!(&l.ffn_post_conv),
                attn_res_query: match &l.attn_res_query {
                    Some(q) => Some(fit!(q)),
                    None => None,
                },
                ffn_res_query: fit!(&l.ffn_res_query),
                ffn_norm: fit!(&l.ffn_norm),
                msg_query: match &l.looped {
                    Some(lp) => Some(fit!(&lp.msg_query)),
                    None => None,
                },
                // Each expert's gate and up rows are one tensor, the gate's first, and both take the up scale.
                experts: GpuExperts {
                    bias: match &l.selection_bias {
                        Some(b) => Some(fit!(b)),
                        None => None,
                    },
                    gate_scales: None,
                    up_scales: match &l.gate_up.scale {
                        Some(s) => Some(fit!(s)),
                        None => None,
                    },
                    down_scales: match &l.down.scale {
                        Some(s) => Some(fit!(s)),
                        None => None,
                    },
                    part_scales: match super::part_scales(gpu, &l.gate_up)? {
                        Some(v) => v,
                        None => return Ok(None),
                    },
                    router_bias: None,
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                    #[cfg(feature = "cuda")]
                    cache: store(None, &l.gate_up, &l.down, true)?,
                },
            });
        }
        let c = &model.config;
        let mut widths: Vec<usize> = c.layers.iter().map(|s| s.d).chain([c.n_embd]).collect();
        widths.sort_unstable();
        widths.dedup();
        let mut ones = Vec::with_capacity(widths.len());
        for width in widths {
            ones.push((width, fit!(&vec![1.0; width])));
        }
        let heads = c.layers.iter().map(|s| s.n_head).max().unwrap_or(0);
        Ok(Some(GpuInkling {
            embd_norm: fit!(&w.embd_norm),
            output_res_query: fit!(&w.output_res_query),
            layers,
            ones,
            zeros: fit!(&vec![0.0; heads.max(1)]),
        }))
    }

    /// The experts' small tensors of every layer.
    #[cfg(feature = "cuda")]
    pub(super) fn experts(&self) -> impl Iterator<Item = &GpuExperts> {
        self.layers.iter().map(|l| &l.experts)
    }

    fn ones(&self, width: usize) -> &GpuVec {
        &self.ones.iter().find(|(w, _)| *w == width).expect("a weight of ones for every width used").1
    }
}

/// The normalised streams the depth mixes read: `count` pushed, each `n * n_embd` floats, and room for one more
/// (the current stream's, before a mix).
struct States {
    buffer: crate::kernels::gpu::pool::PooledBuffer,
    count: usize,
    each: usize,
}

/// The tokens that go through the layers together: a call's, or a part of a prompt read block by block.
struct Part {
    /// The first of them among the call's tokens.
    first: usize,
    call: Call,
    /// The stream; none while a layer has it.
    x: Option<crate::kernels::gpu::pool::PooledBuffer>,
    states: States,
    /// Where the layers loop: the stream after the prelude, and how many states were pushed by then.
    prelude: Option<crate::kernels::gpu::pool::PooledBuffer>,
    prelude_count: usize,
    /// What the pass before pushed after the prelude's output, then its final state.
    bank: Option<crate::kernels::gpu::pool::PooledBuffer>,
    bank_count: usize,
}

/// What every layer shares for a part: the tokens' positions and runs on the GPU, and tau.
struct Call {
    n: usize,
    start: usize,
    tau: crate::kernels::gpu::pool::PooledBuffer,
    /// u32 bits: the cached positions, then the tokens', then the runs of full-attention layers, then of window ones.
    positions: crate::kernels::gpu::pool::PooledBuffer,
    pos_at: usize,
    /// (bounds_at, the longest run rounded up to 4, the end of the longest run) for full and for window layers.
    full: (usize, usize, usize),
    window: (usize, usize, usize),
    /// The window slot the states after this call's first token go to (`GpuKv::window_slot`), where one is open.
    snap: Option<usize>,
}

impl Model {
    /// [`Model::forward_inkling`] on the GPU, with the cache there: the logits of the last `keep` rows, or with
    /// `hidden` their rows after the output norm. With `by_block`, its parts each through a layer visit before any goes
    /// on to the next; no rows where it was stopped.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_inkling_gpu(
        &self,
        g: &GpuForward,
        gi: &GpuInkling,
        w: &InklingWeights,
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
        if kv.types.0.is_quantised() || kv.types.1.is_quantised() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "inkling2_loop's GPU pass keeps its keys and values in F16 only".into(),
            });
        }
        // A cache emptied since the last call starts its convolution histories from zero.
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
            // The parts, one of them cut in two where the checkpoint is: every slot's histories are copied when the parts
            // before it have been through.
            let mut made = match split {
                Some(_) => kv.checkpoint_buffer()?,
                None => None,
            };
            let split = split.filter(|_| made.is_some());
            let parts = b.parts_cut_at(split);
            let copy = split.zip(made.as_mut().map(|m| &mut m.0));
            kv.window_slot(0, usize::MAX);
            let rows =
                self.inkling_parts_gpu(g, gi, w, kv, tokens, start, cache, keep, hidden, &parts, Some(b), copy)?;
            if let (Some(at), Some((copy, reservation)), false) = (split, made, rows.is_empty()) {
                kv.made = Some((start + at, kv.saved(copy, reservation)));
            }
            return Ok(rows);
        }
        if let Some(at) = split.filter(|&at| keep <= n - at) {
            // A call cut for a checkpoint keeps no window of states (it closes the window), as in `forward_gpu`.
            kv.window_slot(0, usize::MAX);
            let (before, rest) = tokens.split_at(at);
            self.inkling_parts_gpu(g, gi, w, kv, before, start, cache, 0, false, &[(0, at)], None, None)?;
            kv.made = Some((start + at, kv.save_recurrent()?));
            return self.inkling_parts_gpu(
                g,
                gi,
                w,
                kv,
                rest,
                start + at,
                cache,
                keep,
                hidden,
                &[(0, n - at)],
                None,
                None,
            );
        }
        self.inkling_parts_gpu(g, gi, w, kv, tokens, start, cache, keep, hidden, &[(0, n)], None, None)
    }

    /// The layers of [`Model::forward_inkling_gpu`]: `tokens` at positions `start ..`, which the cache's positions hold
    /// already, in `parts` (first token, tokens), more than one only `by_block`. `split`: a checkpoint's place among the
    /// tokens, where a part begins, and the buffer the histories are copied to.
    #[allow(clippy::too_many_arguments)]
    fn inkling_parts_gpu(
        &self,
        g: &GpuForward,
        gi: &GpuInkling,
        w: &InklingWeights,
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
        let cpos = cache.positions();
        let taps = cache.feature_taps();
        let c = &self.config;
        let k = c.inkling.as_ref().expect("an inkling2_loop model has its hyperparameters");
        let gpu = &*g.gpu;
        let embd = c.n_embd;
        let mut all: Vec<Part> = Vec::with_capacity(parts.len());
        for &(first, n) in parts {
            // Read block by block, no window of states is kept (the caller closed it).
            let snap = if by_block.is_some() { None } else { kv.window_slot(start, n) };
            all.push(self.inkling_part(g, gi, &tokens[first..first + n], first, start + first, cpos, snap)?);
        }
        let widest = parts.iter().map(|p| p.1).max().unwrap_or(0);
        let mut msg = gpu.scratch(if k.loop_count > 1 { 4 * widest * embd } else { 1 })?;
        // The layer visits: the prelude, the core `loop_count` times, the coda.
        let prelude = (0..k.loop_start).map(|ip| (0, ip, ip));
        let core = (0..k.loop_count).flat_map(|pass| (k.loop_start..k.loop_end).map(move |ip| (pass, ip)));
        let core = core.map(|(pass, ip)| (pass, k.slot(pass, ip), ip));
        let coda = (k.loop_end..k.n_layer).map(|ip| (0, ip, ip));
        // A drafter's features (`KvCache::keep_features`), as the CPU pass keeps them: the stream as it enters the
        // layer visits asked for, copied down. (A prompt whose features are kept is not read block by block.)
        let mut kept: Vec<Vec<f32>> = Vec::new();
        for (visit, (pass, slot, ip)) in prelude.chain(core).chain(coda).enumerate() {
            if let Some(b) = by_block {
                #[cfg(feature = "cuda")]
                if let Some(s) = &g.streaming {
                    s.next_block(&g.gpu, (b.keep, b.spare))?;
                }
                if b.stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return Ok(Vec::new());
                }
            }
            let looped = (k.loop_start..k.loop_end).contains(&ip);
            for part in &mut all {
                let n = part.call.n;
                if ip == k.loop_start && looped {
                    self.inkling_pass_begins(gi, part, pass)?;
                }
                // The layer's messages: the bank mixed with loop_msg_query's four queries, four columns a token.
                let has_msg = match (&part.bank, &gi.layers[ip].msg_query) {
                    (Some(bank), Some(query)) if looped && pass > 0 => {
                        let (q, each) = (query.buffer(), n * embd);
                        gpu.ink_mix(bank.buffer(), part.bank_count, each, 0, n, q, 4, embd, msg.buffer_mut())?;
                        true
                    }
                    _ => false,
                };
                if let Some((at, copy)) = &mut split
                    && *at == part.first
                {
                    // The histories as the parts before the checkpoint left them.
                    let state = &kv.conv[slot];
                    gpu.copy_f32(state, 0, copy, kv.saved_offsets().0[slot], state.len() / 4)?;
                }
                let x = part.x.take().expect("a part has its stream between layers");
                if taps.as_ref().is_some_and(|(visits, _)| visits.contains(&visit)) {
                    let mut rows = vec![0.0f32; n * embd];
                    gpu.download_f32(x.buffer(), 0, &mut rows)?;
                    kept.push(rows);
                }
                let m = has_msg.then(|| msg.buffer());
                part.x = Some(self.inkling_layer_gpu(gi, w, kv, slot, ip, x, &mut part.states, &part.call, m)?);
            }
        }
        // What follows reads the last part (a call's only one): the rows asked for are its last.
        let Part { call, x, mut states, .. } = all.pop().expect("a call has tokens");
        let (n, each, x) = (call.n, states.each, x.expect("a part has its stream between layers"));
        if keep > n {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{keep} rows asked of a prompt whose last part has {n}"),
            });
        }
        if let Some((visits, last)) = &taps {
            let mut order: Vec<usize> = (0..visits.len()).collect();
            order.sort_by_key(|&i| visits[i]);
            let mut features = vec![Vec::new(); visits.len()];
            for (rank, &i) in order.iter().enumerate() {
                features[i] = std::mem::take(&mut kept[rank]);
            }
            if *last {
                // The final norm's output for every token: of every row, not of the rows kept alone.
                let mut all = gpu.scratch(each)?;
                self.mix_on_gpu(gi, &mut states, x.buffer(), gi.output_res_query.buffer(), 1, 0, n, all.buffer_mut())?;
                gpu.rms_norm_in_place(all.buffer_mut(), 0, &g.output_norm, n, embd, c.eps)?;
                let mut rows = vec![0.0f32; each];
                gpu.download_f32(all.buffer(), 0, &mut rows)?;
                features.push(rows);
            }
            cache.push_features(&features, &cpos[start..start + n], embd);
        }
        // No rows asked for (the first part of a call cut for a checkpoint): nothing more to compute.
        if keep == 0 {
            return Ok(Vec::new());
        }
        // The output: the blocks mixed with output_res_query, then RMS-normalised with output_norm, for the rows
        // kept.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_output
        let first = n - keep;
        let mut h = gpu.scratch(keep.max(1) * embd)?;
        self.mix_on_gpu(gi, &mut states, x.buffer(), gi.output_res_query.buffer(), 1, first, keep, h.buffer_mut())?;
        gpu.rms_norm_in_place(h.buffer_mut(), 0, &g.output_norm, keep, embd, c.eps)?;
        if hidden {
            let mut rows = vec![0.0f32; keep * embd];
            gpu.download_f32(h.buffer(), 0, &mut rows)?;
            return Ok(rows.chunks_exact(embd).map(|row| super::super::Logits::from_vec(row.to_vec())).collect());
        }
        // The output head (with its scale) gives logits for the unpadded vocabulary only: the padding rows past it
        // are not computed.
        let mut logits = gpu.scratch(keep.max(1) * c.n_vocab)?;
        let mut input = FastInput::new(self, h.buffer(), 0, embd, keep);
        let held = self.weights(&self.output, keep)?;
        let scale = self.output.scale.as_ref().map(|s| s[0]);
        let (rows, buffer) = (c.n_vocab, logits.buffer_mut());
        product_into(gpu, &mut input, &held, 0, rows, buffer, 0, rows, None, scale.is_some(), scale.unwrap_or(1.0))?;
        // With a final soft cap, the logits become softcap * tanh(y / softcap).
        if c.final_logit_softcapping != 0.0 {
            gpu.softcap(logits.buffer_mut(), 0, keep * c.n_vocab, c.final_logit_softcapping)?;
        }
        let mut values = vec![0.0f32; keep * c.n_vocab];
        gpu.download_f32(logits.buffer(), 0, &mut values)?;
        Ok(values.chunks_exact(c.n_vocab).map(|row| super::super::Logits::from_vec(row.to_vec())).collect())
    }

    /// The tokens `tokens` of a call from its token `first` on, at position `start`, before the first layer.
    #[allow(clippy::too_many_arguments)]
    fn inkling_part(
        &self,
        g: &GpuForward,
        gi: &GpuInkling,
        tokens: &[u32],
        first: usize,
        start: usize,
        cpos: &[usize],
        snap: Option<usize>,
    ) -> Result<Part> {
        let c = &self.config;
        let k = c.inkling.as_ref().expect("an inkling2_loop model has its hyperparameters");
        let gpu = &*g.gpu;
        let (embd, n) = (c.n_embd, tokens.len());
        // The token embeddings are RMS-normalised with token_embd_norm before the first layer.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_inputs
        let rows = kernels::rows(&self.token_embd, tokens)?;
        let mut x = gpu.scratch(n * embd)?;
        gpu.upload_f32(&rows, x.buffer_mut(), 0)?;
        gpu.rms_norm_in_place(x.buffer_mut(), 0, &gi.embd_norm, n, embd, c.eps)?;
        // tau as `forward_inkling` computes it: Python's floats, rounded once to f32.
        let pos: Vec<usize> = (start..start + n).collect();
        let tau: Vec<f32> = pos
            .iter()
            .map(|&p| {
                let ln = crate::kernels::math::ln64(((p as f64 + 1.0) / f64::from(k.log_floor)).max(1.0));
                (1.0 + f64::from(k.log_alpha) * ln) as f32
            })
            .collect();
        let mut tau_g = gpu.scratch(n)?;
        gpu.upload_f32(&tau, tau_g.buffer_mut(), 0)?;
        // The positions and each token's run, full-attention layers' and window layers'.
        let full: Vec<(usize, usize)> = super::visible_runs(cpos, pos.iter().copied(), None, None)?;
        let window: Vec<(usize, usize)> = super::visible_runs(cpos, pos.iter().copied(), Some(c.n_swa), None)?;
        let mut ints: Vec<u32> = cpos.iter().map(|&p| u32_bits(p)).collect::<Result<_>>()?;
        let pos_at = ints.len();
        ints.extend(pos.iter().map(|&p| u32_bits(p)).collect::<Result<Vec<_>>>()?);
        let full_at = ints.len();
        ints.extend(kernels::gpu::Gpu::attention_bounds(&full)?);
        let window_at = ints.len();
        ints.extend(kernels::gpu::Gpu::attention_bounds(&window)?);
        let bits: Vec<f32> = ints.iter().map(|&v| f32::from_bits(v)).collect();
        let mut positions = gpu.scratch(bits.len())?;
        gpu.upload_f32(&bits, positions.buffer_mut(), 0)?;
        let runs = |r: &[(usize, usize)], at: usize| {
            let longest = r.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0).max(1).next_multiple_of(4);
            (at, longest, r.iter().map(|&(_, hi)| hi).max().unwrap_or(0))
        };
        let call = Call {
            n,
            start,
            tau: tau_g,
            positions,
            pos_at,
            full: runs(&full, full_at),
            window: runs(&window, window_at),
            snap,
        };
        // Room for every block that is pushed (one per block's first layer), and the current stream; and for the bank,
        // those the core pushes.
        let pushed = |from: usize, to: usize| (from..to).filter(|il| il.is_multiple_of(k.block)).count();
        let each = n * embd;
        let states = States { buffer: gpu.scratch((pushed(0, k.n_layer) + 1) * each)?, count: 0, each };
        let (prelude, bank) = if k.loop_count > 1 {
            (Some(gpu.scratch(each)?), Some(gpu.scratch((pushed(k.loop_start, k.loop_end) + 1) * each)?))
        } else {
            (None, None)
        };
        Ok(Part { first, call, x: Some(x), states, prelude, prelude_count: 0, bank, bank_count: 0 })
    }

    /// Before the core's first layer in pass `pass`: the first keeps the prelude's output; a later one goes back to it, with
    /// what the pass before pushed after the prelude's output, followed by that pass's final state, in the bank.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2-loop.cpp llama_model_inkling2_loop::graph::graph
    fn inkling_pass_begins(&self, gi: &GpuInkling, part: &mut Part, pass: usize) -> Result<()> {
        let gpu = &*self.gpu_forward.as_deref().expect("the GPU pass is on").gpu;
        let (embd, each) = (self.config.n_embd, part.states.each);
        let (Some(prelude), Some(bank)) = (&mut part.prelude, &mut part.bank) else { return Ok(()) };
        let x = part.x.as_mut().expect("a part has its stream between layers");
        if pass == 0 {
            gpu.copy_f32(x.buffer(), 0, prelude.buffer_mut(), 0, each)?;
            part.prelude_count = part.states.count;
            return Ok(());
        }
        let banked = part.states.count - (part.prelude_count + 1);
        let from = (part.prelude_count + 1) * each;
        gpu.copy_f32(part.states.buffer.buffer(), from, bank.buffer_mut(), 0, banked * each)?;
        // The bank ends with the previous pass's final state, normalised as `mix` normalises.
        gpu.rms_norm(x.buffer(), 0, bank.buffer_mut(), banked * each, gi.ones(embd), part.call.n, embd, MIX_EPS)?;
        part.bank_count = banked + 1;
        gpu.copy_f32(prelude.buffer(), 0, x.buffer_mut(), 0, each)?;
        part.states.count = part.prelude_count;
        Ok(())
    }

    /// `mix(blocks, cur, query)` for the rows `t0 .. t0 + rows` into `out` (`nq` columns of `rows` rows): the current
    /// stream normalised into the slot after the pushed ones, then [`Gpu::ink_mix`] over all of them.
    #[allow(clippy::too_many_arguments)]
    fn mix_on_gpu(
        &self,
        gi: &GpuInkling,
        states: &mut States,
        cur: &crate::kernels::gpu::GpuBuffer,
        query: &crate::kernels::gpu::GpuBuffer,
        nq: usize,
        t0: usize,
        rows: usize,
        out: &mut crate::kernels::gpu::GpuBuffer,
    ) -> Result<()> {
        let gpu = &*self.gpu_forward.as_deref().expect("the GPU pass is on").gpu;
        let embd = self.config.n_embd;
        let n = states.each / embd;
        let at = states.count * states.each;
        gpu.rms_norm(cur, 0, states.buffer.buffer_mut(), at, gi.ones(embd), n, embd, MIX_EPS)?;
        gpu.ink_mix(states.buffer.buffer(), states.count + 1, states.each, t0, rows, query, nq, embd, out)
    }

    /// `control(cur, msg, c)` on the GPU, `msg` from element `msg_at`: (1 - forget) * cur + gain * msg, where
    /// forget and gain are tanh of low-rank projections of the RMS-normalised cur and msg side by side.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::control
    fn control_on_gpu(
        &self,
        gi: &GpuInkling,
        cur: &crate::kernels::gpu::GpuBuffer,
        msg: &crate::kernels::gpu::GpuBuffer,
        msg_at: usize,
        ctrl: &Controller,
        n: usize,
    ) -> Result<crate::kernels::gpu::pool::PooledBuffer> {
        let gpu = &*self.gpu_forward.as_deref().expect("the GPU pass is on").gpu;
        let embd = self.config.n_embd;
        let (mut rc, mut rm) = (gpu.scratch(n * embd)?, gpu.scratch(n * embd)?);
        gpu.rms_norm(cur, 0, rc.buffer_mut(), 0, gi.ones(embd), n, embd, MIX_EPS)?;
        gpu.rms_norm(msg, msg_at, rm.buffer_mut(), 0, gi.ones(embd), n, embd, MIX_EPS)?;
        let mut joined = gpu.scratch(n * 2 * embd)?;
        gpu.copy_cols(rc.buffer(), embd, 0, 1, joined.buffer_mut(), 2 * embd, 0, embd, n, false)?;
        gpu.copy_cols(rm.buffer(), embd, 0, 1, joined.buffer_mut(), 2 * embd, embd, embd, n, false)?;
        let rank = ctrl.down.w.rows();
        let mut g = gpu.scratch(n * rank)?;
        self.linear_on_gpu(gpu, &ctrl.down, &NO_BIAS, joined.buffer(), n, g.buffer_mut(), 0, 0)?;
        let (mut gain, mut forget) = (gpu.scratch(n * embd)?, gpu.scratch(n * embd)?);
        self.linear_on_gpu(gpu, &ctrl.gain, &NO_BIAS, g.buffer(), n, gain.buffer_mut(), 0, 0)?;
        self.linear_on_gpu(gpu, &ctrl.forget, &NO_BIAS, g.buffer(), n, forget.buffer_mut(), 0, 0)?;
        gpu.ink_control(forget.buffer_mut(), cur, gain.buffer(), msg, msg_at, n * embd)?;
        Ok(forget)
    }

    /// `layer(slot, ip, x, blocks, pos, tau, kv, msg)` on the GPU (`Model::inkling_layer`): physical layer `ip` with
    /// its keys, values and convolution histories in cache slot `slot`; `msg` the four columns of a later pass's
    /// messages.
    #[allow(clippy::too_many_arguments)]
    fn inkling_layer_gpu(
        &self,
        gi: &GpuInkling,
        w: &InklingWeights,
        kv: &mut kernels::gpu::GpuKv,
        slot: usize,
        ip: usize,
        mut x: crate::kernels::gpu::pool::PooledBuffer,
        states: &mut States,
        call: &Call,
        msg: Option<&crate::kernels::gpu::GpuBuffer>,
    ) -> Result<crate::kernels::gpu::pool::PooledBuffer> {
        let c = &self.config;
        let k = c.inkling.as_ref().expect("an inkling2_loop model has its hyperparameters");
        let gpu = &*self.gpu_forward.as_deref().expect("the GPU pass is on").gpu;
        let (l, gl, shape) = (&w.layers[ip], &gi.layers[ip], c.layers[ip]);
        let (embd, n, nc) = (c.n_embd, call.n, k.n_conv);
        let (nh, nkv, dh, nr) = (shape.n_head, shape.n_head_kv, shape.d, k.n_rel);
        let kvw = nkv * dh;
        let each = n * embd;
        let looped = msg.zip(l.looped.as_ref());
        // Layer 0 takes the normalised embeddings as its Q, K and V input. Every later layer mixes the blocks pushed
        // so far into its inputs: a window layer with one query, shared by Q, K and V, a full layer with three.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_layer
        let mut ins: Vec<crate::kernels::gpu::pool::PooledBuffer> = Vec::with_capacity(3);
        match &gl.attn_res_query {
            Some(query) => {
                let nq = query.len() / embd;
                let mut m = gpu.scratch(nq * each)?;
                self.mix_on_gpu(gi, states, x.buffer(), query.buffer(), nq, 0, n, m.buffer_mut())?;
                for j in 0..3 {
                    let mut input = gpu.scratch(each)?;
                    gpu.copy_f32(m.buffer(), if l.swa { 0 } else { j * each }, input.buffer_mut(), 0, each)?;
                    ins.push(input);
                }
            }
            None => {
                for _ in 0..3 {
                    let mut input = gpu.scratch(each)?;
                    gpu.copy_f32(x.buffer(), 0, input.buffer_mut(), 0, each)?;
                    ins.push(input);
                }
            }
        }
        if let Some((msg, lp)) = looped {
            // In a later pass the messages are fed into the Q, K and V inputs.
            for (j, input) in ins.iter_mut().enumerate() {
                *input = self.control_on_gpu(gi, input.buffer(), msg, j * each, &lp.ctrl[j], n)?;
            }
        }
        for (j, input) in ins.iter_mut().enumerate() {
            gpu.rms_norm_in_place(input.buffer_mut(), 0, &gl.norms[if l.swa { 0 } else { j }], n, embd, c.eps)?;
        }
        // The projections: Q, K and V, the relative query, the sink and the gate.
        let product =
            |lin: &Linear, input: &crate::kernels::gpu::GpuBuffer| -> Result<crate::kernels::gpu::pool::PooledBuffer> {
                let mut out = gpu.scratch(n * lin.w.rows())?;
                self.linear_on_gpu(gpu, lin, &NO_BIAS, input, n, out.buffer_mut(), 0, 0)?;
                Ok(out)
            };
        let mut q = product(&l.q, ins[0].buffer())?;
        let mut r = product(&l.rel, ins[0].buffer())?;
        let sink = product(&l.sink, ins[0].buffer())?;
        let gate = product(&l.gate, ins[0].buffer())?;
        let kx = product(&l.k, ins[1].buffer())?;
        let vx = product(&l.v, ins[2].buffer())?;
        let k_taps = l.k_taps.as_ref().map(|t| product(t, ins[1].buffer())).transpose()?;
        let v_taps = l.v_taps.as_ref().map(|t| product(t, ins[2].buffer())).transpose()?;
        drop(ins);
        // The slot's histories, laid out as on the CPU: K's and V's at the widest layer's width, then the attention
        // output's and the experts' output's.
        let kvw_max = c.layers.iter().map(crate::model::config::LayerShape::kv_width).max().unwrap_or(kvw);
        let (hk, hv, ho, hf) =
            (0, (nc - 1) * kvw_max, 2 * (nc - 1) * kvw_max, 2 * (nc - 1) * kvw_max + (nc - 1) * embd);
        let (mut key, mut value) = (gpu.scratch(n * kvw)?, gpu.scratch(n * kvw)?);
        // The window of states after each token, where a speculative check keeps one: this slot's copies.
        let stride = kv.conv[slot].len() / 4;
        macro_rules! snaps {
            () => {
                call.snap.and_then(|first| kv.window.as_mut().map(|w| (&mut w.conv[slot], first, stride)))
            };
        }
        let taps = k_taps.as_ref().map(|t| (t.buffer(), nkv));
        let (x_in, kernel) = (kx.buffer(), gl.k_conv.buffer());
        gpu.ink_conv(x_in, kernel, taps, &mut kv.conv[slot], hk, key.buffer_mut(), n, kvw, nc, snaps!())?;
        let taps = v_taps.as_ref().map(|t| (t.buffer(), nkv));
        let (x_in, kernel) = (vx.buffer(), gl.v_conv.buffer());
        gpu.ink_conv(x_in, kernel, taps, &mut kv.conv[slot], hv, value.buffer_mut(), n, kvw, nc, snaps!())?;
        // Per head: q times attn_q_clip, clipped by qk_clip; k clipped by qk_clip; v RMS-normalised without a
        // weight; r times attn_rel_clip, clipped by rel_clip. In full-attention layers q and r are then multiplied
        // by tau.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::clip
        let tau = (!l.swa).then_some(call.tau.buffer());
        gpu.ink_clip(q.buffer_mut(), 0, Some(gl.q_clip.buffer()), tau, n, nh, dh, k.qk_clip)?;
        gpu.ink_clip(key.buffer_mut(), 0, None, None, n, nkv, dh, k.qk_clip)?;
        gpu.rms_norm_in_place(value.buffer_mut(), 0, gi.ones(dh), n * nkv, dh, c.eps)?;
        gpu.ink_clip(r.buffer_mut(), 0, Some(gl.rel_clip.buffer()), tau, n, nh, nr, k.rel_clip)?;
        // K and V go into this layer's cache, F16 by default.
        let (kd, vd) = (&mut kv.k[slot], &mut kv.v[slot]);
        gpu.kv_store2(key.buffer(), value.buffer(), kd, vd, call.start * kvw, n * kvw)?;
        let (bounds_at, stride, cached) = if l.swa { call.window } else { call.full };
        let extent = if l.swa { c.n_swa } else { k.rel_extent };
        let mut scores = gpu.scratch(n * nh * stride)?;
        let cpos_at = 0;
        gpu.ink_scores(
            q.buffer(),
            &kv.k[slot],
            r.buffer(),
            sink.buffer(),
            gl.rel_bias.buffer(),
            call.positions.buffer(),
            cpos_at,
            call.pos_at,
            bounds_at,
            scores.buffer_mut(),
            (n, nh, nkv, dh),
            (nr, extent, cached, stride),
        )?;
        let mut a = gpu.scratch(n * nh * dh)?;
        let shape = (n, nh, nkv, dh);
        let zeros = Some(&gi.zeros);
        gpu.attention_weigh(
            call.positions.buffer(),
            bounds_at,
            &mut scores,
            stride,
            &kv.v[slot],
            cached,
            a.buffer_mut(),
            0,
            shape,
            zeros,
        )?;
        // The attention output gated by the sigmoid of attn_gate applied to the first input.
        gpu.sigmoid_mul(a.buffer_mut(), 0, gate.buffer(), 0, n * nh * dh)?;
        let o = product(&l.out, a.buffer())?;
        let mut o2 = gpu.scratch(each)?;
        let (x_in, kernel) = (o.buffer(), gl.post_conv.buffer());
        gpu.ink_conv(x_in, kernel, None, &mut kv.conv[slot], ho, o2.buffer_mut(), n, embd, nc, snaps!())?;
        // A block's first layer starts a new stream: its input is pushed to the list of blocks and the attention
        // output replaces x. Any other layer adds the output to x.
        if ip.is_multiple_of(k.block) {
            let at = states.count * states.each;
            gpu.rms_norm(x.buffer(), 0, states.buffer.buffer_mut(), at, gi.ones(embd), n, embd, MIX_EPS)?;
            states.count += 1;
            x = o2;
        } else {
            gpu.add(x.buffer_mut(), 0, o2.buffer(), 0, each)?;
        }
        // The feed-forward's input: the blocks mixed with ffn_res_query.
        let mut h = gpu.scratch(each)?;
        self.mix_on_gpu(gi, states, x.buffer(), gl.ffn_res_query.buffer(), 1, 0, n, h.buffer_mut())?;
        if let Some((msg, lp)) = looped {
            h = self.control_on_gpu(gi, h.buffer(), msg, 3 * each, &lp.ctrl[3], n)?;
        }
        gpu.rms_norm_in_place(h.buffer_mut(), 0, &gl.ffn_norm, n, embd, c.eps)?;
        // The experts (sigmoid routing and the SITU activation), on the device that holds their weights.
        let mut f = gpu.scratch(each)?;
        self.experts_on_gpu(
            gpu,
            &l.router,
            None,
            None,
            &l.gate_up,
            &l.down,
            true,
            l.selection_bias.as_deref(),
            h.buffer(),
            None,
            f.buffer_mut(),
            n,
            false,
            Some(&gl.experts),
            &mut || Ok(()),
        )?;
        let mut f2 = gpu.scratch(each)?;
        let (x_in, kernel) = (f.buffer(), gl.ffn_post_conv.buffer());
        gpu.ink_conv(x_in, kernel, None, &mut kv.conv[slot], hf, f2.buffer_mut(), n, embd, nc, snaps!())?;
        // The feed-forward's output added to x.
        gpu.add(x.buffer_mut(), 0, f2.buffer(), 0, each)?;
        Ok(x)
    }
}

/// A position as the u32 bits a kernel reads.
fn u32_bits(p: usize) -> Result<u32> {
    u32::try_from(p).map_err(|_| Error::Unsupported {
        path: Default::default(),
        detail: format!("position {p} is beyond what the GPU kernels take"),
    })
}
