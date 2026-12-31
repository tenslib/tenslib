//! The feed-forward on the GPU: dense, and the mixtures of experts with their routing, as `Model::feed_forward`
//! and `Model::moe`.

use super::*;
use crate::model::config::DenseGate;

/// Up to how many tokens a call's experts run token by token in the exact mode (`Model::experts_on_gpu`).
const BY_TOKEN_EXACT: usize = 16;
/// Up to how many tokens a call's experts run token by token in the fast mode (`Model::experts_on_gpu`).
const BY_TOKEN_FAST: usize = 8;

/// The dense feed-forward's gate for `count` values, in place on `gt`.
fn dense_gate(
    gpu: &Gpu,
    gt: &mut crate::kernels::gpu::pool::PooledBuffer,
    up: &crate::kernels::gpu::pool::PooledBuffer,
    count: usize,
    act: DenseGate,
) -> Result<()> {
    match act {
        DenseGate::GeluErf => gpu.geglu_erf(gt.buffer_mut(), up.buffer(), count),
        DenseGate::Silu => Ok(gpu.gate(gt.buffer_mut(), 0, up.buffer(), 0, count, None)?),
        // The constant as the CPU computes it.
        DenseGate::GeluTanh => {
            Ok(gpu.gate(gt.buffer_mut(), 0, up.buffer(), 0, count, Some((2.0 / std::f32::consts::PI).sqrt()))?)
        }
    }
}

/// How much of a block's second half the caller of [`Model::feed_forward_on_gpu`] has done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Begun {
    /// Nothing: `o` holds the mixer's output, still to be added to x.
    No,
    /// The mixer's output is in x: a prompt read block by block, whose parts all go through a block's mixer first.
    Added,
    /// And `h` is the feed-forward's input already (qwen4exp's mixer); x is left alone.
    Normed,
}

impl Model {
    /// The dense feed-forward's last two steps for `m` tokens: the gate `act` of `gt` and `up`, then
    /// the down projection `down` = (weights, bias, affine, scale) into `o` from element `o_at`, rows of `embd`.
    ///
    /// In the fast mode, where the down projection reads packed activations (`Gpu::products_fast_cover`), the swiglu and
    /// the packing are one pass (`Gpu::swiglu_packed`): the packed bytes are those of the two steps apart, so the
    /// products are the same bits, and the gated values are neither written nor read back. In launches of its own,
    /// the swiglu took about 3% of an 8B model's prompt.
    #[allow(clippy::too_many_arguments)]
    fn gated_down(
        &self,
        gpu: &Gpu,
        gt: &mut crate::kernels::gpu::pool::PooledBuffer,
        up: &crate::kernels::gpu::pool::PooledBuffer,
        m: usize,
        ff: usize,
        act: DenseGate,
        down: (&Weights, Option<&GpuVec>, bool, f32),
        o: &mut crate::kernels::gpu::GpuBuffer,
        o_at: usize,
        embd: usize,
    ) -> Result<()> {
        let (wd, bd, affine, sd) = down;
        // Not for a down projection the 4-bit prompt mode takes, which packs the gated values itself.
        let fp4 = self.fp4_prompts && m >= crate::model::FP4_FROM_TOKENS;
        let fused = match (act, wd.gpu.as_deref()) {
            (DenseGate::Silu, Some(w))
                if self.precision == crate::model::Precision::Fast && !(fp4 && gpu.fp4_covers(w) && wd.matrix.a4()) =>
            {
                Gpu::products_fast_cover(&[(w, 0, embd)], m)
            }
            _ => None,
        };
        let packed = match fused {
            Some(packing) => Some(gpu.swiglu_packed(gt.buffer(), 0, up.buffer(), 0, m, ff, packing)?),
            None => {
                dense_gate(gpu, gt, up, m * ff, act)?;
                None
            }
        };
        let mut gated = FastInput::new(self, gt.buffer(), 0, ff, m);
        if let Some(packed) = packed {
            match packed.packing() {
                kernels::gpu::Packing::Q8_0 => gated.q8_0 = Some(packed),
                kernels::gpu::Packing::Q8K => gated.q8k = Some(packed),
                kernels::gpu::Packing::Q8_1 => gated.q8_1 = Some(packed),
            }
        }
        product_into(gpu, &mut gated, wd, 0, embd, o, o_at, embd, bd, affine, sd)
    }

    /// The second half of a block on the GPU: first the first half's residual, `x += o` (`o` holds the
    /// mixer's output), then `ffn(norm(x))` into `o`, as `Model::feed_forward`, whose last step, `x += o`,
    /// is left to the caller. The residual and the norm are one launch (`add_rms_norm`), but where the caller has added
    /// it already (`begun`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn feed_forward_on_gpu(
        &self,
        gpu: &Gpu,
        block: &crate::model::Block,
        gb: &GpuBlock,
        x_gpu: &mut crate::kernels::gpu::pool::PooledBuffer,
        h: &mut crate::kernels::gpu::pool::PooledBuffer,
        by: &mut crate::kernels::gpu::pool::PooledBuffer,
        gt: &mut crate::kernels::gpu::pool::PooledBuffer,
        up: &mut crate::kernels::gpu::pool::PooledBuffer,
        o: &mut crate::kernels::gpu::pool::PooledBuffer,
        n: usize,
        il: usize,
        begun: Begun,
    ) -> Result<()> {
        let c = &self.config;
        // The block's own width (gemma4's differ).
        let (embd, ff) = (c.n_embd, c.layers[il].n_ff);
        let act = c.arch.dense_gate();
        // The mixer's residual, then the feed-forward's norm (k2-horizon's group norm in a launch of its own).
        if begun == Begun::Normed {
        } else if begun == Begun::Added {
            let groups = c.norm_groups;
            gpu.rms_norm_groups(x_gpu.buffer(), 0, h.buffer_mut(), 0, &gb.ffn_norm, n, embd, groups, c.eps)?;
        } else if c.norm_groups > 1 {
            gpu.add(x_gpu.buffer_mut(), 0, o.buffer(), 0, n * embd)?;
            gpu.rms_norm_groups(x_gpu.buffer(), 0, h.buffer_mut(), 0, &gb.ffn_norm, n, embd, c.norm_groups, c.eps)?;
        } else {
            gpu.add_rms_norm(x_gpu.buffer_mut(), o.buffer(), h.buffer_mut(), &gb.ffn_norm, n, embd, c.eps)?;
        }
        match &block.ffn {
            Ffn::Dense { gate, up: lup, down } => {
                let sg = gate.scale.as_ref().map_or(1.0, |s| s[0]);
                let su = lup.scale.as_ref().map_or(1.0, |s| s[0]);
                // `apply_group`: always `v * s + b`, here in the product's own launch.
                let mut input = FastInput::new(self, h.buffer(), 0, embd, n);
                let (bg, bu) = (gb.ffn[0].bias.as_ref(), gb.ffn[1].bias.as_ref());
                let (wg, wu) = (self.weights(gate, n)?, self.weights(lup, n)?);
                // As many tokens at a time as `gt` and `up` hold (made for `Model::gpu_prompt_plan`'s part, a
                // little more where the pool rounds up), in equal parts; the weights, copied in once if streamed,
                // serve every part.
                let room = (gt.buffer().len() / 4 / ff.max(1)).min(up.buffer().len() / 4 / ff.max(1));
                if room < n {
                    let part = n.div_ceil(n.div_ceil(room.max(1)));
                    let wd = self.weights(down, n)?;
                    let affine = down.scale.is_some() || down.bias.is_some();
                    let sd = down.scale.as_ref().map_or(1.0, |s| s[0]);
                    for t0 in (0..n).step_by(part) {
                        let m = part.min(n - t0);
                        let mut input = FastInput::new(self, h.buffer(), t0 * embd, embd, m);
                        product_into(gpu, &mut input, &wg, 0, ff, gt.buffer_mut(), 0, ff, bg, true, sg)?;
                        product_into(gpu, &mut input, &wu, 0, ff, up.buffer_mut(), 0, ff, bu, true, su)?;
                        let bd = gb.ffn[2].bias.as_ref();
                        let down_part = (&wd, bd, affine, sd);
                        self.gated_down(gpu, gt, up, m, ff, act, down_part, o.buffer_mut(), t0 * embd, embd)?;
                    }
                } else {
                    // One token: gate and up in one launch where they can share it.
                    let parts =
                        vec![(&wg, 0, ff, gt.buffer_mut(), bg, true, sg), (&wu, 0, ff, up.buffer_mut(), bu, true, su)];
                    if !products_one_merged(gpu, &mut input, parts)? {
                        product_into(gpu, &mut input, &wg, 0, ff, gt.buffer_mut(), 0, ff, bg, true, sg)?;
                        product_into(gpu, &mut input, &wu, 0, ff, up.buffer_mut(), 0, ff, bu, true, su)?;
                    }
                    if n > 1 {
                        // A prompt: the swiglu and the down projection's packing in one pass where they can be.
                        let wd = self.weights(down, n)?;
                        let affine = down.scale.is_some() || down.bias.is_some();
                        let sd = down.scale.as_ref().map_or(1.0, |s| s[0]);
                        let down_part = (&wd, gb.ffn[2].bias.as_ref(), affine, sd);
                        self.gated_down(gpu, gt, up, n, ff, act, down_part, o.buffer_mut(), 0, embd)?;
                    } else {
                        dense_gate(gpu, gt, up, n * ff, act)?;
                        self.linear_on_gpu(gpu, down, &gb.ffn[2], gt.buffer(), n, o.buffer_mut(), 0, 0)?;
                    }
                }
            }
            Ffn::Split { up: lup, down } => {
                // u = up(h), then its first half gates its second.
                let held = self.weights(lup, n)?;
                let w = &held;
                let mut input = FastInput::new(self, h.buffer(), 0, embd, n);
                // One token: both halves of the one matrix in one launch that lays each out (no `finish`).
                let parts =
                    vec![(w, 0, ff, gt.buffer_mut(), None, false, 1.0), (w, ff, ff, up.buffer_mut(), None, false, 1.0)];
                let merged = products_one_merged(gpu, &mut input, parts)?;
                if merged {
                    // Laid out already.
                } else if input.lays_out(gpu, w) {
                    product_into(gpu, &mut input, w, 0, ff, gt.buffer_mut(), 0, ff, None, false, 1.0)?;
                    product_into(gpu, &mut input, w, ff, ff, up.buffer_mut(), 0, ff, None, false, 1.0)?;
                } else {
                    self.products_parts(gpu, &[(w, 0, 2 * ff)], h.buffer(), 0, n * embd, n, by.buffer_mut())?;
                    gpu.finish(by.buffer(), 0, gt.buffer_mut(), 0, None, n, ff, 0, ff, false, 1.0)?;
                    gpu.finish(by.buffer(), 0, up.buffer_mut(), 0, None, n, ff, ff, ff, false, 1.0)?;
                }
                if n > 1 {
                    // A prompt: the swiglu and the down projection's packing in one pass where they can be, as
                    // the dense feed-forward's (`gated_down`). Phi-4-mini's prompts spent 2.9 ms of 63 on the swiglu
                    // in a launch of its own (497 tokens), which wrote the gated values for the packing to read back.
                    let wd = self.weights(down, n)?;
                    let affine = down.scale.is_some() || down.bias.is_some();
                    let sd = down.scale.as_ref().map_or(1.0, |s| s[0]);
                    let down_part = (&wd, gb.ffn[1].bias.as_ref(), affine, sd);
                    self.gated_down(gpu, gt, up, n, ff, DenseGate::Silu, down_part, o.buffer_mut(), 0, embd)?;
                } else {
                    gpu.gate(gt.buffer_mut(), 0, up.buffer(), 0, n * ff, None)?;
                    self.linear_on_gpu(gpu, down, &gb.ffn[1], gt.buffer(), n, o.buffer_mut(), 0, 0)?;
                }
            }
            Ffn::Experts { router, router_bias, gate, up: lup, down, fused, selection_bias, shared, .. } => {
                // qwen35moe's and deepseek2's shared expert, as `Model::feed_forward`: qwen35moe adds it times
                // the sigmoid of ffn_gate_inp_shexp applied to h, one gate value per token; deepseek2 adds it
                // ungated. It reads only `h`, so it is the GPU's work while the CPU computes a block's routed
                // experts where they stayed there (`experts_on_gpu`'s `meanwhile`), into `shared_out`, which is
                // added after them: the same sums in the same order.
                let mut shared_out = match (shared, &gb.shared) {
                    (Some(_), Some(_)) => Some(gpu.scratch(n * embd)?),
                    _ => None,
                };
                let mut shared_expert = || -> Result<()> {
                    let (Some(sh), Some(gs), Some(out)) = (shared, &gb.shared, shared_out.as_mut()) else {
                        return Ok(());
                    };
                    let ffs = c.n_ff_shexp;
                    let (mut g, mut u) = (gpu.scratch(n * ffs)?, gpu.scratch(n * ffs)?);
                    let sg = sh.gate.scale.as_ref().map_or(1.0, |s| s[0]);
                    let su = sh.up.scale.as_ref().map_or(1.0, |s| s[0]);
                    // `apply_group`, as for the dense feed-forward: always `v * s + b`.
                    let mut input = FastInput::new(self, h.buffer(), 0, embd, n);
                    let (bg, bu) = (gs.gate.bias.as_ref(), gs.up.bias.as_ref());
                    let w = self.weights(&sh.gate, n)?;
                    product_into(gpu, &mut input, &w, 0, ffs, g.buffer_mut(), 0, ffs, bg, true, sg)?;
                    let w = self.weights(&sh.up, n)?;
                    product_into(gpu, &mut input, &w, 0, ffs, u.buffer_mut(), 0, ffs, bu, true, su)?;
                    gpu.gate(g.buffer_mut(), 0, u.buffer(), 0, n * ffs, None)?;
                    self.linear_on_gpu(gpu, &sh.down, &gs.down, g.buffer(), n, out.buffer_mut(), 0, 0)?;
                    // The gate values: h . gate_inp per token, then out *= sigmoid(that), row by row
                    // (`head_gate` with heads of a whole row). deepseek2 has none.
                    if let Some(gate_inp) = &gs.gate_inp {
                        self.launch_products(&[(gate_inp, 0, 1)], h.buffer(), 0, n * embd, n, by.buffer_mut())?;
                        let mut logits = gpu.scratch(n)?;
                        gpu.finish(by.buffer(), 0, logits.buffer_mut(), 0, None, n, 1, 0, 1, false, 1.0)?;
                        gpu.head_gate(out.buffer_mut(), logits.buffer(), n * embd, embd)?;
                    }
                    Ok(())
                };
                self.experts_on_gpu(
                    gpu,
                    router,
                    router_bias.as_deref(),
                    gate.as_ref(),
                    lup,
                    down,
                    *fused,
                    selection_bias.as_deref(),
                    h.buffer(),
                    None,
                    o.buffer_mut(),
                    n,
                    false,
                    gb.experts.as_ref(),
                    &mut shared_expert,
                )?;
                if let Some(out) = &shared_out {
                    gpu.add(o.buffer_mut(), 0, out.buffer(), 0, n * embd)?;
                }
            }
        }
        // gemma4's experts beside the dense branch, as `Model::feed_forward` and `Model::gemma4_moe`.
        if let (Some(ex), Some([router_scale, pre_norm, post_norm_1, post_norm_2])) =
            (&block.experts, &gb.gemma4_experts)
        {
            let g = self.gpu_forward.as_ref().expect("the GPU pass is on");
            let ones = &g.ones.iter().find(|(size, _)| *size == embd).expect("ones of the model width").1;
            // The router's input (x normed with no weight) and the experts' (with `pre_norm`): one sum, one launch.
            let (mut r, mut h2) = (gpu.scratch(n * embd)?, gpu.scratch(n * embd)?);
            gpu.rms_norm_two(x_gpu.buffer(), r.buffer_mut(), ones, h2.buffer_mut(), pre_norm, n, embd, c.eps)?;
            gpu.scale_rows(r.buffer_mut(), router_scale, embd, 1.0 / (embd as f32).sqrt(), n * embd)?;
            let mut moe = gpu.scratch(n * embd)?;
            self.experts_on_gpu(
                gpu,
                &ex.router,
                None,
                ex.gate.as_ref(),
                &ex.up,
                &ex.down,
                ex.fused,
                None,
                h2.buffer(),
                Some(r.buffer()),
                moe.buffer_mut(),
                n,
                true,
                gb.experts.as_ref(),
                &mut || Ok(()),
            )?;
            // Both branches normed and added, then the post-feed-forward norm, in one launch.
            let post = gb.post_ffn_norm.as_ref();
            gpu.rms_norm_pair_add(o.buffer_mut(), moe.buffer(), post_norm_1, post_norm_2, post, n, embd, c.eps)?;
            return Ok(());
        }
        if let Some(norm) = &gb.post_ffn_norm {
            // muse-glimmer's own epsilon, as `forward`.
            let eps = c.arch.traits().post_norm_eps.unwrap_or(c.eps);
            gpu.rms_norm_in_place(o.buffer_mut(), 0, norm, n, embd, eps)?;
        }
        Ok(())
    }

    /// `Model::moe` on the GPU, for the `n` rows of `h` (already normed), into `o`. The router's
    /// product runs here and `moe_route` chooses the experts with `Model::route`'s arithmetic (or, where
    /// the block's expert vectors are not on the GPU, the logits come back and `Model::route` itself
    /// chooses); then each chosen expert runs once over the rows that chose it, all experts in one launch
    /// per product, and `moe_combine` adds each token's outputs in the order they were chosen. Every step
    /// gives the CPU's bits, so the result is `Model::moe`'s. `meanwhile` is the block's other work on the GPU
    /// that does not need the experts' result (a shared expert): queued after the rows went down where the experts
    /// run on the CPU, so that the two overlap, and first otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_on_gpu(
        &self,
        gpu: &Gpu,
        router: &kernels::Matrix,
        router_bias: Option<&[f32]>,
        gate: Option<&Linear>,
        up: &Linear,
        down: &Linear,
        fused: bool,
        selection_bias: Option<&[f32]>,
        h: &crate::kernels::gpu::GpuBuffer,
        router_input: Option<&crate::kernels::gpu::GpuBuffer>,
        o: &mut crate::kernels::gpu::GpuBuffer,
        n: usize,
        gelu: bool,
        extra: Option<&GpuExperts>,
        meanwhile: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let c = &self.config;
        let (embd, ff, k, n_expert) = (c.expert_embd(), c.n_ff_exp, c.n_expert_used, c.n_expert);
        // Streamed experts (`Model::stream_rest_to`), for a prompt long enough that copying them in beats the
        // CPU (`Streaming::new`): the copies queued ahead, then the GPU's path below, which gives the CPU's bits.
        #[cfg(feature = "cuda")]
        let streamed = up.w.streamed_to().is_some_and(|g| std::ptr::eq(&**g, gpu))
            && self
                .gpu_forward
                .as_deref()
                .and_then(|g| g.streaming.as_ref())
                .is_some_and(|s| n >= s.copy_from(self.precision));
        // Nothing streams to an Apple GPU.
        #[cfg(not(feature = "cuda"))]
        let streamed = false;
        // Slices of streamed experts carry no per-expert gate scales: the products read those by the expert's number, which
        // a slice counts from 0. Up scales are laid out for each part as its experts are (`GpuExperts::part_scales`:
        // Inkling-2's). Down scales come in the sum (`moe_combine`, from the routing table), for streamed experts as for
        // the others (gemma4's); gpt-oss's biases in the activation and the sum, by the expert's own number.
        let streamed = streamed && extra.is_some_and(GpuExperts::can_stream);
        fn weights(l: &Linear) -> &kernels::gpu::GpuWeights {
            l.w.gpu_weights().expect("the experts are on the GPU")
        }
        // Experts whose weights stayed on the CPU ([`Model::place_on_gpu`] places them last): the rows go
        // there, `Model::moe` itself runs on them, and its result comes back. Same code, same bits.
        let here = |l: &Linear| streamed || l.w.gpu_weights().is_some_and(|w| std::ptr::eq(&**w.gpu(), gpu));
        // gpt-oss's biases are on the GPU with the block's small vectors (`extra`); without them, the CPU.
        let biased = router_bias.is_some() || up.bias.is_some();
        if !(here(up) && here(down) && gate.is_none_or(here)) || (biased && extra.is_none()) {
            // A few tokens with a store of the block's experts on the GPU (`expert_cache`): the experts it holds
            // run there, the others here.
            #[cfg(feature = "cuda")]
            if let Some(x) = extra
                && let Some(cache) = &x.cache
                && !streamed
                // A few tokens of a prompt read block by block (a part cut at a checkpoint): the other parts count on the
                // store holding what it held when the pass began (`ExpertCache::plan_prompt`), so the CPU has these.
                && !self.gpu_forward.as_deref().and_then(|g| g.streaming.as_ref()).is_some_and(Streaming::in_call)
                && n <= if self.precision == crate::model::Precision::Fast { BY_TOKEN_FAST } else { BY_TOKEN_EXACT }
                && router.gpu_weights().is_some_and(|w| std::ptr::eq(&**w.gpu(), gpu))
            {
                meanwhile()?;
                return self.experts_cached(gpu, x, cache, router, gate, up, down, fused, h, router_input, o, n, gelu);
            }
            // The choice of experts on the GPU, where the block's small vectors and the router are there:
            // `moe_route`, `Model::route`'s arithmetic, and only the ids and weights come over with the rows.
            // On the CPU, the router was a round trip of its own (the rows up, a launch, the logits down; 26 us
            // a block, Qwen3-30B-A3B).
            let started = std::time::Instant::now();
            let routed = match extra.filter(|_| router.gpu_weights().is_some_and(|w| std::ptr::eq(&**w.gpu(), gpu))) {
                Some(extra) => {
                    let mut logits =
                        self.router_logits_on_gpu(gpu, router, Some(extra), router_input.unwrap_or(h), n)?;
                    // The table as `moe_combine` reads it: rows, weights (here read back), down scales.
                    let mut table = gpu.scratch(3 * n * k)?;
                    let ids = self.route_on_gpu(gpu, extra, &mut logits, n, table.buffer_mut(), 0, n * k)?;
                    let (mut bits, mut weights) = (vec![0.0f32; n * k], vec![0.0f32; n * k]);
                    gpu.download_f32(ids.buffer(), 0, &mut bits)?;
                    gpu.download_f32(table.buffer(), n * k, &mut weights)?;
                    Some((bits.iter().map(|b| b.to_bits() as usize).collect(), weights))
                }
                None => None,
            };
            let mut h_cpu = vec![0.0f32; n * embd];
            gpu.download_f32(h, 0, &mut h_cpu)?;
            let r_cpu = match router_input {
                Some(r) => {
                    let mut v = vec![0.0f32; n * c.n_embd];
                    gpu.download_f32(r, 0, &mut v)?;
                    Some(v)
                }
                None => None,
            };
            let rows_down = started.elapsed();
            // The GPU's own work for the block, queued now that the rows are down, runs while the CPU computes.
            // DECISION: kept for what it is. With several blocks' experts on the CPU, running the GPU's own work
            // meanwhile gains a few percent at most, within the spread of repeated runs: a shared expert takes the
            // GPU about a tenth of what a block's experts take the CPU, and nothing else of the token can run
            // before the experts' result.
            meanwhile()?;
            let out = self.moe(
                &h_cpu,
                r_cpu.as_deref(),
                n,
                router,
                router_bias,
                gate,
                up,
                down,
                fused,
                selection_bias,
                self.expert_act(gelu),
                routed,
            )?;
            let computed = started.elapsed();
            gpu.upload_f32(&out, o, 0)?;
            log::trace!(
                "experts of {n} rows on the CPU: {:.0} us to have the rows (the GPU's work before them, and the \
                 copies), {:.0} us computing, {:.0} us the result back",
                rows_down.as_secs_f64() * 1e6,
                (computed - rows_down).as_secs_f64() * 1e6,
                (started.elapsed() - computed).as_secs_f64() * 1e6
            );
            return Ok(());
        }
        meanwhile()?;
        // One token, or a few (a speculative check of proposed tokens): the token-by-token path, which stays on the
        // GPU from the router to the sum, rather than the path below, which brings the chosen experts to the CPU to
        // lay out its table and so waits for the GPU at every block.
        //
        // DECISION: up to BY_TOKEN_EXACT tokens in the exact mode, BY_TOKEN_FAST in the fast mode. Timing one call
        // of k tokens on mixtures of different sizes (five in the exact mode, three in the fast mode), the path
        // below against token by token:
        //   exact: token by token is as fast or faster up to 12 tokens on all five, about even at 16, and slower
        //     at 24 on all five, so 16 is the limit;
        //   fast: token by token is faster up to 4 tokens, even or up to a tenth slower at 8, and clearly slower
        //     at 16, so 8 is the limit (see below for why 8 rather than 4).
        // What is left of a token's cost is reading its own experts. Each value is the same in the exact mode (each
        // expert row's product has one definition). In the fast mode the one-token kernels' bits are those of a call
        // per token, which the path below's are not: up to 8 tokens (every DSpark check, a token and 7 proposals),
        // a check of proposed tokens sees the logits plain decoding would, for at most a tenth more time at 8.
        let by_token = match self.precision {
            crate::model::Precision::Fast => BY_TOKEN_FAST,
            _ => BY_TOKEN_EXACT,
        };
        if (n == 1 || (n <= by_token && !streamed))
            && let Some(extra) = extra
        {
            return self.experts_by_token(gpu, extra, router, gate, up, down, fused, h, router_input, o, n, gelu);
        }
        let mut logits_gpu = self.router_logits_on_gpu(gpu, router, extra, router_input.unwrap_or(h), n)?;
        // moe_combine's table: the experts' rows' tokens (`idx`), where each token's slots land among them
        // (`rows`), the slots' weights and down scales, then the runs (expert, first row, rows; three u32 each)
        // for the products of all experts in one launch.
        let (rows_at, weights_at, runs_at) = (n * k, 2 * n * k, 4 * n * k);
        let mut table_gpu = gpu.scratch(4 * n * k + 3 * n_expert)?;
        // The choice of experts: on the GPU (`moe_route`, Model::route's arithmetic), which writes the weights
        // and down scales into the table, so that only the chosen ids come over; on the CPU when the block's
        // small expert vectors are not on the GPU.
        let chosen: Vec<usize> = match extra {
            Some(extra) => {
                let ids =
                    self.route_on_gpu(gpu, extra, &mut logits_gpu, n, table_gpu.buffer_mut(), rows_at, weights_at)?;
                let mut bits = vec![0.0f32; n * k];
                gpu.download_f32(ids.buffer(), 0, &mut bits)?;
                bits.iter().map(|b| b.to_bits() as usize).collect()
            }
            None => {
                let mut probs = vec![0.0f32; n * n_expert];
                gpu.download_f32(logits_gpu.buffer(), 0, &mut probs)?;
                let (chosen, slot_weights) = self.route(&mut probs, n, selection_bias);
                let mut ws: Vec<f32> = slot_weights;
                // Each slot's expert down scale, which `moe_combine` applies before the weight (`Model::moe`).
                ws.extend(chosen.iter().map(|&e| down.scale.as_ref().map_or(1.0, |s| s[e])));
                gpu.upload_f32(&ws, table_gpu.buffer_mut(), weights_at)?;
                chosen
            }
        };

        // The rows each expert reads, expert by expert and each expert's in the order of its slots: `idx`
        // holds their token numbers, and `rows[t * k + slot]` where token t's slot-th output lands among them.
        let mut first_of = vec![0usize; n_expert + 1];
        for &e in &chosen {
            first_of[e + 1] += 1;
        }
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for e in 0..n_expert {
            if first_of[e + 1] > 0 {
                runs.push((e, first_of[e], first_of[e + 1]));
            }
            first_of[e + 1] += first_of[e];
        }
        let mut next = first_of.clone();
        let (mut idx, mut rows) = (vec![0u32; n * k], vec![0u32; n * k]);
        for (i, &e) in chosen.iter().enumerate() {
            rows[i] = next[e] as u32;
            idx[next[e]] = (i / k) as u32;
            next[e] += 1;
        }
        let mut table: Vec<f32> = Vec::with_capacity(2 * n * k);
        table.extend(idx.iter().chain(&rows).map(|&v| f32::from_bits(v)));
        gpu.upload_f32(&table, table_gpu.buffer_mut(), 0)?;
        let run_bits: Vec<f32> =
            runs.iter().flat_map(|&(e, first, m)| [e, first, m]).map(|v| f32::from_bits(v as u32)).collect();
        gpu.upload_f32(&run_bits, table_gpu.buffer_mut(), runs_at)?;

        let total = n * k;
        // Experts without a gate have one product before the activation, not two.
        let u_values = |rows: usize| if fused || gate.is_some() { rows * ff } else { 1 };
        let gelu_k = gelu.then(|| (2.0 / std::f32::consts::PI).sqrt());
        // Each product for all the experts in one launch, where this mode has such a kernel for every expert
        // matrix: each value is that of the expert-by-expert loop below (the same definition per row and
        // token), with three launches per block in place of a few per expert.
        let fast = self.precision == crate::model::Precision::Fast;
        // The 4-bit prompt mode (`Model::set_fp4_prompts`), for calls of many tokens.
        let fp4 = fast && self.fp4_prompts && n >= crate::model::FP4_FROM_TOKENS;
        // Streamed experts always take the grouped products (their slices are copied for them).
        let grouped = streamed || {
            let matrices = [gate.map(weights), Some(weights(up)), Some(weights(down))];
            matrices.iter().flatten().all(|w| !fast || w.fast_packing().is_none() || w.grouped_fast())
        };
        if let Some(extra) = extra
            && grouped
        {
            let (mut g_buf, mut u_buf, mut outs) =
                (gpu.scratch(total * ff)?, gpu.scratch(u_values(total))?, gpu.scratch(total * embd)?);
            let mut x = MoeInput::gathered(h, n, table_gpu.buffer(), total, embd, fast, fp4);
            let table = table_gpu.buffer();
            let (n_e, gs, us) = (n_expert, extra.gate_scales.as_ref(), extra.up_scales.as_ref());
            // gpt-oss: each row's expert, and the gate, up and down biases, read by it.
            let biases = match (&extra.gate_bias, &extra.up_bias, &extra.down_bias) {
                (Some(gb), Some(ub), Some(db)) => {
                    let row_ids: Vec<f32> =
                        runs.iter().flat_map(|&(e, _, m)| std::iter::repeat_n(f32::from_bits(e as u32), m)).collect();
                    let mut ids = gpu.scratch(total)?;
                    gpu.upload_f32(&row_ids, ids.buffer_mut(), 0)?;
                    Some((ids, [gb, ub, db]))
                }
                _ => None,
            };
            let biased = biases.is_some();
            if streamed {
                // Streamed experts, a part at a time: gate and up of every part, the activation of all rows, then
                // down of every part. A part is a slice of the tensors, copied in for the call; where the block has
                // a store of experts on the GPU (`expert_cache`), the parts hold the experts the store lacks, one
                // after another, and the store is one more part, read by slot: the call copies what the GPU lacks
                // and no more. Each part's runs name its experts by their place in it; each value is that of the
                // resident path (the same kernels, rows and order).
                let tensors: Vec<&kernels::Matrix> = gate.into_iter().chain([up, down]).map(|l| &l.w).collect();
                let parts = self.streamed_parts(extra, &tensors, n_expert);
                let part_runs = |part: &[(usize, usize)]| -> Vec<(usize, usize, usize)> {
                    let (mut out, mut before) = (Vec::new(), 0);
                    for &(lo, take) in part {
                        let within = runs.iter().filter(|&&(e, ..)| e >= lo && e < lo + take);
                        out.extend(within.map(|&(e, f, m)| (before + e - lo, f, m)));
                        before += take;
                    }
                    out
                };
                let experts_of = |part: &[(usize, usize)]| part.iter().map(|r| r.1).sum::<usize>();
                let gpu_arc = self.gpu_forward.as_deref().expect("the GPU pass is on").gpu.clone();
                // The store's part: the experts of the call that no copied part covers, by their slots (after
                // every copy still on its way into the store).
                #[cfg(feature = "cuda")]
                let mut store = extra.cache.as_ref().map(|c| c.lock().unwrap_or_else(|e| e.into_inner()));
                #[cfg(feature = "cuda")]
                let store_runs: Vec<(usize, usize, usize)> = match store.as_mut() {
                    Some(store) => {
                        store.wait_for_copies(gpu)?;
                        let copied = |e: usize| parts.iter().flatten().any(|&(lo, take)| e >= lo && e < lo + take);
                        runs.iter().filter(|&&(e, ..)| !copied(e)).map(|&(e, f, m)| (store.slot(e), f, m)).collect()
                    }
                    None => Vec::new(),
                };
                #[cfg(not(feature = "cuda"))]
                let store_runs: Vec<(usize, usize, usize)> = Vec::new();
                // Every part's runs, the store's last, in one upload for the block: part j's begin at `at[j]`.
                let part_r: Vec<Vec<(usize, usize, usize)>> =
                    parts.iter().map(|part| part_runs(part)).chain([store_runs]).collect();
                let mut at = Vec::with_capacity(part_r.len());
                let mut bits: Vec<f32> = Vec::new();
                for r in &part_r {
                    at.push(bits.len());
                    bits.extend(r.iter().flat_map(|&(e, f, m)| [e, f, m]).map(|v| f32::from_bits(v as u32)));
                }
                let mut all_runs = gpu.scratch(bits.len().max(1))?;
                gpu.upload_f32(&bits, all_runs.buffer_mut(), 0)?;
                let t = all_runs.buffer();
                #[cfg(feature = "cuda")]
                let in_store = parts.len();
                {
                    // Gate and up of part `j` (`n_s` experts in `g_w` and `u_w`).
                    let mut first = |g_w: Option<&kernels::gpu::GpuWeights>,
                                     u_w: &kernels::gpu::GpuWeights,
                                     n_s: usize,
                                     j: usize,
                                     us: Option<&GpuVec>|
                     -> Result<()> {
                        let (r, at, a4) = (&part_r[j][..], at[j], up.w.a4());
                        if fused {
                            x.product(gpu, u_w, a4, n_s, 2 * ff, 0, ff, r, t, at, g_buf.buffer_mut(), us, true)?;
                            x.product(gpu, u_w, a4, n_s, 2 * ff, ff, ff, r, t, at, u_buf.buffer_mut(), us, true)?;
                        } else if let Some(g_w) = g_w {
                            let g4 = gate.is_some_and(|g| g.w.a4());
                            x.product(gpu, g_w, g4, n_s, ff, 0, ff, r, t, at, g_buf.buffer_mut(), None, !biased)?;
                            x.product(gpu, u_w, a4, n_s, ff, 0, ff, r, t, at, u_buf.buffer_mut(), us, !biased)?;
                        } else {
                            // Experts without a gate (nemotron_h_moe): up alone, where the activation reads it.
                            x.product(gpu, u_w, a4, n_s, ff, 0, ff, r, t, at, g_buf.buffer_mut(), us, true)?;
                        }
                        Ok(())
                    };
                    // The store's experts first: they are here, and the parts' copies go on arriving meanwhile.
                    #[cfg(feature = "cuda")]
                    if let Some(store) = store.as_ref().filter(|_| !part_r[in_store].is_empty()) {
                        let (g_w, u_w, _, held) = store.banks();
                        first(g_w, u_w, held, in_store, store.up_scales())?;
                    }
                    for (j, part) in parts.iter().enumerate() {
                        let g_w = match gate {
                            Some(g) => Some(self.expert_part(&gpu_arc, &g.w, j, part)?),
                            None => None,
                        };
                        let u_w = self.expert_part(&gpu_arc, &up.w, j, part)?;
                        if part_r[j].is_empty() {
                            continue;
                        }
                        // The part's up scales, written in order with the kernels of the part before.
                        let mut scales =
                            extra.part_scales.as_ref().map(|s| s.lock().unwrap_or_else(|e| e.into_inner()));
                        if let (Some(v), Some(all)) = (scales.as_deref_mut(), &up.scale) {
                            let own: Vec<f32> =
                                part.iter().flat_map(|&(lo, take)| all[lo..lo + take].iter().copied()).collect();
                            gpu.upload_f32(&own, &mut v.buffer, 0)?;
                        }
                        first(g_w.as_deref(), &u_w, experts_of(part), j, scales.as_deref())?;
                    }
                }
                match &biases {
                    Some((ids, [gb, ub, _])) => {
                        let bias = Some((ids.buffer(), *gb, *ub, ff));
                        gpu.swiglu_oai(g_buf.buffer_mut(), u_buf.buffer(), total * ff, bias)?;
                    }
                    None => self.expert_gate(gpu, g_buf.buffer_mut(), u_buf.buffer(), total * ff, gelu_k)?,
                }
                let mut a = MoeInput::new(g_buf.buffer(), total, ff, fast, fp4);
                // Down of part `j`.
                let mut last = |d_w: &kernels::gpu::GpuWeights, n_s: usize, j: usize| -> Result<()> {
                    let (r, a4) = (&part_r[j][..], down.w.a4());
                    a.product(gpu, d_w, a4, n_s, embd, 0, embd, r, t, at[j], outs.buffer_mut(), None, false)
                };
                #[cfg(feature = "cuda")]
                if let Some(store) = store.as_ref().filter(|_| !part_r[in_store].is_empty()) {
                    let (_, _, d_w, held) = store.banks();
                    last(d_w, held, in_store)?;
                }
                for (j, part) in parts.iter().enumerate() {
                    let d_w = self.expert_part(&gpu_arc, &down.w, j, part)?;
                    if part_r[j].is_empty() {
                        continue;
                    }
                    last(&d_w, experts_of(part), j)?;
                }
                let db = biases.as_ref().map(|(ids, [_, _, db])| (ids.buffer(), *db));
                return gpu.moe_combine(o, outs.buffer(), table, rows_at, weights_at, n, k, embd, db);
            }
            if let Some((ids, [gb, ub, db])) = &biases {
                // gpt-oss: each product without its affine step, then its expert's bias (`v * 1 + b`), the
                // activation, down and its bias. The rows of each run belong to the run's expert.
                let g = weights(gate.expect("gpt-oss's experts have a gate"));
                x.product(
                    gpu,
                    g,
                    gate.is_some_and(|g| g.w.a4()),
                    n_e,
                    ff,
                    0,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    g_buf.buffer_mut(),
                    None,
                    false,
                )?;
                x.product(
                    gpu,
                    weights(up),
                    up.w.a4(),
                    n_e,
                    ff,
                    0,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    u_buf.buffer_mut(),
                    None,
                    false,
                )?;
                // The gate and up biases in the activation, the down bias in the sum: the same values as adding
                // each in a pass of its own, which took 7% of a 4,000-token prompt.
                gpu.swiglu_oai(g_buf.buffer_mut(), u_buf.buffer(), total * ff, Some((ids.buffer(), gb, ub, ff)))?;
                let mut a = MoeInput::new(g_buf.buffer(), total, ff, fast, fp4);
                a.product(
                    gpu,
                    weights(down),
                    down.w.a4(),
                    n_e,
                    embd,
                    0,
                    embd,
                    &runs,
                    table,
                    runs_at,
                    outs.buffer_mut(),
                    None,
                    false,
                )?;
                let db = Some((ids.buffer(), *db));
                return gpu.moe_combine(o, outs.buffer(), table, rows_at, weights_at, n, k, embd, db);
            }
            if fused {
                // gate and up rows of each expert in one tensor: gate first, then up, both with up's scale.
                x.product(
                    gpu,
                    weights(up),
                    up.w.a4(),
                    n_e,
                    2 * ff,
                    0,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    g_buf.buffer_mut(),
                    us,
                    true,
                )?;
                x.product(
                    gpu,
                    weights(up),
                    up.w.a4(),
                    n_e,
                    2 * ff,
                    ff,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    u_buf.buffer_mut(),
                    us,
                    true,
                )?;
            } else if let Some(g) = gate {
                x.product(
                    gpu,
                    weights(g),
                    gate.is_some_and(|g| g.w.a4()),
                    n_e,
                    ff,
                    0,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    g_buf.buffer_mut(),
                    gs,
                    true,
                )?;
                x.product(
                    gpu,
                    weights(up),
                    up.w.a4(),
                    n_e,
                    ff,
                    0,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    u_buf.buffer_mut(),
                    us,
                    true,
                )?;
            } else {
                // Experts without a gate (nemotron_h_moe): up alone, where the activation reads it.
                x.product(
                    gpu,
                    weights(up),
                    up.w.a4(),
                    n_e,
                    ff,
                    0,
                    ff,
                    &runs,
                    table,
                    runs_at,
                    g_buf.buffer_mut(),
                    us,
                    true,
                )?;
            }
            self.expert_gate(gpu, g_buf.buffer_mut(), u_buf.buffer(), total * ff, gelu_k)?;
            // down, with no affine step: the down scale comes in the sum (`moe_combine`).
            let mut a = MoeInput::new(g_buf.buffer(), total, ff, fast, fp4);
            a.product(
                gpu,
                weights(down),
                down.w.a4(),
                n_e,
                embd,
                0,
                embd,
                &runs,
                table,
                runs_at,
                outs.buffer_mut(),
                None,
                false,
            )?;
            return gpu.moe_combine(o, outs.buffer(), table, rows_at, weights_at, n, k, embd, None);
        }
        assert!(!biased, "gpt-oss's experts take the grouped products above");
        let mut hx = gpu.scratch(total * embd)?;
        gpu.gather_rows(h, hx.buffer_mut(), table_gpu.buffer(), 0, total, embd, n)?;
        let mut by = gpu.scratch(n * [2 * ff, embd].into_iter().max().unwrap_or(0))?;
        let (mut g_buf, mut u_buf, mut outs) =
            (gpu.scratch(n * ff)?, gpu.scratch(u_values(n))?, gpu.scratch(total * embd)?);
        let sc = |l: &Linear, e: usize| l.scale.as_ref().map_or(1.0, |s| s[e]);
        for &(e, first, m) in &runs {
            // `kernels::linear_rows(.., Some(scale))`: always `v * s + b`, with no bias.
            if fused {
                let w = weights(up);
                self.launch_products(
                    &[(w, e * 2 * ff, 2 * ff)],
                    hx.buffer(),
                    first * embd,
                    m * embd,
                    m,
                    by.buffer_mut(),
                )?;
                let s = sc(up, e);
                gpu.finish(by.buffer(), 0, g_buf.buffer_mut(), 0, None, m, ff, 0, ff, true, s)?;
                gpu.finish(by.buffer(), 0, u_buf.buffer_mut(), 0, None, m, ff, ff, ff, true, s)?;
            } else if let Some(g) = gate {
                let parts = [(weights(g), e * ff, ff), (weights(up), e * ff, ff)];
                self.launch_products(&parts, hx.buffer(), first * embd, m * embd, m, by.buffer_mut())?;
                gpu.finish(by.buffer(), 0, g_buf.buffer_mut(), 0, None, m, ff, 0, ff, true, sc(g, e))?;
                gpu.finish(by.buffer(), ff * m, u_buf.buffer_mut(), 0, None, m, ff, 0, ff, true, sc(up, e))?;
            } else {
                // Experts without a gate (nemotron_h_moe): up alone, where the activation reads it.
                let parts = [(weights(up), e * ff, ff)];
                self.launch_products(&parts, hx.buffer(), first * embd, m * embd, m, by.buffer_mut())?;
                gpu.finish(by.buffer(), 0, g_buf.buffer_mut(), 0, None, m, ff, 0, ff, true, sc(up, e))?;
            }
            // swiglu, or gemma4's geglu with the CPU's constant; then down into this expert's rows of the outputs.
            self.expert_gate(gpu, g_buf.buffer_mut(), u_buf.buffer(), m * ff, gelu_k)?;
            self.launch_products(&[(weights(down), e * embd, embd)], g_buf.buffer(), 0, m * ff, m, by.buffer_mut())?;
            // `kernels::linear_rows(.., None, None)`: no affine step; the down scale comes in the sum.
            gpu.finish(by.buffer(), 0, outs.buffer_mut(), first * embd, None, m, embd, 0, embd, false, 1.0)?;
        }
        gpu.moe_combine(o, outs.buffer(), table_gpu.buffer(), rows_at, weights_at, n, k, embd, None)
    }

    /// The router's logits for the `n` rows of `x` on the GPU, as `kernels::linear(x, n, router, bias, None)`:
    /// no affine step, or with gpt-oss's bias (from `extra`) `v * 1 + b`. One token's products are laid out
    /// as the logits already, so the bias is added (`v + b`, the same bits) instead of a `finish`.
    pub(super) fn router_logits_on_gpu(
        &self,
        gpu: &Gpu,
        router: &kernels::Matrix,
        extra: Option<&GpuExperts>,
        x: &crate::kernels::gpu::GpuBuffer,
        n: usize,
    ) -> Result<crate::kernels::gpu::pool::PooledBuffer> {
        let (embd, n_expert) = (self.config.n_embd, self.config.n_expert);
        let rw = router.gpu_weights().expect("the router is on the GPU");
        let rb = extra.and_then(|x| x.router_bias.as_ref());
        let mut logits = gpu.scratch(n * n_expert)?;
        if n == 1 {
            self.launch_products(&[(rw, 0, n_expert)], x, 0, embd, 1, logits.buffer_mut())?;
            if let Some(rb) = rb {
                gpu.add(logits.buffer_mut(), 0, rb.buffer(), 0, n_expert)?;
            }
        } else {
            let mut by = gpu.scratch(n * n_expert)?;
            self.launch_products(&[(rw, 0, n_expert)], x, 0, n * embd, n, by.buffer_mut())?;
            gpu.finish(by.buffer(), 0, logits.buffer_mut(), 0, rb, n, n_expert, 0, n_expert, rb.is_some(), 1.0)?;
        }
        Ok(logits)
    }

    /// `Model::route` on the GPU (`moe_route`, the same arithmetic) from the `n` tokens' router `logits`
    /// (which become the scores): returns the chosen experts, the bits of `n * n_expert_used` u32 in f32
    /// slots, and writes into `table` each slot's row (from `rows_at`), weight (from `weights_at`) and down
    /// scale (after the weights), as `moe_combine` reads them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn route_on_gpu(
        &self,
        gpu: &Gpu,
        extra: &GpuExperts,
        logits: &mut crate::kernels::gpu::pool::PooledBuffer,
        n: usize,
        table: &mut crate::kernels::gpu::GpuBuffer,
        rows_at: usize,
        weights_at: usize,
    ) -> Result<crate::kernels::gpu::pool::PooledBuffer> {
        let (k, n_expert) = (self.config.n_expert_used, self.config.n_expert);
        let mut ids = gpu.scratch(n * k)?;
        gpu.moe_route(
            logits.buffer_mut(),
            0,
            n,
            n_expert,
            k,
            self.route_rule(),
            extra.bias.as_ref(),
            extra.down_scales.as_ref(),
            ids.buffer_mut(),
            0,
            table,
            rows_at,
            weights_at,
            if self.config.inkling.is_some() { 1e-20 } else { crate::model::MOE_WEIGHT_FLOOR },
        )?;
        Ok(ids)
    }

    /// [`Model::experts_on_gpu`] for `n` tokens, a token at a time where the slots need it, with nothing going to the
    /// CPU and back: the router's logits, `moe_route` (`Model::route`'s arithmetic, on the GPU) for all the tokens,
    /// then gate and up for each token's chosen experts in one launch a token (`product_one_moe`, or
    /// `product_fast_moe` in the fast mode), the gate, down for all the slots in one launch, and `moe_combine`.
    /// Each expert's products are those of the general path (the same kernels' arithmetic with that expert's rows
    /// and scale), so the bits are, and a token's are those of a call of that token alone; what goes is a download
    /// and an upload per block and a few launches per chosen expert, which for gemma-4-26B were most of a generated
    /// token's 3,000 launches.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_by_token(
        &self,
        gpu: &Gpu,
        extra: &GpuExperts,
        router: &kernels::Matrix,
        gate: Option<&Linear>,
        up: &Linear,
        down: &Linear,
        fused: bool,
        h: &crate::kernels::gpu::GpuBuffer,
        router_input: Option<&crate::kernels::gpu::GpuBuffer>,
        o: &mut crate::kernels::gpu::GpuBuffer,
        n: usize,
        gelu: bool,
    ) -> Result<()> {
        let c = &self.config;
        let slots = n * c.n_expert_used;
        fn weights(l: &Linear) -> &kernels::gpu::GpuWeights {
            l.w.gpu_weights().expect("the experts are on the GPU")
        }
        let mut logits = self.router_logits_on_gpu(gpu, router, Some(extra), router_input.unwrap_or(h), n)?;
        // moe_combine's table: the slots' rows (`t k + s`, as moe_route writes them), weights, then down scales; and
        // the chosen experts, token by token.
        let mut table = gpu.scratch(3 * slots)?;
        let ids = self.route_on_gpu(gpu, extra, &mut logits, n, table.buffer_mut(), 0, slots)?;
        self.experts_from_ids(
            gpu,
            extra,
            gate.map(weights),
            weights(up),
            weights(down),
            c.n_expert,
            extra.up_scales.as_ref(),
            fused,
            h,
            ids.buffer(),
            ids.buffer(),
            table.buffer(),
            o,
            n,
            gelu,
            &mut |_| Ok(()),
        )
    }

    /// [`Model::experts_by_token`] from the routing on: the products of each slot's expert, the activation, and
    /// `moe_combine` with `table` (as `moe_route` wrote it). `ids` holds each slot's expert as its number among
    /// the `n_expert` experts that `gate`, `up` and `down` hold: the model's own tensors and numbers, or a store's
    /// slots (`Model::experts_cached`); `experts` the model's own numbers, by which gpt-oss's biases are read. `before_sum` is given the slots' rows after the last product is queued:
    /// the store puts there the rows it computed elsewhere.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_from_ids(
        &self,
        gpu: &Gpu,
        extra: &GpuExperts,
        gate: Option<&kernels::gpu::GpuWeights>,
        up: &kernels::gpu::GpuWeights,
        down: &kernels::gpu::GpuWeights,
        n_expert: usize,
        up_scales: Option<&GpuVec>,
        fused: bool,
        h: &crate::kernels::gpu::GpuBuffer,
        ids: &crate::kernels::gpu::GpuBuffer,
        experts: &crate::kernels::gpu::GpuBuffer,
        table: &crate::kernels::gpu::GpuBuffer,
        o: &mut crate::kernels::gpu::GpuBuffer,
        n: usize,
        gelu: bool,
        before_sum: &mut dyn FnMut(&mut crate::kernels::gpu::GpuBuffer) -> Result<()>,
    ) -> Result<()> {
        let c = &self.config;
        let (embd, ff, k) = (c.expert_embd(), c.n_ff_exp, c.n_expert_used);
        let slots = n * k;
        let fast = self.precision == crate::model::Precision::Fast;
        // Each token's row packed once, in the fast mode, for the products that read it (gate and up; their weights
        // usually share a packing); a product whose weights take another packs its own.
        let packed_rows = match up.fast_packing().filter(|_| fast) {
            Some(packing) => (0..n)
                .map(|t| gpu.pack(h, t * embd, 1, embd, packing))
                .collect::<crate::kernels::gpu::Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        // Rows `row_offset .. + rows` of each chosen expert's `expert_rows`, as the general path's products compute
        // them, into `dst` slot after slot: for gate and up a launch for each token (its row of `x` for its `k`
        // slots), for down one launch for all the slots (a row of `x` each).
        let product = |w: &kernels::gpu::GpuWeights,
                       expert_rows: usize,
                       row_offset: usize,
                       rows: usize,
                       x: &crate::kernels::gpu::GpuBuffer,
                       per_slot: bool,
                       dst: &mut crate::kernels::gpu::GpuBuffer,
                       scales: Option<&GpuVec>,
                       affine: bool|
         -> Result<()> {
            let cols = w.cols();
            // (the first slot, slots, the row of x from which) of each launch
            let launches: Vec<(usize, usize, usize)> =
                if per_slot { vec![(0, slots, 0)] } else { (0..n).map(|t| (t * k, k, t * cols)).collect() };
            for (t, &(first, count, x_at)) in launches.iter().enumerate() {
                let dst_at = first * rows;
                if fast && let Some(packing) = w.fast_packing() {
                    let fresh;
                    let packed = match packed_rows.get(t).filter(|p| !per_slot && p.packing() == packing) {
                        Some(row) => row,
                        None => {
                            fresh = gpu.pack(x, x_at, if per_slot { slots } else { 1 }, cols, packing)?;
                            &fresh
                        }
                    };
                    gpu.product_fast_moe(
                        w,
                        n_expert,
                        expert_rows,
                        row_offset,
                        rows,
                        ids,
                        first,
                        count,
                        packed,
                        per_slot,
                        dst,
                        dst_at,
                        scales,
                        affine,
                    )?;
                    continue;
                }
                let x_step = if per_slot { cols } else { 0 };
                if fast && let Some(rewrite) = w.fast_rewrite() {
                    // As llama.cpp's CPU backend does: BF16 weights' activations rounded to bfloat16 first; those
                    // of formats packed without integer kernels packed and dequantised.
                    let rounded = gpu.rewrite(x, x_at, if per_slot { slots } else { 1 }, cols, rewrite)?;
                    gpu.product_one_moe(
                        w,
                        n_expert,
                        expert_rows,
                        row_offset,
                        rows,
                        ids,
                        first,
                        count,
                        rounded.buffer(),
                        0,
                        x_step,
                        dst,
                        dst_at,
                        scales,
                        affine,
                    )?;
                    continue;
                }
                gpu.product_one_moe(
                    w,
                    n_expert,
                    expert_rows,
                    row_offset,
                    rows,
                    ids,
                    first,
                    count,
                    x,
                    x_at,
                    x_step,
                    dst,
                    dst_at,
                    scales,
                    affine,
                )?;
            }
            Ok(())
        };
        // Gate and up, each `v * s + 0` with the expert's scale (`kernels::linear_rows(.., Some(scale))`); a
        // fused tensor's two halves both take the up tensor's scale, as in the general path.
        let second = if fused || gate.is_some() { slots * ff } else { 1 };
        let (mut g_buf, mut u_buf) = (gpu.scratch(slots * ff)?, gpu.scratch(second)?);
        let gate_scales = extra.gate_scales.as_ref();
        let mut outs = gpu.scratch(slots * embd)?;
        if let (Some(gb), Some(ub), Some(db)) = (&extra.gate_bias, &extra.up_bias, &extra.down_bias) {
            // gpt-oss: as the general path, each product without its affine step, then its expert's bias; the
            // slots' experts are `ids`.
            let g = gate.expect("gpt-oss's experts have a gate");
            product(g, ff, 0, ff, h, false, g_buf.buffer_mut(), None, false)?;
            product(up, ff, 0, ff, h, false, u_buf.buffer_mut(), None, false)?;
            // The biases in the activation and the sum, as in the general path.
            gpu.swiglu_oai(g_buf.buffer_mut(), u_buf.buffer(), slots * ff, Some((experts, gb, ub, ff)))?;
            product(down, embd, 0, embd, g_buf.buffer(), true, outs.buffer_mut(), None, false)?;
            before_sum(outs.buffer_mut())?;
            return gpu.moe_combine(o, outs.buffer(), table, 0, slots, n, k, embd, Some((experts, db)));
        }
        if fused {
            let w = up;
            product(w, 2 * ff, 0, ff, h, false, g_buf.buffer_mut(), up_scales, true)?;
            product(w, 2 * ff, ff, ff, h, false, u_buf.buffer_mut(), up_scales, true)?;
        } else if let Some(g) = gate {
            product(g, ff, 0, ff, h, false, g_buf.buffer_mut(), gate_scales, true)?;
            product(up, ff, 0, ff, h, false, u_buf.buffer_mut(), up_scales, true)?;
        } else {
            // Experts without a gate (nemotron_h_moe): up alone, where the activation reads it.
            product(up, ff, 0, ff, h, false, g_buf.buffer_mut(), up_scales, true)?;
        }
        let gelu_k = gelu.then(|| (2.0 / std::f32::consts::PI).sqrt());
        self.expert_gate(gpu, g_buf.buffer_mut(), u_buf.buffer(), slots * ff, gelu_k)?;
        // Down, each slot from its own row, no affine step (the down scale comes in the sum).
        product(down, embd, 0, embd, g_buf.buffer(), true, outs.buffer_mut(), None, false)?;
        before_sum(outs.buffer_mut())?;
        gpu.moe_combine(o, outs.buffer(), table, 0, slots, n, k, embd, None)
    }

    /// The experts' activation where they run on the CPU inside the GPU pass (`Model::moe`'s `act`).
    pub(super) fn expert_act(&self, gelu: bool) -> crate::model::ffn::ExpertAct {
        use crate::model::ffn::ExpertAct;
        match &self.config.nemochonk {
            Some(ck) => ExpertAct::Relu2Clamped(ck.relu_clamp),
            None if self.config.arch == crate::model::config::Architecture::NemotronHMoe => ExpertAct::Relu2,
            None if gelu => ExpertAct::Gelu,
            None => ExpertAct::Swiglu,
        }
    }

    /// The experts' activation on the GPU (`Model::moe`'s): swiglu, gemma4's geglu with `gelu_k`, inkling2_loop's
    /// SITU, or nemotron_h_moe's relu(up)^2 (its experts have no gate: `g` holds up's values); `g` in place, with `u`.
    fn expert_gate(
        &self,
        gpu: &Gpu,
        g: &mut crate::kernels::gpu::GpuBuffer,
        u: &crate::kernels::gpu::GpuBuffer,
        count: usize,
        gelu_k: Option<f32>,
    ) -> Result<()> {
        // nemotron_h_moe's experts have no gate: `g` holds up's values, and the activation is relu(up)^2.
        if self.config.arch == crate::model::config::Architecture::NemotronHMoe {
            return gpu.relu_sqr(g, count);
        }
        // nemochonk's the same way, its activation bounded.
        if let Some(ck) = &self.config.nemochonk {
            return super::nemochonk::steps::relu_sqr_clamped(gpu, g, count, ck.relu_clamp);
        }
        match &self.config.inkling {
            Some(k) => Ok(gpu.situ(g, u, count, k.situ_beta, k.situ_lb)?),
            None => Ok(gpu.gate(g, 0, u, 0, count, gelu_k)?),
        }
    }

    /// `Model::route`'s rules for [`kernels::cuda::Gpu::moe_route`].
    pub(super) fn route_rule(&self) -> kernels::gpu::MoeRoute {
        let c = &self.config;
        kernels::gpu::MoeRoute {
            gating: match c.gating {
                crate::model::config::MoeGating::Softmax => 0,
                crate::model::config::MoeGating::Sigmoid => 1,
                crate::model::config::MoeGating::SoftmaxWeight => 2,
            },
            renormalise: c.moe_renormalise,
            // inkling2_loop divides the chosen experts' weights by their sum plus 1e-20, so a sum that rounds to 0
            // does not divide by 0.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
            add_floor: c.inkling.is_some(),
            weights_scale: c.moe_weights_scale,
            n_groups: c.n_expert_groups,
            n_group_used: c.n_group_used,
        }
    }
}
