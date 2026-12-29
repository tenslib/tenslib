//! The feed-forward of a block: dense, split (phi3), and the mixtures of experts, with their routing.

use super::*;

/// An expert's activation in [`Model::moe`], where it is not fixed by the architecture (gpt-oss's `swiglu_oai`,
/// inkling2_loop's SITU).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum ExpertAct {
    /// `silu(gate) * up`.
    Swiglu,
    /// `gelu(gate) * up` (gemma4).
    Gelu,
    /// deepseek4's clamped SwiGLU with the block's limit L: `silu(min(gate, L)) * clip(up, -L, L)` when L is above
    /// 1e-6, else plain SwiGLU.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn (LLM_FFN_SILU with
    // swiglu_clamp_exp)
    SwigluClamp(f32),
    /// nemotron_h_moe's experts, which have no gate: `relu(up)^2`.
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::graph::build_ffn_layer
    // (LLM_FFN_RELU_SQR)
    Relu2,
    /// nemochonk's: the same of `L tanh(up / L)`, for its limit L.
    // UPSTREAM llama.cpp b3c4781 src/llama-graph.cpp build_relu_clamp
    Relu2Clamped(f32),
}

/// deepseek4's clamped SwiGLU: `g` and `u` clamped when `limit` is above 1e-6, then SwiGLU, written into `g`.
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml.c ggml_swiglu_clamp
pub(super) fn swiglu_clamp(g: &mut [f32], u: &[f32], limit: f32) {
    if limit > 1e-6 {
        let u: Vec<f32> = u.iter().map(|v| v.clamp(-limit, limit)).collect();
        g.iter_mut().for_each(|v| *v = v.min(limit));
        kernels::swiglu(g, &u);
    } else {
        kernels::swiglu(g, u);
    }
}

impl Model {
    /// The feed-forward of a block with routed experts, from its normed input `h`: the experts, and the shared expert
    /// gated by `sigmoid(h . gate_inp)` (qwen35moe's and qwen4exp's). `None` of the residual add and
    /// the post norms [`Model::feed_forward`] applies.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35moe.cpp llama_model_qwen35moe::graph::build_layer_ffn
    pub(super) fn experts_ffn(&self, ffn: &Ffn, h: &[f32], n: usize) -> Result<Vec<f32>> {
        let c = &self.config;
        let embd = c.n_embd;
        let Ffn::Experts { router, router_bias, gate, up, down, fused, shared, selection_bias } = ffn else {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "a block without routed experts where one was expected".into(),
            });
        };
        let mut f = self.moe(
            h,
            None,
            n,
            router,
            router_bias.as_deref(),
            gate.as_ref(),
            up,
            down,
            *fused,
            selection_bias.as_deref(),
            ExpertAct::Swiglu,
            None,
        )?;
        if let Some(shared) = shared {
            // The shared expert's output is added weighted by the sigmoid of h's dot product with
            // ffn_gate_inp_shexp, one gate value per token.
            let [mut g, u] = apply_group(h, n, [&shared.gate, &shared.up])?;
            kernels::swiglu(&mut g, &u);
            let sh = shared.down.apply(&g, n)?;
            match &shared.gate_inp {
                Some(gate_inp) => {
                    for ((f_row, sh_row), h_row) in
                        f.chunks_exact_mut(embd).zip(sh.chunks_exact(embd)).zip(h.chunks_exact(embd))
                    {
                        let weight = kernels::math::sigmoid(kernels::dot(h_row, gate_inp));
                        f_row.iter_mut().zip(sh_row).for_each(|(fi, si)| *fi += si * weight);
                    }
                }
                // deepseek2: the shared expert's output is added as it is, without a gate.
                None => add(&mut f, &sh),
            }
        }
        Ok(f)
    }

    /// The second half of a block: `x += ffn(norm(x))`, with gemma3's norm after it. The same for
    /// every architecture and both kinds of qwen35 block.
    pub(super) fn feed_forward(&self, block: &Block, x: &mut [f32], n: usize) -> Result<()> {
        let c = &self.config;
        let embd = c.n_embd;

        let mut h = x.to_vec();
        residual_norm(&mut h, embd, c.norm_groups, c.eps, &block.ffn_norm);
        let mut f = match &block.ffn {
            Ffn::Dense { gate, up, down } => {
                let [mut g, u] = apply_group(&h, n, [gate, up])?;
                match c.arch.dense_gate() {
                    // gemma3 and gemma4 gate with GELU (its tanh form) where the others use SiLU: down of
                    // gelu(gate) * up, gemma4's with each block's own width.
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma3.cpp llama_model_gemma3::graph
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
                    DenseGate::GeluTanh => kernels::geglu(&mut g, &u),
                    DenseGate::GeluErf => kernels::geglu_erf(&mut g, &u),
                    DenseGate::Silu => kernels::swiglu(&mut g, &u),
                }
                down.apply(&g, n)?
            }
            Ffn::Split { up, down } => {
                // phi3's up projection gives each token 2 * n_ff values: the first half is the gate (through
                // SiLU), the second the up values.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/phi3.cpp llama_model_phi3::graph: LLM_FFN_SWIGLU
                let u = up.apply(&h, n)?;
                let ff = c.n_ff;
                let (mut g, mut v) = (Vec::with_capacity(n * ff), Vec::with_capacity(n * ff));
                for row in u.chunks_exact(2 * ff) {
                    g.extend_from_slice(&row[..ff]);
                    v.extend_from_slice(&row[ff..]);
                }
                kernels::swiglu(&mut g, &v);
                down.apply(&g, n)?
            }
            Ffn::Experts { .. } => self.experts_ffn(&block.ffn, &h, n)?,
        };
        // gemma4's blocks with experts run the dense feed-forward and the experts side by side: the dense output
        // normed with ffn_post_norm_1, plus the experts' output (from x, the block's state after attention)
        // normed with ffn_post_norm_2.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
        if let Some(experts) = &block.experts {
            let mut moe = self.gemma4_moe(experts, x, n)?;
            kernels::rms_norm(&mut f, embd, c.eps, &experts.post_norm_1);
            kernels::rms_norm(&mut moe, embd, c.eps, &experts.post_norm_2);
            f.iter_mut().zip(&moe).for_each(|(a, b)| *a += b);
        }
        if let Some(norm) = &block.post_ffn_norm {
            // muse-glimmer's post-norms use an epsilon of their own, fixed in the graph.
            let eps = c.arch.traits().post_norm_eps.unwrap_or(c.eps);
            kernels::rms_norm(&mut f, embd, eps, norm);
        }
        // granite scales the sublayer's output by residual_scale before the residual add, when it is not 0.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/granite.cpp llama_model_granite::graph::build_layer_ffn
        if c.residual_scale != 0.0 {
            f.iter_mut().for_each(|v| *v *= c.residual_scale);
        }
        add(x, &f);
        Ok(())
    }

    /// gemma4's experts: the router reads x RMS-normed without a weight, times 1 / sqrt(n_embd) (in float32) and
    /// the router's `.scale` tensor; the experts read x normed with `ffn_pre_norm_2`; softmax gating, GELU
    /// experts.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::graph::graph
    pub(super) fn gemma4_moe(&self, experts: &Gemma4Experts, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let c = &self.config;
        let embd = c.n_embd;
        let mut r = x.to_vec();
        kernels::rms_norm(&mut r, embd, c.eps, &vec![1.0; embd]);
        let inv = 1.0 / (embd as f32).sqrt();
        for row in r.chunks_exact_mut(embd) {
            row.iter_mut().zip(&experts.router_scale).for_each(|(v, s)| *v = *v * inv * s);
        }
        let mut h = x.to_vec();
        kernels::rms_norm(&mut h, embd, c.eps, &experts.pre_norm);
        self.moe(
            &h,
            Some(&r),
            n,
            &experts.router,
            None,
            experts.gate.as_ref(),
            &experts.up,
            &experts.down,
            experts.fused,
            None,
            ExpertAct::Gelu,
            None,
        )
    }

    /// The routing of `moe`: from the router's logits for `n` tokens (`probs`, which become the
    /// scores), each token's `n_expert_used` experts in the order they are chosen, and their weights;
    /// `chosen[t * k + slot]`, `weights[t * k + slot]`. Shared by the CPU and the GPU forward pass.
    pub(crate) fn route(&self, probs: &mut [f32], n: usize, selection_bias: Option<&[f32]>) -> (Vec<usize>, Vec<f32>) {
        let c = &self.config;
        let k = c.n_expert_used;
        let mut chosen = Vec::with_capacity(n * k);
        let mut weights = Vec::with_capacity(n * k);
        for t in 0..n {
            let p = &mut probs[t * c.n_expert..(t + 1) * c.n_expert];
            // nemochonk with router_bias_space "logit": chosen by the logits plus the bias.
            // UPSTREAM llama.cpp b3c4781 src/llama-graph.cpp llm_graph_context::build_moe_ffn (router_bias_on_logits)
            let logits = c.nemochonk.as_ref().is_some_and(|ck| ck.bias_on_logits).then(|| p.to_vec());
            // The scores: a softmax of the router's logits, or (lfm2moe with expert_gating_func 2, and others) a
            // sigmoid of each.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
            match c.gating {
                config::MoeGating::Softmax => kernels::softmax(p),
                config::MoeGating::Sigmoid => p.iter_mut().for_each(|v| *v = kernels::math::sigmoid(*v)),
                // gpt-oss: chosen by the raw logits; the weights below.
                config::MoeGating::SoftmaxWeight => {}
            }
            // With a selection bias (exp_probs_b), the experts are chosen by score plus bias, but weighted by the
            // score alone.
            let chosen_by: Vec<f32> = match selection_bias {
                Some(bias) => logits.as_deref().unwrap_or(p).iter().zip(bias).map(|(s, b)| s + b).collect(),
                None => p.to_vec(),
            };
            // On equal scores the lower expert index wins (llama.cpp leaves ties undefined: its CPU sort is not
            // stable).
            // Ordered by total_cmp, highest first, with a stable sort; the GPU's `moe_route` does the same, so
            // both devices choose the same experts.
            let mut chosen_by = chosen_by;
            // With expert groups (deepseek2's), only the n_group_used groups whose two best (biased) scores have
            // the highest sum stay; the other groups' experts cannot be chosen. Groups are ordered as experts
            // are: the lower index wins on equal sums.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
            if c.n_expert_groups > 1 {
                let per = c.n_expert / c.n_expert_groups;
                let group_score: Vec<f32> = chosen_by
                    .chunks_exact(per)
                    .map(|g| {
                        let mut best: Vec<f32> = g.to_vec();
                        best.sort_by(|a, b| b.total_cmp(a));
                        best.iter().take(2).sum()
                    })
                    .collect();
                let mut groups: Vec<usize> = (0..c.n_expert_groups).collect();
                groups.sort_by(|&a, &b| group_score[b].total_cmp(&group_score[a]));
                for &g in &groups[c.n_group_used..] {
                    chosen_by[g * per..(g + 1) * per].fill(f32::NEG_INFINITY);
                }
            }
            let mut order: Vec<usize> = (0..c.n_expert).collect();
            order.sort_by(|&a, &b| chosen_by[b].total_cmp(&chosen_by[a]));
            let selected = &order[..k];
            // gpt-oss chooses its experts by the raw logits and weights them by a softmax over the chosen logits
            // alone, with no renormalisation after it.
            // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
            // (LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT)
            if c.gating == config::MoeGating::SoftmaxWeight {
                let mut w: Vec<f32> = selected.iter().map(|&e| p[e]).collect();
                kernels::softmax(&mut w);
                chosen.extend_from_slice(selected);
                weights.extend_from_slice(&w);
                continue;
            }
            let sum: f32 = selected.iter().map(|&e| p[e]).sum();
            for &e in selected {
                chosen.push(e);
                // The weights are renormalised to sum to 1 where the model asks for it (expert_weights_norm),
                // the sum held at least at MOE_WEIGHT_FLOOR, then multiplied by expert_weights_scale unless it is
                // 0 or 1 (`ModelConfig::moe_weights_scale` is 1 then). inkling2_loop divides by the sum plus 1e-20
                // instead.
                // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
                // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_hparams:
                // expert_weights_norm_eps 1e-20.
                let total = if c.inkling.is_some() { sum + 1e-20 } else { sum.max(MOE_WEIGHT_FLOOR) };
                let w = if c.moe_renormalise { p[e] / total } else { p[e] };
                weights.push(if c.moe_weights_scale != 1.0 { w * c.moe_weights_scale } else { w });
            }
        }
        (chosen, weights)
    }

    /// The mixture of experts of llama, qwen35moe, lfm2moe and gemma4 (and the others built on it): softmax
    /// gating (lfm2moe: as `expert_gating_func` says), the top `n_expert_used` experts per token
    /// (lfm2moe: by the score plus `selection_bias`), their weights renormalised (with a floor on the
    /// sum), each expert a SwiGLU (gemma4: `gelu`, a GEGLU); with `fused`, each expert's gate and up rows
    /// are one tensor (qwen35moe, gemma4). The router reads `router_input` when given (gemma4's own
    /// normed input), else `h`.
    ///
    /// An expert's output is multiplied by its down projection's scale first and by its weight after, then
    /// added.
    ///
    /// `routed`: the chosen experts and their weights where they were chosen already, with this arithmetic
    /// (the GPU's `moe_route`, `Model::experts_on_gpu`); the router is then not run here.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe(
        &self,
        h: &[f32],
        router_input: Option<&[f32]>,
        n: usize,
        router: &Matrix,
        router_bias: Option<&[f32]>,
        gate: Option<&Linear>,
        up: &Linear,
        down: &Linear,
        fused: bool,
        selection_bias: Option<&[f32]>,
        act: ExpertAct,
        routed: Option<(Vec<usize>, Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let embd = c.expert_embd();
        let k = c.n_expert_used;
        // First the routing of every token: its chosen experts in order, and their weights.
        let (chosen, weights) = match routed {
            Some(routed) => routed,
            None => {
                // The router's logits, with its bias where it has one (gpt-oss).
                let mut probs = kernels::linear(router_input.unwrap_or(h), n, router, router_bias, None)?;
                self.route(&mut probs, n, selection_bias)
            }
        };

        let results = self.moe_results(h, n, gate, up, down, fused, act, &chosen, None, true)?;

        // Last, each token's sum over its experts in the order they were chosen, as the graph adds them:
        // `out[t] += (y * sc) * we`.
        let mut out = vec![0.0f32; n * embd];
        for t in 0..n {
            for slot in 0..k {
                let i = t * k + slot;
                let scale = down.scale.as_ref().map_or(1.0, |s| s[chosen[i]]);
                for (o, yi) in out[t * embd..(t + 1) * embd].iter_mut().zip(&results[i * embd..(i + 1) * embd]) {
                    *o += yi * scale * weights[i];
                }
            }
        }
        Ok(out)
    }

    /// The experts' outputs of [`Model::moe`] before its sum: `results[i]` (a row of `n_embd` values) for slot
    /// `i = t * n_expert_used + s`, token `t`'s `s`-th chosen expert (`chosen[i]`), without the down scale or the
    /// routing weight. With `only`, the slots it marks alone are computed (the others' rows stay zero): the
    /// experts a store on the GPU does not hold (`Model::experts_cached`, whose sum adds gpt-oss's down bias itself:
    /// `down_bias` false). Each row is the same whichever slots
    /// are computed beside it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_results(
        &self,
        h: &[f32],
        n: usize,
        gate: Option<&Linear>,
        up: &Linear,
        down: &Linear,
        fused: bool,
        act: ExpertAct,
        chosen: &[usize],
        only: Option<&[bool]>,
        down_bias: bool,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let gelu = act == ExpertAct::Gelu;
        let (embd, ff) = (c.expert_embd(), c.n_ff_exp);
        let k = c.n_expert_used;
        // Then each expert once, for all the tokens that chose it: a product of m rows gives each row
        // the bits of a product of that row alone (`kernels::linear_rows`), so this is the per-token
        // computation of the graph, with each weight row read once per batch instead of once per token.
        //
        // The experts' products are many and small (a few tokens each in a prompt, one in a reply), so they
        // are not spread over the threads one by one: one job takes every expert's gate and up rows, in
        // pieces of EXPERT_ROWS rows, and a second job their down rows. Each piece is the same product of the
        // same rows on one thread (`kernels::pool`: a job inside a piece runs there), so the values are
        // those of the expert-by-expert loop.
        const EXPERT_ROWS: usize = 128;
        let mut slots_of: Vec<Vec<usize>> = vec![Vec::new(); c.n_expert];
        for (i, &e) in chosen.iter().enumerate() {
            if only.is_none_or(|only| only[i]) {
                slots_of[e].push(i);
            }
        }
        let used: Vec<usize> = (0..c.n_expert).filter(|&e| !slots_of[e].is_empty()).collect();
        // Each expert's input made ready (packed) once for all its pieces of rows, an expert a task; for one
        // token every expert reads the same row, made ready once (`input_of[u]`: which of `inputs`).
        let (inputs, input_of): (Vec<kernels::PreparedInput>, Vec<usize>) = if n == 1 {
            (vec![kernels::PreparedInput::new(h.to_vec(), 1, &up.w)], vec![0; used.len()])
        } else {
            let mut inputs: Vec<Option<kernels::PreparedInput>> = (0..used.len()).map(|_| None).collect();
            kernels::pool::global().for_each_chunk_mut(&mut inputs, 1, |u, slot| {
                let x = slots_of[used[u]].iter().flat_map(|&i| &h[i / k * embd..(i / k + 1) * embd]).copied().collect();
                slot[0] = Some(kernels::PreparedInput::new(x, slots_of[used[u]].len(), &up.w));
            });
            (inputs.into_iter().map(|p| p.expect("prepared")).collect(), (0..used.len()).collect())
        };
        let sc = |l: &Linear, e: usize| l.scale.as_ref().map_or(1.0, |s| s[e]);
        // The rows of `up` per expert: qwen35moe's fused tensor holds the gate rows, then the up rows.
        let up_rows = if fused { 2 * ff } else { ff };
        let pieces = |rows: usize| (0..rows).step_by(EXPERT_ROWS).map(move |r| (r, EXPERT_ROWS.min(rows - r)));
        // (expert of `used`, the matrix, its first row, rows)
        let mut first: Vec<(usize, &Linear, usize, usize)> = Vec::new();
        for (u, &e) in used.iter().enumerate() {
            first.extend(pieces(up_rows).map(|(r, rows)| (u, up, e * up_rows + r, rows)));
            if let Some(g) = gate.filter(|_| !fused) {
                first.extend(pieces(ff).map(|(r, rows)| (u, g, e * ff + r, rows)));
            }
        }
        let products = |list: &[(usize, &Linear, usize, usize)],
                        inputs: &[kernels::PreparedInput],
                        input_of: &[usize],
                        with_scale: bool| {
            let mut outs: Vec<Result<Vec<f32>>> = (0..list.len()).map(|_| Ok(Vec::new())).collect();
            kernels::pool::global().for_each_chunk_mut(&mut outs, 1, |i, out| {
                let (u, l, row, rows) = list[i];
                let scale = with_scale.then(|| sc(l, used[u]));
                // gpt-oss's expert biases: one value per weight row, added to the expert's product.
                let wanted = down_bias || !std::ptr::eq(l, down);
                let bias = l.bias.as_ref().filter(|_| wanted).map(|b| &b[row..row + rows]);
                out[0] = kernels::linear_rows_prepared(&inputs[input_of[u]], &l.w, row, rows, bias, scale);
            });
            outs.into_iter().collect::<Result<Vec<_>>>()
        };
        // Lays the pieces of one matrix out as its whole product: token t's values in order.
        let gather = |m: usize, width: usize, parts: &[(usize, &Vec<f32>)]| {
            let mut whole = vec![0.0f32; m * width];
            for &(r, part) in parts {
                let rows = part.len() / m;
                for t in 0..m {
                    whole[t * width + r..t * width + r + rows].copy_from_slice(&part[t * rows..(t + 1) * rows]);
                }
            }
            whole
        };
        let first_out = products(&first, &inputs, &input_of, true)?;
        // Each expert's activation, as before: geglu or swiglu of gate and up, or silu of up. The experts'
        // activations are independent, so they are shared out over the threads, an expert a task (each
        // computed as before, so with the same bits): one token's eight on one thread took longer than reading
        // their weights (Qwen3-30B-A3B: 229 us a block, the defined exp of 6,144 values).
        let mut acts: Vec<Option<kernels::PreparedInput>> = (0..used.len()).map(|_| None).collect();
        let act_of = |u: usize| -> Vec<f32> {
            let e = used[u];
            let m = slots_of[e].len();
            let of = |want: &Linear, base: usize| -> Vec<(usize, &Vec<f32>)> {
                first
                    .iter()
                    .zip(&first_out)
                    .filter(|((pu, l, _, _), _)| *pu == u && std::ptr::eq(*l, want))
                    .map(|((_, _, row, _), out)| (row - base, out))
                    .collect()
            };
            if fused {
                let gu = gather(m, 2 * ff, &of(up, e * 2 * ff));
                let (mut g, mut v) = (Vec::with_capacity(m * ff), Vec::with_capacity(m * ff));
                for row in gu.chunks_exact(2 * ff) {
                    g.extend_from_slice(&row[..ff]);
                    v.extend_from_slice(&row[ff..]);
                }
                if let Some(k) = &c.inkling {
                    // inkling2_loop's experts use SITU: beta * tanh(gate / beta) * sigmoid(gate), times
                    // linear_beta * tanh(up / linear_beta).
                    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn:
                    // LLM_FFN_SITU
                    kernels::situ(&mut g, &v, k.situ_beta, k.situ_lb)
                } else if gelu {
                    kernels::geglu(&mut g, &v)
                } else {
                    kernels::swiglu(&mut g, &v)
                }
                g
            } else {
                let mut v = gather(m, ff, &of(up, e * ff));
                match gate {
                    Some(gl) => {
                        let mut g = gather(m, ff, &of(gl, e * ff));
                        if gelu {
                            kernels::geglu(&mut g, &v)
                        } else if c.arch == Architecture::GptOss {
                            kernels::swiglu_oai(&mut g, &v)
                        } else if let ExpertAct::SwigluClamp(limit) = act {
                            swiglu_clamp(&mut g, &v, limit)
                        } else {
                            kernels::swiglu(&mut g, &v)
                        }
                        g
                    }
                    None => {
                        match act {
                            ExpertAct::Relu2 => nemotron_h::relu2(&mut v),
                            ExpertAct::Relu2Clamped(limit) => nemochonk::relu2_clamped(&mut v, limit),
                            _ => kernels::silu(&mut v),
                        }
                        v
                    }
                }
            }
        };
        // Each made ready for the down products in the same task.
        kernels::pool::global().for_each_chunk_mut(&mut acts, 1, |u, slot| {
            slot[0] = Some(kernels::PreparedInput::new(act_of(u), slots_of[used[u]].len(), &down.w));
        });
        let acts: Vec<kernels::PreparedInput> = acts.into_iter().map(|p| p.expect("prepared")).collect();
        let mut second: Vec<(usize, &Linear, usize, usize)> = Vec::new();
        for (u, &e) in used.iter().enumerate() {
            second.extend(pieces(embd).map(|(r, rows)| (u, down, e * embd + r, rows)));
        }
        let second_out = products(&second, &acts, &(0..used.len()).collect::<Vec<_>>(), false)?;
        // `results[t * k + slot]` is the output of token t's slot-th expert.
        let mut results = vec![0.0f32; n * k * embd];
        for (u, &e) in used.iter().enumerate() {
            let parts: Vec<(usize, &Vec<f32>)> = second
                .iter()
                .zip(&second_out)
                .filter(|((pu, ..), _)| *pu == u)
                .map(|((_, _, row, _), out)| (row - e * embd, out))
                .collect();
            let y = gather(slots_of[e].len(), embd, &parts);
            for (row, &i) in y.chunks_exact(embd).zip(&slots_of[e]) {
                results[i * embd..(i + 1) * embd].copy_from_slice(row);
            }
        }
        Ok(results)
    }
}
