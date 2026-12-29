//! # inkling2_loop: Inkling 2 with a looped core
//!
//! Thinking Machines' Inkling-2-Mini. Its blocks share little with the others,
//! so its whole pass is here, on the CPU, and in `gpu/inkling.rs` on the GPU, step for step with the same bits:
//!
//! - **No RoPE.** Positions enter through a learned bias per query head: a low-rank relative-position query against a
//!   table with a row per distance, less a per-query sink logit, and in full-attention layers a factor tau that grows
//!   with the log of the position.
//! - **Short convolutions** on K, V and both block outputs, with input-dependent taps for K and V in full-attention
//!   layers. Their last inputs are each cache slot's recurrent state.
//! - **Attention over depth** in place of a residual stream: every `attn_res.block_size` layers the stream starts
//!   anew, and each sub-layer's input mixes the earlier blocks' normalised streams with the current one.
//! - **The loop**: layers `loop.start..loop.end` run `loop.count` times; each pass after the first starts again
//!   from the prelude's output and mixes a gated message from the previous pass into each sub-layer's input. Each
//!   pass keeps its own K, V and convolution state: the cache has a slot per layer and pass
//!   ([`crate::model::config::InklingConfig::slot`]).
//! - **Experts**: sigmoid routing and the SITU activation, through [`Model::moe`].
//!
//! The code is split into functions: `mix`, `clipn`, `convolve`, `control`, `attend` (attention with the
//! relative-position table), `inkling_layer` (one layer) and `forward_inkling` (the whole pass and the output).
//!
//! Its routing is sensitive to rounding, so two correct implementations of this model can differ by more than a
//! logit; a comparison takes several prompts, or looks at how close the routing choices were. The CPU and the GPU
//! pass give the same logits, bit for bit.

// The functions follow llama.cpp's graph one by one: clipn is its clip, attend its attention with the
// relative-position table, inkling_layer its build_layer, forward_inkling its graph and build_output. Against
// llama.cpp f6d944f6d5d3 on Inkling-2-Mini converted with --outtype auto (NVFP4 experts), the logits are about 0.2
// apart with the same most likely token, and greedy texts agree for a few dozen tokens before parting at a near-tie
// (the top two a few hundredths apart, in the other order in llama.cpp).

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_layer
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2-loop.cpp llama_model_inkling2_loop::graph::graph

use super::*;

/// One controller of a looped layer: `(1 - forget) * x + gain * message` from low-rank projections of both
/// (`control`).
#[derive(Debug, Clone)]
pub(super) struct Controller {
    /// `loop_{c}_ctrl_down`: [gate_rank, 2 * n_embd].
    pub(super) down: Linear,
    /// `loop_{c}_ctrl_gain`: [n_embd, gate_rank].
    pub(super) gain: Linear,
    /// `loop_{c}_ctrl_forget`: [n_embd, gate_rank].
    pub(super) forget: Linear,
}

/// What a core layer adds: the message queries and the controllers of its Q, K, V and FFN inputs, in that order.
#[derive(Debug, Clone)]
pub(super) struct Looped {
    /// `loop_msg_query`: four queries of `n_embd` values (Q, K, V, FFN).
    pub(super) msg_query: Vec<f32>,
    pub(super) ctrl: [Controller; 4],
}

/// One physical layer's weights.
#[derive(Debug, Clone)]
pub(super) struct InklingLayer {
    /// A sliding-window layer (`sliding_window_pattern`): one input norm, no taps, no tau.
    pub(super) swa: bool,
    /// `attn_norm` in a window layer (one); `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm` otherwise.
    pub(super) norms: Vec<Vec<f32>>,
    pub(super) q: Linear,
    pub(super) k: Linear,
    pub(super) v: Linear,
    pub(super) out: Linear,
    /// `attn_gate`: the sigmoid output gate, one value per query channel.
    pub(super) gate: Linear,
    /// `attn_sink_proj`: one sink logit per query head.
    pub(super) sink: Linear,
    /// `attn_rel`: the relative-position query, `n_rel` values per head.
    pub(super) rel: Linear,
    /// `attn_q_clip`: the per-channel query scale, [n_head, d].
    pub(super) q_clip: Vec<f32>,
    /// `attn_rel_bias`: one row of `n_rel` values per distance, `extent` rows.
    pub(super) rel_bias: Vec<f32>,
    /// `attn_rel_clip`: [n_head, n_rel].
    pub(super) rel_clip: Vec<f32>,
    /// `attn_k_conv`, `attn_v_conv`: [kv width, n_conv], the last column on the current token.
    pub(super) k_conv: Vec<f32>,
    pub(super) v_conv: Vec<f32>,
    /// `attn_k_conv_proj`, `attn_v_conv_proj`: the input-dependent taps of a full-attention layer,
    /// [n_head_kv * n_conv, n_embd].
    pub(super) k_taps: Option<Linear>,
    pub(super) v_taps: Option<Linear>,
    /// `attn_post_conv`: [n_embd, n_conv].
    pub(super) post_conv: Vec<f32>,
    /// `attn_res_query`: one query (window layers) or three (Q, K, V), every layer but the first.
    pub(super) attn_res_query: Option<Vec<f32>>,
    /// `ffn_res_query`: [n_embd].
    pub(super) ffn_res_query: Vec<f32>,
    pub(super) ffn_norm: Vec<f32>,
    /// `ffn_gate_inp`: the router, [n_expert, n_embd].
    pub(super) router: Matrix,
    /// `exp_probs_b.bias`: added to the scores for the choice only.
    pub(super) selection_bias: Option<Vec<f32>>,
    /// `ffn_gate_up_exps`: each expert's gate rows, then its up rows.
    pub(super) gate_up: Linear,
    pub(super) down: Linear,
    /// `ffn_post_conv`: [n_embd, n_conv].
    pub(super) ffn_post_conv: Vec<f32>,
    /// The message queries and controllers of a core layer (`loop.start <= il < loop.end`).
    pub(super) looped: Option<Looped>,
}

/// The weights of inkling2_loop beyond the token embedding, the output norm and the output.
#[derive(Debug, Clone)]
pub(super) struct InklingWeights {
    /// `token_embd_norm`: the RMS norm of the token embeddings.
    pub(super) embd_norm: Vec<f32>,
    /// `output_res_query`: the depth query before the output norm.
    pub(super) output_res_query: Vec<f32>,
    pub(super) layers: Vec<InklingLayer>,
}

impl InklingWeights {
    /// Every matrix of a product, the experts' in a group per layer (as `Model::matrices_split_mut`).
    ///
    /// The core's groups come before the other layers': the GPU is given the experts in this order as far as they fit
    /// (`Model::place`), and the core's run `loop_count` times a token.
    pub(super) fn matrices_split_mut(&mut self) -> (Vec<&mut Matrix>, Vec<Vec<&mut Matrix>>) {
        let mut all = Vec::new();
        let mut experts: Vec<(bool, Vec<&mut Matrix>)> = Vec::new();
        for l in &mut self.layers {
            let once = l.looped.is_none();
            all.extend([&mut l.q.w, &mut l.k.w, &mut l.v.w, &mut l.rel.w, &mut l.sink.w, &mut l.gate.w, &mut l.out.w]);
            all.extend(l.k_taps.iter_mut().chain(l.v_taps.iter_mut()).map(|t| &mut t.w));
            if let Some(lp) = &mut l.looped {
                for c in &mut lp.ctrl {
                    all.extend([&mut c.down.w, &mut c.gain.w, &mut c.forget.w]);
                }
            }
            all.push(&mut l.router);
            experts.push((once, vec![&mut l.gate_up.w, &mut l.down.w]));
        }
        // A stable sort: the core's in their order, then the others in theirs.
        experts.sort_by_key(|(once, _)| *once);
        (all, experts.into_iter().map(|(_, e)| e).collect())
    }
}

/// The values of an element-wise step one task takes when it is spread over the threads.
const ELEMENTWISE_CHUNK: usize = 16_384;

/// The epsilon of the depth mixes' and the controllers' RMS norms.
pub(super) const MIX_EPS: f32 = 1e-6;

/// `rms_norm(x, eps)` of each row of `width` values, without a weight.
fn rms_rows(x: &[f32], width: usize, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    kernels::rms_norm(&mut y, width, eps, &vec![1.0; width]);
    y
}

/// Attention over depth: each query's weights are a softmax, over the RMS-normalised states (the earlier blocks',
/// then `cur`; the order does not change the result), of state . query / sqrt(n_embd); the result is the weighted
/// sum of the normalised states. Returns [n, nq, embd] for `nq` queries of `embd` values.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::mix
fn mix(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], embd: usize) -> Vec<f32> {
    let nq = query.len() / embd;
    let n = cur.len() / embd;
    let states: Vec<Vec<f32>> =
        blocks.iter().map(|b| rms_rows(b, embd, MIX_EPS)).chain([rms_rows(cur, embd, MIX_EPS)]).collect();
    let dot = kernels::dot::implementation();
    let root = (embd as f32).sqrt();
    let mut out = vec![0.0f32; n * nq * embd];
    kernels::pool::global().for_each_chunk_mut(&mut out, nq * embd, |t, row| {
        for (j, o) in row.chunks_exact_mut(embd).enumerate() {
            let qj = &query[j * embd..(j + 1) * embd];
            let mut w: Vec<f32> = states.iter().map(|s| dot(&s[t * embd..(t + 1) * embd], qj) / root).collect();
            kernels::softmax(&mut w);
            for (s, &wm) in states.iter().zip(&w) {
                for (oi, &si) in o.iter_mut().zip(&s[t * embd..(t + 1) * embd]) {
                    *oi += wm * si;
                }
            }
        }
    });
    out
}

/// Column `j` of a [n, nq, embd] result of [`mix`]: [n, embd].
fn column(m: &[f32], nq: usize, j: usize, embd: usize) -> Vec<f32> {
    m.chunks_exact(nq * embd).flat_map(|row| &row[j * embd..(j + 1) * embd]).copied().collect()
}

/// Clips the length of each head of `width` values to `t`: `x * min(1, t / |x|)`, computed as
/// `x * (t / max(|x|, t))`.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::clip
fn clipn(x: &mut [f32], width: usize, t: f32) {
    let dot = kernels::dot::implementation();
    for head in x.chunks_exact_mut(width) {
        let f = t / dot(head, head).sqrt().max(t);
        head.iter_mut().for_each(|v| *v *= f);
    }
}

/// A short causal convolution with a residual. The kernel is depthwise, `n_conv` (`shortconv.l_cache`) taps per
/// channel with the last on the current token. For K and V of full-attention layers, `taps` adds input-dependent
/// weights (from `attn_k_conv_proj` and `attn_v_conv_proj`), one per KV head and lag, [n, n_heads * n_conv]. The
/// result is (input + convolution) / sqrt(k * n_conv + 1), k being 2 with the taps and 1 without. `history` holds
/// the last `n_conv - 1` inputs and is updated.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::convolve
fn convolve(
    x: &[f32],
    kernel: &[f32],
    taps: Option<(&[f32], usize)>,
    history: &mut Vec<f32>,
    width: usize,
    n_conv: usize,
) -> Vec<f32> {
    let n = x.len() / width;
    let past = history.clone();
    // The fixed kernel, over the kept inputs and these.
    let mut y = recurrent::conv_window(history, x, kernel, n, width, n_conv);
    if let Some((tp, n_heads)) = taps {
        // The input-dependent taps: for each lag, the input that many tokens back, each head's part times the
        // token's tap for that head and lag.
        let hd = width / n_heads;
        let full: Vec<f32> = past.iter().chain(x).copied().collect();
        for t in 0..n {
            for lag in 0..n_conv {
                let src = &full[(t + n_conv - 1 - lag) * width..(t + n_conv - lag) * width];
                for h in 0..n_heads {
                    let f = tp[(t * n_heads + h) * n_conv + lag];
                    let (ys, xs) = (&mut y[t * width + h * hd..t * width + (h + 1) * hd], &src[h * hd..(h + 1) * hd]);
                    ys.iter_mut().zip(xs).for_each(|(yi, &xi)| *yi += xi * f);
                }
            }
        }
    }
    // The residual, and the scale that keeps the sum's size.
    let k = if taps.is_some() { 2 } else { 1 };
    let root = ((k * n_conv + 1) as f32).sqrt();
    x.iter().zip(&y).map(|(&xi, &yi)| (xi + yi) / root).collect()
}

/// Mixes a message from the previous pass into a looped layer's input: `(1 - forget) * cur + gain * msg`, computed as
/// `cur - forget * cur + gain * msg`, where forget and gain are the tanh of low-rank projections of the RMS-normed
/// `cur` and `msg` side by side.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::control
fn control(cur: &[f32], msg: &[f32], ctrl: &Controller, embd: usize) -> Result<Vec<f32>> {
    let n = cur.len() / embd;
    let (rc, rm) = (rms_rows(cur, embd, MIX_EPS), rms_rows(msg, embd, MIX_EPS));
    let joined: Vec<f32> = (0..n)
        .flat_map(|t| rc[t * embd..(t + 1) * embd].iter().chain(&rm[t * embd..(t + 1) * embd]))
        .copied()
        .collect();
    let g = ctrl.down.apply(&joined, n)?;
    let [gain, mut forget] = apply_group(&g, n, [&ctrl.gain, &ctrl.forget])?;
    // Value by value, spread over the threads for a prompt: forget becomes the result.
    kernels::pool::global().for_each_chunk_mut(&mut forget, ELEMENTWISE_CHUNK, |i, out| {
        let at = i * ELEMENTWISE_CHUNK;
        let (cur, gain, msg) = (&cur[at..at + out.len()], &gain[at..at + out.len()], &msg[at..at + out.len()]);
        for (((o, &c), &g), &m) in out.iter_mut().zip(cur).zip(gain).zip(msg) {
            let (f, g) = (kernels::math::tanh(*o), kernels::math::tanh(g));
            *o = c - f * c + g * m;
        }
    });
    Ok(forget)
}

/// The sizes `attend` needs for one layer.
struct AttendShape {
    n_head: usize,
    n_head_kv: usize,
    d: usize,
    n_rel: usize,
    /// The distances with their own bias row; a longer one reads the zero row.
    extent: usize,
    /// The window of a sliding-window layer.
    window: Option<usize>,
}

impl Model {
    /// The whole pass, from the token embeddings `x` of the batch at positions `pos` (pushed to the
    /// cache already): the logits of the last `keep` rows, cut to the unpadded vocabulary, or with `hidden` their
    /// rows after the output norm.
    pub(super) fn forward_inkling(
        &self,
        w: &InklingWeights,
        mut x: Vec<f32>,
        pos: &[usize],
        cache: &mut KvCache,
        keep: usize,
        hidden: bool,
    ) -> Result<Vec<Logits>> {
        let c = &self.config;
        let k = c.inkling.as_ref().expect("an inkling2_loop model has its hyperparameters");
        let (embd, n) = (c.n_embd, pos.len());
        // The token embeddings are RMS-normed with token_embd_norm.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_inputs
        kernels::rms_norm(&mut x, embd, c.eps, &w.embd_norm);
        // The full-attention layers' position factor, 1 + log_alpha * ln(max(1, (p + 1) / log_floor)), computed in
        // f64 and rounded once to f32, as the reference Python code does (llama.cpp computes it in f32).
        let tau: Vec<f32> = pos
            .iter()
            .map(|&p| {
                let ln = kernels::math::ln64(((p as f64 + 1.0) / f64::from(k.log_floor)).max(1.0));
                (1.0 + f64::from(k.log_alpha) * ln) as f32
            })
            .collect();
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        // A drafter's features (`KvCache::keep_features`): the stream as it enters the layer visits asked for,
        // counted as llama.cpp counts them, by layer visit and not by cache slot (the prelude, each pass over the
        // loop, the coda), and the final norm's output. llama.cpp's drafter for this model (DSpark, a 'dflash' file)
        // reads them.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2-loop.cpp llama_model_inkling2_loop::graph::graph:
        // t_layer_inp
        let taps = cache.feature_taps();
        let mut kept: Vec<Vec<f32>> = Vec::new();
        let mut visit = 0usize;
        let mut tap = |x: &[f32], kept: &mut Vec<Vec<f32>>| {
            if taps.as_ref().is_some_and(|(visits, _)| visits.contains(&visit)) {
                kept.push(x.to_vec());
            }
            visit += 1;
        };
        // The prelude.
        for il in 0..k.loop_start {
            tap(&x, &mut kept);
            x = self.inkling_layer(w, il, il, x, &mut blocks, pos, &tau, cache, None)?;
        }
        // Every pass after the first starts again from the prelude's output and block list. Its bank, which the
        // messages are mixed from, is the blocks the previous pass pushed after its first, and that pass's output.
        let (prelude, prelude_blocks) = (x.clone(), blocks.clone());
        for pass in 0..k.loop_count {
            let bank = if pass > 0 {
                let banked = blocks[prelude_blocks.len() + 1..].to_vec();
                let out = std::mem::replace(&mut x, prelude.clone());
                blocks = prelude_blocks.clone();
                Some((banked, out))
            } else {
                None
            };
            for ip in k.loop_start..k.loop_end {
                // The layer's four messages, [n, 4, n_embd]: the bank mixed by the layer's loop_msg_query.
                let msg = match (&bank, &w.layers[ip].looped) {
                    (Some((banked, out)), Some(lp)) => Some(mix(banked, out, &lp.msg_query, embd)),
                    _ => None,
                };
                tap(&x, &mut kept);
                x = self.inkling_layer(w, k.slot(pass, ip), ip, x, &mut blocks, pos, &tau, cache, msg.as_deref())?;
            }
        }
        // The coda.
        for il in k.loop_end..k.n_layer {
            tap(&x, &mut kept);
            x = self.inkling_layer(w, il, il, x, &mut blocks, pos, &tau, cache, None)?;
        }
        if let Some((visits, last)) = &taps {
            // The features in the order asked for (a visit is kept as the pass reaches it), then the final norm's
            // output of every token (as llama.cpp's build_output keeps it): the rows below, of every row.
            let mut order: Vec<usize> = (0..visits.len()).collect();
            order.sort_by_key(|&i| visits[i]);
            let mut features = vec![Vec::new(); visits.len()];
            for (rank, &i) in order.iter().enumerate() {
                features[i] = std::mem::take(&mut kept[rank]);
            }
            if *last {
                let mut all = mix(&blocks, &x, &w.output_res_query, embd);
                kernels::rms_norm(&mut all, embd, c.eps, &self.output_norm);
                features.push(all);
            }
            cache.push_features(&features, pos, embd);
        }
        // The output: the blocks mixed by output_res_query, normed with output_norm, for the rows kept.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_output
        let first = n - keep;
        let tail: Vec<Vec<f32>> = blocks.iter().map(|b| b[first * embd..].to_vec()).collect();
        let mut h = mix(&tail, &x[first * embd..], &w.output_res_query, embd);
        kernels::rms_norm(&mut h, embd, c.eps, &self.output_norm);
        if hidden {
            return Ok(h.chunks_exact(embd).map(|row| Logits::from_vec(row.to_vec())).collect());
        }
        // The output layer with its scale; the logits past the unpadded vocabulary are dropped, so they are not
        // computed.
        let scale = self.output.scale.as_ref().map(|s| s[0]);
        let mut logits = kernels::linear_rows(&h, keep, &self.output.w, 0, c.n_vocab, None, scale)?;
        // The final soft cap, when the model has one: cap * tanh(y / cap).
        let cap = c.final_logit_softcapping;
        if cap != 0.0 {
            kernels::pool::global().for_each_chunk_mut(&mut logits, 4096, |_, chunk| {
                chunk.iter_mut().for_each(|v| *v = cap * kernels::math::tanh(*v / cap));
            });
        }
        Ok(logits.chunks_exact(c.n_vocab).map(|row| Logits::from_vec(row.to_vec())).collect())
    }

    /// One layer: physical layer `ip` with its K, V and convolution state in
    /// cache slot `slot`; `msg` the four messages [n, 4, n_embd] of a later pass.
    #[allow(clippy::too_many_arguments)]
    fn inkling_layer(
        &self,
        w: &InklingWeights,
        slot: usize,
        ip: usize,
        x: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        pos: &[usize],
        tau: &[f32],
        cache: &mut KvCache,
        msg: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let k = c.inkling.as_ref().expect("an inkling2_loop model has its hyperparameters");
        let l = &w.layers[ip];
        let shape = c.layers[ip];
        let (embd, n, nc) = (c.n_embd, pos.len(), k.n_conv);
        let (nh, nkv, dh) = (shape.n_head, shape.n_head_kv, shape.d);
        let kvw = nkv * dh;
        // Layer 0 takes the normed embeddings as its Q, K and V input; every later layer mixes the earlier blocks
        // with the stream, a window layer with one query for Q, K and V, a full layer with three.
        let mut ins: Vec<Vec<f32>> = match &l.attn_res_query {
            Some(query) => {
                let nq = query.len() / embd;
                let m = mix(blocks, &x, query, embd);
                (0..3).map(|j| column(&m, nq, if l.swa { 0 } else { j }, embd)).collect()
            }
            None => vec![x.clone(); 3],
        };
        let lp = l.looped.as_ref();
        if let (Some(msg), Some(lp)) = (msg, lp) {
            // A later pass mixes its messages into the Q, K and V inputs.
            for (j, input) in ins.iter_mut().enumerate() {
                *input = control(input, &column(msg, 4, j, embd), &lp.ctrl[j], embd)?;
            }
        }
        for (j, input) in ins.iter_mut().enumerate() {
            kernels::rms_norm(input, embd, c.eps, &l.norms[if l.swa { 0 } else { j }]);
        }
        // Q, K and V, the relative-position query, the sink and the gate.
        let [mut q, r_raw, sink, gate] = apply_group(&ins[0], n, [&l.q, &l.rel, &l.sink, &l.gate])?;
        let kx = l.k.apply(&ins[1], n)?;
        let vx = l.v.apply(&ins[2], n)?;
        let k_taps = l.k_taps.as_ref().map(|t| t.apply(&ins[1], n)).transpose()?;
        let v_taps = l.v_taps.as_ref().map(|t| t.apply(&ins[2], n)).transpose()?;
        let kvw_max = c.layers.iter().map(config::LayerShape::kv_width).max().unwrap_or(kvw);
        // The slot's recurrent state: the last n_conv - 1 inputs of K, V, the attention output and the MoE output.
        let state = std::mem::take(&mut cache.recurrent_mut(slot).conv);
        let (hk, rest) = state.split_at((nc - 1) * kvw_max);
        let (hv, rest) = rest.split_at((nc - 1) * kvw_max);
        let (ho, hf) = rest.split_at((nc - 1) * embd);
        let (mut hk, mut hv, mut ho, mut hf) =
            (hk[..(nc - 1) * kvw].to_vec(), hv[..(nc - 1) * kvw].to_vec(), ho.to_vec(), hf.to_vec());
        let mut key = convolve(&kx, &l.k_conv, k_taps.as_deref().map(|t| (t, nkv)), &mut hk, kvw, nc);
        let mut value = convolve(&vx, &l.v_conv, v_taps.as_deref().map(|t| (t, nkv)), &mut hv, kvw, nc);
        // Per head: Q times attn_q_clip, clipped to qk_clip; K clipped to qk_clip; V RMS-normed without a weight;
        // the relative query times attn_rel_clip, clipped to rel_clip.
        for row in q.chunks_exact_mut(nh * dh) {
            row.iter_mut().zip(&l.q_clip).for_each(|(v, s)| *v *= s);
        }
        clipn(&mut q, dh, k.qk_clip);
        clipn(&mut key, dh, k.qk_clip);
        kernels::rms_norm(&mut value, dh, c.eps, &vec![1.0; dh]);
        let mut r = r_raw;
        for row in r.chunks_exact_mut(nh * k.n_rel) {
            row.iter_mut().zip(&l.rel_clip).for_each(|(v, s)| *v *= s);
        }
        clipn(&mut r, k.n_rel, k.rel_clip);
        if !l.swa {
            // Full-attention layers scale Q and the relative query by the position factor tau.
            for (t, &f) in tau.iter().enumerate() {
                q[t * nh * dh..(t + 1) * nh * dh].iter_mut().for_each(|v| *v *= f);
                r[t * nh * k.n_rel..(t + 1) * nh * k.n_rel].iter_mut().for_each(|v| *v *= f);
            }
        }
        // K and V into the slot's cache (F16 by default).
        cache.append(slot, &key, &value);
        let at = AttendShape {
            n_head: nh,
            n_head_kv: nkv,
            d: dh,
            n_rel: k.n_rel,
            extent: if l.swa { c.n_swa } else { k.rel_extent },
            window: l.swa.then_some(c.n_swa),
        };
        let mut a = attend(&q, &r, &sink, &l.rel_bias, pos, cache, slot, &at);
        // The attention's output gated by the sigmoid of attn_gate's projection of the Q input.
        kernels::pool::global().for_each_chunk_mut(&mut a, ELEMENTWISE_CHUNK, |i, part| {
            let gate = &gate[i * ELEMENTWISE_CHUNK..i * ELEMENTWISE_CHUNK + part.len()];
            part.iter_mut().zip(gate).for_each(|(v, &g)| *v *= kernels::math::sigmoid(g));
        });
        let o = l.out.apply(&a, n)?;
        let o = convolve(&o, &l.post_conv, None, &mut ho, embd, nc);
        // A block's first layer starts a new stream (the old one joins the blocks); any other layer adds its output
        // to the stream.
        let x = if ip.is_multiple_of(k.block) {
            blocks.push(x);
            o
        } else {
            x.iter().zip(&o).map(|(&xi, &oi)| xi + oi).collect()
        };
        // The feed-forward's input: the blocks mixed by ffn_res_query.
        let mut h = mix(blocks, &x, &l.ffn_res_query, embd);
        if let (Some(msg), Some(lp)) = (msg, lp) {
            h = control(&h, &column(msg, 4, 3, embd), &lp.ctrl[3], embd)?;
        }
        kernels::rms_norm(&mut h, embd, c.eps, &l.ffn_norm);
        // The experts (sigmoid routing and SITU: `Model::route`, `Model::moe`).
        let f = self.moe(
            &h,
            None,
            n,
            &l.router,
            None,
            None,
            &l.gate_up,
            &l.down,
            true,
            l.selection_bias.as_deref(),
            super::ffn::ExpertAct::Swiglu,
            None,
        )?;
        let f = convolve(&f, &l.ffn_post_conv, None, &mut hf, embd, nc);
        // The state back, in its layout (the K and V parts at the widest layer's width).
        let conv = &mut cache.recurrent_mut(slot).conv;
        *conv = state;
        conv[..(nc - 1) * kvw].copy_from_slice(&hk);
        conv[(nc - 1) * kvw_max..(nc - 1) * (kvw_max + kvw)].copy_from_slice(&hv);
        let o_at = 2 * (nc - 1) * kvw_max;
        conv[o_at..o_at + (nc - 1) * embd].copy_from_slice(&ho);
        conv[o_at + (nc - 1) * embd..].copy_from_slice(&hf);
        // The residual add.
        Ok(x.iter().zip(&f).map(|(&xi, &fi)| xi + fi).collect())
    }
}

/// Attention for one layer slot: each score is q.k / sqrt(dh) plus a bias by distance, and the softmax has one more
/// logit, 0, for the sink. The bias is `r . rel_bias[distance] - sink`; a distance at or past `extent` gets `-sink`
/// alone; sliding-window layers hide distances of `n_swa` or more. Each key's bias is computed as it is needed.
///
/// The order of the sums: the scores' softmax with the sink is [`kernels::softmax_with_sink`], the values' sum
/// [`kernels::dot::weighted_sum_halves`].
// llama.cpp builds the bias table with a zero row after the learned ones and subtracts the sink from it; the order
// of the sums here is ours, so the result may differ from llama.cpp's in float32 rounding only.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::graph::build_layer: the table
#[allow(clippy::too_many_arguments)]
fn attend(
    q: &[f32],
    r: &[f32],
    sink: &[f32],
    rel_bias: &[f32],
    pos: &[usize],
    cache: &KvCache,
    slot: usize,
    s: &AttendShape,
) -> Vec<f32> {
    let (ck, cv, cpos) = cache.layer(slot);
    let (nh, d, nr) = (s.n_head, s.d, s.n_rel);
    let group = nh / s.n_head_kv;
    let kvw = s.n_head_kv * d;
    let dot = kernels::dot::implementation();
    let root = (d as f32).sqrt();
    let mut out = vec![0.0f32; pos.len() * nh * d];
    // A job per token and KV head (its group of query heads, which are contiguous in the row): with one token, a
    // reply's, the heads are spread over the threads. Each head's arithmetic is the same either way.
    kernels::pool::global().for_each_chunk_mut(&mut out, group * d, |job, part| {
        let (t, g) = (job / s.n_head_kv, job % s.n_head_kv);
        let visible: Vec<usize> =
            (0..cpos.len()).filter(|&j| cpos[j] <= pos[t] && s.window.is_none_or(|w| pos[t] - cpos[j] < w)).collect();
        let mut keys = vec![0.0f32; visible.len() * d];
        for (i, &j) in visible.iter().enumerate() {
            let at = j * kvw + g * d;
            crate::dtype::halves_to_f32(&ck[at..at + d], &mut keys[i * d..(i + 1) * d]);
        }
        let mut lanes = Vec::new();
        for h in g * group..(g + 1) * group {
            let qh = &q[(t * nh + h) * d..(t * nh + h + 1) * d];
            let rh = &r[(t * nh + h) * nr..(t * nh + h + 1) * nr];
            let sk = sink[t * nh + h];
            let mut scores: Vec<f32> = visible
                .iter()
                .enumerate()
                .map(|(i, &j)| {
                    let e = (pos[t] - cpos[j]).min(s.extent);
                    let bias = if e < s.extent { dot(rh, &rel_bias[e * nr..(e + 1) * nr]) - sk } else { 0.0 - sk };
                    dot(qh, &keys[i * d..(i + 1) * d]) / root + bias
                })
                .collect();
            // A softmax with one more logit of 0 that has no value: with m the larger of the top score and 0, each
            // weight is exp(s - m) / (the sum of those + exp(-m)).
            kernels::softmax_with_sink(&mut scores, 0.0);
            let value = |j: usize| &cv[j * kvw + g * d..j * kvw + (g + 1) * d];
            let terms = visible.iter().zip(&scores).map(|(&j, &p)| (j, p, value(j)));
            let local = h - g * group;
            kernels::dot::weighted_sum_halves(&mut part[local * d..(local + 1) * d], terms, &mut lanes);
        }
    });
    out
}

/// The GPU's steps (`ink_*` of forward.cu, `kernels::cuda::Gpu::ink_mix` and the rest) against the CPU functions
/// above, bit for bit, on random values.
// inkling2_loop's GPU steps are NVIDIA's alone for now.
#[cfg(all(test, feature = "cuda"))]
mod gpu_tests {
    use super::*;
    use crate::kernels::gpu::Gpu;

    fn floats(seed: u64, n: usize, range: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * range
            })
            .collect()
    }

    fn up(gpu: &Gpu, values: &[f32]) -> crate::kernels::gpu::pool::PooledBuffer {
        let mut b = gpu.scratch(values.len().max(1)).unwrap();
        gpu.upload_f32(values, b.buffer_mut(), 0).unwrap();
        b
    }

    fn down(gpu: &Gpu, b: &crate::kernels::gpu::GpuBuffer, count: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; count];
        gpu.download_f32(b, 0, &mut v).unwrap();
        v
    }

    fn same(a: &[f32], b: &[f32], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()), "{what}: value {i}: {x} against {y}");
        }
    }

    #[test]
    fn mix_clip_convolve_and_control_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = crate::kernels::gpu::testing::gpu() else { return };
        // mix: three earlier states and the current one, three queries, a width with a tail past 32.
        let (n, embd, nq) = (5, 100, 3);
        let blocks: Vec<Vec<f32>> = (0..3).map(|i| floats(10 + i, n * embd, 3.0)).collect();
        let cur = floats(20, n * embd, 3.0);
        let query = floats(21, nq * embd, 1.0);
        let cpu = mix(&blocks, &cur, &query, embd);
        let mut states: Vec<f32> = blocks.iter().flat_map(|b| rms_rows(b, embd, MIX_EPS)).collect();
        states.extend(rms_rows(&cur, embd, MIX_EPS));
        let (s, q) = (up(&gpu, &states), up(&gpu, &query));
        let mut out = gpu.scratch(nq * n * embd).unwrap();
        gpu.ink_mix(s.buffer(), 4, n * embd, 0, n, q.buffer(), nq, embd, out.buffer_mut()).unwrap();
        let got = down(&gpu, out.buffer(), nq * n * embd);
        for j in 0..nq {
            same(&column(&cpu, nq, j, embd), &got[j * n * embd..(j + 1) * n * embd], "mix");
        }
        // The last two tokens alone (the output's mix of the rows kept).
        let mut tail = gpu.scratch(2 * embd).unwrap();
        gpu.ink_mix(s.buffer(), 4, n * embd, n - 2, 2, q.buffer(), 1, embd, tail.buffer_mut()).unwrap();
        same(&column(&cpu, nq, 0, embd)[(n - 2) * embd..], &down(&gpu, tail.buffer(), 2 * embd), "mix, the tail");

        // clipn with a scale and tau, and without.
        let (heads, width, limit) = (4, 40, 2.5);
        let x = floats(30, n * heads * width, 4.0);
        let scale = floats(31, heads * width, 1.5);
        let tau = floats(32, n, 2.0);
        let mut cpu = x.clone();
        for row in cpu.chunks_exact_mut(heads * width) {
            row.iter_mut().zip(&scale).for_each(|(v, s)| *v *= s);
        }
        clipn(&mut cpu, width, limit);
        for (t, &f) in tau.iter().enumerate() {
            cpu[t * heads * width..(t + 1) * heads * width].iter_mut().for_each(|v| *v *= f);
        }
        let (mut g, sc, ta) = (up(&gpu, &x), up(&gpu, &scale), up(&gpu, &tau));
        gpu.ink_clip(g.buffer_mut(), 0, Some(sc.buffer()), Some(ta.buffer()), n, heads, width, limit).unwrap();
        same(&cpu, &down(&gpu, g.buffer(), x.len()), "clipn, scaled");
        let mut cpu = x.clone();
        clipn(&mut cpu, width, limit);
        let mut g = up(&gpu, &x);
        gpu.ink_clip(g.buffer_mut(), 0, None, None, n, heads, width, limit).unwrap();
        same(&cpu, &down(&gpu, g.buffer(), x.len()), "clipn");

        // convolve, with taps and without, twice in a row so that the history carries over.
        let (width, nc, heads) = (64, 4, 4);
        let kernel = floats(40, width * nc, 1.0);
        for with_taps in [false, true] {
            let mut history = floats(41, (nc - 1) * width, 2.0);
            let mut hist = up(&gpu, &history);
            for call in 0..2u64 {
                let x = floats(42 + call, n * width, 2.0);
                let taps = floats(44 + call, n * heads * nc, 1.0);
                let cpu = convolve(&x, &kernel, with_taps.then_some((&taps[..], heads)), &mut history, width, nc);
                let (xg, kg, tg) = (up(&gpu, &x), up(&gpu, &kernel), up(&gpu, &taps));
                let mut out = gpu.scratch(n * width).unwrap();
                let taps_arg = with_taps.then_some((tg.buffer(), heads));
                gpu.ink_conv(
                    xg.buffer(),
                    kg.buffer(),
                    taps_arg,
                    hist.buffer_mut(),
                    0,
                    out.buffer_mut(),
                    n,
                    width,
                    nc,
                    None,
                )
                .unwrap();
                same(&cpu, &down(&gpu, out.buffer(), n * width), "convolve");
                same(&history, &down(&gpu, hist.buffer(), (nc - 1) * width), "convolve, its history");
            }
        }

        // The window of histories after each token: the CPU's history after one token at a time.
        let (width, nc, n) = (48, 4, 5);
        let kernel = floats(46, width * nc, 1.0);
        let x = floats(47, n * width, 2.0);
        let mut history = floats(48, (nc - 1) * width, 2.0);
        let hist = up(&gpu, &history);
        // Two copies before this call's (first slot 2), each a whole state of 2 * (nc - 1) * width floats, this
        // history at its second half.
        let (stride, at, first) = (2 * (nc - 1) * width, (nc - 1) * width, 2);
        let mut snaps = gpu.scratch((first + n) * stride).unwrap();
        let (xg, kg) = (up(&gpu, &x), up(&gpu, &kernel));
        let mut out = gpu.scratch(n * width).unwrap();
        let mut wide = gpu.scratch(2 * (nc - 1) * width).unwrap();
        gpu.copy_f32(hist.buffer(), 0, wide.buffer_mut(), at, (nc - 1) * width).unwrap();
        let window = Some((snaps.buffer_mut(), first, stride));
        gpu.ink_conv(xg.buffer(), kg.buffer(), None, wide.buffer_mut(), at, out.buffer_mut(), n, width, nc, window)
            .unwrap();
        let all = down(&gpu, snaps.buffer(), (first + n) * stride);
        for t in 0..n {
            convolve(&x[t * width..(t + 1) * width], &kernel, None, &mut history, width, nc);
            let slot = &all[(first + t) * stride + at..(first + t) * stride + at + (nc - 1) * width];
            same(&history, slot, "convolve, the window");
        }
        let after = down(&gpu, wide.buffer(), 2 * (nc - 1) * width);
        same(&history, &after[at..], "convolve, the history after the call");

        // control's last step.
        let count = 1000;
        let (cur, gain, forget, msg) =
            (floats(50, count, 3.0), floats(51, count, 3.0), floats(52, count, 3.0), floats(53, count, 3.0));
        let cpu: Vec<f32> = (0..count)
            .map(|i| {
                let (f, g) = (kernels::math::tanh(forget[i]), kernels::math::tanh(gain[i]));
                cur[i] - f * cur[i] + g * msg[i]
            })
            .collect();
        let (mut fg, cg, gg, mg) = (up(&gpu, &forget), up(&gpu, &cur), up(&gpu, &gain), up(&gpu, &msg));
        gpu.ink_control(fg.buffer_mut(), cg.buffer(), gg.buffer(), mg.buffer(), 0, count).unwrap();
        same(&cpu, &down(&gpu, fg.buffer(), count), "control");

        // SITU, with and without its linear beta.
        for lb in [0.0, 1.5] {
            let (g, u) = (floats(54, count, 6.0), floats(55, count, 6.0));
            let mut cpu = g.clone();
            kernels::situ(&mut cpu, &u, 2.0, lb);
            let (mut gg, ug) = (up(&gpu, &g), up(&gpu, &u));
            gpu.situ(gg.buffer_mut(), ug.buffer(), count, 2.0, lb).unwrap();
            same(&cpu, &down(&gpu, gg.buffer(), count), "situ");
        }
    }

    #[test]
    fn attention_with_the_relative_bias_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = crate::kernels::gpu::testing::gpu() else { return };
        let (nh, nkv, nr) = (8, 2, 16);
        // The cached tokens, the last `n` of them this call's: a few, and as many as a prompt's kernels take.
        for (d, cached, n, window, extent) in
            [(64, 20, 6, None, 12), (64, 20, 6, Some(9), 9), (128, 150, 40, None, 100), (128, 150, 40, Some(70), 70)]
        {
            let kvw = nkv * d;
            let mut cache = KvCache::new(vec![kvw], cached);
            let positions: Vec<usize> = (0..cached).collect();
            cache.push_positions(&positions);
            cache.append(0, &floats(60, cached * kvw, 2.0), &floats(61, cached * kvw, 2.0));
            let pos: Vec<usize> = (cached - n..cached).collect();
            let q = floats(62, n * nh * d, 1.0);
            let r = floats(63, n * nh * nr, 1.0);
            let sink = floats(64, n * nh, 2.0);
            let rel_bias = floats(65, extent * nr, 1.0);
            let shape = AttendShape { n_head: nh, n_head_kv: nkv, d, n_rel: nr, extent, window };
            let cpu = attend(&q, &r, &sink, &rel_bias, &pos, &cache, 0, &shape);

            let (ck, cv, cpos) = cache.layer(0);
            let pack = |h: &[half::f16]| -> Vec<f32> {
                h.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[a, b]| f32::from_bits(u32::from(a.to_bits()) | u32::from(b.to_bits()) << 16))
                    .collect()
            };
            let (kc, vc) = (up(&gpu, &pack(ck)), up(&gpu, &pack(cv)));
            let ranges: Vec<(usize, usize)> =
                crate::model::gpu::visible_runs(cpos, pos.iter().copied(), window, None).unwrap();
            let stride = ranges.iter().map(|&(lo, hi)| hi - lo).max().unwrap().next_multiple_of(4);
            let mut ints: Vec<u32> = cpos.iter().map(|&c| c as u32).collect();
            ints.extend(pos.iter().map(|&p| p as u32));
            ints.extend(crate::kernels::gpu::Gpu::attention_bounds(&ranges).unwrap());
            let ints: Vec<f32> = ints.iter().map(|&v| f32::from_bits(v)).collect();
            let positions = up(&gpu, &ints);
            let (qg, rg, sg, bg) = (up(&gpu, &q), up(&gpu, &r), up(&gpu, &sink), up(&gpu, &rel_bias));
            let mut scores = gpu.scratch(n * nh * stride).unwrap();
            let (cpos_at, pos_at, bounds_at) = (0, cached, cached + n);
            gpu.ink_scores(
                qg.buffer(),
                kc.buffer(),
                rg.buffer(),
                sg.buffer(),
                bg.buffer(),
                positions.buffer(),
                cpos_at,
                pos_at,
                bounds_at,
                scores.buffer_mut(),
                (n, nh, nkv, d),
                (nr, extent, cached, stride),
            )
            .unwrap();
            let zeros = gpu.upload_vector(&vec![0.0f32; nh]).unwrap().unwrap();
            let mut out = gpu.scratch(n * nh * d).unwrap();
            gpu.attention_weigh(
                positions.buffer(),
                bounds_at,
                &mut scores,
                stride,
                vc.buffer(),
                cached,
                out.buffer_mut(),
                0,
                (n, nh, nkv, d),
                Some(&zeros),
            )
            .unwrap();
            same(&cpu, &down(&gpu, out.buffer(), n * nh * d), "attend");
        }
    }
}
