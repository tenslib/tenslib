//! Where a model's weights go: on the GPU, streamed to it, or left on the CPU, and the planning numbers that
//! choose (`Model::place_on_gpu` and the methods around it).

use super::*;

impl Model {
    /// Every matrix back on the CPU and the GPU's forward pass given up, and with them the GPU memory they held
    /// once nothing else holds it: what a session does when the GPU runs out of memory part-way through a reply
    /// (`crate::session::Session`). A cache made for the model afterwards is on the CPU.
    #[cfg(feature = "cuda")]
    pub(crate) fn leave_gpu(&mut self) {
        for matrix in self.matrices_mut() {
            matrix.leave_gpu();
        }
        self.gpu_forward = None;
    }

    /// Every weight matrix that takes part in a product, in the order they are used.
    pub(super) fn matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let (mut all, experts) = self.matrices_split_mut();
        all.extend(experts.into_iter().flatten());
        all
    }

    /// The weight matrices of [`Model::matrices_mut`] in two parts: all but the experts', in the order
    /// they are used; and the experts' own gate, up and down tensors, one group per block that has them
    /// (a router and qwen35moe's shared expert count among the first part).
    pub(super) fn matrices_split_mut(&mut self) -> (Vec<&mut Matrix>, Vec<Vec<&mut Matrix>>) {
        let mut all: Vec<&mut Matrix> = Vec::new();
        let mut experts: Vec<Vec<&mut Matrix>> = Vec::new();
        for block in &mut self.blocks {
            match &mut block.mixer {
                Mixer::Attention { qkv, attn_out, head_gate, .. } => {
                    match qkv {
                        Qkv::Separate { q, k, v } => {
                            all.push(&mut q.w);
                            all.extend(k.iter_mut().chain(v.iter_mut()).map(|l| &mut l.w));
                        }
                        Qkv::Fused(fused) => all.push(&mut fused.w),
                    }
                    all.extend(head_gate.iter_mut().map(|l| &mut l.w));
                    all.push(&mut attn_out.w);
                }
                Mixer::Linear(la) => {
                    all.extend([&mut la.qkv.w, &mut la.gate.w, &mut la.beta.w, &mut la.alpha.w, &mut la.out.w]);
                }
                Mixer::ShortConv(sc) => all.extend([&mut sc.in_proj.w, &mut sc.out_proj.w]),
                Mixer::Mla(m) => {
                    all.extend(m.q_a.iter_mut().map(|(a, _)| &mut a.w));
                    all.extend([&mut m.q.w, &mut m.kv_a.w]);
                    match &mut m.kv {
                        MlaKv::Decompressed(kv_b) => all.push(&mut kv_b.w),
                        MlaKv::Absorbed { k_b, v_b } => all.extend([k_b, v_b]),
                    }
                    all.extend(m.head_gate.iter_mut().map(|l| &mut l.w));
                    all.push(&mut m.attn_out.w);
                }
                Mixer::Kda(kda) => all.extend([
                    &mut kda.q.w,
                    &mut kda.k.w,
                    &mut kda.v.w,
                    &mut kda.f_a.w,
                    &mut kda.beta.w,
                    &mut kda.g_a.w,
                    &mut kda.out.w,
                ]),
            }
            let mut group: Vec<&mut Matrix> = Vec::new();
            match &mut block.ffn {
                Ffn::Dense { gate, up, down } => all.extend([&mut gate.w, &mut up.w, &mut down.w]),
                Ffn::Split { up, down } => all.extend([&mut up.w, &mut down.w]),
                Ffn::Experts { router, gate, up, down, shared, .. } => {
                    all.push(router);
                    group.extend(gate.iter_mut().map(|gate| &mut gate.w));
                    group.extend([&mut up.w, &mut down.w]);
                    if let Some(shared) = shared {
                        all.extend([&mut shared.gate.w, &mut shared.up.w, &mut shared.down.w]);
                    }
                }
            }
            if let Some(pl) = &mut block.per_layer {
                all.extend([&mut pl.inp_gate.w, &mut pl.proj.w]);
            }
            if let Some(ex) = &mut block.experts {
                all.push(&mut ex.router);
                group.extend(ex.gate.iter_mut().map(|g| &mut g.w));
                group.extend([&mut ex.up.w, &mut ex.down.w]);
            }
            if !group.is_empty() {
                experts.push(group);
            }
        }
        // qwen4exp's additions: their matrices beside the blocks' (a product of a mixer read from CPU memory cost more
        // than its round trip to the GPU: 22.9 ms a token for 81 mixers of 4.5 MB in Q8_0).
        if let Some(w) = &mut self.hyper {
            all.extend(w.matrices_mut());
        }
        if let Some(w) = &mut self.inkling {
            let (a, e) = w.matrices_split_mut();
            all.extend(a);
            experts.extend(e);
        }
        if let Some(w) = &mut self.deepseek4 {
            let (a, e) = w.matrices_split_mut();
            all.extend(a);
            experts.extend(e);
        }
        if let Some(w) = &mut self.glm5 {
            let (a, e) = w.matrices_split_mut();
            all.extend(a);
            experts.extend(e);
        }
        if let Some(w) = &mut self.nemotron {
            let (a, e) = w.matrices_split_mut();
            all.extend(a);
            experts.extend(e);
        }
        if let Some(w) = &mut self.nemochonk {
            let (a, e) = w.matrices_split_mut();
            all.extend(a);
            experts.extend(e);
        }
        if let Some(pli) = &mut self.per_layer_input {
            // Used before the first block. The table itself is read a row at a time, not multiplied.
            all.insert(0, &mut pli.model_proj.w);
        }
        all.push(&mut self.output.w);
        (all, experts)
    }

    /// Whether this model's forward pass runs on the CPU whatever the device (a Hadamard-folded file, whose folded weights' inputs only the CPU pass transforms; deepseek4
    /// and glm5-next, whose blocks are their own): only its matrix products can go to a GPU.
    #[cfg(gpu)]
    pub(crate) fn pass_on_cpu_only(&self) -> bool {
        self.config.deepseek4.is_some()
            || self.config.glm5.is_some()
            || self.config.nemochonk.as_ref().is_some_and(|ck| {
                // The GPU pass has neither the bound on the decay nor the router's bias on the logits (`gpu::nemochonk`),
                // which the published model does not use.
                ck.decay_min < 0.0 || ck.bias_on_logits
            })
            || self.hadamard_folded()
    }

    /// Whether some of a mixture's experts are in CPU memory (those that did not fit on the GPU beside the rest: the
    /// whole pass still runs there, and these experts' products on the CPU for a few tokens).
    pub(crate) fn experts_held_on_cpu(&mut self) -> bool {
        let (_, experts) = self.matrices_split_mut();
        experts.iter().flatten().any(|m| m.device() == tensmem::DeviceId::CPU)
    }

    /// Whether every block's feed-forward is the plain gate, up and down of `Ffn::Dense`, which the GPU pass
    /// can take a part of a prompt's tokens at a time (`Model::gpu_prompt_plan`).
    pub(crate) fn dense_feed_forwards(&self) -> bool {
        self.blocks.iter().all(|b| matches!(b.ffn, Ffn::Dense { .. }) && b.experts.is_none())
    }

    /// What stores of experts on the GPU (`gpu::expert_cache`) would hold for this model: the blocks with experts,
    /// the bytes of one block's experts and of one expert. `None` for a model without experts, or whose products
    /// read a value per expert by its number that a store cannot serve ([`can_be_stored`]).
    #[cfg(feature = "cuda")]
    pub(crate) fn expert_store_shape(&mut self) -> Option<(usize, u64, u64)> {
        let n_expert = self.config.n_expert as u64;
        let served = self.blocks.iter().all(|b| match (&b.ffn, &b.experts) {
            (Ffn::Experts { gate, up, down, .. }, _) => can_be_stored(gate.as_ref(), up, down),
            (_, Some(ex)) => can_be_stored(ex.gate.as_ref(), &ex.up, &ex.down),
            _ => true,
        });
        // The families whose blocks are their own. DECISION: every block or none. While stores could not serve scales, four
        // of Inkling-2-Mini's 24 layers, those without them, had a store each and the rest of the GPU stood empty (10 GiB for
        // it, UD-Q4_K_M: 12.7 tokens/s, 21.3 with whole blocks).
        let served = served && self.own_experts().iter().all(|(up, down)| can_be_stored(None, up, down));
        let blocks: Vec<u64> =
            self.matrices_split_mut().1.iter().map(|b| b.iter().map(|m| m.byte_len() as u64).sum()).collect();
        let largest = blocks.iter().copied().max().filter(|&b| b > 0 && n_expert > 0 && served)?;
        Some((blocks.len(), largest, largest / n_expert))
    }

    /// What [`Model::place`] leaves of `room` bytes for experts, and how many blocks' experts it leaves on the CPU: the
    /// blocks are taken in order, and one that does not fit is passed over for a smaller one after it.
    #[cfg(feature = "cuda")]
    pub(crate) fn left_of_experts_room(&mut self, room: u64) -> (u64, usize) {
        let (_, experts) = self.matrices_split_mut();
        experts_left(room, experts.iter().map(|b| b.iter().map(|m| m.byte_len() as u64).sum()))
    }

    /// Leaves `bytes` of GPU memory, already kept free of weights by the caller, for stores of the experts that stay
    /// in CPU memory (`gpu::expert_cache`); taken when the GPU pass is set up (`Model::enable_gpu_forward`).
    #[cfg(feature = "cuda")]
    pub(crate) fn set_expert_cache(&mut self, bytes: u64) {
        self.expert_cache_bytes = bytes;
    }

    /// The room the caller left for the copies of streamed weights (`Gpu::set_staging_budget`), which a prompt read
    /// block by block goes beyond while it runs, by what is free (`Model::forward_by_block`).
    #[cfg(feature = "cuda")]
    pub(crate) fn set_copy_room(&mut self, bytes: u64) {
        self.copy_room = bytes;
    }

    /// How a prompt goes through the GPU pass, with `cached` tokens in the cache and `tokens` more to come: the
    /// most tokens a call takes (1024, 768, 512 or 384; else `session::PROMPT_BATCH`), and of those how many the
    /// dense feed-forwards take at a time, so that the call's working memory stays within
    /// `session::PROMPT_WORKING_BYTES`: activations of every step for each token, the attention scores of each token
    /// for every cached token it sees, and the feed-forward's intermediates (gate and up, and their products)
    /// for the tokens it takes at once.
    ///
    /// A wide model's feed-forward is most of a token's working memory (Qwen2.5-32B: 0.66 of 0.89 MB), which
    /// cut a prompt of 523 tokens into calls of 384 and 139; a model too large for the GPU copies its streamed
    /// matrices in once a call (Qwen2.5-32B in tensrun: 4.3 GiB over the link, about 0.6 s). With the
    /// feed-forward taken in equal parts of the call's tokens, each part under the weights copied in once, the
    /// prompt is one call: Qwen2.5-32B's fast prompts 277 to 403 tokens/s, the
    /// exact mode's 126 to 130 (its arithmetic, not the link, is what holds it). A token's products do not
    /// depend on the others taken with it, in either mode: the exact mode's bits are the CPU's and the fast
    /// mode's the same as without parts (checked with parts forced to 7 and 128 tokens on four models).
    pub fn gpu_prompt_plan(&self, cached: usize, tokens: usize) -> (usize, usize) {
        for batch in [crate::session::PROMPT_BATCH_GPU, 768, 512, 384] {
            let n = batch.min(tokens.max(1));
            if let Some(ffn) = self.ffn_tokens_within(n, cached + tokens) {
                return (batch, ffn);
            }
        }
        let n = crate::session::PROMPT_BATCH.min(tokens.max(1));
        (crate::session::PROMPT_BATCH, self.ffn_tokens_within(n, cached + tokens).unwrap_or(n))
    }

    /// For a call of `n` tokens whose context will hold `context` tokens: the tokens the dense feed-forwards
    /// take at a time within `session::PROMPT_WORKING_BYTES` (all `n`, or equal parts of at most 512, 256 or 128), or
    /// None if not even that fits. Models whose feed-forwards are not all dense take all `n` at once.
    pub(crate) fn ffn_tokens_within(&self, n: usize, context: usize) -> Option<usize> {
        let bytes = |part: usize| self.call_bytes(n, part, context);
        if !self.dense_feed_forwards() {
            return (bytes(n) <= crate::session::PROMPT_WORKING_BYTES).then_some(n);
        }
        [n, 512, 256, 128]
            .into_iter()
            .filter(|&p| p <= n)
            .map(|p| n.div_ceil(n.div_ceil(p)))
            .find(|&p| bytes(p) <= crate::session::PROMPT_WORKING_BYTES)
    }

    /// The working memory of a call of `n` tokens whose context will hold `context`, its dense feed-forwards taking
    /// `part` of them at a time.
    pub(crate) fn call_bytes(&self, n: usize, part: usize, context: usize) -> usize {
        let c = &self.config;
        let widest = |f: fn(&config::LayerShape) -> usize| c.layers.iter().map(f).max().unwrap_or(0);
        let (qw, kvw, ff) = (widest(|s| s.q_width()), widest(|s| s.kv_width()), widest(|s| s.n_ff));
        // The heads whose scores are written out: those of every layer but the ones whose fast-mode attention is
        // flash attention, which keeps them in registers. Counting them anyway cut gpt-oss's 4,000-token prompts
        // (64 heads: 1 MB of scores a token) into calls of 256 tokens, each reading all its experts' weights, at
        // 3,300 tokens/s; DECISION: not counted, so that a call takes up to 1024 tokens (results below).
        let heads = c.layers.iter().filter(|s| !self.flash_attention(s.d, n)).map(|s| s.n_head).max().unwrap_or(0);
        // The buffers of `Model::forward_gpu`, in floats per token: x, h and the output; Q, the attention's
        // output and a gate; K and V; the blocks of qwen35 and lfm2; a mixture's chosen experts; and the
        // scores, a row per head as long as the context will be.
        let ssm = c.ssm.map_or(0, |s| 2 * s.conv_width() + 3 * s.d_inner);
        let conv = if c.l_cache > 0 { 4 * c.n_embd } else { 0 };
        // The experts' inputs in 8 bits, where every product of theirs reads them so (`gpu::inputs::MoeInput`): a quarter of the
        // values', and once a token before they are copied for its experts, which the eighth more in the plans covers.
        let input = if self.packs_expert_inputs(n) { c.n_embd / 4 } else { c.n_embd };
        let experts = c.n_expert_used * (2 * c.n_ff_exp + c.n_embd + input) + c.n_expert;
        // qwen4exp: the residual's streams, and the mixers' normed streams and gate, `streams * n_embd` each, and their
        // low-rank values; its QSA gathers chosen keys and values into a fixed amount besides (`fixed`).
        let (hyper, fixed) = match &c.hyper {
            Some(h) => (3 * h.streams * c.n_embd + 2 * (h.low_rank + h.streams), super::hyper::QSA_GATHER_BYTES),
            None => (0, 0),
        };
        if let Some(k) = &c.inkling {
            // inkling2_loop (`gpu::inkling`): the stream, each block's pushed state twice where the layers loop (the bank of the
            // pass before), the prelude and four messages throughout; in a layer the mixed and controlled inputs and what
            // follows them; Q, K, V and their gates; the scores of every head, which this pass always writes out; and the
            // experts. Counted as an ordinary model's, without the states and in the fast mode without the scores, a prompt went
            // in calls of 1,024 tokens that took 840 MB: with the GPU full (Inkling-2-Mini, 10 GiB) the session left it.
            let states = (k.n_layer.div_ceil(k.block.max(1)) + 1) * if k.loop_count > 1 { 2 } else { 1 };
            let all_heads = c.layers.iter().map(|s| s.n_head).max().unwrap_or(0);
            let rows = states + 6 + 16;
            return 4 * n * (rows * c.n_embd + 4 * qw + 4 * kvw + all_heads * context + experts);
        }
        if let Some(ck) = &c.nemochonk {
            // nemochonk: its streams and three rows of the model's width throughout, and the largest of what its sublayers
            // hold in turn (`gpu::nemochonk`): a recurrent block's projections, convolution and output, an attention block's,
            // the dense feed-forward's (each product's input packed besides), or the experts'.
            let own = c.n_expert_used * (c.n_ff_exp + 3 * ck.latent) + c.n_expert + 4 * c.n_embd;
            let delta = 3 * ck.conv_channels() + 4 * ck.delta.heads * ck.delta.v;
            let most = delta.max(3 * qw + 2 * kvw + heads * context).max(4 * ff).max(own);
            return super::hyper::QSA_GATHER_BYTES + 4 * n * ((ck.streams + 3) * c.n_embd + most);
        }
        // The feed-forward's two halves, its products by rows and the forms of an input the product kernels read.
        let ffn = 6 * ff;
        // The models with latent attention have leading blocks that are dense and wide, the others experts beside a narrow
        // feed-forward: a block has one or the other.
        let (ffn, experts) = if c.mla.is_some() { (ffn.max(experts + 6 * c.n_ff_shexp), 0) } else { (ffn, experts) };
        let rest =
            4 * c.n_embd + 3 * qw + 2 * kvw + ssm + conv + experts + c.n_embd_per_layer + hyper + heads * context;
        fixed + 4 * (n * rest + part * ffn)
    }

    /// Whether a call of `n` tokens computes attention of heads of `d` values as flash attention (the fast mode
    /// on a GPU that has its kernel, for at least `Gpu::FLASH_FROM` tokens; latent attention has kernels of its own), so
    /// that it writes out no scores.
    pub(super) fn flash_attention(&self, d: usize, n: usize) -> bool {
        #[cfg(feature = "cuda")]
        return self.precision == Precision::Fast
            && n >= kernels::gpu::FLASH_FROM
            && self.gpu_forward.as_ref().map(|g| g.gpu()).or(self.planned_for.as_ref()).is_some_and(|g| {
                match self.config.mla.map(|ml| ml.flash_shape()) {
                    Some((row, dv)) => latent_flash_wanted() && g.latent_flash_takes(row, dv),
                    None => g.flash_takes(d),
                }
            });
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (d, n);
            false
        }
    }

    /// Whether a call of `n` tokens hands every expert its inputs packed in 8 bits, laid out from rows packed once: the fast
    /// mode on a GPU with the tensor-core products (which flash attention needs too), for formats that have them.
    fn packs_expert_inputs(&self, n: usize) -> bool {
        use tensmath::DTypeId::{GgmlQ1_0, GgmlQ2_0};
        let packed = |l: &Linear| {
            let dtype = l.w.dtype();
            tensmath::packing::vec_dot_packing(dtype).is_some() && !matches!(dtype, GgmlQ1_0 | GgmlQ2_0)
        };
        self.config.layers.iter().all(|s| self.flash_attention(s.d, n))
            && self.blocks.iter().all(|b| match (&b.ffn, &b.experts) {
                (Ffn::Experts { gate, up, .. }, _) => gate.iter().chain([up]).all(packed),
                (_, Some(ex)) => ex.gate.iter().chain([&ex.up]).all(packed),
                _ => true,
            })
    }

    /// What placement planning needs to know of this model (`crate::plan::Shape`): its matrices but the experts'
    /// in use order (the output layer last), each block's experts, the share of them a token reads, and the
    /// cache's bytes for a context of `n_ctx`.
    #[cfg(feature = "cuda")]
    pub fn plan_shape(&mut self, n_ctx: usize) -> crate::plan::Shape {
        let cache = self.kv_cache_bytes(n_ctx);
        let (n_expert, used, blocks) = (self.config.n_expert, self.config.n_expert_used, self.config.n_layer);
        let (core, experts) = self.matrices_split_mut();
        crate::plan::Shape {
            core: core.iter().map(|m| m.byte_len() as u64).collect(),
            experts: experts.iter().map(|g| g.iter().map(|m| m.byte_len() as u64).sum()).collect(),
            expert_share: if n_expert > 0 { used as f64 / n_expert as f64 } else { 0.0 },
            blocks,
            cache,
            // The session fills in its own batch (`session::gpu_prompt_batch`); this is the most it takes.
            prompt_batch: 1024,
        }
    }

    /// The size of the weight matrices other than the experts' own gate, up and down tensors (a router
    /// and a shared expert count), in bytes: what must be on the GPU for the whole pass to run there.
    #[cfg(feature = "cuda")]
    pub fn core_weight_bytes(&mut self) -> u64 {
        self.matrices_split_mut().0.iter().map(|m| m.byte_len() as u64).sum()
    }

    /// The size of the model's weight matrices, the ones [`Model::place_on_gpu`] places, in bytes.
    pub fn weight_bytes(&mut self) -> u64 {
        self.matrices_mut().iter().map(|m| m.byte_len() as u64).sum()
    }

    /// Copies the model's weight matrices to `gpu`, in the format they have in the file, so that
    /// their products are computed there. Results do not change: the GPU kernels return the bits of
    /// the CPU code (`kernels::cuda`).
    ///
    /// Matrices are placed in the order the model uses them, the experts' last and a block's experts
    /// together, until the GPU's room for weights is used up, or until the next one would take the
    /// total past `max_bytes` if that is given; the rest stay on the CPU and the model still runs, more
    /// slowly. The returned [`Placement`] says how many went where. Unless
    /// [`Model::enable_gpu_forward`] is used, everything that is not a matrix product (attention,
    /// normalisation, sampling) runs on the CPU.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails. Running out of room is not an error.
    #[cfg(feature = "cuda")]
    pub fn place_on_gpu(
        &mut self,
        gpu: &std::sync::Arc<kernels::gpu::Gpu>,
        max_bytes: Option<u64>,
    ) -> Result<Placement> {
        self.place(gpu, max_bytes, false, &mut |_| {})
    }

    /// Places the model's matrices on the Mac's GPU (`kernels::metal`): each copied into the memory the CPU and the GPU
    /// share, the file's pages for it then dropped, so that the weights are held once; until `max_bytes` if that is
    /// given (the rest stay on the CPU). A Mac's GPU has no memory of its own to run out of, only the Mac's.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if Metal has no memory for a copy.
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    pub fn place_on_gpu(
        &mut self,
        gpu: &std::sync::Arc<kernels::gpu::Gpu>,
        max_bytes: Option<u64>,
    ) -> Result<Placement> {
        self.place_on_gpu_reporting(gpu, max_bytes, &mut |_| {})
    }

    /// [`Model::place_on_gpu`] on a Mac's GPU, telling `placed` the bytes of each matrix as it is copied (a
    /// session's loading progress).
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    pub(crate) fn place_on_gpu_reporting(
        &mut self,
        gpu: &std::sync::Arc<kernels::gpu::Gpu>,
        max_bytes: Option<u64>,
        placed: &mut dyn FnMut(u64),
    ) -> Result<Placement> {
        let mut placement =
            Placement { device: kernels::gpu::device_id(0), on_gpu: 0, gpu_bytes: 0, on_cpu: 0, cpu_bytes: 0 };
        for matrix in self.matrices_mut() {
            let bytes = matrix.byte_len() as u64;
            if max_bytes.is_none_or(|limit| placement.gpu_bytes + bytes <= limit) && matrix.place_on_gpu(gpu)? {
                placement.on_gpu += 1;
                placement.gpu_bytes += bytes;
                placed(bytes);
            } else {
                placement.on_cpu += 1;
                placement.cpu_bytes += bytes;
            }
        }
        Ok(placement)
    }

    /// [`Model::place_on_gpu`] for a model that will stream what does not fit ([`Model::stream_rest_to`]):
    /// the output layer first, then the rest in the order the model uses them. The output layer is used for
    /// every token and is often by far the largest matrix (Qwen2.5-32B: 609 MiB, its blocks' largest 111);
    /// streamed, the CPU would compute it for every generated token, and the GPU would need room to copy it
    /// in (`Model::streaming_staging_bytes`).
    ///
    /// # Errors
    ///
    /// As for `place_on_gpu`.
    #[cfg(feature = "cuda")]
    pub fn place_for_streaming(
        &mut self,
        gpu: &std::sync::Arc<kernels::gpu::Gpu>,
        max_bytes: Option<u64>,
    ) -> Result<Placement> {
        self.place(gpu, max_bytes, true, &mut |_| {})
    }

    /// The GPU working memory that streaming this model needs, placed by [`Model::place_for_streaming`]
    /// with `room` bytes for weights, staging and the rest: room for three copies of the largest streamed
    /// matrix in use at once (Q, K and V), each in its pool size class, and for the copies queued ahead of
    /// them (`gpu::streaming_ahead`, a quarter more for the size classes). The largest streamed matrix is the
    /// largest but the output layer when that fits beside the staging, as `place_for_streaming` puts it
    /// first; otherwise the largest of all.
    #[cfg(feature = "cuda")]
    pub fn streaming_staging_bytes(&mut self, room: u64) -> u64 {
        let staging = |largest: u64| {
            3 * crate::kernels::gpu::pool::size_class(largest as usize) as u64 + gpu::streaming_ahead(largest) * 5 / 4
        };
        // The core matrices in use order end with the output layer (`matrices_split_mut`).
        let sizes: Vec<u64> = self.matrices_split_mut().0.iter().map(|m| m.byte_len() as u64).collect();
        let Some((&output, others)) = sizes.split_last() else { return 0 };
        let largest_other = others.iter().copied().max().unwrap_or(0);
        let with_output_resident = staging(largest_other);
        if output + with_output_resident <= room { with_output_resident } else { staging(largest_other.max(output)) }
    }

    /// The GPU working memory that streaming a mixture's CPU-held experts needs ([`Model::stream_rest_to`]):
    /// they are copied a slice at a time (`gpu::expert_slices`), and `model::gpu`'s expert path holds a gate and
    /// an up slice at once: room for three slices, each in its pool size class, and for the copies queued
    /// ahead (`gpu::streaming_ahead`, a quarter more for the size classes). 0 for a dense model.
    #[cfg(feature = "cuda")]
    pub fn expert_staging_bytes(&mut self) -> u64 {
        let n_expert = self.config.n_expert;
        let largest = self
            .matrices_split_mut()
            .1
            .iter()
            .flatten()
            .map(|m| gpu::expert_slices(m, n_expert).2 as u64)
            .max()
            .unwrap_or(0);
        if largest == 0 {
            return 0;
        }
        3 * crate::kernels::gpu::pool::size_class(largest as usize) as u64 + gpu::streaming_ahead(largest) * 5 / 4
    }

    /// [`Model::place_on_gpu`] (`output_first` false) or [`Model::place_for_streaming`] (true), telling `placed`
    /// the bytes of each matrix as it is copied to the GPU (a session's loading progress).
    #[cfg(feature = "cuda")]
    pub(crate) fn place(
        &mut self,
        gpu: &std::sync::Arc<kernels::gpu::Gpu>,
        max_bytes: Option<u64>,
        output_first: bool,
        placed: &mut dyn FnMut(u64),
    ) -> Result<Placement> {
        let mut placement = Placement {
            device: crate::kernels::gpu::device_id(gpu.ordinal()),
            on_gpu: 0,
            gpu_bytes: 0,
            on_cpu: 0,
            cpu_bytes: 0,
        };
        // Whether the file's pages stay in the page cache once copied (a later load then reads memory): decided once
        // for the model, by the memory there is for all of its weights (`kernels::file_stays_cached`).
        let keep_cached = kernels::file_stays_cached(self.weight_bytes());
        // The weights are read in from the file ahead of their copies, in the order of the loops below
        // (`ReadAhead`); each loop says when it is done with a matrix, copied or not.
        let ahead = {
            let output = self.output.w.data();
            let mut order = if output_first { vec![output.clone()] } else { Vec::new() };
            let (core, experts) = self.matrices_split_mut();
            let rest = core.into_iter().chain(experts.into_iter().flatten()).map(|m| m.data());
            order.extend(rest.filter(|data| !(output_first && data.same_bytes(&output))));
            ReadAhead::start(order)
        };
        if output_first {
            let bytes = self.output.w.byte_len() as u64;
            if max_bytes.is_none_or(|limit| bytes <= limit) && self.output.w.place_on_gpu_cached(gpu, keep_cached)? {
                placement.on_gpu += 1;
                placement.gpu_bytes += bytes;
                placed(bytes);
            }
            ahead.done_with(bytes);
        }
        // The output layer when it was dealt with first: the read-ahead's order has it once, there.
        let first = output_first.then(|| self.output.w.data());
        // DECISION: a model whose pass runs on the CPU keeps its experts there. Its experts' products on the GPU are
        // each a call of their own from the CPU's pass, a piece of 128 rows of one expert at a time, with the
        // activations copied in and out; the CPU reads its experts faster. Moving the other matrices to the GPU
        // still pays (generation nearly twice as fast), but moving the experts there as well, as far as they fit,
        // makes generation slower than running everything on the CPU. The alternative, experts on the GPU
        // whenever they fit, is rejected for that reason.
        let experts_stay = self.pass_on_cpu_only();
        let (core, experts) = self.matrices_split_mut();
        for matrix in core {
            if matrix.gpu_weights().is_some() {
                // The output layer, placed first.
                continue;
            }
            let counted = first.as_ref().is_some_and(|output| matrix.data().same_bytes(output));
            let bytes = matrix.byte_len() as u64;
            let within_limit = max_bytes.is_none_or(|limit| placement.gpu_bytes + bytes <= limit);
            if within_limit && matrix.place_on_gpu_cached(gpu, keep_cached)? {
                placement.on_gpu += 1;
                placement.gpu_bytes += bytes;
                placed(bytes);
            } else {
                placement.on_cpu += 1;
                placement.cpu_bytes += bytes;
            }
            if !counted {
                ahead.done_with(bytes);
            }
        }
        // The experts last, a block's together: a block runs its experts where all of them are.
        for group in experts {
            let bytes: u64 = group.iter().map(|m| m.byte_len() as u64).sum();
            let within_limit = !experts_stay && max_bytes.is_none_or(|limit| placement.gpu_bytes + bytes <= limit);
            for matrix in group {
                let bytes = matrix.byte_len() as u64;
                if within_limit && matrix.place_on_gpu_cached(gpu, keep_cached)? {
                    placement.on_gpu += 1;
                    placement.gpu_bytes += bytes;
                    placed(bytes);
                } else {
                    placement.on_cpu += 1;
                    placement.cpu_bytes += bytes;
                }
                ahead.done_with(bytes);
            }
        }
        drop(ahead);
        // The weights left on the CPU are read from the first token on: start reading them in now.
        if placement.on_gpu > 0 {
            for matrix in self.matrices_mut() {
                if matrix.gpu_weights().is_none() {
                    matrix.prefetch();
                }
            }
        }
        Ok(placement)
    }

    /// Where this model's weights and a cache of `capacity` tokens are ([`crate::session::ModelMemory`]).
    pub(crate) fn memory_use(&mut self, capacity: usize, cache_on_gpu: bool) -> crate::session::ModelMemory {
        let mut m =
            crate::session::ModelMemory { cache: self.kv_cache_bytes(capacity), cache_on_gpu, ..Default::default() };
        for matrix in self.matrices_mut() {
            let bytes = matrix.byte_len() as u64;
            if !matrix.in_cpu_memory() {
                m.weights_gpu += bytes;
            } else {
                m.weights_cpu += bytes;
                if matrix.is_streamed() {
                    m.weights_streamed += bytes;
                }
            }
        }
        m
    }

    /// Reads the weights held in CPU memory (all of them on the CPU; those a GPU placement left there) in from a
    /// mapped file now, telling `read` the bytes of each step, so that a session's loading takes the time the
    /// first reply would otherwise spend waiting on the disk, and can say how far it has got. Weights already in
    /// memory cost a pass over their pages.
    ///
    /// DECISION: not when they are more than the memory available (`MemAvailable`, or within a container's
    /// limit when that is less, as tensmem reports it): read in
    /// order, the last would push out the first before a product reads them. They are then read as they are
    /// used, as before, and counted at once. Reading in pays from a cold page cache: an 8B model's opening and
    /// first reply take about a quarter less time, the prompt reading twice as fast instead of waiting on the
    /// disk, though the opening itself takes longer. From a warm page cache it makes no difference.
    pub(crate) fn read_in(&mut self, read: &mut dyn FnMut(u64)) {
        use tensmem::backend::MemoryBackend;
        // A step of reading, one thread's: a batch of steps (one a thread) between reports keeps the percentage
        // smooth (about 2% of an 8 GB model a report on 8 threads).
        const STEP: usize = 16 << 20;
        let matrices: Vec<&Matrix> =
            self.matrices_mut().into_iter().filter(|m| m.in_cpu_memory()).map(|m| &*m).collect();
        let total: u64 = matrices.iter().map(|m| m.byte_len() as u64).sum();
        let cpu = tensmem::backend::cpu::CpuBackend::new().info();
        if let Some(free) = cpu.free_bytes
            && total > free
        {
            let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
            let reason = format!(
                "the {:.1} GiB of weights in CPU memory are more than the {:.1} GiB available",
                gib(total),
                gib(free)
            );
            match &cpu.limit {
                // A container's limit is easily missed: the machine may have the memory. Said by default.
                Some(limit) => log::warn!(
                    "{reason} within {} of {:.1} GiB: they are read from the file as they are used, which slows \
                     the replies",
                    limit.what,
                    gib(limit.bytes)
                ),
                None => log::info!("{reason}: they are read from the file as they are used"),
            }
            read(total);
            return;
        }
        // The operating system reads ahead in large requests while the pages are touched in order.
        for matrix in &matrices {
            matrix.prefetch();
        }
        let mut steps: Vec<&[u8]> = Vec::new();
        for matrix in matrices {
            match matrix.bytes() {
                Ok(bytes) => steps.extend(bytes.chunks(STEP)),
                // Not in CPU memory as bytes: nothing to read in.
                Err(_) => read(matrix.byte_len() as u64),
            }
        }
        // DECISION: several threads, each touching a step's pages, as the forward pass would: one thread kept
        // too few reads in flight and took a page fault at a time. Llama-3.1-8B Q4_K_M on the CPU, opening and a
        // first reply of 36 tokens: one thread, cold 6.8 s against 6.1 s without reading in, warm 3.5 against
        // 3.2; eight threads, the figures above.
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        for batch in steps.chunks(threads) {
            std::thread::scope(|scope| {
                for &step in batch {
                    scope.spawn(move || touch(step));
                }
            });
            read(batch.iter().map(|step| step.len() as u64).sum());
        }
    }

    /// Streams to `gpu` the matrices that [`Model::place_on_gpu`] left on the CPU: they stay in CPU memory,
    /// and the GPU's forward pass ([`Model::enable_gpu_forward`]) copies them in for a prompt or has the CPU
    /// compute them for a few tokens (`model::gpu`). For a mixture of experts, the experts left on the CPU
    /// (whose blocks run them there for a few tokens, and on the GPU from copies for a long prompt); for a
    /// dense model, its matrices. Returns how many were streamed, their bytes, and the largest (the GPU working
    /// memory one copy needs).
    #[cfg(feature = "cuda")]
    pub fn stream_rest_to(&mut self, gpu: &std::sync::Arc<kernels::gpu::Gpu>) -> (usize, u64, u64) {
        let (mut count, mut bytes, mut largest) = (0, 0, 0);
        let (core, experts) = self.matrices_split_mut();
        let matrices: Vec<&mut Matrix> =
            if experts.is_empty() { core } else { experts.into_iter().flatten().collect() };
        for matrix in matrices {
            if matrix.gpu_weights().is_none() && matrix.stream_to(gpu) {
                let b = matrix.byte_len() as u64;
                count += 1;
                bytes += b;
                largest = largest.max(b);
            }
        }
        (count, bytes, largest)
    }

    /// The streamed matrices ([`Model::stream_rest_to`]), in the order a forward pass uses them: the order of
    /// [`Model::matrices_split_mut`], read-only, a block's streamed experts after its other matrices.
    #[cfg(feature = "cuda")]
    pub(super) fn streamed_in_order(&self) -> Vec<&Matrix> {
        let mut all: Vec<&Matrix> = Vec::new();
        if let Some(pli) = &self.per_layer_input {
            all.push(&pli.model_proj.w);
        }
        for block in &self.blocks {
            all.extend(Self::block_matrices(block));
        }
        // Of a mixture only the experts are streamed.
        all.extend(self.own_experts().into_iter().flat_map(|(up, down)| [&up.w, &down.w]));
        all.push(&self.output.w);
        all.retain(|m| m.streamed_to().is_some());
        all
    }

    /// The experts (up and down) of a family whose blocks are its own, a block's after another: inkling2_loop's, whose up
    /// holds their gate too, nemotron_h_moe's and nemochonk's, which have none.
    #[cfg(feature = "cuda")]
    pub(super) fn own_experts(&self) -> Vec<(&super::Linear, &super::Linear)> {
        use super::nemotron_h::NemotronLayer;
        let mut all = Vec::new();
        if let Some(w) = &self.inkling {
            all.extend(w.layers.iter().map(|l| (&l.gate_up, &l.down)));
        }
        if let Some(w) = &self.nemotron {
            all.extend(w.blocks.iter().filter_map(|b| match &b.layer {
                NemotronLayer::Experts(e) => Some((&e.up_exps, &e.down_exps)),
                _ => None,
            }));
        }
        if let Some(w) = &self.nemochonk {
            all.extend(w.experts().map(|e| (&e.up_exps, &e.down_exps)));
        }
        all
    }

    /// A block's matrices in the order a forward pass uses them ([`Model::streamed_in_order`]).
    #[cfg(feature = "cuda")]
    pub(super) fn block_matrices(block: &Block) -> Vec<&Matrix> {
        let mut all: Vec<&Matrix> = Vec::new();
        match &block.mixer {
            Mixer::Attention { qkv, attn_out, head_gate, .. } => {
                match qkv {
                    Qkv::Separate { q, k, v } => {
                        all.push(&q.w);
                        all.extend(k.iter().chain(v.iter()).map(|l| &l.w));
                    }
                    Qkv::Fused(fused) => all.push(&fused.w),
                }
                all.extend(head_gate.iter().map(|l| &l.w));
                all.push(&attn_out.w);
            }
            Mixer::Linear(la) => all.extend([&la.qkv.w, &la.gate.w, &la.beta.w, &la.alpha.w, &la.out.w]),
            Mixer::ShortConv(sc) => all.extend([&sc.in_proj.w, &sc.out_proj.w]),
            Mixer::Mla(m) => {
                all.extend(m.q_a.iter().map(|(a, _)| &a.w));
                all.extend([&m.q.w, &m.kv_a.w]);
                match &m.kv {
                    MlaKv::Decompressed(kv_b) => all.push(&kv_b.w),
                    MlaKv::Absorbed { k_b, v_b } => all.extend([k_b, v_b]),
                }
                all.extend(m.head_gate.iter().map(|l| &l.w));
                all.push(&m.attn_out.w);
            }
            Mixer::Kda(kda) => {
                all.extend([&kda.q.w, &kda.k.w, &kda.v.w, &kda.f_a.w, &kda.beta.w, &kda.g_a.w, &kda.out.w]);
            }
        }
        match &block.ffn {
            Ffn::Dense { gate, up, down } => all.extend([&gate.w, &up.w, &down.w]),
            Ffn::Split { up, down } => all.extend([&up.w, &down.w]),
            // A mixture's experts are streamed when the session asks (`Model::stream_rest_to`): gate and
            // up, then down, as `model::gpu` takes them.
            Ffn::Experts { gate, up, down, .. } => {
                all.extend(gate.iter().map(|l| &l.w));
                all.extend([&up.w, &down.w]);
            }
        }
        // gemma4's experts, after the dense branch beside them.
        if let Some(ex) = &block.experts {
            all.extend(ex.gate.iter().map(|l| &l.w));
            all.extend([&ex.up.w, &ex.down.w]);
        }
        if let Some(pl) = &block.per_layer {
            all.extend([&pl.inp_gate.w, &pl.proj.w]);
        }
        all
    }
}

impl Model {
    /// Whether the fast mode's latent attention of a few tokens (writing, checking guesses) runs on the tensor cores too:
    /// from [`LATENT_FEW_FROM`] tokens in the cache with them (`context`).
    #[cfg(any(feature = "cuda", feature = "metal"))]
    pub(super) fn latent_flash_for_few(&self, n: usize, context: usize, row: usize, lora: usize) -> bool {
        #[cfg(feature = "cuda")]
        return latent_flash_wanted()
            && n < kernels::gpu::FLASH_FROM
            && context >= LATENT_FEW_FROM
            && (row, lora) == (576, 512)
            && self.gpu_forward.as_ref().is_some_and(|g| g.gpu().latent_flash_takes(row, lora));
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (n, context, row, lora);
            false
        }
    }
}

/// The cached tokens from which a few tokens' latent attention is faster on the tensor cores (Ling-3.0-tiny, RTX 5060 Ti, one token at a
/// time: 0.7% slower with 170, 0.4% with 330, level with 530, 2% faster with 930 and 5% with 1,730).
#[cfg(feature = "cuda")]
const LATENT_FEW_FROM: usize = 450;

/// Whether a prompt's latent attention may be flash attention: always, unless the environment sets TENSLIB_LATENT_FLASH to 0
/// (to compare).
#[cfg(feature = "cuda")]
fn latent_flash_wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TENSLIB_LATENT_FLASH").is_none_or(|v| v != "0"))
}

/// Brings the pages of `bytes` into memory, where they lie in a mapped file: one byte read of each.
fn touch(bytes: &[u8]) {
    // 4 KiB is the smallest page size of the systems supported.
    const PAGE: usize = 4096;
    std::hint::black_box(bytes.iter().step_by(PAGE).fold(0u8, |a, &b| a ^ b));
}

/// Reads a model's weights in from its mapped file ahead of their copies to the GPU, on several threads, while
/// `Model::place` copies them: the copy of a matrix whose pages are not in memory takes a page fault at a time on
/// its one thread, and waits on the disk for each.
///
/// The matrices are read in the order they will be copied, a step of 16 MiB a thread, and no further ahead than
/// [`ReadAhead::WINDOW`] of what the copying is done with, so that the memory the read-ahead needs does not grow
/// with the model where a copied matrix's pages are dropped again (`Matrix::place_on_gpu_cached`; they stay where
/// there is memory for the whole model, `kernels::file_stays_cached`).
///
/// DECISION: on, where the system has twice the window available. From a cold page cache on an NVMe disk, it
/// cuts the time a session takes to load its weights by a third to more than half, for models from under 1 GiB
/// to tens of GiB, whether all on the GPU or split with CPU memory. Where memory allows, the pages of copied
/// weights stay in the page cache, and a second load reads them from there. The alternative, reading the whole
/// model in before any copy, is slower and needs memory for all of it. The results are unchanged: only the order
/// of reading differs.
#[cfg(feature = "cuda")]
struct ReadAhead {
    shared: std::sync::Arc<AheadShared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "cuda")]
struct AheadShared {
    /// Each step to read: the matrix's bytes, the step's range in them, and where the step starts in the whole
    /// order of bytes.
    steps: Vec<(crate::canonical::TensorData, std::ops::Range<usize>, u64)>,
    /// The next step to take.
    next: std::sync::atomic::AtomicUsize,
    /// How many bytes of the order the copying is done with, and whether it has ended.
    done: std::sync::Mutex<(u64, bool)>,
    moved: std::sync::Condvar,
}

#[cfg(feature = "cuda")]
impl ReadAhead {
    /// How far ahead of the copying the reading goes, in bytes.
    const WINDOW: u64 = 1 << 30;
    /// A step of reading, one thread's.
    const STEP: usize = 16 << 20;

    /// Starts reading `order` (the matrices as they will be copied) ahead. Nothing is started for a model
    /// smaller than the window's tenth (it is read as fast by its copies), or where memory is short.
    fn start(order: Vec<crate::canonical::TensorData>) -> Self {
        use tensmem::backend::MemoryBackend;
        let total: u64 = order.iter().map(|data| data.len() as u64).sum();
        let available = tensmem::backend::cpu::CpuBackend::new().info().free_bytes;
        let mut steps = Vec::new();
        if total >= Self::WINDOW / 10 && available.is_none_or(|free| free >= 2 * Self::WINDOW) {
            let mut at = 0u64;
            for data in order {
                for start in (0..data.len()).step_by(Self::STEP) {
                    let end = (start + Self::STEP).min(data.len());
                    steps.push((data.clone(), start..end, at + start as u64));
                }
                at += data.len() as u64;
            }
        }
        let shared = std::sync::Arc::new(AheadShared {
            steps,
            next: std::sync::atomic::AtomicUsize::new(0),
            done: std::sync::Mutex::new((0, false)),
            moved: std::sync::Condvar::new(),
        });
        let count = if shared.steps.is_empty() {
            0
        } else {
            std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)
        };
        let threads = (0..count)
            .map(|_| {
                let shared = std::sync::Arc::clone(&shared);
                std::thread::spawn(move || shared.read())
            })
            .collect();
        ReadAhead { shared, threads }
    }

    /// The copying is done with `bytes` more of the order (a matrix copied, or left where it is).
    fn done_with(&self, bytes: u64) {
        self.shared.done.lock().unwrap_or_else(|e| e.into_inner()).0 += bytes;
        self.shared.moved.notify_all();
    }
}

#[cfg(feature = "cuda")]
impl AheadShared {
    /// One thread's reading: the next step, once the copying is within the window of it, until none is left or
    /// the copying has ended.
    fn read(&self) {
        loop {
            let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some((data, range, starts)) = self.steps.get(i) else { return };
            {
                let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
                while !done.1 && *starts > done.0 + ReadAhead::WINDOW {
                    done = self.moved.wait(done).unwrap_or_else(|e| e.into_inner());
                }
                if done.1 {
                    return;
                }
            }
            if let Ok(bytes) = data.bytes() {
                touch(&bytes[range.clone()]);
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for ReadAhead {
    /// The copying has ended (or failed): the readers stop where they are.
    fn drop(&mut self) {
        self.shared.done.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
        self.shared.moved.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// Whether a store of experts (`gpu::expert_cache`) can serve experts of these tensors: their products read a gate's scale by
/// the expert's number, and the store numbers them by slot. Biases it can serve where the gate, up and down all have one
/// (gpt-oss's: they are added by the expert's own number).
#[cfg(feature = "cuda")]
pub(super) fn can_be_stored(gate: Option<&Linear>, up: &Linear, down: &Linear) -> bool {
    let biased = up.bias.is_some();
    gate.is_none_or(|g| g.scale.is_none() && g.bias.is_some() == biased)
        && down.bias.is_some() == biased
        && (gate.is_some() || !biased)
}

/// [`Model::left_of_experts_room`] for blocks whose experts are `blocks` bytes each.
#[cfg(feature = "cuda")]
fn experts_left(room: u64, blocks: impl Iterator<Item = u64>) -> (u64, usize) {
    blocks.fold((room, 0), |(left, out), bytes| if bytes <= left { (left - bytes, out) } else { (left, out + 1) })
}

/// The share of expert calls a store misses when it holds a fraction `f` of each block's experts: fitted to replies
/// of 200 tokens on gemma-4-26B (Q4_K_M, Q8_0) and Qwen3.8-Flash-Next, stores starting from the first experts
/// (2026-12-20; f 0.15 0.18, 0.31 0.11, 0.45 0.047, 0.56 0.026, 0.65 0.017).
#[cfg(feature = "cuda")]
fn store_misses(f: f64) -> f64 {
    if f >= 1.0 { 0.0 } else { 0.45 * (-5.0 * f).exp() }
}

/// How many bytes of the GPU memory left for a mixture's experts (`room`) go to stores of experts
/// (`gpu::expert_cache`) rather than to whole blocks, for `blocks` blocks of `block_bytes` each whose experts are
/// `expert_bytes` each, `used` chosen a token: the split that is predicted to cost a token least, 0 where whole
/// blocks alone are.
///
/// A block held whole costs nothing here; a block with a store costs its call's way to the CPU and back and its
/// misses, each an expert computed on the CPU; a block with neither computes all its chosen experts there. The
/// more blocks are held whole, the less of each other block the stores can hold. `cpu_room` is the CPU memory
/// the experts kept there may take in all (`None`: unknown, no limit): Qwen3.8-Flash-Next with a store for each of
/// its 48 blocks kept 31.9 GiB of experts in a session's 32 GiB and never replied.
///
/// The stores take memory that whole blocks would have taken, and no more: what `room` has beyond a whole number
/// of blocks stays free, as it does without stores. A long prompt's calls use it: with the stores given that too,
/// a 3,864-token prompt of Qwen3.5-35B-A3B was out of GPU memory for its copies 465 times (each time freeing the
/// memory kept for the next), and never without stores.
///
/// DECISION: measured, tokens a second for a reply against the room given to stores (RTX 5060 Ti 16 GB, fast mode):
/// gemma-4-26B Q4_K_M (3 of 30 blocks do not fit) 85 with none, 103 / 107 / 111 / 111 with 0.8 / 1.5 / 2.5 / 4 GiB;
/// its Q8_0 (15 do not fit) 24, and 29 / 43 / 49 with 3 / 5 / 7 GiB; Qwen3.8-Flash-Next (32 of 48) 17, and 29 / 31 /
/// 32 with 4 / 7 / 7.6 GiB. The rule below gives about 2.5 GiB, and everything, for the first and the last.
#[cfg(feature = "cuda")]
pub(crate) fn expert_store_room(
    room: u64,
    blocks: usize,
    block_bytes: u64,
    expert_bytes: u64,
    used: usize,
    cpu_room: Option<u64>,
) -> u64 {
    let fit = (room / block_bytes.max(1)) as usize;
    if fit >= blocks || expert_bytes == 0 {
        return 0;
    }
    let room = fit as u64 * block_bytes;
    // A block with a store keeps all its experts in CPU memory, where a block held whole keeps none: no more
    // blocks get stores than CPU memory holds (the blocks that do not fit the GPU are there in any case).
    let in_cpu_memory = cpu_room.map_or(blocks, |bytes| ((bytes / block_bytes.max(1)) as usize).max(blocks - fit));
    // Seconds: a call's own cost with a store, and an expert computed on the CPU (its bytes read, and its share of
    // the call's work there).
    let (call, expert) = (50e-6, expert_bytes as f64 / 30e9 + 60e-6);
    let experts_per_block = (block_bytes / expert_bytes) as f64;
    let mut best = ((blocks - fit) as f64 * used as f64 * expert, 0u64);
    for whole in blocks.saturating_sub(in_cpu_memory).min(fit)..=fit {
        let store = room - whole as u64 * block_bytes;
        let f = store as f64 / ((blocks - whole) as u64 * block_bytes) as f64;
        // A store smaller than two tokens' experts is not made (`GpuForward::new`).
        if f * experts_per_block < 2.0 * used as f64 {
            continue;
        }
        let cost = (blocks - whole) as f64 * (call + used as f64 * store_misses(f) * expert);
        if cost < best.0 {
            best = (cost, store);
        }
    }
    best.1
}

#[cfg(all(test, feature = "cuda"))]
mod store_tests {
    use super::expert_store_room;

    /// A block that does not fit is passed over, and a smaller one after it takes the room.
    #[test]
    fn a_smaller_block_takes_what_a_larger_one_leaves() {
        assert_eq!(super::experts_left(100, [40, 70, 50, 20].into_iter()), (10, 2));
        assert_eq!(super::experts_left(0, [40, 70].into_iter()), (0, 2));
        assert_eq!(super::experts_left(200, [40, 70].into_iter()), (90, 0));
    }

    /// The split the rule takes for the three measured cases, and none where the model fits or a store would be
    /// too small to hold two tokens' experts.
    #[test]
    fn the_stores_room_follows_the_measurements() {
        const GIB: u64 = 1 << 30;
        // gemma-4-26B Q4_K_M: 30 blocks of 0.56 GiB, 128 experts, 8 used, room for 27: a few blocks' worth.
        let q4 = expert_store_room(27 * 560 * GIB / 1000, 30, 560 * GIB / 1000, 560 * GIB / 1000 / 128, 8, None);
        assert!((3 * GIB / 2..4 * GIB).contains(&q4), "{q4}");
        // Qwen3.8-Flash-Next: 48 blocks of 0.68 GiB, 512 experts, 10 used, room for 16: all of it.
        let shape = (48, 680 * GIB / 1000, 680 * GIB / 1000 / 512, 10);
        let big = expert_store_room(16 * 680 * GIB / 1000, shape.0, shape.1, shape.2, shape.3, None);
        assert_eq!(big, 16 * shape.1);
        // With CPU memory for 43 blocks' experts, 5 blocks stay whole on the GPU and the rest of the room is stores.
        let held = expert_store_room(16 * 680 * GIB / 1000, shape.0, shape.1, shape.2, shape.3, Some(43 * shape.1));
        assert_eq!(held, 11 * shape.1);
        // CPU memory for no more than the blocks that do not fit anyway: stores for those alone.
        let tight = expert_store_room(16 * 680 * GIB / 1000, shape.0, shape.1, shape.2, shape.3, Some(GIB));
        assert!(tight <= shape.1, "{tight}");
        // Room beyond a whole number of blocks is left alone: the stores take what whole blocks would have.
        let beyond = expert_store_room(16 * shape.1 + shape.1 / 2, shape.0, shape.1, shape.2, shape.3, None);
        assert_eq!(beyond, big);
        // Everything fits: no store.
        assert_eq!(expert_store_room(31 * GIB, 30, GIB, GIB / 128, 8, None), 0);
        // Hardly any room: a store could not hold two tokens' experts, whole blocks or nothing.
        assert_eq!(expert_store_room(GIB / 10, 30, GIB, GIB / 128, 8, None), 0);
    }
}
