//! Streamed matrices: their copies queued ahead of use on a second stream (`Streaming`), the slices of a
//! mixture's experts, and the rates measured at load to plan placement (`Model::measure_rates`).

use super::*;

/// The experts of one block: gate (where they have one), up and down, and their small tensors on the GPU.
pub(super) type ExpertSet<'a> = (Option<&'a Linear>, &'a Linear, &'a Linear, Option<&'a GpuExperts>);

impl Model {
    /// The experts of every block that has them, in the order the pass uses them: a block's feed-forward's, or gemma4's
    /// beside its dense branch; or those of a family whose blocks are its own (`Model::own_experts`).
    pub(super) fn expert_sets<'a>(&'a self, g: Option<&'a GpuForward>) -> Vec<ExpertSet<'a>> {
        let mut sets: Vec<ExpertSet<'a>> = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            let extra = g.and_then(|g| g.blocks[i].experts.as_ref());
            if let Ffn::Experts { gate, up, down, .. } = &block.ffn {
                sets.push((gate.as_ref(), up, down, extra));
            }
            if let Some(ex) = &block.experts {
                sets.push((ex.gate.as_ref(), &ex.up, &ex.down, extra));
            }
        }
        let extras = g.map(GpuForward::own_extras).unwrap_or_default();
        let own = self.own_experts().into_iter().enumerate();
        sets.extend(own.map(|(i, (up, down))| (None, up, down, extras.get(i).copied())));
        sets
    }

    /// The copies a prompt's forward call queues, in the order it uses them: a dense model's streamed matrices
    /// whole; a mixture's streamed experts in slices (`expert_slices`), a block's gate and up slices in turn,
    /// then its down slices (`Model::experts_on_gpu`).
    pub(super) fn streamed_sources(&self) -> Result<Vec<Source>> {
        let n_expert = self.config.n_expert;
        let mut sources = Vec::new();
        let mut experts = false;
        let sets = self.expert_sets(self.gpu_forward.as_deref());
        // Where each set's copies begin in `sources`, for layers that run more than once.
        let mut begins = Vec::with_capacity(sets.len());
        for (gate, up, down, extra) in sets {
            begins.push(sources.len());
            if up.w.streamed_to().is_none() {
                continue;
            }
            let tensors: Vec<&kernels::Matrix> = gate.into_iter().chain([up, down]).map(|l| &l.w).collect();
            experts = true;
            // Experts with a gate scale are computed where they are (`Model::experts_on_gpu`).
            if gate.is_some_and(|g| g.scale.is_some()) {
                continue;
            }
            // The parts copied for the call: the tensors' slices, or with a store of the block's experts on
            // the GPU the experts it does not hold now (planned here, read by the block's products).
            let parts = match extra.and_then(|x| x.cache.as_ref()) {
                Some(store) => {
                    let per = block_slices(&tensors, n_expert).1;
                    store.lock().unwrap_or_else(|e| e.into_inner()).plan_prompt(per)
                }
                None => slice_parts(&tensors, n_expert),
            };
            for (j, part) in parts.iter().enumerate() {
                if let Some(g) = gate {
                    sources.push(expert_part_source(&g.w, n_expert, j, part)?);
                }
                sources.push(expert_part_source(&up.w, n_expert, j, part)?);
            }
            for (j, part) in parts.iter().enumerate() {
                sources.push(expert_part_source(&down.w, n_expert, j, part)?);
            }
        }
        if experts {
            // inkling2_loop's core runs `loop_count` times, and each pass takes its copies anew.
            if let Some(k) = self.config.inkling.as_ref().filter(|k| k.loop_count > 1) {
                begins.push(sources.len());
                let (from, to) = (begins[k.loop_start], begins[k.loop_end]);
                let again: Vec<Source> =
                    sources[from..to].iter().cycle().take((k.loop_count - 1) * (to - from)).cloned().collect();
                sources.splice(to..to, again);
            }
            return Ok(sources);
        }
        Ok(self
            .streamed_in_order()
            .into_iter()
            .map(|m| {
                let (dtype, data, row_bytes, cols) = m.staging_source();
                let key = std::ptr::from_ref(m) as usize;
                Source { key, dtype, data: vec![data.clone()], row_bytes, cols }
            })
            .collect())
    }

    /// Starts the copies of a call of `n` tokens, where that many are worth copying for: what is returned ends them
    /// however the call ends.
    pub(super) fn begin_streaming<'a>(
        &self,
        g: &'a GpuForward,
        n: usize,
        by_block: Option<&ByBlock<'_>>,
    ) -> Result<Option<StreamingCall<'a>>> {
        let Some(s) = &g.streaming else { return Ok(None) };
        if n >= REFINE_FROM_TOKENS && by_block.is_none() {
            s.refine(self.precision)?;
        }
        if n < s.copy_from(self.precision) {
            return Ok(None);
        }
        s.start(&g.gpu, self.streamed_sources()?)?;
        Ok(Some(StreamingCall(s)))
    }

    /// The parts of a block's streamed experts that the call in progress copies in ([`Part`]): those planned when
    /// the call began where the block has a store (`ExpertCache::plan_prompt`), else the tensors' slices.
    pub(super) fn streamed_parts(
        &self,
        extra: &GpuExperts,
        tensors: &[&kernels::Matrix],
        n_expert: usize,
    ) -> Vec<Part> {
        match &extra.cache {
            Some(store) => store.lock().unwrap_or_else(|e| e.into_inner()).prompt_parts().to_vec(),
            None => slice_parts(tensors, n_expert),
        }
    }

    /// Part `index` (the experts of `part`'s runs, one after another) of the streamed expert tensor `m` on the
    /// GPU: its copy queued ahead (`Streaming`), or copied now.
    pub(super) fn expert_part(
        &self,
        gpu: &Arc<Gpu>,
        m: &kernels::Matrix,
        index: usize,
        part: &[(usize, usize)],
    ) -> Result<HeldWeights<'_>> {
        let n_expert = self.config.n_expert;
        let streaming = self.gpu_forward.as_deref().and_then(|g| g.streaming.as_ref()).expect("experts are streamed");
        let now = || {
            let source = expert_part_source(m, n_expert, index, part)?;
            let runs = source.runs()?;
            Ok(kernels::cuda::GpuWeights::stage_runs(gpu, source.dtype, &runs, source.row_bytes, source.cols)?)
        };
        Ok(streaming.copy(gpu, part_key(m, index), &now)?.expect("streamed matrices have a GPU kernel"))
    }
}

/// Copies of streamed matrices queued ahead of their use, on a second stream, so that they cross the PCIe
/// link while the GPU computes.
///
/// ```text
///   copies stream:   copy A - copy B -(wait: A's kernels done)- copy C into A's memory - ...
///                       |       |                                   |
///   default stream:  (wait A) kernels on A - (wait B) kernels on B - (wait C) ...
/// ```
///
/// A forward call of a prompt ([`Model::forward_gpu`], `n >= Streaming::copy_from(..)`) starts a [`PrefetchState`]
/// that queues the streamed matrices in their order of use, up to `ahead` bytes beyond the one in use;
/// [`Model::weights`] takes each from it. The memory of the streamed weights is page-locked once
/// (`registered`), so that the copies run on their own; without that they still give the same results.
#[derive(Debug)]
pub(super) struct Streaming {
    pub(super) copies: Arc<crate::kernels::cuda::Stream>,
    /// Page-locked host memory: one range per buffer that holds streamed weights (a mapped file, usually).
    /// Held for its lifetime, never read.
    pub(super) _registered: Vec<crate::kernels::cuda::HostRegistration>,
    /// How many bytes of copies may be queued ahead of the matrix in use.
    pub(super) ahead: u64,
    /// From how many tokens a streamed matrix is copied to the GPU rather than computed by the CPU, in the
    /// exact and the fast mode ([`Streaming::copy_from`]); refined at the first prompts ([`Streaming::refine`]).
    pub(super) copy_from: [std::sync::atomic::AtomicUsize; 2],
    /// What the switch point is computed from, and the matrix the CPU's rate is measured on again.
    pub(super) switch: Switch,
    pub(super) state: std::sync::Mutex<Option<PrefetchState>>,
    /// While a prompt is read block by block: the copies kept of the block in progress.
    pub(super) kept: std::sync::Mutex<Option<KeptCopies>>,
}

/// The copies of a block's streamed weights that the parts of a prompt read block by block share, by key: as many as
/// `room` bytes hold; each part copies the others for itself.
#[derive(Debug)]
pub(super) struct KeptCopies {
    room: u64,
    /// Bytes free besides, which the copies queued for the block after may take ([`Streaming::queue_room`]).
    spare: u64,
    bytes: u64,
    copies: Vec<(usize, Arc<kernels::cuda::Prefetched>)>,
}

/// Calls of this many tokens or more refine the switch point ([`Streaming::refine`]): prompts, not generation.
pub(super) const REFINE_FROM_TOKENS: usize = 32;

/// How many measurements [`Streaming::refine`] takes in each mode.
const REFINES: usize = 4;

fn mode_index(precision: crate::model::Precision) -> usize {
    match precision {
        crate::model::Precision::Exact => 0,
        crate::model::Precision::Fast => 1,
    }
}

/// What [`Streaming`]'s switch point is computed from.
#[derive(Debug)]
pub(super) struct Switch {
    /// The copy's seconds a byte (the link).
    copy: f64,
    /// The CPU's cost a byte and token over its measured 16-token rate, per mode: 1 for dense matrices; for a
    /// mixture's experts their share of a block's bytes a token touches times the few-token factor.
    factor: [f64; 2],
    /// The largest switch point.
    max: usize,
    /// The CPU's 16-token rate, seconds a byte and token, per mode: the one measured at load (on the largest
    /// streamed matrix), until [`Streaming::refine`]'s first measurement replaces it; then the fastest of those.
    cpu: std::sync::Mutex<[(f64, bool); 2]>,
    refines_left: [std::sync::atomic::AtomicUsize; 2],
    /// What the rate is measured on: the largest streamed matrix of each format (a handle to the same weights),
    /// with that format's share of the streamed bytes.
    probe: Vec<(kernels::Matrix, f64)>,
}

impl Switch {
    /// Where copying costs what the CPU's products of that many tokens cost.
    fn point(&self, mode: usize, cpu: f64) -> usize {
        ((self.copy / (self.factor[mode] * cpu)).ceil() as usize).clamp(1, self.max)
    }
}

/// One copy to make: where its bytes are (`data`: runs of a tensor's rows, laid one after another on the GPU; a
/// whole matrix is one run), and `key`, the address of its [`kernels::Matrix`] in the model, by which
/// [`Model::weights`] finds it (compared, never followed), or a part's key ([`part_key`]).
#[derive(Debug, Clone)]
pub(super) struct Source {
    pub(super) key: usize,
    pub(super) dtype: crate::dtype::DTypeId,
    pub(super) data: Vec<crate::canonical::TensorData>,
    pub(super) row_bytes: usize,
    pub(super) cols: usize,
}

impl Source {
    /// The bytes of the copy.
    fn len(&self) -> usize {
        self.data.iter().map(crate::canonical::TensorData::len).sum()
    }

    /// The runs' bytes, in order.
    fn runs(&self) -> Result<Vec<&[u8]>> {
        self.data.iter().map(crate::canonical::TensorData::bytes).collect()
    }
}

/// A part of a block's streamed experts, copied to the GPU as one matrix: runs of experts, each (first expert,
/// experts), laid one after another. A slice of the tensors is one run; with a store of experts on the GPU a part
/// is the runs of experts the store does not hold (`ExpertCache::plan_prompt`).
pub(super) type Part = Vec<(usize, usize)>;

/// The copies of one forward call ([`Streaming`]).
#[derive(Debug)]
pub(super) struct PrefetchState {
    pub(super) order: Vec<Source>,
    /// The next of `order` to queue.
    pub(super) next: usize,
    /// Queued copies not yet taken, with the event that marks each as done.
    pub(super) queued: std::collections::VecDeque<(usize, kernels::cuda::GpuWeights, crate::kernels::cuda::Event, u64)>,
    pub(super) queued_bytes: u64,
}

impl Streaming {
    /// Page-locks the host memory of the streamed matrices and makes the copy stream. Memory the driver
    /// will not lock is left as it is: copies from it are correct, only not overlapped. `copied` is the share of
    /// the streamed bytes a call copies: 1, or less where stores on the GPU hold some of them (`expert_cache`).
    pub(super) fn new(
        gpu: &Arc<Gpu>,
        streamed: &[&kernels::Matrix],
        measured: Option<crate::plan::Rates>,
        expert_share: Option<(f64, usize)>,
        copied: f64,
    ) -> Result<Self> {
        let backend = gpu.device();
        // One range per buffer, from the first streamed byte to the last.
        let mut spans: Vec<(Arc<tensmem::Buffer>, usize, usize)> = Vec::new();
        for m in streamed {
            let data = m.staging_source().1;
            let (from, to) = (data.offset(), data.offset() + data.len());
            match spans.iter_mut().find(|(b, _, _)| Arc::ptr_eq(b, data.buffer())) {
                Some(span) => (span.1, span.2) = (span.1.min(from), span.2.max(to)),
                None => spans.push((Arc::clone(data.buffer()), from, to)),
            }
        }
        let mut registered = Vec::new();
        for (buffer, from, to) in &spans {
            let Ok(bytes) = buffer.host_range(*from, to - from) else { continue };
            // SAFETY: the buffer is held by the model's tensors, which outlive its `GpuForward` and so this
            // registration (the model drops `gpu_forward` before or with its matrices).
            match unsafe { backend.register_host(bytes, !buffer.is_writable()) } {
                Ok(registration) => registered.push(registration),
                Err(error) => log::debug!(
                    "streamed matrices: {} MiB of host memory not page-locked ({error}); copies from it are not \
                     overlapped",
                    bytes.len() >> 20
                ),
            }
        }
        log::debug!("streamed matrices: {} of {} host ranges page-locked", registered.len(), spans.len());
        // A mixture's experts are copied a slice at a time (`expert_slices`); the queue ahead holds slices.
        let largest = streamed
            .iter()
            .map(|m| match expert_share {
                Some((_, n_expert)) => expert_slices(m, n_expert).2 as u64,
                None => m.byte_len() as u64,
            })
            .max()
            .unwrap_or(0);
        let ahead = streaming_ahead(largest);
        let copies = Arc::new(backend.new_stream()?);
        // DECISION: the switch point is where copying a matrix costs what the CPU's products of that many
        // tokens cost, from the running machine's own timings of the largest streamed matrix
        // (`measure_rates`): the copy's time a byte over the CPU's time a byte and token. On a dense model over
        // a PCIe gen 3 x8 link that ratio is around 8 in the exact mode and 20 to 25 in the fast mode, and
        // copying does start to pay at about that many tokens, so the ratio is used as it is, with no
        // correction. A faster link or a slower CPU lowers it.
        // The rates measured when the model was placed (`Model::measure_rates`), else measured now.
        let rates = match measured {
            Some(rates) => rates,
            None => {
                let mut rates = crate::plan::Rates::prior(Default::default());
                measure_rates(gpu, streamed, &mut rates)?;
                rates
            }
        };
        let (copy, exact, fast) = (1.0 / rates.link, rates.cpu_prompt[0], rates.cpu_prompt[1]);
        // A mixture's streamed experts: copying a block's experts costs their bytes over the link, and the
        // CPU's products for n tokens touch n times the experts' share of those bytes (each token chooses k of
        // E), at the CPU's few-token rate for experts (`plan::Rates::cpu_prompt_experts`). DECISION: copy from
        // the n where the two meet. For a mixture that chooses 8 of 128 experts, a block's experts for a prompt
        // of about 500 tokens take the CPU several times longer than copying them over a PCIe gen 3 x8 link.
        let prior = crate::plan::Rates::prior(Default::default());
        let switch = Switch {
            // With stores of experts on the GPU a call copies only what they do not hold (`copied` of the streamed
            // bytes), while the CPU's cost for the same blocks is what it was: copying pays from fewer tokens.
            copy: copy * copied,
            // The experts' few-token rate keeps its measured ratio to the 16-token rate (`plan::Rates::prior`).
            factor: match expert_share {
                Some((share, _)) => [
                    share * prior.cpu_prompt_experts[0] / prior.cpu_prompt[0],
                    share * prior.cpu_prompt_experts[1] / prior.cpu_prompt[1],
                ],
                None => [1.0, 1.0],
            },
            max: if expert_share.is_some() { EXPERTS_COPY_FROM_MAX } else { PROMPT_COPY_FROM_MAX },
            cpu: std::sync::Mutex::new([(exact, false), (fast, false)]),
            refines_left: [REFINES.into(), REFINES.into()],
            probe: probe_by_format(streamed),
        };
        let copy_from = [switch.point(0, exact).into(), switch.point(1, fast).into()];
        Ok(Streaming {
            copies,
            _registered: registered,
            ahead,
            copy_from,
            switch,
            state: std::sync::Mutex::new(None),
            kept: Default::default(),
        })
    }

    /// From how many tokens of a call a streamed matrix is copied to the GPU rather than computed by the CPU,
    /// in `precision`'s mode.
    pub(super) fn copy_from(&self, precision: crate::model::Precision) -> usize {
        self.copy_from[mode_index(precision)].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Measures the CPU's prompt rate again at the start of a prompt-sized call (the first [`REFINES`] of each
    /// mode), keeps the fastest seen, and sets that mode's switch point from it.
    ///
    /// DECISION: the rate measured while the model loads is not steady: on the same model it can vary by
    /// nearly a factor of two from one load to the next, and the switch point for its experts with it (by
    /// hundreds of tokens), so a prompt near the switch point could run half again as fast or slow by the luck
    /// of the load. What disturbs a measurement only makes the CPU look slower, so the fastest of several
    /// taken at different times is the estimate; about 12 ms a measurement, before a call that takes a
    /// second. A single measurement at load was rejected for that reason.
    ///
    /// # Errors
    ///
    /// As for the CPU's products.
    pub(super) fn refine(&self, precision: crate::model::Precision) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let mode = mode_index(precision);
        if self.switch.probe.is_empty() {
            return Ok(());
        }
        if self.switch.refines_left[mode].load(Relaxed) == 0 {
            return Ok(());
        }
        self.switch.refines_left[mode].fetch_sub(1, Relaxed);
        let mut measured = 0.0;
        for (m, share) in &self.switch.probe {
            measured += share * cpu_prompt_rate(m, precision)?;
        }
        let mut cpu = self.switch.cpu.lock().unwrap_or_else(|e| e.into_inner());
        cpu[mode] = (if cpu[mode].1 { cpu[mode].0.min(measured) } else { measured }, true);
        let point = self.switch.point(mode, cpu[mode].0);
        self.copy_from[mode].store(point, Relaxed);
        log::debug!(
            "streamed matrices: the CPU's rate measured at {:.2e} s a byte and token (kept {:.2e}); copied to the GPU \
             from {point} tokens in the {precision:?} mode",
            measured,
            cpu[mode].0
        );
        Ok(())
    }

    /// From here on, keeps the copies taken, up to `room` bytes of them (and as many again as the second number in `room`
    /// may be queued beside them, for the block after), for the other parts of a prompt read block by
    /// block, giving back those kept before (the block before's). `None` keeps none.
    pub(super) fn keep_block(&self, room: Option<(u64, u64)>) {
        *self.kept.lock().unwrap_or_else(|e| e.into_inner()) =
            room.map(|(room, spare)| KeptCopies { room, spare, bytes: 0, copies: Vec::new() });
    }

    /// [`Streaming::keep_block`] at the start of a block of a pass block by block, with the copies that follow queued into
    /// the room the block before's leave: they arrive beside the work that comes before the block's experts.
    pub(super) fn next_block(&self, gpu: &Arc<Gpu>, room: (u64, u64)) -> Result<()> {
        self.keep_block(Some(room));
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = guard.as_mut() else { return Ok(()) };
        match self.fill(gpu, state, None) {
            Err(error) if out_of_gpu_memory(&error) => Ok(()),
            other => other,
        }
    }

    /// The bytes of copies that may be queued now: what the room for a block's kept copies has left and what is free
    /// besides, and `ahead` at least. (`ahead` on top of the room, whatever was free: the work beside the copies ran out of
    /// memory with GLM-4.7-Flash and 11 GiB.)
    fn queue_room(&self) -> u64 {
        let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        self.ahead.max(kept.as_ref().map_or(0, |k| k.room.saturating_sub(k.bytes) + k.spare))
    }

    /// Gives back every copy kept and keeps no more in this call; whether there were any.
    fn give_up_kept(&self) -> bool {
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        kept.as_mut().is_some_and(|k| {
            (k.room, k.spare, k.bytes) = (0, 0, 0);
            !std::mem::take(&mut k.copies).is_empty()
        })
    }

    /// The copy with `key`: kept by an earlier part of the prompt; or the queued one ([`Streaming::take`]); or made now
    /// by `now`, for one that an earlier part used and did not keep, or outside a call's copies. Kept for the parts
    /// after this one where there is room. Where the GPU has no memory for it, the kept copies go first.
    pub(super) fn copy(
        &self,
        gpu: &Arc<Gpu>,
        key: usize,
        now: &dyn Fn() -> Result<Option<kernels::cuda::GpuWeights>>,
    ) -> Result<Option<HeldWeights<'static>>> {
        let found = |k: &KeptCopies| k.copies.iter().find(|(at, _)| *at == key).map(|(_, copy)| Arc::clone(copy));
        if let Some(copy) = self.kept.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(found) {
            return Ok(Some(HeldWeights::Kept(copy)));
        }
        let get = || -> Result<Option<kernels::cuda::Prefetched>> {
            if let Some(queued) = self.take(gpu, key)? {
                return Ok(Some(queued));
            }
            // A copy made now while others are queued takes memory a queued one may reuse, so it is released the same
            // way.
            let made = with_pools_trimmed(gpu, now)?;
            Ok(made.map(|weights| kernels::cuda::Prefetched { weights, copies: Arc::clone(&self.copies) }))
        };
        let copy = match get() {
            Err(error) if out_of_gpu_memory(&error) && self.give_up_kept() => {
                log::debug!(
                    "out of GPU memory for a copy: the block's kept copies given back, each part copies its own"
                );
                get()?
            }
            other => other?,
        };
        let Some(copy) = copy else { return Ok(None) };
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        match kept.as_mut() {
            Some(k) if k.bytes + copy.weights.bytes() as u64 <= k.room => {
                k.bytes += copy.weights.bytes() as u64;
                let copy = Arc::new(copy);
                k.copies.push((key, Arc::clone(&copy)));
                Ok(Some(HeldWeights::Kept(copy)))
            }
            _ => Ok(Some(HeldWeights::Once(kernels::cuda::OnGpu::Prefetched(copy)))),
        }
    }

    /// Starts a forward call's copies: queues the first streamed matrices of `order`.
    pub(super) fn start(&self, gpu: &Arc<Gpu>, order: Vec<Source>) -> Result<()> {
        let mut state = PrefetchState { order, next: 0, queued: Default::default(), queued_bytes: 0 };
        self.fill(gpu, &mut state, None)?;
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = Some(state);
        Ok(())
    }

    /// Queues copies in order while they fit in `ahead` bytes (always at least one), and in any case up to
    /// and including the one at `until`, if that is still to come.
    pub(super) fn fill(&self, gpu: &Arc<Gpu>, state: &mut PrefetchState, until: Option<usize>) -> Result<()> {
        let needed = until.and_then(|key| state.order[state.next..].iter().position(|s| s.key == key));
        let must = needed.map_or(state.next, |i| state.next + i + 1);
        let room = self.queue_room();
        while let Some(source) = state.order.get(state.next) {
            let bytes = source.len() as u64;
            if state.next >= must && !state.queued.is_empty() && state.queued_bytes + bytes > room {
                break;
            }
            let host = source.runs()?;
            let staged = with_pools_trimmed(gpu, || {
                // SAFETY: `host` is the model's weights, unchanged while the model lives, which is longer than this
                // forward call; `finish` waits for the stream before the call returns.
                Ok(unsafe {
                    kernels::cuda::GpuWeights::stage_runs_async(
                        gpu,
                        source.dtype,
                        &host,
                        source.row_bytes,
                        source.cols,
                        &self.copies,
                    )
                }?)
            })?
            .expect("streamed matrices have a GPU kernel (Matrix::stream_to)");
            let done = gpu.device().new_event()?;
            self.copies.record(&done)?;
            state.queued.push_back((source.key, staged, done, bytes));
            state.queued_bytes += bytes;
            state.next += 1;
        }
        Ok(())
    }

    /// The queued copy of the matrix at `key`, with the default stream made to wait for it; queued now with
    /// those before it when it was not yet (a matrix used earlier than [`Model::streamed_in_order`] says).
    /// `None` when there is no such copy: no call is running, or the matrix was taken already.
    pub(super) fn take(&self, gpu: &Arc<Gpu>, key: usize) -> Result<Option<kernels::cuda::Prefetched>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(state) = guard.as_mut() else { return Ok(None) };
        if !state.queued.iter().any(|(k, ..)| *k == key) {
            self.fill(gpu, state, Some(key))?;
        }
        let Some(at) = state.queued.iter().position(|(k, ..)| *k == key) else { return Ok(None) };
        let (_, weights, done, bytes) = state.queued.remove(at).expect("found above");
        state.queued_bytes -= bytes;
        gpu.device().default_stream().wait(&done)?;
        // The copies queued ahead only save time: where there is no memory for the next, it is asked for when it is
        // needed, and this one, which is here, is used.
        match self.fill(gpu, state, None) {
            Err(error) if out_of_gpu_memory(&error) => {
                log::debug!("out of GPU memory for a copy ahead of its use ({error}): it is made when it is needed");
            }
            other => other?,
        }
        Ok(Some(kernels::cuda::Prefetched { weights, copies: Arc::clone(&self.copies) }))
    }

    /// Whether a prompt's call or pass is under way, whose copies were planned when it began.
    pub(super) fn in_call(&self) -> bool {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Ends a forward call's copies: waits for those still queued, then frees them.
    pub(super) fn finish(&self) -> Result<()> {
        self.keep_block(None);
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.copies.synchronize()?;
        drop(state);
        Ok(())
    }
}

/// Whether `error` says that the GPU has no memory left.
fn out_of_gpu_memory(error: &Error) -> bool {
    matches!(error, Error::Mem(tensmem::MemError::OutOfMemory { .. }))
}

/// What `copy` makes; made again, where the GPU has no memory for it, after the working memory kept for reuse is given
/// back. A copy that finds no memory frees the copies kept (tensmath-cuda), but not the buffers of the calls before
/// it, whose sizes change as the context grows: with a few MiB missing, a prompt of Qwen3.5-35B-A3B on 11 GiB failed
/// beside them, and the session went on on the CPU at a tenth of the speed.
fn with_pools_trimmed<T>(gpu: &Arc<Gpu>, copy: impl Fn() -> Result<T>) -> Result<T> {
    match copy() {
        Err(error) if out_of_gpu_memory(&error) => {
            log::debug!("out of GPU memory for a copy ({error}): the working memory kept for reuse given back");
            gpu.trim_pools();
            copy()
        }
        other => other,
    }
}

/// How many bytes of copies [`Streaming`] queues ahead of the matrix in use, for a model whose largest streamed
/// matrix has `largest` bytes: that matrix, and at least [`AHEAD_MIN_BYTES`].
///
/// DECISION: on a small dense model, prompts in the exact mode are several percent slower queueing only the
/// next copy than queueing about 80 MB, about the same from 80 to 320 MB, and slower again (around 15%) at
/// 640 MB. A queue of the largest matrix alone is too short when that matrix is small (prompts lose about 9%
/// when it is under 30 MB); hence a floor ([`AHEAD_MIN_BYTES`]) rather than the largest matrix alone.
pub(in crate::model) fn streaming_ahead(largest: u64) -> u64 {
    largest.max(AHEAD_MIN_BYTES)
}

/// How a streamed expert tensor of `n_expert` experts is copied: in `count` slices of `per` experts (the last
/// perhaps fewer), each at most `bytes`. A block's gate, up and down tensors are sliced alike, by the largest
/// of them (`block_slices`).
pub(in crate::model) fn expert_slices(m: &kernels::Matrix, n_expert: usize) -> (usize, usize, usize) {
    let count = m.byte_len().div_ceil(EXPERT_SLICE_BYTES).clamp(1, n_expert.max(1));
    let per = n_expert.div_ceil(count);
    (n_expert.div_ceil(per), per, per * (m.byte_len() / n_expert.max(1)))
}

/// The slicing of a block's streamed expert tensors: that of the largest of them ([`expert_slices`]), the same
/// experts in each slice of each tensor.
pub(super) fn block_slices(tensors: &[&kernels::Matrix], n_expert: usize) -> (usize, usize) {
    let largest = tensors.iter().copied().max_by_key(|m| m.byte_len()).expect("a block's expert tensors");
    let (count, per, _) = expert_slices(largest, n_expert);
    (count, per)
}

/// The slices of a block's streamed tensors as parts, in order ([`block_slices`]): each one run of experts.
pub(super) fn slice_parts(tensors: &[&kernels::Matrix], n_expert: usize) -> Vec<Part> {
    let (count, per) = block_slices(tensors, n_expert);
    (0..count).map(|s| vec![(s * per, per.min(n_expert - s * per))]).collect()
}

/// The experts of `part`'s runs in the expert tensor `m` as a copy's source, the tensor's part `index` (its key:
/// parts are numbered from 0 within a call).
pub(super) fn expert_part_source(
    m: &kernels::Matrix,
    n_expert: usize,
    index: usize,
    part: &[(usize, usize)],
) -> Result<Source> {
    let (dtype, whole, row_bytes, cols) = m.staging_source();
    let expert_bytes = m.byte_len() / n_expert;
    let mut data = Vec::with_capacity(part.len());
    for &(lo, take) in part {
        assert!(take > 0 && lo + take <= n_expert, "experts of the tensor");
        data.push(crate::canonical::TensorData::new(
            std::sync::Arc::clone(whole.buffer()),
            whole.offset() + lo * expert_bytes,
            take * expert_bytes,
        )?);
    }
    Ok(Source { key: part_key(m, index), dtype, data, row_bytes, cols })
}

/// The key of part `index` of the expert tensor `m` among a call's copies: the tensor's address times 1024, plus 1
/// and the part's number. A call has at most as many parts as the tensor has experts (the runs a store does not
/// hold), which may be more than a `Matrix` has bytes, so the address plus the number could be another tensor's
/// key; times 1024 it cannot, for fewer than 1023 parts.
fn part_key(m: &kernels::Matrix, index: usize) -> usize {
    assert!(index < 1023, "a tensor's parts");
    (std::ptr::from_ref(m) as usize).wrapping_mul(1024) + 1 + index
}

/// The running machine's rates for placement planning (`crate::plan`), measured on the model's own largest matrices
/// in about 50 to 100 ms: the copy to the GPU (two copies of the largest, the faster kept), the CPU's products
/// of one token (over the largest matrices, 64 MB or more of them, beyond the CPU's caches, their pages read in
/// first so that the disk is not measured), and of 16 tokens (up to 1024 rows of the largest), in both modes.
pub(super) fn measure_rates(
    gpu: &Arc<Gpu>,
    matrices: &[&kernels::Matrix],
    rates: &mut crate::plan::Rates,
) -> Result<()> {
    let mut by_size: Vec<&kernels::Matrix> = matrices.to_vec();
    by_size.sort_by_key(|m| std::cmp::Reverse(m.byte_len()));
    let Some(largest) = by_size.first().copied() else { return Ok(()) };
    let copies = gpu.device().new_stream()?;
    let (dtype, data, row_bytes, cols) = largest.staging_source();
    let bytes = data.bytes()?;
    let mut copy = f64::INFINITY;
    for _ in 0..2 {
        let t = std::time::Instant::now();
        // SAFETY: `bytes` is the model's weights, unchanged; the stream is synchronised before the copy is
        // dropped.
        let staged = unsafe { kernels::cuda::GpuWeights::stage_async(gpu, dtype, bytes, row_bytes, cols, &copies) }?;
        copies.synchronize()?;
        drop(staged);
        copy = copy.min(t.elapsed().as_secs_f64() / bytes.len() as f64);
    }
    // One token: enough matrices to be read from memory, not the caches.
    let mut sample = Vec::new();
    let mut sampled = 0usize;
    for m in &by_size {
        if sampled >= 64 << 20 {
            break;
        }
        // A byte a page read first, so that a mapped file's pages are in memory before the timing.
        let b = m.staging_source().1.bytes()?;
        std::hint::black_box(b.iter().step_by(4096).fold(0u8, |a, &v| a ^ v));
        sample.push(*m);
        sampled += m.byte_len();
    }
    // Each timing the best of TRIES, after a product that wakes the thread pool (its workers sleep after a
    // moment idle, and waking them is not what is measured).
    const TRIES: usize = 4;
    let warm = vec![0.5f32; largest.cols()];
    std::hint::black_box(largest.products_on_cpu_as(
        crate::model::Precision::Exact,
        &warm,
        1,
        0,
        largest.rows().min(256),
    )?);
    let one = |precision: crate::model::Precision| -> Result<f64> {
        let mut best = f64::INFINITY;
        for _ in 0..TRIES {
            let t = std::time::Instant::now();
            for m in &sample {
                let x = vec![0.5f32; m.cols()];
                std::hint::black_box(m.products_on_cpu_as(precision, &x, 1, 0, m.rows())?);
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        Ok(sampled as f64 / best)
    };
    use crate::model::Precision::{Exact, Fast};
    let (prompt_exact, prompt_fast) = (cpu_prompt_rate(largest, Exact)?, cpu_prompt_rate(largest, Fast)?);
    // The experts' few-token rate keeps its measured ratio to the 16-token rate (`plan::Rates::prior`).
    let prior = crate::plan::Rates::prior(Default::default());
    rates.cpu_prompt_experts = [
        prompt_exact * prior.cpu_prompt_experts[0] / prior.cpu_prompt[0],
        prompt_fast * prior.cpu_prompt_experts[1] / prior.cpu_prompt[1],
    ];
    rates.link = 1.0 / copy;
    rates.cpu_one = [one(Exact)?, one(Fast)?];
    rates.cpu_prompt = [prompt_exact, prompt_fast];
    rates.measured = vec!["link", "cpu_one", "cpu_prompt"];
    Ok(())
}

/// The largest of `streamed` in each format, with the format's share of all their bytes: a mixture's experts mix
/// formats (Q4_K_M files: Q4_K gate and up, Q5_K or Q6_K down), which the CPU reads at different rates a byte.
///
/// DECISION: measured over the formats in their shares, not on the largest streamed matrix alone. The largest is
/// usually a down projection (Q5_K or Q6_K) where most of the bytes are Q4_K, and a rate taken from it alone puts
/// the switch point of different models off by up to 1.65 times; over the formats in their shares, by 1.1 to
/// 1.2 at most (`plan::Rates::prior`).
fn probe_by_format(streamed: &[&kernels::Matrix]) -> Vec<(kernels::Matrix, f64)> {
    let total: usize = streamed.iter().map(|m| m.byte_len()).sum();
    let mut by_format: Vec<(crate::dtype::DTypeId, &kernels::Matrix, usize)> = Vec::new();
    for m in streamed {
        let dtype = m.staging_source().0;
        match by_format.iter_mut().find(|(d, ..)| *d == dtype) {
            Some((_, largest, bytes)) => {
                *bytes += m.byte_len();
                if m.byte_len() > largest.byte_len() {
                    *largest = m;
                }
            }
            None => by_format.push((dtype, m, m.byte_len())),
        }
    }
    by_format.into_iter().map(|(_, m, bytes)| (m.clone(), bytes as f64 / total.max(1) as f64)).collect()
}

/// The CPU's products of sixteen tokens with up to 1024 rows of `m`, seconds a byte of weights and token: the
/// fastest of four samples, each repeating the product for 3 ms at least, after one run that is not timed. (One
/// product of a mixture's small experts takes about 0.1 ms, too short to time alone.)
fn cpu_prompt_rate(m: &kernels::Matrix, precision: crate::model::Precision) -> Result<f64> {
    const TOKENS: usize = 16;
    const TRIES: usize = 4;
    const SAMPLE: std::time::Duration = std::time::Duration::from_millis(3);
    let (_, _, row_bytes, cols) = m.staging_source();
    let rows = m.rows().min(1024);
    let x: Vec<f32> = (0..TOKENS * cols).map(|i| ((i * 7919 % 2001) as f32 - 1000.0) / 1000.0).collect();
    std::hint::black_box(m.products_on_cpu_as(precision, &x, TOKENS, 0, rows)?);
    let mut best = f64::INFINITY;
    for _ in 0..TRIES {
        let (t, mut runs) = (std::time::Instant::now(), 0usize);
        while runs == 0 || t.elapsed() < SAMPLE {
            std::hint::black_box(m.products_on_cpu_as(precision, &x, TOKENS, 0, rows)?);
            runs += 1;
        }
        best = best.min(t.elapsed().as_secs_f64() / (runs * rows * row_bytes * TOKENS) as f64);
    }
    Ok(best)
}

/// Ends a forward call's copies however the call ends ([`Streaming::finish`]).
pub(super) struct StreamingCall<'a>(pub(super) &'a Streaming);

impl Drop for StreamingCall<'_> {
    fn drop(&mut self) {
        let _ = self.0.finish();
    }
}

impl Model {
    /// Measures the rates placement planning needs on this model's own matrices (`model::gpu`'s `measure_rates`) into
    /// `rates`, and keeps them for this model's streaming to reuse. Only worth its 50 to 100 ms when the model
    /// does not fit on the GPU (`session::place`).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU or the weights cannot be read.
    pub fn measure_rates(&mut self, gpu: &Arc<Gpu>, rates: &mut crate::plan::Rates) -> Result<()> {
        // The matrices the CPU would take: a mixture's experts; otherwise the blocks' matrices, the output layer
        // (placed first, `Model::place_for_streaming`) left out. Their formats set the CPU's rates.
        let (core, experts) = self.matrices_split_mut();
        let experts: Vec<&kernels::Matrix> = experts.into_iter().flatten().map(|m| &*m).collect();
        let sample: Vec<&kernels::Matrix> = if experts.is_empty() {
            let core: Vec<&kernels::Matrix> = core.into_iter().map(|m| &*m).collect();
            let blocks = core.len().saturating_sub(1).max(1);
            core[..blocks.min(core.len())].to_vec()
        } else {
            experts
        };
        measure_rates(gpu, &sample, rates)?;
        self.measured_rates = Some(rates.clone());
        Ok(())
    }
}
