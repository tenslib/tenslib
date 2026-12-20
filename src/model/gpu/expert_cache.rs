//! A store of a block's experts on the GPU for a mixture whose experts stay in CPU memory: the experts a reply
//! is using are kept on the GPU, an expert a slot, and the rest are computed on the CPU and then take a slot.
//!
//! A mixture too large for the GPU keeps some blocks' experts in CPU memory (`Model::place_on_gpu`), and every
//! token then computes those blocks' chosen experts there. But a reply chooses the same experts again and again
//! (the experts of the token before are chosen again about four times in ten; a third of a large mixture's
//! experts serve nine calls in ten of a conversation), so a store of some of them on the GPU takes most of that
//! work back:
//!
//! ```text
//!   the block's experts in CPU memory      e0 e1 e2 ... e511          (the model's file, mapped)
//!   the store on the GPU, C slots          [e7][e130][e2] ... [e44]   gate, up and down rows of C experts
//!
//!   a token:  route on the GPU -> the chosen experts' numbers come down
//!             those in the store   -> their slots' products on the GPU   (the kernels of `experts_by_token`,
//!             the others (misses)  -> `Model::moe_results` on the CPU     reading slots for experts)
//!             the misses' rows go up among the others, and `moe_combine` adds all in the order chosen
//!             each miss then takes the slot used longest ago (its rows copied on a second stream)
//! ```
//!
//! The sum is the one `experts_by_token` makes, over the same rows in the same order; a row computed on the CPU
//! is the row the GPU computes in the exact mode (each product has one definition), so the exact mode keeps its
//! bits. In the fast mode a row's last bits follow the device that computed it, as they already do for a model
//! split between the two.
//!
//! ## Not covered
//!
//! - Calls of more tokens than `experts_by_token` takes (a prompt): those keep their own ways (the experts copied
//!   for the call, or the CPU).
//! - Mixtures whose products read a value per expert by its number (gate or up scales, gpt-oss's biases): the
//!   kernels would read them by slot. Such a block gets no store.
//! - A list of experts to start from (the store starts with the first C experts of each block).

use std::sync::{Arc, Mutex};

use super::GpuExperts;
use super::streaming::Part;
use crate::Result;
use crate::kernels::gpu::{Gpu, GpuBuffer, GpuWeights};
use crate::kernels::{self};
use crate::model::Linear;
use crate::model::Model;
use crate::model::ffn::ExpertAct;

/// No slot.
const NONE: u32 = u32::MAX;

/// One of the experts' tensors in the store: its slots on the GPU, the rows of one expert, and the tensor's bytes
/// in CPU memory (held here, so that they outlive every copy queued from them: the store waits for its stream
/// when it is dropped, before this field goes).
struct Bank {
    weights: GpuWeights,
    rows: usize,
    data: crate::canonical::TensorData,
    row_bytes: usize,
}

impl Bank {
    /// Slots for `capacity` experts of `l` (`rows` rows each), holding its first `capacity` experts; `None`
    /// where the GPU has no kernel or no room for them.
    fn new(gpu: &Arc<Gpu>, l: &Linear, rows: usize, capacity: usize) -> Result<Option<Self>> {
        let (dtype, data, row_bytes, cols) = l.w.staging_source();
        let Some(mut weights) = GpuWeights::reserve(gpu, dtype, row_bytes, cols, capacity * rows)? else {
            return Ok(None);
        };
        weights.fill_rows(0, &data.bytes()?[..capacity * rows * row_bytes])?;
        Ok(Some(Bank { weights, rows, data: data.clone(), row_bytes }))
    }

    /// Queues the copy of expert `e` of the tensor into `slot` on `copies`.
    fn admit(&mut self, e: usize, slot: usize, copies: &crate::kernels::cuda::Stream) -> Result<()> {
        let expert = self.rows * self.row_bytes;
        let bytes = &self.data.bytes()?[e * expert..(e + 1) * expert];
        // SAFETY: `bytes` is memory this bank holds (`data`), which the model's weights never change; the store's
        // drop waits for `copies` before its banks are dropped, so the bytes outlive the copy.
        unsafe { self.weights.fill_rows_async(slot * self.rows, bytes, copies) }?;
        Ok(())
    }
}

/// The store of one block's experts.
pub(super) struct ExpertCache {
    gate: Option<Bank>,
    up: Bank,
    down: Bank,
    capacity: usize,
    /// Each expert's slot, or [`NONE`].
    slot_of: Vec<u32>,
    /// Each slot's expert.
    expert_at: Vec<u32>,
    /// When each slot was last used (`clock`'s value).
    used: Vec<u64>,
    clock: u64,
    /// The copy still under way into a slot: a kernel reading the slot waits for it.
    pending: Vec<Option<crate::kernels::cuda::Event>>,
    copies: Arc<crate::kernels::cuda::Stream>,
    hits: u64,
    misses: u64,
    /// The runs of experts (first, count) a prompt's call copies in for itself: those the store did not hold when
    /// the call began ([`ExpertCache::plan_prompt`]), which the call's products then read as the plan says.
    prompt_parts: Vec<Part>,
    /// Where the calls' time went, in seconds: waiting for the chosen experts' numbers, the misses on the CPU
    /// (with their rows' way down and up), and queueing the copies of the experts taken in.
    spent: [f64; 3],
    calls: u64,
}

impl std::fmt::Debug for ExpertCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExpertCache({} slots, {} hits, {} misses)", self.capacity, self.hits, self.misses)
    }
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // The copies read the model's weights: none may be under way when those go.
        let _ = self.copies.synchronize();
        let per = |s: f64| 1e6 * s / self.calls.max(1) as f64;
        log::debug!(
            "a store of {} experts served {} of {} expert calls from the GPU; a call: {:.0} us for the experts' numbers, \
             {:.0} us for the misses, {:.0} us queueing copies ({} calls)",
            self.capacity,
            self.hits,
            self.hits + self.misses,
            per(self.spent[0]),
            per(self.spent[1]),
            per(self.spent[2]),
            self.calls
        );
    }
}

impl ExpertCache {
    /// A store of `capacity` experts of a block (`up` holds `up_rows` rows an expert), or `None` where the GPU
    /// cannot take it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        gpu: &Arc<Gpu>,
        gate: Option<&Linear>,
        up: &Linear,
        down: &Linear,
        (gate_rows, up_rows, down_rows): (usize, usize, usize),
        n_expert: usize,
        capacity: usize,
        copies: &Arc<crate::kernels::cuda::Stream>,
    ) -> Result<Option<Self>> {
        let capacity = capacity.min(n_expert);
        let gate = match gate {
            Some(g) => match Bank::new(gpu, g, gate_rows, capacity)? {
                Some(bank) => Some(bank),
                None => return Ok(None),
            },
            None => None,
        };
        let (Some(up), Some(down)) =
            (Bank::new(gpu, up, up_rows, capacity)?, Bank::new(gpu, down, down_rows, capacity)?)
        else {
            return Ok(None);
        };
        let mut slot_of = vec![NONE; n_expert];
        for (e, slot) in slot_of.iter_mut().take(capacity).enumerate() {
            *slot = e as u32;
        }
        Ok(Some(ExpertCache {
            gate,
            up,
            down,
            capacity,
            slot_of,
            expert_at: (0..capacity as u32).collect(),
            used: vec![0; capacity],
            clock: 0,
            pending: (0..capacity).map(|_| None).collect(),
            copies: Arc::clone(copies),
            hits: 0,
            misses: 0,
            prompt_parts: Vec::new(),
            spent: [0.0; 3],
            calls: 0,
        }))
    }
}

impl ExpertCache {
    /// Plans a prompt's call (more tokens than the store's own way takes): the experts to copy in for it, in parts
    /// of at most `per` experts (a slice of the streamed tensors), kept for the call's products
    /// ([`ExpertCache::prompt_parts`]). A part is runs of experts the store lacks, laid one after another in one
    /// copy's memory. The experts in no part are in the store, and stay there for the call: a prompt's call takes
    /// no expert in.
    ///
    /// DECISION: a part holds the experts the store lacks and nothing between them. Copying the held experts
    /// between two runs as well (fewer, longer runs) was slower the more was joined: Qwen3-30B-A3B Q4_K_M, a
    /// 502-token prompt, 814 tokens/s with none joined, 688 across one held expert, 547 across four, 517 with
    /// everything copied; 881 without stores. The bytes copied decide, not the number of copies.
    /// DECISION: the runs share copies of a slice's size, rather than each run having a copy's memory of its
    /// own (28 a block on that model, of 1 to 16 MiB): memory of so many sizes could not be used again from one
    /// block to the next, and a 3,864-token prompt of Qwen3.5-35B-A3B ran out of GPU memory and went to the CPU.
    pub(super) fn plan_prompt(&mut self, per: usize) -> Vec<Part> {
        let mut parts: Vec<Part> = Vec::new();
        let mut held = per;
        for (e, _) in self.slot_of.iter().enumerate().filter(|(_, slot)| **slot == NONE) {
            if held == per {
                parts.push(Vec::new());
                held = 0;
            }
            let part = parts.last_mut().expect("a part was begun");
            match part.last_mut() {
                Some((first, count)) if *first + *count == e => *count += 1,
                _ => part.push((e, 1)),
            }
            held += 1;
        }
        log::trace!(
            "a prompt's call: {} experts to copy in {} parts ({} held)",
            parts.iter().flatten().map(|r| r.1).sum::<usize>(),
            parts.len(),
            self.capacity
        );
        self.prompt_parts.clone_from(&parts);
        parts
    }

    /// The GPU memory the store's slots take.
    pub(super) fn bytes(&self) -> u64 {
        let bank = |b: &Bank| b.weights.bytes() as u64;
        self.gate.as_ref().map_or(0, bank) + bank(&self.up) + bank(&self.down)
    }

    /// The parts the call in progress copied in ([`ExpertCache::plan_prompt`]).
    pub(super) fn prompt_parts(&self) -> &[Part] {
        &self.prompt_parts
    }

    /// The slot of expert `e`, which the store holds.
    pub(super) fn slot(&self, e: usize) -> usize {
        assert_ne!(self.slot_of[e], NONE, "expert {e} is in the store");
        self.slot_of[e] as usize
    }

    /// The store's gate, up and down slots, and how many experts each holds.
    pub(super) fn banks(&self) -> (Option<&GpuWeights>, &GpuWeights, &GpuWeights, usize) {
        (self.gate.as_ref().map(|b| &b.weights), &self.up.weights, &self.down.weights, self.capacity)
    }

    /// Makes the kernels queued after this wait for every copy still on its way into the store.
    pub(super) fn wait_for_copies(&mut self, gpu: &Gpu) -> Result<()> {
        for done in self.pending.iter_mut().filter_map(Option::take) {
            gpu.device().default_stream().wait(&done)?;
        }
        Ok(())
    }
}

impl Model {
    /// [`Model::experts_on_gpu`] for `n` tokens of a block whose experts are in CPU memory with a store on the GPU
    /// (the module's docs): `Model::experts_by_token`'s steps over the store's slots, the experts it does not
    /// hold computed on the CPU, their rows put among the others before the sum.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_cached(
        &self,
        gpu: &Gpu,
        extra: &GpuExperts,
        cache: &Mutex<ExpertCache>,
        router: &kernels::Matrix,
        gate: Option<&Linear>,
        up: &Linear,
        down: &Linear,
        fused: bool,
        h: &GpuBuffer,
        router_input: Option<&GpuBuffer>,
        o: &mut GpuBuffer,
        n: usize,
        gelu: bool,
    ) -> Result<()> {
        let c = &self.config;
        let (embd, k) = (c.n_embd, c.n_expert_used);
        let slots = n * k;
        let mut logits = self.router_logits_on_gpu(gpu, router, Some(extra), router_input.unwrap_or(h), n)?;
        let mut table = gpu.scratch(3 * slots)?;
        let ids = self.route_on_gpu(gpu, extra, &mut logits, n, table.buffer_mut(), 0, slots)?;
        let mut bits = vec![0.0f32; slots];
        let started = std::time::Instant::now();
        gpu.download_f32(ids.buffer(), 0, &mut bits)?;
        let numbers = started.elapsed().as_secs_f64();
        let chosen: Vec<usize> = bits.iter().map(|b| b.to_bits() as usize).collect();

        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let cache = &mut *guard;
        cache.clock += 1;
        // Each slot of the call: the store's slot of its expert, or a miss (which reads slot 0: its products are
        // computed and thrown away, the row coming from the CPU).
        let mut missed = vec![false; slots];
        for (i, &e) in chosen.iter().enumerate() {
            match cache.slot_of[e] {
                NONE => {
                    missed[i] = true;
                    bits[i] = f32::from_bits(0);
                    cache.misses += 1;
                }
                slot => {
                    bits[i] = f32::from_bits(slot);
                    cache.used[slot as usize] = cache.clock;
                    cache.hits += 1;
                    // A copy still on its way into the slot: the kernels below wait for it.
                    if let Some(done) = cache.pending[slot as usize].take() {
                        gpu.device().default_stream().wait(&done)?;
                    }
                }
            }
        }
        let any_missed = missed.iter().any(|&m| m);
        // The rows down before the GPU's products are queued, so that the CPU's experts run beside them.
        let mut on_misses = std::time::Duration::ZERO;
        let h_cpu = if any_missed {
            let started = std::time::Instant::now();
            let mut rows = vec![0.0f32; n * embd];
            gpu.download_f32(h, 0, &mut rows)?;
            on_misses += started.elapsed();
            rows
        } else {
            Vec::new()
        };
        let mut slot_ids = gpu.scratch(slots)?;
        gpu.upload_f32(&bits, slot_ids.buffer_mut(), 0)?;
        let act = if gelu { ExpertAct::Gelu } else { ExpertAct::Swiglu };
        let mut put_misses = |outs: &mut GpuBuffer| -> Result<()> {
            if !any_missed {
                return Ok(());
            }
            let started = std::time::Instant::now();
            let results = self.moe_results(&h_cpu, n, gate, up, down, fused, act, &chosen, Some(&missed))?;
            for (i, _) in missed.iter().enumerate().filter(|(_, m)| **m) {
                gpu.upload_f32(&results[i * embd..(i + 1) * embd], outs, i * embd)?;
            }
            on_misses += started.elapsed();
            Ok(())
        };
        self.experts_from_ids(
            gpu,
            extra,
            cache.gate.as_ref().map(|b| &b.weights),
            &cache.up.weights,
            &cache.down.weights,
            cache.capacity,
            fused,
            h,
            slot_ids.buffer(),
            table.buffer(),
            o,
            n,
            gelu,
            &mut put_misses,
        )?;
        cache.spent[0] += numbers;
        cache.spent[1] += on_misses.as_secs_f64();
        cache.calls += 1;
        let started = std::time::Instant::now();
        // Each expert missed takes the slot used longest ago, of those this call did not use.
        if any_missed {
            let mut admitted: Vec<usize> = chosen.iter().zip(&missed).filter(|(_, m)| **m).map(|(e, _)| *e).collect();
            admitted.sort_unstable();
            admitted.dedup();
            for e in admitted {
                let Some(slot) =
                    (0..cache.capacity).filter(|&s| cache.used[s] < cache.clock).min_by_key(|&s| cache.used[s])
                else {
                    break;
                };
                cache.slot_of[cache.expert_at[slot] as usize] = NONE;
                cache.slot_of[e] = slot as u32;
                cache.expert_at[slot] = e as u32;
                cache.used[slot] = cache.clock;
                if let Some(bank) = cache.gate.as_mut() {
                    bank.admit(e, slot, &cache.copies)?;
                }
                cache.up.admit(e, slot, &cache.copies)?;
                cache.down.admit(e, slot, &cache.copies)?;
                let done = gpu.device().new_event()?;
                cache.copies.record(&done)?;
                cache.pending[slot] = Some(done);
            }
        }
        cache.spent[2] += started.elapsed().as_secs_f64();
        Ok(())
    }
}
