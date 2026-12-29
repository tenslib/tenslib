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
//!             a miss used more of late than the store's least used expert takes its slot (copied on a second stream)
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
//! - Mixtures whose products read a gate's scale per expert by its number: the kernels would read them by slot. Such a
//!   block gets no store. (Up scales, Inkling-2's, are kept by slot; gpt-oss's biases are read by the expert's own number,
//!   the down bias in the sum, so the CPU's rows come without it.)
//! - A list of experts to start from (the store starts with the first C experts of each block).

use std::sync::{Arc, Mutex};

use super::GpuExperts;
use super::streaming::Part;
use crate::Result;
use crate::kernels::gpu::{Gpu, GpuBuffer, GpuWeights};
use crate::kernels::{self};
use crate::model::Linear;
use crate::model::Model;

/// No slot.
const NONE: u32 = u32::MAX;

/// After how many calls a use of an expert counts half ([`Uses`]).
///
/// DECISION: which experts a store takes in decides what crosses the link, and that bounds a token where the store is
/// small. Taking in every miss for the expert used longest ago, a Nemotron 3.5 Lightning store of a fifth of the experts
/// copied 391 MB a token: 57 ms at the link's 6.9 GB/s, the whole of the token's 57 ms. Taking in a miss only where it was
/// used more of late than the least used expert held copies a third to an eighth of that for about the same misses.
/// Tokens a second for replies of 150 tokens (RTX 5060 Ti, fast mode; GiB for the model): the old rule, whole blocks
/// without stores, and this one with uses halved every 32, 48, 64 and 96 calls:
///
/// ```text
///   LFM2.5-8B-A1B Q4_K_M, 2.5            41   69    96  105  108  107
///   GLM-4.7-Flash Q4_K_M, 7              21   30    38   40   41   42
///   gemma-4-26B-A4B Q4_0, 6              50   34    62   62   61   61
///   Nemotron 3.5 Lightning UD-Q4_K_M, 8  17   26    36   38   38   39
///   NemoChonk Nano UD-IQ2_XXS, 6         32   21    29   35   35   35
/// ```
///
/// Where the stores hold more (gemma-4-26B with 10 GiB, NemoChonk with 15.5) nothing changes between them.
const HALVED_AFTER: f64 = 48.0;

/// How much each expert of a block was used of late: a use counts 1, and half as much [`HALVED_AFTER`] calls later.
struct Uses {
    /// Each expert's sum of its uses, as it stood at its last one, and that call's number.
    of: Vec<(f64, u64)>,
}

impl Uses {
    fn new(n_expert: usize) -> Self {
        Uses { of: vec![(0.0, 0); n_expert] }
    }

    /// The sum for expert `e` at call `now`.
    fn at(&self, e: usize, now: u64) -> f64 {
        let (sum, last) = self.of[e];
        sum * 0.5f64.powf((now - last) as f64 / HALVED_AFTER)
    }

    /// Counts a use of expert `e` in call `now`, once a call.
    fn count(&mut self, e: usize, now: u64) {
        if self.of[e].1 != now {
            self.of[e] = (self.at(e, now) + 1.0, now);
        }
    }

    /// The least used of the experts `held` (each slot's) that call `now` did not use: its slot and its sum.
    fn least(&self, held: &[u32], now: u64) -> Option<(usize, f64)> {
        let idle = held.iter().enumerate().filter(|&(_, &e)| self.of[e as usize].1 != now);
        idle.map(|(slot, &e)| (slot, self.at(e as usize, now))).min_by(|a, b| a.1.total_cmp(&b.1))
    }
}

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
    /// Each slot's up scale, where the experts have one (Inkling-2's), and every expert's to take them from.
    up_scales: Option<(crate::kernels::gpu::GpuVec, Vec<f32>)>,
    capacity: usize,
    /// Each expert's slot, or [`NONE`].
    slot_of: Vec<u32>,
    /// Each slot's expert.
    expert_at: Vec<u32>,
    /// How much each expert was used of late, whether the store holds it or not.
    uses: Uses,
    /// The calls so far, this one included.
    clock: u64,
    /// The copy still under way into a slot: a kernel reading the slot waits for it.
    pending: Vec<Option<crate::kernels::cuda::Event>>,
    copies: Arc<crate::kernels::cuda::Stream>,
    hits: u64,
    misses: u64,
    /// The experts copied in after a miss.
    taken_in: u64,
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
            "a store of {} experts served {} of {} expert calls from the GPU and took in {}; a call: {:.0} us for the \
             experts' numbers, {:.0} us for the misses, {:.0} us queueing copies ({} calls)",
            self.capacity,
            self.hits,
            self.hits + self.misses,
            self.taken_in,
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
        let up_linear = up;
        let (Some(up), Some(down)) =
            (Bank::new(gpu, up, up_rows, capacity)?, Bank::new(gpu, down, down_rows, capacity)?)
        else {
            return Ok(None);
        };
        let up_scales = match &up_linear.scale {
            Some(all) => match gpu.upload_vector(&all[..capacity])? {
                Some(slots) => Some((slots, all.to_vec())),
                None => return Ok(None),
            },
            None => None,
        };
        let mut slot_of = vec![NONE; n_expert];
        for (e, slot) in slot_of.iter_mut().take(capacity).enumerate() {
            *slot = e as u32;
        }
        Ok(Some(ExpertCache {
            gate,
            up,
            down,
            up_scales,
            capacity,
            slot_of,
            expert_at: (0..capacity as u32).collect(),
            uses: Uses::new(n_expert),
            clock: 0,
            pending: (0..capacity).map(|_| None).collect(),
            copies: Arc::clone(copies),
            hits: 0,
            misses: 0,
            taken_in: 0,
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

    /// The up scale of each slot's expert, where the experts have one.
    pub(super) fn up_scales(&self) -> Option<&crate::kernels::gpu::GpuVec> {
        self.up_scales.as_ref().map(|(slots, _)| slots)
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
        let (embd, k) = (c.expert_embd(), c.n_expert_used);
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
            cache.uses.count(e, cache.clock);
            match cache.slot_of[e] {
                NONE => {
                    missed[i] = true;
                    bits[i] = f32::from_bits(0);
                    cache.misses += 1;
                }
                slot => {
                    bits[i] = f32::from_bits(slot);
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
        let act = self.expert_act(gelu);
        let mut put_misses = |outs: &mut GpuBuffer| -> Result<()> {
            if !any_missed {
                return Ok(());
            }
            let started = std::time::Instant::now();
            let results = self.moe_results(&h_cpu, n, gate, up, down, fused, act, &chosen, Some(&missed), false)?;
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
            cache.up_scales(),
            fused,
            h,
            slot_ids.buffer(),
            ids.buffer(),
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
        // An expert missed takes the slot of the least used one, of those this call did not use, where it was used more.
        if any_missed {
            let mut admitted: Vec<usize> = chosen.iter().zip(&missed).filter(|(_, m)| **m).map(|(e, _)| *e).collect();
            admitted.sort_unstable();
            admitted.dedup();
            for e in admitted {
                let Some((slot, least)) = cache.uses.least(&cache.expert_at, cache.clock) else { break };
                if cache.uses.at(e, cache.clock) <= least {
                    continue;
                }
                cache.slot_of[cache.expert_at[slot] as usize] = NONE;
                cache.slot_of[e] = slot as u32;
                cache.expert_at[slot] = e as u32;
                cache.taken_in += 1;
                if let Some(bank) = cache.gate.as_mut() {
                    bank.admit(e, slot, &cache.copies)?;
                }
                cache.up.admit(e, slot, &cache.copies)?;
                // In order with the kernels: those queued already read the slot as it was.
                if let Some((slots, all)) = cache.up_scales.as_mut() {
                    gpu.upload_f32(&all[e..=e], &mut slots.buffer, slot)?;
                }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A use counts half after [`HALVED_AFTER`] calls and once a call, and the least used expert is found among those the
    /// call did not use.
    #[test]
    fn uses_fade_and_the_least_used_idle_expert_goes() {
        let mut uses = Uses::new(4);
        uses.count(0, 1);
        uses.count(0, 1);
        assert_eq!(uses.at(0, 1), 1.0);
        let later = 1 + HALVED_AFTER as u64;
        assert_eq!(uses.at(0, later), 0.5);
        uses.count(0, later);
        assert_eq!(uses.at(0, later), 1.5);
        uses.count(2, later - 1);
        // Slots hold experts 0, 2 and 3: 0 is in use, 3 was never used.
        assert_eq!(uses.least(&[0, 2, 3], later), Some((2, 0.0)));
        assert_eq!(uses.least(&[0, 2], later).map(|(slot, _)| slot), Some(1));
        assert_eq!(uses.least(&[0], later), None);
    }
}
