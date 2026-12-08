//! # Placement planning: which way to run a model on the machine at hand
//!
//! A model that does not fit on the GPU can run in several ways (`model::gpu` and `Model::forward` hold
//! them all, and each gives the CPU's bits in the exact mode). This module predicts how fast each is, on the
//! machine at hand and for this model, and picks one. It does no work itself: it is a pure function of three
//! descriptions, so that tests can give it machines and models that are not at hand.
//!
//! ```text
//!   Rates  (what the machine does: priors from facts, replaced by measurements)  -+
//!   Shape  (what the model needs: its matrices in use order, its experts, its cache) +-> choose -> Choice
//!   Workload (how many prompt and reply tokens a turn has)                          -+
//! ```
//!
//! | way | what runs where |
//! |---|---|
//! | [`Way::Cpu`] | everything on the CPU |
//! | [`Way::Gpu`] | everything on the GPU (the model and its cache fit) |
//! | [`Way::ExpertsOnCpu`] | the pass on the GPU; the experts of the blocks that do not fit on the CPU |
//! | [`Way::Streamed`] | the pass on the GPU; the matrices that do not fit copied in for prompts and computed by the CPU for single tokens |
//! | [`Way::ProductsOnly`] | the matrix products that fit on the GPU, everything else on the CPU |
//!
//! The predictions are sums of bytes over rates: a token reads each matrix it uses once, on the device that
//! holds it; a prompt does the same work for each of its tokens, and copies each streamed matrix once a pass.
//! The rates and the small costs beside them (a crossing between the devices, a block's launches) are
//! fitted to measurements on a reference machine, and scaled to the machine at hand by its facts (memory
//! bandwidth, multiprocessors and clock) until measured there.
//!
//! Nothing here changes a result: where a model runs decides only how fast it runs.

/// The exact mode's index in the per-mode rates.
pub const EXACT: usize = 0;
/// The fast mode's index.
pub const FAST: usize = 1;

/// What the machine does, as rates. Each starts as a prior ([`Rates::prior`]) and may be replaced by a
/// measurement ([`Rates::measured`] says which).
#[derive(Debug, Clone, PartialEq)]
pub struct Rates {
    /// Copying to the GPU from page-locked memory, bytes a second.
    pub link: f64,
    /// The CPU's products of one token, bytes of weights a second, per mode.
    pub cpu_one: [f64; 2],
    /// The CPU's products of a prompt, seconds a byte of weights and token, per mode (measured at 16 tokens).
    pub cpu_prompt: [f64; 2],
    /// The GPU's products of one token, bytes of weights a second, per mode.
    pub gpu_one: [f64; 2],
    /// The GPU's products of a prompt, seconds a byte of weights and token, per mode.
    pub gpu_prompt: [f64; 2],
    /// A block of the GPU pass for one token beside its products (norms, attention, launches), seconds.
    pub gpu_block: f64,
    /// A product the GPU pass hands to the CPU for one token (activations there, results back), seconds.
    pub cpu_hop: f64,
    /// A block whose experts the GPU pass hands to the CPU for one token (the rows there, the routing, the
    /// experts' jobs, the results back), seconds.
    pub expert_hop: f64,
    /// The CPU's products of a prompt's tokens with experts, which see a few tokens each, seconds a byte of
    /// weights and token, per mode: dearer than [`Rates::cpu_prompt`], most in the fast mode, whose kernel
    /// decodes each group of rows for those few tokens.
    pub cpu_prompt_experts: [f64; 2],
    /// The products-only way's work on the CPU beside the products for a token of a prompt (attention, norms,
    /// the fast mode's packing), seconds a block, per mode.
    pub cpu_block_prompt: [f64; 2],
    /// A block's work on the CPU beside its products for one token, where the CPU runs it (attention at a
    /// short context, norms, the residual), seconds.
    pub cpu_block: f64,
    /// A product of the products-only way for one token (activations to the GPU and back, the CPU's
    /// threads woken, in the fast mode their packing), seconds, per mode.
    pub gpu_hop: [f64; 2],
    /// Which of the rates were measured on the machine at hand, by name (`link`, `cpu_one`, `cpu_prompt`).
    pub measured: Vec<&'static str>,
}

/// The facts the priors are scaled by: what the driver reports about the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GpuFacts {
    /// Theoretical memory bandwidth, bytes a second.
    pub memory_bandwidth: Option<u64>,
    /// Multiprocessors.
    pub multiprocessors: Option<u32>,
    /// Their clock, kHz.
    pub clock_khz: Option<u32>,
}

// The reference machine the priors are fitted to: a GPU with 448 GB/s of memory bandwidth and 36 multiprocessors
// at 2.62 GHz on a PCIe gen 3 x8 link, and a desktop CPU with dual-channel DDR4 (26 GB/s read).
const REF_BANDWIDTH: f64 = 448e9;
const REF_COMPUTE: f64 = 36.0 * 2.62e9;

impl Rates {
    /// The rates of the reference machine, the GPU's scaled by `gpu`'s facts where it gives them (one-token
    /// products by memory bandwidth, prompts by multiprocessors times clock). The CPU's and the link's are the
    /// reference machine's until measured ([`Rates::measured`] is empty).
    ///
    /// DECISION: the values are fitted to measurements of streaming and of whole models on the GPU: one-token
    /// products at about 62% (exact) and 71% (fast) of the memory's theoretical bandwidth; prompts from a small
    /// dense model's prompt speed in each mode.
    pub fn prior(gpu: GpuFacts) -> Self {
        let bandwidth = gpu.memory_bandwidth.map_or(1.0, |b| b as f64 / REF_BANDWIDTH);
        let compute = match (gpu.multiprocessors, gpu.clock_khz) {
            (Some(sms), Some(khz)) => f64::from(sms) * f64::from(khz) * 1e3 / REF_COMPUTE,
            _ => 1.0,
        };
        Rates {
            link: 7.0e9,
            cpu_one: [27.0e9, 29.0e9],
            cpu_prompt: [1.85e-11, 6.2e-12],
            gpu_one: [0.62 * REF_BANDWIDTH * bandwidth, 0.71 * REF_BANDWIDTH * bandwidth],
            gpu_prompt: [3.3e-13 / compute, 7.9e-14 / compute],
            gpu_block: 25e-6,
            cpu_hop: 20e-6,
            expert_hop: 350e-6,
            // DECISION: 1.31 in both modes, from two mixtures' true crossings of the two paths (prompts of two
            // lengths forced down each path), at a few hundred tokens in the exact mode and roughly twice that in
            // the fast mode. With the CPU's rate measured at the first prompts (`Streaming::refine`) over the
            // streamed formats in their shares, the factor that puts each switch point on its crossing is 1.2 to
            // 1.45 depending on the model and mode, with geometric means of 1.32 (fast) and 1.31 (exact); one
            // factor then puts both models' switch points within about 10% of their crossings. A rate measured
            // on the largest matrix alone was rejected: no one factor fitted both models.
            cpu_prompt_experts: [1.85e-11 * 1.31, 6.2e-12 * 1.31],
            cpu_block_prompt: [70e-6, 120e-6],
            cpu_block: 330e-6,
            gpu_hop: [150e-6, 210e-6],
            measured: Vec::new(),
        }
    }
}

/// What the model needs, from its matrices and its cache.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Shape {
    /// The bytes of each matrix but the experts', in the order the model uses them; the output layer last.
    pub core: Vec<u64>,
    /// The bytes of each block's experts, all of them, for the blocks that have experts.
    pub experts: Vec<u64>,
    /// The share of a block's experts one token reads (used / all).
    pub expert_share: f64,
    /// Blocks.
    pub blocks: usize,
    /// The cache's bytes for the context it is planned for.
    pub cache: u64,
    /// The most tokens of a prompt the GPU pass takes at once (`session::gpu_prompt_batch`): a streamed model
    /// copies its streamed matrices once a pass.
    pub prompt_batch: usize,
}

impl Shape {
    /// All the matrices' bytes.
    pub fn weights(&self) -> u64 {
        self.core.iter().sum::<u64>() + self.experts.iter().sum::<u64>()
    }

    /// The bytes one token reads: every core matrix, and its share of the experts.
    fn active(&self) -> f64 {
        self.core.iter().sum::<u64>() as f64 + self.experts.iter().sum::<u64>() as f64 * self.expert_share
    }
}

/// A way to run a model (see the module header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// Everything on the CPU.
    Cpu,
    /// Everything on the GPU.
    Gpu,
    /// The pass on the GPU, the experts of the blocks that do not fit on the CPU.
    ExpertsOnCpu,
    /// The pass on the GPU, the matrices that do not fit streamed.
    Streamed,
    /// The products that fit on the GPU, the rest on the CPU.
    ProductsOnly,
}

/// How many prompt and reply tokens a turn has: the weights of prompt and generation speed in a turn's time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Workload {
    /// Prompt tokens a turn.
    pub prompt: f64,
    /// Generated tokens a turn.
    pub reply: f64,
}

impl Default for Workload {
    /// DECISION: a chat turn of 400 prompt tokens and 300 generated, until a session has its own figures.
    fn default() -> Self {
        Workload { prompt: 400.0, reply: 300.0 }
    }
}

/// A way, how many bytes of weights it puts on the GPU, and its predicted speeds.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    /// The way.
    pub way: Way,
    /// Bytes of weights on the GPU.
    pub resident: u64,
    /// Bytes streamed ([`Way::Streamed`]) or on the CPU (the other mixed ways).
    pub elsewhere: u64,
    /// Generation, tokens a second.
    pub generate: f64,
    /// Prompts, tokens a second.
    pub prompt: f64,
}

impl Prediction {
    /// The seconds of a turn of `work`.
    pub fn turn(&self, work: Workload) -> f64 {
        work.prompt / self.prompt + work.reply / self.generate
    }
}

/// The GPU room a mixed way may use for weights, and how it divides, as `session::place` divides it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Room {
    /// Bytes for weights, the cache, staging and working memory together.
    pub total: u64,
    /// Staging a streamed model needs (`Model::streaming_staging_bytes`).
    pub staging: u64,
    /// Bytes kept for small tensors (norms, biases).
    pub small: u64,
}

/// The prediction for `way` in `mode` ([`EXACT`] or [`FAST`]) for prompts of `prompt` tokens; `None` where the
/// way cannot run the model in `room` (it needs the cache on the GPU and the cache does not fit, it has no
/// experts, or the model does not fit at all for [`Way::Gpu`]).
pub fn predict(way: Way, shape: &Shape, rates: &Rates, room: Room, mode: usize, prompt: f64) -> Option<Prediction> {
    let weights = shape.weights();
    let blocks = shape.blocks as f64;
    let core: u64 = shape.core.iter().sum();
    let experts: u64 = shape.experts.iter().sum();
    // A prompt's products on each device, seconds a token.
    let gpu_prompt = |bytes: f64| bytes * rates.gpu_prompt[mode];
    let cpu_prompt = |bytes: f64| bytes * rates.cpu_prompt[mode];
    let prediction = |resident: u64, elsewhere: u64, token: f64, prompt_token: f64| Prediction {
        way,
        resident,
        elsewhere,
        generate: 1.0 / token,
        prompt: 1.0 / prompt_token,
    };
    match way {
        Way::Cpu => {
            let token = shape.active() / rates.cpu_one[mode] + blocks * rates.cpu_block;
            // A whole prompt is one batch for the CPU, about a fifth cheaper a token than 16 tokens (on a small
            // dense model, whole prompts run 15 to 30% faster than the 16-token rate predicts).
            Some(prediction(0, weights, token, 0.8 * cpu_prompt(shape.active())))
        }
        Way::Gpu => {
            (weights + shape.cache + room.small <= room.total).then_some(())?;
            let token = shape.active() / rates.gpu_one[mode] + blocks * rates.gpu_block;
            Some(prediction(weights, 0, token, gpu_prompt(shape.active())))
        }
        Way::ExpertsOnCpu => {
            if experts == 0 || core + shape.cache + room.small + room.staging > room.total {
                return None;
            }
            // Blocks' experts in order, a block's together, while they fit (`Model::place_on_gpu`), beside the
            // room for copying the others in (`room.staging`, `Model::expert_staging_bytes`).
            let mut left = room.total - core - shape.cache - room.small - room.staging;
            let (mut on_gpu, mut cpu_blocks) = (0u64, 0usize);
            for &group in &shape.experts {
                if group <= left {
                    left -= group;
                    on_gpu += group;
                } else {
                    cpu_blocks += 1;
                }
            }
            let on_cpu = experts - on_gpu;
            let share = shape.expert_share;
            let gpu_bytes = core as f64 + on_gpu as f64 * share;
            let token = gpu_bytes / rates.gpu_one[mode]
                + on_cpu as f64 * share / rates.cpu_one[mode]
                + cpu_blocks as f64 * rates.expert_hop
                + blocks * rates.gpu_block;
            // A prompt's experts kept on the CPU: computed there, or, where there is room to copy them in
            // (`model::gpu`'s `Streaming`, from the tokens where that is cheaper), copied once for the prompt.
            let on_cpu_prompt = on_cpu as f64 * share * rates.cpu_prompt_experts[mode];
            let copied = if room.staging > 0 { on_cpu as f64 / rates.link / prompt } else { f64::INFINITY };
            let prompt_token = gpu_prompt(gpu_bytes) + on_cpu_prompt.min(copied);
            Some(prediction(core + on_gpu, on_cpu, token, prompt_token))
        }
        Way::Streamed => {
            if experts > 0 {
                return None;
            }
            let room_for_weights = room.total.checked_sub(shape.cache + room.small + room.staging)?;
            // The output layer first, then the rest in use order (`Model::place_for_streaming`).
            let (output, rest) = shape.core.split_last()?;
            let mut resident = if *output <= room_for_weights { *output } else { 0 };
            let (mut streamed, mut count) = (if resident == 0 { *output } else { 0 }, usize::from(resident == 0));
            for &m in rest {
                if resident + m <= room_for_weights {
                    resident += m;
                } else {
                    streamed += m;
                    count += 1;
                }
            }
            if streamed == 0 {
                return None;
            }
            let token = resident as f64 / rates.gpu_one[mode]
                + streamed as f64 / rates.cpu_one[mode]
                + count as f64 * rates.cpu_hop
                + blocks * rates.gpu_block;
            // A prompt's pass copies every streamed matrix once while the GPU works: a pass takes the longer
            // of the two, and a prompt takes as many passes as its batches.
            let passes = (prompt / shape.prompt_batch.max(1) as f64).ceil().max(1.0);
            let compute = gpu_prompt(weights as f64) * prompt;
            let copies = passes * streamed as f64 / rates.link;
            let prompt_token = compute.max(copies) / prompt.max(1.0);
            Some(prediction(resident, streamed, token, prompt_token))
        }
        Way::ProductsOnly => {
            let limit = room.total.saturating_sub(room.small);
            let mut resident = 0u64;
            for &m in shape.core.iter().chain(&shape.experts) {
                if resident + m <= limit {
                    resident += m;
                }
            }
            if resident == 0 {
                return None;
            }
            let on_cpu = weights - resident;
            let products = shape.core.len() as f64;
            let token = resident as f64 / rates.gpu_one[mode]
                + on_cpu as f64 / rates.cpu_one[mode]
                + products * rates.gpu_hop[mode]
                + blocks * rates.cpu_block;
            // The CPU does everything but the resident products, for every token of a prompt.
            let prompt_token =
                gpu_prompt(resident as f64) + cpu_prompt(on_cpu as f64) + blocks * rates.cpu_block_prompt[mode];
            Some(prediction(resident, on_cpu, token, prompt_token))
        }
    }
}

/// The ways considered for a model, their predictions, and the one chosen.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    /// The way chosen.
    pub way: Way,
    /// Every way that can run the model in the room, with its prediction.
    pub predictions: Vec<Prediction>,
    /// The way the fixed placement rules would take (`session::place`), for the report.
    pub rule: Way,
    /// The rates the predictions were made with.
    pub rates: Rates,
}

/// DECISION: another way replaces the rules' choice only when it is predicted to take a turn in at most this
/// share of the time: the predictions are fits within about 10 to 20% of measured speeds, so a smaller
/// predicted gain is not one to act on, and the rules were found right on the reference machine.
pub const SWITCH_BELOW: f64 = 0.85;

/// Chooses how to run a model of `shape` with `rates` in `room`, in `mode`, for turns like `work`: the way the
/// rules take (`rule`, which the caller works out as `session::place` always has), unless another is predicted
/// to take a turn in [`SWITCH_BELOW`] of its time or less.
pub fn choose(rule: Way, shape: &Shape, rates: &Rates, room: Room, mode: usize, work: Workload) -> Choice {
    let predictions: Vec<Prediction> = [Way::Gpu, Way::ExpertsOnCpu, Way::Streamed, Way::ProductsOnly, Way::Cpu]
        .into_iter()
        .filter_map(|way| predict(way, shape, rates, room, mode, work.prompt))
        .collect();
    let time = |way: Way| predictions.iter().find(|p| p.way == way).map(|p| p.turn(work));
    let best = predictions.iter().min_by(|a, b| a.turn(work).total_cmp(&b.turn(work))).map_or(Way::Cpu, |p| p.way);
    let way = match (time(rule), time(best)) {
        (Some(r), Some(b)) if b > SWITCH_BELOW * r => rule,
        _ => best,
    };
    Choice { way, predictions, rule, rates: rates.clone() }
}

impl std::fmt::Display for Choice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        for p in &self.predictions {
            let mark = if p.way == self.way { "*" } else { " " };
            writeln!(
                f,
                "{mark} {:<14} {:>6.1} tokens/s generating, {:>7.1} tokens/s prompts ({:.1} GiB on the GPU, {:.1} elsewhere)",
                format!("{:?}", p.way),
                p.generate,
                p.prompt,
                gib(p.resident),
                gib(p.elsewhere)
            )?;
        }
        if self.way != self.rule {
            writeln!(f, "  (the rules would have taken {:?})", self.rule)?;
        }
        let r = &self.rates;
        let source = |name: &str| if r.measured.contains(&name) { "measured" } else { "prior" };
        writeln!(
            f,
            "  rates: link {:.1} GB/s ({}); CPU {:.1} / {:.1} GB/s a token ({}); GPU {:.0} / {:.0} GB/s a token (prior; exact / fast)",
            r.link / 1e9,
            source("link"),
            r.cpu_one[EXACT] / 1e9,
            r.cpu_one[FAST] / 1e9,
            source("cpu_one"),
            r.gpu_one[EXACT] / 1e9,
            r.gpu_one[FAST] / 1e9,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(matrices: usize, each: u64, output: u64, cache: u64) -> Shape {
        let mut core = vec![each; matrices];
        core.push(output);
        Shape { core, experts: Vec::new(), expert_share: 0.0, blocks: matrices / 7, cache, prompt_batch: 1024 }
    }

    /// A model that fits takes the GPU; one that does not fit streams at the reference rates; on a GPU with no room
    /// for its cache it takes the products-only way or the CPU, whichever is predicted faster.
    #[test]
    fn the_ways_follow_the_room() {
        let rates = Rates::prior(GpuFacts::default());
        let shape = dense(224, 10 << 20, 80 << 20, 400 << 20);
        let work = Workload::default();
        let big = Room { total: 16 << 30, staging: 200 << 20, small: 64 << 20 };
        assert_eq!(choose(Way::Gpu, &shape, &rates, big, EXACT, work).way, Way::Gpu);
        let tight = Room { total: 1 << 30, ..big };
        assert_eq!(choose(Way::Streamed, &shape, &rates, tight, EXACT, work).way, Way::Streamed);
        // No room for the cache: streaming cannot run; products-only and the CPU can.
        let tiny = Room { total: 300 << 20, ..big };
        let choice = choose(Way::ProductsOnly, &shape, &rates, tiny, EXACT, work);
        assert!(choice.predictions.iter().all(|p| p.way != Way::Streamed));
        assert!(matches!(choice.way, Way::ProductsOnly | Way::Cpu));
    }

    /// When a few percent of a model fit on the GPU, the products-only way's crossings cost more than the GPU
    /// saves, and the CPU is chosen.
    #[test]
    fn a_sliver_on_the_gpu_is_not_worth_its_crossings() {
        let rates = Rates::prior(GpuFacts::default());
        let shape = dense(224, 10 << 20, 80 << 20, 400 << 20);
        let room = Room { total: 120 << 20, staging: 200 << 20, small: 64 << 20 };
        let choice = choose(Way::ProductsOnly, &shape, &rates, room, EXACT, Workload::default());
        assert_eq!(choice.way, Way::Cpu, "{choice}");
    }

    /// In the fast mode a streamed prompt on the reference link (PCIe gen 3 x8) is held by the copies, so a link
    /// as fast as RAM makes it several times faster; in the exact mode it is held by the GPU's arithmetic either
    /// way (a small dense model with a quarter of it resident reads prompts as fast as with all of it there).
    #[test]
    fn a_faster_link_makes_streamed_prompts_faster() {
        let shape = dense(224, 10 << 20, 80 << 20, 400 << 20);
        let room = Room { total: 1 << 30, staging: 200 << 20, small: 64 << 20 };
        let slow = Rates::prior(GpuFacts::default());
        let fast = Rates { link: 50e9, ..slow.clone() };
        let p = |r: &Rates, mode| predict(Way::Streamed, &shape, r, room, mode, 400.0).unwrap().prompt;
        assert!(p(&fast, FAST) > 2.0 * p(&slow, FAST));
        assert!((p(&fast, EXACT) - p(&slow, EXACT)).abs() < 0.01 * p(&slow, EXACT));
    }
}
