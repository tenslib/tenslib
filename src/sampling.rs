//! # Sampling: choosing the next token
//!
//! After each step the model gives a *logit* (an unnormalised log-probability) for every token in the
//! vocabulary. The sampler turns those into one chosen token. It runs a chain of filters that narrow and
//! reshape the candidates, then draws one at random in proportion to its probability.
//!
//! ```text
//!   logits -> penalties -> top_k -> top_p -> min_p -> xtc -> temperature -> draw (seeded)
//!             (the default order; a GGUF file's general.sampling.sequence can change it)
//! ```
//!
//! Where the settings come from:
//!
//! - A GGUF file's `general.sampling.*` keys are read over the defaults of [`SamplerParams`]
//!   ([`SamplerParams::apply_gguf_defaults`]).
//! - A Hugging Face directory's settings are applied as transformers applies them, in another order and
//!   with other defaults ([`SamplerParams::apply_generation_config`]).
//! - The samplers with no GGUF key (typical, top-n-sigma, dynamic temperature, mirostat, adaptive-p) run as
//!   described below.
//!
//! ## What each filter does
//!
//! | sampler | effect | off when |
//! |---|---|---|
//! | `penalties` | for each token among the last `penalty_last_n` accepted: a logit <= 0 is multiplied by `penalty_repeat`, a positive one divided; then `count * frequency + presence` is subtracted | `penalty_last_n` is 0, or repeat is 1 and frequency and presence are 0 |
//! | `top_n_sigma` | drop tokens whose logit is more than n standard deviations below the highest | n <= 0 |
//! | `top_k` | keep the k highest logits, sorted highest first (also when k is at least the list's length) | k <= 0 |
//! | `typ_p` | keep the tokens whose surprise is closest to the average surprise (the entropy), until their probabilities reach p | p >= 1 |
//! | `top_p` | softmax in the list's current order (token-id order unless an earlier step sorted it), then keep the shortest prefix, highest logit first, whose cumulative probability reaches p | p >= 1 |
//! | `min_p` | keep tokens whose logit is at least `max_logit + ln(p)` | p <= 0 |
//! | `xtc` | with chance `xtc_probability`, drop every token at or above `xtc_threshold` probability except the least likely of them | probability <= 0, threshold > 0.5, or fewer than 2 such tokens |
//! | `temperature` | divide logits by t; t <= 0 keeps only the highest. With a dynamic range, t moves between `temp - range` and `temp + range` with the entropy of the candidates | |
//!
//! ## Pickers
//!
//! After the filters, one token is drawn from the softmax of what is left. Two alternatives replace
//! that plain draw:
//!
//! - **Mirostat** (`mirostat` 1 or 2) ignores the filter list. It applies the temperature, then cuts
//!   the candidates so that the surprise of the drawn token stays near a target `tau`, adjusting its
//!   running estimate `mu` by `eta` times the error after every draw.
//! - **adaptive-p** (when `adaptive_p` is in the list and its target is 0 or more) reshapes the
//!   probabilities towards a target probability for the drawn token, and adapts to what was drawn
//!   before.
//!
//! ## Not implemented
//!
//! - `dry`: how its sequence-breaker strings become token sequences has not been worked out here, so it
//!   cannot run yet. tenslib does not expose its parameters; at its default (multiplier 0) it does
//!   nothing, so it is accepted in a list as a no-op.
//! - `infill`: not worked out here. Refused.
//! - Logit biases, which would apply before the list. tenslib has no setting for them.
//!
//! ## Randomness
//!
//! DECISION: draws use a small seeded generator (SplitMix64) defined here. The same seed always gives the
//! same text with tenslib. C++'s `std::mt19937` with `std::discrete_distribution` was the alternative, but
//! it repeats its draws only with the same C++ standard library, since the C++ standard leaves how
//! `std::discrete_distribution` draws to each library. Greedy
//! decoding (temperature 0) is fully deterministic and is what the conformance checks use.
//!
//! DECISION: the same seed gives the same text on every machine too. The exponentials, logarithms and powers of
//! every sampler are tensmath's (`kernels::math`), defined from IEEE operations, and not the platform's C library's,
//! whose last bits differ between systems: with them, two machines given the same logits and seed could choose
//! different tokens where a draw fell within a last bit of a boundary. (Checked on x86-64 Linux and Apple silicon:
//! 200 sampled tokens of three models with two seeds, the same text.) They are computed many values at a time, which
//! costs no more than the platform's functions did (`softmax`'s note).

// UPSTREAM llama.cpp f6d944f6d5d3 common/common.cpp common_init_sampler_from_model: the general.sampling.* keys.
// UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_init: the chain and the pickers.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp: each sampler, cited at its function here.

use serde_json::Value;

use crate::canonical::{Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::kernels::math;
use crate::model::Logits;

/// One sampler in the chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplerKind {
    /// Repetition, frequency and presence penalties.
    Penalties,
    /// Keep the k most likely.
    TopK,
    /// Nucleus sampling.
    TopP,
    /// Drop tokens much less likely than the best.
    MinP,
    /// "Exclude top choices".
    Xtc,
    /// Temperature scaling, fixed or dynamic.
    Temperature,
    /// Drop tokens far below the highest logit, measured in standard deviations.
    TopNSigma,
    /// Locally typical sampling.
    Typical,
    /// Not a filter: marks that the adaptive-p picker replaces the plain draw.
    AdaptiveP,
    /// A sampler tenslib accepts in a list but cannot run, which does nothing at its default
    /// settings (see "Not implemented" in the module header).
    NoOp(&'static str),
}

impl SamplerKind {
    /// Parses a sampler name: lower-cased; `_` names also match in kebab case and
    /// with the `_` removed; `nucleus`, `temp` and `typ` are aliases.
    ///
    /// Returns `Ok(None)` for an unknown name (which a sequence key skips with a warning).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for `infill`.
    pub fn parse(name: &str) -> Result<Option<SamplerKind>> {
        let lower = name.trim().to_lowercase();
        let canonical = [
            "dry",
            "top_k",
            "top_p",
            "top_n_sigma",
            "typ_p",
            "min_p",
            "temperature",
            "xtc",
            "infill",
            "penalties",
            "adaptive_p",
        ]
        .into_iter()
        .find(|c| *c == lower || c.replace('_', "-") == lower || c.replace('_', "") == lower)
        .or(match lower.as_str() {
            "nucleus" => Some("top_p"),
            "temp" => Some("temperature"),
            "typ" => Some("typ_p"),
            _ => None,
        });
        Ok(match canonical {
            None => None,
            Some("penalties") => Some(SamplerKind::Penalties),
            Some("top_k") => Some(SamplerKind::TopK),
            Some("top_p") => Some(SamplerKind::TopP),
            Some("min_p") => Some(SamplerKind::MinP),
            Some("xtc") => Some(SamplerKind::Xtc),
            Some("temperature") => Some(SamplerKind::Temperature),
            Some("top_n_sigma") => Some(SamplerKind::TopNSigma),
            Some("typ_p") => Some(SamplerKind::Typical),
            Some("adaptive_p") => Some(SamplerKind::AdaptiveP),
            Some("dry") => Some(SamplerKind::NoOp("dry")),
            Some(other) => {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: format!("the {other:?} sampler is not supported"),
                });
            }
        })
    }
}

/// Sampling settings. [`Default`] gives the defaults: those used when the file has no key for a
/// setting and the user sets nothing.
// UPSTREAM llama.cpp f6d944f6d5d3 common/common.h common_params_sampling
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerParams {
    /// The chain, in order.
    pub sequence: Vec<SamplerKind>,
    /// `top_k`, default 40.
    pub top_k: i32,
    /// `top_p`, default 0.95.
    pub top_p: f32,
    /// `min_p`, default 0.05.
    pub min_p: f32,
    /// `xtc_probability`, default 0.
    pub xtc_probability: f32,
    /// `xtc_threshold`, default 0.1.
    pub xtc_threshold: f32,
    /// `temp`, default 0.8.
    pub temperature: f32,
    /// `penalty_last_n`, default 64.
    pub penalty_last_n: i32,
    /// `penalty_repeat`, default 1.0 (off).
    pub penalty_repeat: f32,
    /// Frequency penalty, default 0. GGUF has no key for it.
    pub penalty_frequency: f32,
    /// Presence penalty, default 0. GGUF has no key for it.
    pub penalty_presence: f32,
    /// `mirostat`: 0 (off, the default), 1 or 2.
    pub mirostat: i32,
    /// `mirostat_tau`, the target surprise in bits, default 5.0.
    pub mirostat_tau: f32,
    /// `mirostat_eta`, the learning rate, default 0.1.
    pub mirostat_eta: f32,
    /// `top_n_sigma`, default -1 (off). GGUF has no key for it, nor for the settings below.
    pub top_n_sigma: f32,
    /// `typ_p`, default 1.0 (off).
    pub typ_p: f32,
    /// `dynatemp_range`, default 0 (plain temperature).
    pub dynatemp_range: f32,
    /// `dynatemp_exponent`, default 1.
    pub dynatemp_exponent: f32,
    /// `adaptive_target`, default -1 (adaptive-p draws as the plain draw does).
    pub adaptive_target: f32,
    /// `adaptive_decay`, default 0.9.
    pub adaptive_decay: f32,
    /// Seed for the random draw. The same seed (with the same model, prompt and settings) gives the same reply
    /// every time; the default is a new seed each time a default is made ([`fresh_seed`]), so that replies vary from
    /// run to run. Set one for a reply that repeats.
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        use SamplerKind::*;
        SamplerParams {
            // "penalties; dry; top_n_sigma; top_k; typ_p; top_p; min_p; xtc; temperature"
            sequence: vec![Penalties, NoOp("dry"), TopNSigma, TopK, Typical, TopP, MinP, Xtc, Temperature],
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            temperature: 0.8,
            penalty_last_n: 64,
            penalty_repeat: 1.0,
            penalty_frequency: 0.0,
            penalty_presence: 0.0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            top_n_sigma: -1.0,
            typ_p: 1.0,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            seed: fresh_seed(),
        }
    }
}

/// A new seed: the clock's nanoseconds mixed with a count of the seeds made so far, so that two made in the same
/// instant differ.
///
/// DECISION: a default seed that differs each time (tensserve draws one for a request without a seed, and tensrun
/// one for each run without --seed). A fixed default such as 0 was rejected: a program
/// that left the seed alone would get the same "random" reply every time. A fixed seed is the caller's choice.
pub fn fresh_seed() -> u64 {
    static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let count = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SplitMix64's mixing step, so that nearby inputs give unrelated seeds.
    let mut z = nanos ^ count.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Which parameters the user set explicitly; those win over the file's `general.sampling.*` keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UserSet {
    /// The caller set top_k.
    pub top_k: bool,
    /// The caller set top_p.
    pub top_p: bool,
    /// The caller set min_p.
    pub min_p: bool,
    /// The caller set a temperature.
    pub temperature: bool,
    /// The caller set the repeat penalty.
    pub penalty_repeat: bool,
    /// The caller set the penalty window.
    pub penalty_last_n: bool,
    /// The caller set mirostat.
    pub mirostat: bool,
    /// The caller set mirostat_tau.
    pub mirostat_tau: bool,
    /// The caller set mirostat_eta.
    pub mirostat_eta: bool,
}

impl SamplerParams {
    /// Applies a GGUF file's `general.sampling.*` keys as defaults, for each parameter the user did not
    /// set.
    ///
    /// Each key's value is written out as text and parsed as a number (as `strtol` or
    /// `strtof` would), and a value that does not parse is ignored. Array keys are never read. The sequence
    /// key, split on ';', replaces the whole chain; unknown names are skipped with a warning.
    ///
    /// Returns warnings for the user.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if the sequence names a sampler tenslib refuses, or mirostat is not 0, 1
    /// or 2.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/common.cpp common_init_sampler_from_model
    pub fn apply_gguf_defaults(&mut self, metadata: &Metadata, user: UserSet) -> Result<Vec<String>> {
        let mut warnings = Vec::new();
        // gguf_kv_to_str then strtol/strtof: a scalar's text form parsed as a number.
        let text = |key: &str| match metadata.get(key) {
            Some(TypedValue::Array(_)) | None => None,
            Some(TypedValue::String(s)) => Some(s.trim().to_string()),
            Some(other) => Some(other.to_string()),
        };
        let float = |key: &str| text(key).and_then(|t| t.parse::<f32>().ok());
        let int = |key: &str| text(key).and_then(|t| t.parse::<f64>().ok()).map(|f| f as i32);

        if !user.top_k
            && let Some(v) = int("general.sampling.top_k")
        {
            self.top_k = v;
        }
        if !user.top_p
            && let Some(v) = float("general.sampling.top_p")
        {
            self.top_p = v;
        }
        if !user.min_p
            && let Some(v) = float("general.sampling.min_p")
        {
            self.min_p = v;
        }
        if !user.temperature
            && let Some(v) = float("general.sampling.temp")
        {
            self.temperature = v;
        }
        if !user.penalty_last_n
            && let Some(v) = int("general.sampling.penalty_last_n")
        {
            self.penalty_last_n = v;
        }
        if !user.penalty_repeat
            && let Some(v) = float("general.sampling.penalty_repeat")
        {
            self.penalty_repeat = v;
        }
        if let Some(v) = float("general.sampling.xtc_probability") {
            self.xtc_probability = v;
        }
        if let Some(v) = float("general.sampling.xtc_threshold") {
            self.xtc_threshold = v;
        }
        if !user.mirostat
            && let Some(v) = int("general.sampling.mirostat")
        {
            self.mirostat = v;
        }
        if !user.mirostat_tau
            && let Some(v) = float("general.sampling.mirostat_tau")
        {
            self.mirostat_tau = v;
        }
        if !user.mirostat_eta
            && let Some(v) = float("general.sampling.mirostat_eta")
        {
            self.mirostat_eta = v;
        }
        if let Some(sequence) = text("general.sampling.sequence") {
            let mut chain = Vec::new();
            for name in sequence.split(';').filter(|n| !n.trim().is_empty()) {
                match SamplerKind::parse(name)? {
                    Some(kind) => chain.push(kind),
                    None => warnings.push(format!("general.sampling.sequence: unknown sampler {name:?} skipped")),
                }
            }
            self.sequence = chain;
        }
        self.validate()?;
        Ok(warnings)
    }

    /// Applies a Hugging Face directory's generation settings, as transformers would use them, for
    /// each parameter the user did not set.
    ///
    /// `generation` is generation_config.json, or config.json when the directory has no
    /// generation_config.json.
    ///
    /// transformers' defaults for the fields read: temperature 1.0, top_k 50, top_p 1.0, no min_p,
    /// typical_p 1.0, repetition_penalty 1.0 and do_sample false. Without do_sample generation is greedy,
    /// whatever temperature, top_k or top_p say. transformers applies the repetition penalty to every
    /// token of the whole input, the prompt included, with no window, and runs its sampling steps in
    /// the order temperature, top_k, top_p, min_p, typical. So the chain becomes penalties,
    /// temperature, top_k, top_p, min_p, typ_p, and the penalty window the whole context.
    ///
    /// DECISION: a sampling option given by the user (temperature, top-k, top-p, min-p or mirostat)
    /// turns sampling on even when the directory says do_sample false. Somebody who sets a temperature of 0.7
    /// wants sampling; transformers would ask for `do_sample=True` as well, which has no use here.
    ///
    /// Returns notes for the user.
    // UPSTREAM transformers v5.22.2 generation/configuration_utils.py GenerationConfig._get_default_generation_params
    // UPSTREAM transformers v5.22.2 generation/utils.py GenerationMixin._get_logits_processor: the order
    pub fn apply_generation_config(
        &mut self,
        generation: &serde_json::Map<String, Value>,
        user: UserSet,
    ) -> Vec<String> {
        let mut notes = Vec::new();
        let float = |key: &str, default: f32| generation.get(key).and_then(Value::as_f64).map_or(default, |v| v as f32);
        if !user.temperature {
            self.temperature = float("temperature", 1.0);
        }
        if !user.top_k {
            // A top_k that is not a whole number is not a transformers value; the default stands in.
            self.top_k =
                generation.get("top_k").and_then(Value::as_i64).and_then(|v| i32::try_from(v).ok()).unwrap_or(50);
        }
        if !user.top_p {
            self.top_p = float("top_p", 1.0);
        }
        if !user.min_p {
            // null means "no min_p warper"; 0 switches tenslib's off.
            self.min_p = float("min_p", 0.0);
        }
        self.typ_p = float("typical_p", 1.0);
        if !user.penalty_repeat {
            self.penalty_repeat = float("repetition_penalty", 1.0);
        }
        if !user.penalty_last_n {
            // "the whole input, prompt included, with no window".
            self.penalty_last_n = i32::MAX;
        }
        self.sequence = vec![
            SamplerKind::Penalties,
            SamplerKind::Temperature,
            SamplerKind::TopK,
            SamplerKind::TopP,
            SamplerKind::MinP,
            SamplerKind::Typical,
        ];
        let do_sample = generation.get("do_sample").and_then(Value::as_bool).unwrap_or(false);
        let user_samples = user.temperature || user.top_k || user.top_p || user.min_p || user.mirostat;
        if !do_sample && !user_samples {
            // Temperature 0 is tenslib's greedy pick.
            self.temperature = 0.0;
            notes.push(
                "the model's generation settings have do_sample false, so replies are greedy (always the most \
                 likely token); set a temperature to sample"
                    .to_string(),
            );
        }
        notes
    }

    /// Checks settings that have no meaning.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] if mirostat is not 0, 1 or 2, or a float setting is
    /// not a finite number.
    pub fn validate(&self) -> Result<()> {
        if !(0..=2).contains(&self.mirostat) {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("mirostat {} does not exist; use 0 (off), 1 or 2", self.mirostat),
            });
        }
        // A setting that is not a number, or is infinite, means nothing to any sampler.
        let floats = [
            ("top_p", self.top_p),
            ("min_p", self.min_p),
            ("xtc_probability", self.xtc_probability),
            ("xtc_threshold", self.xtc_threshold),
            ("temperature", self.temperature),
            ("penalty_repeat", self.penalty_repeat),
            ("penalty_frequency", self.penalty_frequency),
            ("penalty_presence", self.penalty_presence),
            ("mirostat_tau", self.mirostat_tau),
            ("mirostat_eta", self.mirostat_eta),
            ("top_n_sigma", self.top_n_sigma),
            ("typ_p", self.typ_p),
            ("dynatemp_range", self.dynatemp_range),
            ("dynatemp_exponent", self.dynatemp_exponent),
            ("adaptive_target", self.adaptive_target),
            ("adaptive_decay", self.adaptive_decay),
        ];
        if let Some((name, value)) = floats.iter().find(|(_, value)| !value.is_finite()) {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("the sampling setting {name} is {value}, not a finite number"),
            });
        }
        Ok(())
    }
}

/// Whether `logit` belongs among the `k` best that `best` holds so far: there are fewer than k, or it is
/// above the last (`f32::total_cmp`).
fn beats_candidates(best: &[Candidate], logit: f32, k: usize) -> bool {
    best.len() < k || logit.total_cmp(&best[k - 1].logit) == std::cmp::Ordering::Greater
}

/// The largest k `top_k_scan` keeps its sorted list for. Each insertion into that list moves up to k candidates, so
/// with k near the vocabulary's size (a request may ask for it) a draw would take seconds; above this,
/// [`top_k_select`] finds the same candidates in time linear in the vocabulary.
const SCAN_K: usize = 256;

/// The `k` best tokens that are not penalised, highest first and lower ids first among equal logits (`total_cmp`):
/// the list `top_k_scan` builds, by selection over the whole vocabulary.
fn top_k_select(logits: &[f32], penalised: &[Candidate], k: usize) -> Vec<Candidate> {
    let order = |a: &Candidate, b: &Candidate| b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id));
    let mut all: Vec<Candidate> = logits
        .iter()
        .enumerate()
        .map(|(id, &logit)| Candidate { id: id as u32, logit })
        .filter(|c| penalised.binary_search_by_key(&c.id, |p| p.id).is_err())
        .collect();
    if all.len() > k {
        all.select_nth_unstable_by(k - 1, order);
        all.truncate(k);
    }
    all.sort_unstable_by(order);
    all
}

/// Puts `c` into `best`, which is sorted highest first and keeps at most `k`: after the candidates it
/// equals.
fn add_candidate(best: &mut Vec<Candidate>, c: Candidate, k: usize) {
    let at = best.partition_point(|b| b.logit.total_cmp(&c.logit) != std::cmp::Ordering::Less);
    best.insert(at, c);
    best.truncate(k);
}

/// The end of `top_k_scan`: the `k` best of `best` (the k best tokens that are not penalised, highest
/// first, lower ids first among equals) and the penalised tokens with their new logits, in id order.
fn with_penalised(mut best: Vec<Candidate>, penalised: &[Candidate], k: usize) -> Vec<Candidate> {
    for &c in penalised {
        if beats_candidates(&best, c.logit, k) {
            add_candidate(&mut best, c, k);
        }
    }
    // Equal logits in id order, whichever pass found them.
    best.sort_by(|a, b| b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id)));
    best
}

/// A candidate token and its current logit.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate {
    id: u32,
    logit: f32,
}

/// The sampler: parameters, the recent-token history the penalties need, the state the adaptive
/// pickers carry from one draw to the next, and the random generator.
#[derive(Debug, Clone)]
pub struct Sampler {
    params: SamplerParams,
    /// Accepted tokens, most recent last, at most `penalty_last_n` of them.
    history: Vec<u32>,
    /// Mirostat's running estimate of the surprise to allow, in bits. Starts at `2 * tau`.
    mirostat_mu: f32,
    adaptive: AdaptiveState,
    rng: SplitMix64,
}

/// What the adaptive-p picker remembers.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_adaptive_p_apply, llama_sampler_adaptive_p_accept
#[derive(Debug, Clone, Copy)]
struct AdaptiveState {
    /// Decayed sum of the original probabilities of the tokens drawn so far.
    weighted_sum: f32,
    /// Decayed count of those tokens.
    total_weight: f32,
    /// The token just drawn and its original probability, until it is accepted.
    pending: Option<(u32, f32)>,
}

impl AdaptiveState {
    /// The starting state: as if the target had been hit at every earlier draw.
    fn new(params: &SamplerParams) -> Self {
        let (target, decay) = (params.adaptive_target, params.adaptive_decay);
        AdaptiveState { weighted_sum: target / (1.0 - decay), total_weight: 1.0 / (1.0 - decay), pending: None }
    }
}

impl Sampler {
    /// A sampler with these settings.
    pub fn new(params: SamplerParams) -> Self {
        let rng = SplitMix64(params.seed);
        let (mirostat_mu, adaptive) = (2.0 * params.mirostat_tau, AdaptiveState::new(&params));
        Sampler { params, history: Vec::new(), mirostat_mu, adaptive, rng }
    }

    /// The settings.
    pub fn params(&self) -> &SamplerParams {
        &self.params
    }

    /// Records a token as accepted, for the penalties.
    ///
    /// DECISION: every token the model reads or writes is accepted (prompt and output). The
    /// penalties look at the last `penalty_last_n` accepted tokens, and which
    /// tokens a program accepts is the program's choice; accepting only the output was the alternative.
    pub fn accept(&mut self, token: u32) {
        // The adaptive-p history learns only from a token this sampler drew itself.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_adaptive_p_accept
        if let Some((drawn, original_p)) = self.adaptive.pending.take()
            && drawn == token
        {
            let decay = self.params.adaptive_decay;
            self.adaptive.weighted_sum = original_p + decay * self.adaptive.weighted_sum;
            self.adaptive.total_weight = 1.0 + decay * self.adaptive.total_weight;
        }
        let keep = usize::try_from(self.params.penalty_last_n.max(0)).unwrap_or(0);
        if keep == 0 {
            return;
        }
        self.history.push(token);
        if self.history.len() > keep {
            let excess = self.history.len() - keep;
            self.history.drain(..excess);
        }
    }

    /// Forgets the accepted tokens and restores the pickers' starting state (for a new conversation).
    pub fn reset(&mut self) {
        self.history.clear();
        self.mirostat_mu = 2.0 * self.params.mirostat_tau;
        self.adaptive = AdaptiveState::new(&self.params);
    }

    /// Chooses the next token from one row of logits (one per vocabulary entry).
    ///
    /// # Panics
    ///
    /// If `logits` is empty.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        assert!(!logits.is_empty(), "no logits to sample from");
        if self.greedy() {
            let mut penalised: Vec<Candidate> = self
                .penalised_ids(logits.len())
                .into_iter()
                .map(|id| Candidate { id, logit: logits[id as usize] })
                .collect();
            self.penalties(&mut penalised);
            let (mut best, mut nan) = (None::<Candidate>, false);
            let mut p = penalised.iter().peekable();
            for (id, &raw) in logits.iter().enumerate() {
                let id = id as u32;
                let logit = match p.peek() {
                    Some(c) if c.id == id => p.next().expect("peeked").logit,
                    _ => raw,
                };
                nan |= logit.is_nan();
                // `>`: the first of equal logits stays, as the chain's lists keep equal logits in id order.
                if best.is_none_or(|b| logit > b.logit) {
                    best = Some(Candidate { id, logit });
                }
            }
            if !nan && let Some(b) = best {
                return b.id;
            }
        }
        // The usual chain starts with the penalties and top_k; when nothing else comes before top_k, the k
        // candidates are found in one pass over the logits (`top_k_scan`) instead of building and ordering
        // a list of the whole vocabulary, which took 0.4 ms a token for 152,000 entries.
        if let Some((at, k)) = self.top_k_first(logits.len()) {
            return self.sample_candidates(self.top_k_scan(logits, k), at + 1, logits.len());
        }
        // With top_k off the chain's first step that does anything is often top_p (a model file can set
        // this: Spark-X2.5's does), which keeps a few candidates of a list of the whole vocabulary: they
        // are found among the logits near the highest (`top_p_near`), without making that list.
        if let Some(at) = self.top_p_first()
            && let Some(candidates) = top_p_near(logits, self.params.top_p)
        {
            return self.sample_candidates(candidates, at + 1, logits.len());
        }
        let candidates = logits.iter().enumerate().map(|(id, &logit)| Candidate { id: id as u32, logit }).collect();
        self.sample_candidates(candidates, 0, logits.len())
    }

    /// [`Sampler::sample`] from logits that may still be on the GPU that computed them: the same token.
    /// Where the chain starts with the penalties and top_k (as for `top_k_scan`), the GPU is asked for the
    /// best logits and those of the penalised tokens only ([`Logits::top`]), which spares copying the
    /// vocabulary's logits to the host and scanning them there; otherwise, and where the GPU does not
    /// serve the request, all the logits are taken.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if reading the logits from the GPU fails.
    ///
    /// # Panics
    ///
    /// If `logits` is empty.
    pub fn sample_from(&mut self, logits: &mut Logits) -> Result<u32> {
        assert!(!logits.is_empty(), "no logits to sample from");
        if self.greedy() {
            let ids = self.penalised_ids(logits.len());
            // The best that is not penalised is among the 1 + ids.len() best of all.
            if let Some(top) = logits.top(1 + ids.len(), &ids)? {
                let mut penalised: Vec<Candidate> =
                    ids.iter().zip(&top.also).map(|(&id, &logit)| Candidate { id, logit }).collect();
                self.penalties(&mut penalised);
                let free = top.best.iter().find(|(id, _)| ids.binary_search(id).is_err());
                let mut all: Vec<Candidate> = penalised;
                all.extend(free.map(|&(id, logit)| Candidate { id, logit }));
                if all.iter().all(|c| !c.logit.is_nan()) && !top.best.iter().any(|(_, l)| l.is_nan()) {
                    // The highest, and of equal ones the lowest id (`Sampler::greedy`).
                    let best = all
                        .iter()
                        .copied()
                        .reduce(|a, b| if b.logit > a.logit || (b.logit == a.logit && b.id < a.id) { b } else { a });
                    if let Some(best) = best {
                        return Ok(best.id);
                    }
                }
            }
        }
        if let Some((at, k)) = self.top_k_first(logits.len()) {
            let ids = self.penalised_ids(logits.len());
            // The k best that are not penalised are among the k + ids.len() best of all.
            if let Some(top) = logits.top(k + ids.len(), &ids)? {
                let mut penalised: Vec<Candidate> =
                    ids.iter().zip(&top.also).map(|(&id, &logit)| Candidate { id, logit }).collect();
                self.penalties(&mut penalised);
                let best: Vec<Candidate> = top
                    .best
                    .iter()
                    .filter(|(id, _)| ids.binary_search(id).is_err())
                    .take(k)
                    .map(|&(id, logit)| Candidate { id, logit })
                    .collect();
                let candidates = with_penalised(best, &penalised, k);
                return Ok(self.sample_candidates(candidates, at + 1, logits.len()));
            }
        }
        Ok(self.sample(logits.all()?))
    }

    /// The tokens the penalties look at (the history, each id once, in order) that are in a vocabulary of
    /// `n_vocab`; none when the chain has no penalties.
    fn penalised_ids(&self, n_vocab: usize) -> Vec<u32> {
        if !self.params.sequence.contains(&SamplerKind::Penalties) {
            return Vec::new();
        }
        let mut ids: Vec<u32> = self.history.iter().copied().filter(|&id| (id as usize) < n_vocab).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// The rest of [`Sampler::sample`]: the chain from step `first` on, over `candidates`, and the pick.
    fn sample_candidates(&mut self, mut candidates: Vec<Candidate>, first: usize, n_vocab: usize) -> u32 {
        let p = self.params.clone();

        // With mirostat 1 or 2 the list is ignored: temperature, then mirostat.
        // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_init
        if p.mirostat != 0 {
            let first = candidates.first().map_or(0, |c| c.id);
            temperature(&mut candidates, p.temperature);
            candidates.retain(|c| c.logit > f32::NEG_INFINITY);
            // Nothing left that is a number (a NaN temperature or logits): the first candidate, rather than no pick.
            if candidates.is_empty() {
                return first;
            }
            return self.mirostat(candidates, n_vocab);
        }

        let mut adaptive = false;
        for kind in &p.sequence[first..] {
            match kind {
                SamplerKind::Penalties => self.penalties(&mut candidates),
                SamplerKind::TopK => top_k(&mut candidates, p.top_k),
                SamplerKind::TopP => top_p(&mut candidates, p.top_p),
                SamplerKind::MinP => min_p(&mut candidates, p.min_p),
                SamplerKind::Xtc => self.xtc(&mut candidates),
                SamplerKind::Temperature => {
                    temperature_ext(&mut candidates, p.temperature, p.dynatemp_range, p.dynatemp_exponent);
                }
                SamplerKind::TopNSigma => top_n_sigma(&mut candidates, p.top_n_sigma),
                SamplerKind::Typical => typical(&mut candidates, p.typ_p),
                SamplerKind::AdaptiveP => adaptive = true,
                SamplerKind::NoOp(_) => {}
            }
        }
        // The picker. llama.cpp picks greedily when the chain already leaves one choice (temperature
        // 0 or top_k 1); a draw from a one-candidate distribution picks the same token, so the draw is
        // skipped then.
        let first = candidates.first().map_or(0, |c| c.id);
        let mut live: Vec<Candidate> = candidates.into_iter().filter(|c| c.logit > f32::NEG_INFINITY).collect();
        // Nothing left that is a number (NaN logits, or a setting that made them so): the first candidate the
        // chain left, rather than no pick.
        if live.is_empty() {
            return first;
        }
        if live.len() == 1 {
            return live[0].id;
        }
        let mut probs = softmax(&live);
        // adaptive-p with a target below 0 draws as the plain draw does.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_adaptive_p_apply
        if adaptive && p.adaptive_target >= 0.0 {
            let original = probs.clone();
            let target = p.adaptive_target.clamp(0.0, 1.0);
            let state = self.adaptive;
            // Aim above the target after draws below it, and below after draws above it, so that the
            // running average comes back to the target.
            let adapted =
                if state.total_weight == 0.0 { target } else { 2.0 * target - state.weighted_sum / state.total_weight }
                    .clamp(0.0, 1.0);
            for (c, prob) in live.iter_mut().zip(&probs) {
                // New logit: highest (5) for a probability at the adapted target, falling with the
                // distance d = |p - adapted| / 0.3, quadratically near it and linearly far from it.
                let d = ((prob - adapted) / 0.3).abs();
                c.logit = 5.0 - 10.0 * d * d / (1.0 + d);
            }
            probs = softmax(&live);
            let i = self.draw(&probs);
            self.adaptive.pending = Some((live[i].id, original[i]));
            return live[i].id;
        }
        let i = self.draw(&probs);
        live[i].id
    }

    /// Draws an index in proportion to `probs`, which sum to 1.
    fn draw(&mut self, probs: &[f32]) -> usize {
        let r = self.rng.next_f64();
        let mut cumulative = 0.0f64;
        for (i, p) in probs.iter().enumerate() {
            cumulative += f64::from(*p);
            if r < cumulative {
                return i;
            }
        }
        // Rounding left the total a hair under 1 and r landed in the gap.
        probs.len().saturating_sub(1)
    }

    /// The mirostat pickers (version 1 and 2). `candidates` is not empty.
    ///
    /// Both keep the *surprise* of the drawn token, `-log2(p)`, near the target `tau`:
    ///
    /// - version 1 estimates how fast probabilities fall with rank (a Zipf exponent `s`), and from it
    ///   how many top tokens `k` to keep so the expected surprise is `mu`;
    /// - version 2 simply drops tokens whose surprise is above `mu`.
    ///
    /// Then `mu` moves by `eta * (surprise - tau)`, down after a surprising token and up after a
    /// predictable one.
    fn mirostat(&mut self, mut candidates: Vec<Candidate>, n_vocab: usize) -> u32 {
        /// How many of the top tokens version 1 estimates the Zipf exponent from.
        const M: usize = 100;
        let (tau, eta) = (self.params.mirostat_tau, self.params.mirostat_eta);
        sort_descending(&mut candidates);
        let probs = softmax(&candidates);
        if self.params.mirostat == 1 {
            // s_hat: least-squares slope of log-probability ratio against log-rank ratio.
            let (mut num, mut den) = (0.0f32, 0.0f32);
            // The logarithms of the rank ratios and of the probability ratios, all at once (`softmax`'s note).
            let pairs = (M - 1).min(candidates.len() - 1);
            let mut ts: Vec<f32> = (0..pairs).map(|i| (i + 2) as f32 / (i + 1) as f32).collect();
            let mut bs: Vec<f32> = (0..pairs).map(|i| probs[i] / probs[i + 1]).collect();
            math::ln_slice(&mut ts);
            math::ln_slice(&mut bs);
            for (t, b) in ts.iter().zip(&bs) {
                num += t * b;
                den += t * t;
            }
            let s_hat = num / den;
            let eps = s_hat - 1.0;
            let k = math::powf(
                (eps * math::powf(2.0, self.mirostat_mu)) / (1.0 - math::powf(n_vocab as f32, -eps)),
                1.0 / s_hat,
            );
            // A NaN k (one candidate, so no slope) converts to 0 and is raised to 1 here.
            top_k(&mut candidates, (k as i32).max(1));
        } else {
            // The first token whose surprise, -log2 p, is above mu.
            let (mu, mut keep) = (self.mirostat_mu, candidates.len());
            for_each_of(probs.iter().copied(), math::log2_slice, |i, log2| {
                if -log2 > mu {
                    keep = i;
                }
                -log2 <= mu
            });
            candidates.truncate(keep.max(1));
        }
        let probs = softmax(&candidates);
        let i = self.draw(&probs);
        self.mirostat_mu -= eta * (-math::log2(probs[i]) - tau);
        candidates[i].id
    }

    /// When the chain reaches top_k (k between 1 and the vocabulary) through nothing but the penalties and
    /// steps that do nothing (a no-op, top_n_sigma off), and mirostat is off: top_k's place in the
    /// sequence and k.
    fn top_k_first(&self, n_vocab: usize) -> Option<(usize, usize)> {
        let p = &self.params;
        if p.mirostat != 0 {
            return None;
        }
        let k = usize::try_from(p.top_k).ok().filter(|&k| k > 0 && k < n_vocab)?;
        let at = p.sequence.iter().position(|kind| *kind == SamplerKind::TopK)?;
        let mut penalties = 0;
        for kind in &p.sequence[..at] {
            match kind {
                SamplerKind::Penalties => penalties += 1,
                SamplerKind::NoOp(_) => {}
                SamplerKind::TopNSigma if p.top_n_sigma <= 0.0 => {}
                _ => return None,
            }
        }
        (penalties <= 1).then_some((at, k))
    }

    /// Whether the chain's pick is the highest logit after the penalties, the first of equal ones in id order,
    /// so that it can be found without the chain's lists: the temperature step with temperature 0 and no
    /// dynamic range (which keeps the first of the highest logits, `temperature`), mirostat off, and before it
    /// no step that can drop the highest logit (typical sampling or XTC turned on). top_k, top_p, min_p and
    /// top_n_sigma always keep it, and every list the chain makes keeps equal logits in id order (a stable
    /// sort of a list in id order). Spark-X2.5's file turns top_k off, so its top_p went through all 131,072
    /// logits each token (0.4 ms) even when the pick was the highest.
    fn greedy(&self) -> bool {
        let p = &self.params;
        if p.mirostat != 0 || p.temperature > 0.0 || p.dynatemp_range > 0.0 {
            return false;
        }
        let Some(at) = p.sequence.iter().position(|kind| *kind == SamplerKind::Temperature) else { return false };
        p.sequence[..at].iter().all(|kind| match kind {
            SamplerKind::Typical => p.typ_p >= 1.0,
            SamplerKind::Xtc => p.xtc_probability <= 0.0 || p.xtc_threshold > 0.5,
            _ => true,
        })
    }

    /// When the chain reaches top_p (with p below 1) through nothing but steps that leave the list as it
    /// is, and mirostat is off: top_p's place in the sequence. Each step's test is its own first line.
    fn top_p_first(&self) -> Option<usize> {
        let p = &self.params;
        if p.mirostat != 0 || p.top_p >= 1.0 {
            return None;
        }
        let at = p.sequence.iter().position(|kind| *kind == SamplerKind::TopP)?;
        let penalties_off = p.penalty_last_n == 0
            || (p.penalty_repeat == 1.0 && p.penalty_frequency == 0.0 && p.penalty_presence == 0.0)
            || self.history.is_empty();
        let nothing = p.sequence[..at].iter().all(|kind| match kind {
            SamplerKind::Penalties => penalties_off,
            SamplerKind::NoOp(_) => true,
            SamplerKind::TopNSigma => p.top_n_sigma <= 0.0,
            SamplerKind::TopK => p.top_k <= 0,
            SamplerKind::Typical => p.typ_p >= 1.0,
            _ => false,
        });
        nothing.then_some(at)
    }

    /// The penalties, then top_k, without a list of the whole vocabulary: the same candidates, in the
    /// same order (highest logit first; among equal logits, lower ids first, where top_k's selection
    /// leaves equal logits in no particular order). Each penalised token's logit is computed as
    /// `penalties` computes it; the others are the logits as they are.
    fn top_k_scan(&self, logits: &[f32], k: usize) -> Vec<Candidate> {
        self.top_k_scan_up_to(logits, k, SCAN_K)
    }

    /// [`Sampler::top_k_scan`], scanning for k up to `scan_k` and selecting above it (a test runs both).
    fn top_k_scan_up_to(&self, logits: &[f32], k: usize, scan_k: usize) -> Vec<Candidate> {
        let mut penalised: Vec<Candidate> = self
            .penalised_ids(logits.len())
            .into_iter()
            .map(|id| Candidate { id, logit: logits[id as usize] })
            .collect();
        self.penalties(&mut penalised);
        if k > scan_k {
            return with_penalised(top_k_select(logits, &penalised, k), &penalised, k);
        }
        // `best` stays sorted, highest first; a new candidate goes after those it equals.
        let mut best: Vec<Candidate> = Vec::with_capacity(k + 1);
        let add = |best: &mut Vec<Candidate>, c: Candidate| add_candidate(best, c, k);
        let beats = |best: &Vec<Candidate>, logit: f32| beats_candidates(best, logit, k);
        // `floor`: the k-th best so far once there are k. A logit below it (IEEE `<`, which implies
        // total_cmp's Less) is out at once; NaN, equal values and signed zeros go to the exact test. Sixteen
        // logits at a time are first tested together, and passed over when every one is below the floor
        // (the same test, which the compiler can make one vector comparison): nearly all of them, once the
        // k best of the first few hundred are known.
        const BLOCK: usize = 16;
        let mut floor = f32::NEG_INFINITY;
        for (b, block) in logits.chunks(BLOCK).enumerate() {
            let below = floor;
            // `!(logit < below)` and not `>=`: a NaN must count as not below, for the exact test to see it.
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            let reaches = block.iter().fold(false, |any, &logit| any | !(logit < below));
            if !reaches {
                continue;
            }
            for (i, &logit) in block.iter().enumerate() {
                if logit < floor || !beats(&best, logit) {
                    continue;
                }
                let id = (b * BLOCK + i) as u32;
                if penalised.binary_search_by_key(&id, |c| c.id).is_ok() {
                    continue;
                }
                add(&mut best, Candidate { id, logit });
                if best.len() == k {
                    floor = best[k - 1].logit;
                    if floor.is_nan() {
                        floor = f32::NEG_INFINITY;
                    }
                }
            }
        }
        with_penalised(best, &penalised, k)
    }

    fn penalties(&self, candidates: &mut [Candidate]) {
        let p = &self.params;
        let off = p.penalty_last_n == 0
            || (p.penalty_repeat == 1.0 && p.penalty_frequency == 0.0 && p.penalty_presence == 0.0);
        if off || self.history.is_empty() {
            return;
        }
        let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for &t in &self.history {
            *counts.entry(t).or_default() += 1;
        }
        for c in candidates.iter_mut() {
            let Some(&count) = counts.get(&c.id) else { continue };
            if c.logit <= 0.0 {
                c.logit *= p.penalty_repeat;
            } else {
                c.logit /= p.penalty_repeat;
            }
            c.logit -= count as f32 * p.penalty_frequency + p.penalty_presence;
        }
    }

    fn xtc(&mut self, candidates: &mut Vec<Candidate>) {
        let (probability, threshold) = (self.params.xtc_probability, self.params.xtc_threshold);
        if probability <= 0.0 || threshold > 0.5 || candidates.len() < 2 {
            return;
        }
        if self.rng.next_f64() >= f64::from(probability) {
            return;
        }
        sort_descending(candidates);
        let probs = softmax(candidates);
        let above = probs.iter().take_while(|&&p| p >= threshold).count();
        if above >= 2 {
            // Keep the least likely of the tokens above the threshold, and everything below.
            candidates.drain(..above - 1);
        }
    }
}

/// Sorts candidates by logit, highest first.
fn sort_descending(candidates: &mut [Candidate]) {
    candidates.sort_by(|a, b| b.logit.total_cmp(&a.logit));
}

/// Probabilities of the candidates: `exp(l - max) / sum`.
///
/// The exponentials here and in every sampler are tensmath's (`math::exp`), and the logarithms and powers its too:
/// defined from IEEE operations, so the same bits on every machine, which the platform's C library's are not (two
/// systems given the same logits and the same seed could choose different tokens). They are computed for many
/// values at a time ([`for_each_of`], `math::exp_slice`, `math::ln_slice`), which is as fast as the platform's
/// functions or faster; one value a call would be slower.
fn softmax(candidates: &[Candidate]) -> Vec<f32> {
    let max = candidates.iter().map(|c| c.logit).fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = candidates.iter().map(|c| c.logit - max).collect();
    math::exp_slice(&mut exps);
    let sum: f32 = exps.iter().sum();
    for e in &mut exps {
        *e /= sum;
    }
    exps
}

/// Calls `each(i, y)` for the `i`-th of `values` in order, `y` being what `apply` makes of it in place
/// (`math::exp_slice` or one of its kin), until `each` returns `false`. The values are taken in batches, 8 first
/// and then 64 at a time: a loop that stops after a few values pays for few, and one that runs over a vocabulary
/// gets the functions' speed for many values at once.
fn for_each_of(
    values: impl Iterator<Item = f32>,
    apply: impl Fn(&mut [f32]),
    mut each: impl FnMut(usize, f32) -> bool,
) {
    let mut values = values;
    let mut batch = [0.0f32; 64];
    let (mut done, mut size) = (0, 8);
    loop {
        let mut n = 0;
        // The batch's slots first: when they are full, no value is taken and lost.
        for (slot, value) in batch[..size].iter_mut().zip(&mut values) {
            *slot = value;
            n += 1;
        }
        if n == 0 {
            return;
        }
        apply(&mut batch[..n]);
        for (j, &y) in batch[..n].iter().enumerate() {
            if !each(done + j, y) {
                return;
            }
        }
        done += n;
        size = 64;
    }
}

/// `-sum p ln p` over the probabilities above zero, in their order (a sampler's entropy), and `ln p` of each
/// (minus infinity for a zero).
fn entropy(probs: &[f32]) -> (f32, Vec<f32>) {
    let mut logs = probs.to_vec();
    math::ln_slice(&mut logs);
    let entropy = probs.iter().zip(&logs).filter(|&(&p, _)| p > 0.0).map(|(&p, &ln)| -p * ln).sum();
    (entropy, logs)
}

/// With k > 0 the list ends sorted, highest first, even when k is at least its length; a later `top_p`
/// sums in that order.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_top_k_impl
fn top_k(candidates: &mut Vec<Candidate>, k: i32) {
    let Ok(k) = usize::try_from(k) else { return };
    if k == 0 {
        return;
    }
    if k < candidates.len() {
        candidates.select_nth_unstable_by(k - 1, |a, b| b.logit.total_cmp(&a.logit));
        candidates.truncate(k);
    }
    sort_descending(candidates);
}

/// The softmax comes before any sorting, so its maximum and its f32 sum of
/// `exp(l - max)` run in the list's current order: token-id order when no earlier step sorted the list
/// (top_k 0, as in Spark-X2.5's file), highest first after one did. Then the cumulative sum of
/// `exp(l - max) / sum`, highest logit first, until it reaches p; p is not renormalised. Among equal
/// logits a stable sort keeps list order.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_top_p_apply
fn top_p(candidates: &mut Vec<Candidate>, p: f32) {
    if p >= 1.0 {
        return;
    }
    if candidates.len() >= TOP_P_WITHOUT_SORT {
        return top_p_long(candidates, p);
    }
    let (max, sum) = top_p_sum(candidates.iter().map(|c| c.logit));
    sort_descending(candidates);
    let mut cumulative = 0.0f32;
    let mut keep = candidates.len();
    for_each_of(candidates.iter().map(|c| c.logit - max), math::exp_slice, |i, e| {
        cumulative += e / sum;
        // min_keep defaults to 0 in llama.cpp's common library, so at least one token is always kept.
        if cumulative >= p {
            keep = i + 1;
        }
        cumulative < p
    });
    candidates.truncate(keep.max(1));
}

/// `top_p`'s softmax terms: the highest logit, and the f32 sum of `exp(l - max)` in the order given.
fn top_p_sum(logits: impl Iterator<Item = f32> + Clone) -> (f32, f32) {
    let max = logits.clone().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for_each_of(logits.map(|l| l - max), math::exp_slice, |_, e| {
        sum += e;
        true
    });
    (max, sum)
}

/// From this many candidates `top_p` does not sort them ([`top_p_long`]). A whole vocabulary reaches top_p
/// when a model file turns top_k off (`general.sampling.top_k` 0, as Spark-X2.5's does), and sorting 131,072
/// candidates took 4.4 ms a token, a third of a step on the GPU.
const TOP_P_WITHOUT_SORT: usize = 1024;

/// [`top_p`] for a long list, with the same result: the same candidates, in the same order, chosen by the
/// same probabilities.
///
/// The sum is [`top_p`]'s, over every candidate in list order: one pass. The running sum compared with p
/// then goes highest first, and it reaches p long before the end of a vocabulary: only the logits near the
/// highest ([`TOP_P_REACH`]) are sorted, by value alone ([`logits_descending`], a radix sort; two logits that
/// `total_cmp` holds equal are the same bits, so the values give the same running sum), and the whole list
/// only when the running sum does not reach p among them. The kept prefix of the stable sort is then every
/// candidate above the last kept value, and as many equal to it as fit, in list order; only those few are
/// sorted.
fn top_p_long(candidates: &mut Vec<Candidate>, p: f32) {
    let (max, sum) = top_p_sum(candidates.iter().map(|c| c.logit));
    if !sum.is_nan() && max.is_finite() {
        let floor = max - TOP_P_REACH;
        let near: Vec<f32> = candidates.iter().map(|c| c.logit).filter(|&l| l >= floor).collect();
        if near.len() < candidates.len() {
            let sorted = logits_descending(near);
            if let Some(keep) = top_p_keep(&sorted, max, sum, p) {
                return keep_first(candidates, &sorted, keep);
            }
        }
    }
    let sorted = logits_descending(candidates.iter().map(|c| c.logit).collect());
    let keep = top_p_keep(&sorted, max, sum, p).unwrap_or(sorted.len());
    keep_first(candidates, &sorted, keep);
}

/// [`top_p`] of the whole list of `logits` (candidate i with logits[i], in that order), made from the
/// logits near the highest alone; `None` where [`top_p_long`] would take every logit (a NaN, an infinite
/// highest logit, a running sum that does not reach `p` among those near), or where all are near.
fn top_p_near(logits: &[f32], p: f32) -> Option<Vec<Candidate>> {
    let (max, sum) = top_p_sum(logits.iter().copied());
    if sum.is_nan() || !max.is_finite() {
        return None;
    }
    let floor = max - TOP_P_REACH;
    let mut near: Vec<Candidate> = logits
        .iter()
        .enumerate()
        .filter(|&(_, &l)| l >= floor)
        .map(|(id, &logit)| Candidate { id: id as u32, logit })
        .collect();
    if near.len() == logits.len() {
        return None;
    }
    let sorted = logits_descending(near.iter().map(|c| c.logit).collect());
    let keep = top_p_keep(&sorted, max, sum, p)?;
    // Every candidate of the whole list at or above the last kept value is among these, in list order.
    keep_first(&mut near, &sorted, keep);
    Some(near)
}

/// How far below the highest logit [`top_p_long`] and [`top_p_near`] look first for the prefix that reaches
/// p. Any distance gives the same result (where the running sum does not reach p among those near, the
/// whole list is sorted); this one keeps nearly every term that can still move the running sum, which is
/// at least the highest term's share: exp(-17) is 4.1e-8, below half a unit in the last place of 1.
const TOP_P_REACH: f32 = 17.0;

/// `top_p`'s running sum over logits sorted highest first, with the softmax's `max` and `sum` of the whole
/// list: how many it keeps, or `None` when the running sum does not reach `p` among them.
fn top_p_keep(sorted: &[f32], max: f32, sum: f32, p: f32) -> Option<usize> {
    let (mut cumulative, mut keep) = (0.0f32, None);
    for_each_of(sorted.iter().map(|&l| l - max), math::exp_slice, |i, e| {
        cumulative += e / sum;
        if cumulative >= p {
            keep = Some(i + 1);
        }
        cumulative < p
    });
    keep
}

/// Leaves in `candidates` the first `keep` of its stable sort, highest logit first, in that order; `sorted`
/// holds at least the `keep` highest logit values, highest first.
fn keep_first(candidates: &mut Vec<Candidate>, sorted: &[f32], keep: usize) {
    if keep >= candidates.len() {
        return sort_descending(candidates);
    }
    let last = sorted[keep - 1];
    let above = sorted.partition_point(|l| l.total_cmp(&last) == std::cmp::Ordering::Greater);
    let mut equal = keep - above;
    let mut kept = Vec::with_capacity(keep);
    for c in candidates.iter() {
        match c.logit.total_cmp(&last) {
            std::cmp::Ordering::Greater => kept.push(*c),
            std::cmp::Ordering::Equal if equal > 0 => {
                kept.push(*c);
                equal -= 1;
            }
            _ => {}
        }
    }
    sort_descending(&mut kept);
    *candidates = kept;
}

/// Logit values, highest first in `total_cmp`'s order, as [`sort_descending`] leaves candidates: a radix
/// sort, byte by byte, of keys that order as `total_cmp` does (the sign bit flipped for positive values, all
/// bits for negative ones).
fn logits_descending(logits: Vec<f32>) -> Vec<f32> {
    let key = |l: f32| {
        let b = l.to_bits();
        if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
    };
    // Ascending keys of the complements are descending logits.
    let mut keys: Vec<u32> = logits.into_iter().map(|l| !key(l)).collect();
    let mut spare = vec![0u32; keys.len()];
    for shift in [0, 8, 16, 24] {
        let mut start = [0usize; 257];
        for &k in &keys {
            start[((k >> shift) & 0xFF) as usize + 1] += 1;
        }
        for d in 0..256 {
            start[d + 1] += start[d];
        }
        for &k in &keys {
            let d = ((k >> shift) & 0xFF) as usize;
            spare[start[d]] = k;
            start[d] += 1;
        }
        std::mem::swap(&mut keys, &mut spare);
    }
    keys.into_iter()
        .map(|k| {
            let k = !k;
            f32::from_bits(if k & 0x8000_0000 != 0 { k & 0x7FFF_FFFF } else { !k })
        })
        .collect()
}

fn min_p(candidates: &mut Vec<Candidate>, p: f32) {
    if p <= 0.0 || candidates.is_empty() {
        return;
    }
    let max = candidates.iter().map(|c| c.logit).fold(f32::NEG_INFINITY, f32::max);
    let floor = max + math::ln(p);
    if candidates.iter().any(|c| c.logit >= floor) {
        candidates.retain(|c| c.logit >= floor);
    } else {
        // Nothing reaches the floor (p above 1, or not a number): the most likely token is kept, as llama.cpp's
        // sorted pass keeps its first. Of equal ones, the first in the list.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_min_p_apply
        let best = candidates.iter().position(|c| c.logit == max).unwrap_or(0);
        let kept = candidates[best];
        candidates.clear();
        candidates.push(kept);
    }
}

fn temperature(candidates: &mut [Candidate], t: f32) {
    if t <= 0.0 {
        let best = candidates.iter().map(|c| c.logit).fold(f32::NEG_INFINITY, f32::max);
        let mut kept = false;
        for c in candidates.iter_mut() {
            // Keep exactly one: the first with the highest logit.
            if c.logit == best && !kept {
                kept = true;
            } else {
                c.logit = f32::NEG_INFINITY;
            }
        }
    } else {
        for c in candidates.iter_mut() {
            c.logit /= t;
        }
    }
}

/// Temperature with an optional dynamic range.
///
/// With `range` > 0 the temperature depends on how uncertain the model is: it is `t - range` (not
/// below 0) when one token has all the probability, `t + range` when all tokens are equally likely,
/// and in between follows `(entropy / max_entropy) ^ exponent`.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_temp_ext_apply
fn temperature_ext(candidates: &mut [Candidate], t: f32, range: f32, exponent: f32) {
    if range <= 0.0 {
        return temperature(candidates, t);
    }
    if candidates.len() <= 1 {
        return;
    }
    let (low, high) = ((t - range).max(0.0), t + range);
    let max_entropy = math::ln(candidates.len() as f32);
    // llama.cpp's softmax here sorts, so the list leaves highest first (a later top_p sums in that order).
    sort_descending(candidates);
    let (entropy, _) = entropy(&softmax(candidates));
    temperature(candidates, low + (high - low) * math::powf(entropy / max_entropy, exponent));
}

/// Top-n-sigma: keep tokens whose logit is within `n` standard deviations of
/// the highest. The mean and deviation are over the logits that are not already -inf.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-sampler.cpp llama_sampler_top_n_sigma_apply
fn top_n_sigma(candidates: &mut [Candidate], n: f32) {
    if n <= 0.0 || candidates.len() <= 1 {
        return;
    }
    let valid: Vec<f32> = candidates.iter().map(|c| c.logit).filter(|&l| l != f32::NEG_INFINITY).collect();
    if valid.is_empty() {
        return;
    }
    let max = valid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mean = valid.iter().sum::<f32>() / valid.len() as f32;
    let deviation = (valid.iter().map(|l| (l - mean) * (l - mean)).sum::<f32>() / valid.len() as f32).sqrt();
    for c in candidates.iter_mut() {
        if c.logit < max - n * deviation {
            c.logit = f32::NEG_INFINITY;
        }
    }
}

/// Locally typical sampling.
///
/// A token's *surprise* is `-ln(p)`; the entropy `H` is the average surprise. Tokens are ranked by how
/// close their surprise is to `H` (neither too predictable nor too odd), and the closest are kept
/// until their probabilities add up to more than `p`.
fn typical(candidates: &mut Vec<Candidate>, p: f32) {
    if p >= 1.0 {
        return;
    }
    sort_descending(candidates);
    let probs = softmax(candidates);
    let (entropy, logs) = entropy(&probs);
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    // llama.cpp's sort is not stable, so the order of equal distances is not defined; this one keeps
    // the more likely token first.
    order.sort_by(|&a, &b| (-logs[a] - entropy).abs().total_cmp(&(-logs[b] - entropy).abs()));
    let mut cumulative = 0.0;
    let mut keep = order.len();
    for (rank, &i) in order.iter().enumerate() {
        cumulative += probs[i];
        // min_keep is 0 in llama.cpp's common library.
        if cumulative > p {
            keep = rank + 1;
            break;
        }
    }
    // The result is in closeness order, no longer sorted by logit, as in llama.cpp.
    *candidates = order[..keep].iter().map(|&i| candidates[i]).collect();
}

/// SplitMix64: a small, fast, well-tested generator; plenty for drawing tokens. See the module header.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in [0, 1) with 53 random bits.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reference top_p, step for step, written plainly: the softmax in list order,
    /// then the running sum highest first (a stable sort, as tenslib orders equal logits).
    fn reference_top_p(list: &[Candidate], p: f32) -> Vec<Candidate> {
        if p >= 1.0 {
            return list.to_vec();
        }
        let mut m = list[0].logit;
        for x in &list[1..] {
            m = m.max(x.logit);
        }
        let mut sum = 0.0f32;
        let mut probs: Vec<(Candidate, f32)> = Vec::new();
        for x in list {
            let e = math::exp(x.logit - m);
            sum += e;
            probs.push((*x, e));
        }
        for (_, e) in probs.iter_mut() {
            *e /= sum;
        }
        probs.sort_by(|a, b| b.0.logit.total_cmp(&a.0.logit));
        let (mut cumulative, mut last) = (0.0f32, probs.len());
        for (i, (_, q)) in probs.iter().enumerate() {
            cumulative += q;
            if cumulative >= p {
                last = i + 1;
                break;
            }
        }
        probs.truncate(last.max(1));
        probs.into_iter().map(|(c, _)| c).collect()
    }

    /// top_p, on long lists and short, keeps exactly what the reference keeps (`reference_top_p`), in the same
    /// order, for lists in token-id order with many equal logits, signed zeros, infinities and NaN, and probabilities from tiny to whole.
    #[test]
    fn top_p_without_sorting_is_top_p() {
        let mut state = 9u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let special = [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1e-30, -1e30];
        // How often `top_p_near` answered: it must, for most lists with logits as a model's.
        let mut answered = 0;
        for round in 0..64 {
            // Every eighth round a whole vocabulary; every fourth a list short enough for top_p's own path.
            let n = match round % 8 {
                7 => 131_072,
                3 => 2 + next() as usize % 1000,
                _ => 1024 + (next() as usize % 5000),
            };
            let list: Vec<Candidate> = (0..n)
                .map(|id| {
                    let r = next();
                    let logit = match (round % 4, r % 50) {
                        (0, 0) => special[r as usize % special.len()],
                        // Few distinct values: many ties at the cut.
                        (1, _) => (r % 7) as f32,
                        // As a model's logits are: most far below a few (the sum of the bytes of r is
                        // near a bell curve), so that only the logits near the highest are sorted, and
                        // some exactly at the edge of those.
                        (3, 1) => 0.5,
                        (3, 2) => 17.5,
                        (3, _) => (r.to_le_bytes().iter().map(|&b| f32::from(b)).sum::<f32>() - 510.0) / 20.0,
                        _ => (r as f32 / u32::MAX as f32 - 0.5) * 30.0,
                    };
                    Candidate { id: id as u32, logit }
                })
                .collect();
            // 0.9999995 and 1 - 2^-24 are reached late or not at all among the logits near the highest.
            for p in [0.0, 0.1, 0.5, 0.9, 0.95, 0.999, 0.999_999_5, 0.999_999_94, f32::NAN] {
                let want = reference_top_p(&list, p);
                let mut got = list.clone();
                top_p(&mut got, p);
                let bits = |c: &[Candidate]| c.iter().map(|c| (c.id, c.logit.to_bits())).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "round {round}, p {p}");
                // The same from the logits alone, where it answers.
                let values: Vec<f32> = list.iter().map(|c| c.logit).collect();
                if let Some(near) = top_p_near(&values, p) {
                    assert_eq!(bits(&near), bits(&want), "round {round}, p {p}, from the logits near the highest");
                    answered += 1;
                }
            }
        }
        assert!(answered > 60, "top_p_near answered {answered} times");
    }

    /// With top_k off, `sample` takes top_p's candidates from the logits near the highest; the chain run on
    /// a list of every logit draws the same tokens.
    #[test]
    fn sampling_with_top_k_off_draws_what_the_whole_list_draws() {
        let logits_at = |step: u32| -> Vec<f32> {
            (0..40_000u32)
                .map(|i| {
                    let r = i.wrapping_add(step * 7919).wrapping_mul(2_654_435_761);
                    (r.to_le_bytes().iter().map(|&b| f32::from(b)).sum::<f32>() - 510.0) / 20.0
                })
                .collect()
        };
        let default = SamplerParams::default();
        for params in [
            SamplerParams { seed: 21, top_k: 0, ..default.clone() },
            SamplerParams { seed: 22, top_k: 0, temperature: 0.0, ..default.clone() },
            SamplerParams { seed: 23, top_k: 0, top_p: 0.5, min_p: 0.0, ..default.clone() },
            // Penalties with a history, and typical sampling, come before top_p and change the list: the
            // whole list is taken, and nothing changes.
            SamplerParams { seed: 24, top_k: 0, penalty_repeat: 1.2, ..default.clone() },
            SamplerParams { seed: 25, top_k: 0, typ_p: 0.9, ..default.clone() },
        ] {
            let (mut fast, mut whole) = (Sampler::new(params.clone()), Sampler::new(params.clone()));
            for step in 0..16u32 {
                let logits = logits_at(step);
                let list = logits.iter().enumerate().map(|(id, &logit)| Candidate { id: id as u32, logit }).collect();
                let (a, b) = (fast.sample(&logits), whole.sample_candidates(list, 0, logits.len()));
                assert_eq!(a, b, "step {step} with {params:?}");
                fast.accept(a);
                whole.accept(b);
            }
        }
    }

    /// The greedy shortcut (`Sampler::greedy`) picks what the whole chain picks: random logits with many ties,
    /// penalties from a history, with and without top_k, top_p and min_p, temperature 0.
    #[test]
    fn the_greedy_shortcut_is_the_chain() {
        let mut state = 41u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for round in 0..200 {
            let n = 50 + next() as usize % 3000;
            // Few distinct values every other round, so that the highest is often tied.
            let logits: Vec<f32> =
                (0..n)
                    .map(|_| {
                        if round % 2 == 0 {
                            (next() % 9) as f32
                        } else {
                            (next() as f32 / u32::MAX as f32 - 0.5) * 20.0
                        }
                    })
                    .collect();
            let params = SamplerParams {
                temperature: 0.0,
                top_k: [0, 1, 40][round % 3],
                top_p: [1.0, 0.9, 0.5][(round / 3) % 3],
                min_p: [0.0, 0.05][(round / 9) % 2],
                penalty_repeat: [1.0, 1.3][(round / 18) % 2],
                penalty_last_n: 64,
                seed: round as u64,
                ..SamplerParams::default()
            };
            let mut quick = Sampler::new(params.clone());
            let mut chain = Sampler::new(params);
            for _ in 0..(next() % 20) {
                let t = next() % n as u32;
                quick.accept(t);
                chain.accept(t);
            }
            assert!(quick.greedy());
            // The chain as `sample` runs it without the shortcut (its top_k and top_p ways keep equal logits in
            // id order; llama.cpp leaves that order undefined).
            let want = if let Some((at, k)) = chain.top_k_first(n) {
                let candidates = chain.top_k_scan(&logits, k);
                chain.sample_candidates(candidates, at + 1, n)
            } else if let Some(at) = chain.top_p_first()
                && let Some(candidates) = top_p_near(&logits, chain.params.top_p)
            {
                chain.sample_candidates(candidates, at + 1, n)
            } else {
                let all: Vec<Candidate> =
                    logits.iter().enumerate().map(|(id, &logit)| Candidate { id: id as u32, logit }).collect();
                chain.sample_candidates(all, 0, n)
            };
            assert_eq!(quick.sample(&logits), want, "round {round}");
        }
        // Typical sampling or XTC before the temperature can drop the highest logit: no shortcut then.
        assert!(!Sampler::new(SamplerParams { temperature: 0.0, typ_p: 0.5, ..SamplerParams::default() }).greedy());
        assert!(!Sampler::new(SamplerParams { temperature: 0.7, ..SamplerParams::default() }).greedy());
    }

    #[test]
    fn greedy_when_temperature_is_zero() {
        let mut s = Sampler::new(SamplerParams { temperature: 0.0, ..SamplerParams::default() });
        assert_eq!(s.sample(&[0.1, 3.0, 2.9, -1.0]), 1);
    }

    #[test]
    fn filters() {
        let mut c: Vec<Candidate> =
            [1.0, 4.0, 3.0, 2.0].iter().enumerate().map(|(i, &l)| Candidate { id: i as u32, logit: l }).collect();
        top_k(&mut c, 2);
        assert_eq!(c.iter().map(|c| c.id).collect::<Vec<_>>(), [1, 2]);
        let mut c = vec![Candidate { id: 0, logit: 0.0 }, Candidate { id: 1, logit: -10.0 }];
        min_p(&mut c, 0.05);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn the_top_k_scan_finds_what_the_full_list_finds() {
        // Distinct logits, so that the full path's order is defined, with penalties on some tokens that
        // move them in and out of the top k.
        let logits: Vec<f32> = (0..5000u32)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % 1_000_003) as f32 / 1000.0 + i as f32 * 1e-6)
            .collect();
        for (repeat, presence, history) in
            [(1.0, 0.0, vec![]), (1.3, 0.0, vec![3, 9, 4000, 4999]), (0.7, -2.0, vec![1, 2, 2, 7])]
        {
            let params = SamplerParams {
                penalty_repeat: repeat,
                penalty_presence: presence,
                top_k: 40,
                ..SamplerParams::default()
            };
            let mut s = Sampler::new(params);
            for t in history {
                s.accept(t);
            }
            let mut full: Vec<Candidate> =
                logits.iter().enumerate().map(|(id, &logit)| Candidate { id: id as u32, logit }).collect();
            s.penalties(&mut full);
            top_k(&mut full, 40);
            let fast = s.top_k_scan(&logits, 40);
            assert_eq!(
                fast.iter().map(|c| (c.id, c.logit.to_bits())).collect::<Vec<_>>(),
                full.iter().map(|c| (c.id, c.logit.to_bits())).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn the_top_k_scan_keeps_ties_nan_and_zeros_in_order() {
        // What the scan is: the candidates in total_cmp order, highest first, equal ones by id (a stable
        // sort), the first k. Logits that test every way a block of sixteen could be passed over wrongly:
        // ties across the k-th place, NaN (above everything in total_cmp, not below anything by IEEE <),
        // both zeros, infinities, and a length that is not whole blocks.
        let mut logits: Vec<f32> = (0..5003u32).map(|i| ((i.wrapping_mul(2_654_435_761) >> 9) % 23) as f32).collect();
        logits[17] = f32::NAN;
        logits[4001] = -f32::NAN;
        logits[333] = f32::INFINITY;
        logits[334] = f32::NEG_INFINITY;
        logits[5002] = -0.0;
        logits[40] = 0.0;
        logits[4990] = 22.0;
        for k in [1usize, 40, 300] {
            let s = Sampler::new(SamplerParams { top_k: k as i32, ..SamplerParams::default() });
            let mut want: Vec<Candidate> =
                logits.iter().enumerate().map(|(id, &logit)| Candidate { id: id as u32, logit }).collect();
            want.sort_by(|a, b| b.logit.total_cmp(&a.logit));
            want.truncate(k);
            let got = s.top_k_scan(&logits, k);
            assert_eq!(
                got.iter().map(|c| (c.id, c.logit.to_bits())).collect::<Vec<_>>(),
                want.iter().map(|c| (c.id, c.logit.to_bits())).collect::<Vec<_>>(),
                "top {k}"
            );
        }
    }

    /// `sample_from` logits on a GPU against `sample` of the same logits on the host: the same tokens, step
    /// after step (so the same history and the same draws), for chains that take the best logits from the
    /// GPU and chains that do not.
    #[cfg(gpu)]
    #[test]
    fn sampling_from_logits_on_the_gpu_draws_the_same_tokens() {
        let Some((gpu, _guard)) = crate::kernels::gpu::testing::gpu() else { return };
        const N: usize = 50_000;
        let logits_at = |step: u32| -> Vec<f32> {
            let mut logits: Vec<f32> = (0..N as u32)
                .map(|i| ((i.wrapping_add(step * 7919).wrapping_mul(2_654_435_761) >> 7) % 100_003) as f32 / 4000.0)
                .collect();
            // Ties at the top, so that equal logits meet the k-th place and the penalties.
            for i in (step as usize..N).step_by(5003) {
                logits[i] = 26.0;
            }
            logits
        };
        let default = SamplerParams::default();
        let cases = [
            // (parameters, whether the best logits come from the GPU)
            (SamplerParams { seed: 11, ..default.clone() }, true),
            (SamplerParams { seed: 12, temperature: 0.0, ..default.clone() }, true),
            (
                SamplerParams { seed: 13, penalty_repeat: 1.3, penalty_presence: 0.5, top_k: 20, ..default.clone() },
                true,
            ),
            (
                SamplerParams { seed: 14, penalty_repeat: 0.8, penalty_frequency: -0.5, top_k: 64, ..default.clone() },
                true,
            ),
            (SamplerParams { seed: 15, top_k: 1, ..default.clone() }, true),
            // top_k off, and top_k of more than the GPU chooses: all the logits.
            (SamplerParams { seed: 16, top_k: 0, ..default.clone() }, false),
            (SamplerParams { seed: 17, top_k: 500, ..default.clone() }, false),
            (SamplerParams { seed: 18, mirostat: 2, ..default.clone() }, false),
        ];
        for (params, from_gpu) in cases {
            let (mut host, mut device) = (Sampler::new(params.clone()), Sampler::new(params.clone()));
            for step in 0..24u32 {
                let logits = logits_at(step);
                let mut buffer = gpu.scratch(N).unwrap();
                gpu.upload_f32(&logits, buffer.buffer_mut(), 0).unwrap();
                let mut there = Logits::on_gpu(std::sync::Arc::clone(&gpu), buffer, N);
                let (a, b) = (host.sample(&logits), device.sample_from(&mut there).unwrap());
                assert_eq!(a, b, "step {step} with {params:?}");
                // An Apple GPU chooses no best logits yet (`GraphGpu::top_logits` says None): the logits come back
                // whole, and the tokens are the same.
                if cfg!(feature = "cuda") {
                    assert_eq!(there.is_on_host(), !from_gpu, "step {step} with {params:?}");
                }
                host.accept(a);
                device.accept(b);
            }
        }
        // Logits on the host are sampled as `sample` does.
        let logits = logits_at(3);
        let (mut a, mut b) = (Sampler::new(default.clone()), Sampler::new(default));
        assert_eq!(a.sample(&logits), b.sample_from(&mut Logits::from_vec(logits.clone())).unwrap());
    }

    #[test]
    fn penalties_follow_the_sign_rule() {
        let mut s = Sampler::new(SamplerParams { penalty_repeat: 2.0, ..SamplerParams::default() });
        s.accept(0);
        s.accept(1);
        let mut c =
            vec![Candidate { id: 0, logit: 4.0 }, Candidate { id: 1, logit: -4.0 }, Candidate { id: 2, logit: 4.0 }];
        s.penalties(&mut c);
        assert_eq!(c.iter().map(|c| c.logit).collect::<Vec<_>>(), [2.0, -8.0, 4.0]);
    }

    #[test]
    fn sequence_names_and_gguf_defaults() {
        assert_eq!(SamplerKind::parse("Top-K").unwrap(), Some(SamplerKind::TopK));
        assert_eq!(SamplerKind::parse("temp").unwrap(), Some(SamplerKind::Temperature));
        assert_eq!(SamplerKind::parse("bogus").unwrap(), None);
        assert!(SamplerKind::parse("infill").is_err());
        assert_eq!(SamplerKind::parse("typ").unwrap(), Some(SamplerKind::Typical));
        assert_eq!(SamplerKind::parse("top-n-sigma").unwrap(), Some(SamplerKind::TopNSigma));

        let mut m = Metadata::new();
        m.insert("general.sampling.temp".into(), TypedValue::F32(0.6));
        m.insert("general.sampling.top_k".into(), TypedValue::I32(20));
        m.insert("general.sampling.sequence".into(), TypedValue::String("top_k;nope;temperature".into()));
        let mut p = SamplerParams::default();
        let warnings = p.apply_gguf_defaults(&m, UserSet { top_k: true, ..UserSet::default() }).unwrap();
        assert_eq!(p.temperature, 0.6);
        assert_eq!(p.top_k, 40, "the user's setting wins");
        assert_eq!(p.sequence, [SamplerKind::TopK, SamplerKind::Temperature]);
        assert_eq!(warnings.len(), 1);
    }

    fn candidates(logits: &[f32]) -> Vec<Candidate> {
        logits.iter().enumerate().map(|(i, &logit)| Candidate { id: i as u32, logit }).collect()
    }

    #[test]
    fn top_n_sigma_cuts_below_the_band() {
        // Logits 10, 9, 0, 0: mean 4.75, deviation about 4.76. One sigma below 10 is about 5.24.
        let mut c = candidates(&[10.0, 9.0, 0.0, 0.0]);
        top_n_sigma(&mut c, 1.0);
        assert_eq!(c.iter().map(|c| c.logit > f32::NEG_INFINITY).collect::<Vec<_>>(), [true, true, false, false]);
        let mut c = candidates(&[10.0, 9.0, 0.0, 0.0]);
        top_n_sigma(&mut c, -1.0);
        assert!(c.iter().all(|c| c.logit.is_finite()), "off at the default");
    }

    #[test]
    fn typical_prefers_average_surprise() {
        // Probabilities 0.5, 0.25, 0.125, 0.125: entropy 1.75 bits. Surprises are 1, 2, 3, 3 bits, so
        // the 0.25 token (2 bits) is closest to the entropy and is kept first.
        let mut c = candidates(&[0.5f32.ln(), 0.25f32.ln(), 0.125f32.ln(), 0.125f32.ln()]);
        typical(&mut c, 0.2);
        assert_eq!(c.iter().map(|c| c.id).collect::<Vec<_>>(), [1]);
        let mut c = candidates(&[0.5f32.ln(), 0.25f32.ln(), 0.125f32.ln(), 0.125f32.ln()]);
        typical(&mut c, 0.6);
        assert_eq!(c.iter().map(|c| c.id).collect::<Vec<_>>(), [1, 0]);
    }

    #[test]
    fn dynamic_temperature_follows_entropy() {
        // Equal logits: entropy is at its maximum, so the temperature is t + range = 2, halving logits.
        let mut c = candidates(&[2.0, 2.0, 2.0]);
        temperature_ext(&mut c, 1.0, 1.0, 1.0);
        assert!(c.iter().all(|c| (c.logit - 1.0).abs() < 1e-6));
        // No range: plain temperature.
        let mut c = candidates(&[2.0, 4.0]);
        temperature_ext(&mut c, 2.0, 0.0, 1.0);
        assert_eq!(c.iter().map(|c| c.logit).collect::<Vec<_>>(), [1.0, 2.0]);
    }

    #[test]
    fn mirostat_v2_moves_mu_towards_the_target() {
        let params = SamplerParams { mirostat: 2, temperature: 1.0, ..SamplerParams::default() };
        let mut s = Sampler::new(params);
        assert_eq!(s.mirostat_mu, 10.0, "mu starts at 2 * tau");
        // One overwhelmingly likely token: surprise near 0 bits, below tau = 5, so mu rises by about
        // eta * tau = 0.5.
        assert_eq!(s.sample(&[50.0, 0.0, 0.0]), 0);
        assert!((s.mirostat_mu - 10.5).abs() < 1e-3);
        s.reset();
        assert_eq!(s.mirostat_mu, 10.0);
        // Version 1 runs and picks a valid token too.
        let mut s = Sampler::new(SamplerParams { mirostat: 1, temperature: 1.0, ..SamplerParams::default() });
        assert!(s.sample(&[3.0, 2.0, 1.0, 0.0]) < 4);
        assert!(SamplerParams { mirostat: 3, ..SamplerParams::default() }.validate().is_err());
    }

    #[test]
    fn adaptive_p_aims_at_the_target_probability() {
        // Target 0.2 with fresh state: the token with probability 0.2 gets the highest new logit, so
        // it is drawn most often, though the plain draw would favour the 0.7 token.
        let logits = [0.7f32.ln(), 0.2f32.ln(), 0.1f32.ln()];
        let mut sequence = SamplerParams::default().sequence;
        sequence.push(SamplerKind::AdaptiveP);
        let params = SamplerParams {
            sequence,
            adaptive_target: 0.2,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            temperature: 1.0,
            seed: 3,
            ..SamplerParams::default()
        };
        let mut s = Sampler::new(params);
        let mut counts = [0; 3];
        for _ in 0..300 {
            // Not accepted, so the state stays fresh and every draw sees the same target.
            counts[s.sample(&logits) as usize] += 1;
        }
        assert!(counts[1] > counts[0] && counts[1] > counts[2], "{counts:?}");
        // Accepting the drawn token updates the running average: the old sum (0.2 / 0.1 = 2) decays by
        // 0.9 and the token's original probability is added. Drawing the 0.2 token leaves it at 2, the
        // steady state; any other token moves it.
        let t = s.sample(&logits);
        s.accept(t);
        let original = [0.7, 0.2, 0.1][t as usize];
        assert!((s.adaptive.weighted_sum - (1.8 + original)).abs() < 1e-4);
        assert!(s.adaptive.pending.is_none());
    }

    #[test]
    fn seeded_draws_repeat() {
        let logits = [1.0, 1.0, 1.0, 1.0];
        let draws = |seed| {
            let mut s =
                Sampler::new(SamplerParams { seed, top_k: 0, top_p: 1.0, min_p: 0.0, ..SamplerParams::default() });
            (0..20).map(|_| s.sample(&logits)).collect::<Vec<_>>()
        };
        assert_eq!(draws(7), draws(7));
        assert_ne!(draws(7), draws(8));
    }

    /// Not a check: what one sample costs over a large vocabulary.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_a_sample() {
        let logits: Vec<f32> =
            (0..151_936u32).map(|i| ((i.wrapping_mul(2_654_435_761) >> 8) % 4000) as f32 / 200.0).collect();
        // The same with most logits far below the highest, as a model's are.
        let peaked: Vec<f32> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                let r = (i as u32).wrapping_mul(2_246_822_519);
                (r.to_le_bytes().iter().map(|&b| f32::from(b)).sum::<f32>() - 510.0) / 20.0 + l / 100.0
            })
            .collect();
        for (name, params, logits) in [
            ("default", SamplerParams::default(), &logits),
            ("greedy", SamplerParams { temperature: 0.0, ..SamplerParams::default() }, &logits),
            ("top_k off, logits spread evenly", SamplerParams { top_k: 0, ..SamplerParams::default() }, &logits),
            ("top_k off, logits as a model's", SamplerParams { top_k: 0, ..SamplerParams::default() }, &peaked),
        ] {
            let mut s = Sampler::new(params);
            let reps = 200;
            let t = std::time::Instant::now();
            for i in 0..reps {
                let tok = s.sample(logits);
                s.accept(tok + i % 3);
            }
            eprintln!("{name}: {:.0} us per sample", t.elapsed().as_secs_f64() / reps as f64 * 1e6);
        }
    }

    /// The default seed differs each time a default is made, so replies vary unless a seed is given.
    #[test]
    fn the_default_seed_is_new_each_time() {
        let seeds: std::collections::HashSet<u64> = (0..1000).map(|_| SamplerParams::default().seed).collect();
        assert_eq!(seeds.len(), 1000);
    }

    /// Above `SCAN_K` the top-k candidates are selected rather than scanned for: the same candidates in the same
    /// order, with ties, NaNs and penalised tokens, for k small and large; and k near the vocabulary's size takes
    /// milliseconds, not seconds.
    #[test]
    fn top_k_by_selection_is_the_scan() {
        let n = 5_000;
        let mut x: u64 = 0x9e37_79b9;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // Few distinct values, so that many logits tie; a NaN and infinities among them.
        let mut logits: Vec<f32> = (0..n).map(|_| (next() % 50) as f32 / 4.0).collect();
        logits[17] = f32::NAN;
        logits[99] = f32::INFINITY;
        logits[100] = f32::NEG_INFINITY;
        let mut s = Sampler::new(SamplerParams { penalty_repeat: 1.3, penalty_last_n: 64, ..SamplerParams::default() });
        for _ in 0..40 {
            s.accept((next() % n as u64) as u32);
        }
        // Ids and bit patterns: a NaN equals itself here.
        let bits = |list: Vec<Candidate>| list.iter().map(|c| (c.id, c.logit.to_bits())).collect::<Vec<_>>();
        for k in [1, 2, 39, 40, 41, 300, 1000, 4_999, 5_000] {
            let (scanned, selected) = (s.top_k_scan_up_to(&logits, k, usize::MAX), s.top_k_scan_up_to(&logits, k, 0));
            assert_eq!(bits(scanned), bits(selected), "k {k}");
        }
        let big: Vec<f32> = (0..152_000).map(|i| i as f32 * 1e-4).collect();
        let started = std::time::Instant::now();
        assert_eq!(s.top_k_scan(&big, 151_999).len(), 151_999);
        assert!(started.elapsed() < std::time::Duration::from_secs(1), "{:?}", started.elapsed());
    }
}
