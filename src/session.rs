//! # A chat session
//!
//! Ties the pieces together: a model, its tokenizer, its chat template, a sampler and a KV cache, plus
//! the conversation so far. tensrun's REPL is a thin loop around [`Session::reply`].
//!
//! ```text
//!   user text -> messages -> chat template -> tokens -+- already in the KV cache? reuse them
//!                                                    +- the rest: model.forward -> logits
//!   logits -> sampler -> token -> (stream its text) -> model.forward -> ... until end of turn
//! ```
//!
//! A model is a GGUF file, which carries its tokenizer, chat template and sampler defaults in its
//! metadata, or a Hugging Face directory, where those are separate files ([`Session::open`]).
//!
//! ## Re-rendering and the cache
//!
//! Each turn renders the *whole* conversation through the template again, because templates may
//! change earlier text as the conversation grows (some only add a system prompt when there is one).
//! The KV cache keeps the tokens of the previous render, so only the tokens after the longest common
//! prefix are run. In practice that is the new user message and the assistant header.
//!
//! ## BOS and EOS around the rendered text
//!
//! The rendered text is tokenised with special-token parsing on. Who places BOS depends on where the model was
//! loaded from ([`Session::chat_tokens`]):
//!
//! ```text
//!   a Hugging Face directory   the template alone, as transformers does
//!   a GGUF file                the vocabulary: a BOS the template wrote is taken off, and
//!                              the text is tokenised with the vocabulary's own BOS (and EOS) added
//! ```
//!
//! The two differ only for a template that writes no BOS on a vocabulary that adds one (TinyLlama's GGUF).

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::chat::request as chat_request;
use crate::chat::{ChatTemplate, Message, SpecialTokens};
use crate::error::{Error, Result};
use serde_json::Value;

use crate::formats::hf_dir::HfDirectory;
use crate::formats::{self, policy::ReadOptions};
use crate::grammar::{Grammar, Matcher, Vocabulary};
#[cfg(feature = "cuda")]
use crate::model::ReadByBlock;
use crate::model::{Logits, Model, config::ModelConfig, hf_checkpoint::HfCheckpoint, kv_cache::KvCache};
use crate::sampling::{Sampler, SamplerParams, UserSet};
use crate::tokenizer::{StreamDecoder, Tokenizer, gguf::GgufTokenizer, hf::HfTokenizer, hf_sidecars};
use crate::vision::{Projector, image::Image};

/// A grammar's error as tenslib's: [`Error::Grammar`], with tensgrammar's message.
fn grammar_error(e: crate::grammar::Error) -> Error {
    Error::Grammar { detail: e.to_string() }
}

mod pictures;
pub(crate) mod prompt_store;

/// How many prompt tokens are run through the model at once on the CPU, and at least on a GPU.
///
/// DECISION: 256 keeps the activation buffers small (a few megabytes for the models supported) while
/// giving each weight row enough tokens to amortise its dequantisation.
pub const PROMPT_BATCH: usize = 256;

/// How many prompt tokens are run through the model at once when the whole pass is on a GPU, at most.
///
/// DECISION: 1024, where the working memory allows (384 MiB, about half of what `kernels::cuda` keeps free
/// of weights; fewer tokens at a time for wide models and long contexts). On a GPU a call costs
/// little more for more tokens until its launches fill the card, and every call pays for its small launches
/// again: a prompt of about 500 tokens in one call instead of three is read 1.1 to 1.4 times faster. The results
/// are the same however a prompt is cut in the exact mode; in the fast mode they differ a little with the cut
/// (docs/modes.md).
pub const PROMPT_BATCH_GPU: usize = 1024;

/// The working memory a call of the GPU pass may take for a prompt, about: activations of every step for
/// each token, and the attention scores of each token for every cached token it sees. Half of what
/// `kernels::cuda` keeps free of weights.
pub(crate) const PROMPT_WORKING_BYTES: usize = 384 << 20;
// The GPU keeps that much free of weights for it (`kernels::cuda::WORKING_BYTES`, defined with the GPU's budget).
#[cfg(feature = "cuda")]
const _: () = assert!(PROMPT_WORKING_BYTES == crate::kernels::cuda::WORKING_BYTES);

/// Settings for opening a session. [`Default`] gives strict reading, the model's context (capped), the
/// sampler defaults of [`SamplerParams`], the model's own chat template and the fast mode.
#[derive(Debug, Clone)]
pub struct SessionOptions {
    /// How to read the model file.
    pub read: ReadOptions,
    /// The files of a GGUF model split into parts, in order, the first being the path opened, when a store names
    /// them otherwise (Ollama's blobs); empty finds the parts by their
    /// `-00001-of-0000N.gguf` names ([`crate::formats::gguf::join_parts`]).
    pub parts: Vec<std::path::PathBuf>,
    /// Context length in tokens; `None` uses the model's training context, capped at 8192, and on a GPU
    /// makes it smaller (to no less than [`MIN_FITTED_CTX`]) when that lets the whole model and its cache
    /// fit there; a warning says so. A context given here is kept as it is.
    pub n_ctx: Option<usize>,
    /// Sampling settings given by the user.
    pub sampling: SamplerParams,
    /// Which sampling settings the user gave explicitly (the file's defaults fill the others).
    pub user_set: UserSet,
    /// A chat template to use instead of the model's own.
    pub chat_template: Option<String>,
    /// The model's projector file (its vision tower), for requests with pictures
    /// ([`Request::images`]); `None` for a session that takes text only.
    pub projector: Option<std::path::PathBuf>,
    /// Whose rule sizes the pictures ([`crate::vision::SizeRule`]). `None` follows where the model comes from:
    /// the publisher's settings for a model read from its Hugging Face directory, the projector-file rule for a
    /// GGUF file.
    pub picture_sizes: Option<crate::vision::SizeRule>,
    /// Where the model's matrix products are computed.
    pub device: DeviceChoice,
    /// The most GPU memory to give to weights, in bytes; `None` uses what is free on the GPU, less
    /// a reserve for working memory. Weights beyond the limit stay on the CPU.
    pub gpu_weight_bytes: Option<u64>,
    /// The GPU memory for stores of experts, for a mixture of experts too large for the GPU ([`ExpertStore`]).
    pub expert_store: ExpertStore,
    /// Fast (the default) or exact products ([`crate::model::Precision`]). The fast mode rounds the activations to
    /// 8-bit blocks before each product with quantised weights; the exact mode gives the same bits on every device
    /// and however the model is split between them, with prompts several times slower on a GPU.
    pub precision: crate::model::Precision,
    /// The 4-bit prompt mode on top of the fast mode ([`crate::model::Model::set_fp4_prompts`]): prompts read with
    /// 4-bit activations where the weights are NVFP4 or MXFP4 and the GPU is of the RTX 50 series; a warning says when it cannot
    /// apply. False by default.
    pub fp4_prompts: bool,
    /// A smaller model of the same vocabulary that proposes tokens for this one to check, several in one call
    /// (speculative decoding, [`Session::reply`]); `None` generates a token a call.
    pub draft: Option<DraftOptions>,
    /// Prompt lookup: proposals for the model to check, several in one call as a draft model's, taken from the
    /// conversation itself (the tokens that followed the last time its latest few tokens appeared), up to this many at
    /// a time ([`LOOKUP_TOKENS`] is a good choice). `None` does not look. A draft model, where there is one, proposes
    /// instead. The reply is the same token for token in the exact mode, as with a draft.
    pub lookup: Option<usize>,
    /// Drafting with the model's own MTP block (Qwen 3.5 and 3.6 files that keep it), up to this many
    /// proposals at a time ([`MTP_TOKENS`] is a good choice). `None` does not. The
    /// reply is the model's own, as with a draft model; a draft model, where there is one, proposes instead.
    pub mtp: Option<usize>,
    /// How the KV cache stores K and V: F16 by default. A quantised
    /// type (Q8_0 about half the memory, Q4_0 about a quarter) holds a longer context in the same GPU memory, at a small
    /// cost in quality. It is taken in the fast mode only, with the whole model
    /// on the GPU, heads that are a multiple of 32 values and no latent attention; elsewhere the cache is F16, with a
    /// warning.
    pub cache_types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    /// Whether [`SessionOptions::cache_types`] is a preference rather than a request: where the types cannot be taken
    /// (the exact mode, a model that does not run wholly on the GPU, ...) the cache is F16 without a warning. For a
    /// program whose default is a quantised cache; false by default.
    pub cache_types_preferred: bool,
    /// Whether a reply held to a grammar (a tool call, a JSON schema, a GBNF grammar) has the text its grammar leaves
    /// little choice about proposed for the model to check, as a draft's tokens are checked: keys, punctuation, a
    /// tool's name once its first letters are written. The reply is the model's own either way. Taken where
    /// proposals are checked at all (a draft model, an MTP head or prompt lookup); true by default.
    pub grammar_drafts: bool,
    /// Whether a draft table ([`crate::draft_table`]) proposes where prompt lookup has nothing to propose: the model
    /// file's own, or a `.tdt` file beside it or named in [`SessionOptions::draft_table`]. The reply is the model's
    /// own either way. Taken in the fast mode where prompt lookup is (not in the exact mode); true by default.
    pub draft_tables: bool,
    /// A draft table file (`.tdt`) to use before the model's own; one for another model is passed over.
    pub draft_table: Option<std::path::PathBuf>,
    /// A draft table learnt from use: the `.tdt` file the model's replies are added to as they are written (read at
    /// the start where it is there, written in the background as it grows and when the session ends, readable by the
    /// user alone). It proposes as [`SessionOptions::draft_tables`] says, before the model's own table, from contexts
    /// seen at least twice. It holds a summary of the replies (which token followed which few tokens, and how often),
    /// so it says something of what was written: off (`None`) by default.
    pub learn_drafts: Option<std::path::PathBuf>,
    /// The most bytes of CPU memory kept for conversations the cache has moved on from (a prompt cache): when a
    /// request leaves a long part of the cached conversation behind, that conversation's keys and values are kept,
    /// and a later request that begins as it does starts from them instead of reading its prompt again. For a
    /// server that alternates between conversations (an agent's sessions, its tasks). 0, the default, keeps none.
    /// Taken for models whose cache holds keys and values only, without pictures and without an MTP head.
    pub prompt_cache_bytes: usize,
    /// A directory for the prompt cache's copy on disk (a module of its own, `prompt_store`): a prompt's beginning
    /// seen a second time is written there, in the background, and a later session's prompt that begins with it
    /// starts from it. `None`, the default, keeps nothing on disk. Taken where the prompt cache is (above), with or
    /// without its memory budget.
    pub prompt_cache_dir: Option<std::path::PathBuf>,
    /// The most bytes the files under [`SessionOptions::prompt_cache_dir`] take, every model's together; beyond it the
    /// least recently used go.
    pub prompt_cache_disk_bytes: u64,
    /// What the files on disk are kept for: the caller's description of the model (its file, its version), to which
    /// the session adds how it runs (its mode, cache types, device, context). Two sessions with the same description
    /// share their files; the description must change wherever the model's keys and values would.
    pub prompt_cache_identity: String,
    /// Told how far loading has got while [`Session::open`] loads the model's weights (and the draft's), for a
    /// progress display; `None` tells nothing.
    pub progress: Option<Progress>,
}

impl Default for SessionOptions {
    /// The fast mode, and every other setting at its own default.
    fn default() -> Self {
        SessionOptions {
            read: Default::default(),
            parts: Default::default(),
            n_ctx: Default::default(),
            sampling: Default::default(),
            user_set: Default::default(),
            chat_template: Default::default(),
            projector: Default::default(),
            picture_sizes: Default::default(),
            device: Default::default(),
            gpu_weight_bytes: Default::default(),
            expert_store: Default::default(),
            precision: crate::model::Precision::Fast,
            fp4_prompts: false,
            draft: Default::default(),
            lookup: Default::default(),
            mtp: Default::default(),
            cache_types: Default::default(),
            cache_types_preferred: false,
            grammar_drafts: true,
            draft_tables: true,
            draft_table: None,
            learn_drafts: None,
            prompt_cache_bytes: 0,
            prompt_cache_dir: None,
            prompt_cache_disk_bytes: 0,
            prompt_cache_identity: String::new(),
            progress: Default::default(),
        }
    }
}

/// How far [`Session::open`] has got loading a model's weights, given to [`SessionOptions::progress`] after each
/// step: a matrix copied to a GPU, or a part of the weights that stay in CPU memory read in from the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoadProgress {
    /// True while the draft model ([`SessionOptions::draft`]) loads, which it does before the model itself.
    pub draft: bool,
    /// Where the weights of this step went: a GPU's memory (`cuda:N`), or the CPU's.
    pub to: tensmem::DeviceId,
    /// The bytes of this step.
    pub bytes: u64,
    /// The bytes of the model's weights loaded so far, in either memory, this step's included.
    pub done: u64,
    /// The bytes of all the model's weight matrices: `done` reaches it when loading ends.
    pub total: u64,
}

/// Where a session's memory is ([`Session::memory`]), in bytes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct MemoryUse {
    /// The model's.
    pub model: ModelMemory,
    /// The draft model's, when there is one ([`SessionOptions::draft`]).
    pub draft: Option<ModelMemory>,
    /// The GPU the session runs on, if any, as a whole.
    pub gpu: Option<GpuMemory>,
}

/// Where one model's weight matrices and cache are ([`MemoryUse`]). The embedding table, read a row at a time from
/// the file, is not counted.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ModelMemory {
    /// Weight matrices placed on the GPU.
    pub weights_gpu: u64,
    /// Weight matrices in CPU memory: computed by the CPU, or copied to the GPU for each use.
    pub weights_cpu: u64,
    /// Of `weights_cpu`, those copied to the GPU for each use (streamed).
    pub weights_streamed: u64,
    /// The KV cache and any recurrent state, at the session's context.
    pub cache: u64,
    /// Whether the cache is on the GPU.
    pub cache_on_gpu: bool,
}

/// A GPU's memory, as this program uses it and as the driver reports it ([`MemoryUse::gpu`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuMemory {
    /// Which GPU.
    pub device: tensmem::DeviceId,
    /// Its name.
    pub name: String,
    /// Lasting memory of this program's sessions on it: weights, caches and the GPU pass's small tensors.
    pub lasting: u64,
    /// Working memory held for later, so that another program cannot take it.
    pub held: u64,
    /// Working buffers: in use, and kept for reuse.
    pub pools: u64,
    /// The GPU's memory, as the driver says.
    pub total: Option<u64>,
    /// What is free on it now, to every program, as the driver says.
    pub free: Option<u64>,
}

/// A function given each [`LoadProgress`] ([`SessionOptions::progress`]).
#[derive(Clone)]
#[non_exhaustive]
pub struct Progress {
    report: std::sync::Arc<dyn Fn(LoadProgress) + Send + Sync>,
    /// Set on the copy that loads the draft model.
    draft: bool,
}

impl Progress {
    /// Calls `report` with each step of loading.
    pub fn new(report: impl Fn(LoadProgress) + Send + Sync + 'static) -> Self {
        Progress { report: std::sync::Arc::new(report), draft: false }
    }

    /// The same function, for the draft model's loading.
    fn for_draft(&self) -> Self {
        Progress { report: std::sync::Arc::clone(&self.report), draft: true }
    }
}

impl std::fmt::Debug for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Progress").field("draft", &self.draft).finish_non_exhaustive()
    }
}

/// Counts a model's loaded bytes for [`SessionOptions::progress`].
struct Loading<'a> {
    progress: Option<&'a Progress>,
    done: u64,
    total: u64,
}

impl Loading<'_> {
    /// `bytes` more loaded, into `to`'s memory.
    fn add(&mut self, to: tensmem::DeviceId, bytes: u64) {
        self.done = (self.done + bytes).min(self.total);
        if let Some(p) = self.progress {
            (p.report)(LoadProgress { draft: p.draft, to, bytes, done: self.done, total: self.total });
        }
    }
}

/// A draft model for speculative decoding ([`SessionOptions::draft`]).
///
/// The options and their defaults are tensrun's own (a draft model or prompt lookup, and the number of
/// proposals).
///
/// The draft proposes up to `max_tokens` tokens, each its most likely; the session's model runs them in one
/// call, and its sampler draws each position's token from the session model's logits in order, exactly as it
/// would without a draft, keeping proposals while they are what it draws. So the reply is the one the model
/// gives alone, token for token, in the exact mode (whose logits do not depend on the tokens run together,
/// `Model::forward_logits_last`), whatever the sampling settings; only the time differs. In the fast mode the
/// products can differ a little with the tokens run together, so a reply can part from the one without a draft where two tokens
/// are nearly tied. A model larger than the GPU also has less room beside the draft: a few more of its matrices are computed by
/// the CPU, which rounds differently (the same [`SessionOptions::gpu_weight_bytes`] for both places them alike).
///
/// A model or draft with a recurrent state (Qwen3.5, LFM2) keeps its states after each token of a check in GPU
/// memory, and goes back to the state after the tokens kept (`KvCache::rewind`).
///
/// Not used, with a warning, for a mixture of experts whose experts do not all fit on the GPU beside the draft (checking
/// proposals reads more experts on the CPU, which can halve the speed); in the
/// exact mode, a model whose products would run partly or wholly on the CPU (its exact products of several
/// tokens cost about as much as each alone); a draft with another vocabulary (more than 128 ids more or fewer, or
/// more than 1% of the shared ids another token); a draft of more than a quarter of the model's weights (its
/// steps cost what it saves); or a draft that does not fit wholly on the GPU the model uses.
#[derive(Debug, Clone)]
pub struct DraftOptions {
    /// The draft model: a GGUF file or a Hugging Face directory.
    pub path: std::path::PathBuf,
    /// Its parts, as [`SessionOptions::parts`].
    pub parts: Vec<std::path::PathBuf>,
    /// The most tokens proposed at a time.
    ///
    /// DECISION: [`DRAFT_TOKENS`] by default. On essays of a few hundred tokens, 3 proposals at most is as fast as
    /// 2 or faster, and 4 is slower than either: more proposals are refused more often, and each costs the draft
    /// a step and the model a token's products. With a fitting draft, generation is 20 to 60% faster than
    /// without.
    pub max_tokens: usize,
}

/// The default of [`DraftOptions::max_tokens`].
pub const DRAFT_TOKENS: usize = 3;

/// A prompt cache's conversations: keys and values of conversations the session's cache moved on from, in CPU
/// memory, within a budget, the least recently used dropped first ([`SessionOptions::prompt_cache_bytes`]).
#[derive(Debug, Default)]
struct PromptCache {
    budget: usize,
    entries: Vec<PromptEntry>,
    clock: u64,
}

#[derive(Debug)]
struct PromptEntry {
    tokens: Vec<u32>,
    saved: crate::model::kv_cache::SavedPrefix,
    used: u64,
}

impl PromptCache {
    fn new(budget: usize) -> Self {
        PromptCache { budget, ..PromptCache::default() }
    }

    /// Whether an entry holds `tokens` (or more after them) already.
    fn holds(&self, tokens: &[u32]) -> bool {
        self.entries.iter().any(|e| e.tokens.len() >= tokens.len() && e.tokens[..tokens.len()] == *tokens)
    }

    /// The entry that shares the longest start with `prompt`, and how long that start is (at most the prompt
    /// less one token, which must be run for its logits).
    fn best(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        let limit = prompt.len().saturating_sub(1);
        self.entries
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(limit)))
            .max_by_key(|&(_, n)| n)
    }

    fn add(&mut self, tokens: Vec<u32>, saved: crate::model::kv_cache::SavedPrefix) {
        if saved.bytes() > self.budget {
            return;
        }
        // An entry this one begins with adds nothing beside it.
        self.entries.retain(|e| !(e.tokens.len() <= tokens.len() && tokens[..e.tokens.len()] == *e.tokens));
        self.clock += 1;
        self.entries.push(PromptEntry { tokens, saved, used: self.clock });
        while self.entries.iter().map(|e| e.saved.bytes()).sum::<usize>() > self.budget {
            let oldest = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i);
            match oldest {
                Some(i) => drop(self.entries.swap_remove(i)),
                None => break,
            }
        }
    }

    fn take(&mut self, index: usize) -> PromptEntry {
        self.entries.swap_remove(index)
    }

    /// An entry taken with [`PromptCache::take`], back, as just used.
    fn put_back(&mut self, mut entry: PromptEntry) {
        self.clock += 1;
        entry.used = self.clock;
        self.entries.push(entry);
    }
}

/// The least a cached conversation must leave behind to be kept, and the least more of a prompt a kept one must hold
/// than the cache does to be put back: below these, reading the tokens costs about what keeping or copying them
/// would.
const PROMPT_CACHE_LEAST: usize = 1024;
const PROMPT_CACHE_GAIN: usize = 512;

/// The most tokens a grammar proposes at a time (`Session::grammar_proposals`), the characters it walks for them,
/// and the tokens before them read for the model's own choices among a few characters.
const GRAMMAR_DRAFT_MOST: usize = DRAFT_MOST;
const GRAMMAR_DRAFT_CHARS: usize = 96;
const GRAMMAR_DRAFT_CONTEXT: usize = 512;

/// The most tokens prompt lookup proposes at a time, and by default ([`SessionOptions::lookup`]). The exact mode takes
/// [`DRAFT_MOST`] at most.
// DECISION: 48 in the fast mode, all at once after a long match (LOOKUP_LONG). Giving text back with a change (three edits of
// about 350 tokens each, RTX 5060 Ti, tokens a second with runs up to 14, up to 48, and up to 48 with the long match):
// Llama-3.1-8B 209, 248 and 346; gemma-4-26B IQ4_XS 259, 299 and 440. Questions the same within 0.5%, documents within 1%. Runs of 63
// and 96 gave 1 to 13% more; a check of 64 tokens and more keeps no recurrent state after each token (`KvCache::rewind`).
pub const LOOKUP_TOKENS: usize = 48;

/// After this many tokens of the conversation's end that occurred before in the same order, prompt lookup proposes as many as it
/// may at once: a run that long is text being copied. (After 8 edits were 1 to 8% faster and documents up to 1% slower.)
const LOOKUP_LONG: usize = 12;

/// The most tokens a draft table proposes at a time ([`SessionOptions::draft_tables`]).
pub const DRAFT_TABLE_MOST: usize = 2;
/// The least share of a context's sightings its token must have had for a draft table to propose it.
pub const DRAFT_TABLE_SHARE: f64 = 0.3;

/// The draft table's settings: [`DRAFT_TABLE_MOST`] and [`DRAFT_TABLE_SHARE`], or `TENSLIB_DRAFT_TABLE_MOST` and
/// `TENSLIB_DRAFT_TABLE_SHARE` where they are set (for measuring others); and `TENSLIB_DRAFT_TABLE_PRODUCT`, the least
/// product of a draft's shares (none by default: `DraftTable::propose_chained`).
fn draft_table_settings() -> (usize, f64, f64) {
    static SETTINGS: std::sync::OnceLock<(usize, f64, f64)> = std::sync::OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let most = std::env::var("TENSLIB_DRAFT_TABLE_MOST").ok().and_then(|v| v.parse().ok());
        let share = std::env::var("TENSLIB_DRAFT_TABLE_SHARE").ok().and_then(|v| v.parse().ok());
        let product = std::env::var("TENSLIB_DRAFT_TABLE_PRODUCT").ok().and_then(|v| v.parse().ok());
        (most.unwrap_or(DRAFT_TABLE_MOST), share.unwrap_or(DRAFT_TABLE_SHARE), product.unwrap_or(0.0))
    })
}

/// Whether `TENSLIB_DRAFT_TABLES=0` turns draft tables off (for measuring with and without one).
fn draft_tables_off() -> bool {
    std::env::var("TENSLIB_DRAFT_TABLES").is_ok_and(|v| v == "0")
}

/// Prompt lookup's n-grams: the longest run of the conversation's last tokens looked for first, down to the shortest.
///
/// DECISION: runs of 4 down to 3 tokens, and one proposal after a check that refused any, doubled after each check that
/// kept them all (up to [`SessionOptions::lookup`]). On a reply that repeats little (an essay) this costs at most a few
/// percent; on one that repeats the conversation (a module returned with one name changed) generation is two to three
/// times faster. Runs of 2 tokens and a start of 2 or more proposals were rejected: they cost the essay up to 5% for
/// little more on the edit, since a run of 2 is often a common phrase, and the proposals after it are refused.
const LOOKUP_LONGEST: usize = 4;
const LOOKUP_SHORTEST: usize = 3;
/// Prompt lookup's first proposal run, and its length again after a check that refused any (see [`LOOKUP_SHORTEST`]).
const LOOKUP_START: usize = 1;

/// The most tokens a draft proposes at a time, whatever [`DraftOptions::max_tokens`] asks: a check then stays a call
/// of a few tokens (fewer than 16, whose products each token's bits do not depend on the others'; fewer than 64,
/// below which a recurrent state is updated token by token and kept after each, `KvCache::rewind`).
pub const DRAFT_MOST: usize = 14;

/// A good number of proposals for an MTP head ([`SessionOptions::mtp`]).
// UPSTREAM llama.cpp f6d944f6d5d3 common/common.h common_params_speculative_draft: n_max = 3
pub const MTP_TOKENS: usize = 3;

/// Drafting with the model's MTP block ([`SessionOptions::mtp`]): the head, its cache, the tokens that cache holds,
/// and the model's hidden state (after the final norm) of every position the session has run, which the head reads.
///
/// The head runs in a context of its own on the same model, with its own KV cache as long as the
/// model's context. The model gives its final hidden state (after `output_norm`) at every position, and the head
/// catches up on every token the model ran: the token at position p is run in the head with the model's hidden
/// state of position p - 1. The hidden states are kept for the whole conversation so that a cache taken back to a
/// shared prefix (the next reply) can catch up from there.
// UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_mtp
#[derive(Debug)]
struct MtpDraft {
    head: DraftHead,
    /// The model's hidden states, `n_embd` values for each position the session has run from `hidden_from` (from the
    /// start for an MTP block; an assistant reads the last call's alone).
    hidden: Vec<f32>,
    hidden_from: usize,
    max_tokens: usize,
}

/// The model's MTP block as a drafter: the head, its cache, and the tokens that cache holds, from the start.
#[derive(Debug)]
struct MtpBlock {
    head: crate::model::MtpHead,
    cache: KvCache,
    tokens: Vec<u32>,
}

/// What drafts from the model's hidden states ([`MtpDraft`]).
#[derive(Debug)]
enum DraftHead {
    /// The model's MTP block, with its own cache and the tokens that cache holds, from the start.
    Block(Box<MtpBlock>),
    /// A Gemma 4 assistant, which reads the model's own cache and keeps none.
    Assistant(Box<crate::model::Assistant>),
    /// A DFlash draft model (DSpark or DFlash2), which reads the model's features of every position (`KvCache::keep_features`),
    /// not its final hidden states alone, into a cache of its own.
    Dspark(Box<DsparkHead>),
}

/// A DFlash draft model and its cache.
#[derive(Debug)]
struct DsparkHead {
    draft: crate::model::Dflash,
    cache: crate::model::DflashCache,
}

/// A draft model's session and its settings ([`DraftOptions`]).
#[derive(Debug)]
struct Draft {
    session: Box<Session>,
    max_tokens: usize,
}

/// What GPU memory holds stores of experts, for a mixture of experts whose experts do not all fit on an NVIDIA GPU.
///
/// Such a model keeps some blocks' experts in CPU memory, and the CPU computes the ones a token chooses. A store
/// is GPU memory for some of a block's experts, taken from what whole blocks would use: the experts a reply is
/// using are kept there and computed by the GPU, and an expert it does not hold is computed by the CPU and then
/// takes the place of the one used longest ago. A reply chooses the same experts again and again, so most are
/// found there (gemma-4-26B Q4_K_M on a 16 GB GPU: 98 in 100, and a reply a third faster).
///
/// The exact mode's replies are the same with stores and without. In the fast mode a product's last bits follow
/// the device that computed it, as for any model split between the GPU and the CPU, so a reply can depend on what
/// the stores held when it began. A block with a store keeps all its experts in CPU memory, where a block held
/// whole on the GPU keeps none: stores take more CPU memory than whole blocks do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ExpertStore {
    /// The split between whole blocks and stores that is predicted to be fastest, within the CPU memory that is
    /// available when the model is opened.
    #[default]
    Auto,
    /// No stores: whole blocks on the GPU, the others' experts computed by the CPU.
    Off,
    /// This many bytes for the stores (as many as the experts' room on the GPU has, at most).
    Bytes(u64),
}

/// Where a model's matrix products are computed. The reply is the same on every device: the GPU
/// kernels return the bits of the CPU code (`kernels::cuda`).
///
/// Parsed from `auto`, `cpu`, `cuda` (the first GPU), `cuda:N` or `metal` (a Mac's GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceChoice {
    /// The GPU this build drives if the machine has one that can be used (the first NVIDIA GPU; on a Mac built for
    /// it, its own GPU); the CPU otherwise. A machine without a GPU is not told so.
    #[default]
    Auto,
    /// The CPU, also on a machine with a GPU.
    Cpu,
    /// The NVIDIA GPU with this ordinal. An error if it cannot be used.
    Cuda(u32),
    /// The Mac's GPU, through Metal (a build with the `metal` feature). An error if it cannot be used.
    Metal,
}

impl std::str::FromStr for DeviceChoice {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        if text.trim().eq_ignore_ascii_case("auto") {
            return Ok(DeviceChoice::Auto);
        }
        let device: tensmem::DeviceId = text.parse().map_err(|_| Error::Unsupported {
            path: Default::default(),
            detail: format!("{text:?} is not a device; give auto, cpu, cuda, cuda:N or metal"),
        })?;
        Ok(match device.kind() {
            tensmem::DeviceKind::Cuda => DeviceChoice::Cuda(device.ordinal()),
            tensmem::DeviceKind::Metal => DeviceChoice::Metal,
            _ => DeviceChoice::Cpu,
        })
    }
}

/// The default context cap when the user does not choose one.
///
/// DECISION: training contexts are often 32k to 128k tokens; allocating a KV cache that large up front
/// would waste memory for a typical chat. 8192 tokens is a long conversation. `SessionOptions::n_ctx` raises it.
pub const DEFAULT_CTX_CAP: usize = 8192;

/// The smallest context [`Session::open`] makes the default context into so that a model fits on the
/// GPU whole. Below this a chat would run out of room quickly, and the products-only path is the better
/// trade.
pub const MIN_FITTED_CTX: usize = 2048;

/// Statistics of one reply.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct ReplyStats {
    /// Prompt tokens run through the model (not counting reused cached tokens).
    pub prompt_tokens: usize,
    /// Seconds spent on them.
    pub prompt_seconds: f64,
    /// Tokens generated.
    pub generated_tokens: usize,
    /// Seconds spent generating.
    pub generate_seconds: f64,
    /// Tokens a draft model proposed ([`SessionOptions::draft`]); 0 without one.
    pub proposed_tokens: usize,
    /// Of those, the tokens the model drew too, kept without a call of their own.
    pub accepted_tokens: usize,
    /// Prompt tokens whose results the cache held already, from the turns or requests before.
    pub cached_tokens: usize,
}

/// What a [`Request`] generates from.
#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    /// A conversation, rendered with the model's chat template up to where the assistant's turn opens.
    Messages(Vec<Message>),
    /// Text as it is, with no template. `add_special` adds what the model's tokenizer adds to a plain text (a
    /// start token); special tokens written in the text are read as such.
    Text {
        /// The text.
        text: String,
        /// Whether the tokenizer adds its start (and end) tokens.
        add_special: bool,
    },
    /// A conversation already rendered with the model's chat template ([`chat_request::Prepared::prompt`]): it
    /// becomes tokens as a rendering of [`Input::Messages`] does.
    Rendered(String),
    /// Token ids as they are.
    Tokens(Vec<u32>),
}

/// A generation's grammar at work: where the text is in it, and for a lazy grammar what it waits for.
#[derive(Debug)]
struct Constraint {
    matcher: Matcher,
    vocabulary: Arc<Vocabulary>,
    /// `Some` while a lazy grammar has not woken.
    waiting: Option<Waiting>,
    /// Whether the grammar is lazy, woken or not.
    lazy: bool,
}

impl Constraint {
    /// Gives the grammar a generated token: a grammar at work moves on by it, a lazy one that waits keeps its
    /// text and wakes when a trigger matches.
    ///
    /// A lazy grammar starts out waiting: it masks no token and takes none, and keeps the text of every generated
    /// token. When one of its trigger patterns matches that text, it wakes and takes the tokens whose text overlaps
    /// the match, from the match's start on (of the first such token, only the part from the match's start).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp llama_grammar_accept_impl
    fn accept(&mut self, token: u32) -> Result<()> {
        let Some(waiting) = &mut self.waiting else {
            return self.matcher.accept(&self.vocabulary, token).map_err(grammar_error);
        };
        let piece = self.vocabulary.piece(token);
        let from = waiting.buffer.len();
        waiting.buffer.extend_from_slice(piece);
        waiting.tokens.push((token, from, from + piece.len()));
        if let Some(start) = waiting.triggered() {
            let waiting = self.waiting.take().expect("it was waiting");
            for (id, from, to) in waiting.tokens {
                if to > start {
                    self.matcher.accept_piece(id, &waiting.buffer[from.max(start)..to]).map_err(grammar_error)?;
                }
            }
        }
        Ok(())
    }
}

/// Where the generated text is with respect to the model's reasoning block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GateState {
    /// No block has begun.
    Idle,
    /// Inside the block, its tokens counted against the budget.
    Counting,
    /// The budget is spent inside a character: the block's end is forced once the character is whole.
    WaitingUtf8,
    /// The budget is spent: the tokens of the block's end are forced, one after another.
    Forcing,
    /// The block has ended.
    Done,
}

/// Follows the generated tokens into and out of the model's reasoning block, by the tokens of its tags, and ends
/// the block when its budget is spent. It is made for every lazy grammar too, with no budget, so that the grammar
/// does not wake inside the reasoning.
///
/// A start tag begins the block (again after a block that ended: some models reason more than once in a reply), and
/// the longest end tag that the tokens end with closes it. A budget counts the block's tokens; when it is spent, the
/// tokens of the first end tag are the only ones allowed, one after another. The tags are matched as the token
/// sequences their text tokenizes to.
// UPSTREAM llama.cpp f6d944f6d5d3 common/reasoning-budget.cpp common_reasoning_budget_accept,
// common_reasoning_budget_apply
#[derive(Debug)]
struct ReasoningGate {
    start: Vec<u32>,
    ends: Vec<Vec<u32>>,
    /// The tokens a spent budget forces: those of the first end tag.
    forced: Vec<u32>,
    /// How many tokens the block may have; `None` for any number.
    budget: Option<usize>,
    remaining: usize,
    /// The tokens seen outside the block since the last start tag, and inside it since the last end tag.
    outside: Vec<u32>,
    inside: Vec<u32>,
    state: GateState,
    force_pos: usize,
    /// Which end tag closed the block.
    end_match: Option<usize>,
    vocabulary: Arc<Vocabulary>,
}

impl ReasoningGate {
    fn new(start: Vec<u32>, ends: Vec<Vec<u32>>, budget: Option<usize>, vocabulary: Arc<Vocabulary>) -> Self {
        ReasoningGate {
            forced: ends.first().cloned().unwrap_or_default(),
            start,
            ends,
            budget,
            remaining: budget.unwrap_or(usize::MAX),
            outside: Vec::new(),
            inside: Vec::new(),
            state: GateState::Idle,
            force_pos: 0,
            end_match: None,
            vocabulary,
        }
    }

    /// The token that must come next, while the block's end is forced.
    fn forcing(&self) -> Option<u32> {
        (self.state == GateState::Forcing).then(|| self.forced.get(self.force_pos).copied()).flatten()
    }

    /// Whether a lazy grammar is applied now: outside the block.
    fn lets_lazy_grammar_apply(&self) -> bool {
        matches!(self.state, GateState::Idle | GateState::Done)
    }

    /// The block begins, if the tokens outside it now end with the start tag.
    fn begin_at_start_tag(&mut self, token: u32) {
        self.outside.push(token);
        if self.outside.ends_with(&self.start) {
            self.outside.clear();
            self.inside.clear();
            self.end_match = None;
            self.remaining = self.budget.unwrap_or(usize::MAX);
            (self.state, self.force_pos) =
                if self.remaining == 0 { (GateState::Forcing, 0) } else { (GateState::Counting, 0) };
        }
    }

    /// The end tag the tokens inside the block now end with, the longest of them.
    fn end_tag_at(&mut self, token: u32) -> Option<usize> {
        self.inside.push(token);
        let longest =
            (0..self.ends.len()).filter(|&i| self.inside.ends_with(&self.ends[i])).max_by_key(|&i| self.ends[i].len());
        if longest.is_some() {
            self.inside.clear();
        }
        longest
    }

    fn accept(&mut self, token: u32) {
        match self.state {
            GateState::Idle | GateState::Done => self.begin_at_start_tag(token),
            GateState::Counting | GateState::WaitingUtf8 => {
                if let Some(end) = self.end_tag_at(token) {
                    (self.state, self.end_match) = (GateState::Done, Some(end));
                    return;
                }
                // The end is not forced inside a character: a piece that stops within one is waited out.
                let whole = match std::str::from_utf8(self.vocabulary.piece(token)) {
                    Ok(_) => true,
                    Err(error) => error.error_len().is_some(),
                };
                if self.state == GateState::Counting {
                    self.remaining = self.remaining.saturating_sub(1);
                    if self.remaining > 0 {
                        return;
                    }
                }
                self.inside.clear();
                (self.state, self.force_pos) =
                    if whole { (GateState::Forcing, 0) } else { (GateState::WaitingUtf8, 0) };
            }
            GateState::Forcing => {
                // The model may write the end tag itself while the gate is still forcing it (a template that
                // closes the reasoning at once, `<think></think>`): forcing stops there, as llama.cpp's does.
                let end = self.end_tag_at(token);
                self.force_pos += 1;
                if end.is_some() || self.force_pos >= self.forced.len() {
                    (self.state, self.end_match) = (GateState::Done, end);
                }
            }
        }
    }
}

/// A lazy grammar before its trigger.
#[derive(Debug)]
struct Waiting {
    patterns: Vec<(String, fancy_regex::Regex)>,
    /// The text of every token generated so far.
    buffer: Vec<u8>,
    /// Each token with where its text stands in the buffer.
    tokens: Vec<(u32, usize, usize)>,
}

impl Waiting {
    /// Where the text that the grammar holds starts, once a trigger matches the buffer: the start of the
    /// pattern's first group that matched anything, else of its whole match.
    ///
    /// A pattern written from `^` to `$` must match the whole text; any other is searched for.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-grammar.cpp llama_grammar_trigger_pattern::find
    fn triggered(&self) -> Option<usize> {
        // The text as far as it is whole characters: a marker cannot begin inside one.
        let text = match std::str::from_utf8(&self.buffer) {
            Ok(text) => text,
            Err(error) => std::str::from_utf8(&self.buffer[..error.valid_up_to()]).unwrap_or_default(),
        };
        for (pattern, regex) in &self.patterns {
            let Ok(Some(captures)) = regex.captures(text) else { continue };
            let whole = captures.get(0).expect("group 0 is the match");
            if pattern.starts_with('^') && pattern.ends_with('$') && whole.range() != (0..text.len()) {
                continue;
            }
            let group = (1..captures.len()).filter_map(|i| captures.get(i)).find(|group| !group.as_str().is_empty());
            return Some(group.map_or(whole.start(), |group| group.start()));
        }
        None
    }
}

/// One request to generate ([`Session::generate`]): what a server takes for each call, where
/// [`Session::reply`] continues one conversation. Made with [`Request::new`], then its fields set.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Request {
    /// What to generate from.
    pub input: Input,
    /// Sampler settings for this request alone: a sampler of its own, started from the settings' seed and given
    /// the whole prompt (the sampler is reset, then takes every prompt
    /// token, those the cache held too). `None` uses the session's sampler, which goes on from the replies before
    /// it, as [`Session::reply`] does.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/server/server-context.cpp server_slot::init_sampler
    pub sampling: Option<SamplerParams>,
    /// The most tokens to generate; `None` goes on to the end of the turn or of the context.
    pub max_tokens: Option<usize>,
    /// Texts that end the generation when they appear in it: the reply stops before the first to appear, which is
    /// not part of it. Text that may be the start of one is held back until it is known.
    pub stop: Vec<String>,
    /// More variables for the chat template of an [`Input::Messages`] request to read, such as `enable_thinking`
    /// ([`ChatTemplate::render_with`]).
    pub template_variables: serde_json::Map<String, Value>,
    /// A grammar the generated text must follow ([`crate::grammar`]): at each position only the tokens it allows
    /// are drawn, and the generation ends only where the grammar is complete (or at a limit, a stop text or a
    /// cancellation, which can leave the text unfinished). Made with [`Grammar::parse`], with
    /// [`Session::tokenizer`] if it names tokens, or from a JSON schema with [`Grammar::from_json_schema`].
    pub grammar: Option<Arc<Grammar>>,
    /// Text the grammar is given before the generated text: the generation prompt, for a grammar whose start is
    /// the prompt's end (the grammars of [`crate::chat::format::Format`]). Not
    /// for a lazy grammar.
    pub grammar_prefill: String,
    /// `Some`: the grammar is lazy. It holds nothing until one of these regular expressions matches the generated
    /// text, and from the match's start on holds the text to the grammar. A model may so
    /// answer freely or begin a tool call, which is then held to the tool's form.
    ///
    /// Until one matches, each is searched for in the whole generated text after every token, so a pattern should
    /// be cheap to search: the patterns of [`crate::chat::format::Format`] are literal texts. A pattern that
    /// backtracks without bound on some text (`(?=(a*)*c)a`) can cost seconds a token on a long reply; do not pass
    /// patterns from an untrusted source.
    pub grammar_triggers: Option<Vec<String>>,
    /// Tokens (by their text) to keep in the generated text though they are control tokens, which are otherwise
    /// left out of it: the markers a reply format reads (`<|channel|>`, `<tool_call>`).
    pub preserved_tokens: Vec<String>,
    /// The tags of the model's reasoning block, its start and its ends: while the generated text is inside the
    /// block, a lazy grammar is not applied, so that a marker the model only mentions
    /// while it reasons starts nothing.
    pub reasoning_tags: Option<(String, Vec<String>)>,
    /// The text before the generated text that may already open the reasoning block: the generation prompt.
    pub reasoning_prefill: String,
    /// For [`Input::Rendered`]: the start of the text that the next turn's rendering repeats (the conversation
    /// without its generation prompt), where a model with a recurrent state keeps the checkpoint the next turn goes
    /// back to, as it does for [`Input::Messages`]. `None` keeps none: the next turn then runs the whole
    /// conversation again. [`Session::chat_request`] sets it.
    pub rendered_stable: Option<String>,
    /// How many tokens the reasoning block may have; `None` for any
    /// number. When they are spent, the tokens of the block's first end tag are generated next, whatever the
    /// model would have written (after the character it was writing, where it was inside one).
    ///
    /// While the budget runs, a lazy tool grammar is not applied; when it ends, the end tag it forces is given to the
    /// grammar too, since that tag may be what wakes it.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp grammar_should_apply, common_sampler_accept
    pub reasoning_budget: Option<usize>,
    /// The pictures of the prompt, in the order their places come in it (for a chat, the order of the messages'
    /// image parts). The session must have a projector ([`SessionOptions::projector`]). A picture runs through
    /// the vision tower once and is known again in later requests of the conversation.
    pub images: Vec<Arc<Image>>,
}

impl Request {
    /// A request to generate from `input`, with the session's sampler, no limit and no stop texts.
    pub fn new(input: Input) -> Self {
        Request {
            input,
            sampling: None,
            max_tokens: None,
            stop: Vec::new(),
            template_variables: serde_json::Map::new(),
            grammar: None,
            grammar_prefill: String::new(),
            grammar_triggers: None,
            preserved_tokens: Vec::new(),
            reasoning_tags: None,
            reasoning_prefill: String::new(),
            rendered_stable: None,
            reasoning_budget: None,
            images: Vec::new(),
        }
    }
}

/// Why a generation ended ([`Completion::finish`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Finish {
    /// The model ended its turn (an end-of-generation token).
    Stop,
    /// A stop text was generated: its place in [`Request::stop`].
    StopText(usize),
    /// [`Request::max_tokens`] were generated, or the context is full.
    Length,
    /// `cancel` was set.
    Cancelled,
}

/// What [`Session::generate`] made.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Completion {
    /// The text generated (up to a stop text, if one ended it).
    pub text: String,
    /// Why it ended.
    pub finish: Finish,
    /// Token counts and times.
    pub stats: ReplyStats,
    /// The prompt as text: the rendered conversation, or the text given; empty for token ids. What
    /// [`Message::assistant_reply_after`] reads to split a reply into reasoning and answer.
    pub prompt: String,
}

/// The text a generation shows as it goes: each token decoded, and text that may be the start of a stop text held
/// back until it is known ([`Request::stop`]).
struct Output<'a, F: FnMut(&str)> {
    decoder: StreamDecoder,
    generated: Vec<u32>,
    reply: String,
    stops: &'a [String],
    /// Text not shown yet: it may be the start of a stop text.
    held: String,
    /// The stop text that ended the reply.
    stopped: Option<usize>,
    on_text: F,
}

impl<'a, F: FnMut(&str)> Output<'a, F> {
    fn new(stops: &'a [String], on_text: F) -> Self {
        Output {
            decoder: StreamDecoder::new(),
            generated: Vec::new(),
            reply: String::new(),
            stops,
            held: String::new(),
            stopped: None,
            on_text,
        }
    }

    /// A token generated; false when a stop text has ended the reply.
    fn token(&mut self, tokenizer: &Tokenizer, token: u32) -> bool {
        self.generated.push(token);
        let piece = self.decoder.push(tokenizer, token);
        self.text(&piece);
        self.stopped.is_none()
    }

    /// More text: shown now, but for what a stop text may start with; nothing after a stop text.
    fn text(&mut self, piece: &str) {
        if self.stopped.is_some() {
            return;
        }
        if self.stops.is_empty() {
            self.show(piece.len(), piece);
            return;
        }
        self.held.push_str(piece);
        // The first stop text to appear (the earlier in the list of two at one place).
        let first = (self.stops.iter().enumerate())
            .filter(|(_, stop)| !stop.is_empty())
            .filter_map(|(i, stop)| self.held.find(stop.as_str()).map(|at| (at, i)))
            .min();
        let held = std::mem::take(&mut self.held);
        if let Some((at, i)) = first {
            self.stopped = Some(i);
            self.show(at, &held);
            return;
        }
        // Held back: the longest end of the text that a stop text starts with.
        let keep = (0..held.len())
            .filter(|&i| held.is_char_boundary(i))
            .find(|&i| self.stops.iter().any(|stop| stop.len() > held.len() - i && stop.starts_with(&held[i..])))
            .unwrap_or(held.len());
        self.show(keep, &held);
        self.held = held[keep..].to_string();
    }

    /// The first `len` bytes of `text` are part of the reply.
    fn show(&mut self, len: usize, text: &str) {
        if len > 0 {
            self.reply.push_str(&text[..len]);
            (self.on_text)(&text[..len]);
        }
    }

    /// The end of the generation: what the decoder and the stop texts still held.
    fn finish(&mut self, tokenizer: &Tokenizer) {
        let rest = self.decoder.finish(tokenizer);
        self.text(&rest);
        self.flush();
    }

    /// Text held back for a stop text that did not come is part of the reply after all.
    fn flush(&mut self) {
        if self.stopped.is_none() {
            let held = std::mem::take(&mut self.held);
            self.show(held.len(), &held);
        }
    }
}

/// An open chat with one model.
#[derive(Debug)]
pub struct Session {
    model: Model,
    tokenizer: Tokenizer,
    template: ChatTemplate,
    special: SpecialTokens,
    sampler: Sampler,
    cache: KvCache,
    /// The tokens whose K and V are in `cache`, in order.
    cached: Vec<u32>,
    /// How many of the first of `cached` the session's own sampler has been given: all of them while only
    /// [`Session::reply`] runs; fewer after a request with a sampler of its own ([`Request::sampling`]) put
    /// tokens in the cache that the session's sampler never saw. The next generation with the session's sampler
    /// gives it those of its prompt first.
    sampler_seen: usize,
    /// The grammar the generation in progress must follow ([`Request::grammar`]), and where its text is in it.
    constraint: Option<Constraint>,
    /// Where the generation in progress is with respect to the model's reasoning block, for a request with a
    /// lazy grammar or a reasoning budget.
    gate: Option<ReasoningGate>,
    /// The vocabulary as grammars read it, made at the first request that has one.
    vocabulary: OnceLock<Arc<Vocabulary>>,
    /// What is read of the chat template for requests with tools or a response format, at the first of them.
    chat_reader: OnceLock<chat_request::Reader>,
    /// The template for requests with tools, where the model names one apart from its default (`tool_use`), and
    /// what was read from it.
    tool_template: Option<ChatTemplate>,
    tool_reader: OnceLock<chat_request::Reader>,
    /// The model's vision tower, for requests with pictures ([`SessionOptions::projector`]).
    projector: Option<Projector>,
    /// The pictures of the conversation in the cache ([`pictures`]).
    pictures: pictures::Pictures,
    /// The pictures the session's own conversation ([`Session::reply`]) has shown, in order, and those to show
    /// with its next message ([`Session::show`]).
    shown: Vec<Arc<Image>>,
    to_show: Vec<Arc<Image>>,
    /// For a projector attached later ([`Session::attach_projector`]): the caller's choice of size rule, and the
    /// model's directory where it was read from one.
    picture_sizes: Option<crate::vision::SizeRule>,
    directory: Option<std::path::PathBuf>,
    /// For a model with a recurrent state (qwen35, lfm2), the cache as it was after the stable part of
    /// the last prompt: `cached[..checkpoint.len()]`. The next prompt, re-rendered, starts with those
    /// tokens even when the template writes the last reply differently from how it was generated, so the
    /// session goes back to this point instead of running the whole conversation again.
    checkpoint: Option<crate::model::kv_cache::Checkpoint>,
    /// How an embedding pools, in place of the file's `pooling_type`.
    pooling_override: Option<crate::embedding::Pooling>,
    messages: Vec<Message>,
    end_of_generation: Vec<u32>,
    warnings: Vec<String>,
    /// Things about the model worth knowing that need nothing done ([`Session::notes`]).
    notes: Vec<String>,
    /// Where the matrix products run, in words for the user: "cpu", or "cuda:0 (NVIDIA ...)".
    device: String,
    /// How the placement was chosen: the ways considered, their predicted speeds, the way taken
    /// (`crate::plan`); `None` on the CPU by request, or in a build without GPU support.
    plan: Option<crate::plan::Choice>,
    /// The draft model that proposes tokens ([`SessionOptions::draft`]), where it is used.
    draft: Option<Draft>,
    /// The model's MTP block, where it drafts ([`SessionOptions::mtp`]).
    mtp: Option<MtpDraft>,
    /// The most tokens prompt lookup proposes at a time; 0 where it is off ([`SessionOptions::lookup`]).
    lookup: usize,
    /// How many it proposes now: doubled after a check that kept them all, back to the start after one that did not.
    lookup_run: usize,
    /// Whether a check of a few tokens costs several times one token's pass here ([`checks_cost_more`]): then prompt lookup
    /// proposes after a long match alone, and the draft tables nothing.
    checks_cost_more: bool,
    /// [`SessionOptions::grammar_drafts`].
    grammar_drafts: bool,
    /// The draft table, where one is used ([`SessionOptions::draft_tables`]).
    draft_table: Option<crate::draft_table::DraftTable>,
    /// The table learnt from use ([`SessionOptions::learn_drafts`]), and whether it proposes.
    learner: Option<crate::draft_table::Learner>,
    learner_proposes: bool,
    /// The conversations kept ([`SessionOptions::prompt_cache_bytes`]).
    prompt_cache: PromptCache,
    /// The prompt cache's copy on disk ([`SessionOptions::prompt_cache_dir`]).
    prompt_disk: Option<prompt_store::DiskStore>,
    /// A beginning of the prompt being run to write to disk once it has run: its length and hash.
    prompt_disk_pending: Option<(usize, u64)>,
    /// Whether prompts are read block by block where that saves copies (`Model::forward_by_block`): until such a pass
    /// runs out of GPU memory.
    #[cfg(feature = "cuda")]
    by_block: bool,
    /// The device and the limit for weights the session was opened with, to place the model by again when it comes
    /// back to the GPU ([`Session::return_to_gpu`]).
    placed_by: (DeviceChoice, Option<u64>, ExpertStore),
    /// After the GPU ran out of memory and the session moved to the CPU: when to look at the GPU again.
    gpu_return: Option<GpuReturn>,
    /// The session's GPU, if it runs on one: it holds the working memory the placement planned
    /// (`Gpu::hold_working_memory`), and gives the GPU's cached working memory back when the session is dropped
    /// (its `Drop`). Last, so that it is dropped after everything above, whose buffers go back to the pools as they
    /// are.
    release: GpuRelease,
}

/// When a session that left the GPU (`Session::leave_gpu`) looks at it again (`Session::return_to_gpu`).
///
/// DECISION: free memory is read before a reply every `wait` replies, a look costing microseconds; the session goes
/// back only where the model fits with a margin kept free ([`GpuReturn::margin`]), so that the program that took the
/// memory can take a little more without sending it straight back to the CPU. A return that does not last
/// ([`STAY_REPLIES`] replies) doubles the wait, up to [`MOST_WAIT`]: moving back costs seconds (the weights copied,
/// the conversation computed again), worth risking less often while the other program keeps taking memory. A return
/// that lasts starts the waits from 1 again.
#[derive(Debug, Clone, Copy)]
struct GpuReturn {
    /// Replies left before the next look.
    wait: usize,
    /// The wait after the next return that does not last.
    next_wait: usize,
    /// Replies on the GPU since the last return; `None` while on the CPU.
    stayed: Option<usize>,
}

/// Replies on the GPU after which a return counts as lasting ([`GpuReturn`]).
const STAY_REPLIES: usize = 8;
/// The longest wait, in replies, between looks at the GPU ([`GpuReturn`]).
const MOST_WAIT: usize = 64;

impl GpuReturn {
    /// The state after the session leaves the GPU, from the one before (`None` the first time): a look after the
    /// next reply, unless a return just now did not last, which doubles the wait.
    fn after_leaving(before: Option<GpuReturn>) -> GpuReturn {
        match before {
            Some(r) if r.stayed.is_some_and(|s| s < STAY_REPLIES) => {
                GpuReturn { wait: r.next_wait, next_wait: (r.next_wait * 2).min(MOST_WAIT), stayed: None }
            }
            _ => GpuReturn { wait: 1, next_wait: 2, stayed: None },
        }
    }

    /// A reply done: one more on the GPU since the return, where the session went back; a stay that lasts brings
    /// the waits back to the start.
    fn after_reply(&mut self) {
        if let Some(stayed) = &mut self.stayed {
            *stayed += 1;
            if *stayed >= STAY_REPLIES {
                self.next_wait = 1;
            }
        }
    }

    /// The memory kept free beyond what the placement needs when going back: 512 MiB, and a tenth of the weights and
    /// cache.
    #[cfg(feature = "cuda")]
    fn margin(model: &mut Model, n_ctx: usize) -> u64 {
        (512 << 20) + (model.weight_bytes() + model.kv_cache_bytes(n_ctx)) / 10
    }
}

/// Trims the pools of a session's GPU when it is dropped ([`crate::kernels::cuda::Gpu::release_cached`]): the
/// memory the session's work left cached there goes back to the driver, for the next session to be placed by.
/// Nothing on the CPU, or in a build without GPU support.
#[derive(Debug, Default)]
struct GpuRelease {
    #[cfg(feature = "cuda")]
    gpu: Option<std::sync::Arc<crate::kernels::cuda::Gpu>>,
}

impl GpuRelease {
    /// For a session placed `device` ("cpu", or "cuda:N (...)") at the user's `choice`.
    fn for_session(choice: DeviceChoice, device: &str) -> Self {
        #[cfg(feature = "cuda")]
        {
            let ordinal = match choice {
                DeviceChoice::Cuda(ordinal) => ordinal,
                _ => 0,
            };
            let gpu = if device.starts_with("cuda:") { crate::kernels::cuda::Gpu::open(ordinal).ok() } else { None };
            GpuRelease { gpu }
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (choice, device);
            GpuRelease {}
        }
    }
}

impl GpuRelease {
    /// Holds the working memory the placement planned on the session's GPU, if any
    /// (`Gpu::hold_working_memory`).
    ///
    /// TENSLIB_HOLD_WORKING_MEMORY=0 holds nothing: for a GPU shared with programs that should get that memory, and
    /// for testing the recovery when another program takes it.
    fn hold_working_memory(&self) {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu
            && !std::env::var("TENSLIB_HOLD_WORKING_MEMORY").is_ok_and(|v| v == "0")
        {
            gpu.hold_working_memory();
        }
    }
}

impl Drop for GpuRelease {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu {
            gpu.release_cached();
        }
    }
}

/// Whether `error` is a GPU running out of memory, which a session recovers from by moving to the CPU
/// (`Session::leave_gpu`). The driver says so of an allocation, and, with its error 2, of its own needs: it loads a
/// kernel when the kernel is first used, so another program that took the GPU's last memory just before a model's first
/// prompt made that prompt fail.
fn gpu_out_of_memory(error: &Error) -> bool {
    match error {
        Error::Mem(tensmem::MemError::OutOfMemory { device, .. }) => device.kind() == tensmem::DeviceKind::Cuda,
        Error::Mem(tensmem::MemError::Driver { device, message, .. }) => {
            device.kind() == tensmem::DeviceKind::Cuda && message.ends_with("(CUDA error 2)")
        }
        _ => false,
    }
}

/// The most likely token of `logits` (the first of the highest): a drafter's proposal.
fn most_likely(logits: &mut Logits) -> Result<u32> {
    Ok(match logits.top(1, &[])? {
        Some(top) => top.best[0].0,
        None => {
            let all = logits.all()?;
            (0..all.len()).fold(0, |b, t| if all[t] > all[b] { t } else { b }) as u32
        }
    })
}

/// Places a drafter that runs beside the model (an MTP block, an assistant) on the GPU of `device` (the first, for any
/// choice but a given one), wholly or not at all; says where it runs.
fn place_drafter(drafter: &mut Model, device: DeviceChoice, n_ctx: usize, loading: &mut Loading) -> String {
    // The build's GPU: a given NVIDIA GPU or the first; the Mac's in a build for Apple GPUs.
    let choice = match device {
        DeviceChoice::Cuda(n) => DeviceChoice::Cuda(n),
        _ if cfg!(all(feature = "metal", not(feature = "cuda"))) => DeviceChoice::Metal,
        _ => DeviceChoice::Cuda(0),
    };
    let (mut ctx, mut notes, mut plan) = (n_ctx, Vec::new(), None);
    let placed = place(
        drafter,
        choice,
        (None, 0, ExpertStore::Off),
        &mut ctx,
        false,
        &mut notes,
        &mut plan,
        &mut |to, bytes| loading.add(to, bytes),
    );
    match placed {
        Ok(where_) if drafter.gpu_forward_enabled() => where_,
        Ok(_) => "the CPU: it did not fit wholly on the GPU".to_string(),
        Err(error) => format!("the CPU ({error})"),
    }
}

/// Messages that need nothing done and change nothing in use, by how they begin: notes ([`Session::notes`]), not
/// warnings. DECISION (the owner, 2026-12-14): "end users need to be happy things are working, and more experienced
/// people can turn on verbose messages if they want to know more". Warnings are what is wrong, slower than it could
/// be, or not as asked; how a file was written, a conversion's caveats and choices made for the user that the summary
/// shows already (the context, where the weights went) are notes.
const NOTE_STARTS: &[&str] = &[
    "config.json was completed from tenslib's table of transformers",
    "the byte-level vocabulary has no token for",
    "tokenizer_config.json sets clean_up_tokenization_spaces",
    "the model has quantised tensors but no general.quantization_version",
    "general.sampling.sequence: unknown sampler",
    "the model's generation settings have do_sample false",
    "the directory has no tokenizer.json: its tokenizer.model is used",
    "the projector file allows pictures of",
];

/// As [`NOTE_STARTS`], by a phrase the message holds.
const NOTE_HOLDS: &[&str] = &[
    "but the index lists",
    "but the index does not list it",
    "but no shard has it",
    "is not a token of tokenizer.json; it is ignored",
    "is not one the tokenizers engine has a grammar for",
    "-token vocabulary, so there is no",
    "rows: a message that holds one of the last",
    "so that the whole model and its cache fit on",
    "are experts' weights that did not fit on",
    "weight matrices (",
];

/// `message` without the id of the rule it reports (`hf-byte-vocabulary: ...`): a user needs what happened, not
/// the rule's name. An id is lower case, digits and hyphens, with at least one hyphen.
fn without_rule_id(message: &str) -> &str {
    match message.split_once(": ") {
        Some((id, rest))
            if id.contains('-') && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-') =>
        {
            rest
        }
        _ => message,
    }
}

/// Sorts the messages of opening a model into warnings (without rule ids) and notes (as they were, for a user who
/// asks for more).
fn sort_messages(messages: Vec<String>) -> (Vec<String>, Vec<String>) {
    let (mut warnings, mut notes) = (Vec::new(), Vec::new());
    for message in messages {
        let plain = without_rule_id(&message);
        if NOTE_STARTS.iter().any(|s| plain.starts_with(s)) || NOTE_HOLDS.iter().any(|h| plain.contains(h)) {
            notes.push(message);
        } else {
            warnings.push(plain.to_string());
        }
    }
    (warnings, notes)
}

/// Places `model` as `choice` asks and returns where it ended up, in words for the user. Anything
/// the user should know beyond that (a model that only partly fits, a GPU that could not be used)
/// is added to `warnings`.
///
/// # Errors
///
/// For [`DeviceChoice::Cuda`] only: [`Error::Unsupported`] in a build without GPU support, and
/// [`Error::Mem`] if the GPU cannot be used. [`DeviceChoice::Auto`] falls back to the CPU instead.
///
/// `placed` is told the device and bytes of each matrix copied to the GPU.
#[allow(clippy::too_many_arguments)]
fn place(
    model: &mut Model,
    choice: DeviceChoice,
    (max_bytes, reserve, expert_store): (Option<u64>, u64, ExpertStore),
    n_ctx: &mut usize,
    may_shrink: bool,
    warnings: &mut Vec<String>,
    plan: &mut Option<crate::plan::Choice>,
    placed: &mut dyn FnMut(tensmem::DeviceId, u64),
) -> Result<String> {
    // (Stores of experts are for NVIDIA GPUs: an Apple GPU shares the Mac's memory, where the experts already are.)
    #[cfg(not(feature = "cuda"))]
    let _ = expert_store;
    let ordinal = match choice {
        DeviceChoice::Cpu => return Ok("cpu".to_string()),
        DeviceChoice::Auto | DeviceChoice::Metal => 0,
        DeviceChoice::Cuda(ordinal) => ordinal,
    };
    // A Hadamard-folded weight needs its input transformed first, which the CPU pass does (`kernels::linear_rows`,
    // `linear_group`) and the GPU pass does not: such a model runs the CPU pass with its matrix products on the GPU.
    let folded = model.hadamard_folded();
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    {
        // Nothing to place: this build has no GPU code.
        let _ = (&model, &warnings, max_bytes, reserve, &n_ctx, may_shrink, &plan, &placed, folded);
        match choice {
            DeviceChoice::Cuda(_) => Err(Error::Unsupported {
                path: Default::default(),
                detail: format!(
                    "cuda:{ordinal} was asked for, and this program was built without NVIDIA GPU support (the \
                     `cuda` feature)"
                ),
            }),
            DeviceChoice::Metal => Err(Error::Unsupported {
                path: Default::default(),
                detail: "metal was asked for, and this program was built without Apple GPU support (the `metal` \
                         feature)"
                    .into(),
            }),
            _ => Ok("cpu".to_string()),
        }
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        let _ = (reserve, &plan, ordinal);
        place_on_metal(model, choice, max_bytes, n_ctx, may_shrink, warnings, folded, placed)
    }
    #[cfg(feature = "cuda")]
    {
        use crate::kernels::cuda::Gpu;
        let gpu = match Gpu::open(ordinal) {
            Ok(gpu) => gpu,
            Err(error) if choice == DeviceChoice::Auto => {
                // No driver library means no NVIDIA GPU on the machine, which needs no remark. A
                // driver that is there and cannot be used is worth one: the user has a GPU and is
                // not getting it.
                if tensmem::backend::cuda::unavailable_reason().is_none() {
                    warnings.push(format!("the GPU is not used ({error}); running on the CPU"));
                }
                return Ok("cpu".to_string());
            }
            Err(error) => return Err(error.into()),
        };
        // The whole forward pass runs on the GPU when the weights, the KV cache and the norm weights
        // all fit (`model::gpu`); otherwise only as many weight matrices as fit go there, and the
        // rest of the work stays on the CPU.
        // The norm weights and biases: a few megabytes at most; this is a generous bound.
        const SMALL_TENSORS: u64 = 64 << 20;
        // `reserve` is kept free for what runs beside the model (an MTP head) where the whole model still fits beside it,
        // at the smallest context it may be given; otherwise nothing is kept, as nothing runs beside a model that does
        // not run wholly on the GPU (`Session::open`).
        let room = max_bytes.map_or(gpu.available_for_weights(), |limit| limit.min(gpu.available_for_weights()));
        let smallest = if may_shrink { (*n_ctx).min(MIN_FITTED_CTX) } else { *n_ctx };
        let beside = model.weight_bytes() + model.kv_cache_bytes(smallest) + SMALL_TENSORS + reserve <= room;
        let room = if beside { room - reserve } else { room };
        let weights = model.weight_bytes();
        // Without the experts' weights: what must be on the GPU for the whole pass (`model::gpu`).
        let core = model.core_weight_bytes();
        let mut whole_fits = !folded && weights + model.kv_cache_bytes(*n_ctx) + SMALL_TENSORS <= room;
        let larger = if core < weights {
            "keeps some of the experts on the CPU"
        } else {
            "runs with only the matrix products on the GPU"
        };
        // The largest context whose cache fits beside the weights, a multiple of 256 tokens, on the same
        // side of the model's context boundary as the context it was built for. The cache's size is
        // linear in the context (a fixed recurrent state plus the same amount per token).
        let fitting = {
            let (fixed, per_token) = (model.kv_cache_bytes(0), model.kv_cache_bytes(1) - model.kv_cache_bytes(0));
            let spare = room.saturating_sub(weights + SMALL_TENSORS + fixed);
            let n = (spare / per_token.max(1)) as usize / 256 * 256;
            let floor = match model.context_boundary() {
                Some(boundary) if *n_ctx > boundary => (boundary + 1).max(MIN_FITTED_CTX),
                _ => MIN_FITTED_CTX,
            };
            (n >= floor && n < *n_ctx).then_some(n)
        };
        if !folded
            && !whole_fits
            && let Some(n) = fitting
        {
            if may_shrink {
                warnings.push(format!(
                    "the context is {n} tokens rather than {}, so that the whole model and its cache fit on {}; set \
                     the context size to choose another (a larger one {larger})",
                    *n_ctx,
                    crate::kernels::cuda::device_id(gpu.ordinal())
                ));
                *n_ctx = n;
                whole_fits = true;
            } else {
                warnings.push(format!(
                    "with a context of {n} tokens or fewer the whole model would run on {}; with {} the model {larger}",
                    crate::kernels::cuda::device_id(gpu.ordinal()),
                    *n_ctx
                ));
            }
        }
        // A mixture of experts too large for the GPU: everything but the experts there, and as many
        // blocks' experts as fit beside the cache; the pass still runs on the GPU, and the other blocks'
        // experts on the CPU (`model::gpu`). Like llama.cpp's --n-cpu-moe, chosen by size.
        let kv = model.kv_cache_bytes(*n_ctx);
        let experts_split = !folded && !whole_fits && core < weights && core + kv + SMALL_TENSORS <= room;
        // The experts left on the CPU are streamed where there is room to copy them in, a slice of a block's at a
        // time: a long prompt then runs them on the GPU from copies, and a few tokens on the CPU (`model::gpu`'s
        // `Streaming`). DECISION: always, where the room is there. On a 30B mixture over a PCIe gen 3 x8 link,
        // prompts run nearly twice as fast in both modes and generation is unchanged, since the slices' room (about
        // 130 MB) costs no block's experts their place on the GPU. Staging whole tensors instead was rejected: its
        // room (several hundred MB) cost generation about 11%.
        let expert_staging = model.expert_staging_bytes();
        let stream_experts = experts_split && core + kv + SMALL_TENSORS + expert_staging <= room;
        // A dense model that does not fit keeps the whole pass on the GPU when the cache fits there: the
        // matrices that do not fit are streamed, copied in for a prompt and computed on the CPU for a few
        // tokens (`model::gpu`). The output layer is placed first
        // (`Model::place_for_streaming`), and room is left for the copies of streamed matrices
        // (`Model::streaming_staging_bytes`), a budget the GPU's staging keeps to. A mixture of experts keeps
        // its experts on the CPU, and streams them for long prompts (above).
        let staging = model.streaming_staging_bytes(room.saturating_sub(kv + SMALL_TENSORS)) + SMALL_TENSORS;
        let stream = !folded && !whole_fits && core == weights && kv + SMALL_TENSORS + staging < room;

        // The way the rules above take, and the planner's choice (`crate::plan`): it predicts each way's speed
        // from rates measured on this model's own matrices (only when the model does not fit, the one case with
        // a choice to make; about 50 to 100 ms beside a load of seconds), and takes another way only where it is
        // predicted to be clearly faster (`plan::SWITCH_BELOW`).
        use crate::plan::Way;
        let rule = if whole_fits {
            Way::Gpu
        } else if experts_split {
            Way::ExpertsOnCpu
        } else if stream {
            Way::Streamed
        } else {
            Way::ProductsOnly
        };
        let info = gpu.info();
        let facts = crate::plan::GpuFacts {
            memory_bandwidth: info.memory_bandwidth,
            multiprocessors: info.multiprocessors,
            clock_khz: info.clock_khz,
        };
        let mut rates = crate::plan::Rates::prior(facts);
        if !whole_fits {
            model.measure_rates(&gpu, &mut rates)?;
            // The measurement copied the largest matrix over (a whole expert tensor: 448 MiB of gemma-4-26B's), and the
            // copy's buffer stays in the GPU's pool of copies, unseen by the budget that placement fills next. Held, it
            // also stood for the working memory (`Gpu::hold_working_memory` counts what the pools keep): 76 MiB was
            // held of about 520, and a 656-token prompt then ran out of memory and fell back to the CPU. Given back.
            gpu.trim_pools();
        }
        let mut shape = model.plan_shape(*n_ctx);
        let work = crate::plan::Workload::default();
        shape.prompt_batch = gpu_prompt_batch(model, 0, work.prompt as usize);
        let plan_room = crate::plan::Room {
            total: if rule == Way::ProductsOnly { max_bytes.unwrap_or(room) + SMALL_TENSORS } else { room },
            // A mixture's room for copying its CPU-held experts in, where it streams them; a dense model's for
            // its streamed matrices.
            staging: if rule == Way::ExpertsOnCpu { if stream_experts { expert_staging } else { 0 } } else { staging },
            small: SMALL_TENSORS,
        };
        let mode =
            if model.precision() == crate::model::Precision::Fast { crate::plan::FAST } else { crate::plan::EXACT };
        let planned = crate::plan::choose(rule, &shape, &rates, plan_room, mode, work);
        let mib = |bytes: u64| bytes >> 20;
        log::debug!(
            "placement on {}: room {} MiB; weights {} MiB ({} MiB without the experts), cache {} MiB for {} tokens, \
             room for copies of experts {} MiB ({}) and of streamed matrices {} MiB; the rules give {rule:?}",
            crate::kernels::cuda::device_id(gpu.ordinal()),
            mib(room),
            mib(weights),
            mib(core),
            mib(kv),
            *n_ctx,
            mib(expert_staging),
            if stream_experts { "taken" } else { "not taken" },
            mib(staging)
        );
        log::debug!("the planner's ways:\n{}", planned.to_string().trim_end());
        let way = planned.way;
        *plan = Some(planned);
        if way == Way::Cpu {
            let report = plan.as_ref().map(|c| c.to_string()).unwrap_or_default();
            warnings.push(format!(
                "the model does not fit on {} ({}), and running it all on the CPU is predicted to be faster than \
                 splitting it with the GPU; the ways considered:\n{}",
                crate::kernels::cuda::device_id(gpu.ordinal()),
                info.name,
                report.trim_end()
            ));
            return Ok("cpu".to_string());
        }
        // The planner may take the products-only way over the rules' mixed ones; the rest of placement follows it.
        let (experts_split, stream) = (experts_split && way == Way::ExpertsOnCpu, stream && way == Way::Streamed);

        // Room for stores of the experts that stay in CPU memory (`model::gpu::expert_cache`), taken from the whole
        // blocks' where that is predicted to cost a token less (`placement::expert_store_room`).
        // (`SessionOptions::expert_store`).
        let store = match (experts_split, model.expert_store_shape()) {
            (true, Some((blocks, block_bytes, expert_bytes))) => {
                let held = kv + SMALL_TENSORS + if stream_experts { expert_staging } else { 0 };
                let for_experts = room.saturating_sub(held + core);
                match expert_store {
                    ExpertStore::Off => 0,
                    // No more than whole blocks would have taken (as `expert_store_room`).
                    ExpertStore::Bytes(bytes) => bytes.min(for_experts / block_bytes.max(1) * block_bytes),
                    ExpertStore::Auto => {
                        // The CPU memory the experts may take: what is available, less a reserve for the rest of
                        // the machine's work (2 GiB).
                        use tensmem::backend::MemoryBackend;
                        let cpu_room = tensmem::backend::cpu::CpuBackend::new()
                            .info()
                            .free_bytes
                            .map(|free| free.saturating_sub(2 << 30));
                        crate::model::expert_store_room(
                            for_experts,
                            blocks,
                            block_bytes,
                            expert_bytes,
                            model.config().n_expert_used,
                            cpu_room,
                        )
                    }
                }
            }
            _ => 0,
        };
        let stores_room = store;
        // Of the stores' room, what a long prompt needs to be read block by block (`Model::forward_by_block`), where the
        // memory left free anyway does not hold it. DECISION: the prompts gain far more than the replies lose. Tokens a
        // second for a prompt of 3,490 tokens and a reply (fast mode, RTX 5060 Ti), the stores whole and with this left:
        // gemma-4-26B Q4_K_M on 8 GiB 453 / 56 and 1,366 / 52, on 11 GiB 648 / 87 and 1,721 / 85; Qwen4-35B-A3B on 7 GiB
        // 302 / 41 and 605 / 45. Not in the exact mode, whose prompts its arithmetic holds back, nor for more than a
        // quarter of the stores, nor where the caller says how large they are. A quarter and not a tenth, the limit before, since
        // a store takes in only what it will use again (`gpu::expert_cache`): where between the two was wanted, by the GiB really
        // free, a prompt of 3,900 tokens and the replies after it, tokens a second with a tenth and with a quarter:
        // gemma-4-26B IQ4_XS on 6 520 / 55 and 1,543 / 53, Q4_K_M on 7 415 / 49 and 1,282 / 45; NemoChonk Nano UD-IQ2_XXS on 7
        // 363 / 32 and 633 / 29, on 9 224 / 38 and 667 / 35, on 11 250 / 41 and 705 / 41.
        let store = match (store, model.expert_store_shape()) {
            (1.., Some((_, block_bytes, _)))
                if expert_store == ExpertStore::Auto && model.precision() == crate::model::Precision::Fast =>
            {
                let for_experts = room.saturating_sub(kv + SMALL_TENSORS + expert_staging + core);
                let (beyond, with_stores) = model.left_of_experts_room(for_experts - store);
                // Free when a prompt begins, whatever is placed: the working memory's reserve and the room for copies;
                // and what the whole blocks leave. The small tensors' allowance goes on what is not counted.
                let free = PROMPT_WORKING_BYTES as u64 + (128 << 20) + expert_staging + beyond;
                let held = |store: u64| store / (with_stores as u64).max(1);
                let tokens = LONG_PROMPT.min(*n_ctx);
                let mut left = store;
                // A smaller store holds less of a block, whose copies then take more: twice is enough.
                for _ in 0..2 {
                    let missing = block_bytes.saturating_sub(held(left));
                    let wanted = model.prompt_room(&gpu, tokens, missing, expert_staging).unwrap_or(0);
                    left = store.saturating_sub(wanted.saturating_sub(free));
                }
                let missing = block_bytes.saturating_sub(held(left));
                log::debug!(
                    "a prompt of {tokens} tokens block by block: {} MiB expected free, {} MiB wanted for {} MiB of a block's \
                     copies, {} of {} MiB of the stores to be left",
                    free >> 20,
                    model.prompt_room(&gpu, tokens, missing, expert_staging).unwrap_or(0) >> 20,
                    missing >> 20,
                    (store - left) >> 20,
                    store >> 20
                );
                if store - left <= store / 4 { left } else { store }
            }
            _ => store,
        };
        if store > 0 {
            model.set_expert_cache(store);
            log::debug!(
                "{} MiB of the GPU left for stores of the experts in CPU memory, and {} MiB of their room for long prompts",
                store >> 20,
                (stores_room - store) >> 20
            );
        }
        let limit = if whole_fits {
            None
        } else if experts_split && stream_experts {
            Some(room - kv - SMALL_TENSORS - expert_staging - stores_room)
        } else if experts_split {
            Some(room - kv - SMALL_TENSORS - stores_room)
        } else if stream {
            Some(room - kv - SMALL_TENSORS - staging)
        } else {
            max_bytes
        };
        let device = crate::kernels::cuda::device_id(gpu.ordinal());
        let placement = model.place(&gpu, limit, stream, &mut |bytes| placed(device, bytes))?;
        let streamed = if stream || (experts_split && stream_experts) { model.stream_rest_to(&gpu) } else { (0, 0, 0) };
        if stream {
            gpu.set_staging_budget(staging - SMALL_TENSORS);
            model.set_copy_room(staging - SMALL_TENSORS);
        } else if experts_split && stream_experts {
            gpu.set_staging_budget(expert_staging);
            model.set_copy_room(expert_staging);
        }
        let before_small = gpu.available_for_weights();
        let whole = !folded
            && (experts_split || stream || whole_fits && placement.on_cpu == 0)
            && model.enable_gpu_forward()?;
        // The stores of experts made with the pass (`model::gpu::expert_cache`): GPU memory holding weights, said
        // with the rest; not counted among the small tensors.
        let (stores, store_bytes) = model.expert_stores();
        if stores > 0 {
            placed(device, store_bytes);
        }
        let small = before_small.saturating_sub(gpu.available_for_weights() + store_bytes);
        log::debug!(
            "the GPU pass's norms, biases and other small tensors took {} KiB (allowed for: {} MiB)",
            small >> 10,
            SMALL_TENSORS >> 20
        );
        let name = gpu.info().name;
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        if placement.on_gpu == 0 {
            let detail = format!(
                "none of the model's weights fit on {} ({name}): they need {:.1} GiB and {:.1} GiB can be used",
                placement.device,
                gib(placement.cpu_bytes),
                gib(max_bytes.map_or(gpu.available_for_weights(), |limit| limit.min(gpu.available_for_weights())))
            );
            if choice == DeviceChoice::Auto {
                warnings.push(format!("{detail}; running on the CPU"));
                return Ok("cpu".to_string());
            }
            return Err(Error::Unsupported { path: Default::default(), detail });
        }
        if streamed.0 > 0 && experts_split && stores > 0 {
            warnings.push(format!(
                "{:.1} of the model's {:.1} GiB are experts' weights that did not fit on {} beside the rest and the \
                 cache: the GPU keeps the experts a reply is using ({:.1} GiB for them, {stores} blocks') and the CPU \
                 computes the others when generating; a long prompt copies to the GPU what it lacks; everything else \
                 runs on the GPU",
                gib(streamed.1.saturating_sub(store_bytes)),
                gib(placement.gpu_bytes + placement.cpu_bytes),
                placement.device,
                gib(store_bytes)
            ));
        } else if streamed.0 > 0 && experts_split {
            warnings.push(format!(
                "{:.1} of the model's {:.1} GiB are experts' weights that did not fit on {} beside the rest and the \
                 cache: those experts run on the CPU when generating and are copied to the GPU for a long prompt; \
                 everything else runs on the GPU",
                gib(streamed.1),
                gib(placement.gpu_bytes + placement.cpu_bytes),
                placement.device
            ));
        } else if streamed.0 > 0 {
            warnings.push(format!(
                "{} of the model's {} weight matrices ({:.1} of {:.1} GiB) did not fit on {} beside the rest and the \
                 cache: they stay in CPU memory, copied to the GPU for each prompt and computed by the CPU when \
                 generating; everything else runs on the GPU",
                streamed.0,
                placement.on_gpu + placement.on_cpu,
                gib(streamed.1),
                gib(placement.gpu_bytes + placement.cpu_bytes),
                placement.device
            ));
        } else if whole && placement.on_cpu > 0 {
            warnings.push(format!(
                "{:.1} of the model's {:.1} GiB are experts' weights that did not fit on {} beside the rest and the \
                 cache; those experts run on the CPU, and everything else on the GPU",
                gib(placement.cpu_bytes),
                gib(placement.gpu_bytes + placement.cpu_bytes),
                placement.device
            ));
        } else if placement.on_cpu > 0 {
            warnings.push(format!(
                "{} of the model's {} weight matrices ({:.1} of {:.1} GiB) are on {}; the rest did not fit, were \
                 over the limit given, or have a format the GPU code does not handle, and run on the CPU",
                placement.on_gpu,
                placement.on_gpu + placement.on_cpu,
                gib(placement.gpu_bytes),
                gib(placement.gpu_bytes + placement.cpu_bytes),
                placement.device
            ));
        }
        log::info!(
            "placed on {}: {:.1} GiB of weights there, {:.1} GiB on the CPU ({} and {} matrices), context {} tokens, {}",
            placement.device,
            gib(placement.gpu_bytes),
            gib(placement.cpu_bytes),
            placement.on_gpu,
            placement.on_cpu,
            *n_ctx,
            if whole { "the whole forward pass on the GPU" } else { "the matrix products on the GPU" }
        );
        if whole {
            Ok(format!("{} ({name})", placement.device))
        } else {
            Ok(format!("{} ({name}; matrix products only)", placement.device))
        }
    }
}

/// [`place`] on a Mac's GPU (`kernels::metal`). The GPU shares the Mac's memory: the room is what Metal recommends a
/// program use at most (its working set), and nothing is streamed. The whole pass runs there where the model's
/// families are ported (`Model::enable_gpu_forward`) and the weights and the cache fit (the default context made
/// smaller where that lets them, as on an NVIDIA GPU); otherwise the matrix products of as many matrices as fit.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
#[allow(clippy::too_many_arguments)]
fn place_on_metal(
    model: &mut Model,
    choice: DeviceChoice,
    max_bytes: Option<u64>,
    n_ctx: &mut usize,
    may_shrink: bool,
    warnings: &mut Vec<String>,
    folded: bool,
    placed: &mut dyn FnMut(tensmem::DeviceId, u64),
) -> Result<String> {
    if let DeviceChoice::Cuda(ordinal) = choice {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!(
                "cuda:{ordinal} was asked for, and this program drives Apple GPUs (the `metal` feature), not NVIDIA's"
            ),
        });
    }
    let gpu = match crate::kernels::metal::Gpu::open() {
        Ok(gpu) => std::sync::Arc::new(gpu),
        Err(crate::kernels::metal::Error::NoDevice(_)) if choice == DeviceChoice::Auto => return Ok("cpu".into()),
        Err(error) if choice == DeviceChoice::Auto => {
            warnings.push(format!("the GPU is not used ({error}); running on the CPU"));
            return Ok("cpu".to_string());
        }
        Err(error) => return Err(error.into()),
    };
    // The norm weights and biases: a few megabytes at most; this is a generous bound.
    const SMALL_TENSORS: u64 = 64 << 20;
    let room = max_bytes.map_or(gpu.working_set(), |limit| limit.min(gpu.working_set()));
    let weights = model.weight_bytes();
    let mut whole_fits = !folded && weights + model.kv_cache_bytes(*n_ctx) + SMALL_TENSORS <= room;
    // The largest context whose cache fits beside the weights, as on an NVIDIA GPU (`place`).
    let fitting = {
        let (fixed, per_token) = (model.kv_cache_bytes(0), model.kv_cache_bytes(1) - model.kv_cache_bytes(0));
        let spare = room.saturating_sub(weights + SMALL_TENSORS + fixed);
        let n = (spare / per_token.max(1)) as usize / 256 * 256;
        let floor = match model.context_boundary() {
            Some(boundary) if *n_ctx > boundary => (boundary + 1).max(MIN_FITTED_CTX),
            _ => MIN_FITTED_CTX,
        };
        (n >= floor && n < *n_ctx).then_some(n)
    };
    let device = crate::kernels::metal::device_id(0);
    if !folded
        && !whole_fits
        && let Some(n) = fitting
        && may_shrink
    {
        warnings.push(format!(
            "the context is {n} tokens rather than {}, so that the whole model and its cache fit on {device}; set the \
             context size to choose another (a larger one runs with only the matrix products on the GPU)",
            *n_ctx
        ));
        *n_ctx = n;
        whole_fits = true;
    }
    let limit =
        if whole_fits { max_bytes } else { Some(room.saturating_sub(model.kv_cache_bytes(*n_ctx) + SMALL_TENSORS)) };
    let placement = model.place_on_gpu_reporting(&gpu, limit, &mut |bytes| placed(device, bytes))?;
    let whole = !folded && whole_fits && placement.on_cpu == 0 && model.enable_gpu_forward()?;
    let name = gpu.name();
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    if placement.on_gpu == 0 {
        let detail = format!(
            "none of the model's weights fit on {device} ({name}): they need {:.1} GiB and {:.1} GiB can be used",
            gib(placement.cpu_bytes),
            gib(room)
        );
        if choice == DeviceChoice::Auto {
            warnings.push(format!("{detail}; running on the CPU"));
            return Ok("cpu".to_string());
        }
        return Err(Error::Unsupported { path: Default::default(), detail });
    }
    if placement.on_cpu > 0 {
        warnings.push(format!(
            "{} of the model's {} weight matrices ({:.1} of {:.1} GiB) are on {device}; the rest did not fit or have a \
             format the GPU code does not handle, and run on the CPU",
            placement.on_gpu,
            placement.on_gpu + placement.on_cpu,
            gib(placement.gpu_bytes),
            gib(placement.gpu_bytes + placement.cpu_bytes)
        ));
    }
    log::info!(
        "placed on {device}: {:.1} GiB of weights there, {:.1} GiB on the CPU, context {} tokens, {}",
        gib(placement.gpu_bytes),
        gib(placement.cpu_bytes),
        *n_ctx,
        if whole { "the whole forward pass on the GPU" } else { "the matrix products on the GPU" }
    );
    Ok(if whole { format!("{device} ({name})") } else { format!("{device} ({name}; matrix products only)") })
}

/// The prompt that placement leaves room to read block by block: longer ones are read in several passes of about as much.
#[cfg(feature = "cuda")]
const LONG_PROMPT: usize = 4096;

/// How many tokens of a prompt the GPU pass of `model` takes in one call, with `cached` tokens in the cache and
/// `tokens` more to come: the largest of 1024, 768, 512, 384 and 256 whose working memory stays within
/// `PROMPT_WORKING_BYTES`, 384 MiB, with dense feed-forwards taken a part of the tokens at a time where that
/// lets a call take more (`Model::gpu_prompt_plan`; `Session::prompt_batch`; also what placement planning
/// counts a prompt's passes by, `crate::plan::Shape::prompt_batch`).
pub fn gpu_prompt_batch(model: &Model, cached: usize, tokens: usize) -> usize {
    model.gpu_prompt_plan(cached, tokens).0
}

impl Session {
    /// How many tokens of a prompt to run through the model in one call, when `tokens` more are to come:
    /// [`PROMPT_BATCH`] on the CPU; on a GPU the largest of 1024, 768, 512, 384 and 256 whose working memory
    /// stays within [`PROMPT_WORKING_BYTES`] with the context these tokens will make.
    fn prompt_batch(&self, tokens: usize) -> usize {
        if !(self.model.gpu_forward_enabled() && self.cache.is_on_gpu()) {
            return PROMPT_BATCH;
        }
        gpu_prompt_batch(&self.model, self.cache.len(), tokens)
    }

    /// Opens a model for chatting: a GGUF file, or a Hugging Face directory.
    ///
    /// # Errors
    ///
    /// Any error reading the model, building the tokenizer or model, or compiling the chat template, and
    /// [`Error::Unsupported`] when the model has no chat template and none was given.
    pub fn open(path: &Path, options: SessionOptions) -> Result<Self> {
        let (projector, sizes) = (options.projector.clone(), options.picture_sizes);
        let mut session = if path.is_dir() { Self::open_hf(path, options) } else { Self::open_gguf(path, options) }?;
        session.picture_sizes = sizes;
        session.directory = path.is_dir().then(|| path.to_path_buf());
        if let Some(file) = projector {
            session.attach_projector(&file)?;
        }
        Ok(session)
    }

    /// Gives the session its model's projector file (its vision tower), after it was opened: what
    /// [`SessionOptions::projector`] does at opening, for a program that learns only later that pictures are
    /// wanted. A projector the session had is replaced; the conversation is kept.
    ///
    /// # Errors
    ///
    /// The projector file's reader's; [`Error::Unsupported`] for a projector that is not this model's.
    pub fn attach_projector(&mut self, file: &Path) -> Result<()> {
        let mut projector = self.open_projector(file)?;
        // The size rule follows where the image settings come from (the publisher's for a directory, llama.cpp's for a
        // GGUF file), unless the caller chose.
        match (self.picture_sizes, &self.directory) {
            (Some(rule), _) => projector.set_size_rule(rule),
            (None, Some(directory)) => projector.use_publisher_sizes(directory),
            (None, None) => {}
        }
        log::info!(
            "pictures are sized by {}",
            match projector.size_rule() {
                crate::vision::SizeRule::Publisher => "the publisher's settings, as transformers sizes them",
                crate::vision::SizeRule::LlamaCpp => "the projector file's limits",
            }
        );
        self.projector = Some(projector);
        Ok(())
    }

    /// Opens the model's projector file and checks that it is this model's: the width of the rows it gives must be
    /// the width the language model takes.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd.cpp mtmd_context::mtmd_context: the n_embd check
    fn open_projector(&self, file: &Path) -> Result<Projector> {
        let projector = Projector::open(file)?;
        let bad = |detail: String| Error::Unsupported { path: file.to_path_buf(), detail };
        // A qwen3vl model takes its DeepStack features with each row, so its input is wider than its width.
        let width = self.model.config().input_width();
        if projector.out_width() != width {
            let theirs = projector.out_width();
            return Err(bad(format!(
                "the projector is another model's: it gives {theirs} values, the model takes {width}"
            )));
        }
        // Each kind of tower goes with its language model's architecture.
        let arch = self.model.config().arch;
        let fits = match &projector {
            Projector::Qwen3Vl(_) => {
                (arch.is_qwen35() && arch != crate::model::config::Architecture::Qwen3Next)
                    || arch == crate::model::config::Architecture::Qwen3Vl
            }
            Projector::Qwen25Vl(_) => arch == crate::model::config::Architecture::Qwen2Vl,
            Projector::Gemma4(_) => arch == crate::model::config::Architecture::Gemma4,
            Projector::Pixtral(_) => arch == crate::model::config::Architecture::Nemochonk,
            Projector::Muse(_) => arch == crate::model::config::Architecture::MuseGlimmer,
        };
        if !fits {
            return Err(bad(format!("this projector is not one for a {} model", arch.name())));
        }
        // Gemma 4's E2B and E4B decode image tokens causally; the larger Gemma 4 models read a picture in both
        // directions in their window layers (`Model::picture_block_end`), which `pictures::chunks` keeps whole in one
        // pass.
        // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd.cpp mtmd_decode_use_non_causal
        Ok(projector)
    }

    /// Whether this session takes pictures ([`SessionOptions::projector`]).
    pub fn takes_pictures(&self) -> bool {
        self.projector.is_some()
    }

    /// Opens a GGUF file: tokenizer, template and sampler defaults all come from its metadata.
    fn open_gguf(path: &Path, options: SessionOptions) -> Result<Self> {
        let file = formats::read_file(path, &options.read)?;
        if file.provenance.format_id != "gguf" {
            return Err(Error::Unsupported {
                path: path.to_path_buf(),
                detail: "a model is a GGUF file or a Hugging Face directory; give the directory, not a file in it"
                    .into(),
            });
        }
        // A split model: its other parts' tensors with the first's.
        let file = formats::gguf::join_parts(file, path, &options.parts, &options.read)?;
        // The architecture first: of everything that can be unsupported in a file, it is the one a
        // user can act on (by choosing another model).
        crate::model::config::Architecture::from_gguf(&file.metadata, path)?;
        let mut warnings: Vec<String> = file.provenance.warnings.iter().map(|w| w.to_string()).collect();
        let gguf_tokenizer = GgufTokenizer::from_metadata(&file.metadata, path)?;
        warnings.extend(gguf_tokenizer.warnings().iter().map(|w| w.to_string()));
        let tokenizer = Tokenizer::Gguf(Box::new(gguf_tokenizer));

        let template = match &options.chat_template {
            Some(source) => ChatTemplate::new(source)?,
            None => ChatTemplate::from_gguf_metadata(&file.metadata)?.ok_or_else(|| Error::Unsupported {
                path: path.to_path_buf(),
                detail: "the file has no tokenizer.chat_template; give one in SessionOptions::chat_template".into(),
            })?,
        };
        // A template given by the caller is the one template; else the file may name one for requests with tools.
        let tool_template = options
            .chat_template
            .is_none()
            .then(|| ChatTemplate::tool_use_from_gguf_metadata(&file.metadata))
            .flatten();
        let text_of = |id: Option<u32>| id.and_then(|t| tokenizer.token_text(t)).map(str::to_string);
        let special =
            SpecialTokens { bos: text_of(tokenizer.bos()), eos: text_of(tokenizer.eos()), ..SpecialTokens::default() };

        let mut sampling = options.sampling.clone();
        warnings.extend(sampling.apply_gguf_defaults(&file.metadata, options.user_set)?);

        let n_ctx_train = ModelConfig::from_gguf(&file.metadata, path)?.n_ctx_train;
        let n_ctx = options.n_ctx.unwrap_or(n_ctx_train.min(DEFAULT_CTX_CAP));
        let model = Model::from_gguf(&file, n_ctx)?;
        warnings.extend(model.config().notes.iter().cloned());
        if tokenizer.n_vocab() != model.config().n_vocab {
            return Err(Error::Malformed {
                path: path.to_path_buf(),
                format: "gguf",
                detail: "the tokenizer and the model disagree on the vocabulary size".into(),
            });
        }
        let end_of_generation = tokenizer.end_of_generation().to_vec();
        let mut session = Self::assemble(
            model,
            n_ctx,
            tokenizer,
            template,
            special,
            sampling,
            end_of_generation,
            warnings,
            &options,
        )?;
        session.tool_template = tool_template;
        session.find_draft_table(&options, path, Some(&file), &|| crate::draft_table::gguf_tokens(&file.metadata));
        Ok(session)
    }

    /// Opens a Hugging Face directory.
    ///
    /// ```text
    ///   config.json, *.safetensors -> model::hf_checkpoint (GGUF names and keys) -> Model
    ///   tokenizer.json -> tokenizer::hf       tokenizer_config.json and the other sidecars ->
    ///                                         BOS/EOS, chat template (tokenizer::hf_sidecars)
    ///   generation_config.json -> sampler defaults, the tokens that end a reply
    /// ```
    ///
    /// A directory with no `tokenizer.json` and a SentencePiece `tokenizer.model` takes another way
    /// for the tokenizer, see [`Session::open_hf_sentencepiece`].
    fn open_hf(path: &Path, options: SessionOptions) -> Result<Self> {
        let unsupported = |detail: &str| Error::Unsupported { path: path.to_path_buf(), detail: detail.into() };
        let dir = HfDirectory::open(path)?;

        // What config.json says first: whether tenslib runs the architecture at all, as `open_gguf` checks
        // `general.architecture` first, so that a directory it cannot run is told so before anything else about
        // it (tenslib issue 6). It reads only the parsed config.json; the model reads it again later.
        crate::model::hf_checkpoint::config_dict(&dir.config, &path.join("config.json"))?;

        // Then the tokenizer: it is quick, and its errors should not wait for the weights.
        let Some(tokenizer_json) = dir.tokenizer_json.as_deref() else {
            return Self::open_hf_sentencepiece(path, &dir, options);
        };
        let mut hf_tokenizer = HfTokenizer::from_file(tokenizer_json)?;
        let mut sidecars = hf_sidecars::load(path)?;
        sidecars.apply(&mut hf_tokenizer);
        let mut warnings: Vec<String> = hf_tokenizer.warnings().iter().map(|w| w.to_string()).collect();
        warnings.extend(sidecars.warnings.iter().map(|w| w.to_string()));

        let template = match options.chat_template.as_ref().or(sidecars.chat_template.as_ref()) {
            Some(source) => ChatTemplate::new(source)?,
            None => {
                return Err(unsupported(
                    "the directory has no chat template; give one in SessionOptions::chat_template",
                ));
            }
        };
        // A directory may name several templates: `tool_use` is used when the request gives tools and the
        // directory has one, else `default`.
        // UPSTREAM transformers v5.22.2 tokenization_utils_base.py PreTrainedTokenizerBase.get_chat_template
        let tool_template = match (&options.chat_template, &sidecars.tool_use_template) {
            (None, Some(source)) => ChatTemplate::new(source).ok(),
            _ => None,
        };

        let (sampling, listed) = Self::hf_generation(&dir, &options, &mut warnings)?;
        // DECISION: when no eos_token_id is given, the tokenizer's EOS token ends a reply. transformers
        // would generate up to its length limit; a chat that cannot end a turn is of no use.
        if !listed.is_empty() {
            hf_tokenizer.set_end_of_generation(listed);
        } else if hf_tokenizer.end_of_generation().is_empty() {
            warnings.push(
                "neither generation_config.json nor the tokenizer names an end-of-sequence token; replies end \
                 only at the context limit or when interrupted"
                    .to_string(),
            );
        }
        let tokenizer = Tokenizer::Hf(Box::new(hf_tokenizer));

        let mut notes = Vec::new();
        let (model, n_ctx) = Self::hf_model(path, &dir, &options, &tokenizer, &mut warnings, &mut notes)?;
        let end_of_generation = tokenizer.end_of_generation().to_vec();
        let special = sidecars.special.clone();
        let mut session = Self::assemble(
            model,
            n_ctx,
            tokenizer,
            template,
            special,
            sampling,
            end_of_generation,
            warnings,
            &options,
        )?;
        session.notes.extend(notes);
        session.tool_template = tool_template;
        let round_trip = |text: &str| -> Option<String> {
            let Tokenizer::Hf(hf) = &session.tokenizer else { return None };
            String::from_utf8(hf.decode(&hf.encode(text, false, true).ok()?, false, true)).ok()
        };
        // The directory's vocabulary as a conversion would hold it is built only where there is a table to compare it with.
        let wanted = options.draft_table.is_some()
            || options.learn_drafts.is_some()
            || path.join(crate::draft_table::DIRECTORY_FILE).is_file();
        let tokens = if wanted { crate::draft_table::directory_tokens(&dir, &round_trip) } else { None };
        session.find_draft_table(&options, path, None, &|| tokens.clone());
        Ok(session)
    }

    /// Opens a Hugging Face directory that has a SentencePiece `tokenizer.model` and no
    /// `tokenizer.json`.
    ///
    /// ```text
    ///   tokenizer.model, tokenizer_config.json, ... -> tokenizer::hf_vocab (the GGUF tokenizer keys
    ///        a GGUF converter would write) -> tokenizer::gguf, and the chat template
    ///   config.json, *.safetensors, generation_config.json: as in `open_hf`
    /// ```
    ///
    /// The tokenizer is read as the converted GGUF file's, not as transformers reads the directory's;
    /// `tokenizer/hf_vocab.rs` says why.
    fn open_hf_sentencepiece(path: &Path, dir: &HfDirectory, options: SessionOptions) -> Result<Self> {
        let unsupported = |detail: &str| Error::Unsupported { path: path.to_path_buf(), detail: detail.into() };
        if dir.tokenizer_model.is_none() {
            return Err(unsupported("the directory has neither a tokenizer.json nor a SentencePiece tokenizer.model"));
        }
        let keys = crate::model::hf_checkpoint::sentencepiece_keys(dir)?;
        let gguf_tokenizer = GgufTokenizer::from_metadata(&keys, path)?;
        let mut warnings = vec![
            "the directory has no tokenizer.json: its tokenizer.model is used with its own vocabulary and scores, \
             which can differ from transformers' tokenizer in rare cases"
                .to_string(),
        ];
        warnings.extend(gguf_tokenizer.warnings().iter().map(|w| w.to_string()));
        let tokenizer = Tokenizer::Gguf(Box::new(gguf_tokenizer));

        let template = match &options.chat_template {
            Some(source) => ChatTemplate::new(source)?,
            None => ChatTemplate::from_gguf_metadata(&keys)?.ok_or_else(|| {
                unsupported("the directory has no chat template; give one in SessionOptions::chat_template")
            })?,
        };
        let tool_template =
            options.chat_template.is_none().then(|| ChatTemplate::tool_use_from_gguf_metadata(&keys)).flatten();
        let text_of = |id: Option<u32>| id.and_then(|t| tokenizer.token_text(t)).map(str::to_string);
        let special =
            SpecialTokens { bos: text_of(tokenizer.bos()), eos: text_of(tokenizer.eos()), ..SpecialTokens::default() };

        let (sampling, listed) = Self::hf_generation(dir, &options, &mut warnings)?;
        let mut notes = Vec::new();
        let (model, n_ctx) = Self::hf_model(path, dir, &options, &tokenizer, &mut warnings, &mut notes)?;
        // DECISION: a reply ends at any token llama.cpp would stop at for the converted file (its
        // end-of-generation tokens) and at any id generation_config.json lists. The first is what the tokenizer is
        // modelled on; the second is what the directory itself says, and costs nothing to honour.
        let mut end_of_generation = tokenizer.end_of_generation().to_vec();
        end_of_generation.extend(listed.into_iter().filter(|&id| (id as usize) < tokenizer.n_vocab()));
        end_of_generation.sort_unstable();
        end_of_generation.dedup();
        let mut session = Self::assemble(
            model,
            n_ctx,
            tokenizer,
            template,
            special,
            sampling,
            end_of_generation,
            warnings,
            &options,
        )?;
        session.notes.extend(notes);
        session.tool_template = tool_template;
        session.find_draft_table(&options, path, None, &|| crate::draft_table::gguf_tokens(&keys));
        Ok(session)
    }

    /// The sampler settings and the listed end-of-sequence ids of a Hugging Face directory.
    fn hf_generation(
        dir: &HfDirectory,
        options: &SessionOptions,
        warnings: &mut Vec<String>,
    ) -> Result<(SamplerParams, Vec<u32>)> {
        // When generation_config.json is missing, transformers builds the generation config from the
        // keys of config.json that are not null. A null reads as absent in both uses below, so
        // config.json itself can stand in.
        // UPSTREAM transformers v5.22.2 generation/configuration_utils.py GenerationConfig.from_model_config
        let empty = serde_json::Map::new();
        let generation = match &dir.generation_config {
            Some(generation) => generation.as_object().unwrap_or(&empty),
            None => dir.config.as_object().unwrap_or(&empty),
        };
        let mut sampling = options.sampling.clone();
        warnings.extend(sampling.apply_generation_config(generation, options.user_set));
        sampling.validate()?;

        // eos_token_id may be one id or a list; transformers stops a sequence when its last token is
        // any listed id.
        // UPSTREAM transformers v5.22.2 generation/stopping_criteria.py EosTokenCriteria
        let listed: Vec<u32> = match generation.get("eos_token_id") {
            Some(Value::Array(ids)) => {
                ids.iter().filter_map(Value::as_u64).filter_map(|id| id.try_into().ok()).collect()
            }
            Some(id) => id.as_u64().and_then(|id| id.try_into().ok()).into_iter().collect(),
            None => Vec::new(),
        };
        Ok((sampling, listed))
    }

    /// The model of a Hugging Face directory and its context length, checked against the tokenizer.
    fn hf_model(
        path: &Path,
        dir: &HfDirectory,
        options: &SessionOptions,
        tokenizer: &Tokenizer,
        warnings: &mut Vec<String>,
        notes: &mut Vec<String>,
    ) -> Result<(Model, usize)> {
        let checkpoint = HfCheckpoint::load(dir, &options.read)?;
        // The note that config.json was completed from tenslib's table of transformers' defaults changes nothing a
        // user can see or do: a note, not a warning.
        for warning in &checkpoint.file.provenance.warnings {
            if crate::model::hf_checkpoint::is_defaults_note(warning) {
                notes.push(warning.to_string());
            } else {
                warnings.push(warning.to_string());
            }
        }
        let n_vocab = Some(checkpoint.n_vocab);
        let n_ctx_train = ModelConfig::from_gguf_with_vocab(&checkpoint.file.metadata, path, n_vocab)?.n_ctx_train;
        let n_ctx = options.n_ctx.unwrap_or(n_ctx_train.min(DEFAULT_CTX_CAP));
        let model = Model::from_canonical(&checkpoint.file, n_ctx, n_vocab)?;
        warnings.extend(model.config().notes.iter().cloned());
        // The embedding may have spare rows (Qwen2.5: 151936 rows for 151665 tokens). The other way
        // round also occurs: Gemma 3's text models have a token for images, `<image_soft_token>`, one
        // id past the embedding, which only the vision models have a row for.
        //
        // DECISION: a tokenizer with more tokens than the embedding has rows is a note, not a refusal
        // or a warning (a note since 2026-12-14: the owner found the warning would make a user think the
        // model broken). transformers loads such a directory, and text that does not hold one of the extra
        // tokens runs normally. Text that does is refused when it is run ([`Model::forward`]: "token
        // id ... is outside the vocabulary"), so nothing is computed from a row that does not exist.
        let (n_tokens, n_rows) = (tokenizer.n_vocab(), model.config().n_vocab);
        if n_tokens > n_rows {
            notes.push(format!(
                "the tokenizer has {n_tokens} tokens and the model's embedding {n_rows} rows: a message that \
                 holds one of the last {} tokens cannot be run",
                n_tokens - n_rows
            ));
        }
        Ok((model, n_ctx))
    }

    /// Puts the parts of a session together, with an empty conversation and cache.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        model: Model,
        n_ctx: usize,
        tokenizer: Tokenizer,
        template: ChatTemplate,
        special: SpecialTokens,
        sampling: SamplerParams,
        end_of_generation: Vec<u32>,
        mut warnings: Vec<String>,
        options: &SessionOptions,
    ) -> Result<Self> {
        let mut model = model;
        model.set_precision(options.precision);
        // A model made for embeddings (its file gives a pooling) chats badly: say so, and what to use.
        if model.config().pooling != crate::embedding::Pooling::None {
            warnings.push(format!(
                "this model is made for embeddings (it pools its hidden states, {}): its replies in a chat are not \
                 meant to be read; it gives vectors for texts, or scores for documents if it is a reranker",
                model.config().pooling.name()
            ));
        }
        // The draft first: it must fit wholly on the GPU, and the model takes what room is left.
        // A Gemma 4 assistant given as the draft is no model of its own: it drafts from this model's cache,
        // once the model is placed (below).
        let assistant_file = match &options.draft {
            Some(d) => Self::assistant_file(d, options)?,
            None => None,
        };
        let draft = match &options.draft {
            Some(_) if assistant_file.is_some() => None,
            Some(d) => Self::open_draft(&mut model, &tokenizer, n_ctx, d, options, &mut warnings)?,
            None => None,
        };
        // A quantised cache where it can be: set before the placement, which sizes the cache by it.
        let (kt, vt) = options.cache_types;
        if kt.is_quantised() || vt.is_quantised() {
            let c = model.config();
            let why = if options.precision != crate::model::Precision::Fast {
                Some("a quantised cache is a fast-mode setting (the exact mode keeps the default, F16)")
            } else if c.mla.is_some() {
                Some("this model's latent attention keeps its own cache")
            } else if c.layers.iter().any(|l| !l.d.is_multiple_of(32)) {
                Some("its heads are not a multiple of 32 values, the quantised types' block")
            } else if c.hyper.is_some() || c.inkling.is_some() || c.nemochonk.is_some() {
                // Their GPU passes (Model::forward_gpu's hyper-connection path, inkling.rs) read F16 alone, and
                // refused every call when the default (q8_0) was taken: qwen4exp failed to reply at all in 0.4.0.
                Some("this model's GPU pass keeps its keys and values in F16")
            } else {
                None
            };
            match why {
                Some(why) if !options.cache_types_preferred => warnings.push(format!("the KV cache is F16: {why}")),
                Some(_) => {}
                None => model.set_cache_types(kt, vt),
            }
        }
        // A DFlash draft is no model of its own either. In the fast mode its matrices go to the GPU before the
        // model's, which takes what room is left, as a draft model's do; in the exact mode after them, where there is
        // room (it is used there only by a model that fits wholly, below).
        let fast = options.precision == crate::model::Precision::Fast;
        let mut dspark = match (&assistant_file, &options.draft) {
            (Some(file), Some(d)) if crate::model::Dflash::is_dflash(file) => {
                match Self::open_dspark(file, &model, options) {
                    Ok(mut draft) => {
                        let placed = fast && Self::place_dspark(&mut draft, options);
                        Some((draft, placed))
                    }
                    Err(error) => {
                        warnings.push(format!("the draft {} is not used: {error}", d.path.display()));
                        None
                    }
                }
            }
            _ => None,
        };
        // The MTP head that drafts, where asked for: the model's own block, or a file of the head alone given as the draft.
        // It runs beside the model on its GPU, so room is kept there for its weights and cache, and for the model's
        // recurrent states after each proposed token (`KvCache::prepare_rewind`), before the model takes the rest.
        let head_file = assistant_file.as_ref().filter(|f| crate::model::MtpHead::is_head_file(f));
        let mut own = match (head_file, &options.draft) {
            (Some(file), Some(d)) => match Self::open_mtp_file(file, &model, n_ctx) {
                Ok(head) => Some((Some(head), d.max_tokens)),
                Err(error) => {
                    warnings.push(format!("the MTP head {} is not used: {error}", d.path.display()));
                    None
                }
            },
            _ => options.mtp.filter(|&m| m > 0).map(|max| (model.take_mtp(), max)),
        };
        let draft_room = match &mut own {
            Some((Some(head), max)) if draft.is_none() => {
                let slots = ((*max).min(DRAFT_MOST) + 2) as u64;
                let head_bytes = head.model_mut().weight_bytes() + head.model().kv_cache_bytes(n_ctx);
                head_bytes + slots * model.kv_cache_bytes(0)
            }
            _ => 0,
        };
        // A context the user did not choose may be made smaller so that the whole model fits on the GPU.
        let mut n_ctx = n_ctx;
        let mut plan = None;
        let mut loading = Loading { progress: options.progress.as_ref(), done: 0, total: model.weight_bytes() };
        let mut device = place(
            &mut model,
            options.device,
            (options.gpu_weight_bytes, draft_room, options.expert_store),
            &mut n_ctx,
            options.n_ctx.is_none(),
            &mut warnings,
            &mut plan,
            &mut |to, bytes| loading.add(to, bytes),
        )?;
        // Then the weights that stay in CPU memory (`Model::read_in`).
        model.read_in(&mut |bytes| loading.add(tensmem::DeviceId::CPU, bytes));
        // The 4-bit prompt mode, once the GPU pass is set up.
        if options.fp4_prompts {
            let fp4 = model.has_matrices_of(tensmath::DTypeId::GgmlNvfp4)
                || model.has_matrices_of(tensmath::DTypeId::GgmlMxfp4);
            if options.precision != crate::model::Precision::Fast {
                warnings.push("the 4-bit prompt mode is part of the fast mode: off in the exact mode".to_string());
            } else if !model.set_fp4_prompts(true) {
                warnings.push(
                    "the 4-bit prompt mode needs an RTX 50 series GPU (compute capability 12.x) running the whole \
                     forward pass: off"
                        .to_string(),
                );
            } else if !fp4 {
                warnings.push(
                    "the 4-bit prompt mode applies to NVFP4 and MXFP4 weights, and this model has none".to_string(),
                );
            }
        }
        // A quantised cache is kept in GPU memory only, where the whole forward pass runs.
        let (kt, vt) = model.cache_types();
        if (kt.is_quantised() || vt.is_quantised()) && !model.gpu_forward_enabled() {
            if !options.cache_types_preferred {
                warnings.push(
                    "the KV cache is F16: a quantised cache is kept in GPU memory, and this model does not run wholly \
                     there"
                        .into(),
                );
            }
            model.set_cache_types(Default::default(), Default::default());
        }
        let mut cache = model.new_cache(n_ctx)?;
        if model.gpu_forward_enabled() && !cache.is_on_gpu() {
            // Room was checked before the weights went over; another program may have taken it since.
            warnings
                .push("the KV cache did not fit on the GPU after all; only the matrix products run there".to_string());
            device = device.replacen(')', "; matrix products only)", 1);
        }
        // A recurrent state (Qwen3.5, LFM2) is kept after each token of a check, to go back to after a refused
        // proposal (`KvCache::rewind`): the model's for its token and the proposals, the draft's for its proposals.
        let mut draft = draft;
        if let Some(d) = &mut draft
            && !(cache.prepare_rewind(d.max_tokens + 1)? && d.session.cache.prepare_rewind(d.max_tokens)?)
        {
            warnings.push(format!(
                "the draft model is not used: the recurrent states of {} could not be kept after each proposed token \
                 (they are kept in GPU memory only, and need room there)",
                if cache.has_recurrent_state() { "this model" } else { "the draft" }
            ));
            draft = None;
        }
        // The model's own MTP block, where asked for and the file has one; a draft model proposes instead. A file of the
        // model's MTP head alone, given as the draft, drafts as the block would.
        // UPSTREAM llama.cpp a9d9b7e28652 common/speculative.cpp common_speculative_impl_draft_mtp
        let mut mtp = None;
        if let Some((head, max)) = own {
            let max = max.min(DRAFT_MOST);
            match head {
                None => warnings.push("the model has no MTP block to draft with".into()),
                Some(_) if draft.is_some() => {
                    warnings.push("the MTP block does not draft: the draft model proposes".into());
                }
                // DECISION: not where experts are held on the CPU, in either mode: a check of several tokens then reads
                // each token's experts there, which costs more than the proposals save. Qwen4-35B-A3B with part of its
                // experts on the CPU, its MTP file drafting 2.85 tokens a round: 47 to 65 tokens/s on three replies,
                // against 59 without it.
                Some(_) if model.experts_held_on_cpu() => warnings.push(
                    "the MTP block does not draft: some of the model's experts are on the CPU, and its check of several \
                     tokens reads each token's experts there, which costs more than the proposals save"
                        .into(),
                ),
                Some(_) if !cache.prepare_rewind(max + 1)? => warnings.push(
                    "the MTP block does not draft: the recurrent states could not be kept after each proposed token"
                        .into(),
                ),
                Some(mut head) => {
                    head.model_mut().set_precision(options.precision);
                    // On the model's GPU, where the model runs wholly there: the head is one block and its output.
                    if model.gpu_forward_enabled() {
                        let where_ = place_drafter(head.model_mut(), options.device, n_ctx, &mut loading);
                        log::info!("the MTP block drafts on {where_}");
                    }
                    head.model_mut().read_in(&mut |_| {});
                    let cache = head.new_cache(n_ctx)?;
                    let head = DraftHead::Block(Box::new(MtpBlock { head, cache, tokens: Vec::new() }));
                    mtp = Some(MtpDraft { head, hidden: Vec::new(), hidden_from: 0, max_tokens: max });
                }
            }
        }
        if let (Some((mut draft, mut placed)), Some(d)) = (dspark.take(), &options.draft) {
            if mtp.is_some() {
                warnings.push("the MTP block does not draft: the draft model proposes".into());
            }
            mtp = None;
            // A check runs the token and the proposals in one call, as prompt lookup's does: used where that call
            // costs less than its tokens one at a time (prompt lookup's rules, below), with the states kept to go back
            // past refused proposals. And each round's head is the model's whole output for every proposal, with a
            // matrix as large of the draft's own: used where those products are on the GPU.
            let max = d.max_tokens.min(draft.max_tokens()).min(DRAFT_MOST);
            let whole = model.gpu_forward_enabled() && cache.is_on_gpu();
            let exact = !fast;
            let mut why = if max == 0 {
                Some("it may propose no tokens (a draft of 0 tokens)")
            } else if !whole {
                Some("its proposals are computed on the GPU, and the model does not run wholly there")
            } else if exact {
                // DECISION: not in the exact mode, and in the fast mode only because it was asked for by name, with
                // its expected effect said in the log. With the whole model on the GPU and 3 proposals at most, the
                // fast mode is about 15% slower on a reply that repeats little and about 13% faster on one that
                // repeats text; more proposals are slower still. The exact mode is slower in both cases: the model's
                // check of 4 tokens takes more than twice what one token takes, and the draft's own pass adds to
                // that. With part of the experts on the CPU there is no gain either.
                Some("in the exact mode a check of several tokens takes longer than the tokens one at a time")
            } else if !cache.prepare_rewind(max + 1)? {
                Some("the model's states could not be kept after each proposed token")
            } else {
                None
            };
            if why.is_none() && !placed {
                placed = Self::place_dspark(&mut draft, options);
                if !placed {
                    why = Some("its matrices did not fit on the GPU beside the model");
                }
            }
            match why {
                Some(why) => {
                    warnings.push(format!("the draft {} is not used: {why}", d.path.display()));
                    draft.leave_gpu();
                }
                None => {
                    let visits = model.feature_layers().expect("a DFlash draft opens for a model that keeps features");
                    cache.keep_features(draft.target_layers(), visits);
                    // The effect measured is DSpark's on Inkling-2-Mini (the DECISION above); DFlash2's is not measured.
                    if draft.is_dspark() {
                        log::info!(
                            "the DSpark draft proposes up to {max} tokens; on this model's GPU pass a check of several \
                             tokens costs about as much as it saves (faster where the reply repeats text, slower \
                             elsewhere)"
                        );
                    } else {
                        log::info!("the DFlash2 draft proposes up to {max} tokens");
                    }
                    let head = DraftHead::Dspark(Box::new(DsparkHead { cache: draft.new_cache(), draft }));
                    mtp = Some(MtpDraft { head, hidden: Vec::new(), hidden_from: 0, max_tokens: max });
                }
            }
        } else if let (Some(file), Some(d)) = (&assistant_file, &options.draft)
            && !crate::model::Dflash::is_dflash(file)
            && head_file.is_none()
        {
            if mtp.is_some() {
                warnings.push("the MTP block does not draft: the assistant proposes".into());
            }
            match Self::open_assistant(file, &model, &cache, n_ctx, d.max_tokens, options, &mut loading) {
                Ok(head) => mtp = Some(head),
                Err(error) => {
                    warnings.push(format!("the assistant {} is not used: {error}", d.path.display()));
                    mtp = None;
                }
            }
        }
        // Prompt lookup's checks are calls of several tokens, as a draft's are, and refused where those cost what they save:
        // the same rules as for a draft model (`open_draft`), and a recurrent state kept after each token.
        let most = match options.precision {
            crate::model::Precision::Exact => DRAFT_MOST,
            _ => LOOKUP_TOKENS,
        };
        let mut lookup = options.lookup.unwrap_or(0).min(most);
        if mtp.is_some() {
            lookup = 0;
        }
        if lookup > 0 {
            let whole = model.gpu_forward_enabled() && cache.is_on_gpu();
            let exact = options.precision == crate::model::Precision::Exact;
            // On mixtures that keep some of their experts on the CPU, the whole pass on the GPU, a check needs the experts of
            // several tokens, and the more of them there are the more are missing from the GPU. The exact mode was 3 to 11%
            // slower with lookup even on a reply that repeats a list three times. In the fast mode, since the GPU keeps the
            // experts in use (2026-12-27, edits as in LOOKUP_TOKENS, tokens a second without and with lookup): Qwen3-30B-A3B
            // Q4_K_M 121 and 92, gemma-4-26B IQ4_XS with 7 GiB 74 and 55; no better with longer runs, or after long matches alone.
            let why = if draft.is_some() {
                Some("the draft model proposes".to_string())
            } else if exact && (!whole || model.experts_held_on_cpu()) {
                Some(
                    "in the exact mode the CPU's products of several tokens take about as long as each token's alone, \
                     and some of this model's run there"
                        .to_string(),
                )
            } else if model.config().n_expert > 0 && (!whole || model.experts_held_on_cpu()) {
                Some("this mixture's experts are not all on the GPU, and a check reads several tokens' experts".into())
            } else if !cache.prepare_rewind(lookup + 1)? {
                Some("the recurrent states could not be kept after each proposed token".into())
            } else {
                None
            };
            // DECISION: said in the log, not as a warning: tensrun asks for prompt lookup by default, and a model it does not
            // pay for is not something the user did wrong (a draft model, asked for by name, is warned about).
            if let Some(why) = why {
                log::info!("prompt lookup is not used: {why}");
                lookup = 0;
            }
        }
        let checks_cost_more = checks_cost_more(&model);
        let release = GpuRelease::for_session(options.device, &device);
        release.hold_working_memory();
        let prompt_disk = match &options.prompt_cache_dir {
            Some(dir) if options.prompt_cache_disk_bytes > 0 => {
                let (kt, vt) = model.cache_types();
                let identity = format!(
                    "{} | {:?} | cache {} {} | gpu {} | context {} | tenslib {}",
                    options.prompt_cache_identity,
                    options.precision,
                    kt.name(),
                    vt.name(),
                    cache.is_on_gpu(),
                    n_ctx,
                    env!("CARGO_PKG_VERSION")
                );
                prompt_store::DiskStore::open(dir, &identity, options.prompt_cache_disk_bytes)
            }
            _ => None,
        };
        let (warnings, notes) = sort_messages(warnings);
        Ok(Session {
            model,
            tokenizer,
            template,
            special,
            sampler: Sampler::new(sampling),
            cache,
            cached: Vec::new(),
            sampler_seen: 0,
            constraint: None,
            gate: None,
            vocabulary: OnceLock::new(),
            chat_reader: OnceLock::new(),
            tool_template: None,
            tool_reader: OnceLock::new(),
            projector: None,
            pictures: pictures::Pictures::default(),
            shown: Vec::new(),
            to_show: Vec::new(),
            picture_sizes: None,
            directory: None,
            checkpoint: None,
            pooling_override: None,
            messages: Vec::new(),
            end_of_generation,
            warnings,
            notes,
            device,
            plan,
            draft,
            mtp,
            lookup,
            lookup_run: 0,
            checks_cost_more,
            // TENSLIB_GRAMMAR_DRAFTS=0 turns them off whatever the options say, to compare.
            draft_table: None,
            learner: None,
            learner_proposes: false,
            grammar_drafts: options.grammar_drafts
                && std::env::var_os("TENSLIB_GRAMMAR_DRAFTS").is_none_or(|v| v != "0"),
            prompt_cache: PromptCache::new(options.prompt_cache_bytes),
            prompt_disk,
            prompt_disk_pending: None,
            release,
            #[cfg(feature = "cuda")]
            by_block: true,
            placed_by: (options.device, options.gpu_weight_bytes, options.expert_store),
            gpu_return: None,
        })
    }

    /// Opens the draft model of `options` for `model` ([`DraftOptions`]), on the same device, in the fast mode
    /// (it only proposes; the model decides), with a context of `n_ctx` tokens. `None`, with a warning, where it
    /// cannot serve.
    ///
    /// # Errors
    ///
    /// Errors opening the draft model.
    /// The file of the draft `d` when it is a Gemma 4 assistant (`gemma4-assistant`), which drafts from the model's own
    /// cache; `None` for a draft model of its own (or a directory).
    ///
    /// # Errors
    ///
    /// The file's, where it cannot be read.
    fn assistant_file(d: &DraftOptions, options: &SessionOptions) -> Result<Option<crate::canonical::CanonicalFile>> {
        if !d.path.is_file() {
            return Ok(None);
        }
        let file = formats::read_file(&d.path, &options.read)?;
        let drafter = crate::model::Assistant::is_assistant(&file)
            || crate::model::Dflash::is_dflash(&file)
            || crate::model::MtpHead::is_head_file(&file);
        Ok((file.provenance.format_id == "gguf" && drafter).then_some(file))
    }

    /// The MTP head of a file that holds it alone ([`crate::model::MtpHead::is_head_file`]), for `model`: its
    /// architecture, vocabulary and width the model's, and its rows the model's hidden states.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] where the head is not `model`'s; those of [`crate::model::MtpHead::from_canonical`].
    fn open_mtp_file(
        file: &crate::canonical::CanonicalFile,
        model: &Model,
        n_ctx: usize,
    ) -> Result<crate::model::MtpHead> {
        let unsupported = |detail: String| Error::Unsupported { path: file.provenance.source_path.clone(), detail };
        let head = crate::model::MtpHead::from_canonical(file, n_ctx, None)?
            .ok_or_else(|| unsupported("its architecture has no MTP head tenslib drafts with".into()))?;
        let (h, m) = (head.model().config(), model.config());
        let width = m.hyper.as_ref().map_or(1, |hy| hy.streams) * m.n_embd;
        if h.arch != m.arch || h.n_vocab != m.n_vocab || head.hidden_width() != width {
            return Err(unsupported(format!(
                "it is a head of another model ({} with {} tokens and rows of {}, the model {} with {} and {width})",
                h.arch.name(),
                h.n_vocab,
                head.hidden_width(),
                m.arch.name(),
                m.n_vocab
            )));
        }
        Ok(head)
    }

    /// A DFlash draft for `model`, its products in the session's mode.
    ///
    /// # Errors
    ///
    /// Those of [`crate::model::Dflash::from_canonical`].
    fn open_dspark(
        file: &crate::canonical::CanonicalFile,
        model: &Model,
        options: &SessionOptions,
    ) -> Result<crate::model::Dflash> {
        let mut draft = crate::model::Dflash::from_canonical(file, model)?;
        draft.matrices_mut().into_iter().for_each(|m| m.set_precision(options.precision));
        Ok(draft)
    }

    /// Copies a DFlash draft's matrices to the GPU the session is asked onto: whether they are all there. Where one
    /// does not fit (or there is no such GPU), none stays.
    fn place_dspark(draft: &mut crate::model::Dflash, options: &SessionOptions) -> bool {
        #[cfg(feature = "cuda")]
        {
            let ordinal = match options.device {
                DeviceChoice::Cpu | DeviceChoice::Metal => None,
                DeviceChoice::Auto => Some(0),
                DeviceChoice::Cuda(n) => Some(n),
            };
            if let Some(gpu) = ordinal.and_then(|n| crate::kernels::cuda::Gpu::open(n).ok()) {
                if draft.matrices_mut().into_iter().all(|m| m.place_on_gpu(&gpu).unwrap_or(false)) {
                    return true;
                }
                draft.leave_gpu();
            }
        }
        let _ = (draft, options);
        false
    }

    /// A Gemma 4 assistant for `model`, placed where the model's cache is, which it reads.
    ///
    /// The assistant cannot run without the model's context beside it, so its blocks run where the model's cache
    /// is: on the GPU when the cache is there, or not at all.
    ///
    /// DECISION: used in both modes, as a draft model is where the whole model runs on the GPU. With the smallest
    /// Gemma 4 model and its assistant, the fast mode generates about a quarter faster with 1 or 2 proposals at
    /// most (about 58% of single proposals kept); the exact mode is about a quarter slower, since an exact check of
    /// several tokens of so small a model costs nearly what running them one at a time does. The replies are the
    /// model's own either way. The effect on the larger models' assistants is not known.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when it may propose no tokens or cannot run where the cache is; those of
    /// [`crate::model::Assistant::from_canonical`].
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-context.cpp llama_context::llama_context (LLM_ARCH_GEMMA4_ASSISTANT)
    #[allow(clippy::too_many_arguments)]
    fn open_assistant(
        file: &crate::canonical::CanonicalFile,
        model: &Model,
        cache: &KvCache,
        n_ctx: usize,
        max_tokens: usize,
        options: &SessionOptions,
        loading: &mut Loading,
    ) -> Result<MtpDraft> {
        let path = file.provenance.source_path.clone();
        if max_tokens == 0 {
            return Err(Error::Unsupported { path, detail: "it may propose no tokens (a draft of 0 tokens)".into() });
        }
        let mut head = crate::model::Assistant::from_canonical(file, model, n_ctx)?;
        head.model_mut().set_precision(options.precision);
        if cache.is_on_gpu() {
            let where_ = place_drafter(head.model_mut(), options.device, n_ctx, loading);
            if !head.model().gpu_forward_enabled() {
                return Err(Error::Unsupported {
                    path,
                    detail: format!("the model's cache is on the GPU, and the assistant would run on {where_}"),
                });
            }
            log::info!("the assistant drafts on {where_}");
        }
        head.model_mut().read_in(&mut |_| {});
        let head = DraftHead::Assistant(Box::new(head));
        Ok(MtpDraft { head, hidden: Vec::new(), hidden_from: 0, max_tokens: max_tokens.min(DRAFT_MOST) })
    }

    fn open_draft(
        model: &mut Model,
        tokenizer: &Tokenizer,
        n_ctx: usize,
        options: &DraftOptions,
        session: &SessionOptions,
        warnings: &mut Vec<String>,
    ) -> Result<Option<Draft>> {
        let path = options.path.display();
        let mut refuse = |why: String| {
            warnings.push(format!("the draft model {path} is not used: {why}"));
            Ok(None)
        };
        if options.max_tokens == 0 {
            return refuse("it may propose no tokens (a draft of 0 tokens)".into());
        }
        let mut draft = Session::open(
            &options.path,
            SessionOptions {
                read: session.read,
                parts: options.parts.clone(),
                n_ctx: Some(n_ctx),
                device: session.device,
                precision: crate::model::Precision::Fast,
                progress: session.progress.as_ref().map(Progress::for_draft),
                ..SessionOptions::default()
            },
        )?;
        // The same tokens under the same ids; a few padding ids more or fewer are allowed, as llama.cpp does.
        let (ours, theirs) = (tokenizer.n_vocab(), draft.tokenizer.n_vocab());
        if ours.abs_diff(theirs) > 128 {
            return refuse(format!("its vocabulary has {theirs} tokens, this model's {ours}"));
        }
        // DECISION: a few ids may differ. A proposal only has to be what the model draws to be kept, and every kept
        // token is drawn from the model's own logits, so a differing id costs at most a refused proposal; the
        // reply cannot change. gemma-4-E2B and gemma-4-26B-A4B differ in one id of 262,144 (a token pruned from
        // one of them). More than 1% differing is another vocabulary, whose proposals would rarely be kept.
        let shared_ids = ours.min(theirs) as u32;
        let differing: Vec<u32> =
            (0..shared_ids).filter(|&id| tokenizer.token_text(id) != draft.tokenizer.token_text(id)).collect();
        if differing.len() > shared_ids as usize / 100 {
            let id = differing[0];
            return refuse(format!(
                "{} of its {shared_ids} tokens differ from this model's (token {id} is {:?}, this model's {:?})",
                differing.len(),
                draft.tokenizer.token_text(id).unwrap_or(""),
                tokenizer.token_text(id).unwrap_or("")
            ));
        }
        // DECISION: a draft of more than a quarter of the model's weights is not used: its steps then cost about what
        // the proposals it gets kept save. With three proposals at most, drafts of 2 to 16% of the model's weights
        // made generation about 45 to 65% faster; a draft of about a third of the model's weights made it about 15%
        // slower.
        let (model_bytes, draft_bytes) = (model.weight_bytes(), draft.model.weight_bytes());
        if draft_bytes.saturating_mul(4) > model_bytes {
            return refuse(format!(
                "its weights are {:.0}% of this model's, so its steps would cost about what its proposals save \
                 (a draft of a quarter or less pays)",
                100.0 * draft_bytes as f64 / model_bytes.max(1) as f64
            ));
        }
        if draft.device != "cpu" && !(draft.model.gpu_forward_enabled() && draft.cache.is_on_gpu()) {
            return refuse(format!("it does not fit wholly on {}", draft.device));
        }
        // Where the model's products run while it generates: all on the GPU, or partly on the CPU (a model larger
        // than the GPU beside the draft), or all there.
        let exact = session.precision == crate::model::Precision::Exact;
        let mixture = model.config().n_expert > 0;
        let on_cpu = draft.device == "cpu";
        #[cfg(feature = "cuda")]
        let whole_on_gpu = !on_cpu && {
            let room = crate::kernels::cuda::Gpu::open(match session.device {
                DeviceChoice::Cuda(ordinal) => ordinal,
                _ => 0,
            })?
            .available_for_weights();
            const SMALL_TENSORS: u64 = 64 << 20;
            model.weight_bytes() + model.kv_cache_bytes(n_ctx) + SMALL_TENSORS <= room
        };
        #[cfg(not(feature = "cuda"))]
        let whole_on_gpu = false;
        if mixture && !on_cpu && !whole_on_gpu {
            return refuse(
                "this mixture's experts would not all fit on the GPU beside it, and checking proposals then reads \
                 several tokens' experts on the CPU, which is slower than not checking proposals at all"
                    .into(),
            );
        }
        if exact && !whole_on_gpu {
            return refuse(
                "in the exact mode the CPU's products of several tokens take about as long as each token's alone, \
                 and some of this model's would run there (Qwen2.5-32B, larger than the GPU: 4.5 tokens/s alone, \
                 4.3 with a draft); the fast mode gains (4.9 to 7.8)"
                    .into(),
            );
        }
        Ok(Some(Draft { session: Box::new(draft), max_tokens: options.max_tokens.min(DRAFT_MOST) }))
    }

    /// The generation of [`Session::reply`] with a draft model: from the logits after the prompt, each token drawn
    /// as without a draft (the same sampler calls in the same order, so the same tokens), and after each, the
    /// draft's proposals run with it in one call of the model, whose logits at each position are drawn from in
    /// turn while the draws are the proposals. The model's cache keeps the tokens kept; `emit` is called for each
    /// generated token, and says whether to go on (false once a stop text has ended the reply). Returns whether
    /// the model ended its turn (an end-of-generation token), rather than being stopped.
    ///
    /// # Errors
    ///
    /// The model's, the draft's and the sampler's errors.
    fn generate_drafted(
        &mut self,
        mut logits: Logits,
        max_tokens: Option<usize>,
        cancel: &AtomicBool,
        stats: &mut ReplyStats,
        emit: &mut impl FnMut(&Session, u32) -> bool,
    ) -> Result<bool> {
        let max_draft = match (&self.draft, &self.mtp) {
            (Some(d), _) => d.max_tokens,
            (None, Some(m)) => m.max_tokens,
            (None, None) => self.lookup,
        };
        self.lookup_run = LOOKUP_START.min(self.lookup);
        let mut count = 0usize;
        let mut token = self.draw(&mut logits)?;
        loop {
            if self.end_of_generation.contains(&token) {
                return Ok(true);
            }
            self.accept(token)?;
            let go_on = emit(self, token);
            count += 1;
            let room = self.cache.capacity().saturating_sub(self.cache.len());
            if !go_on || cancel.load(Ordering::Relaxed) || max_tokens.is_some_and(|m| count >= m) || room == 0 {
                return Ok(false);
            }
            // `token` is kept and not yet run. The proposals to follow it, no more than the reply and the context
            // have room for.
            let left = max_tokens.map_or(usize::MAX, |m| m - count);
            // As llama.cpp's server, each draft is cut to the context's room less 2 and to the tokens still to
            // generate less 1 (counting the token just drawn as generated, as `left` does): a check keeps at most the
            // proposals and one more token, so a longer draft could not all be used.
            // UPSTREAM llama.cpp f6d944f6d5d3 tools/server/server-context.cpp server_slot::get_n_draft_max
            let propose_started = std::time::Instant::now();
            let most = left.saturating_sub(1).min(room.saturating_sub(2));
            // Where a grammar decides what comes next, its text is proposed instead of the drafter's (it costs no
            // model call and is right where the model follows the grammar's one choice); else the drafter's.
            let ruled = if self.grammar_drafts {
                self.grammar_proposals(token, most.min(GRAMMAR_DRAFT_MOST))?
            } else {
                Vec::new()
            };
            let from_grammar = !ruled.is_empty();
            let proposed = if from_grammar { ruled } else { self.propose(token, max_draft.min(most))? };
            let propose_ms = propose_started.elapsed().as_secs_f64() * 1e3;
            let looked_up = self.draft.is_none() && self.mtp.is_none() && !proposed.is_empty() && !from_grammar;
            // Prompt lookup (or an MTP head that could not catch up) has nothing to propose: the token alone, as without
            // it (no state kept to go back to).
            if self.draft.is_none() && proposed.is_empty() {
                let mut logits = self.forward_recovering(&[token])?;
                self.cached.push(token);
                token = self.draw(&mut logits)?;
                continue;
            }
            log::debug!("proposed at {}: {token} then {proposed:?} ({propose_ms:.1} ms)", self.cached.len());
            let run: Vec<u32> = std::iter::once(token).chain(proposed.iter().copied()).collect();
            let check_started = std::time::Instant::now();
            self.cache.open_rewind()?;
            let before = self.cache.len();
            let outs = if self.reads_hidden() {
                // The MTP head reads the model's hidden states of the tokens it keeps: after a check, the state it
                // goes on from is the model's at the last position kept.
                let (outs, hidden) =
                    self.model.forward_logits_and_hidden(&run, &mut self.cache, run.len(), run.len())?;
                self.record_hidden(before, hidden)?;
                outs
            } else {
                self.model.forward_logits_last(&run, &mut self.cache, run.len())?
            };
            self.cached.extend_from_slice(&run);
            let forward_ms = check_started.elapsed().as_secs_f64() * 1e3;
            stats.proposed_tokens += proposed.len();
            // Each position's logits are drawn from in order, by the session's own sampler; a proposal drawn is
            // kept, and the first other draw (or an end-of-generation token, never kept as a proposal) is the next
            // token (its logits come from the call that runs it). So the reply is the model's own sampling whatever
            // is proposed; the drafter changes only how many tokens are kept per call.
            // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_sample_and_accept_n
            let mut kept = 0;
            let mut next = None;
            for (i, mut position) in outs.into_iter().enumerate() {
                let drawn = self.draw(&mut position)?;
                if proposed.get(i) != Some(&drawn) || self.end_of_generation.contains(&drawn) {
                    next = Some(drawn);
                    break;
                }
                self.accept(drawn)?;
                let go_on = emit(self, drawn);
                (kept, count) = (kept + 1, count + 1);
                if !go_on || cancel.load(Ordering::Relaxed) || max_tokens.is_some_and(|m| count >= m) {
                    break;
                }
            }
            stats.accepted_tokens += kept;
            if looked_up {
                self.lookup_run = if kept == proposed.len() {
                    (2 * self.lookup_run).min(self.lookup)
                } else {
                    LOOKUP_START.min(self.lookup)
                };
            }
            // The model's cache keeps `token` and the proposals kept: cut back, or for a recurrent state its state
            // after them, kept while the call ran.
            let drawn_ms = check_started.elapsed().as_secs_f64() * 1e3 - forward_ms;
            let rewound = self.cache.rewind(before + 1 + kept)?;
            log::debug!(
                "a check of {} tokens kept {kept}: the pass {forward_ms:.1} ms, the draws {drawn_ms:.1} ms, going back {:.1} ms",
                run.len(),
                check_started.elapsed().as_secs_f64() * 1e3 - forward_ms - drawn_ms
            );
            if !rewound {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: "the cache could not go back past the refused proposals".into(),
                });
            }
            self.cached.truncate(before + 1 + kept);
            match next {
                Some(drawn) => token = drawn,
                // Stopped while proposals were being kept.
                None => return Ok(false),
            }
        }
    }

    /// The grammar of `request` ready for its generation: given the prefill, or waiting for its triggers.
    fn constraint_for(&self, grammar: &Arc<Grammar>, request: &Request) -> Result<Constraint> {
        let vocabulary =
            self.vocabulary.get_or_init(|| Arc::new(self.tokenizer.grammar_vocabulary(&self.end_of_generation)));
        let mut matcher = grammar.matcher();
        let waiting = match &request.grammar_triggers {
            None => {
                matcher.accept_text(&request.grammar_prefill).map_err(grammar_error)?;
                None
            }
            Some(triggers) => {
                let mut patterns = Vec::with_capacity(triggers.len());
                for pattern in triggers {
                    let regex = fancy_regex::Regex::new(pattern).map_err(|e| Error::Grammar {
                        detail: format!("the grammar trigger {pattern:?} is no regular expression: {e}"),
                    })?;
                    patterns.push((pattern.clone(), regex));
                }
                Some(Waiting { patterns, buffer: Vec::new(), tokens: Vec::new() })
            }
        };
        let lazy = waiting.is_some();
        Ok(Constraint { matcher, vocabulary: Arc::clone(vocabulary), waiting, lazy })
    }

    /// The reasoning gate of `request`, where it has the reasoning tags and a use for them: a lazy grammar, or a
    /// budget. The tags are the tokens their text is, and the prompt's end is given to the gate first (it may
    /// open the block already).
    ///
    /// There is no gate for an unlimited budget unless a lazy grammar needs one, to keep it
    /// from acting inside the reasoning block.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_init: the reasoning budget sampler
    fn gate_for(&self, request: &Request) -> Result<Option<ReasoningGate>> {
        let lazy = request.grammar.is_some() && request.grammar_triggers.is_some();
        let Some((start, ends)) =
            request.reasoning_tags.as_ref().filter(|_| lazy || request.reasoning_budget.is_some())
        else {
            return Ok(None);
        };
        let tokens = |text: &str| self.tokenizer.encode(text, false, true);
        let start = tokens(start)?;
        let ends: Vec<Vec<u32>> =
            ends.iter().filter(|end| !end.is_empty()).map(|end| tokens(end)).collect::<Result<_>>()?;
        if start.is_empty() || ends.is_empty() {
            return Ok(None);
        }
        let vocabulary =
            self.vocabulary.get_or_init(|| Arc::new(self.tokenizer.grammar_vocabulary(&self.end_of_generation)));
        let mut gate = ReasoningGate::new(start, ends, request.reasoning_budget, Arc::clone(vocabulary));
        for (i, token) in tokens(&request.reasoning_prefill)?.into_iter().enumerate() {
            // "Some tokenizers will add a space before the first special token, need to exclude"
            let spaced = |text: &[u8]| text.first().is_some_and(u8::is_ascii_whitespace);
            if i == 0 && spaced(vocabulary.piece(token)) && !spaced(request.reasoning_prefill.as_bytes()) {
                continue;
            }
            gate.accept(token);
        }
        Ok(Some(gate))
    }

    /// Whether the request's grammar is applied to the next token: always, but for a lazy grammar while the model
    /// is inside its reasoning block.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp grammar_should_apply
    fn grammar_applies(&self) -> bool {
        match (&self.constraint, &self.gate) {
            (None, _) => false,
            (Some(constraint), Some(gate)) if constraint.lazy => gate.lets_lazy_grammar_apply(),
            (Some(_), _) => true,
        }
    }

    /// The next token: the sampler's choice from `logits`, within the request's grammar when it has one.
    ///
    /// The sampler chain first chooses without the grammar, and that one token is checked against
    /// the grammar; if the grammar allows it, it is the result. Otherwise the grammar masks the original logits and
    /// the whole chain chooses again. So a refused first choice costs a second pass of the chain, and a random draw
    /// is made twice for that position: results with the same seed depend on this order.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_sample
    fn draw(&mut self, logits: &mut Logits) -> Result<u32> {
        // The reasoning budget comes first: a spent budget leaves only the token that goes on with the reasoning's
        // end, which the chain then chooses.
        let token = match self.gate.as_ref().and_then(ReasoningGate::forcing) {
            Some(forced) => {
                let mut only = vec![f32::NEG_INFINITY; logits.all()?.len()];
                if let Some(logit) = only.get_mut(forced as usize) {
                    *logit = 0.0;
                }
                self.sampler.sample(&only)
            }
            None => self.sampler.sample_from(logits)?,
        };
        // A grammar waiting for its trigger masks nothing, and while the model reasons a lazy grammar is not
        // applied, woken or not.
        if !self.grammar_applies() {
            return Ok(token);
        }
        let Some(Constraint { matcher, vocabulary, waiting: None, .. }) = &mut self.constraint else {
            return Ok(token);
        };
        if matcher.allows(vocabulary, token) {
            return Ok(token);
        }
        let mut masked = logits.all()?.to_vec();
        matcher.mask(vocabulary, &mut masked);
        Ok(self.sampler.sample(&masked))
    }

    /// Records a generated token that does not end the generation: for the sampler, and in the request's grammar.
    ///
    /// The token goes to the reasoning budget first, then to the grammar (when it applies), then to the sampler
    /// chain. The prompt's tokens are the chain's alone.
    ///
    /// # Errors
    ///
    /// [`Error::Grammar`] when the grammar takes no token here, so that the one drawn was among refused ones.
    fn accept(&mut self, token: u32) -> Result<()> {
        // Whether the grammar applies is asked before the gate sees the token (llama.cpp's
        // `common_sampler_accept`).
        let applies = self.grammar_applies();
        if let Some(gate) = &mut self.gate {
            gate.accept(token);
            // "if done, replay end sequence which may contain a grammar trigger": the tag that ended the
            // reasoning may be what begins a tool call.
            if let (Some(constraint), false, GateState::Done) = (&mut self.constraint, applies, gate.state) {
                for end_token in gate.end_match.map(|end| gate.ends[end].clone()).unwrap_or_default() {
                    constraint.accept(end_token)?;
                }
            }
        }
        if let (Some(constraint), true) = (&mut self.constraint, applies) {
            constraint.accept(token)?;
        }
        self.sampler.accept(token);
        Ok(())
    }

    /// Up to `count` tokens the draft model proposes to follow `self.cached` and `last`, each its most likely
    /// token, ending early at a token that ends a reply or one outside this model's vocabulary. The draft's cache
    /// is brought to that context first, from the longest prefix it shares with what it holds.
    ///
    /// # Errors
    ///
    /// The draft model's errors.
    /// Keeps the model's hidden states `rows` of the positions from `start` for the MTP head ([`MtpDraft`]); those of
    /// later positions are forgotten (they were another conversation's). Where the states of the positions before
    /// `start` are not all kept, nothing is: the head then drafts again from the next prompt that gives them all.
    fn record_hidden(&mut self, start: usize, rows: Vec<Logits>) -> Result<()> {
        let embd = self.hidden_width();
        let Some(m) = self.mtp.as_mut() else { return Ok(()) };
        if let DraftHead::Dspark(_) = m.head {
            return Ok(());
        }
        // An assistant reads the state of the last position kept, which the last call gave: llama.cpp keeps the
        // model's final hidden state of the last position of each of the model's calls alone.
        if let DraftHead::Assistant(_) = m.head {
            m.hidden.clear();
            m.hidden_from = start;
            for row in rows {
                m.hidden.extend_from_slice(&row.into_vec()?);
            }
            return Ok(());
        }
        if m.hidden.len() < start * embd {
            return Ok(());
        }
        m.hidden.truncate(start * embd);
        for row in rows {
            m.hidden.extend_from_slice(&row.into_vec()?);
        }
        Ok(())
    }

    /// The values of a hidden-state row the drafter reads: the model's width, or an MTP head's own (qwen4exp's streams).
    fn hidden_width(&self) -> usize {
        match self.mtp.as_ref().map(|m| &m.head) {
            Some(DraftHead::Block(b)) => b.head.hidden_width(),
            _ => self.model.config().n_embd,
        }
    }

    /// Whether the drafter reads the model's final hidden states (an MTP block or an assistant), which the passes
    /// then return with the logits; a DFlash draft reads the features the cache keeps.
    fn reads_hidden(&self) -> bool {
        matches!(self.mtp.as_ref().map(|m| &m.head), Some(DraftHead::Block(_) | DraftHead::Assistant(_)))
    }

    /// Writes a DFlash draft's cache for the positions the model has computed since the last time: the features the
    /// passes kept, each run of positions from where the cache went back to, and nothing past the model's own cache.
    ///
    /// After each of the model's calls, prompt and check alike, every position it computed is given to the draft: the
    /// inputs of the layers the draft names, joined in the order it names them, at the same position.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_dflash::process
    fn feed_dspark(&mut self) -> Result<()> {
        let Some(DraftHead::Dspark(head)) = self.mtp.as_mut().map(|m| &mut m.head) else { return Ok(()) };
        let (positions, features) = self.cache.take_features();
        let per = features.len().checked_div(positions.len()).unwrap_or(0);
        let started = std::time::Instant::now();
        let mut at = 0;
        while at < positions.len() {
            // One call's run of positions, each the one after the last.
            let mut end = at + 1;
            while end < positions.len() && positions[end] == positions[end - 1] + 1 {
                end += 1;
            }
            head.cache.truncate(positions[at]);
            if head.cache.len() == positions[at] {
                head.draft.inject(&mut head.cache, &positions[at..end], &features[at * per..end * per])?;
            }
            at = end;
        }
        head.cache.truncate(self.cache.len());
        if !positions.is_empty() {
            log::debug!(
                "a DFlash draft's cache written for {} positions in {:.1} ms",
                positions.len(),
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    /// The MTP head's proposals to follow `last` (the next token, not yet run), up to `count`: none where the head
    /// cannot catch up with the conversation.
    ///
    /// After the catch-up, the head drafts one token a step: the last accepted token x at position p0 is run with the
    /// model's hidden state of the position before; the head's logits give the most likely token d_1, and its own
    /// hidden state (after its final norm) is paired with d_1 at p0 + 1, and so on, until `count` tokens. Every
    /// step's token is kept (there is no least probability to stop at), and the row paired with a sequence's very
    /// first token is zeros. The draft's own entries in the head's cache are dropped after it: the next catch-up
    /// runs the tokens kept with the model's states.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_mtp::process, ::draft
    fn propose_mtp(&mut self, last: u32, count: usize) -> Result<Vec<u32>> {
        let embd = self.hidden_width();
        let n_vocab = self.model.config().n_vocab;
        // A DFlash draft: its cache brought up to the model's, then one block, the last accepted token followed by
        // mask rows, run once. Nothing but the cache is carried from one draft to the next. A proposal that ends the
        // generation ends the proposals, as for the other heads.
        // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_dspark::draft
        if matches!(self.mtp.as_ref().map(|m| &m.head), Some(DraftHead::Dspark(_))) {
            self.feed_dspark()?;
            let Some(DraftHead::Dspark(head)) = self.mtp.as_ref().map(|m| &m.head) else { return Ok(Vec::new()) };
            let mut proposed = head.draft.draft(&head.cache, &self.model, last, self.cache.len(), count)?;
            if let Some(end) = proposed.iter().position(|t| self.end_of_generation.contains(t)) {
                proposed.truncate(end + 1);
            }
            return Ok(proposed);
        }
        let m = self.mtp.as_mut().expect("asked only with a head");
        let p0 = self.cached.len();
        let hidden = &m.hidden;
        let (head, cache, held) = match &mut m.head {
            DraftHead::Dspark(_) => return Ok(Vec::new()),
            DraftHead::Assistant(a) => {
                // From the last accepted token x at position p0 (not yet in the model's cache): the first step runs
                // x with the model's hidden state of p0 - 1, at p0; each next step runs the token just drafted with
                // the assistant's own output row, at the same position p0. Each step's most likely token is kept,
                // as for an MTP block, until `count`. The state of p0 - 1 is the last call's, or there is none to
                // draft from (a picture's place, or a first token).
                // UPSTREAM llama.cpp f6d944f6d5d3 common/speculative.cpp common_speculative_impl_draft_mtp::draft
                let rows = hidden.len() / embd;
                let Some(i) = p0.checked_sub(1).and_then(|p| p.checked_sub(m.hidden_from)).filter(|&i| i < rows) else {
                    return Ok(Vec::new());
                };
                let mut state = hidden[i * embd..(i + 1) * embd].to_vec();
                let mut proposed = Vec::with_capacity(count);
                let mut token = last;
                while proposed.len() < count {
                    let (mut logits, next) = a.step(&self.model, token, &state, &mut self.cache)?;
                    let best = most_likely(&mut logits)?;
                    if best as usize >= n_vocab {
                        break;
                    }
                    proposed.push(best);
                    if self.end_of_generation.contains(&best) {
                        break;
                    }
                    (token, state) = (best, next);
                }
                return Ok(proposed);
            }
            DraftHead::Block(b) => (&b.head, &mut b.cache, &mut b.tokens),
        };
        if hidden.len() < p0 * embd || count == 0 {
            return Ok(Vec::new());
        }
        // Catch-up: back to the prefix the head's cache shares with the conversation, then each token after it with
        // the model's state of the position before.
        let shared = held.iter().zip(&self.cached).take_while(|(a, b)| a == b).count();
        cache.truncate(shared);
        held.truncate(shared);
        let state_before = |hidden: &[f32], p: usize| -> Vec<f32> {
            if p == 0 { vec![0.0; embd] } else { hidden[(p - 1) * embd..p * embd].to_vec() }
        };
        if shared < p0 {
            let tokens = &self.cached[shared..p0];
            let mut pairs = state_before(hidden, shared);
            pairs.extend_from_slice(&hidden[shared * embd..(p0 - 1) * embd]);
            head.step(tokens, &pairs, cache)?;
            held.extend_from_slice(tokens);
        }
        // Drafting, then the draft's entries dropped.
        let mut proposed = Vec::with_capacity(count);
        let (mut token, mut state) = (last, state_before(hidden, p0));
        while proposed.len() < count && cache.len() < cache.capacity() {
            let (mut logits, mut rows) = head.step(&[token], &state, cache)?;
            let best = most_likely(&mut logits)?;
            if best as usize >= n_vocab {
                break;
            }
            proposed.push(best);
            if self.end_of_generation.contains(&best) {
                break;
            }
            token = best;
            state = rows.pop().expect("one row a token").into_vec()?;
        }
        cache.truncate(p0);
        Ok(proposed)
    }

    /// The tokens a grammar at work makes likely after `last` (which it has taken; the model has not run it): its
    /// text walked from where the
    /// reply is, a character the readings all take as it comes, and of a few single characters the one that followed
    /// the same character last in the conversation (the model's own way with white space and punctuation), up to a
    /// character the grammar leaves free; then that text's tokens, while the grammar allows them, without the last
    /// (which the text after it may join). At most `most`. Empty where no grammar is at work, a lazy one has not
    /// woken, or nothing is fixed.
    fn grammar_proposals(&mut self, last: u32, most: usize) -> Result<Vec<u32>> {
        let Some(constraint) = &self.constraint else { return Ok(Vec::new()) };
        if constraint.waiting.is_some() || most == 0 {
            return Ok(Vec::new());
        }
        // The grammar has taken `last` already (the loop gives it each token it keeps before asking for proposals);
        // the model has not run it yet.
        let mut walk = constraint.matcher.clone();
        let base = walk.clone();
        // The recent text, for the model's own choices among a few characters.
        let tail: Vec<u32> =
            self.cached.iter().rev().take(GRAMMAR_DRAFT_CONTEXT).rev().copied().chain([last]).collect();
        let mut seen: Vec<char> =
            String::from_utf8_lossy(&self.tokenizer.decode(&tail, false, false)).chars().collect();
        let start = seen.len();
        while seen.len() - start < GRAMMAR_DRAFT_CHARS {
            let Some(options) = walk.next_chars() else { break };
            let next = match options.as_slice() {
                [c] => *c,
                _ => {
                    // What followed the last character the last time it was written, if it is one of the options.
                    let Some(&before) = seen.last() else { break };
                    let followed = (0..seen.len() - 1).rev().find(|&i| seen[i] == before).map(|i| seen[i + 1]);
                    match followed {
                        Some(c) if options.contains(&c) => c,
                        _ => break,
                    }
                }
            };
            walk.accept_code_point(next as u32);
            seen.push(next);
        }
        let text: String = seen[start..].iter().collect();
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let ids = self.tokenizer.encode(&text, false, false)?;
        let mut check = base;
        let mut out = Vec::new();
        for id in ids {
            if out.len() == most || !check.allows(&constraint.vocabulary, id) {
                break;
            }
            check.accept(&constraint.vocabulary, id).map_err(grammar_error)?;
            out.push(id);
        }
        out.pop();
        Ok(out)
    }

    /// Finds the draft table to propose from ([`SessionOptions::draft_tables`]), where prompt lookup is used.
    fn find_draft_table(
        &mut self,
        options: &SessionOptions,
        path: &Path,
        file: Option<&crate::canonical::CanonicalFile>,
        tokens: &dyn Fn() -> Option<Vec<String>>,
    ) {
        // DECISION: not in the exact mode, where a check of 2 or 3 tokens costs nearly what the tokens cost one at a
        // time: a table gained 2% there and lost 6% on writing (Llama-3.1-8B and 3.2-1B on an RTX 50 series card),
        // against 19% in the fast mode.
        let exact = options.precision == crate::model::Precision::Exact;
        let proposes = options.draft_tables
            && !exact
            && !draft_tables_off()
            && self.lookup > 0
            && self.draft.is_none()
            && self.mtp.is_none();
        // A table learnt from use learns in every mode (a later session may propose from it), and proposes where a
        // table may.
        if let Some(file) = &options.learn_drafts {
            match tokens() {
                Some(t) => {
                    let print = crate::draft_table::fingerprint(t.iter().map(|t| t.as_bytes()));
                    let model = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    let learner = crate::draft_table::Learner::open(file, t.len(), print, &model);
                    log::info!("learnt draft table: {} contexts in {}", learner.len(), file.display());
                    self.learner = Some(learner);
                    self.learner_proposes = proposes;
                }
                None => log::info!("no draft table is learnt: this model's kind of tokenizer cannot be compared"),
            }
        }
        if !proposes {
            return;
        }
        self.draft_table = crate::draft_table::for_model(options.draft_table.as_deref(), path, file, tokens);
        if let Some(table) = &self.draft_table {
            log::info!(
                "draft table: {} contexts ({:.1} MB) from {}{}",
                table.len(),
                table.bytes() as f64 / 1e6,
                table.source,
                if table.corpus.is_empty() { String::new() } else { format!(", built from {}", table.corpus) }
            );
        }
    }

    fn propose(&mut self, last: u32, count: usize) -> Result<Vec<u32>> {
        if self.draft.is_none() && self.mtp.is_some() {
            return self.propose_mtp(last, count);
        }
        let n_vocab = self.model.config().n_vocab;
        let Some(draft) = self.draft.as_mut() else {
            let context: Vec<u32> = self.cached.iter().copied().chain([last]).collect();
            let short = if self.checks_cost_more { 0 } else { count.min(self.lookup_run) };
            let found = lookup_proposals(&context, short, count.min(self.lookup));
            if !found.is_empty() {
                // A long match's run stands for those that would have led up to it.
                self.lookup_run = self.lookup_run.max(found.len());
                return Ok(found);
            }
            if self.checks_cost_more {
                return Ok(found);
            }
            let (most, share, product) = draft_table_settings();
            if self.learner_proposes
                && let Some(learner) = &self.learner
            {
                let learnt = learner.propose(&context, count.min(most), share, product);
                if !learnt.is_empty() {
                    return Ok(learnt);
                }
            }
            if let Some(table) = &self.draft_table {
                return Ok(table.propose_chained(&context, count.min(most), share, product));
            }
            return Ok(found);
        };
        let d = &mut *draft.session;
        let context: Vec<u32> = self.cached.iter().copied().chain([last]).collect();
        let shared = d.cached.iter().zip(&context).take_while(|(a, b)| a == b).count().min(context.len() - 1);
        // Back to the shared prefix: a recurrent state to its state there where it was kept since the last
        // proposals (`KvCache::rewind`), else from nothing.
        let kept = if d.cache.rewind(shared)? { shared } else { d.cache.truncate(shared) };
        d.cached.truncate(kept);
        let mut logits = None;
        let rest = &context[kept..];
        let batch = d.prompt_batch(rest.len());
        for chunk in rest.chunks(batch) {
            logits = Some(d.model.forward_logits(chunk, &mut d.cache)?);
            d.cached.extend_from_slice(chunk);
        }
        let mut logits = logits.expect("the context ends with `last`, which the draft has not run");
        // The proposals' states are kept, to go back to the ones the model keeps.
        d.cache.open_rewind()?;
        let mut proposed = Vec::with_capacity(count);
        while proposed.len() < count {
            let best = match logits.top(1, &[])? {
                Some(top) => top.best[0].0,
                None => {
                    // The first of the highest logits (`Logits::top`'s order).
                    let all = logits.all()?;
                    (0..all.len()).fold(0, |b, t| if all[t] > all[b] { t } else { b }) as u32
                }
            };
            if best as usize >= n_vocab {
                break;
            }
            proposed.push(best);
            if self.end_of_generation.contains(&best) || proposed.len() == count || d.cache.len() >= d.cache.capacity()
            {
                break;
            }
            logits = d.model.forward_logits(&[best], &mut d.cache)?;
            d.cached.push(best);
        }
        Ok(proposed)
    }

    /// How the model's placement was chosen (`crate::plan::Choice`, whose `Display` is a report of the ways
    /// considered and their predicted speeds); `None` on the CPU by request or without GPU support.
    pub fn plan(&self) -> Option<&crate::plan::Choice> {
        self.plan.as_ref()
    }

    /// Where the session's memory is: the model's and the draft's weights and caches, and the GPU's use.
    pub fn memory(&mut self) -> MemoryUse {
        let model = self.model.memory_use(self.cache.capacity(), self.cache.is_on_gpu());
        let draft = self.draft.as_mut().map(|d| {
            let s = &mut d.session;
            s.model.memory_use(s.cache.capacity(), s.cache.is_on_gpu())
        });
        #[cfg(feature = "cuda")]
        let gpu = self.release.gpu.as_ref().map(|gpu| {
            let (lasting, held, pools) = gpu.usage();
            let info = gpu.info();
            GpuMemory {
                device: crate::kernels::cuda::device_id(gpu.ordinal()),
                name: info.name,
                lasting,
                held,
                pools,
                total: info.total_bytes,
                free: info.free_bytes,
            }
        });
        #[cfg(not(feature = "cuda"))]
        let gpu = None;
        MemoryUse { model, draft, gpu }
    }

    /// The model's tokenizer: text to token ids and back.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// `messages` as the prompt the model's chat template makes of them, ending where the assistant's turn opens
    /// when `add_generation_prompt`: what [`Session::generate`] tokenizes for [`Input::Messages`].
    ///
    /// # Errors
    ///
    /// The template's errors.
    pub fn render(&self, messages: &[Message], add_generation_prompt: bool) -> Result<String> {
        self.template.render(messages, add_generation_prompt, &self.special)
    }

    /// Makes an API's chat request ready: its prompt, and the format of the reply it asks for (its tools, its
    /// tool choice, its response format): [`crate::chat::request::prepare`] with this model's template.
    /// [`Session::chat_request`] gives the request to generate from, and [`crate::chat::format::Format::parse`]
    /// (or a [`crate::chat::format::ReplyStream`]) reads the reply into reasoning, answer and tool calls.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a template that fails on the messages; [`Error::Grammar`] for a tool's
    /// parameters or a response format that is no usable JSON schema.
    pub fn prepare_chat(&self, inputs: &chat_request::ChatInputs) -> Result<chat_request::Prepared> {
        let (template, reader) = self.chat_template_for(inputs.tools.as_array().is_some_and(|tools| !tools.is_empty()));
        chat_request::prepare(template, &self.special, reader, inputs).map_err(|detail| {
            if detail.contains("JSON schema") {
                Error::Grammar { detail }
            } else {
                Error::Unsupported { path: Default::default(), detail }
            }
        })
    }

    /// What this model's chat template can take ([`crate::chat::caps::Caps`]): whether it shows a request's tools
    /// to the model and renders tool calls at all, among others. A server refuses tools for a template that
    /// does neither, where the model would never see them.
    ///
    /// For a model that names a template of its own for requests with tools (`tool_use`), it is that template's
    /// word.
    pub fn chat_caps(&self) -> crate::chat::caps::Caps {
        self.chat_template_for(true).1.caps
    }

    /// Whether this model reasons before it answers when a request does not say, as its chat template shows
    /// ([`chat_request::Thinking`]): for a program to tell its user.
    pub fn thinking(&self) -> chat_request::Thinking {
        let (template, reader) = self.chat_template_for(false);
        chat_request::thinking(template, &self.special, reader)
    }

    /// The chat template for a request, and what was read from it: the model's `tool_use` template for a request
    /// with tools where it names one, else its default.
    ///
    /// A request has tools only when it has at least one: an empty list is none.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/chat.cpp common_chat_templates_apply_jinja
    fn chat_template_for(&self, with_tools: bool) -> (&ChatTemplate, &chat_request::Reader) {
        match &self.tool_template {
            Some(template) if with_tools => {
                (template, self.tool_reader.get_or_init(|| chat_request::Reader::of(template, &self.special)))
            }
            _ => (
                &self.template,
                self.chat_reader.get_or_init(|| chat_request::Reader::of(&self.template, &self.special)),
            ),
        }
    }

    /// A rendered chat prompt as tokens, with BOS and EOS placed by the rule of the format the model was loaded
    /// from.
    ///
    /// For a GGUF file: the template's own leading BOS and trailing EOS are taken off when the
    /// vocabulary adds them, and the text is tokenised with the special tokens added. For a Hugging Face directory,
    /// as transformers does: the template's text alone.
    ///
    /// The rendered text is looked at as a whole, so for a template that starts with a message's content, a BOS
    /// token's text at the start of that content is taken off as the template's would be.
    ///
    /// # Errors
    ///
    /// The tokenizer's, for a vocabulary that adds a BOS or EOS it does not have.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/chat.cpp common_chat_template_direct_apply_impl
    pub fn chat_tokens(&self, rendered: &str) -> Result<Vec<u32>> {
        let Tokenizer::Gguf(vocabulary) = &self.tokenizer else {
            return self.tokenizer.encode(rendered, false, true);
        };
        let mut text = rendered;
        if let Some(bos) = self.special.bos.as_deref().filter(|bos| vocabulary.add_bos() && !bos.is_empty()) {
            text = text.strip_prefix(bos).unwrap_or(text);
        }
        if let Some(eos) = self.special.eos.as_deref().filter(|eos| vocabulary.add_eos() && !eos.is_empty()) {
            text = text.strip_suffix(eos).unwrap_or(text);
        }
        self.tokenizer.encode(text, true, true)
    }

    /// Makes the request's pictures ready: the token that marks a picture's place in a prompt, and each
    /// picture's slot ([`pictures`]), its embeddings computed if the session does not hold it yet. `None` for a
    /// request without pictures.
    #[allow(clippy::type_complexity)]
    fn picture_slots(&mut self, images: &[Arc<Image>]) -> Result<Option<(u32, pictures::Around, Vec<usize>)>> {
        if images.is_empty() {
            return Ok(None);
        }
        let unsupported = |detail: &str| Error::Unsupported { path: Default::default(), detail: detail.into() };
        // The tower's blocks run where the session does: on its GPU while it is on one (it may have left it), the
        // same bits as on the CPU but for the fast mode's on an NVIDIA GPU.
        #[cfg(feature = "cuda")]
        if let Some(projector) = self.projector.as_mut() {
            // `cuda:0 (NVIDIA ...)`: the ordinal is the digits after the colon.
            let ordinal = (self.device.strip_prefix("cuda:"))
                .map(|rest| rest.chars().take_while(char::is_ascii_digit).collect::<String>())
                .and_then(|digits| digits.parse::<u32>().ok());
            // The model's own GPU where its pass runs there, so that the tower can use the memory it holds.
            let own = self.model.pass_gpu().filter(|gpu| Some(gpu.ordinal()) == ordinal);
            projector.set_gpu(own.or_else(|| ordinal.and_then(|n| crate::kernels::cuda::Gpu::open(n).ok())));
            projector.set_precision(self.model.precision());
        }
        // On a Mac's GPU: the pass's own GPU (its kernels compiled once), or the GPU opened for the tower alone.
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        if let Some(projector) = self.projector.as_mut()
            && self.device.starts_with("metal")
        {
            let gpu =
                self.model.pass_gpu().or_else(|| crate::kernels::metal::Gpu::open().ok().map(std::sync::Arc::new));
            projector.set_gpu(gpu);
        }
        let projector = (self.projector.as_ref())
            .ok_or_else(|| unsupported("the request has pictures, and this session was opened without a projector"))?;
        let token = |text: &str| {
            (self.tokenizer.token_id(text))
                .ok_or_else(|| unsupported("the model's vocabulary has no token for a picture's place"))
        };
        let placeholder = token(projector.placeholder())?;
        let (begin, end) = projector.around();
        let around = (begin.map(token).transpose()?, end.map(token).transpose()?);
        // Before any tower runs: a picture too large for the context is refused with its size, not after minutes
        // of work with "the context is full".
        let room = self.cache.capacity();
        for image in images {
            let (rows, cols) = projector.grid(image)?;
            if rows * cols >= room {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: format!(
                        "a picture of {} x {} pixels takes {} places in the prompt, and the context has {room}: \
                         give a smaller picture or a larger context",
                        image.width,
                        image.height,
                        rows * cols
                    ),
                });
            }
        }
        // And all of them together, before the first runs: pictures that each fit, but not side by side, are
        // refused with their total.
        let mut places = 0usize;
        for image in images {
            let (rows, cols) = projector.grid(image)?;
            places = places.saturating_add(rows * cols);
        }
        if places >= room {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!(
                    "the {} pictures take {places} places in the prompt, and the context has {room}: give fewer or \
                     smaller pictures, or a larger context",
                    images.len()
                ),
            });
        }
        let slots = self.pictures.slots_of(images, projector, &self.cached)?;
        Ok(Some((placeholder, around, slots)))
    }

    /// The request to generate a prepared chat request's reply from: the prompt as text, the format's grammar
    /// with its prefill or its triggers, the tokens to keep, and its stop texts. Sampling, the limit and more
    /// stop texts are the caller's to set.
    ///
    /// A tool-call grammar is lazy, woken by the text that starts the tool-call section. The generation prompt is
    /// given to the grammar before the generated text only for a response-format grammar and a tool-call grammar
    /// that is not lazy.
    ///
    /// # Errors
    ///
    /// [`Error::Grammar`] if the format's grammar does not load.
    // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_init: the prefill tokens
    pub fn chat_request(&self, prepared: &chat_request::Prepared) -> Result<Request> {
        use crate::chat::format::Trigger;
        let format = &prepared.format;
        let mut request = Request::new(Input::Rendered(prepared.prompt.clone()));
        // The prompt is the conversation rendered with its generation prompt (`chat_request::prepare`): without it,
        // the part a later turn repeats.
        request.rendered_stable = prepared.prompt.strip_suffix(format.generation_prompt.as_str()).map(String::from);
        if let Some(gbnf) = &format.grammar {
            request.grammar = Some(Arc::new(Grammar::parse(gbnf, Some(&self.tokenizer)).map_err(grammar_error)?));
            if format.grammar_lazy {
                // A trigger word is searched for as it is written (escaped), a pattern as it is.
                // UPSTREAM llama.cpp f6d944f6d5d3 common/sampling.cpp common_sampler_init
                let patterns = format.grammar_triggers.iter().map(|trigger| match trigger {
                    Trigger::Word(word) => Ok(fancy_regex::escape(word).into_owned()),
                    Trigger::Pattern(pattern) => Ok(pattern.clone()),
                    // A kind of trigger a later tenschat may add: one this cannot wait for would leave the grammar
                    // never taking hold, so the request is refused instead.
                    other => Err(Error::Unsupported {
                        path: Default::default(),
                        detail: format!("the reply format's grammar waits for a kind of trigger this tenslib does not know: {other:?}"),
                    }),
                });
                request.grammar_triggers = Some(patterns.collect::<Result<_>>()?);
            } else {
                request.grammar_prefill = format.generation_prompt.clone();
            }
        }
        request.preserved_tokens = format.preserved_tokens.clone();
        if !format.thinking_start_tag.is_empty() && !format.thinking_end_tags.is_empty() {
            request.reasoning_tags = Some((format.thinking_start_tag.clone(), format.thinking_end_tags.clone()));
            request.reasoning_prefill = format.generation_prompt.clone();
        }
        request.stop = format.additional_stops.clone();
        Ok(request)
    }

    /// [`Session::render`] with a request's template variables ([`Request::template_variables`]): the prompt
    /// [`Session::generate`] makes for that request.
    ///
    /// # Errors
    ///
    /// The template's errors.
    pub fn render_with(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        variables: &serde_json::Map<String, Value>,
    ) -> Result<String> {
        self.template.render_with(messages, add_generation_prompt, &self.special, variables)
    }

    /// Where the model's matrix products run, in words for the user: `cpu`, or the GPU with its name.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Warnings from reading the model, for the user.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Things about the model worth knowing that need nothing done and change nothing in use, for a user who asks
    /// (tensrun shows them with -v): that a Hugging Face directory's config.json was completed from tenslib's table of
    /// transformers' defaults, or that its tokenizer has tokens past the embedding's rows (Gemma's text models), which
    /// ordinary text never holds.
    pub fn notes(&self) -> &[String] {
        &self.notes
    }

    /// The model.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The sampler settings in force (after the file's defaults).
    pub fn sampling(&self) -> &SamplerParams {
        self.sampler.params()
    }

    /// The context length.
    pub fn n_ctx(&self) -> usize {
        self.cache.capacity()
    }

    /// Tokens currently in the context.
    pub fn n_cached(&self) -> usize {
        self.cached.len()
    }

    /// The conversation so far.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Replaces the conversation (for example to load a saved one). The cache is reused where the new
    /// conversation renders to the same tokens.
    pub fn set_messages(&mut self, messages: Vec<Message>) {
        self.messages = messages;
        // A conversation set from outside brings no pictures with it.
        for message in &mut self.messages {
            message.pictures = 0;
        }
        self.shown.clear();
    }

    /// Shows the model a picture with the next message of the conversation ([`Session::reply`]): it comes
    /// before the message's text. Several calls show several pictures.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a session opened without a projector ([`SessionOptions::projector`]).
    pub fn show(&mut self, image: Arc<Image>) -> Result<()> {
        if self.projector.is_none() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "this session was opened without a projector (the model's vision tower): it takes no pictures"
                    .into(),
            });
        }
        self.to_show.push(image);
        Ok(())
    }

    /// How this model pools an input into an embedding (`{arch}.pooling_type`; [`crate::embedding::Pooling::None`] when the file does
    /// not say). A model whose pooling is not none is an embedding model ([`Session::embed`]).
    pub fn pooling(&self) -> crate::embedding::Pooling {
        self.pooling_override.unwrap_or(self.model.config().pooling)
    }

    /// The tokens of `text` as an embedding input: special tokens added by the vocabulary's flags (BOS first, EOS
    /// last) and special-token text parsed.
    ///
    /// No chat template and no instruction is applied.
    ///
    /// # Errors
    ///
    /// Tokenizer errors.
    pub fn embedding_tokens(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer.encode(text, true, true)
    }

    /// The embedding of `tokens`: the hidden states after the final norm, pooled as the model's `pooling_type`
    /// says, and normalised in mode `normalize` ([`crate::embedding::DEFAULT_NORMALIZE`]
    /// is the Euclidean norm; -1 leaves the vector as pooled).
    ///
    /// Qwen3-Embedding, for one, pools by the last token (`qwen3.pooling_type` 3), its vocabulary's `add_eos_token`
    /// appends `<|endoftext|>` to a text, and it has no `output.weight` and uses none: the vector is the final norm's
    /// row at the last token, normalised.
    ///
    /// The input is its own sequence: what the session holds of a conversation is forgotten, and so is nothing
    /// else, so that several inputs, one after the other, each give the vector they give alone.
    ///
    /// An input longer than one pass is run in passes whatever the pooling: tenslib's exact mode gives the bits
    /// of one pass however the input is cut.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a model that does not pool ([`Session::pooling`] none, or rank, which needs the
    /// classification head), for no tokens, an input that does not fit the context, or an `embd_normalize` below -1;
    /// model errors.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/server/server-context.cpp server_slot::can_split
    pub fn embed(&mut self, tokens: &[u32], normalize: i32) -> Result<Vec<f32>> {
        use crate::embedding::Pooling;
        let unsupported = |detail: String| Error::Unsupported { path: Default::default(), detail };
        let pooling = self.pooling();
        if matches!(pooling, Pooling::None | Pooling::Rank) {
            return Err(unsupported(format!(
                "this model's pooling is {}: it gives no single vector for an input",
                pooling.name()
            )));
        }
        if tokens.is_empty() {
            return Err(unsupported("Input content cannot be empty".into()));
        }
        if tokens.len() > self.cache.capacity() {
            return Err(unsupported(format!(
                "the input ({} tokens) exceeds the available context size ({} tokens), try increasing it",
                tokens.len(),
                self.cache.capacity()
            )));
        }
        // A new sequence: nothing of the conversation is kept.
        self.reset();
        self.cache.clear();
        let n_embd = self.model.config().n_embd;
        let started = std::time::Instant::now();
        let mut pooled = vec![0.0f32; n_embd];
        let weight = 1.0 / tokens.len() as f32;
        let (mut first, total) = (true, tokens.len());
        let mut done = 0;
        while done < total {
            let chunk_len = self.prompt_batch(total - done).min(total - done).max(1);
            let chunk = &tokens[done..done + chunk_len];
            let is_last = done + chunk_len == total;
            // Which rows this pass is asked for: all for a mean, the first for cls (and then none), the last for last.
            let keep = match pooling {
                Pooling::Mean => chunk_len,
                Pooling::Cls if first => chunk_len,
                _ => 1,
            };
            let mut rows = self.model.forward_hidden(chunk, &mut self.cache, keep)?;
            match pooling {
                Pooling::Mean => {
                    for row in &mut rows {
                        for (sum, v) in pooled.iter_mut().zip(row.all()?) {
                            *sum += v * weight;
                        }
                    }
                }
                Pooling::Cls if first => pooled.copy_from_slice(rows[0].all()?),
                Pooling::Last if is_last => pooled.copy_from_slice(rows[0].all()?),
                _ => {}
            }
            self.cached.extend_from_slice(chunk);
            first = false;
            done += chunk_len;
        }
        log::info!("{} tokens embedded in {:.3} s", total, started.elapsed().as_secs_f64());
        crate::embedding::normalize(&mut pooled, normalize)?;
        self.reset();
        self.cache.clear();
        Ok(pooled)
    }

    /// Scores each of `documents` against `query` with a decoder that reranks (a Qwen3 reranker).
    ///
    /// The model's `rerank` template (`tokenizer.chat_template.rerank`) gets the query and each document in place of
    /// `{query}` and `{document}`, and the result is tokenised with no special tokens added and special-token text
    /// parsed. Rank pooling on this causal model takes the last token's row (after the final norm), applies
    /// `cls.output`, then a softmax over its two values (yes, no); the score is the first, the probability of yes,
    /// between 0 and 1.
    ///
    /// Each pair is its own sequence ([`Session::embed`]'s way: nothing of a conversation is kept).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a model that is not a reranker (its pooling is not rank, or it has no `cls.output`
    /// or no `rerank` template) or a pair that does not fit the context; model errors.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/server/server-common.cpp format_prompt_rerank
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_pooling (LLAMA_POOLING_TYPE_RANK)
    pub fn rerank(&mut self, query: &str, documents: &[String]) -> Result<crate::embedding::Reranked> {
        let unsupported = |detail: String| Error::Unsupported { path: Default::default(), detail };
        let Some(template) = self
            .model
            .rerank_template()
            .map(str::to_string)
            .filter(|_| self.pooling() == crate::embedding::Pooling::Rank)
        else {
            return Err(unsupported("this model does not rerank (it has no rerank template and rank pooling)".into()));
        };
        let mut scores = Vec::with_capacity(documents.len());
        let mut evaluated = 0;
        for document in documents {
            let prompt = fill_rerank_template(&template, query, document);
            let tokens = self.tokenizer.encode(&prompt, false, true)?;
            if tokens.is_empty() {
                return Err(unsupported("Input content cannot be empty".into()));
            }
            if tokens.len() > self.cache.capacity() {
                return Err(unsupported(format!(
                    "the input ({} tokens) exceeds the available context size ({} tokens), try increasing it",
                    tokens.len(),
                    self.cache.capacity()
                )));
            }
            self.reset();
            self.cache.clear();
            let (mut done, total) = (0, tokens.len());
            let mut last = Vec::new();
            while done < total {
                let chunk_len = self.prompt_batch(total - done).min(total - done).max(1);
                let mut rows = self.model.forward_hidden(&tokens[done..done + chunk_len], &mut self.cache, 1)?;
                if done + chunk_len == total {
                    last = rows[0].all()?.to_vec();
                }
                self.cached.extend_from_slice(&tokens[done..done + chunk_len]);
                done += chunk_len;
            }
            self.reset();
            self.cache.clear();
            let mut head = self
                .model
                .classify(&last)?
                .ok_or_else(|| unsupported("this model has no classification head (cls.output)".into()))?;
            // llama.cpp's graph: "softmax for qwen3 reranker" over the head's values; the first is P(yes).
            crate::kernels::softmax(&mut head);
            scores.push(head[0]);
            evaluated += total;
        }
        Ok(crate::embedding::Reranked { scores, tokens: evaluated })
    }

    /// Before a prompt is run: keeps the cached conversation where `prompt` leaves a long part of it behind, and
    /// puts back a kept one that shares more of `prompt` than the cache does ([`PromptCache`]).
    fn use_prompt_cache(&mut self, prompt: &[u32]) -> Result<()> {
        self.prompt_disk_pending = None;
        if (self.prompt_cache.budget == 0 && self.prompt_disk.is_none())
            || self.mtp.is_some()
            || !self.cache.can_save_prefix()
            || prompt.iter().any(|&t| t >= pictures::FIRST)
        {
            return Ok(());
        }
        let common = |a: &[u32]| a.iter().zip(prompt).take_while(|(x, y)| x == y).count();
        let held = self.cached.len().min(self.cache.len());
        let mut shared = common(&self.cached[..held]);
        if self.prompt_cache.budget > 0
            && held >= shared + PROMPT_CACHE_LEAST
            && !self.cached[..held].iter().any(|&t| t >= pictures::FIRST)
            && !self.prompt_cache.holds(&self.cached[..held])
            && let Some(saved) = self.cache.save_prefix(held)?
        {
            log::debug!("prompt cache: kept a conversation of {held} tokens ({} MiB)", saved.bytes() >> 20);
            self.prompt_cache.add(self.cached[..held].to_vec(), saved);
        }
        if let Some((index, length)) = self.prompt_cache.best(prompt)
            && length >= shared + PROMPT_CACHE_GAIN
        {
            let started = std::time::Instant::now();
            let entry = self.prompt_cache.take(index);
            if self.cache.load_prefix(&entry.saved)? {
                self.cached = entry.tokens.clone();
                self.checkpoint = None;
                // The sampler's history is the conversation's: given it again from its start.
                self.sampler.reset();
                self.sampler_seen = 0;
                shared = length;
                log::debug!(
                    "prompt cache: {length} tokens of the prompt from a kept conversation of {} in {:.1} ms",
                    entry.tokens.len(),
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
            self.prompt_cache.put_back(entry);
        }
        // The copy on disk: a longer beginning read from it, and a beginning seen before written once it has run.
        let Some(disk) = self.prompt_disk.as_mut() else { return Ok(()) };
        let beginnings = prompt_store::DiskStore::beginnings(prompt);
        if let Some((length, hash)) = disk.longest_saved(&beginnings)
            && length >= PROMPT_CACHE_LEAST.max(shared + PROMPT_CACHE_GAIN)
        {
            let started = std::time::Instant::now();
            if let Some(saved) = disk.read(hash, &prompt[..length])
                && self.cache.load_prefix(&saved)?
            {
                self.cached = prompt[..length].to_vec();
                self.checkpoint = None;
                self.sampler.reset();
                self.sampler_seen = 0;
                log::debug!(
                    "prompt cache: {length} tokens of the prompt from disk in {:.1} ms",
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
        }
        let seen = disk.longest_seen(&beginnings);
        disk.record(&beginnings);
        self.prompt_disk_pending = seen.filter(|&(length, hash)| length >= PROMPT_CACHE_LEAST && !disk.has(hash));
        Ok(())
    }

    /// After a prompt has run: writes to disk the beginning of it seen before ([`Session::use_prompt_cache`]).
    fn keep_prompt_on_disk(&mut self, prompt: &[u32]) -> Result<()> {
        let Some((length, hash)) = self.prompt_disk_pending.take() else { return Ok(()) };
        let Some(disk) = self.prompt_disk.as_mut() else { return Ok(()) };
        if self.cache.len() < length || self.cached.len() < length || self.cached[..length] != prompt[..length] {
            return Ok(());
        }
        if let Some(saved) = self.cache.save_prefix(length)? {
            disk.write(hash, prompt[..length].to_vec(), saved);
        }
        Ok(())
    }

    /// Starts a new conversation, keeping the system prompt if there is one.
    pub fn reset(&mut self) {
        self.messages.retain(|m| m.role == "system");
        self.shown.clear();
        self.to_show.clear();
        self.cache.clear();
        self.cached.clear();
        self.checkpoint = None;
        self.sampler.reset();
    }

    /// Sets (or with `None` removes) the system prompt.
    pub fn set_system(&mut self, text: Option<&str>) {
        self.messages.retain(|m| m.role != "system");
        if let Some(text) = text {
            self.messages.insert(0, Message::new("system", text));
        }
    }

    /// Adds a user message and generates the assistant's reply, calling `on_text` with each piece of
    /// text as it becomes final. Generation stops at an end-of-turn token, when `max_tokens` is reached,
    /// or when `cancel` is set (the reply so far is kept).
    ///
    /// # Errors
    ///
    /// Template, tokenizer and model errors, and [`Error::Unsupported`] when the context is full.
    /// After an error the conversation is as it was before the call: the message that could not be
    /// answered is not kept, so the next one starts from a consistent state.
    pub fn reply(
        &mut self,
        user_text: &str,
        max_tokens: Option<usize>,
        cancel: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<(String, ReplyStats)> {
        let (messages_before, shown_before) = (self.messages.len(), self.shown.len());
        let result = self.guarded(|session| session.reply_inner(user_text, max_tokens, cancel, on_text));
        if result.is_err() {
            self.messages.truncate(messages_before);
            // The pictures of the message that could not be answered wait for the next one again.
            self.to_show = self.shown.split_off(shown_before.min(self.shown.len()));
        }
        result
    }

    /// Generates for one `request` ([`Request`]), calling `on_text` with each piece of text as it becomes final.
    /// The session's conversation ([`Session::messages`]) is neither read nor changed: a request brings its own.
    /// What the cache holds from the turn or request before is reused where the new prompt starts with the same
    /// tokens.
    ///
    /// # Errors
    ///
    /// Template, tokenizer and model errors; [`Error::Unsupported`] for an empty prompt, and when the context is
    /// full.
    pub fn generate(
        &mut self,
        request: &Request,
        cancel: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<Completion> {
        self.guarded(|session| session.generate_inner(request, cancel, on_text))
    }

    /// Runs `generation` as a reply or a request is run: back on the GPU first where the session had left it and
    /// may return, the working memory held again afterwards, and after an error the cache brought back to what
    /// its record says it holds.
    fn guarded<T>(&mut self, generation: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.return_to_gpu();
        let result = generation(self);
        if let Some(r) = &mut self.gpu_return {
            r.after_reply();
        }
        // The working memory the reply let go of, held again for the next.
        self.release.hold_working_memory();
        if result.is_err() {
            // The cache may be ahead of the record of what it holds; bring it back. A cache with a
            // recurrent state may have been emptied instead (`KvCache::truncate`).
            let kept = self.cache.truncate(self.cached.len());
            self.cached.truncate(kept);
            if self.checkpoint.as_ref().is_some_and(|c| c.len() > kept) {
                self.checkpoint = None;
            }
            // The draft's cache may be ahead of its record too; it starts again.
            if let Some(d) = &mut self.draft {
                d.session.cache.truncate(0);
                d.session.cached.clear();
            }
        }
        result
    }

    /// The model's forward pass over `tokens`, the next after `self.cached`: where the GPU runs out of memory
    /// part-way (another program took memory it had been free when the session was placed, beyond what the
    /// session holds), the session moves to the CPU and the call is made again there ([`Session::leave_gpu`]).
    fn forward_recovering(&mut self, tokens: &[u32]) -> Result<Logits> {
        // With an MTP head, the model's hidden states as well, which the head reads. A picture's places are
        // not tokens: the head does not draft after them, and their positions have no hidden state kept.
        if self.reads_hidden() && !tokens.is_empty() && tokens.iter().all(|&t| t < pictures::FIRST) {
            let start = self.cache.len();
            // An assistant reads the last position's state alone; the rows before it need not reach the final norm
            // (gemma4 runs its last blocks for that row only, `ModelConfig::last_token_from`).
            let assisted = matches!(self.mtp.as_ref().map(|m| &m.head), Some(DraftHead::Assistant(_)));
            let rows = if assisted { 1 } else { tokens.len() };
            match self.model.forward_logits_and_hidden(tokens, &mut self.cache, 1, rows) {
                Ok((mut logits, hidden)) => {
                    self.record_hidden(start + tokens.len() - rows, hidden)?;
                    return logits.pop().ok_or_else(|| Error::Unsupported {
                        path: Default::default(),
                        detail: "the pass gave no logits".into(),
                    });
                }
                Err(error) if gpu_out_of_memory(&error) => {
                    let context = self.cached.clone();
                    self.leave_gpu(&error, &context)?;
                    return pictures::forward(&self.model, &mut self.cache, &self.pictures, tokens);
                }
                Err(error) => return Err(error),
            }
        }
        let start = self.cache.len();
        let logits = match pictures::forward(&self.model, &mut self.cache, &self.pictures, tokens) {
            Err(error) if gpu_out_of_memory(&error) => {
                // Once more on the GPU first, with its kept buffers given back, where the failed call left the cache as
                // it was (a recurrent state cut back empties it): memory another program took for a moment, or a
                // pool's kept buffers of other sizes, should not cost the rest of the conversation the GPU.
                let retried = if self.cache.len() == start {
                    self.model.release_gpu_pools();
                    match pictures::forward(&self.model, &mut self.cache, &self.pictures, tokens) {
                        Err(again) if gpu_out_of_memory(&again) => None,
                        other => Some(other),
                    }
                } else {
                    None
                };
                match retried {
                    Some(result) => {
                        log::info!(
                            "the GPU ran out of memory for a call; its kept buffers given back, it ran again there"
                        );
                        result
                    }
                    None => {
                        let context = self.cached.clone();
                        self.leave_gpu(&error, &context)?;
                        pictures::forward(&self.model, &mut self.cache, &self.pictures, tokens)
                    }
                }
            }
            other => other,
        }?;
        // A DFlash draft's cache follows the model's call by call, so the features kept are one call's at a time.
        self.feed_dspark()?;
        Ok(logits)
    }

    /// Whether these tokens of a prompt may be read block by block (`Model::forward_by_block`): no picture among them, no
    /// drafter that reads the hidden states of every row, and no such pass has run out of memory.
    #[cfg(feature = "cuda")]
    fn reads_by_block(&self, tokens: &[u32]) -> bool {
        self.by_block && !self.reads_hidden() && tokens.iter().all(|&t| t < pictures::FIRST)
    }

    /// Moves the session to the CPU after the GPU ran out of memory (`error`) part-way through a call, and
    /// rebuilds the cache there from `context`, the tokens whose results the conversation has so far; returns the
    /// logits after the last of them. The model's GPU memory, its cache's and the draft model are given up, which
    /// also leaves the GPU's memory to whatever needed it. In the exact mode the reply goes on as it would have on
    /// the GPU, the same bits on either device; in the fast mode the CPU's roundings can differ from that point on,
    /// as they can between the two devices anyway. Says so at warn level once, the details at info.
    fn leave_gpu(&mut self, error: &Error, context: &[u32]) -> Result<Logits> {
        log::warn!(
            "the GPU ran out of memory part-way through a reply (another program may be using it): continuing on the \
             CPU, more slowly"
        );
        log::info!(
            "leaving {} ({error}); the context of {} tokens is computed again on the CPU",
            self.device,
            context.len()
        );
        // When to look at the GPU again (`GpuReturn`).
        self.gpu_return = Some(GpuReturn::after_leaving(self.gpu_return));
        if self.draft.take().is_some() {
            log::info!("the draft model is no longer used");
        }
        // A DFlash draft goes with the GPU's cache, whose features it read.
        if matches!(self.mtp.as_ref().map(|m| &m.head), Some(DraftHead::Dspark(_))) {
            self.mtp = None;
            log::info!("the draft model is no longer used");
        }
        #[cfg(feature = "cuda")]
        self.model.leave_gpu();
        let capacity = self.cache.capacity();
        self.cache = self.model.new_cache(capacity)?;
        self.checkpoint = None;
        self.cached.clear();
        self.device = "cpu".to_string();
        // Last, once nothing of the session's is left on the GPU: the pools' kept buffers and the held working
        // memory go back to the driver.
        self.release = GpuRelease::default();
        let started = std::time::Instant::now();
        let mut logits = Logits::from_vec(Vec::new());
        let whole = self.model.config().reads_pictures_both_ways();
        for chunk in pictures::chunks(context, PROMPT_BATCH, whole) {
            logits = pictures::forward(&self.model, &mut self.cache, &self.pictures, chunk)?;
            self.cached.extend_from_slice(chunk);
        }
        log::info!("the context computed again on the CPU in {:.1} s", started.elapsed().as_secs_f64());
        Ok(logits)
    }

    /// Before a reply, for a session that left the GPU ([`Session::leave_gpu`]): when its wait is over
    /// ([`GpuReturn`]), places the model again by the memory free now, less a margin, and if it is placed on the GPU,
    /// computes the conversation so far there and carries on there. Nothing fails here: where the model does not
    /// fit, or anything goes wrong, the session stays on the CPU and waits again.
    fn return_to_gpu(&mut self) {
        // Without GPU support a session never leaves a GPU, so there is nothing to return to.
        #[cfg(not(feature = "cuda"))]
        let _ = (self.placed_by, self.gpu_return.map(|r| r.wait));
        #[cfg(feature = "cuda")]
        {
            let Some(r) = &mut self.gpu_return else { return };
            if r.stayed.is_some() {
                return;
            }
            if r.wait > 1 {
                r.wait -= 1;
                return;
            }
            let (choice, max_bytes, expert_store) = self.placed_by;
            let ordinal = match choice {
                DeviceChoice::Cuda(ordinal) => ordinal,
                _ => 0,
            };
            let capacity = self.cache.capacity();
            let margin = GpuReturn::margin(&mut self.model, capacity);
            let placed = crate::kernels::cuda::Gpu::open(ordinal).map_err(Error::from).and_then(|gpu| {
                gpu.measure_again(margin);
                let (mut n_ctx, mut warnings, mut plan) = (capacity, Vec::new(), None);
                let device = place(
                    &mut self.model,
                    choice,
                    (max_bytes, 0, expert_store),
                    &mut n_ctx,
                    false,
                    &mut warnings,
                    &mut plan,
                    &mut |_, _| {},
                )?;
                for warning in &warnings {
                    log::info!("{warning}");
                }
                Ok((device, plan))
            });
            let r = self.gpu_return.as_mut().expect("checked above");
            let device = match placed {
                Ok((device, plan)) if device.starts_with("cuda:") => {
                    self.plan = plan;
                    device
                }
                Ok(_) => {
                    r.wait = r.next_wait;
                    log::debug!(
                        "staying on the CPU: the model does not fit on the GPU with a margin of {} MiB; next look in \
                         {} replies",
                        margin >> 20,
                        r.wait
                    );
                    self.model.leave_gpu();
                    return;
                }
                Err(error) => {
                    r.wait = r.next_wait;
                    log::info!(
                        "staying on the CPU: the GPU could not be used ({error}); next look in {} replies",
                        r.wait
                    );
                    self.model.leave_gpu();
                    return;
                }
            };
            // The conversation so far, computed again on the GPU.
            let started = std::time::Instant::now();
            let context = self.cached.clone();
            let rebuilt = self.model.new_cache(capacity).and_then(|cache| {
                self.cache = cache;
                self.cached.clear();
                self.checkpoint = None;
                let whole = self.model.config().reads_pictures_both_ways();
                for chunk in pictures::chunks(&context, self.prompt_batch(context.len()), whole) {
                    pictures::forward(&self.model, &mut self.cache, &self.pictures, chunk)?;
                    self.cached.extend_from_slice(chunk);
                }
                Ok(())
            });
            // A return counts from here: one that ends before STAY_REPLIES doubles the next wait (`leave_gpu`).
            if let Some(r) = &mut self.gpu_return {
                r.stayed = Some(0);
            }
            match rebuilt {
                Ok(()) => {
                    log::info!("GPU memory is free again: back on {device}");
                    log::info!(
                        "the context of {} tokens computed again on the GPU in {:.1} s",
                        context.len(),
                        started.elapsed().as_secs_f64()
                    );
                    self.device = device;
                    self.release = GpuRelease::for_session(choice, &self.device);
                    self.release.hold_working_memory();
                }
                Err(error) => {
                    // Taken again while the conversation was computed (or another failure): back to the CPU, a
                    // return that did not last.
                    if let Err(error) = self.leave_gpu(&error, &context) {
                        log::info!("computing the conversation again on the CPU failed too: {error}");
                    }
                }
            }
        }
    }

    /// Whether the reply to `user_text` would start inside a reasoning block its prompt opens
    /// ([`crate::chat::opened_reasoning`]), so that only the block's closing tag is generated. For a view that
    /// shows reasoning apart from the answer; false when the prompt cannot be rendered.
    pub fn reply_opens_reasoning(&self, user_text: &str) -> bool {
        let mut messages = self.messages.clone();
        messages.push(Message::new("user", user_text));
        self.template.render(&messages, true, &self.special).is_ok_and(|p| crate::chat::opened_reasoning(&p).is_some())
    }

    /// [`Session::reply`] without the clean-up after an error.
    /// [`Session::reply`]: the user's message added, the conversation generated from with the session's own
    /// sampler, and the reply added to it.
    fn reply_inner(
        &mut self,
        user_text: &str,
        max_tokens: Option<usize>,
        cancel: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<(String, ReplyStats)> {
        let mut message = Message::new("user", user_text);
        message.pictures = self.to_show.len();
        self.shown.append(&mut self.to_show);
        self.messages.push(message);
        let mut request = Request::new(Input::Messages(self.messages.clone()));
        request.images = self.shown.clone();
        request.max_tokens = max_tokens;
        let done = self.generate_inner(&request, cancel, on_text)?;
        self.messages.push(Message::assistant_reply_after(&done.prompt, &done.text));
        Ok((done.text, done.stats))
    }

    /// [`Session::generate`], with a request's own sampler in the session's place while it runs.
    fn generate_inner(
        &mut self,
        request: &Request,
        cancel: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<Completion> {
        // A request's own settings are checked as the session's were.
        if let Some(sampling) = &request.sampling {
            sampling.validate()?;
        }
        let own = request.sampling.clone().map(Sampler::new);
        let own_sampler = own.is_some();
        let sessions = own.map(|sampler| std::mem::replace(&mut self.sampler, sampler));
        self.constraint = match &request.grammar {
            Some(grammar) => Some(self.constraint_for(grammar, request)?),
            None => None,
        };
        self.gate = self.gate_for(request)?;
        let result = self.generate_with(request, own_sampler, cancel, on_text);
        (self.constraint, self.gate) = (None, None);
        if let Some(sampler) = sessions {
            self.sampler = sampler;
        }
        result
    }

    /// The generation itself, with `self.sampler` the one to use: the request's own (`own_sampler`, new, to be
    /// given the whole prompt) or the session's (which has the tokens of the turns before).
    fn generate_with(
        &mut self,
        request: &Request,
        own_sampler: bool,
        cancel: &AtomicBool,
        on_text: impl FnMut(&str),
    ) -> Result<Completion> {
        let max_tokens = request.max_tokens;
        let (rendered, prompt) = match &request.input {
            Input::Messages(messages) => {
                let rendered = self.template.render_with(messages, true, &self.special, &request.template_variables)?;
                let prompt = self.chat_tokens(&rendered)?;
                (rendered, prompt)
            }
            Input::Rendered(rendered) => (rendered.clone(), self.chat_tokens(rendered)?),
            Input::Text { text, add_special } => (text.clone(), self.tokenizer.encode(text, *add_special, true)?),
            Input::Tokens(tokens) => (String::new(), tokens.clone()),
        };
        // The request's pictures take their places in the prompt ([`pictures`]).
        let picture_slots = self.picture_slots(&request.images)?;
        let prompt = match &picture_slots {
            Some((placeholder, around, slots)) => self.pictures.placed(&prompt, *placeholder, *around, slots, true)?,
            None => prompt,
        };
        if prompt.is_empty() {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "the prompt is empty: there is nothing to generate from".into(),
            });
        }

        // A kept conversation that shares more of this prompt than the cache does ([`PromptCache`]).
        self.use_prompt_cache(&prompt)?;
        // Reuse the cached prefix.
        let shared = self.cached.iter().zip(&prompt).take_while(|(a, b)| a == b).count();
        // At least one token must be run to get logits.
        let mut shared = shared.min(prompt.len().saturating_sub(1));
        // A recurrent state, or window layers kept to their window (`KvCache::needs_checkpoints`): checkpoints are taken
        // at the end of each prompt's stable part.
        let recurrent = self.cache.needs_checkpoints();
        if recurrent && shared < self.cached.len() && !self.cache.can_truncate_to(shared) {
            // A recurrent state cannot be cut back to `shared` (nor window layers whose rows from its window on are
            // gone); go back to the checkpoint if it lies within the shared prefix, else start again from nothing
            // (`KvCache::truncate`).
            match self.checkpoint.take() {
                Some(checkpoint) if checkpoint.len() <= shared => {
                    shared = self.cache.restore(&checkpoint)?;
                    self.checkpoint = Some(checkpoint);
                }
                _ => shared = self.cache.truncate(shared),
            }
        } else {
            shared = self.cache.truncate(shared);
        }
        self.cached.truncate(shared);
        // Where to take the next checkpoint: the end of the conversation rendered without the
        // generation prompt, the part every later rendering repeats. A prompt that is no conversation has none.
        // A rendered conversation (a server's chat request) brings that part with it (`Request::rendered_stable`).
        let stable_text = match &request.input {
            Input::Messages(messages) if recurrent => {
                Some(self.template.render_with(messages, false, &self.special, &request.template_variables)?)
            }
            Input::Rendered(_) if recurrent => request.rendered_stable.clone(),
            _ => None,
        };
        let stable = match stable_text {
            Some(text) => {
                let tokens = self.chat_tokens(&text)?;
                let tokens = match &picture_slots {
                    Some((placeholder, around, slots)) => {
                        self.pictures.placed(&tokens, *placeholder, *around, slots, false)?
                    }
                    None => tokens,
                };
                tokens.iter().zip(&prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1))
            }
            _ => 0,
        };
        let mut stats = ReplyStats { cached_tokens: shared, ..ReplyStats::default() };
        // The tokens the cache held are part of the prompt too. A request's own sampler has seen none of them
        // (`Request::sampling`); the session's was given them when they were run, unless a request with its own
        // sampler ran them (`sampler_seen`).
        self.sampler_seen = self.sampler_seen.min(shared);
        let unseen = if own_sampler { 0 } else { self.sampler_seen };
        // (A picture's places are no tokens, and the sampler is not told of them.)
        for &t in prompt[unseen..shared].iter().filter(|&&t| t < pictures::FIRST) {
            self.sampler.accept(t);
        }

        let started = std::time::Instant::now();
        let mut logits = Logits::from_vec(Vec::new());
        // The prompt in two runs when a checkpoint falls inside it: up to the checkpoint, then the rest. Where the
        // recurrent states are on the GPU, in one: the call that passes the checkpoint takes it inside
        // (`KvCache::checkpoint_within`), its recurrent steps cut there as the two runs were. The second run was a
        // few tokens (the generation prompt) that cost a pass over all the weights: chat prompts (fast / exact,
        // tokens/s) Qwen3.5-0.8B 19,665 / 6,779 -> 22,772 / 7,244, LFM2.5-1.2B 19,848 / 4,508 -> 22,323 / 4,666,
        // LFM2.5-8B-A1B 9,583 / 1,266 -> 11,344 / 1,340. The exact mode's bits do not change; the fast mode's
        // prompt attention then takes the whole prompt at once, which it does with where a prompt is cut.
        let within = stable > shared && self.model.gpu_forward_enabled() && self.cache.is_on_gpu();
        let runs = if stable > shared && !within {
            [shared..stable, stable..prompt.len()]
        } else {
            [shared..prompt.len(), 0..0]
        };
        // The prompt's tokens the sampler has been told of: a pass begun again does not tell it twice.
        let mut accepted = shared;
        'runs: for run in runs {
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
            let mut run = run;
            let whole_run = !run.is_empty();
            // The fewest calls of at most `prompt_batch` tokens, as equal as possible: a short last call costs
            // nearly as much as a full one (on the GPU, fewer than 16 tokens use neither the tensor cores nor
            // the tiled attention; 523 tokens took 10 + 12 + 5.4 ms as 256 + 256 + 11).
            let calls = run.len().div_ceil(self.prompt_batch(run.len())).max(1);
            if !run.is_empty() {
                log::debug!(
                    "a prompt run of {} tokens in {calls} calls (at most {} tokens a call)",
                    run.len(),
                    self.prompt_batch(run.len())
                );
            }
            let whole = self.model.config().reads_pictures_both_ways();
            #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
            let mut size = run.len().div_ceil(calls);
            // Where weights are copied in for a prompt, its calls are the parts of one pass that copies them once
            // (`Model::forward_by_block`), as many of them as it takes; what it leaves is run in calls, as here.
            #[cfg(feature = "cuda")]
            while calls > 1 && run.len() > size && self.reads_by_block(&prompt[run.clone()]) {
                let from = self.cache.len();
                let at = within.then_some(stable);
                let tokens = &prompt[run.clone()];
                match self.model.forward_by_block(tokens, &mut self.cache, size, at, self.checkpoint.as_ref(), cancel) {
                    ReadByBlock::Read(after, n, checkpoint) => {
                        logits = after;
                        if within && from < stable && stable < from + n {
                            self.checkpoint = checkpoint.map(|c| *c);
                        } else if within && from + n == stable {
                            self.checkpoint = Some(self.cache.checkpoint()?);
                        }
                        let read = &prompt[run.start..run.start + n];
                        self.cached.extend_from_slice(read);
                        for (i, &t) in read.iter().enumerate() {
                            if run.start + i >= accepted {
                                self.sampler.accept(t);
                            }
                        }
                        accepted = accepted.max(run.start + n);
                        run.start += n;
                        if cancel.load(Ordering::Relaxed) {
                            break 'runs;
                        }
                    }
                    ReadByBlock::NotHere => break,
                    ended => {
                        // The cache is back at the pass's start, or at the last checkpoint, or empty.
                        self.cached.truncate(self.cache.len());
                        if self.checkpoint.as_ref().is_some_and(|c| c.len() > self.cache.len()) {
                            self.checkpoint = None;
                        }
                        match ended {
                            ReadByBlock::Failed(error) if gpu_out_of_memory(&error) => {
                                log::info!(
                                    "the GPU ran out of memory for a prompt read block by block ({error}): it is read \
                                     in calls from here on"
                                );
                                self.by_block = false;
                                self.model.release_gpu_pools();
                                run.start = self.cache.len();
                                size = run.len().div_ceil(run.len().div_ceil(self.prompt_batch(run.len())).max(1));
                            }
                            ReadByBlock::Failed(error) => return Err(error),
                            _ => break 'runs,
                        }
                    }
                }
            }
            // A checkpoint is asked of one call of the model: a pass with a picture is several, each taken on its own here.
            for chunk in pictures::chunks(&prompt[run.clone()], size, whole).into_iter().flat_map(pictures::pieces) {
                let (from, to) = (self.cache.len(), self.cache.len() + chunk.len());
                let inside = within && from < stable && stable < to && self.cache.checkpoint_within(stable);
                logits = self.forward_recovering(chunk)?;
                if inside {
                    self.checkpoint = self.cache.take_checkpoint_within();
                } else if within && to == stable {
                    self.checkpoint = Some(self.cache.checkpoint()?);
                }
                self.cached.extend_from_slice(chunk);
                for (i, &t) in chunk.iter().enumerate().filter(|&(_, &t)| t < pictures::FIRST) {
                    if from + i >= accepted {
                        self.sampler.accept(t);
                    }
                }
                accepted = accepted.max(to);
                if cancel.load(Ordering::Relaxed) {
                    break 'runs;
                }
            }
            if run.end == stable && whole_run {
                self.checkpoint = Some(self.cache.checkpoint()?);
            }
        }
        stats.prompt_tokens = prompt.len() - shared;
        stats.prompt_seconds = started.elapsed().as_secs_f64();
        if !cancel.load(Ordering::Relaxed) {
            self.keep_prompt_on_disk(&prompt)?;
        }

        let started = std::time::Instant::now();
        let mut out = Output::new(&request.stop, on_text);
        // A preserved token is one the tokenizer reads its text as: that one token.
        let kept = request.preserved_tokens.iter().filter_map(|text| match self.tokenizer.encode(text, false, true) {
            Ok(ids) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        });
        out.decoder.keep(kept.collect());
        // Whether the model ended its turn, rather than being stopped.
        let mut ended = false;
        // A draft model sees no pictures: a conversation with one is generated without it.
        let pictured = prompt.iter().any(|&t| t >= pictures::FIRST);
        if (self.draft.is_some() || self.mtp.is_some() || self.lookup > 0) && !logits.is_empty() && !pictured {
            let drafted = {
                let mut emit = |session: &Session, token: u32| out.token(&session.tokenizer, token);
                self.generate_drafted(logits, max_tokens, cancel, &mut stats, &mut emit)
            };
            logits = match drafted {
                Ok(turn_ended) => {
                    ended = turn_ended;
                    Logits::from_vec(Vec::new())
                }
                // The GPU ran out of memory part-way: the prompt and every token shown so far again on the CPU, and
                // the reply goes on from there without the draft (`Session::leave_gpu`).
                Err(error) if gpu_out_of_memory(&error) => {
                    let context: Vec<u32> = prompt.iter().chain(&out.generated).copied().collect();
                    self.leave_gpu(&error, &context)?
                }
                Err(error) => return Err(error),
            };
        }
        while !cancel.load(Ordering::Relaxed)
            && max_tokens.is_none_or(|m| out.generated.len() < m)
            && !logits.is_empty()
            && out.stopped.is_none()
        {
            let token = self.draw(&mut logits)?;
            if self.end_of_generation.contains(&token) {
                ended = true;
                break;
            }
            self.accept(token)?;
            if !out.token(&self.tokenizer, token) || self.cache.len() >= self.cache.capacity() {
                break;
            }
            logits = self.forward_recovering(&[token])?;
            self.cached.push(token);
        }
        out.finish(&self.tokenizer);
        if !own_sampler {
            // The session's sampler was given the prompt and every token generated.
            self.sampler_seen = self.cached.len();
        }
        stats.generated_tokens = out.generated.len();
        stats.generate_seconds = started.elapsed().as_secs_f64();
        if let Some(learner) = &mut self.learner
            && !pictured
        {
            learner.learn(&prompt, &out.generated);
        }
        let finish = match out.stopped {
            Some(stop) => Finish::StopText(stop),
            None if ended => Finish::Stop,
            None if cancel.load(Ordering::Relaxed) => Finish::Cancelled,
            None => Finish::Length,
        };
        Ok(Completion { text: std::mem::take(&mut out.reply), finish, stats, prompt: rendered })
    }
}

impl crate::embedding::Embedder for Session {
    fn pooling(&self) -> crate::embedding::Pooling {
        Session::pooling(self)
    }

    fn embedding_tokens(&self, text: &str) -> Result<Vec<u32>> {
        Session::embedding_tokens(self, text)
    }

    fn n_ctx(&self) -> usize {
        Session::n_ctx(self)
    }

    fn embed(&mut self, tokens: &[u32], normalize: i32) -> Result<Vec<f32>> {
        Session::embed(self, tokens, normalize)
    }

    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<crate::embedding::Reranked> {
        Session::rerank(self, query, documents)
    }

    fn set_pooling(&mut self, pooling: crate::embedding::Pooling) {
        self.pooling_override = Some(pooling);
    }
}

/// Whether a check of a few guessed tokens costs several times one token's pass: on an Apple GPU without the tensor operations
/// (M1 to M4).
///
/// DECISION: there prompt lookup proposes after a match of [`LOOKUP_LONG`] tokens alone. A pass of 2 to 32 tokens took 2.6 times one
/// token's on gemma-4-E2B Q8_0 and up to 5 on Llama-3.1-8B Q4_K_M (an M6 with its tensors turned off; 1.4 and 2 with them), and
/// proposing after short matches too made new writing 3 to 13% slower.
fn checks_cost_more(model: &Model) -> bool {
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    if let Some(gpu) = model.pass_gpu() {
        return gpu.tensor_kernels().is_err();
    }
    let _ = model;
    false
}

/// How many tokens before `at` in `context` are the ones before its end, in the same order, counted up to `most`.
fn matched_before(context: &[u32], at: usize, most: usize) -> usize {
    context[..at].iter().rev().zip(context.iter().rev()).take(most).take_while(|(a, b)| a == b).count()
}

/// Prompt lookup's proposals ([`SessionOptions::lookup`]): the tokens that followed the latest earlier occurrence of the
/// last `n` tokens of `context`, for `n` from [`LOOKUP_LONGEST`] down to [`LOOKUP_SHORTEST`] (the longest that occurred),
/// at most `count` of them, or `long_count` where at least [`LOOKUP_LONG`] tokens match; none where no run of them occurred
/// before.
fn lookup_proposals(context: &[u32], count: usize, long_count: usize) -> Vec<u32> {
    let len = context.len();
    for n in (LOOKUP_SHORTEST..=LOOKUP_LONGEST).rev() {
        if len <= n {
            continue;
        }
        let tail = &context[len - n..];
        // The latest start i < len - n with context[i..i + n] == tail.
        if let Some(i) = (0..len - n).rev().find(|&i| &context[i..i + n] == tail) {
            let from = i + n;
            let count = if matched_before(context, from, LOOKUP_LONG) == LOOKUP_LONG { long_count } else { count };
            return context[from..(from + count).min(len)].to_vec();
        }
    }
    Vec::new()
}

/// The rerank prompt: `{query}` and `{document}` of `template` replaced in one pass, so that a query or
/// a document that contains either word is left as it is.
fn fill_rerank_template(template: &str, query: &str, document: &str) -> String {
    let mut prompt = String::with_capacity(template.len() + query.len() + document.len());
    let mut rest = template;
    while !rest.is_empty() {
        if let Some(tail) = rest.strip_prefix("{query}") {
            prompt.push_str(query);
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix("{document}") {
            prompt.push_str(document);
            rest = tail;
        } else {
            let n = rest.chars().next().map_or(1, char::len_utf8);
            prompt.push_str(&rest[..n]);
            rest = &rest[n..];
        }
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prompt cache keeps conversations within its budget, the least recently used dropped first, and finds the
    /// one that shares the longest start with a prompt.
    #[test]
    fn the_prompt_cache_keeps_what_fits_and_finds_the_longest_start() {
        let saved = |tokens: usize| {
            let mut cache = crate::model::kv_cache::KvCache::new(vec![4], 1000);
            cache.push_positions(&(0..tokens).collect::<Vec<_>>());
            cache.append(0, &vec![1.0; 4 * tokens], &vec![1.0; 4 * tokens]);
            cache.save_prefix(tokens).unwrap().unwrap()
        };
        let one = saved(100).bytes();
        let mut cache = PromptCache::new(2 * one + one / 2);
        let a: Vec<u32> = (0..100).collect();
        let b: Vec<u32> = (0..50).chain(500..550).collect();
        let c: Vec<u32> = (900..1000).collect();
        cache.add(a.clone(), saved(100));
        cache.add(b.clone(), saved(100));
        assert!(cache.holds(&a[..60]) && cache.holds(&b));
        let prompt: Vec<u32> = (0..80).chain([7]).collect();
        assert_eq!(cache.best(&prompt).map(|(i, n)| (cache.entries[i].tokens[0], n)), Some((0, 80)));
        // A is used; C then leaves no room for three, and B, the least recently used, goes.
        let (i, _) = cache.best(&prompt).unwrap();
        let entry = cache.take(i);
        cache.put_back(entry);
        cache.add(c.clone(), saved(100));
        assert!(cache.holds(&a) && cache.holds(&c) && !cache.holds(&b));
        // An entry that a new one begins with is replaced by it.
        let longer: Vec<u32> = (900..1000).chain(2000..2010).collect();
        cache.add(longer.clone(), saved(110));
        assert_eq!(cache.entries.iter().filter(|e| e.tokens[0] == 900).count(), 1);
        // A prompt cannot take its last token from the cache: it must be run for its logits.
        assert_eq!(cache.best(&c).map(|(_, n)| n), Some(99));
    }

    /// The latest earlier occurrence of the longest tail that occurred, its followers up to `count`; none without one.
    #[test]
    fn lookup_proposes_what_followed_the_last_time() {
        // ... 1 2 3 4 [5 6 7] ... 9 2 3 4 -> the tail "2 3 4" was last followed by 5 6 7.
        let c = [1, 2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4];
        let lookup_proposals = |context: &[u32], count| super::lookup_proposals(context, count, count);
        assert_eq!(lookup_proposals(&c, 3), [5, 6, 7]);
        assert_eq!(lookup_proposals(&c, 20), [5, 6, 7, 8, 9, 2, 3, 4]);
        // The latest occurrence wins: "0 1 2" was followed by 3, then later by 9.
        assert_eq!(lookup_proposals(&[0, 1, 2, 3, 0, 1, 2, 9, 5, 0, 1, 2], 2), [9, 5]);
        // A run of two tokens is not looked for.
        assert!(lookup_proposals(&[1, 2, 3, 1, 2], 2).is_empty());
        // A longer tail is preferred to a shorter one: "7 1 2" occurred followed by 4.
        assert_eq!(lookup_proposals(&[7, 1, 2, 4, 1, 2, 5, 7, 1, 2], 1), [4]);
        assert!(lookup_proposals(&[1, 2, 3, 4], 4).is_empty());
        assert!(lookup_proposals(&[5], 4).is_empty());
        // Copied text: from the twelfth token that matches on, as many as may be proposed at once.
        let copied = |matching: u32| -> Vec<u32> { (0..60).chain([99]).chain(20..20 + matching).collect() };
        assert_eq!(super::lookup_proposals(&copied(11), 2, 9), [31, 32]);
        assert_eq!(super::lookup_proposals(&copied(12), 2, 9), (32..41).collect::<Vec<_>>());
    }

    #[test]
    fn the_rerank_template_is_filled_in_one_pass() {
        let t = "<Query>: {query}\n<Document>: {document}<|im_end|>";
        assert_eq!(
            fill_rerank_template(t, "a {document} b", "ü{query}"),
            "<Query>: a {document} b\n<Document>: ü{query}<|im_end|>"
        );
        assert_eq!(fill_rerank_template("no slots", "q", "d"), "no slots");
    }

    /// A reply's text is shown as it comes but for what a stop text may start with; the first stop text to appear
    /// ends it and is not part of it; text held for a stop text that never came is shown at the end.
    #[test]
    fn stop_texts_end_a_reply_and_are_held_back_until_known() {
        let run = |stops: &[&str], pieces: &[&str]| {
            let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let mut shown = Vec::new();
            let mut out = Output::new(&stops, |text: &str| shown.push(text.to_string()));
            for piece in pieces {
                out.text(piece);
            }
            out.flush();
            let (reply, stopped) = (out.reply.clone(), out.stopped);
            drop(out);
            (reply, stopped, shown)
        };
        // No stop texts: every piece as it is.
        assert_eq!(
            run(&[], &["Hello", ", ", "world"]),
            ("Hello, world".into(), None, vec!["Hello".into(), ", ".into(), "world".into()])
        );
        // A stop text across pieces: "\n" is held, "\nUser" completes it; nothing after it is shown.
        let (reply, stopped, shown) = run(&["\nUser:"], &["Yes.", "\n", "User", ": more", " text"]);
        assert_eq!((reply.as_str(), stopped), ("Yes.", Some(0)));
        assert_eq!(shown, ["Yes."]);
        // A start that turns out not to be a stop text is shown once it is known.
        let (reply, stopped, shown) = run(&["</s>"], &["a <", "/b> c", " <"]);
        assert_eq!((reply.as_str(), stopped), ("a </b> c <", None));
        assert_eq!(shown, ["a ", "</b> c", " ", "<"]);
        // The earliest stop text wins, whatever its place in the list; an empty one is no stop text.
        assert_eq!(run(&["", "zz", "b"], &["abc zz"]).1, Some(2));
        assert_eq!(run(&["", "zz", "b"], &["abc zz"]).0, "a");
        // Multi-byte text is cut only between characters.
        assert_eq!(run(&["é!"], &["café", " é", "?"]).0, "café é?");
    }

    /// Loading progress counts each step's bytes towards the total, never past it, says where they went, and
    /// marks the draft's.
    #[test]
    fn loading_progress_counts_to_the_total_and_marks_the_draft() {
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let progress = {
            let seen = std::sync::Arc::clone(&seen);
            Progress::new(move |p| seen.lock().unwrap().push(p))
        };
        let gpu = tensmem::DeviceId::new(tensmem::DeviceKind::Cuda, 0);
        let mut loading = Loading { progress: Some(&progress), done: 0, total: 100 };
        loading.add(gpu, 60);
        loading.add(tensmem::DeviceId::CPU, 40);
        let draft = progress.for_draft();
        let mut loading = Loading { progress: Some(&draft), done: 0, total: 10 };
        loading.add(tensmem::DeviceId::CPU, 15);
        let seen = seen.lock().unwrap();
        let summary: Vec<_> = seen.iter().map(|p| (p.draft, p.to, p.bytes, p.done, p.total)).collect();
        assert_eq!(
            summary,
            [
                (false, gpu, 60, 60, 100),
                (false, tensmem::DeviceId::CPU, 40, 100, 100),
                (true, tensmem::DeviceId::CPU, 15, 10, 10)
            ]
        );
        // Nothing to tell: no function, no calls.
        Loading { progress: None, done: 0, total: 1 }.add(gpu, 1);
    }

    /// Leaving the GPU, going back, and leaving again before a return lasts: the waits before looking at the GPU
    /// double, up to the most; a return that lasts brings them back to one reply.
    #[test]
    fn the_waits_before_going_back_to_the_gpu_double_until_a_return_lasts() {
        let back = |r: &mut GpuReturn| r.stayed = Some(0);
        let mut r = GpuReturn::after_leaving(None);
        let mut waits = vec![r.wait];
        for _ in 0..8 {
            back(&mut r);
            r.after_reply();
            r = GpuReturn::after_leaving(Some(r));
            waits.push(r.wait);
        }
        assert_eq!(waits, [1, 2, 4, 8, 16, 32, 64, 64, 64]);
        back(&mut r);
        for _ in 0..STAY_REPLIES {
            r.after_reply();
        }
        assert_eq!(GpuReturn::after_leaving(Some(r)).wait, 1, "after a return that lasted");
        // The first time, and after a stay on the CPU without a return: a look after the next reply.
        assert_eq!(GpuReturn::after_leaving(Some(GpuReturn::after_leaving(None))).wait, 1);
    }
    /// A lazy grammar is not applied while the text is inside the reasoning block: a trigger written there wakes
    /// nothing, the tag that ends the block is given to the grammar (it may be a trigger), and one after it wakes
    /// the grammar. And a budget ends the block: its end tag's tokens are forced when the tokens are spent.
    #[test]
    fn a_lazy_grammar_waits_through_the_reasoning() {
        let pieces = ["<think>", "</think>", "<call>", "x", " ", "</", "think>"];
        let pieces = pieces.map(|piece| piece.as_bytes().to_vec()).to_vec();
        let vocabulary = Arc::new(Vocabulary::from_pieces(pieces, &[]));
        let grammar = Arc::new(Grammar::parse("root ::= \"<call>\" \"x\"", None).unwrap());
        let constraint = || Constraint {
            matcher: grammar.matcher(),
            vocabulary: Arc::clone(&vocabulary),
            waiting: Some(Waiting {
                patterns: vec![("<call>".into(), fancy_regex::Regex::new("<call>").unwrap())],
                buffer: Vec::new(),
                tokens: Vec::new(),
            }),
            lazy: true,
        };
        let gate = |ends: &[&[u32]], budget: Option<usize>| {
            ReasoningGate::new(vec![0], ends.iter().map(|end| end.to_vec()).collect(), budget, Arc::clone(&vocabulary))
        };
        // What Session::accept does with a token.
        fn accept(constraint: &mut Constraint, gate: &mut ReasoningGate, token: u32) {
            let applies = gate.lets_lazy_grammar_apply();
            gate.accept(token);
            if !applies && gate.state == GateState::Done {
                for end in gate.end_match.map(|end| gate.ends[end].clone()).unwrap_or_default() {
                    constraint.accept(end).unwrap();
                }
            }
            if applies {
                constraint.accept(token).unwrap();
            }
        }
        let (mut reasons, mut block) = (constraint(), gate(&[&[1]], None));
        // <think> x <call> x: the call's marker inside the reasoning wakes nothing.
        for token in [0, 3, 2, 3] {
            accept(&mut reasons, &mut block, token);
        }
        assert!(reasons.waiting.is_some() && !block.lets_lazy_grammar_apply());
        // </think>: the grammar applies again, still waiting; then <call> wakes it and x completes it.
        accept(&mut reasons, &mut block, 1);
        assert!(reasons.waiting.is_some() && block.lets_lazy_grammar_apply());
        accept(&mut reasons, &mut block, 2);
        assert!(reasons.waiting.is_none() && !reasons.matcher.complete());
        accept(&mut reasons, &mut block, 3);
        assert!(reasons.matcher.complete());

        // Where the call's marker is itself an end of the reasoning (Qwen3.5, Ling 3), it ends the block and,
        // given to the grammar, wakes it.
        let (mut ended_by_call, mut block) = (constraint(), gate(&[&[1], &[2]], None));
        for token in [0, 3, 2] {
            accept(&mut ended_by_call, &mut block, token);
        }
        assert!(ended_by_call.waiting.is_none() && block.lets_lazy_grammar_apply());
        accept(&mut ended_by_call, &mut block, 3);
        assert!(ended_by_call.matcher.complete());

        // Without a block the grammar wakes at once.
        let (mut plain, mut block) = (constraint(), gate(&[&[1]], None));
        accept(&mut plain, &mut block, 2);
        assert!(plain.waiting.is_none());

        // A budget of two tokens: after two tokens of reasoning the end tag's tokens are forced, one by one (here
        // the tag is two tokens), and the block is over.
        let mut spent = gate(&[&[5, 6]], Some(2));
        assert_eq!(spent.forcing(), None);
        for token in [0, 3] {
            spent.accept(token);
        }
        assert_eq!((spent.state, spent.forcing()), (GateState::Counting, None));
        spent.accept(3);
        assert_eq!(spent.forcing(), Some(5));
        spent.accept(5);
        assert_eq!(spent.forcing(), Some(6));
        spent.accept(6);
        assert_eq!((spent.state, spent.forcing(), spent.end_match), (GateState::Done, None, Some(0)));
        // A budget of none ends the block as it opens; a block that closes in time is never forced.
        let mut none = gate(&[&[1]], Some(0));
        none.accept(0);
        assert_eq!(none.forcing(), Some(1));
        let mut in_time = gate(&[&[1]], Some(5));
        for token in [0, 3, 1] {
            in_time.accept(token);
        }
        assert_eq!((in_time.state, in_time.forcing()), (GateState::Done, None));
    }
}

#[cfg(test)]
mod sort_messages_tests {
    use super::*;

    /// What needs nothing done is a note, with its rule id kept for a user who asks; what is wrong, slower or not as
    /// asked stays a warning, without its rule id.
    #[test]
    fn notes_and_warnings_are_told_apart() {
        let messages = [
            "hf-byte-vocabulary: the byte-level vocabulary has no token for 21 of the 256 bytes (0x04)",
            "config.json was completed from tenslib's table of transformers 4.57.6 defaults, not by transformers",
            "the tokenizer has 262145 tokens and the model's embedding 262144 rows: a message that holds one of the last \
             1 tokens cannot be run",
            "the model's generation settings have do_sample false, so replies are greedy",
            "the context is 4096 tokens rather than 8192, so that the whole model and its cache fit on cuda:0",
            "3.6 of the model's 17.1 GiB are experts' weights that did not fit on cuda:0 beside the rest",
            "\"lm_head.weight\" is in model-00002.safetensors, but the index lists model-00001.safetensors",
            "the GPU is not used (no driver); running on the CPU",
            "some-rule: tokenizer.ggml.pre is absent or empty: the default pre-tokenizer is used",
            "the draft small.gguf is not used: another vocabulary",
        ]
        .map(String::from)
        .to_vec();
        let (warnings, notes) = sort_messages(messages);
        assert_eq!(notes.len(), 7, "{notes:#?}");
        assert!(notes[0].starts_with("hf-byte-vocabulary: "), "a note keeps its rule id");
        assert_eq!(
            warnings,
            [
                "the GPU is not used (no driver); running on the CPU",
                "tokenizer.ggml.pre is absent or empty: the default pre-tokenizer is used",
                "the draft small.gguf is not used: another vocabulary",
            ]
        );
        // Only an id (lower case, digits, a hyphen) is taken off: a message that begins with other words before a
        // colon keeps them.
        assert_eq!(without_rule_id("cuda:0: out of memory"), "cuda:0: out of memory");
        assert_eq!(without_rule_id("the KV cache is F16: why"), "the KV cache is F16: why");
    }
}
