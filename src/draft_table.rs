//! # Draft tables
//!
//! A draft table lists, for contexts of a few tokens, the token a model most often wrote next, and how sure that
//! is. It is built from the model's own replies, so it knows the model's own phrasing (ordinary text gives
//! nothing). A session proposes from it where prompt lookup has nothing to propose; the model checks every
//! proposal, so the reply is the same with or without it, only quicker where the model repeats itself.
//!
//! ```text
//!   the model file's metadata key tens.draft_table.data (base64) --+
//!   the model file's tensor tens.draft_table (I8)  ----------------+-> table bytes ('TDT1' ...) -> DraftTable
//!   <stem>.tdt beside a GGUF file, draft-table.tdt in a directory -+     (a .tdt adds a header: 'TDTF', the
//!                                                                        vocabulary size and fingerprint)
//! ```
//!
//! ## The table
//!
//! Little-endian: `'TDT1'`, u32 version (1), u32 `n_min`, u32 `n_max` (the shortest and longest context, at most
//! 64), u64 `n_entries`, then the entries, 20 bytes each: u64 hash of the context, u32 next token, u32 `count`
//! (how often it came next), u32 `total` (how often the context was seen), in strictly increasing order of hash.
//! The hash of a context of `n` tokens, oldest first: `h = 0`, `h = h * 1099511628211 + t` for each token, then
//! `h ^ (n * 0x9E3779B97F4A7C15)`, all modulo 2^64.
//!
//! ## Where a session finds one
//!
//! The first that exists and passes its checks ([`find`]): a file the caller names; the model file's own (the
//! tensor where there is one, else the key); `<stem>.tdt` beside a GGUF file (`<stem>`: the name without `.gguf`
//! and without a split part's `-00001-of-00003`); `draft-table.tdt` in the model's directory. A table that fails
//! its checks, or was built for another vocabulary, is passed over and the model runs without it: a table only
//! ever changes speed.
//!
//! A `.tdt` file: `'TDTF'`, u32 version (1), u32 vocabulary size, u64 fingerprint ([`fingerprint`]), two strings
//! (each a u32 byte length and UTF-8: what the table was built from, the model it was built for), then the table.
//! The fingerprint is the first 8 bytes, little-endian, of the SHA-256 of the vocabulary's tokens in id order,
//! each as a u32 byte length and its bytes, the tokens as a GGUF file holds them: a GGUF file and the Hugging Face
//! directory it was converted from give the same value, so one table serves both.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// The first bytes of a table.
const TABLE_MAGIC: &[u8; 4] = b"TDT1";
/// The first bytes of a `.tdt` file.
const FILE_MAGIC: &[u8; 4] = b"TDTF";
/// The longest context a table may hold.
const LONGEST: u32 = 64;
/// The metadata keys and the tensor of a table in a GGUF file.
pub const KEY_DATA: &str = "tens.draft_table.data";
/// The vocabulary size a table in a GGUF file was built for.
pub const KEY_N_VOCAB: &str = "tens.draft_table.n_vocab";
/// What a table in a GGUF file was built from.
pub const KEY_CORPUS: &str = "tens.draft_table.corpus";
/// The fingerprint of the vocabulary a table in a GGUF file was built for (optional).
pub const KEY_TOKENIZER: &str = "tens.draft_table.tokenizer";
/// The tensor that holds a table in a GGUF file.
pub const TENSOR: &str = "tens.draft_table";
/// The name of the table shared by every model file in a directory.
pub const DIRECTORY_FILE: &str = "draft-table.tdt";

/// A draft table: for each context hash, the token that most often came next and how sure that is.
#[derive(Debug, Clone)]
pub struct DraftTable {
    /// The shortest and longest context.
    n_min: usize,
    n_max: usize,
    /// The hashes, in increasing order, and beside them (next, count, total).
    hashes: Vec<u64>,
    entries: Vec<(u32, u32, u32)>,
    /// Where it was found, for messages.
    pub source: String,
    /// What it was built from (may be empty).
    pub corpus: String,
}

/// The hash of a context: its tokens, oldest first.
#[must_use]
pub fn context_hash(context: &[u32]) -> u64 {
    let h = context.iter().fold(0u64, |h, &t| h.wrapping_mul(1_099_511_628_211).wrapping_add(u64::from(t)));
    h ^ (context.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The fingerprint of a vocabulary: its tokens in id order, as a GGUF file's `tokenizer.ggml.tokens` holds them.
#[must_use]
pub fn fingerprint<'a>(tokens: impl IntoIterator<Item = &'a [u8]>) -> u64 {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update((token.len() as u32).to_le_bytes());
        hash.update(token);
    }
    let digest: [u8; 32] = hash.finalize().into();
    let (first, _) = digest.split_first_chunk::<8>().unwrap_or((&[0; 8], &[]));
    u64::from_le_bytes(*first)
}

/// Reads a little-endian u32 at `at`.
fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// Reads a little-endian u64 at `at`.
fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

impl DraftTable {
    /// A table from its bytes, for a vocabulary of `n_vocab` tokens; `None` for bytes that fail its checks (another
    /// magic or version, a wrong length, hashes out of order, a token outside the vocabulary, a count of 0 or above
    /// its total).
    #[must_use]
    pub fn from_bytes(b: &[u8], n_vocab: usize) -> Option<DraftTable> {
        if b.get(..4)? != TABLE_MAGIC || u32_at(b, 4)? != 1 {
            return None;
        }
        let (n_min, n_max, n) = (u32_at(b, 8)?, u32_at(b, 12)?, u64_at(b, 16)?);
        if !(1 <= n_min && n_min <= n_max && n_max <= LONGEST) {
            return None;
        }
        let n = usize::try_from(n).ok()?;
        if n.checked_mul(20)?.checked_add(24)? != b.len() {
            return None;
        }
        let (mut hashes, mut entries) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for e in b[24..].as_chunks::<20>().0 {
            let (h, next, count, total) = (u64_at(e, 0)?, u32_at(e, 8)?, u32_at(e, 12)?, u32_at(e, 16)?);
            if hashes.last().is_some_and(|&last| h <= last) || next as usize >= n_vocab || count == 0 || count > total {
                return None;
            }
            hashes.push(h);
            entries.push((next, count, total));
        }
        Some(DraftTable {
            n_min: n_min as usize,
            n_max: n_max as usize,
            hashes,
            entries,
            source: String::new(),
            corpus: String::new(),
        })
    }

    /// The table's bytes from its entries (hash, next, count, total), which are sorted by hash here.
    ///
    /// # Panics
    ///
    /// If `n_min` and `n_max` are not `1 <= n_min <= n_max <= 64`.
    #[must_use]
    pub fn pack(entries: &mut [(u64, u32, u32, u32)], n_min: u32, n_max: u32) -> Vec<u8> {
        assert!(1 <= n_min && n_min <= n_max && n_max <= LONGEST, "contexts of 1 to 64 tokens");
        entries.sort_unstable();
        let mut out = Vec::with_capacity(24 + 20 * entries.len());
        out.extend_from_slice(TABLE_MAGIC);
        for v in [1, n_min, n_max] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for &(h, next, count, total) in entries.iter() {
            out.extend_from_slice(&h.to_le_bytes());
            for v in [next, count, total] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// The number of contexts it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.hashes.len()
    }

    /// Whether it holds none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    /// The bytes it takes in memory.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.hashes.len() * 20
    }

    /// Up to `most` tokens to follow `tokens`: the longest context the table knows proposes its token while it came
    /// next at least `least_share` of the times the context was seen; the token is added and the lookup repeated.
    #[must_use]
    pub fn propose(&self, tokens: &[u32], most: usize, least_share: f64) -> Vec<u32> {
        self.propose_chained(tokens, most, least_share, 0.0)
    }

    /// As [`DraftTable::propose`], and stopping as well where the product of the proposals' shares would fall below
    /// `least_product` (0: no such limit): long drafts where the table is sure all along, short ones elsewhere.
    #[must_use]
    pub fn propose_chained(&self, tokens: &[u32], most: usize, least_share: f64, least_product: f64) -> Vec<u32> {
        let find = |h: u64| self.hashes.binary_search(&h).ok().map(|i| self.entries[i]);
        propose_from(&find, (self.n_min, self.n_max), tokens, (most, least_share, least_product), 1)
    }
}

/// Up to `limits.0` tokens to follow `tokens` from a table looked up by `find` (contexts of `sizes.0` to `sizes.1`
/// tokens): the longest context known, seen at least `least_seen` times, proposes its token while it came next at
/// least `limits.1` of those times and the product of the shares so far stays at least `limits.2`; the token is added
/// and the lookup repeated.
fn propose_from(
    find: &dyn Fn(u64) -> Option<(u32, u32, u32)>,
    sizes: (usize, usize),
    tokens: &[u32],
    limits: (usize, f64, f64),
    least_seen: u32,
) -> Vec<u32> {
    let (n_min, n_max) = sizes;
    let (most, least_share, least_product) = limits;
    let mut product = 1.0;
    let mut context: Vec<u32> = tokens[tokens.len().saturating_sub(n_max)..].to_vec();
    let mut out = Vec::new();
    while out.len() < most {
        let longest = n_max.min(context.len());
        let found = (n_min..=longest)
            .rev()
            .find_map(|n| find(context_hash(&context[context.len() - n..])).filter(|e| e.2 >= least_seen));
        let Some((next, count, total)) = found else { break };
        let share = f64::from(count) / f64::from(total);
        if share < least_share || product * share < least_product {
            break;
        }
        product *= share;
        out.push(next);
        context.push(next);
        if context.len() > n_max {
            context.remove(0);
        }
    }
    out
}

/// A draft table learnt from use ([`crate::session::SessionOptions::learn_drafts`]): the model's replies are added to
/// it as they are written, and it is kept in a `.tdt` file (written in the background every
/// [`Learner::SAVE_EVERY`] tokens learnt and when the session ends, under a temporary name then renamed, readable by
/// the user alone).
///
/// For each context of 2 to 8 tokens it keeps one candidate next token and how often the context was seen. The
/// candidate is counted as a majority vote is: one more when it comes next, one less when another token does, and
/// replaced by that token when its count reaches 0. So the count never exceeds how often the candidate came next, and
/// the share it gives is if anything too low: a proposal is never made on more confidence than was seen.
#[derive(Debug)]
pub(crate) struct Learner {
    path: PathBuf,
    n_vocab: usize,
    fingerprint: u64,
    model: String,
    entries: std::collections::HashMap<u64, (u32, u32, u32)>,
    learnt: usize,
    writer: Option<std::thread::JoinHandle<()>>,
}

impl Learner {
    /// Contexts of this many tokens and up.
    const N_MIN: usize = 2;
    /// Contexts of at most this many tokens.
    const N_MAX: usize = 8;
    /// The most contexts kept (about 40 MB of file); beyond it those seen least are dropped.
    const MOST: usize = 2 << 20;
    /// Tokens learnt between writes of the file.
    const SAVE_EVERY: usize = 4096;
    /// A context proposes only once it has been seen this many times.
    const LEAST_SEEN: u32 = 2;

    /// The table in `path` for a vocabulary of `n_vocab` tokens with fingerprint `fingerprint`, or a new one where
    /// there is none (or it is for another vocabulary, or damaged: it is then replaced).
    pub(crate) fn open(path: &Path, n_vocab: usize, fingerprint: u64, model: &str) -> Learner {
        let mut entries = std::collections::HashMap::new();
        if let Ok(bytes) = std::fs::read(path) {
            match read_file(&bytes, n_vocab, fingerprint) {
                Some((table, _)) => entries.extend(table.hashes.iter().copied().zip(table.entries.iter().copied())),
                None => log::info!(
                    "the learnt draft table {} is for another model or damaged: a new one is started",
                    path.display()
                ),
            }
        }
        Learner {
            path: path.to_path_buf(),
            n_vocab,
            fingerprint,
            model: model.to_string(),
            entries,
            learnt: 0,
            writer: None,
        }
    }

    /// The number of contexts it holds.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Learns `reply`, which followed `before` (the end of its prompt), and writes the file when it is due.
    pub(crate) fn learn(&mut self, before: &[u32], reply: &[u32]) {
        let tokens: Vec<u32> =
            before[before.len().saturating_sub(Self::N_MAX)..].iter().chain(reply).copied().collect();
        let first = tokens.len() - reply.len();
        for i in first.max(Self::N_MIN)..tokens.len() {
            let next = tokens[i];
            if next as usize >= self.n_vocab {
                continue;
            }
            for n in Self::N_MIN..=Self::N_MAX.min(i) {
                let entry = self.entries.entry(context_hash(&tokens[i - n..i])).or_insert((next, 0, 0));
                entry.2 = entry.2.saturating_add(1);
                if entry.0 == next {
                    entry.1 = entry.1.saturating_add(1);
                } else if entry.1 <= 1 {
                    (entry.0, entry.1) = (next, 1);
                } else {
                    entry.1 -= 1;
                }
            }
        }
        self.learnt += reply.len();
        if self.entries.len() > Self::MOST {
            // The contexts seen least go first, until a quarter of the room is free.
            let mut seen: Vec<u32> = self.entries.values().map(|e| e.2).collect();
            let keep = Self::MOST * 3 / 4;
            let (_, &mut threshold, _) = seen.select_nth_unstable_by(self.entries.len() - keep, |a, b| a.cmp(b));
            self.entries.retain(|_, e| e.2 > threshold);
        }
        if self.learnt >= Self::SAVE_EVERY {
            self.save();
        }
    }

    /// Up to `most` proposals after `tokens` ([`DraftTable::propose`]), from contexts seen at least twice.
    pub(crate) fn propose(&self, tokens: &[u32], most: usize, least_share: f64, least_product: f64) -> Vec<u32> {
        let find = |h: u64| self.entries.get(&h).copied();
        propose_from(&find, (Self::N_MIN, Self::N_MAX), tokens, (most, least_share, least_product), Self::LEAST_SEEN)
    }

    /// Writes the file in the background (after the last write has finished).
    pub(crate) fn save(&mut self) {
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        self.learnt = 0;
        let mut entries: Vec<(u64, u32, u32, u32)> = self.entries.iter().map(|(&h, &(n, c, t))| (h, n, c, t)).collect();
        let (path, n_vocab, fingerprint, model) =
            (self.path.clone(), self.n_vocab, self.fingerprint, self.model.clone());
        self.writer = Some(std::thread::spawn(move || {
            let table = DraftTable::pack(&mut entries, Self::N_MIN as u32, Self::N_MAX as u32);
            let bytes = pack_file(&table, n_vocab as u32, fingerprint, "learnt from use", &model);
            let written = path
                .parent()
                .map_or(Ok(()), crate::session::prompt_store::make_private_dir)
                .and_then(|()| crate::session::prompt_store::write_whole(&path, &bytes));
            match written {
                Ok(()) => log::debug!("learnt draft table: {} contexts written to {}", entries.len(), path.display()),
                Err(e) => log::warn!("the learnt draft table could not be written: {}: {e}", path.display()),
            }
        }));
    }
}

impl Drop for Learner {
    fn drop(&mut self) {
        if self.learnt > 0 {
            self.save();
        }
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
    }
}

/// A `.tdt` file's bytes: `table` (as [`DraftTable::pack`] gives it) for a vocabulary of `n_vocab` tokens with
/// fingerprint `fingerprint`, built from `corpus` for `model`.
#[must_use]
pub fn pack_file(table: &[u8], n_vocab: u32, fingerprint: u64, corpus: &str, model: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(28 + corpus.len() + model.len() + table.len());
    out.extend_from_slice(FILE_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&n_vocab.to_le_bytes());
    out.extend_from_slice(&fingerprint.to_le_bytes());
    for s in [corpus, model] {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out.extend_from_slice(table);
    out
}

/// The table of a `.tdt` file's bytes, if the file is for a vocabulary of `n_vocab` tokens with fingerprint
/// `fingerprint` and passes its checks; with what it was built from and the model it was built for.
#[must_use]
pub fn read_file(b: &[u8], n_vocab: usize, fingerprint: u64) -> Option<(DraftTable, String)> {
    if b.get(..4)? != FILE_MAGIC || u32_at(b, 4)? != 1 {
        return None;
    }
    if u32_at(b, 8)? as usize != n_vocab || u64_at(b, 12)? != fingerprint {
        return None;
    }
    let mut at = 20;
    let mut strings = Vec::with_capacity(2);
    for _ in 0..2 {
        let len = u32_at(b, at)? as usize;
        at += 4;
        strings.push(std::str::from_utf8(b.get(at..at.checked_add(len)?)?).ok()?.to_string());
        at += len;
    }
    let mut table = DraftTable::from_bytes(&b[at..], n_vocab)?;
    table.corpus = strings.remove(0);
    Some((table, strings.remove(0)))
}

/// The `.tdt` names tried beside a GGUF file named `name`, in order: `<stem>.tdt`, then [`DIRECTORY_FILE`].
#[must_use]
pub fn file_names(name: &str) -> [String; 2] {
    let mut stem = name;
    if stem.len() >= 5 && stem.is_char_boundary(stem.len() - 5) && stem[stem.len() - 5..].eq_ignore_ascii_case(".gguf")
    {
        stem = &stem[..stem.len() - 5];
    }
    // A split part's suffix, -NNNNN-of-MMMMM (any case): every part shares one table.
    let b = stem.as_bytes();
    if b.len() >= 15 {
        let tail = &b[b.len() - 15..];
        let digits = |r: std::ops::Range<usize>| tail[r].iter().all(u8::is_ascii_digit);
        if tail[0] == b'-' && digits(1..6) && tail[6..10].eq_ignore_ascii_case(b"-of-") && digits(10..15) {
            stem = &stem[..stem.len() - 15];
        }
    }
    [format!("{stem}.tdt"), DIRECTORY_FILE.to_string()]
}

/// Decodes standard base64 with `=` padding and no line breaks; `None` for anything else.
fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let b = text.as_bytes();
    if !b.len().is_multiple_of(4) {
        return None;
    }
    let value = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    for (i, quad) in b.as_chunks::<4>().0.iter().enumerate() {
        let last = i + 1 == b.len() / 4;
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return None;
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | value(c)?;
        }
        n <<= 6 * pad as u32;
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        // The bits the padding leaves over must be zero (a canonical encoding).
        if (pad == 1 && bytes[2] != 0) || (pad == 2 && bytes[1] != 0) {
            return None;
        }
        out.extend_from_slice(&bytes[..3 - pad]);
    }
    Some(out)
}

/// The table a GGUF file holds, if it has one for its own vocabulary (`n_vocab` tokens, fingerprint `fingerprint`):
/// the tensor where there is one, else the key.
#[must_use]
pub fn from_gguf(file: &crate::canonical::CanonicalFile, n_vocab: usize, fingerprint: u64) -> Option<DraftTable> {
    use crate::canonical::TypedValue;
    let meta = &file.metadata;
    let has_table = file.tensors.iter().any(|t| t.name == TENSOR) || meta.get(KEY_DATA).is_some();
    if !has_table {
        return None;
    }
    let refuse = |why: &str| {
        log::info!("the model file's draft table is not used: {why}");
        None
    };
    match meta.get(KEY_N_VOCAB) {
        Some(TypedValue::U32(n)) if *n as usize == n_vocab => {}
        _ => return refuse("it was built for another vocabulary, or does not say for which"),
    }
    if let Some(value) = meta.get(KEY_TOKENIZER)
        && !matches!(value, TypedValue::U64(f) if *f == fingerprint)
    {
        return refuse("it was built for another tokenizer");
    }
    let bytes = match file.tensors.iter().find(|t| t.name == TENSOR) {
        Some(t) if t.dtype == tensmath::DTypeId::Int8 && t.shape.len() == 1 => t.data.bytes().ok()?.to_vec(),
        Some(_) => return refuse("its tensor is not I8 of one dimension"),
        None => match meta.get(KEY_DATA) {
            Some(TypedValue::String(text)) => match base64_decode(text) {
                Some(bytes) => bytes,
                None => return refuse("its key is not base64"),
            },
            _ => return refuse("its key is not a string"),
        },
    };
    let Some(mut table) = DraftTable::from_bytes(&bytes, n_vocab) else {
        return refuse("it fails its checks");
    };
    table.source = "the model file".into();
    if let Some(TypedValue::String(corpus)) = meta.get(KEY_CORPUS) {
        table.corpus = corpus.clone();
    }
    Some(table)
}

/// The vocabulary size and fingerprint of a model (a GGUF file or a Hugging Face directory), as a `.tdt` file for it
/// gives them; `None` for a directory whose model class has a vocabulary writer of its own, not followed here (GLM,
/// HunYuan, Inkling, Nemotron-H, DeepSeek-V2).
///
/// # Errors
///
/// The file's or directory's, where it cannot be read.
pub fn model_fingerprint(model: &Path) -> crate::Result<Option<(usize, u64)>> {
    let tokens = model_tokens(model)?;
    Ok(tokens.map(|t| (t.len(), fingerprint(t.iter().map(|t| t.as_bytes())))))
}

/// The tokens a model's fingerprint is taken over ([`model_fingerprint`]), in id order.
///
/// # Errors
///
/// The file's or directory's, where it cannot be read.
pub fn model_tokens(model: &Path) -> crate::Result<Option<Vec<String>>> {
    let tokens = if model.is_dir() {
        let dir = crate::formats::hf_dir::HfDirectory::open(model)?;
        match dir.tokenizer_json.as_deref() {
            Some(json) => {
                let mut hf = crate::tokenizer::hf::HfTokenizer::from_file(json)?;
                crate::tokenizer::hf_sidecars::load(model)?.apply(&mut hf);
                let round_trip = |text: &str| -> Option<String> {
                    String::from_utf8(hf.decode(&hf.encode(text, false, true).ok()?, false, true)).ok()
                };
                directory_tokens(&dir, &round_trip)
            }
            None => gguf_tokens(&crate::model::hf_checkpoint::sentencepiece_keys(&dir)?),
        }
    } else {
        let file = crate::formats::read_file(model, &crate::formats::policy::ReadOptions::default())?;
        gguf_tokens(&file.metadata)
    };
    Ok(tokens)
}

/// `tokenizer.ggml.tokens` of GGUF metadata.
pub(crate) fn gguf_tokens(meta: &crate::canonical::Metadata) -> Option<Vec<String>> {
    match meta.get("tokenizer.ggml.tokens") {
        Some(crate::canonical::TypedValue::Array(crate::canonical::ArrayValue::String(t))) => Some(t.clone()),
        _ => None,
    }
}

/// The table for a model, if one is there: [`find`]'s choice, the vocabulary from `tokens` (called only where a
/// table could be found, since it reads the whole vocabulary). `file` is the GGUF file, for its own table.
pub(crate) fn for_model(
    named: Option<&Path>,
    model: &Path,
    file: Option<&crate::canonical::CanonicalFile>,
    tokens: &dyn Fn() -> Option<Vec<String>>,
) -> Option<DraftTable> {
    let has_own =
        file.is_some_and(|f| f.tensors.iter().any(|t| t.name == TENSOR) || f.metadata.get(KEY_DATA).is_some());
    let beside = if model.is_dir() {
        model.join(DIRECTORY_FILE).is_file()
    } else {
        let dir = model.parent().unwrap_or(Path::new("."));
        let name = model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        file_names(&name).iter().any(|n| dir.join(n).is_file())
    };
    if named.is_none() && !has_own && !beside {
        return None;
    }
    let Some(tokens) = tokens() else {
        log::info!("no draft table is used: its vocabulary cannot be compared for this model's kind of tokenizer");
        return None;
    };
    let print = fingerprint(tokens.iter().map(|t| t.as_bytes()));
    let own = file.and_then(|f| from_gguf(f, tokens.len(), print));
    find(named, own, model, tokens.len(), print)
}

/// The table a session uses: the first that exists and passes its checks of `named` (a file the caller names),
/// `own` (the model file's), and the `.tdt` files beside `model` (a GGUF file, or a directory).
#[must_use]
pub fn find(
    named: Option<&Path>,
    own: Option<DraftTable>,
    model: &Path,
    n_vocab: usize,
    fingerprint: u64,
) -> Option<DraftTable> {
    let read = |path: &Path| -> Option<DraftTable> {
        let bytes = std::fs::read(path).ok()?;
        match read_file(&bytes, n_vocab, fingerprint) {
            Some((mut table, _)) => {
                table.source = path.display().to_string();
                Some(table)
            }
            None => {
                log::info!(
                    "the draft table {} is not used: it is for another model, or fails its checks",
                    path.display()
                );
                None
            }
        }
    };
    if let Some(table) = named.and_then(read) {
        return Some(table);
    }
    if own.is_some() {
        return own;
    }
    let beside: Vec<PathBuf> = if model.is_dir() {
        vec![model.join(DIRECTORY_FILE)]
    } else {
        let dir = model.parent().unwrap_or(Path::new("."));
        let name = model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        file_names(&name).iter().map(|n| dir.join(n)).collect()
    };
    beside.iter().filter(|p| p.is_file()).find_map(|p| read(p))
}

/// The tokens a GGUF conversion of the Hugging Face directory `dir` would hold, in id order, for the fingerprint;
/// `None` for a model class whose vocabulary writer is not followed here (its directory then has no table of its
/// own; its GGUF files are not affected). `round_trip` is the directory's tokenizer encoding a text and decoding it
/// again, special tokens kept, which the converter applies to added tokens that are not normalized.
///
/// Followed: the BPE writer (most classes), the SentencePiece writer where the class takes `tokenizer.model`
/// (Llama's, Qwen's, Gemma 3's), the Llama 2 style `tokenizer.json` writer (and Gemma 4's, which uses it), and Phi-3's.
/// Not followed: the classes with writers of their own (GLM, HunYuan, Inkling, Nemotron-H, DeepSeek-V2).
// UPSTREAM llama.cpp a9d9b7e28652 conversion/base.py get_vocab_base, _set_vocab_gpt2, _set_vocab_sentencepiece
// UPSTREAM llama.cpp a9d9b7e28652 conversion/llama.py LlamaModel.set_vocab; gguf-py/gguf/vocab.py LlamaHfVocab
pub(crate) fn directory_tokens(
    dir: &crate::formats::hf_dir::HfDirectory,
    round_trip: &dyn Fn(&str) -> Option<String>,
) -> Option<Vec<String>> {
    let (config, converter, _) = crate::model::hf_checkpoint::config_dict(&dir.config, &dir.root).ok()?;
    let class = converter.class;
    let has_sentencepiece = dir.root.join("tokenizer.model").is_file();
    let tokenizer_json = || -> Option<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(dir.root.join("tokenizer.json")).ok()?).ok()
    };
    let sentencepiece = || gguf_tokens(&crate::model::hf_checkpoint::sentencepiece_keys(dir).ok()?);
    let bpe = || bpe_tokens(&tokenizer_json()?, &dir.root, &config, round_trip);
    match class {
        "LlamaModel" | "GraniteModel" | "SmolLM3Model" => {
            if dir.root.join("tekken.json").is_file() && !dir.root.join("tokenizer.json").is_file() {
                None
            } else if has_sentencepiece {
                sentencepiece()
            } else {
                let json = tokenizer_json()?;
                llama_hf_tokens(&json).or_else(|| bpe_tokens(&json, &dir.root, &config, round_trip))
            }
        }
        "Qwen2Model" | "Qwen2VLModel" | "Qwen3Model" | "Qwen3MoeModel" | "Qwen3VLTextModel" => {
            if converter.hf_arch == "InternS1ForConditionalGeneration" {
                None
            } else if has_sentencepiece {
                sentencepiece()
            } else {
                bpe()
            }
        }
        // Gemma 4: the Llama 2 style writer's tokens (its own types do not count here).
        // UPSTREAM llama.cpp a9d9b7e28652 conversion/gemma.py Gemma4Model.set_vocab
        "Gemma4Model" | "Gemma4UnifiedModel" => llama_hf_tokens(&tokenizer_json()?),
        // Gemma 3: the SentencePiece writer, else the BPE writer.
        // UPSTREAM llama.cpp a9d9b7e28652 conversion/gemma.py Gemma3Model.set_vocab
        "Gemma3Model" => {
            if has_sentencepiece {
                plain_sentencepiece(dir, &config)
            } else {
                bpe()
            }
        }
        "Phi3MiniModel" => phi3_tokens(dir, &config, &bpe),
        "BailingMoeV3Model"
        | "DeepseekV4Model"
        | "DeepseekV41Model"
        | "FlintModel"
        | "GptOssModel"
        | "K2HorizonModel"
        | "LFM2Model"
        | "LFM2MoeModel"
        | "LFM3Model"
        | "MellumModel"
        | "MuseGlimmerModel"
        | "Qwen3NextModel"
        | "Qwen3_5MoeTextModel"
        | "Qwen3_5TextModel"
        | "Spark2_5Model" => bpe(),
        _ => None,
    }
}

/// The SentencePiece writer's tokens for the directory, with the converter's config (`vocab_size` at the top).
fn plain_sentencepiece(
    dir: &crate::formats::hf_dir::HfDirectory,
    config: &serde_json::Map<String, serde_json::Value>,
) -> Option<Vec<String>> {
    let config = serde_json::Value::Object(config.clone());
    gguf_tokens(&crate::tokenizer::hf_vocab::sentencepiece_keys(&dir.root, &config, "Qwen2Model").ok()?)
}

/// Phi-3's writer: a GPT-2 tokenizer by the BPE writer; else the SentencePiece pieces and `added_tokens.json`, then each
/// added token of `tokenizer_config.json` and then of `tokenizer.json` written over its id as it is.
// UPSTREAM llama.cpp a9d9b7e28652 conversion/phi.py Phi3MiniModel.set_vocab
fn phi3_tokens(
    dir: &crate::formats::hf_dir::HfDirectory,
    config: &serde_json::Map<String, serde_json::Value>,
    bpe: &dyn Fn() -> Option<Vec<String>>,
) -> Option<Vec<String>> {
    let read = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(dir.root.join(name)).ok()?).ok()
    };
    let tc = read("tokenizer_config.json");
    if tc.as_ref().and_then(|t| t["tokenizer_class"].as_str()) == Some("GPT2Tokenizer") {
        return bpe();
    }
    let mut tokens = plain_sentencepiece(dir, config)?;
    let mut entries: Vec<(usize, String)> = Vec::new();
    if let Some(decoder) = tc.as_ref().and_then(|t| t["added_tokens_decoder"].as_object()) {
        entries.extend(decoder.iter().filter_map(|(k, a)| Some((k.parse().ok()?, a["content"].as_str()?.to_string()))));
    }
    if let Some(added) = read("tokenizer.json").and_then(|j| j["added_tokens"].as_array().cloned()) {
        entries.extend(
            added.iter().filter_map(|a| Some((a["id"].as_u64()? as usize, a["content"].as_str()?.to_string()))),
        );
    }
    for (id, content) in entries {
        *tokens.get_mut(id)? = content;
    }
    Some(tokens)
}

/// `does_token_look_special`.
// UPSTREAM llama.cpp a9d9b7e28652 conversion/base.py ModelBase.does_token_look_special
fn looks_special(token: &str) -> bool {
    matches!(token, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (token.starts_with("<|") && token.ends_with("|>"))
        || (token.starts_with("<\u{ff5c}") && token.ends_with("\u{ff5c}>"))
        || (token.starts_with("<unused") && token.ends_with('>'))
}

/// The BPE writer's tokens (`get_vocab_base`): the model's vocabulary and its added tokens, those transformers adds
/// from `tokenizer_config.json`, `[PADn]` for a missing id up to `vocab_size`; an added token that is not normalized
/// goes through the tokenizer and back, and one that neither is nor looks special has U+2581 made a space.
fn bpe_tokens(
    json: &serde_json::Value,
    root: &Path,
    config: &serde_json::Map<String, serde_json::Value>,
    round_trip: &dyn Fn(&str) -> Option<String>,
) -> Option<Vec<String>> {
    use std::collections::HashMap;
    #[derive(Clone)]
    struct Added {
        content: String,
        normalized: bool,
        special: bool,
    }
    let model_vocab = &json["model"]["vocab"];
    let mut vocab: HashMap<String, u64> = match model_vocab {
        serde_json::Value::Object(map) => map.iter().filter_map(|(t, i)| Some((t.clone(), i.as_u64()?))).collect(),
        serde_json::Value::Array(list) => {
            list.iter().enumerate().filter_map(|(i, e)| Some((e.get(0)?.as_str()?.to_string(), i as u64))).collect()
        }
        _ => return None,
    };
    let n_model = vocab.len() as u64;
    let mut added: HashMap<u64, Added> = HashMap::new();
    for a in json["added_tokens"].as_array()? {
        let (id, content) = (a["id"].as_u64()?, a["content"].as_str()?.to_string());
        let normalized = a["normalized"].as_bool().unwrap_or(true);
        let special = a["special"].as_bool().unwrap_or(false);
        vocab.insert(content.clone(), id);
        added.insert(id, Added { content, normalized, special });
    }
    // What transformers adds when it loads the tokenizer: tokenizer_config.json's added_tokens_decoder in id order,
    // then the named special tokens.
    let tc: serde_json::Value = std::fs::read(root.join("tokenizer_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(serde_json::Value::Null);
    let put = |vocab: &mut HashMap<String, u64>,
               added: &mut HashMap<u64, Added>,
               entry: &serde_json::Value,
               special: Option<bool>| {
        let Some(content) = entry["content"].as_str() else { return };
        let mut e = Added {
            content: content.to_string(),
            normalized: entry["normalized"].as_bool().unwrap_or(true),
            special: special.unwrap_or_else(|| entry["special"].as_bool().unwrap_or(false)),
        };
        let id = match vocab.get(content) {
            Some(&id) => id,
            None => {
                let id = n_model + added.len() as u64;
                vocab.insert(content.to_string(), id);
                id
            }
        };
        if let Some(old) = added.get(&id)
            && entry.get("normalized").is_none()
        {
            e.normalized = old.normalized;
        }
        added.insert(id, e);
    };
    if let Some(decoder) = tc["added_tokens_decoder"].as_object() {
        let mut entries: Vec<(u64, &serde_json::Value)> =
            decoder.iter().filter_map(|(k, v)| Some((k.parse().ok()?, v))).collect();
        entries.sort_by_key(|e| e.0);
        for (id, a) in entries {
            let same = added.get(&id).is_some_and(|old| {
                Some(old.content.as_str()) == a["content"].as_str()
                    && Some(old.normalized) == a["normalized"].as_bool()
                    && Some(old.special) == a["special"].as_bool()
            });
            if !same {
                put(&mut vocab, &mut added, a, None);
            }
        }
    }
    let mut named: Vec<serde_json::Value> =
        ["bos", "eos", "unk", "sep", "pad", "cls", "mask"].iter().map(|k| tc[format!("{k}_token")].clone()).collect();
    named.extend(tc["additional_special_tokens"].as_array().cloned().unwrap_or_default());
    for n in named {
        let text = match &n {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Object(_) => match n["content"].as_str() {
                Some(s) => s.to_string(),
                None => continue,
            },
            _ => continue,
        };
        if text.is_empty() {
            continue;
        }
        match vocab.get(&text).copied() {
            Some(id) if added.contains_key(&id) => added.get_mut(&id).expect("checked").special = true,
            _ => put(&mut vocab, &mut added, &serde_json::json!({"content": text, "normalized": false}), Some(true)),
        }
    }
    let size = config.get("vocab_size").and_then(serde_json::Value::as_u64).unwrap_or(vocab.len() as u64);
    if vocab.values().any(|&i| i >= size) {
        return None;
    }
    // Where two texts share an id, the added token's is the later in the converter's dictionary, so it wins.
    let mut by_id: HashMap<u64, &String> = vocab.iter().map(|(t, &i)| (i, t)).collect();
    for (i, a) in &added {
        if vocab.get(&a.content) == Some(i) {
            by_id.insert(*i, &a.content);
        }
    }
    let mut tokens = Vec::with_capacity(size as usize);
    for i in 0..size {
        let Some(&token) = by_id.get(&i) else {
            tokens.push(format!("[PAD{i}]"));
            continue;
        };
        let mut token = token.clone();
        if let Some(a) = added.get(&i).filter(|a| a.content == token) {
            if !a.normalized {
                token = round_trip(&token)?;
            }
            if !(a.special || looks_special(&token)) {
                token = token.replace('\u{2581}', " ");
            }
        }
        tokens.push(token);
    }
    Some(tokens)
}

/// The Llama 2 style writer's tokens (`LlamaHfVocab`), for a byte-fallback BPE `tokenizer.json` with a `Sequence`
/// decoder: the model's vocabulary in id order, then the added tokens beyond it in id order. `None` where the
/// converter would use the BPE writer instead.
fn llama_hf_tokens(json: &serde_json::Value) -> Option<Vec<String>> {
    let m = &json["model"];
    if m["type"].as_str() != Some("BPE")
        || !m["byte_fallback"].as_bool().unwrap_or(false)
        || json["decoder"]["type"].as_str() != Some("Sequence")
    {
        return None;
    }
    let base = m["vocab"].as_object()?;
    let mut vocab: std::collections::HashMap<String, u64> =
        base.iter().filter_map(|(t, i)| Some((t.clone(), i.as_u64()?))).collect();
    let mut beyond = Vec::new();
    for a in json["added_tokens"].as_array()? {
        let (id, content) = (a["id"].as_u64()?, a["content"].as_str()?.to_string());
        vocab.insert(content.clone(), id);
        if id >= base.len() as u64 {
            beyond.push((id, content));
        }
    }
    let mut by_id: std::collections::HashMap<u64, &String> = vocab.iter().map(|(t, &i)| (i, t)).collect();
    for a in json["added_tokens"].as_array()? {
        if let (Some(id), Some(content)) = (a["id"].as_u64(), a["content"].as_str())
            && let Some((text, _)) = vocab.get_key_value(content)
        {
            by_id.insert(id, text);
        }
    }
    let mut tokens: Vec<String> =
        (0..base.len() as u64).map(|i| by_id.get(&i).map(|t| (*t).clone())).collect::<Option<_>>()?;
    beyond.sort();
    tokens.extend(beyond.into_iter().map(|(_, t)| t));
    Some(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table of three short sequences, built as a writer would: for each context of 1 to 3 tokens, its most
    /// frequent next token.
    fn small_table() -> Vec<u8> {
        let sequences: [&[u32]; 3] = [&[5, 6, 7, 8, 5, 6, 7, 9], &[5, 6, 7, 8], &[1, 5, 6, 2]];
        let mut seen: std::collections::BTreeMap<Vec<u32>, std::collections::BTreeMap<u32, u32>> = Default::default();
        for s in sequences {
            for i in 1..s.len() {
                for n in 1..=3.min(i) {
                    *seen.entry(s[i - n..i].to_vec()).or_default().entry(s[i]).or_default() += 1;
                }
            }
        }
        let mut entries: Vec<(u64, u32, u32, u32)> = seen
            .iter()
            .map(|(context, next)| {
                let (&best, &count) = next.iter().max_by_key(|&(&t, &c)| (c, std::cmp::Reverse(t))).unwrap();
                (context_hash(context), best, count, next.values().sum())
            })
            .collect();
        DraftTable::pack(&mut entries, 1, 3)
    }

    /// The hash: oldest token first, from 0, the length mixed in; the same context of another length differs.
    #[test]
    fn the_hash_is_as_written() {
        let by_hand = (1u64.wrapping_mul(1_099_511_628_211).wrapping_add(2)) ^ 2u64.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        assert_eq!(context_hash(&[1, 2]), by_hand);
        assert_ne!(context_hash(&[2, 1]), context_hash(&[1, 2]));
        assert_ne!(context_hash(&[0, 1]), context_hash(&[1]));
    }

    /// Proposals follow the longest known context, stop where the table is unsure, and a table is read back as
    /// written, through a .tdt file and as a key's base64.
    #[test]
    fn a_table_proposes_and_comes_back() {
        let bytes = small_table();
        let table = DraftTable::from_bytes(&bytes, 10).unwrap();
        // After 5 6 7: 8 twice, 9 once (two thirds), then after 6 7 8: 5 once of once.
        assert_eq!(table.propose(&[5, 6, 7], 4, 0.5), [8, 5, 6, 7]);
        assert_eq!(table.propose(&[5, 6, 7], 4, 0.7), Vec::<u32>::new(), "8 came next two times of three");
        // After 5 6: 7 twice, 2 once.
        assert_eq!(table.propose(&[3, 5, 6], 1, 0.6), [7]);
        assert_eq!(table.propose(&[4], 3, 0.0), Vec::<u32>::new(), "an unknown context proposes nothing");
        // After 5 6 7: 8 at two thirds, then tokens seen every time: a least product above two thirds proposes
        // nothing, one below it the whole run.
        assert_eq!(table.propose_chained(&[5, 6, 7], 4, 0.5, 0.7), Vec::<u32>::new());
        assert_eq!(table.propose_chained(&[5, 6, 7], 4, 0.5, 0.6), [8, 5, 6, 7]);
        assert!(DraftTable::from_bytes(&bytes, 8).is_none(), "a token outside the vocabulary (8 is kept)");
        let vocab: [&[u8]; 3] = [b"a", b"bc", b""];
        let fp = fingerprint(vocab);
        let file = pack_file(&bytes, 10, fp, "replies", "a model");
        let (again, model) = read_file(&file, 10, fp).unwrap();
        assert_eq!((again.len(), again.corpus.as_str(), model.as_str()), (table.len(), "replies", "a model"));
        assert!(read_file(&file, 10, fp ^ 1).is_none(), "another tokenizer");
        assert!(read_file(&file, 11, fp).is_none(), "another vocabulary size");
        assert!(read_file(&file[..file.len() - 1], 10, fp).is_none(), "a table one byte short");
        assert!(read_file(&file[..22], 10, fp).is_none(), "a string past the end");
        // base64 of the table, as the key holds it, and some that is not.
        let text = "VERUMQ==";
        assert_eq!(base64_decode(text).unwrap(), b"TDT1");
        assert_eq!(base64_decode("YWJj").unwrap(), b"abc");
        assert!(
            base64_decode("VERUMQ").is_none() && base64_decode("VERUMR==").is_none() && base64_decode("V=RU").is_none()
        );
    }

    /// A table learnt from use proposes only what it has seen twice, keeps the majority's token, and is read back from
    /// its file by a later session (and not for another vocabulary).
    #[test]
    fn a_learnt_table_grows_and_comes_back() {
        let dir = std::env::temp_dir().join(format!("tenslib-learnt-{}", std::process::id()));
        let path = dir.join("model.tdt");
        let _ = std::fs::remove_dir_all(&dir);
        let reply = [10, 11, 12, 13, 14, 15];
        let mut learner = Learner::open(&path, 100, 7, "a model");
        learner.learn(&[1, 2], &reply);
        assert_eq!(learner.propose(&[1, 2, 10, 11], 3, 0.3, 0.0), Vec::<u32>::new(), "seen once");
        learner.learn(&[1, 2], &reply);
        assert_eq!(learner.propose(&[1, 2, 10, 11], 3, 0.3, 0.0), [12, 13, 14]);
        // Another token after 10 11 twice: the count of 12 falls to 0 and 20 takes its place, seen 4 times in all.
        learner.learn(&[1, 2], &[10, 11, 20]);
        learner.learn(&[1, 2], &[10, 11, 20]);
        assert_eq!(learner.propose(&[5, 10, 11], 1, 0.2, 0.0), [20]);
        assert_eq!(learner.propose(&[5, 10, 11], 1, 0.3, 0.0), Vec::<u32>::new(), "a count of 1 in 4");
        drop(learner);
        let again = Learner::open(&path, 100, 7, "a model");
        assert!(again.len() > 0 && again.propose(&[1, 2, 10, 11, 12], 2, 0.3, 0.0) == [13, 14]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        drop(again);
        assert_eq!(Learner::open(&path, 101, 7, "a model").len(), 0, "another vocabulary starts anew");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every part of a split set shares one table; any case.
    #[test]
    fn file_names_drop_the_extension_and_split_suffix() {
        assert_eq!(file_names("Model-Q4_K_M.gguf"), ["Model-Q4_K_M.tdt", DIRECTORY_FILE]);
        assert_eq!(file_names("Big-Q8_0-00002-OF-00003.GGUF")[0], "Big-Q8_0.tdt");
        assert_eq!(file_names("x-0001-of-00003.gguf")[0], "x-0001-of-00003.tdt");
    }
}
