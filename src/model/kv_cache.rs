//! # The KV cache
//!
//! Attention lets each new token look at every earlier token of the conversation. Recomputing the
//! earlier tokens' keys (K) and values (V) at every step would make generation quadratic, so they are
//! computed once and kept here, layer by layer. A chat session only ever feeds the model the tokens it
//! has not seen yet.
//!
//! ```text
//!   layer l:  K [tokens, n_head_kv, d]   V [tokens, n_head_kv, d]      (f16)
//!   shared:   positions [tokens]         each token's place in the sequence, which decides what it sees
//!             rotary positions [tokens]  the rotary position after each token (below)
//! ```
//!
//! A token's place in the sequence and its rotary position are the same number for text. They part where
//! a picture comes in: its embeddings each take a place in the sequence, and together only as many rotary
//! positions as the longer side of their grid ([`crate::vision`]; `Model::forward_embeddings`). The cache keeps
//! the rotary position the next token would get, after each token, so that it is still known after a cut.
//!
//! The width `n_head_kv * d` is per layer: gemma4's two kinds of block have heads of different sizes.
//! A layer that stores nothing has width 0: qwen35's linear attention (below), and gemma4's
//! shared-KV blocks, which read an earlier layer's K and V.
//!
//! K and V are stored as F16 by default ([`CacheType`] has the other types), so every result reads them rounded to
//! F16; a cache kept in F32 would give slightly different values.
//!
//! ## Recurrent state (qwen35, lfm2)
//!
//! A linear-attention block keeps no K and V. It keeps two F32 arrays instead, both zero before the
//! first token (in qwen35, qwen35moe and qwen3next alike; qwen3next's rows are of the joint projection with its key
//! heads repeated for the value heads: `Loader::qwen3next_linear`): the last
//! `ssm.conv_kernel - 1` rows of its joint projection, and one square matrix per value head. An lfm2
//! convolution block keeps only the first kind: the last `shortconv.l_cache - 1` rows of B * X, F32,
//! zero at the start (lfm2 and lfm2moe). Both depend on every earlier token, so unlike K and V they
//! cannot be cut back to an earlier length: [`KvCache::truncate`] then empties the whole cache, and the caller runs
//! the conversation again from the start.
//!
//! Instead, a caller can keep a [`Checkpoint`]: the recurrent states as they were after the first `n`
//! tokens, and go back to that point with [`KvCache::restore`]. [`crate::session::Session`] keeps one at
//! the end of each prompt's stable part, so that a re-rendered conversation runs only its new tokens.
//!
//! ## Sliding-window layers kept to their window (GPU memory)
//!
//! A sliding-window layer (gemma3's and gemma4's) never reads a token more than `n_swa - 1` positions back. In GPU
//! memory its keys and values are kept for the last tokens only (`WindowRows`): room for the window, one call of
//! new tokens and a margin to go back by, rather than the whole context (Gemma 4 12B at 8,192 tokens: 1.4 GiB of
//! cache became about 0.45). Its rows stay in order: row 0 holds the token at index `base`, and every so often the
//! rows still needed are moved to the front (`KvCache::make_window_room`), so that each token sees the same rows
//! in the same order as in a whole cache and the results are the same bits. Going back further than the rows kept
//! is as for a recurrent state: [`KvCache::truncate`] then empties the cache, and a [`Checkpoint`] keeps the rows a
//! later token needs.

// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-context.cpp llama_context_default_params: type_k and type_v F16.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-memory-recurrent.cpp llama_memory_recurrent::seq_rm: a recurrent
// state cannot be partly erased at its end.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-kv-cache-iswa.cpp llama_kv_cache_iswa::llama_kv_cache_iswa: the
// window layers' cache holds n_swa + n_ubatch cells, unless swa_full.

use half::f16;

/// How the cache stores K or V.
///
/// F16 is the default. In a quantised cache a row is blocks of 32 values along one token's heads,
/// stored by the type's quantiser, and the cache is rotated: a Hadamard transform of each head's chunks of K, Q and
/// V, undone on the attention's output. tenslib stores Q8_0 and Q4_0, in GPU memory only, in the fast mode (the
/// [`crate::session::SessionOptions::cache_types`]' refusals); the GPU attention reads them dequantised to F16.
/// Other types (F32, BF16, F8_E4M3, Q4_1, Q5_0, Q5_1, IQ4_NL) are not offered yet.
// UPSTREAM llama.cpp f6d944f6d5d3 common/arg.cpp kv_cache_types
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-kv-cache.cpp llama_kv_cache::llama_kv_cache: the rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheType {
    /// Half precision, 2 bytes a value: the default.
    #[default]
    F16,
    /// Blocks of 32 values in 34 bytes: an f16 scale and 32 int8 (8.5 bits a value).
    Q8_0,
    /// Blocks of 32 values in 18 bytes: an f16 scale and 32 nibbles (4.5 bits a value).
    Q4_0,
}

impl CacheType {
    /// Parses a type's name: `f16`, `q8_0`, `q4_0`, in any case.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Unsupported`] for another name.
    pub fn from_name(name: &str) -> crate::Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "f16" => Ok(CacheType::F16),
            "q8_0" => Ok(CacheType::Q8_0),
            "q4_0" => Ok(CacheType::Q4_0),
            other => Err(crate::Error::Unsupported {
                path: Default::default(),
                detail: format!("cache type {other:?}: f16, q8_0 and q4_0 are offered"),
            }),
        }
    }

    /// The type's name, as [`CacheType::from_name`] reads it.
    pub fn name(self) -> &'static str {
        match self {
            CacheType::F16 => "f16",
            CacheType::Q8_0 => "q8_0",
            CacheType::Q4_0 => "q4_0",
        }
    }

    /// Whether the type is a quantised one (blocks of 32 values).
    pub fn is_quantised(self) -> bool {
        self != CacheType::F16
    }

    /// Bytes of a row of `width` values (a multiple of 32 for a quantised type) in GPU memory: for a quantised type its
    /// blocks' f16 scales first, padded to a multiple of 16 bytes, then their codes (forward.cu `kv_row_bytes`), the
    /// blocks' bytes laid out so that eight values' codes are one aligned load.
    pub fn row_bytes(self, width: usize) -> usize {
        let scales = (width / 32 * 2).next_multiple_of(16);
        match self {
            CacheType::F16 => 2 * width,
            CacheType::Q8_0 => scales + width,
            CacheType::Q4_0 => scales + width / 2,
        }
    }

    /// The GPU kernels' code for the type (forward.cu: 1 Q8_0, 2 Q4_0; 0 F16).
    pub(crate) fn code(self) -> u32 {
        match self {
            CacheType::F16 => 0,
            CacheType::Q8_0 => 1,
            CacheType::Q4_0 => 2,
        }
    }

    /// The Hadamard rotation's chunk for heads of `d` values (0: none).
    ///
    /// Only a quantised cache is rotated, and only heads whose size is a multiple of 64. A key's chunk starts at 64
    /// and is doubled for as long as it still divides the head size; a value's chunk is always 64.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-kv-cache.cpp llama_kv_cache::llama_kv_cache: n_rot_k, n_rot_v
    pub fn rotation(self, d: usize, key: bool) -> usize {
        if !self.is_quantised() || !d.is_multiple_of(64) {
            return 0;
        }
        let mut n = 64;
        while key && d.is_multiple_of(2 * n) {
            n *= 2;
        }
        n
    }
}

/// The sizes of a linear-attention block's state, in f32 values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentSizes {
    /// The convolution's history: `(ssm.conv_kernel - 1) * conv width`.
    pub conv: usize,
    /// The state matrices: `n_v_heads * d_state * d_state`.
    pub matrices: usize,
}

/// One linear-attention block's state (see the module header).
#[derive(Debug, Clone)]
pub(crate) struct Recurrent {
    /// The last `conv_kernel - 1` rows of the joint projection, oldest first.
    pub(crate) conv: Vec<f32>,
    /// One `d_state` by `d_state` matrix per value head, indexed [head][key][value].
    pub(crate) matrices: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cache's first tokens saved and put back: the same keys, values and positions, and nothing after them; a
    /// cache with a recurrent state, or of other layers, is not saved or not taken.
    #[test]
    fn a_saved_prefix_comes_back_whole() {
        let mut cache = KvCache::new(vec![0, 2], 10);
        cache.push_positions(&[0, 1, 2]);
        cache.append(1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
        assert!(cache.can_save_prefix());
        let saved = cache.save_prefix(2).unwrap().unwrap();
        assert_eq!(saved.len(), 2);
        assert!(cache.save_prefix(4).unwrap().is_none(), "more than the cache holds");
        let mut other = KvCache::new(vec![0, 2], 10);
        other.push_positions(&[0, 1, 2, 3]);
        other.append(1, &[9.0; 8], &[9.0; 8]);
        assert!(other.load_prefix(&saved).unwrap());
        assert_eq!(other.len(), 2);
        let (k, v, positions) = other.layer(1);
        assert_eq!(k.iter().map(|h| h.to_f32()).collect::<Vec<_>>(), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(v.iter().map(|h| h.to_f32()).collect::<Vec<_>>(), [-1.0, -2.0, -3.0, -4.0]);
        assert_eq!(positions, [0, 1]);
        assert_eq!(other.rope_next(), 2);
        // Another model's layers: not taken, the cache unchanged.
        let mut different = KvCache::new(vec![2, 2], 10);
        assert!(!different.load_prefix(&saved).unwrap());
        assert!(different.is_empty());
        // A recurrent state is not saved.
        let sizes = RecurrentSizes { conv: 3, matrices: 4 };
        let mut recurrent = KvCache::new(vec![0, 2], 10).with_recurrent(&[true, false], sizes);
        recurrent.push_positions(&[0]);
        recurrent.append(1, &[1.0; 2], &[1.0; 2]);
        assert!(!recurrent.can_save_prefix());
        assert!(recurrent.save_prefix(1).unwrap().is_none());
    }

    #[test]
    fn a_checkpoint_brings_the_recurrent_state_back() {
        let sizes = RecurrentSizes { conv: 3, matrices: 4 };
        let mut cache = KvCache::new(vec![0, 2], 10).with_recurrent(&[true, false], sizes);
        cache.push_positions(&[0, 1]);
        cache.append(1, &[1.0; 4], &[1.0; 4]);
        cache.recurrent_mut(0).matrices[0] = 5.0;
        let checkpoint = cache.checkpoint().unwrap();
        cache.push_positions(&[2, 3]);
        cache.append(1, &[2.0; 4], &[2.0; 4]);
        cache.recurrent_mut(0).matrices[0] = 9.0;
        assert_eq!(cache.restore(&checkpoint).unwrap(), 2);
        assert_eq!((cache.len(), cache.recurrent_mut(0).matrices[0], cache.layer(1).0.len()), (2, 5.0, 4));
        // A checkpoint ahead of the cache cannot be gone back to.
        cache.clear();
        assert!(cache.restore(&checkpoint).is_err());
    }

    #[test]
    fn a_recurrent_cache_cannot_go_back_and_empties_itself() {
        let sizes = RecurrentSizes { conv: 3, matrices: 4 };
        let mut cache = KvCache::new(vec![0, 2], 10).with_recurrent(&[true, false], sizes);
        cache.push_positions(&[0, 1, 2]);
        cache.append(1, &[1.0; 6], &[1.0; 6]);
        cache.recurrent_mut(0).matrices[0] = 5.0;
        // Keeping everything, or more, is fine.
        assert_eq!(cache.truncate(3), 3);
        assert_eq!(cache.recurrent_mut(0).matrices[0], 5.0);
        // Going back is not: the cache starts again from nothing.
        assert_eq!(cache.truncate(2), 0);
        assert_eq!((cache.len(), cache.recurrent_mut(0).matrices[0]), (0, 0.0));
        // A cache without a recurrent state goes back as asked.
        let mut plain = KvCache::new(vec![2, 3], 10);
        plain.push_positions(&[0, 1, 2]);
        plain.append(0, &[1.0; 6], &[1.0; 6]);
        plain.append(1, &[1.0; 9], &[1.0; 9]);
        assert_eq!(plain.truncate(1), 1);
        // Each layer keeps its own width per token.
        assert_eq!((plain.layer(0).0.len(), plain.layer(1).1.len()), (2, 3));
    }

    /// qwen4exp's state beside a cache without recurrent states (an MTP head's) is cut back with it: the indexer's keys
    /// and the tokens.
    #[test]
    fn qwen4exp_state_goes_back_with_a_plain_cache() {
        let mut cache = KvCache::new(vec![2], 10).with_hyper(1);
        cache.push_positions(&[0, 1, 2]);
        cache.append(0, &[1.0; 6], &[1.0; 6]);
        cache.hyper_mut().indexer_keys[0] = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(cache.truncate(1), 1);
        assert_eq!(cache.hyper_mut().indexer_keys[0], [1.0, 2.0]);
    }

    /// PLE's history keeps `spare` rows beyond the `history_rows` a call reads, and goes back over them and no further.
    #[test]
    fn ple_history_goes_back_over_its_spare_rows() {
        let rows = |values: &[f32]| values.to_vec();
        let mut state = HyperState {
            indexer_keys: vec![Vec::new()],
            indexer_pooled: vec![Vec::new()],
            places: vec![[0; 4], [1, 1, 1, 0], [2, 2, 2, 0]],
            tokens: vec![7, 8, 9, 10],
            // Two rows read, two spare: the rows after tokens 1 to 4, one value each.
            history: rows(&[1.0, 2.0, 3.0, 4.0]),
            history_rows: 2,
            history_width: 1,
            spare: 2,
            back_to: None,
        };
        // Three back would need a row before the first kept: refused, nothing changed.
        assert!(!state.truncate(4, 1));
        assert_eq!((state.history.len(), state.tokens.len()), (4, 4));
        // Two back leaves the two rows that end at token 2.
        assert!(state.truncate(4, 2));
        assert_eq!((state.history.as_slice(), state.tokens.as_slice()), (&[1.0, 2.0][..], &[7, 8][..]));
    }

    /// A call with a checkpoint inside it keeps the rows after the checkpoint too, however long it is, and its state can
    /// then be cut back there; a call without one keeps what the next call reads and the spare rows.
    #[test]
    fn ple_history_reaches_a_checkpoint_inside_a_call() {
        let mut state = HyperState { history_rows: 2, history_width: 1, spare: 1, ..HyperState::empty(1, 1) };
        assert_eq!(state.rows_to_keep(9), 3);
        state.back_to = Some(4);
        assert_eq!(state.rows_to_keep(9), 7);
        // A checkpoint ahead of this part of the prompt, or fewer rows back than the spare ones, asks for no more.
        assert_eq!((state.rows_to_keep(3), state.rows_to_keep(5)), (3, 3));
        // The rows after tokens 3 to 9, and back to the checkpoint after token 4: the two rows that end there.
        state.tokens = (1..=9).collect();
        state.history = (3..=9).map(|t| t as f32).collect();
        assert!(state.truncate(9, 4));
        assert_eq!((state.history.as_slice(), state.tokens.as_slice()), (&[3.0, 4.0][..], &[1, 2, 3, 4][..]));
    }
}

/// What qwen4exp keeps beside keys and values: the indexer's raw keys of each QSA block, and
/// PLE's token history and convolution history. The keys and tokens are cut back with the cache; the convolution's
/// history as far as its spare rows reach ([`HyperState::truncate`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct HyperState {
    /// Per layer: the raw key of every cached token, rounded to F16 and widened, `indexer_d` values each (empty for a
    /// block without QSA).
    pub(crate) indexer_keys: Vec<Vec<f32>>,
    /// Per layer: the pooled key of every complete block of `indexer_keys`, `indexer_d` values each, made once (a
    /// block's keys do not change); `Model::qsa_keep` drops those of blocks past what the keys hold.
    pub(crate) indexer_pooled: Vec<Vec<f32>>,
    /// qwen4exp: the rotary position (t, h, w, e) of each cached token, for the pooled keys, which stand where their
    /// block's first token does ([`KvCache::push_places`]).
    pub(crate) places: Vec<[usize; 4]>,
    /// The tokens of the sequence, for PLE's n-gram hash (empty for a model without PLE).
    pub(crate) tokens: Vec<u32>,
    /// PLE's convolution input of the last tokens, `history_width` values each: the `history_rows` the next call reads
    /// and up to `spare` more before them; empty at the start of a sequence (where the rows read are zeros).
    pub(crate) history: Vec<f32>,
    /// The rows of `history` a call reads, `(kernel - 1) * ngram`, and the values of a row (set by PLE's block).
    pub(crate) history_rows: usize,
    pub(crate) history_width: usize,
    /// How many rows beyond those `history` keeps, so that the cache can go back that many tokens
    /// ([`KvCache::prepare_rewind`]).
    pub(crate) spare: usize,
    /// For the call in progress, the length a checkpoint is asked for inside it ([`KvCache::checkpoint_within`]):
    /// `history` then also keeps the rows after it, so that the state after the call can be cut back to it.
    pub(crate) back_to: Option<usize>,
}

impl HyperState {
    /// The state of an empty sequence of `layers` blocks, keeping `spare` rows for going back.
    fn empty(layers: usize, spare: usize) -> Self {
        HyperState {
            indexer_keys: vec![Vec::new(); layers],
            indexer_pooled: vec![Vec::new(); layers],
            spare,
            ..HyperState::default()
        }
    }

    /// How many rows of the convolution's input to keep after a call that leaves `len` tokens: those the next call reads,
    /// and those to go back by.
    pub(crate) fn rows_to_keep(&self, len: usize) -> usize {
        self.history_rows + self.spare.max(self.back_to.map_or(0, |at| len.saturating_sub(at)))
    }

    /// Whether [`HyperState::truncate`] can go back from `from` tokens to `to`: the convolution's history keeps the rows.
    fn reaches(&self, from: usize, to: usize) -> bool {
        self.history.is_empty()
            || to >= from
            || self.history.len() / self.history_width >= self.history_rows + (from - to)
    }

    /// Goes back from `from` tokens to the first `to`: the indexers' keys and the tokens cut, and the convolution's
    /// history without its last `from - to` rows. False, and nothing changed, where the history does not keep them.
    pub(crate) fn truncate(&mut self, from: usize, to: usize) -> bool {
        if to >= from {
            return true;
        }
        if !self.reaches(from, to) {
            return false;
        }
        if !self.history.is_empty() {
            let rows = self.history.len() / self.history_width;
            self.history.truncate((rows - (from - to)) * self.history_width);
        }
        for keys in self.indexer_keys.iter_mut().filter(|k| !k.is_empty()) {
            let per = keys.len() / from;
            keys.truncate(to * per);
        }
        self.tokens.truncate(to);
        self.places.truncate(to);
        true
    }
}

/// One deepseek4 block's state beside its window keys: for a compressed block, the compressor's per-position rows
/// and the compressed rows; the indexer's rows likewise in a block of ratio 4. Every row belongs to a position or to a
/// block of `ratio` positions, so the state is cut back with the keys.
///
/// The window keys and every compressed row (the attention's and the indexer's) are stored in the K cache's type (F16
/// by default), the compressor's per-position rows in float32.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-kv-cache-dsv4.cpp llama_dsv4_comp_state::llama_dsv4_comp_state
#[derive(Debug, Clone, Default)]
pub(crate) struct Ds4Layer {
    /// The compress ratio (0: a window-only block, which keeps nothing here).
    pub(crate) ratio: usize,
    /// Per position: the compressor's row and its scores, `width` values each.
    pub(crate) kv: Vec<f32>,
    /// See `kv`.
    pub(crate) score: Vec<f32>,
    /// `coff * d`: 2 d for ratio 4, d for 128.
    pub(crate) width: usize,
    /// Per completed block of `ratio` positions: its compressed row, `d` values.
    pub(crate) comp: Vec<f16>,
    /// `d`.
    pub(crate) d: usize,
    /// The indexer's compressor rows, scores (`2 d_idx` each) and compressed rows (`d_idx`), in a block of ratio 4.
    pub(crate) ikv: Vec<f32>,
    /// See `ikv`.
    pub(crate) iscore: Vec<f32>,
    /// See `ikv`.
    pub(crate) icomp: Vec<f16>,
    /// `d_idx`, or 0 without an indexer.
    pub(crate) d_idx: usize,
    /// deepseek41, block 0's: the sequence's tokens, for Engram's n-grams.
    pub(crate) tokens: Vec<u32>,
}

impl Ds4Layer {
    /// Keeps what the first `n` positions made.
    fn truncate(&mut self, n: usize) {
        self.kv.truncate(n * self.width);
        self.score.truncate(n * self.width);
        self.ikv.truncate(n * 2 * self.d_idx);
        self.iscore.truncate(n * 2 * self.d_idx);
        let blocks = n.checked_div(self.ratio).unwrap_or(0);
        self.comp.truncate(blocks * self.d);
        self.icomp.truncate(blocks * self.d_idx);
        self.tokens.truncate(n);
    }
}

impl Recurrent {
    /// The state before the first token: all zeros.
    fn zero(sizes: RecurrentSizes) -> Self {
        Recurrent { conv: vec![0.0; sizes.conv], matrices: vec![0.0; sizes.matrices] }
    }
}

/// The state of a cache after its first [`Checkpoint::len`] tokens, to go back to with
/// [`KvCache::restore`]. Keys and values need no copy (going back just forgets later ones); the
/// recurrent states do.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    len: usize,
    recurrent: Vec<Option<Recurrent>>,
    /// qwen4exp's extra state (a copy).
    hyper: Option<HyperState>,
    /// The GPU's states, copied (in GPU memory where it has room), when the cache is in GPU memory.
    #[cfg(gpu)]
    gpu: Option<std::sync::Arc<crate::kernels::gpu::SavedRecurrent>>,
    /// The window layers' rows a later token needs, where they are kept to their window.
    window: Option<std::sync::Arc<SavedWindow>>,
}

impl Checkpoint {
    /// How many tokens the cache held when the checkpoint was taken.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True for a checkpoint of an empty cache.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// The first tokens of a cache, copied to CPU memory ([`KvCache::save_prefix`]) to put back later
/// ([`KvCache::load_prefix`]): an entry of a prompt cache. Only a cache of keys and values is copied: one with a
/// recurrent state or a model's own state beside them is not ([`KvCache::can_save_prefix`]).
#[derive(Debug)]
pub struct SavedPrefix {
    widths: Vec<usize>,
    /// The types of the GPU's rows; F16 for a cache in CPU memory.
    types: (CacheType, CacheType),
    on_gpu: bool,
    /// Per layer: the keys' and the values' rows as stored, for the saved tokens.
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
    positions: Vec<usize>,
    rope_after: Vec<usize>,
}

impl SavedPrefix {
    /// The tokens saved.
    #[must_use]
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether no token is saved.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The bytes it takes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(Vec::len).sum::<usize>() + 16 * self.positions.len()
    }

    /// Writes it to `out`, as [`SavedPrefix::read`] reads it back: little-endian, the layers' widths and the types
    /// first, then the positions, then each layer's keys and values as stored.
    ///
    /// # Errors
    ///
    /// `out`'s.
    pub fn write(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        out.write_all(SAVED_MAGIC)?;
        put(out, self.widths.len() as u64)?;
        for &w in &self.widths {
            put(out, w as u64)?;
        }
        put(out, u64::from(self.types.0.code()))?;
        put(out, u64::from(self.types.1.code()))?;
        put(out, u64::from(self.on_gpu))?;
        put(out, self.positions.len() as u64)?;
        for &p in self.positions.iter().chain(&self.rope_after) {
            put(out, p as u64)?;
        }
        for bytes in self.k.iter().zip(&self.v).flat_map(|(k, v)| [k, v]) {
            put(out, bytes.len() as u64)?;
            out.write_all(bytes)?;
        }
        Ok(())
    }

    /// What [`SavedPrefix::write`] wrote, read back from `input`.
    ///
    /// # Errors
    ///
    /// `input`'s, and [`std::io::ErrorKind::InvalidData`] for bytes it did not write.
    pub fn read(input: &mut impl std::io::Read) -> std::io::Result<SavedPrefix> {
        let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, what.to_string());
        let mut magic = [0u8; 8];
        input.read_exact(&mut magic)?;
        if &magic != SAVED_MAGIC {
            return Err(bad("not a saved prefix"));
        }
        let layers = take(input)? as usize;
        if layers > 4096 {
            return Err(bad("too many layers"));
        }
        let widths = (0..layers).map(|_| take(input).map(|w| w as usize)).collect::<std::io::Result<Vec<_>>>()?;
        let of_code = |code: u64| match code {
            0 => Ok(CacheType::F16),
            1 => Ok(CacheType::Q8_0),
            2 => Ok(CacheType::Q4_0),
            _ => Err(bad("cache type")),
        };
        let types = (of_code(take(input)?)?, of_code(take(input)?)?);
        let on_gpu = take(input)? != 0;
        let n = take(input)? as usize;
        if n > 1 << 24 {
            return Err(bad("too many tokens"));
        }
        let mut positions = (0..2 * n).map(|_| take(input).map(|p| p as usize)).collect::<std::io::Result<Vec<_>>>()?;
        let rope_after = positions.split_off(n);
        let (mut k, mut v) = (Vec::with_capacity(layers), Vec::with_capacity(layers));
        for _ in 0..layers {
            for side in [&mut k, &mut v] {
                let len = take(input)? as usize;
                if len > 1 << 34 {
                    return Err(bad("layer too large"));
                }
                let mut bytes = vec![0u8; len];
                input.read_exact(&mut bytes)?;
                side.push(bytes);
            }
        }
        Ok(SavedPrefix { widths, types, on_gpu, k, v, positions, rope_after })
    }
}

/// Writes `value` as 8 little-endian bytes.
fn put(out: &mut impl std::io::Write, value: u64) -> std::io::Result<()> {
    out.write_all(&value.to_le_bytes())
}

/// Reads 8 little-endian bytes as a number.
fn take(input: &mut impl std::io::Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    input.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

/// The first bytes of what [`SavedPrefix::write`] writes: the format's name and its version.
const SAVED_MAGIC: &[u8; 8] = b"TLKVPF01";

/// The tokens a window layer keeps beyond its window and one call: how far a draft's check or a re-rendered
/// conversation can go back without a checkpoint (`KvCache::make_window_room`).
pub(crate) const WINDOW_MARGIN: usize = 256;

/// Sliding-window layers whose keys and values are kept for their last tokens only (the module header).
#[derive(Debug, Clone)]
#[cfg_attr(not(gpu), allow(dead_code))]
pub(crate) struct WindowRows {
    /// Per layer: whether its rows are kept this way (a window layer that stores K and V).
    pub(crate) layers: Vec<bool>,
    /// The window: a token sees the cached tokens less than `n_swa` positions back.
    pub(crate) n_swa: usize,
    /// The rows each such layer has room for.
    pub(crate) rows: usize,
    /// The index of the token in row 0.
    pub(crate) base: usize,
    /// A checkpoint asked for inside the next call, after this many tokens ([`KvCache::checkpoint_within`]).
    within: Option<usize>,
}

impl WindowRows {
    /// The rows a window layer needs room for: the window, a call of `call` tokens and [`WINDOW_MARGIN`].
    pub(crate) fn rows_for(n_swa: usize, call: usize) -> usize {
        n_swa + call + WINDOW_MARGIN
    }
}

/// The rows of the window layers a checkpoint keeps: from token `from` to the checkpoint's length, per layer (keys,
/// values; empty for the other layers).
#[derive(Debug, Clone)]
#[cfg_attr(not(gpu), allow(dead_code))]
struct SavedWindow {
    from: usize,
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
}

/// The cached keys and values of one sequence.
#[derive(Debug, Clone)]
pub struct KvCache {
    /// Values per token, for each layer: `n_head_kv * d`, or 0 for a layer that stores nothing.
    widths: Vec<usize>,
    /// Per layer: keys, `width` values per token.
    k: Vec<Vec<f16>>,
    /// Per layer: values, `width` values per token.
    v: Vec<Vec<f16>>,
    /// The position of each cached token.
    positions: Vec<usize>,
    /// After each cached token, the rotary position the next text token gets (the module header).
    rope_after: Vec<usize>,
    /// The most tokens the cache will hold.
    capacity: usize,
    /// The keys and values in GPU memory instead of `k` and `v`, for the GPU forward pass
    /// (`model::gpu`). Shared, not copied, by a clone of the cache.
    #[cfg(gpu)]
    gpu: Option<std::sync::Arc<std::sync::Mutex<crate::kernels::gpu::GpuKv>>>,
    /// Per layer: the state of a linear-attention block, `None` for an attention block.
    recurrent: Vec<Option<Recurrent>>,
    /// The sizes the states start from, to reset them.
    recurrent_sizes: Option<RecurrentSizes>,
    /// qwen4exp's indexer keys and PLE state; `None` for every other model.
    hyper: Option<HyperState>,
    /// deepseek4's compressor and compressed rows, per block; empty for every other model.
    ds4: Vec<Ds4Layer>,
    /// The target features a drafter asked for, of the calls since they were last taken; `None` where none is asked.
    /// Behind a lock, as the GPU's keys and values are: the GPU pass holds the cache by shared reference.
    features: Option<std::sync::Arc<std::sync::Mutex<FeatureTaps>>>,
    /// The window layers kept to their last tokens (GPU memory only); `None` where every layer keeps every token.
    window: Option<WindowRows>,
}

/// The features, whatever a panic left of the lock.
fn lock(f: &std::sync::Mutex<FeatureTaps>) -> std::sync::MutexGuard<'_, FeatureTaps> {
    f.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The target features a DFlash-family drafter reads, kept by the forward passes that can give them (inkling2_loop's).
///
/// The drafter names target layers; for every decoded position the input of each of those layers is kept, and the
/// inputs are joined in the drafter's order. A drafter may also name the target's layer count (48 for inkling2_loop,
/// its 48 cache slots), which means the target's final normed output.
// UPSTREAM llama.cpp f6d944f6d5d3 src/llama-context.cpp llama_set_embeddings_layer_inp
#[derive(Debug, Clone)]
pub(crate) struct FeatureTaps {
    /// The layer visits whose input is kept (inkling2_loop: in the order the pass visits its layers), in the
    /// drafter's order.
    pub(crate) visits: Vec<usize>,
    /// Whether the final norm's output of every row follows them, as the last feature.
    pub(crate) last: bool,
    /// Per row of the calls since the last [`KvCache::take_features`]: each feature's `n_embd` values in turn.
    rows: Vec<f32>,
    /// The position of each of those rows (a position computed again after the cache went back is there again).
    positions: Vec<usize>,
}

impl KvCache {
    /// Whether [`KvCache::save_prefix`] can copy this cache: keys and values only, with no recurrent state, no
    /// model's own state beside them (qwen4exp's, deepseek4's) and no drafter's features asked for.
    #[must_use]
    pub fn can_save_prefix(&self) -> bool {
        self.recurrent_sizes.is_none()
            && self.recurrent.iter().all(Option::is_none)
            && self.hyper.is_none()
            && self.ds4.is_empty()
            && self.features.is_none()
            && self.window.as_ref().is_none_or(|w| w.base == 0)
    }

    /// The first `n` tokens' keys and values copied to CPU memory (from GPU memory where they are there), with their
    /// positions. `None` where [`KvCache::can_save_prefix`] is false or the cache holds fewer than `n` tokens.
    ///
    /// # Errors
    ///
    /// The GPU's errors copying.
    pub fn save_prefix(&self, n: usize) -> crate::error::Result<Option<SavedPrefix>> {
        if !self.can_save_prefix() || n == 0 || n > self.len() {
            return Ok(None);
        }
        let (mut k, mut v) = (Vec::new(), Vec::new());
        #[cfg(gpu)]
        if let Some(kv) = self.gpu_kv() {
            for (layer, &width) in self.widths.iter().enumerate() {
                k.push(kv.download_rows(layer, true, 0, if width > 0 { n } else { 0 }, kv.types.0.row_bytes(width))?);
                v.push(kv.download_rows(
                    layer,
                    false,
                    0,
                    if width > 0 { n } else { 0 },
                    kv.types.1.row_bytes(width),
                )?);
            }
            return Ok(Some(SavedPrefix {
                widths: self.widths.clone(),
                types: kv.types,
                on_gpu: true,
                k,
                v,
                positions: self.positions[..n].to_vec(),
                rope_after: self.rope_after[..n].to_vec(),
            }));
        }
        let bytes = |values: &[f16]| values.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
        for ((layer_k, layer_v), &width) in self.k.iter().zip(&self.v).zip(&self.widths) {
            k.push(bytes(&layer_k[..n * width]));
            v.push(bytes(&layer_v[..n * width]));
        }
        Ok(Some(SavedPrefix {
            widths: self.widths.clone(),
            types: Default::default(),
            on_gpu: false,
            k,
            v,
            positions: self.positions[..n].to_vec(),
            rope_after: self.rope_after[..n].to_vec(),
        }))
    }

    /// Puts back what [`KvCache::save_prefix`] saved of a cache of the same model, kept as this one is (the same
    /// layers, device and types): the cache then holds those tokens and nothing after them. False, and the cache
    /// unchanged, where it does not fit this cache.
    ///
    /// # Errors
    ///
    /// The GPU's errors copying; the cache is then empty.
    pub fn load_prefix(&mut self, saved: &SavedPrefix) -> crate::error::Result<bool> {
        let fits = self.can_save_prefix()
            && saved.widths == self.widths
            && saved.on_gpu == self.is_on_gpu()
            && saved.len() <= self.capacity
            && self.window.as_ref().is_none_or(|w| saved.len() <= w.rows);
        if !fits {
            return Ok(false);
        }
        #[cfg(gpu)]
        if saved.on_gpu {
            let types_match = self.gpu_kv().is_some_and(|kv| kv.types == saved.types);
            if !types_match {
                return Ok(false);
            }
            self.truncate(0);
            if let Some(mut kv) = self.gpu_kv() {
                for (layer, (k, v)) in saved.k.iter().zip(&saved.v).enumerate() {
                    kv.upload_rows(layer, true, 0, k)?;
                    kv.upload_rows(layer, false, 0, v)?;
                }
            }
            self.positions = saved.positions.clone();
            self.rope_after = saved.rope_after.clone();
            return Ok(true);
        }
        if saved.on_gpu {
            return Ok(false);
        }
        let values =
            |bytes: &[u8]| bytes.as_chunks::<2>().0.iter().map(|b| f16::from_le_bytes(*b)).collect::<Vec<f16>>();
        for (layer, (k, v)) in saved.k.iter().zip(&saved.v).enumerate() {
            self.k[layer] = values(k);
            self.v[layer] = values(v);
        }
        self.positions = saved.positions.clone();
        self.rope_after = saved.rope_after.clone();
        Ok(true)
    }

    /// Asks the forward passes to keep, for every row they compute, the stream as it enters each of `layers` (a
    /// layer visit; `n_layer` itself for the final norm's output, which must be last): what [`KvCache::take_features`]
    /// returns. A pass that cannot give them leaves it empty.
    pub fn keep_features(&mut self, layers: &[usize], n_layer: usize) {
        let last = layers.last() == Some(&n_layer);
        let visits = layers[..layers.len() - usize::from(last)].to_vec();
        self.features = Some(std::sync::Arc::new(std::sync::Mutex::new(FeatureTaps {
            visits,
            last,
            rows: Vec::new(),
            positions: Vec::new(),
        })));
    }

    /// The features asked for ([`KvCache::keep_features`]) of every row computed since they were last taken: the
    /// rows' positions, in the order they were computed, and per row each feature's `n_embd` values in the order
    /// asked for. Empty where none are kept.
    pub fn take_features(&mut self) -> (Vec<usize>, Vec<f32>) {
        self.features
            .as_ref()
            .map(|f| {
                let mut f = lock(f);
                (std::mem::take(&mut f.positions), std::mem::take(&mut f.rows))
            })
            .unwrap_or_default()
    }

    /// What a pass keeps: the visits whose input is asked for, and whether the final norm's output is.
    pub(crate) fn feature_taps(&self) -> Option<(Vec<usize>, bool)> {
        self.features.as_ref().map(|f| {
            let f = lock(f);
            (f.visits.clone(), f.last)
        })
    }

    /// One call's features: `taps[i]` holds feature i of the call's rows, at `positions`, `embd` values a row.
    pub(crate) fn push_features(&self, taps: &[Vec<f32>], positions: &[usize], embd: usize) {
        let Some(f) = self.features.as_ref() else { return };
        let mut f = lock(f);
        f.positions.extend_from_slice(positions);
        for row in 0..positions.len() {
            for tap in taps {
                f.rows.extend_from_slice(&tap[row * embd..(row + 1) * embd]);
            }
        }
    }

    /// An empty cache for layers of `widths` values per token each, holding at most `capacity`
    /// tokens.
    pub fn new(widths: Vec<usize>, capacity: usize) -> Self {
        let n_layer = widths.len();
        KvCache {
            widths,
            k: vec![Vec::new(); n_layer],
            v: vec![Vec::new(); n_layer],
            positions: Vec::new(),
            rope_after: Vec::new(),
            capacity,
            #[cfg(gpu)]
            gpu: None,
            recurrent: Vec::new(),
            recurrent_sizes: None,
            hyper: None,
            ds4: Vec::new(),
            features: None,
            window: None,
        }
    }

    /// The same cache, with deepseek4's state for each block (`Model::ds4_cache_layers`).
    pub(crate) fn with_ds4(mut self, layers: Vec<Ds4Layer>) -> Self {
        self.ds4 = layers;
        self
    }

    /// deepseek4's state of block `layer`, to read.
    pub(crate) fn ds4(&self, layer: usize) -> &Ds4Layer {
        &self.ds4[layer]
    }

    /// deepseek4's state of block `layer`.
    pub(crate) fn ds4_mut(&mut self, layer: usize) -> &mut Ds4Layer {
        &mut self.ds4[layer]
    }

    /// The same cache, with the extra state of qwen4exp: an indexer key list for each of `layers`.
    pub(crate) fn with_hyper(mut self, layers: usize) -> Self {
        self.hyper = Some(HyperState::empty(layers, 0));
        self
    }

    /// qwen4exp's extra state, taken out (to be lent to the GPU pass, which reaches the rest of the cache through a shared
    /// reference) until [`KvCache::put_hyper`].
    #[cfg(gpu)]
    pub(crate) fn take_hyper(&mut self) -> Option<HyperState> {
        self.hyper.take()
    }

    /// Gives back what [`KvCache::take_hyper`] took.
    #[cfg(gpu)]
    pub(crate) fn put_hyper(&mut self, state: Option<HyperState>) {
        self.hyper = state;
    }

    /// qwen4exp's extra state.
    ///
    /// # Panics
    ///
    /// For a cache made without it, which the model's own layout rules out.
    pub(crate) fn hyper_mut(&mut self) -> &mut HyperState {
        self.hyper.as_mut().expect("a qwen4exp cache has its extra state")
    }

    /// The same cache, with a zero state of `sizes` for each layer marked in `layers` (qwen35's
    /// linear-attention blocks).
    pub fn with_recurrent(mut self, layers: &[bool], sizes: RecurrentSizes) -> Self {
        self.recurrent_sizes = Some(sizes);
        self.recurrent = layers.iter().map(|&r| r.then(|| Recurrent::zero(sizes))).collect();
        self
    }

    /// Empties the cache, recurrent states included (to zero), whatever its length.
    pub fn clear(&mut self) {
        self.reset_recurrent();
        if let Some(w) = &mut self.window {
            w.base = 0;
        }
        self.positions.clear();
        self.rope_after.clear();
        for layer in self.k.iter_mut().chain(self.v.iter_mut()) {
            layer.clear();
        }
    }

    /// Sets every recurrent state back to zero; in GPU memory, before the next call reads it.
    fn reset_recurrent(&mut self) {
        self.ds4.iter_mut().for_each(|l| l.truncate(0));
        if let Some(state) = &mut self.hyper {
            *state = HyperState::empty(state.indexer_keys.len(), state.spare);
        }
        if let Some(sizes) = self.recurrent_sizes {
            for state in self.recurrent.iter_mut().flatten() {
                *state = Recurrent::zero(sizes);
            }
        }
        #[cfg(gpu)]
        if let Some(mut kv) = self.gpu_kv() {
            kv.stale = true;
        }
    }

    /// Whether some layer keeps a recurrent state, which [`KvCache::truncate`] cannot cut back.
    pub fn has_recurrent_state(&self) -> bool {
        self.recurrent_sizes.is_some()
    }

    /// The state of linear-attention layer `layer`.
    ///
    /// # Panics
    ///
    /// If the layer has none, which the model's own layout rules out.
    pub(crate) fn recurrent_mut(&mut self, layer: usize) -> &mut Recurrent {
        self.recurrent[layer].as_mut().expect("a linear-attention layer has a recurrent state")
    }

    /// An empty cache whose keys and values live in GPU memory, in `kv`.
    #[cfg(gpu)]
    pub(crate) fn on_gpu(widths: Vec<usize>, capacity: usize, kv: crate::kernels::gpu::GpuKv) -> Self {
        KvCache { gpu: Some(std::sync::Arc::new(std::sync::Mutex::new(kv))), ..KvCache::new(widths, capacity) }
    }

    /// Whether the keys and values are in GPU memory.
    pub fn is_on_gpu(&self) -> bool {
        #[cfg(gpu)]
        return self.gpu.is_some();
        #[cfg(not(gpu))]
        false
    }

    /// The GPU copy of the keys and values, locked for the forward pass.
    #[cfg(gpu)]
    pub(crate) fn gpu_kv(&self) -> Option<std::sync::MutexGuard<'_, crate::kernels::gpu::GpuKv>> {
        self.gpu.as_ref().map(|kv| kv.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
    }

    /// The position of every cached token, in order.
    #[cfg(gpu)]
    pub(crate) fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// The number of cached tokens.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// True if nothing is cached.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The most tokens the cache holds.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Keeps only the first `n` tokens (to reuse a shared prefix of a re-rendered conversation), and
    /// returns how many it kept: `n`, or the current length when that is smaller. A cache with a
    /// recurrent state cannot go back to an earlier token (see the module header): asked for fewer
    /// tokens than it has, it empties itself and returns 0, and the caller runs the tokens again; so does a cache
    /// whose window layers no longer hold the rows the next token would need (`WindowRows`).
    pub fn truncate(&mut self, n: usize) -> usize {
        if n >= self.len() {
            return self.len();
        }
        // qwen4exp's state beside a cache without recurrent states (its MTP head's) is cut back with it.
        let len = self.len();
        let reaches = self.reaches(n);
        let kept = self.hyper.as_mut().is_none_or(|h| h.truncate(len, n));
        let n = if self.recurrent_sizes.is_some() || !kept || !reaches {
            self.reset_recurrent();
            0
        } else {
            n
        };
        if n == 0
            && let Some(w) = &mut self.window
        {
            w.base = 0;
        }
        self.positions.truncate(n);
        self.rope_after.truncate(n);
        for ((k, v), &width) in self.k.iter_mut().zip(&mut self.v).zip(&self.widths) {
            k.truncate(n * width);
            v.truncate(n * width);
        }
        self.ds4.iter_mut().for_each(|l| l.truncate(n));
        n
    }

    /// Makes the cache ready to go back, after up to `tokens` tokens from a point ([`KvCache::open_rewind`]), to
    /// any of them ([`KvCache::rewind`]): for a cache with a recurrent state in GPU memory, room for its states
    /// after each of them (the GPU's `StateWindow`, allocated once). True where it can (always for a cache without
    /// a recurrent state, which [`KvCache::truncate`] cuts back); false for a recurrent state in CPU memory, or
    /// without room on the GPU.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU driver fails.
    pub fn prepare_rewind(&mut self, tokens: usize) -> crate::error::Result<bool> {
        if self.recurrent_sizes.is_none() {
            return Ok(true);
        }
        // qwen4exp's state on the CPU (PLE's tokens and history, QSA's keys): the convolution's history keeps as many
        // rows more, so that it goes back with the recurrent states.
        if let Some(state) = &mut self.hyper {
            state.spare = tokens + 1;
        }
        #[cfg(gpu)]
        if let Some(mut kv) = self.gpu_kv() {
            return kv.prepare_window(tokens + 1);
        }
        let _ = tokens;
        Ok(false)
    }

    /// Marks the point [`KvCache::rewind`] can go back to, and from which the states after each token are kept
    /// (as many as [`KvCache::prepare_rewind`] made room for). Nothing to do without a recurrent state.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU driver fails.
    pub fn open_rewind(&mut self) -> crate::error::Result<()> {
        let len = self.len();
        #[cfg(gpu)]
        if self.recurrent_sizes.is_some()
            && let Some(mut kv) = self.gpu_kv()
        {
            kv.open_window(len)?;
        }
        let _ = len;
        Ok(())
    }

    /// Keeps only the first `to` tokens, recurrent states included: for a recurrent state, the one kept after
    /// token `to` since [`KvCache::open_rewind`] (copied back, exact); without one, as [`KvCache::truncate`].
    /// False, and nothing changed, where the states after `to` tokens were not kept (before the point, too many
    /// tokens after it, or a call between that was not kept).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU driver fails.
    pub fn rewind(&mut self, to: usize) -> crate::error::Result<bool> {
        if to >= self.len() {
            return Ok(to == self.len());
        }
        if self.recurrent_sizes.is_none() {
            return Ok(self.reaches(to) && self.truncate(to) == to);
        }
        let len = self.len();
        if self.hyper.as_ref().is_some_and(|h| !h.reaches(len, to)) {
            return Ok(false);
        }
        #[cfg(gpu)]
        let rewound = match self.gpu_kv() {
            Some(mut kv) => kv.rewind(to)?,
            None => false,
        };
        #[cfg(not(gpu))]
        let rewound = false;
        if rewound {
            if let Some(state) = &mut self.hyper {
                state.truncate(len, to);
            }
            self.positions.truncate(to);
            self.rope_after.truncate(to);
            for ((k, v), &width) in self.k.iter_mut().zip(&mut self.v).zip(&self.widths) {
                k.truncate(to * width);
                v.truncate(to * width);
            }
        }
        Ok(rewound)
    }

    /// Asks for a checkpoint after the first `at` tokens of the cache, inside the next call (which must take the
    /// cache past `at`): its recurrent steps then run in two parts with the states copied between, so that a
    /// prompt with a checkpoint inside it is one call rather than two (`Session`). True where the cache can (a
    /// recurrent state in GPU memory, or window layers kept to their window, whose rows after the call still reach
    /// back to `at`'s window); [`KvCache::take_checkpoint_within`] gives the checkpoint after the call.
    pub fn checkpoint_within(&mut self, at: usize) -> bool {
        if self.recurrent_sizes.is_none() {
            if let Some(w) = &mut self.window {
                w.within = Some(at);
                return true;
            }
            return false;
        }
        #[cfg(gpu)]
        if let Some(mut kv) = self.gpu_kv() {
            kv.within = Some(at);
            return true;
        }
        let _ = at;
        false
    }

    /// Forgets a checkpoint asked for ([`KvCache::checkpoint_within`]) in a call that did not run to its end.
    #[cfg(feature = "cuda")]
    pub(crate) fn forget_checkpoint_within(&mut self) {
        if let Some(w) = &mut self.window {
            w.within = None;
        }
        if let Some(mut kv) = self.gpu_kv() {
            kv.within = None;
            kv.made = None;
        }
    }

    /// The checkpoint [`KvCache::checkpoint_within`] asked for, once the call that passed it has run; None where
    /// none was made (no call passed it, or there was no GPU memory for the copies).
    pub fn take_checkpoint_within(&mut self) -> Option<Checkpoint> {
        if let Some(at) = self.window.as_mut().and_then(|w| w.within.take()) {
            if at == 0 || at > self.len() {
                return None;
            }
            // The call kept every row from its first token's window on, and `at`'s window starts no earlier.
            return match self.save_window(at) {
                Ok(window) => Some(Checkpoint {
                    len: at,
                    recurrent: self.recurrent.clone(),
                    hyper: self.hyper.clone(),
                    #[cfg(gpu)]
                    gpu: None,
                    window: window.map(std::sync::Arc::new),
                }),
                Err(error) => {
                    log::debug!("no checkpoint inside the call: {error}");
                    None
                }
            };
        }
        #[cfg(gpu)]
        {
            let made = self.gpu_kv().and_then(|mut kv| {
                kv.within = None;
                kv.made.take()
            });
            if let Some((len, saved)) = made {
                // qwen4exp's state on the CPU, as it was after the first `len` tokens.
                let mut hyper = self.hyper.clone();
                if let Some(state) = &mut hyper {
                    if !state.truncate(self.len(), len) {
                        return None;
                    }
                    state.back_to = None;
                }
                return Some(Checkpoint {
                    len,
                    recurrent: self.recurrent.clone(),
                    hyper,
                    gpu: Some(std::sync::Arc::new(saved)),
                    window: None,
                });
            }
        }
        None
    }

    /// The cache's state now, to come back to with [`KvCache::restore`].
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU driver fails while copying the states out.
    pub fn checkpoint(&self) -> crate::error::Result<Checkpoint> {
        Ok(Checkpoint {
            len: self.len(),
            recurrent: self.recurrent.clone(),
            hyper: self.hyper.clone(),
            #[cfg(gpu)]
            gpu: match self.gpu_kv() {
                Some(kv) if self.recurrent_sizes.is_some() => Some(std::sync::Arc::new(kv.save_recurrent()?)),
                _ => None,
            },
            window: self.save_window(self.len())?.map(std::sync::Arc::new),
        })
    }

    /// The window layers' rows the token after the first `at` needs, copied to host memory ([`Checkpoint`]); `None`
    /// for a cache without window layers kept to their window, or for an empty prefix.
    fn save_window(&self, at: usize) -> crate::error::Result<Option<SavedWindow>> {
        let Some(w) = &self.window else { return Ok(None) };
        if at == 0 {
            return Ok(None);
        }
        let from = self.window_start(at, self.positions[at - 1] + 1, w.n_swa);
        if from < w.base || at > self.len() {
            return Err(crate::error::Error::Unsupported {
                path: Default::default(),
                detail: format!("a checkpoint after {at} tokens, whose window starts before the rows kept"),
            });
        }
        #[cfg_attr(not(gpu), allow(unused_mut))]
        let (mut k, mut v) = (Vec::new(), Vec::new());
        #[cfg(gpu)]
        if let Some(kv) = self.gpu_kv() {
            for (layer, &width) in self.widths.iter().enumerate() {
                let rows = if w.layers[layer] { at - from } else { 0 };
                let first = from - w.base;
                k.push(kv.download_rows(layer, true, first, rows, kv.types.0.row_bytes(width))?);
                v.push(kv.download_rows(layer, false, first, rows, kv.types.1.row_bytes(width))?);
            }
        }
        Ok(Some(SavedWindow { from, k, v }))
    }

    /// Keeps the window layers of this GPU cache to their last tokens (`WindowRows`): those `layers` marks, each
    /// with room for `rows` rows (its GPU buffers made that size).
    #[cfg(gpu)]
    pub(crate) fn with_window(mut self, layers: Vec<bool>, n_swa: usize, rows: usize) -> Self {
        self.window = Some(WindowRows { layers, n_swa, rows, base: 0, within: None });
        self
    }

    /// The window layers kept to their last tokens, if any.
    #[cfg_attr(not(gpu), allow(dead_code))]
    pub(crate) fn window(&self) -> Option<&WindowRows> {
        self.window.as_ref()
    }

    /// Whether going back to a point needs a [`Checkpoint`] rather than [`KvCache::truncate`]: a recurrent state, or
    /// window layers kept to their window.
    pub fn needs_checkpoints(&self) -> bool {
        self.recurrent_sizes.is_some() || self.window.is_some()
    }

    /// Whether [`KvCache::truncate`] can keep the first `n` tokens (rather than empty the cache): no recurrent state,
    /// and the window layers still hold the rows the token after them needs.
    pub fn can_truncate_to(&self, n: usize) -> bool {
        self.recurrent_sizes.is_none() && self.reaches(n)
    }

    /// The first of the first `n` cached tokens that a token at position `pos` sees in a window of `n_swa`.
    fn window_start(&self, n: usize, pos: usize, n_swa: usize) -> usize {
        self.positions[..n].partition_point(|&p| p + n_swa <= pos)
    }

    /// Whether the window layers still hold, after cutting the cache to its first `n` tokens, every row the next
    /// token sees: always without window layers kept to their window, and for `n` 0 or the length.
    fn reaches(&self, n: usize) -> bool {
        match &self.window {
            Some(w) if n > 0 && n < self.len() && w.base > 0 => {
                self.window_start(n, self.positions[n - 1] + 1, w.n_swa) >= w.base
            }
            _ => true,
        }
    }

    /// Makes room in the window layers for a call of `n` tokens, the first at position `first`, before it is run: where
    /// they would not fit after the rows kept, the rows from the first one those tokens see (less [`WINDOW_MARGIN`],
    /// to go back by, where there is room for it) are moved to the front. Nothing without window layers kept to their
    /// window.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Unsupported`] for a call too long for the rows (a caller's error: calls are cut to the
    /// prompt batch), and the GPU's errors copying.
    #[cfg(gpu)]
    pub(crate) fn make_window_room(&mut self, n: usize, first: usize) -> crate::error::Result<()> {
        let len = self.len();
        let Some(w) = &self.window else { return Ok(()) };
        if len + n - w.base <= w.rows {
            return Ok(());
        }
        let needed = self.window_start(len, first, w.n_swa);
        let mut keep = needed.saturating_sub(WINDOW_MARGIN).max(w.base);
        if len + n - keep > w.rows {
            keep = needed.max(w.base);
        }
        if needed < w.base || len + n - keep > w.rows {
            return Err(crate::error::Error::Unsupported {
                path: Default::default(),
                detail: format!("a call of {n} tokens does not fit the {} rows the sliding-window layers keep", w.rows),
            });
        }
        let (layers, from) = (w.layers.clone(), keep - w.base);
        if let Some(mut kv) = self.gpu_kv() {
            kv.move_rows_to_front(&layers, &self.widths, from, len - keep)?;
        }
        if let Some(w) = &mut self.window {
            w.base = keep;
        }
        Ok(())
    }

    /// For a prompt read block by block (`Model::forward_by_block`), its parts being `(first token, tokens)` from token
    /// `start` on: for each part, what [`KvCache::make_window_room`] would do before a call of it: the rows to move
    /// (from, count) and the token then in row 0. None where a part does not fit, or the rows of a checkpoint after
    /// `checkpoint_at` tokens would be gone at the end. Called once the prompt's positions
    /// are in the cache; [`KvCache::set_window_base`] after the pass.
    #[cfg(feature = "cuda")]
    pub(crate) fn window_moves(
        &self,
        start: usize,
        parts: &[(usize, usize)],
        checkpoint_at: Option<usize>,
    ) -> Option<Vec<(usize, usize, usize)>> {
        let Some(w) = &self.window else { return Some(vec![(0, 0, 0); parts.len()]) };
        let mut base = w.base;
        let mut moves = Vec::with_capacity(parts.len());
        for &(first, n) in parts {
            let len = start + first;
            if len + n - base <= w.rows {
                moves.push((0, 0, base));
                continue;
            }
            let needed = self.window_start(len, len, w.n_swa);
            let mut keep = needed.saturating_sub(WINDOW_MARGIN).max(base);
            if len + n - keep > w.rows {
                keep = needed.max(base);
            }
            if needed < base || len + n - keep > w.rows {
                return None;
            }
            moves.push((keep - base, len - keep, keep));
            base = keep;
        }
        // A checkpoint inside the prompt is read out after the pass: its window's rows must still be there.
        if checkpoint_at.is_some_and(|at| self.window_start(at, at, w.n_swa) < base) {
            return None;
        }
        Some(moves)
    }

    /// After a pass that read a prompt block by block and did not finish (it was stopped, or failed): forgets what it
    /// added after the first `start` tokens. Some layers' window rows or recurrent states may be past `start` and others
    /// not (`touched`), so the cache then goes back to `checkpoint`, where there is one within `start`, or is emptied.
    /// Returns the length.
    #[cfg(feature = "cuda")]
    pub(crate) fn back_from_by_block(&mut self, start: usize, touched: bool, checkpoint: Option<&Checkpoint>) -> usize {
        if !touched {
            return self.truncate(start);
        }
        if let Some(c) = checkpoint
            && (1..=start).contains(&c.len)
            && (self.window.is_none() || c.window.is_some())
        {
            // No row a window layer holds now is where its base says: the checkpoint's rows are put back.
            self.set_window_base(usize::MAX);
            if let Ok(len) = self.restore(c) {
                return len;
            }
        }
        self.clear();
        0
    }

    /// The token in row 0 of the window layers after a pass that moved their rows itself.
    #[cfg(feature = "cuda")]
    pub(crate) fn set_window_base(&mut self, base: usize) {
        if let Some(w) = &mut self.window {
            w.base = base;
        }
    }

    /// Goes back to `checkpoint`: forgets every token after its first `checkpoint.len()` and puts the
    /// recurrent states back as they were then. Returns the length.
    ///
    /// The checkpoint must come from this cache, and the tokens the cache holds now must begin with the
    /// ones it held then (the caller knows which tokens it ran).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Unsupported`] when the cache holds fewer tokens than the checkpoint, and
    /// [`crate::error::Error::Mem`] if the GPU driver fails.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> crate::error::Result<usize> {
        let n = checkpoint.len;
        if n > self.len() {
            return Err(crate::error::Error::Unsupported {
                path: Default::default(),
                detail: format!("a checkpoint after {n} tokens, and the cache holds {}", self.len()),
            });
        }
        #[cfg(gpu)]
        if let (Some(mut kv), Some(saved)) = (self.gpu_kv(), &checkpoint.gpu) {
            kv.load_recurrent(saved)?;
        }
        // The window layers' rows: where the cache still holds them, they are where they were; else the saved ones
        // go to the front.
        if let Some(saved) = &checkpoint.window
            && !self.reaches(n)
        {
            #[cfg(gpu)]
            if let Some(mut kv) = self.gpu_kv() {
                for (layer, (k, v)) in saved.k.iter().zip(&saved.v).enumerate() {
                    kv.upload_rows(layer, true, 0, k)?;
                    kv.upload_rows(layer, false, 0, v)?;
                }
            }
            if let Some(w) = &mut self.window {
                w.base = saved.from;
            }
        }
        self.recurrent = checkpoint.recurrent.clone();
        self.hyper = checkpoint.hyper.clone();
        self.ds4.iter_mut().for_each(|l| l.truncate(n));
        self.positions.truncate(n);
        self.rope_after.truncate(n);
        for ((k, v), &width) in self.k.iter_mut().zip(&mut self.v).zip(&self.widths) {
            k.truncate(n * width);
            v.truncate(n * width);
        }
        Ok(n)
    }

    /// Records the positions of a batch of tokens about to be appended to every layer. Each takes the next
    /// rotary position, as text does.
    pub(crate) fn push_positions(&mut self, positions: &[usize]) {
        let next = self.rope_next();
        self.rope_after.extend((1..=positions.len()).map(|i| next + i));
        self.positions.extend_from_slice(positions);
    }

    /// Records the positions of a batch of rows that say where they are (a picture's embeddings): `rope` gives
    /// each row's rotary positions (t, h, w, e), and the next text token comes after the largest of the first
    /// three seen so far.
    pub(crate) fn push_placed(&mut self, positions: &[usize], rope: &[[usize; 4]]) {
        let mut after = self.rope_next();
        for place in rope {
            after = after.max(place[0].max(place[1]).max(place[2]) + 1);
            self.rope_after.push(after);
        }
        self.positions.extend_from_slice(positions);
    }

    /// Notes the rotary positions of the rows just pushed, for a model whose indexer needs them (qwen4exp).
    pub(crate) fn push_places(&mut self, rope: &[[usize; 4]]) {
        if let Some(state) = &mut self.hyper {
            state.places.extend_from_slice(rope);
        }
    }

    /// The rotary position the next text token gets: the number of cached tokens, unless a picture's
    /// embeddings are among them.
    pub fn rope_next(&self) -> usize {
        self.rope_after.last().copied().unwrap_or(0)
    }

    /// The rotary position a text token at place `place` of the sequence (at most the cache's length) got or
    /// would get: [`KvCache::rope_next`] as it was when the cache held `place` tokens.
    pub(crate) fn rope_at(&self, place: usize) -> usize {
        place.checked_sub(1).map_or(0, |before| self.rope_after[before])
    }

    /// Appends one batch's K and V (`[n, width]` each, f32) to layer `layer`, rounding to f16.
    pub(crate) fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        self.k[layer].extend(k.iter().map(|&x| f16::from_f32(x)));
        self.v[layer].extend(v.iter().map(|&x| f16::from_f32(x)));
    }

    /// Layer `layer`'s keys, values and the positions.
    pub(crate) fn layer(&self, layer: usize) -> (&[f16], &[f16], &[usize]) {
        (&self.k[layer], &self.v[layer], &self.positions)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod by_block_tests {
    use super::*;

    /// A cache of two layers, the second a window layer of 8 tokens with room for `rows`, holding `len` tokens.
    fn windowed(rows: usize, len: usize) -> KvCache {
        let mut cache = KvCache::new(vec![0, 0], 4096).with_window(vec![false, true], 8, rows);
        for first in (0..len).step_by(5) {
            let n = 5.min(len - first);
            cache.make_window_room(n, first).expect("room for five");
            cache.push_positions(&(first..first + n).collect::<Vec<_>>());
        }
        cache
    }

    /// The rows a prompt read block by block moves for each part are those its calls would have moved, and the last
    /// base is theirs, wherever the cache stands and however the prompt is cut.
    #[test]
    fn a_prompts_parts_move_the_rows_its_calls_would() {
        for rows in [40, 300, 700] {
            for len in [0, 3, 64, 333] {
                for part in [7, 30] {
                    let n = 5 * part + 3;
                    let parts: Vec<(usize, usize)> = (0..n).step_by(part).map(|at| (at, part.min(n - at))).collect();
                    let mut calls = windowed(rows, len);
                    let mut whole = calls.clone();
                    let mut bases = Vec::new();
                    for &(first, m) in &parts {
                        calls.make_window_room(m, len + first).expect("a part fits");
                        bases.push(calls.window().expect("a window").base);
                        calls.push_positions(&(len + first..len + first + m).collect::<Vec<_>>());
                    }
                    let mut before = whole.window().expect("a window").base;
                    whole.push_positions(&(len..len + n).collect::<Vec<_>>());
                    let moves = whole.window_moves(len, &parts, None).expect("every part fits");
                    assert_eq!(moves.iter().map(|m| m.2).collect::<Vec<_>>(), bases, "{rows} rows, {len} cached");
                    for (&(from, count, base), &(first, _)) in moves.iter().zip(&parts) {
                        assert_eq!(from, base - before);
                        assert!(count == 0 && from == 0 || count == len + first - base);
                        before = base;
                    }
                }
            }
        }
    }

    /// A part too long for the rows has no plan, nor a checkpoint whose window would be gone when the pass ends.
    #[test]
    fn no_plan_where_rows_would_be_missing() {
        let mut cache = windowed(300, 0);
        cache.push_positions(&(0..900).collect::<Vec<_>>());
        assert!(cache.window_moves(0, &[(0, 450), (450, 450)], None).is_none());
        let parts: Vec<(usize, usize)> = (0..900).step_by(30).map(|at| (at, 30)).collect();
        assert!(cache.window_moves(0, &parts, Some(890)).is_some());
        assert!(cache.window_moves(0, &parts, Some(100)).is_none());
    }

    /// After a pass that did not finish: back to its start where nothing moved, and never to rows that are not there.
    #[test]
    fn a_pass_that_ends_early_leaves_a_cache_that_can_go_on() {
        let mut cache = windowed(300, 60);
        cache.push_positions(&(60..200).collect::<Vec<_>>());
        assert_eq!((cache.back_from_by_block(60, false, None), cache.len()), (60, 60));
        cache.push_positions(&(60..200).collect::<Vec<_>>());
        assert_eq!((cache.back_from_by_block(60, true, None), cache.len()), (0, 0));
        assert_eq!(cache.window().expect("a window").base, 0);
        // A checkpoint after the pass's start is no use to it.
        let mut cache = windowed(300, 60);
        let later = cache.checkpoint().expect("a checkpoint");
        cache.push_positions(&(60..200).collect::<Vec<_>>());
        assert_eq!(cache.back_from_by_block(30, true, Some(&later)), 0);
    }
}
