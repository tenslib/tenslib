//! # A model's own steps of the forward pass, on the GPU
//!
//! `forward.cu` holds one kernel per step that only a model has (the KV cache, attention, the mixtures' routing, the
//! recurrent and convolution states, the best logits); this file loads them and launches them on buffers in GPU
//! memory, as methods a [`Gpu`] gains through [`GraphGpu`]. `crate::model::gpu` strings them together with the
//! operations of the other half into a whole forward pass.
//!
//! Every kernel copies a CPU function bit for bit, and each has a test here that runs both on the
//! same random inputs and compares the bits (two NaNs count as equal).
//!
//! The launch functions check every range they pass against its buffer before the kernel is
//! queued, so a mistake in the caller is an error, not a kernel writing outside its buffer.

use crate::error::{Error, Result};
use tensmath_cuda::GpuBuffer;
use tensmath_cuda::Reservation;
use tensmath_cuda::pool::PooledBuffer;
use tensmath_cuda::{BLOCK, Gpu, GpuVec, grid, need, u32_of};
use tensmath_cuda::{Device, Function, KernelArg};

mod inkling;
pub(crate) mod nemochonk;
pub(crate) mod vision;

use crate::kernels::steps::{GraphGpu, KvRope, MoeRoute, TopChoice};

/// The fast mode's prompt attention on the tensor cores (`graph/flash.cu`), compiled for compute_80: loaded
/// where the driver accepts it (RTX 30 series and later).
const FLASH_PTX: &str = include_str!("graph/flash.ptx");

/// The fast mode's steps of a vision tower (`graph/vision_fast.cu`), compiled for compute_80 and loaded as flash.ptx is.
const VISION_FAST_PTX: &str = include_str!("graph/vision_fast.ptx");
/// The fast mode's gated delta rule of a prompt in chunks (`graph/delta.cu`), compiled for compute_80.
const DELTA_PTX: &str = include_str!("graph/delta.ptx");

/// The dynamic shared memory of `gated_delta_chunked` (delta.cu, `struct Shared`): q and k (16 x 128) and the
/// state (32 x 128, transposed), P and the inverse (16 x 16), delta and solved (32 x 16, transposed), each as two
/// bfloat16 parts in rows padded by 8; A (16 x 16 F32); the prefix and beta (16 F32 each).
pub(crate) const DELTA_SHARED_BYTES: u32 =
    (2 * 4 * 16 * 136 + 4 * 32 * 136 + 2 * 4 * 16 * 24 + 2 * 4 * 32 * 24 + 4 * 16 * 16 + 2 * 4 * 16) as u32;

/// One of `flash.cu`'s kernels: `attention_flash_d<d>`, and the dynamic shared memory it takes.
#[derive(Debug)]
struct FlashKernel {
    d: usize,
    /// The values of a head a block writes (DV): d, or 256 of a head of 512, the grid's z taking each part.
    dv: usize,
    /// The warps of a block.
    warps: usize,
    /// The rows (units) a block takes: 16 a warp, but 16 a pair of warps for heads of 512 (flash_pair).
    rows: usize,
    function: Function,
    shared: u32,
}

/// `flash.cu`'s head sizes, the values of a head a block writes, key tiles and stages: (d, DV, KT, ST). Shared
/// memory holds 64 rows of Q and ST stages of KT rows of K, each d + 8 halves, and of V, DV + 8.
const FLASH_SHAPES: [(usize, usize, usize, usize); 6] =
    [(64, 64, 64, 1), (80, 80, 64, 1), (96, 96, 64, 1), (128, 128, 32, 2), (256, 256, 16, 2), (512, 512, 16, 2)];

/// `flash.cu`'s kernels for latent attention, `attention_flash_d<d>_v<dv>`: rows of d values of a query and a key and dv of a
/// value and an output, the warps of a block, its rows, and its dynamic shared memory in bytes.
const LATENT_SHAPES: [(usize, usize, usize, usize, usize); 2] = [
    // flash_regs<192, 128, 32, 3>: two stages of 32 keys and values; its 48 rows of Q pass through the same memory.
    (192, 128, 3, 48, 2 * 2 * 32 * (200 + 136)),
    // flash_pair<576, 512, true, 16>: 64 rows of Q first; then two stages of 16 keys, and the pairs' exchange of scores.
    (576, 512, 8, 64, 2 * 64 * 584),
];

/// The shared memory of `attention_flash_part_d576_v512`: two stages of 16 rows of 576 halves, padded by 8, and two buffers of 4
/// warps' 256 floats (its 32 rows of Q pass through the same memory).
const LATENT_PART_SHARED: u32 = 2 * 2 * 16 * 584 + 4 * 2 * 4 * 256;

/// flash.cu's kernels for qwen4exp's sparse attention: `qsa_round`, `qsa_pool`, `qsa_choose`, and the attention of heads of 256
/// that see the blocks chosen (`attention_flash_d256_kept`).
#[derive(Debug)]
struct QsaKernels {
    round: Function,
    pool: Function,
    choose: Function,
    attention: Function,
    shared: u32,
}

/// The fewest tokens `mamba2_scan_held` takes: all of them. DECISION (2026-12-31, Nemotron Cascade 3 on an RTX 5060 Ti, 46 scans a
/// token): one token takes 8 us with it and 41 with `mamba2_scan`, whose threads wait for each of the 128 state values in turn;
/// 155 -> 177 tokens/s.
const SCAN_HELD_FROM: usize = 1;

/// The threads of a block of `qsa_choose` (flash.cu's QSA_THREADS).
const QSA_THREADS: u32 = 128;

/// The most GPU memory `qsa_choose`'s scores take at a time: the tokens are taken in parts that fit.
const QSA_SCORES_BYTES: usize = 32 << 20;

/// The model's kernels on `gpu` (forward.cu, flash.cu and delta.cu), loaded the first time they are asked for and
/// kept with it ([`Gpu::extension`]).
pub(crate) fn kernels_of(gpu: &Gpu) -> Result<std::sync::Arc<GraphKernels>> {
    Ok(gpu.extension(|gpu| {
        let start = std::time::Instant::now();
        let kernels = GraphKernels::load(gpu.device());
        let seconds = start.elapsed().as_secs_f64();
        // From the driver's cache of earlier compilations this takes a few milliseconds: longer, and it compiled
        // them, which a program's first run on a machine meets as a wait (as for each format's kernels in
        // tensmath-cuda, which says so too).
        if seconds > 0.5 {
            log::info!(
                "cuda:{}: the driver compiled the models' kernels for this GPU in {seconds:.1} s (it keeps them for later runs)",
                gpu.ordinal()
            );
        }
        kernels
    })?)
}

/// The compiled kernels (see the parent module on how they are made).
pub(super) const FORWARD_PTX: &str = include_str!("graph/forward.ptx");

/// The largest head size the attention kernel takes (`MAX_HEAD` in forward.cu).
pub const MAX_HEAD: usize = 576;

/// The largest convolution kernel the GPU takes (`MAX_CONV` in forward.cu).
pub const MAX_CONV: usize = 16;

/// The largest state size (threads of a block) of the gated delta step.
pub const MAX_STATE: usize = 1024;

/// From this many tokens on, the gated delta step of a state of 128 shares each column among four threads
/// (`gated_delta_128_shared` in forward.cu); below, a thread walks a column alone.
const DELTA_SHARED_FROM: usize = 2;

/// From this many tokens on, the fast mode takes the chunked gated delta rule where the rest of its conditions hold
/// (`Gpu::gated_delta`).
// UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/gated-delta-net-mma.cu select_gdn_mma_path
const DELTA_CHUNKED_FROM: usize = 64;

/// From this many tokens on, the fast mode's prompt attention is flash.cu's (`Gpu::attention`), which keeps the
/// scores in registers; below, the scores are written out as the exact mode's are.
pub(crate) const FLASH_FROM: usize = 16;

/// The keys and values of every layer, in GPU memory, half precision, as `crate::model::KvCache`
/// keeps them on the CPU: `width` values per token and layer, room for `capacity` tokens. A layer
/// without keys and values (qwen35's linear attention) has empty buffers there and its recurrent
/// state, F32, in `conv` and `matrices`.
#[derive(Debug)]
pub struct GpuKv {
    pub(crate) k: Vec<GpuBuffer>,
    pub(crate) v: Vec<GpuBuffer>,
    /// How K and V are stored (`crate::model::kv_cache::CacheType`): rows of F16, or of quantised blocks.
    pub(crate) types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    pub(crate) conv: Vec<GpuBuffer>,
    pub(crate) matrices: Vec<GpuBuffer>,
    /// Set when the cache was emptied: the recurrent states must be zeroed before they are read.
    pub(crate) stale: bool,
    backend: Device,
    /// The GPU's budget, against which a checkpoint's copies of the recurrent states are counted.
    budget: std::sync::Arc<tensmath_cuda::Budget>,
    _reservation: Reservation,
    /// The recurrent states after each token of the calls since a point, to go back to ([`StateWindow`]).
    pub(crate) window: Option<StateWindow>,
    /// The memory of the last checkpoint dropped ([`SavedRecurrent`]), for the next: a checkpoint allocated a
    /// buffer per state and freed them, and the frees wait for the GPU (5.5 ms a checkpoint and restore of
    /// Qwen3.5-0.8B, 14 ms of Qwen3.5-4B; a session takes one each prompt).
    spare: std::sync::Arc<std::sync::Mutex<Option<(GpuBuffer, Reservation)>>>,
    /// A checkpoint asked for inside the next call, after this many tokens of the cache
    /// (`KvCache::checkpoint_within`), and the one made: its length and copies.
    pub(crate) within: Option<usize>,
    pub(crate) made: Option<(usize, SavedRecurrent)>,
}

/// The recurrent states of a cache after each of a few tokens, for speculative decoding: after a refused
/// proposal the cache goes back to the state after the tokens kept, which a recurrent state cannot otherwise
/// do. Slot `s` holds the states after the first `start + s` tokens (slot 0 copied when the window opens; the
/// others written by `ssm_conv_history` and the gated delta kernels as calls run, `GpuKv::window_slot`).
/// Allocated once ([`GpuKv::prepare_window`]) and reused.
#[derive(Debug)]
pub(crate) struct StateWindow {
    /// The cache's length when the window opened.
    start: usize,
    /// Slots that hold states: 0 .. filled.
    filled: usize,
    /// How many slots there are.
    slots: usize,
    /// Per layer, `slots` copies of its `conv` and its `matrices` one after another (empty without a state).
    pub(crate) conv: Vec<GpuBuffer>,
    pub(crate) matrices: Vec<GpuBuffer>,
    _reservation: Reservation,
}

/// [`GpuKv`]'s recurrent states copied for a checkpoint: in GPU memory where the budget has room for them (one
/// buffer, the states one after another, which goes back to the cache's spare when the checkpoint is dropped, for
/// the next), else in host memory.
#[derive(Debug)]
pub(crate) enum SavedRecurrent {
    Device {
        copy: Option<(GpuBuffer, Reservation)>,
        spare: std::sync::Arc<std::sync::Mutex<Option<(GpuBuffer, Reservation)>>>,
    },
    Host(Vec<Vec<u8>>),
}

impl Drop for SavedRecurrent {
    fn drop(&mut self) {
        if let SavedRecurrent::Device { copy, spare } = self {
            let mut spare = spare.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if spare.is_none() {
                *spare = copy.take();
            }
        }
    }
}

/// The most copies [`move_to_front`] makes of one buffer's bytes before it takes a buffer of their own for them.
const MOVE_COPIES: usize = 8;

/// Moves `len` bytes of `buffer` from byte `from` to its start: in pieces of `from` bytes, first to last, each of which lands
/// before the bytes still to move, so that no other memory is needed; by way of a buffer of their own where that would be
/// many copies and there is room for one. (Always with that buffer, a prompt read block by block on a GPU with none of its
/// memory left to the driver was given up for 3 MB, and read again in calls: gemma-4-26B with 7 GiB, 1,680 tokens/s and 530.)
fn move_to_front(device: &Device, buffer: &mut GpuBuffer, from: usize, len: usize) -> tensmath_cuda::Result<()> {
    if from == 0 || len == 0 {
        return Ok(());
    }
    if len.div_ceil(from) > MOVE_COPIES {
        match device.allocate(len) {
            Ok(mut moving) => {
                device.copy(buffer, from, &mut moving, 0, len)?;
                return device.copy(&moving, 0, buffer, 0, len);
            }
            Err(tensmath_cuda::Error::OutOfMemory { .. }) => {}
            Err(error) => return Err(error),
        }
    }
    for at in (0..len).step_by(from) {
        device.copy_within(buffer, from + at, at, from.min(len - at))?;
    }
    Ok(())
}

impl GpuKv {
    /// `rows` rows of layer `layer`'s keys (`key`) or values from row `first`, rows of `row_bytes` bytes, copied to
    /// host memory: a prompt cache's copy ([`crate::model::kv_cache::KvCache::save_prefix`]), a checkpoint's window.
    pub(crate) fn download_rows(
        &self,
        layer: usize,
        key: bool,
        first: usize,
        rows: usize,
        row_bytes: usize,
    ) -> Result<Vec<u8>> {
        let buffer = if key { &self.k[layer] } else { &self.v[layer] };
        let mut bytes = vec![0u8; rows * row_bytes];
        if !bytes.is_empty() {
            self.backend.download(buffer, first * row_bytes, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// Writes `bytes` (whole rows) into layer `layer`'s keys (`key`) or values from byte `at`: what
    /// [`GpuKv::download_rows`] copied.
    pub(crate) fn upload_rows(&mut self, layer: usize, key: bool, at: usize, bytes: &[u8]) -> Result<()> {
        let buffer = if key { &mut self.k[layer] } else { &mut self.v[layer] };
        if !bytes.is_empty() {
            self.backend.upload(bytes, buffer, at)?;
        }
        Ok(())
    }

    /// Moves `count` rows from row `from` to the front of the keys and values of each layer `layers` marks (layer il's
    /// rows of `widths[il]` values, stored as the cache's types): a window layer's rows still needed
    /// (`KvCache::make_window_room`). Through a buffer of their own, as the two ranges may overlap.
    pub(crate) fn move_rows_to_front(
        &mut self,
        layers: &[bool],
        widths: &[usize],
        from: usize,
        count: usize,
    ) -> Result<()> {
        if from == 0 || count == 0 {
            return Ok(());
        }
        for il in (0..layers.len()).filter(|&il| layers[il]) {
            for (key, ty) in [(true, self.types.0), (false, self.types.1)] {
                let row = ty.row_bytes(widths[il]);
                let buffer = if key { &mut self.k[il] } else { &mut self.v[il] };
                move_to_front(&self.backend, buffer, from * row, count * row)?;
            }
        }
        Ok(())
    }

    /// A copy of every recurrent state (`conv`, then `matrices`), for `KvCache::checkpoint`: in GPU memory
    /// where the budget has room, a copy there taking a fraction of a millisecond; else in host memory, which
    /// waited for the copies over the bus (Qwen3.5-0.8B's 19 MB: 7.9 ms of a 506-token prompt's 36).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    pub(crate) fn save_recurrent(&self) -> Result<SavedRecurrent> {
        let states: Vec<&GpuBuffer> = self.conv.iter().chain(&self.matrices).collect();
        let copy = self.checkpoint_buffer()?;
        if let Some((mut buffer, reservation)) = copy {
            let mut at = 0;
            for state in &states {
                self.backend.copy(state, 0, &mut buffer, at, state.len())?;
                at += state.len();
            }
            return Ok(self.saved(buffer, reservation));
        }
        let mut saved = Vec::with_capacity(states.len());
        for buffer in states {
            let mut bytes = vec![0u8; buffer.len()];
            self.backend.download(buffer, 0, &mut bytes)?;
            saved.push(bytes);
        }
        Ok(SavedRecurrent::Host(saved))
    }

    /// GPU memory for a checkpoint's copies of every recurrent state, one after another (`conv`, then
    /// `matrices`, as [`GpuKv::saved_offsets`] places them): the spare a dropped checkpoint left, or new memory
    /// where the budget has room. None where it has not.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails otherwise.
    pub(crate) fn checkpoint_buffer(&self) -> Result<Option<(GpuBuffer, Reservation)>> {
        let total: usize = self.conv.iter().chain(&self.matrices).map(GpuBuffer::len).sum();
        let reused = {
            let mut spare = self.spare.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            spare.take().filter(|(buffer, _)| buffer.len() >= total)
        };
        if reused.is_some() {
            return Ok(reused);
        }
        let Ok(reservation) = self.budget.try_reserve(total as u64) else { return Ok(None) };
        match self.backend.allocate(total.max(1)) {
            Ok(buffer) => Ok(Some((buffer, reservation))),
            Err(tensmath_cuda::Error::OutOfMemory { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    /// Where each layer's convolution history and state matrices lie in a checkpoint's buffer, in floats.
    pub(crate) fn saved_offsets(&self) -> (Vec<usize>, Vec<usize>) {
        let mut at = 0;
        let mut place = |states: &[GpuBuffer]| -> Vec<usize> {
            states
                .iter()
                .map(|b| {
                    let here = at / 4;
                    at += b.len();
                    here
                })
                .collect()
        };
        let conv = place(&self.conv);
        (conv, place(&self.matrices))
    }

    /// A checkpoint of the copies in `buffer` ([`GpuKv::checkpoint_buffer`]).
    pub(crate) fn saved(&self, buffer: GpuBuffer, reservation: Reservation) -> SavedRecurrent {
        SavedRecurrent::Device { copy: Some((buffer, reservation)), spare: std::sync::Arc::clone(&self.spare) }
    }

    /// Makes room for a window of `slots` states ([`StateWindow`]), once (a window of as many slots or more is
    /// kept). False where the GPU's budget has no room.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails otherwise.
    pub(crate) fn prepare_window(&mut self, slots: usize) -> Result<bool> {
        if self.window.as_ref().is_some_and(|w| w.slots >= slots) {
            return Ok(true);
        }
        self.window = None;
        let total: u64 = self.conv.iter().chain(&self.matrices).map(|b| (slots * b.len()) as u64).sum();
        let Ok(reservation) = self.budget.try_reserve(total) else { return Ok(false) };
        let copies = |states: &[GpuBuffer]| -> Result<Option<Vec<GpuBuffer>>> {
            let mut out = Vec::with_capacity(states.len());
            for state in states {
                match self.backend.allocate(slots * state.len()) {
                    Ok(buffer) => out.push(buffer),
                    Err(tensmath_cuda::Error::OutOfMemory { .. }) => return Ok(None),
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(Some(out))
        };
        let (Some(conv), Some(matrices)) = (copies(&self.conv)?, copies(&self.matrices)?) else { return Ok(false) };
        self.window = Some(StateWindow { start: 0, filled: 0, slots, conv, matrices, _reservation: reservation });
        Ok(true)
    }

    /// Opens the window ([`GpuKv::prepare_window`]) at a cache of `len` tokens: the states now into slot 0.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    pub(crate) fn open_window(&mut self, len: usize) -> Result<()> {
        if self.stale {
            self.zero_recurrent()?;
            self.stale = false;
        }
        let Some(w) = self.window.as_mut() else { return Ok(()) };
        for (state, slots) in self.conv.iter().zip(&mut w.conv).chain(self.matrices.iter().zip(&mut w.matrices)) {
            self.backend.copy(state, 0, slots, 0, state.len())?;
        }
        (w.start, w.filled) = (len, 1);
        Ok(())
    }

    /// For a call of `n` tokens on a cache of `len`: the first slot its states go to, where the window is open
    /// and holds the states up to `len` and room for these; else None, and the window closes (no slot after it
    /// is good any more).
    pub(crate) fn window_slot(&mut self, len: usize, n: usize) -> Option<usize> {
        let w = self.window.as_mut()?;
        if w.filled > 0 && len + 1 == w.start + w.filled && n <= w.slots.saturating_sub(w.filled) {
            let first = w.filled;
            w.filled += n;
            return Some(first);
        }
        w.filled = 0;
        None
    }

    /// Goes back to the states after the first `to` tokens, where the window holds them: copies slot `to - start`
    /// into the states, and the slots after it stop being good. False where it does not hold them.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    pub(crate) fn rewind(&mut self, to: usize) -> Result<bool> {
        let Some(w) = self.window.as_mut() else { return Ok(false) };
        if to < w.start || to - w.start >= w.filled {
            return Ok(false);
        }
        let slot = to - w.start;
        for (state, slots) in self.conv.iter_mut().zip(&w.conv).chain(self.matrices.iter_mut().zip(&w.matrices)) {
            let len = state.len();
            self.backend.copy(slots, slot * len, state, 0, len)?;
        }
        w.filled = slot + 1;
        self.stale = false;
        Ok(true)
    }

    /// Puts back the states [`GpuKv::save_recurrent`] copied.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    ///
    /// # Panics
    ///
    /// If `saved` was not made by this cache.
    pub(crate) fn load_recurrent(&mut self, saved: &SavedRecurrent) -> Result<()> {
        let count = self.conv.len() + self.matrices.len();
        let states = self.conv.iter_mut().chain(self.matrices.iter_mut());
        match saved {
            SavedRecurrent::Device { copy, .. } => {
                let (copy, _) = copy.as_ref().expect("a checkpoint keeps its copy until dropped");
                let mut at = 0;
                for state in states {
                    let len = state.len();
                    self.backend.copy(copy, at, state, 0, len)?;
                    at += len;
                }
                let _ = count;
            }
            SavedRecurrent::Host(bytes) => {
                assert_eq!(bytes.len(), count, "states of this cache");
                for (state, bytes) in states.zip(bytes) {
                    self.backend.upload(bytes, state, 0)?;
                }
            }
        }
        self.stale = false;
        Ok(())
    }

    /// Sets every recurrent state back to zero, the state before the first token.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the driver fails.
    pub(crate) fn zero_recurrent(&mut self) -> Result<()> {
        for buffer in self.conv.iter_mut().chain(self.matrices.iter_mut()) {
            let len = buffer.len();
            self.backend.fill_zero(buffer, 0, len)?;
        }
        Ok(())
    }
}

/// A grid of enough blocks of `BLOCK` threads for `count` threads.
/// The most logits [`Gpu::top_logits`] chooses: half of the 256 groups whose maxima give it a threshold
/// (forward.cu), so that about as many logits reach the threshold as are asked for.
pub(crate) const TOP_MOST: usize = 128;

/// The most logits that may reach the threshold: beyond this (thousands of equal logits, say)
/// [`Gpu::top_logits`] leaves the choice to the host.
const TOP_CAP: usize = 512;

/// `rows` of `top_maxima`: a block takes 16 rows of 256 logits, so a vocabulary of 150,000 is 37 blocks.
const TOP_ROWS: usize = 16;

/// The kernels of forward.cu.
#[derive(Debug)]
pub(crate) struct GraphKernels {
    /// The fast mode's prompt attention (`flash.cu`), one kernel per head size, where the GPU takes them
    /// (RTX 30 series and later; none otherwise).
    flash: Vec<FlashKernel>,
    /// The kernels for latent attention ([`LATENT_SHAPES`]), with the values of an output row; where the GPU takes them.
    flash_latent: Vec<(usize, FlashKernel)>,
    /// `attention_flash_part_d576_v512` (flash.cu): latent attention of a few tokens, a span of the keys a block.
    latent_part: Option<Function>,
    /// The kernel for heads of 128 with every sum in 32 bits, for a vision tower.
    flash_f32: Option<FlashKernel>,
    /// qwen4exp's sparse attention (flash.cu).
    qsa: Option<QsaKernels>,
    /// The fast mode's steps of a vision tower (`vision_fast.cu`), where the GPU takes them.
    pub(crate) vision_fast: Option<vision::FastKernels>,
    /// The fast mode's gated delta rule of a prompt in chunks (`delta.cu`), where the GPU takes it.
    pub(crate) delta_chunked: Option<Function>,
    /// inkling2_loop's steps (`graph/inkling.rs`).
    pub(crate) ink_mix: Function,
    pub(crate) ink_clip: Function,
    pub(crate) ink_conv: Function,
    pub(crate) ink_control: Function,
    pub(crate) ink_bias: Function,
    pub(crate) top_maxima: Function,
    pub(crate) top_select: Function,
    pub(crate) top_collect: Function,
    /// A quantised cache's store, its F16 values and its rotation (`Gpu::kv_store_quant`, `Gpu::kv_dequant_half`,
    /// `Gpu::fwht`).
    pub(crate) kv_store_quant: Function,
    pub(crate) kv_dequant_half: Function,
    /// Q, K and V rotated and K and V stored in one launch (`Gpu::kv_rotate_store`).
    pub(crate) kv_rotate_store: Function,
    pub(crate) attention_scores: Function,
    pub(crate) attention_scores_tiled: Function,
    pub(crate) attention_softmax: Function,
    pub(crate) attention_values_lanes: Function,
    /// `attention_scores_keys_<1|2|4>`: a few tokens' scores, a warp per key, that many heads a warp.
    pub(crate) attention_scores_keys: [Function; 3],
    /// The same, four units a warp (`attention_values_lanes_4`), where four or more query heads share a key head.
    pub(crate) attention_values_lanes_4: Function,
    /// `attention_values_block_2_8_64` and `attention_values_block_1_16_64`: heads of up to 64 values, and larger.
    pub(crate) attention_values_block: [Function; 2],
    pub(crate) attention_softmax_rows: Function,
    /// `attention_decode_part_d<d>` for heads of 32, 64 and 128 values, in that order; per cache type (F16, then a
    /// quantised cache's Q8_0 and Q4_0, `_q8_0` and `_q4_0`).
    pub(crate) attention_decode_part: [[Function; 3]; 3],
    pub(crate) attention_decode_combine: Function,
    /// `attention_decode_group_d<d>` for heads of 64 and 128 values, per cache type as `attention_decode_part`.
    pub(crate) attention_decode_group: [[Function; 2]; 3],
    /// `attention_decode_group4_d<d>`: the same for groups of exactly 4 query heads, the group's size known when
    /// compiled.
    pub(crate) attention_decode_group4: [[Function; 2]; 3],
    /// `attention_decode_group3_d<d>` and `attention_decode_group2_d<d>`: the same for groups of exactly 3 and 2.
    pub(crate) attention_decode_group3: [[Function; 2]; 3],
    pub(crate) attention_decode_group2: [[Function; 2]; 3],
    /// `attention_decode_wide_d<d>`: the grouped decode kernel for heads of 256 and 512 values, per cache type as
    /// `attention_decode_part`.
    pub(crate) attention_decode_wide: [[Function; 2]; 3],
    pub(crate) attention_lanes_queries: Function,
    pub(crate) attention_lanes_keys: Function,
    pub(crate) head_gate: Function,
    pub(crate) bias_silu: Function,
    pub(crate) hc_combine: Function,
    pub(crate) hc_split: Function,
    pub(crate) hc_gate_mean: Function,
    pub(crate) ple_gate: Function,
    pub(crate) ple_conv: Function,
    pub(crate) silu_inplace: Function,
    pub(crate) relu_sqr: Function,
    /// nemochonk's steps (`graph/nemochonk.rs`).
    pub(crate) relu_sqr_clamped: Function,
    pub(crate) streams_read: Function,
    pub(crate) streams_write: Function,
    pub(crate) delta_product_gates: Function,
    pub(crate) delta_product: Function,
    pub(crate) mamba2_scan: Function,
    pub(crate) mamba2_scan_held: Function,
    pub(crate) gather_rows: Function,
    pub(crate) moe_combine: Function,
    pub(crate) moe_route: Function,
    pub(crate) ssm_gates: Function,
    pub(crate) ssm_conv: Function,
    pub(crate) ssm_conv_tokens: Function,
    pub(crate) ssm_conv_keep: Function,
    pub(crate) ssm_conv_history: Function,
    pub(crate) gated_delta: Function,
    pub(crate) gated_delta_kda: Function,
    pub(crate) gated_delta_kda_128: Function,
    pub(crate) gated_delta_kda_128_shared: Function,
    pub(crate) kda_gates: Function,
    pub(crate) gated_delta_128: Function,
    pub(crate) gated_delta_128_shared: Function,
    pub(crate) vision_layer_norm: Function,
    pub(crate) vision_add_bias: Function,
    pub(crate) vision_clamp: Function,
    pub(crate) vision_clamp_in_place: Function,
    pub(crate) vision_gelu_tanh: Function,
    pub(crate) geglu_erf: Function,
    pub(crate) vision_gelu_exact: Function,
    pub(crate) vision_by_head: Function,
    pub(crate) vision_scores: Function,
    pub(crate) vision_lanes: Function,
    pub(crate) vision_scores_tail: Function,
    pub(crate) vision_softmax: Function,
    pub(crate) vision_values: Function,
}

impl GraphKernels {
    /// Loads forward.ptx onto the GPU of `backend`.
    pub(crate) fn load(backend: &Device) -> tensmath_cuda::Result<Self> {
        let module = backend.load_module(FORWARD_PTX)?;
        let f = |name: &str| module.function(name);
        // And this one: an older GPU's fast mode computes prompt attention as the exact mode does.
        let flash_module = backend.load_module(FLASH_PTX).ok();
        let flash = match &flash_module {
            Some(m) => FLASH_SHAPES
                .iter()
                .map(|&(d, dv, kt, st)| {
                    let function = m.function(&format!("attention_flash_d{d}"))?;
                    // The queries and ST stages of a tile of keys and values (flash.cu).
                    // Heads of 128 (flash_regs): Q staged in the stages' memory, kept in registers after.
                    // Heads of 128: flash_regs's blocks of 4 warps (FLASH_REGS(128, 32, 4, 2)); heads of 512:
                    // flash_pair's 8 warps, whose stages (Q staged in them) are followed by the pairs' exchange
                    // of scores, two buffers of 8 warps x 32 lanes x KT / 2 floats; the others 4.
                    let warps = if d == 512 { 8 } else { 4 };
                    if d == 512 {
                        let shared = u32_of(2 * (2 * st * kt * (d + 8)).max(64 * (d + 8)) + 4 * 2 * 8 * 32 * (kt / 2))?;
                        function.allow_shared(shared)?;
                        return Ok(FlashKernel { d, dv, warps, rows: 64, function, shared });
                    }
                    let shared = if d == 128 {
                        u32_of(2 * (2 * st * kt * (d + 8)).max(16 * warps * (d + 8)))?
                    } else {
                        u32_of(2 * ((64 + st * kt) * (d + 8) + st * kt * (dv + 8)))?
                    };
                    function.allow_shared(shared)?;
                    Ok(FlashKernel { d, dv, warps, rows: 16 * warps, function, shared })
                })
                .collect::<tensmath_cuda::Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let flash_latent = match &flash_module {
            Some(m) => LATENT_SHAPES
                .iter()
                .map(|&(d, dv, warps, rows, shared)| {
                    let function = m.function(&format!("attention_flash_d{d}_v{dv}"))?;
                    let shared = u32_of(shared)?;
                    function.allow_shared(shared)?;
                    // `dv: d`: one block writes all of an output row.
                    Ok((dv, FlashKernel { d, dv: d, warps, rows, function, shared }))
                })
                .collect::<tensmath_cuda::Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let latent_part = (flash_module.as_ref())
            .map(|m| {
                let part = m.function("attention_flash_part_d576_v512")?;
                part.allow_shared(LATENT_PART_SHARED)?;
                Ok::<_, tensmath_cuda::Error>(part)
            })
            .transpose()?;
        let flash_f32 = (flash_module.as_ref())
            .map(|m| {
                // flash<128, 128, 32, 2>: 64 rows of Q and two stages of 32 keys and values.
                let (d, dv, kt, st) = (128, 128, 32, 2);
                let function = m.function("attention_flash_f32_d128")?;
                let shared = u32_of(2 * ((64 + st * kt) * (d + 8) + st * kt * (dv + 8)))?;
                function.allow_shared(shared)?;
                Ok::<_, tensmath_cuda::Error>(FlashKernel { d, dv, warps: 4, rows: 64, function, shared })
            })
            .transpose()?;
        let qsa = (flash_module.as_ref())
            .map(|m| {
                let attention = m.function("attention_flash_d256_kept")?;
                // flash<256, 256, 16, 2>: 64 rows of Q and two stages of 16 keys and values.
                let shared = 2 * (64 + 2 * 16 + 2 * 16) * (256 + 8);
                attention.allow_shared(shared)?;
                let (round, pool, choose) =
                    (m.function("qsa_round")?, m.function("qsa_pool")?, m.function("qsa_choose")?);
                Ok::<_, tensmath_cuda::Error>(QsaKernels { round, pool, choose, attention, shared })
            })
            .transpose()?;
        // And this one: an older GPU's fast mode computes the gated delta rule as the exact mode does.
        let delta_chunked = match backend.load_module(DELTA_PTX).ok() {
            Some(m) => {
                let f = m.function("gated_delta_chunked")?;
                f.allow_shared(DELTA_SHARED_BYTES)?;
                Some(f)
            }
            None => None,
        };
        // And this one: an older GPU's fast mode runs a vision tower as the exact mode does.
        let vision_fast = (backend.load_module(VISION_FAST_PTX))
            .and_then(|m| vision::FastKernels::load(&m))
            .inspect_err(|e| log::info!("this GPU does not take the fast kernels for pictures, computed exactly ({e})"))
            .ok();
        Ok(GraphKernels {
            flash,
            flash_latent,
            latent_part,
            flash_f32,
            qsa,
            vision_fast,
            delta_chunked,
            vision_layer_norm: f("vision_layer_norm")?,
            vision_add_bias: f("vision_add_bias")?,
            vision_clamp: f("vision_clamp")?,
            vision_clamp_in_place: f("vision_clamp_in_place")?,
            vision_gelu_tanh: f("vision_gelu_tanh")?,
            geglu_erf: f("geglu_erf")?,
            vision_gelu_exact: f("vision_gelu_exact")?,
            vision_by_head: f("vision_by_head")?,
            vision_scores: f("vision_scores")?,
            vision_lanes: f("vision_lanes")?,
            vision_scores_tail: f("vision_scores_tail")?,
            vision_softmax: f("vision_softmax")?,
            vision_values: f("vision_values")?,
            ink_mix: f("ink_mix")?,
            ink_clip: f("ink_clip")?,
            ink_conv: f("ink_conv")?,
            ink_control: f("ink_control")?,
            ink_bias: f("ink_bias")?,
            top_maxima: f("top_maxima")?,
            top_select: f("top_select")?,
            top_collect: f("top_collect")?,
            kv_store_quant: f("kv_store_quant")?,
            kv_rotate_store: f("kv_rotate_store")?,
            kv_dequant_half: f("kv_dequant_half")?,
            attention_scores: f("attention_scores")?,
            attention_scores_tiled: f("attention_scores_tiled")?,
            attention_softmax: f("attention_softmax")?,
            attention_values_lanes: f("attention_values_lanes")?,
            attention_scores_keys: [
                f("attention_scores_keys_1")?,
                f("attention_scores_keys_2")?,
                f("attention_scores_keys_4")?,
            ],
            attention_values_lanes_4: f("attention_values_lanes_4")?,
            attention_values_block: [f("attention_values_block_2_8_64")?, f("attention_values_block_1_16_64")?],
            attention_softmax_rows: f("attention_softmax_rows")?,
            attention_decode_part: [
                [f("attention_decode_part_d32")?, f("attention_decode_part_d64")?, f("attention_decode_part_d128")?],
                [
                    f("attention_decode_part_d32_q8_0")?,
                    f("attention_decode_part_d64_q8_0")?,
                    f("attention_decode_part_d128_q8_0")?,
                ],
                [
                    f("attention_decode_part_d32_q4_0")?,
                    f("attention_decode_part_d64_q4_0")?,
                    f("attention_decode_part_d128_q4_0")?,
                ],
            ],
            attention_decode_combine: f("attention_decode_combine")?,
            attention_decode_group4: [
                [f("attention_decode_group4_d64")?, f("attention_decode_group4_d128")?],
                [f("attention_decode_group4_d64_q8_0")?, f("attention_decode_group4_d128_q8_0")?],
                [f("attention_decode_group4_d64_q4_0")?, f("attention_decode_group4_d128_q4_0")?],
            ],
            attention_decode_group3: [
                [f("attention_decode_group3_d64")?, f("attention_decode_group3_d128")?],
                [f("attention_decode_group3_d64_q8_0")?, f("attention_decode_group3_d128_q8_0")?],
                [f("attention_decode_group3_d64_q4_0")?, f("attention_decode_group3_d128_q4_0")?],
            ],
            attention_decode_group2: [
                [f("attention_decode_group2_d64")?, f("attention_decode_group2_d128")?],
                [f("attention_decode_group2_d64_q8_0")?, f("attention_decode_group2_d128_q8_0")?],
                [f("attention_decode_group2_d64_q4_0")?, f("attention_decode_group2_d128_q4_0")?],
            ],
            attention_decode_wide: [
                [f("attention_decode_wide_d256")?, f("attention_decode_wide_d512")?],
                [f("attention_decode_wide_d256_q8_0")?, f("attention_decode_wide_d512_q8_0")?],
                [f("attention_decode_wide_d256_q4_0")?, f("attention_decode_wide_d512_q4_0")?],
            ],
            attention_decode_group: [
                [f("attention_decode_group_d64")?, f("attention_decode_group_d128")?],
                [f("attention_decode_group_d64_q8_0")?, f("attention_decode_group_d128_q8_0")?],
                [f("attention_decode_group_d64_q4_0")?, f("attention_decode_group_d128_q4_0")?],
            ],
            attention_lanes_queries: f("attention_lanes_queries")?,
            attention_lanes_keys: f("attention_lanes_keys")?,
            head_gate: f("head_gate")?,
            bias_silu: f("bias_silu")?,
            hc_combine: f("hc_combine")?,
            hc_split: f("hc_split")?,
            hc_gate_mean: f("hc_gate_mean")?,
            ple_gate: f("ple_gate")?,
            ple_conv: f("ple_conv")?,
            silu_inplace: f("silu_inplace")?,
            relu_sqr: f("relu_sqr")?,
            relu_sqr_clamped: f("relu_sqr_clamped")?,
            streams_read: f("streams_read")?,
            streams_write: f("streams_write")?,
            delta_product_gates: f("delta_product_gates")?,
            delta_product: f("delta_product")?,
            mamba2_scan: f("mamba2_scan")?,
            mamba2_scan_held: f("mamba2_scan_held")?,
            gather_rows: f("gather_rows")?,
            moe_combine: f("moe_combine")?,
            moe_route: f("moe_route")?,
            ssm_gates: f("ssm_gates")?,
            ssm_conv: f("ssm_conv")?,
            ssm_conv_tokens: f("ssm_conv_tokens")?,
            ssm_conv_keep: f("ssm_conv_keep")?,
            ssm_conv_history: f("ssm_conv_history")?,
            gated_delta: f("gated_delta")?,
            gated_delta_kda: f("gated_delta_kda")?,
            gated_delta_kda_128: f("gated_delta_kda_128")?,
            gated_delta_kda_128_shared: f("gated_delta_kda_128_shared")?,
            kda_gates: f("kda_gates")?,
            gated_delta_128: f("gated_delta_128")?,
            gated_delta_128_shared: f("gated_delta_128_shared")?,
        })
    }
}

/// The exact order's scores: `kq_scale * dot(q, k)` of every token's heads with the cached tokens of its run, `stride`
/// apart, as `attention_softmax` reads them: each dot product dot.rs's, whichever kernel computes it. `cached` is the end
/// of the longest run, and `bounds` holds each token's (lo, hi).
#[allow(clippy::too_many_arguments)]
fn attention_scores_into(
    gpu: &Gpu,
    (q, q_at): (&GpuBuffer, usize),
    kc: &GpuBuffer,
    (bounds, bounds_at): (&GpuBuffer, usize),
    scores: &mut GpuBuffer,
    (n, n_head, n_head_kv, d): (usize, usize, usize, usize),
    kq_scale: f32,
    cached: usize,
    stride: usize,
) -> Result<()> {
    // Prompts: the scores in tiles of tokens by cached tokens (`attention_scores_tiled`).
    let group = n_head / n_head_kv;
    const TILED_FROM: usize = 16;
    const SCORE_TILE_Q: usize = 16;
    const SCORE_TILE_K: usize = 32;
    #[cfg(test)]
    let exact_off = tests::SCORES_EXACT_OFF.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let exact_off = false;
    if let Some(exact) = gpu.exact().filter(|_| n >= TILED_FROM && d.is_multiple_of(32) && !exact_off) {
        // As products of exact.cu: the queries and keys first in lane order, grouped by KV head. Heads of
        // at most 128 values go to `attention_scores_stream` (lane order 8, no padding); longer ones to
        // `attention_scores_exact` (lane order 4), padded to whole groups of 128 (forward.cu says why the
        // padding changes no sum).
        let streamed = d <= 128;
        let order: usize = if streamed { 8 } else { 4 };
        let dp = if streamed { d } else { d.next_multiple_of(128) };
        let mut ql = gpu.scratch(n * n_head * dp)?;
        let mut kl = gpu.scratch(cached * n_head_kv * dp)?;
        let mut arguments = [
            KernelArg::InAt(q, 4 * q_at),
            KernelArg::Out(ql.buffer_mut()),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(dp)?),
            KernelArg::U32(u32_of(order)?),
        ];
        // SAFETY: attention_lanes_queries(const float* q, float* out, u32 n, u32 n_head, u32 n_head_kv, u32 d,
        // u32 dp, u32 order), a thread per value of out: it reads n tokens of n_head heads of d floats of q
        // (inside, checked above) and writes n * n_head * dp floats, which `ql` holds.
        unsafe {
            kernels_of(gpu)?.attention_lanes_queries.launch(grid(n * n_head * dp)?, [BLOCK, 1, 1], &mut arguments)
        }?;
        let mut arguments = [
            KernelArg::In(kc),
            KernelArg::Out(kl.buffer_mut()),
            KernelArg::U32(u32_of(cached)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(dp)?),
            KernelArg::U32(u32_of(order)?),
        ];
        // SAFETY: attention_lanes_keys(const u16* kc, float* out, u32 keys, u32 n_head_kv, u32 d, u32 dp, u32
        // order), a thread per value of out: it reads `cached` keys of kvw halves of kc (inside, checked above)
        // and writes cached * n_head_kv * dp floats, which `kl` holds.
        unsafe {
            kernels_of(gpu)?.attention_lanes_keys.launch(grid(cached * n_head_kv * dp)?, [BLOCK, 1, 1], &mut arguments)
        }?;
        let mut arguments = [
            KernelArg::In(kl.buffer()),
            KernelArg::In(ql.buffer()),
            KernelArg::InAt(bounds, 4 * bounds_at),
            KernelArg::Out(scores),
            KernelArg::U32(u32_of(dp)?),
            KernelArg::U32(u32_of(cached)?),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(group)?),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::F32(kq_scale),
            KernelArg::U64(stride as u64),
        ];
        if streamed {
            let grid = [
                u32_of((n * group).div_ceil(32))?,
                u32_of(cached.div_ceil(tensmath_cuda::STREAM_KEY_SPAN))?,
                u32_of(n_head_kv)?,
            ];
            let kernel = &exact.attention_stream;
            // SAFETY: attention_scores_stream(the arguments of attention_scores_exact, with dp = d, a multiple
            // of 32, at most 128), blocks of 256 threads, STREAM_SHARED_BYTES of dynamic shared
            // memory (allowed when the module was loaded), grid (ceil(n * g / 32), ceil(keys / KEY_SPAN),
            // n_head_kv): it reads and writes what attention_scores_exact does (below); its 16-byte copies
            // start at multiples of 4 floats (d is a multiple of 32) of buffers the driver aligned.
            unsafe {
                kernel.launch_with_shared(grid, [256, 1, 1], tensmath_cuda::STREAM_SHARED_BYTES, &mut arguments)
            }?;
        } else {
            let tiles = tensmath_cuda::EXACT_WIDE;
            let grid =
                [u32_of((n * group).div_ceil(tiles.tokens))?, u32_of(cached.div_ceil(tiles.rows))?, u32_of(n_head_kv)?];
            // SAFETY: attention_scores_exact(const float* kl, const float* ql, const u32* range, float* scores,
            // u32 dp, u32 keys, u32 n, u32 g, u32 n_head, float kq_scale, u64 stride), the shape of
            // linear_exact_f32_wide (EXACT_WIDE: blocks of its threads, its shared memory, allowed when the
            // module was loaded), grid (ceil(n * g / 32), ceil(keys / 32), n_head_kv): block z reads `keys`
            // rows of dp floats of kl and n * g of ql from KV head z's part (both written above, 16-byte
            // aligned starts: dp is a multiple of 128), 2 * n u32 of range (the caller promises that `bounds`
            // holds `ranges`), and writes, for lo <= key < hi, the score of (token, head) at key - lo <
            // stride, inside the n * n_head * stride floats of `scores`.
            unsafe {
                exact.attention.launch_with_shared(grid, [tiles.threads, 1, 1], tiles.shared_bytes(), &mut arguments)
            }?;
        }
    } else if n >= TILED_FROM && d.is_multiple_of(8) {
        let mut score_arguments = [
            KernelArg::InAt(q, 4 * q_at),
            KernelArg::In(kc),
            KernelArg::InAt(bounds, 4 * bounds_at),
            KernelArg::Out(scores),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::F32(kq_scale),
            KernelArg::U64(stride as u64),
        ];
        // SAFETY: attention_scores_tiled(const float* q, const u16* kc, const u32* range, float* scores, u32
        // n, u32 n_head, u32 n_head_kv, u32 d, float kq_scale, u64 stride), blocks of 128 threads, grid
        // (ceil(n / 16), n_head, ceil(cached / 32)): it reads n tokens of n_head heads of d floats of q,
        // cached tokens below the largest hi of kc, kvw halves each (both inside, checked above; 16-byte
        // pieces, aligned since d is a multiple of 8), and 2 * n u32 of range (the caller promises that
        // `bounds` holds `ranges`), and writes the hi - lo <= stride scores of each (token, head), stride
        // apart, inside the n * n_head * stride floats of `scores`.
        unsafe {
            kernels_of(gpu)?.attention_scores_tiled.launch(
                [u32_of(n.div_ceil(SCORE_TILE_Q))?, u32_of(n_head)?, u32_of(cached.div_ceil(SCORE_TILE_K))?],
                [128, 1, 1],
                &mut score_arguments,
            )
        }?;
    } else if d.is_multiple_of(32) && d > 128 {
        // The scores of a few tokens, a warp per cached key (`attention_scores_keys_<hg>`), each for hg of the
        // group's query heads: four where the group divides by four, else two or one.
        // DECISION: for heads of more than 128 values, where a thread per key left the GPU waiting on long dot
        // products: a warp per key takes the scores of latent attention's heads of 576 about a quarter faster
        // and generation a few percent; heads of 192 generate about 10% faster after 4,000 tokens, and heads of
        // 256 the same. For smaller heads a thread per key is as fast or faster (a warp's shuffles cost more than
        // a short dot product): the same for heads of 128, about 20% faster for heads of 64.
        const KEY_WARPS: usize = 4;
        const KEYS_PER_WARP: usize = 2;
        let hg = [4, 2, 1].into_iter().find(|&h| group.is_multiple_of(h)).unwrap_or(1);
        let mut score_arguments = [
            KernelArg::InAt(q, 4 * q_at),
            KernelArg::In(kc),
            KernelArg::InAt(bounds, 4 * bounds_at),
            KernelArg::Out(scores),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::F32(kq_scale),
            KernelArg::U64(stride as u64),
        ];
        let grid = [u32_of(n * n_head_kv * (group / hg))?, u32_of(stride.div_ceil(KEY_WARPS * KEYS_PER_WARP))?, 1];
        // SAFETY: attention_scores_keys_<hg>(const float* q, const u16* kc, const u32* range, float* scores, u32
        // n_head, u32 n_head_kv, u32 d, float kq_scale, u64 stride), blocks of 32 * KEY_WARPS threads, grid (n *
        // n_head_kv * group / hg, ceil(stride / (KEY_WARPS * KEYS_PER_WARP))), hg dividing the group, d a
        // multiple of 32 and at most MAX_HEAD (checked above): it reads n tokens of n_head heads of d floats of
        // q, cached tokens below the largest hi of kc (inside, checked above), 2 * n u32 of range (the caller
        // promises that `bounds` holds `ranges`), and writes the hi - lo <= stride scores of each (token, head),
        // stride apart, inside the n * n_head * stride floats of `scores`.
        unsafe {
            kernels_of(gpu)?.attention_scores_keys[match hg {
                1 => 0,
                2 => 1,
                _ => 2,
            }]
            .launch(grid, [32 * KEY_WARPS as u32, 1, 1], &mut score_arguments)
        }?;
    } else {
        // The scores first, a thread per cached token and kv head (SCORE_TOKENS of forward.cu per block),
        // each for `heads` of the group's query heads, whose queries a block holds in shared memory
        // (SCORE_QUERIES): as many as fit, the whole group if it does, so that each key is read once, unless
        // that leaves fewer than BUSY blocks to share out over the GPU, as for one token after a short
        // conversation.
        const SCORE_TOKENS: usize = 128;
        const SCORE_QUERIES: usize = 4096;
        const BUSY: usize = 64;
        let slices = stride.div_ceil(SCORE_TOKENS);
        let blocks = |heads: usize| n * n_head_kv * (group / heads) * slices;
        let fits = |h: &usize| group.is_multiple_of(*h) && h * d <= SCORE_QUERIES;
        let heads = (1..=group).rev().filter(fits).find(|&h| blocks(h) >= BUSY).unwrap_or(1);
        if !d.is_multiple_of(8) || heads * d > SCORE_QUERIES {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("attention of {group} query heads per key head of {d} values on the GPU"),
            });
        }
        let mut score_arguments = [
            KernelArg::InAt(q, 4 * q_at),
            KernelArg::In(kc),
            KernelArg::InAt(bounds, 4 * bounds_at),
            KernelArg::Out(scores),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::F32(kq_scale),
            KernelArg::U64(stride as u64),
        ];
        // SAFETY: attention_scores(const float* q, const u16* kc, const u32* range, float* scores, u32 n_head,
        // u32 n_head_kv, u32 d, u32 heads, float kq_scale, u64 stride), blocks of SCORE_TOKENS threads, grid (n,
        // n_head_kv * group / heads, ceil(stride / SCORE_TOKENS)), heads dividing the group: it reads n tokens of n_head heads of d floats of q, cached tokens below
        // the largest hi of kc, kvw halves each (both inside, checked above; 16-byte pieces, aligned since d is a
        // multiple of 8), and 2 * n u32 of range (the caller promises that `bounds` holds `ranges`), and writes
        // the hi - lo <= stride scores of each (token, head), stride apart, inside the n * n_head * stride floats
        // of `scores`; heads * d <= SCORE_QUERIES, the size of its shared copy of the queries (checked above).
        unsafe {
            kernels_of(gpu)?.attention_scores.launch(
                [u32_of(n)?, u32_of(n_head_kv * (group / heads))?, u32_of(slices)?],
                [SCORE_TOKENS as u32, 1, 1],
                &mut score_arguments,
            )
        }?;
    }
    Ok(())
}

/// The kernels of qwen4exp's sparse attention, or an error where this GPU has none.
fn qsa_of(kernels: &GraphKernels) -> Result<&QsaKernels> {
    kernels.qsa.as_ref().ok_or_else(|| Error::Unsupported {
        path: Default::default(),
        detail: "no tensor-core kernels for sparse attention on this GPU".into(),
    })
}

impl GraphGpu for Gpu {
    fn decode_rows(&self, m: &crate::kernels::Matrix, ids: &[u32], dst: &mut GpuBuffer, at: usize) -> Result<()> {
        let count = ids.len() * m.cols();
        if !self.decodes(m.dtype, count) {
            return Ok(self.upload_f32(&crate::kernels::rows(m, ids)?, dst, at)?);
        }
        Ok(self.decode_stored(m.dtype, &crate::kernels::stored_rows(m, ids)?, count, dst, at)?)
    }

    fn flash_takes(&self, d: usize) -> bool {
        kernels_of(self).is_ok_and(|k| k.flash.iter().any(|f| f.d == d))
    }

    fn latent_flash_takes(&self, d: usize, dv: usize) -> bool {
        kernels_of(self).is_ok_and(|k| k.flash_latent.iter().any(|(v, f)| (f.d, *v) == (d, dv)))
    }

    fn latent_flash(
        &self,
        q: &GpuBuffer,
        kc: &GpuBuffer,
        vc: &GpuBuffer,
        ranges: &[(usize, usize)],
        bounds: &GpuBuffer,
        bounds_at: usize,
        out: &mut GpuBuffer,
        (n_head, n_head_kv): (usize, usize),
        (d, dv): (usize, usize),
        kq_scale: f32,
    ) -> Result<()> {
        let graph = kernels_of(self)?;
        let Some((_, kernel)) = graph.flash_latent.iter().find(|(v, f)| (f.d, *v) == (d, dv)) else {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("no kernel for latent attention of rows of {d} and values of {dv}"),
            });
        };
        assert!(n_head_kv > 0 && n_head.is_multiple_of(n_head_kv), "query heads share key heads evenly");
        let n = ranges.len();
        if n * n_head == 0 {
            return Ok(());
        }
        let cached = ranges.iter().map(|&(_, hi)| hi).max().unwrap_or(0);
        need(q, 0, n * n_head * d, 4)?;
        need(out, 0, n * n_head * dv, 4)?;
        need(kc, 0, cached * n_head_kv * d, 2)?;
        need(vc, 0, cached * n_head_kv * d, 2)?;
        need(bounds, bounds_at, 2 * n, 4)?;
        let no_sinks = self.scratch(1)?;
        if n < FLASH_FROM && d == 576 && n_head_kv == 1 {
            // A few tokens: the keys in spans, then the spans merged (`attention_decode_combine`).
            let part_kernel = graph.latent_part.as_ref().expect("loaded with flash_latent");
            let (units, longest) = (n * n_head, ranges.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0));
            let first = ranges.iter().map(|&(lo, _)| lo).min().unwrap_or(0);
            let reach = (cached - first.min(cached)).max(longest).max(1);
            let rows = units.div_ceil(32);
            // DECISION: a block a multiprocessor. GLM-4.7-Flash after 3,857 and 7,217 tokens on an RTX 5060 Ti (36), tokens a second
            // written: 75.8 and 71.4; two blocks each 70.5; three 66.3; three quarters as many 75.9 and 70.8, half 74.5 and 69.5.
            let blocks = self.multiprocessors().div_ceil(rows).max(1);
            let span = reach.div_ceil(blocks).next_multiple_of(16).max(32);
            let parts = reach.div_ceil(span);
            let mut partial = self.scratch(units * parts * (dv + 2))?;
            let mut arguments = [
                KernelArg::In(q),
                KernelArg::In(kc),
                KernelArg::In(vc),
                KernelArg::InAt(bounds, 4 * bounds_at),
                KernelArg::Out(partial.buffer_mut()),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(n_head)?),
                KernelArg::U32(1),
                KernelArg::F32(kq_scale * std::f32::consts::LOG2_E),
                KernelArg::U32(u32_of(parts)?),
                KernelArg::U32(u32_of(span)?),
            ];
            // SAFETY: attention_flash_part_d576_v512(const float* q, const u16* kc, const u16* vc, const u32* range, float* part,
            // u32 n, u32 n_head, u32 n_head_kv, float scale2, u32 parts, u32 span), 128 threads, LATENT_PART_SHARED bytes of
            // shared memory, grid (ceil(units / 32), 1, parts): it reads what `launch_flash`'s kernels read (checked above; not vc)
            // and writes units * parts rows of dv + 2 floats, the size of `partial`. A block's spans cover its rows' keys, which
            // lie within `reach` of the least `lo`.
            unsafe {
                part_kernel.launch_with_shared(
                    [u32_of(rows)?, 1, u32_of(parts)?],
                    [128, 1, 1],
                    LATENT_PART_SHARED,
                    &mut arguments,
                )
            }?;
            let mut arguments = [
                KernelArg::In(partial.buffer()),
                KernelArg::Out(out),
                KernelArg::U32(u32_of(n_head)?),
                KernelArg::U32(u32_of(dv)?),
                KernelArg::U32(u32_of(parts)?),
                KernelArg::In(no_sinks.buffer()),
                KernelArg::U32(0),
            ];
            // SAFETY: attention_decode_combine (as in `Gpu::attention`), a block of 32 threads a unit: it reads the rows just
            // written and writes units * dv floats of out (inside, checked above).
            unsafe { graph.attention_decode_combine.launch([u32_of(units)?, 1, 1], [32, 1, 1], &mut arguments) }?;
            return Ok(());
        }
        // SAFETY: `launch_flash`'s, with output rows of dv values: q, kc and vc hold rows of d and `out` n * n_head * dv floats
        // (checked above), and the caller promises that `bounds` holds `ranges`.
        unsafe {
            launch_flash(
                kernel,
                q,
                kc,
                vc,
                bounds,
                out,
                (0, bounds_at, 0),
                n,
                n_head,
                n_head_kv,
                kq_scale,
                no_sinks.buffer(),
                0,
            )
        }
    }

    fn ple_gate(
        &self,
        key: &GpuBuffer,
        query: &GpuBuffer,
        value: &GpuBuffer,
        gated: &mut GpuBuffer,
        n: usize,
        (hc, d): (usize, usize),
    ) -> Result<()> {
        assert!(hc > 0 && d > 0, "streams of values");
        for streams in [key, query, &*gated] {
            need(streams, 0, n * hc * d, 4)?;
        }
        need(value, 0, n * d, 4)?;
        if n == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(key),
            KernelArg::In(query),
            KernelArg::In(value),
            KernelArg::Out(gated),
            KernelArg::U32(u32_of(hc)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::F32(1.0 / (d as f32).sqrt()),
        ];
        // SAFETY: ple_gate(const float* key, const float* query, const float* value, float* gated, u32 hc, u32 d, float scale), a
        // block of 128 threads for each of the n * hc streams: it reads and writes that stream's d values of key, query and
        // gated, and its token's d of value (inside, checked above).
        unsafe { kernels_of(self)?.ple_gate.launch([u32_of(n * hc)?, 1, 1], [128, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn ple_conv(
        &self,
        full: &GpuBuffer,
        gated: &GpuBuffer,
        conv: &GpuVec,
        r: &mut GpuBuffer,
        n: usize,
        width: usize,
        (taps, apart): (usize, usize),
    ) -> Result<()> {
        let hist = taps.saturating_sub(1) * apart;
        need(full, 0, (hist + n) * width, 4)?;
        need(gated, 0, n * width, 4)?;
        need(r, 0, n * width, 4)?;
        assert_eq!(conv.len(), width * taps, "a tap for every channel");
        if n * width == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(full),
            KernelArg::In(gated),
            KernelArg::In(conv.buffer()),
            KernelArg::Out(r),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(u32_of(taps)?),
            KernelArg::U32(u32_of(apart)?),
            KernelArg::U32(u32_of(hist)?),
            KernelArg::U64((n * width) as u64),
        ];
        // SAFETY: ple_conv(const float* full, const float* gated, const float* conv, float* r, u32 width, u32 taps, u32 apart, u32
        // hist, u64 count) touches n * width values of gated and r, width * taps of conv, and rows hist - (taps - 1) apart = 0 to
        // hist + n - 1 of full (inside, checked above).
        unsafe { kernels_of(self)?.ple_conv.launch(grid(n * width)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn qsa_takes(&self) -> bool {
        kernels_of(self).is_ok_and(|k| k.qsa.is_some())
    }

    fn qsa_pool(
        &self,
        raw: &mut GpuBuffer,
        (at, count): (usize, usize),
        from: usize,
        out: &mut GpuBuffer,
        blocks: usize,
        d: usize,
    ) -> Result<()> {
        let graph = kernels_of(self)?;
        let kernels = qsa_of(&graph)?;
        need(raw, at, count, 4)?;
        need(raw, from, 4 * blocks * d, 4)?;
        need(out, 0, blocks * d, 4)?;
        if count > 0 {
            let mut arguments = [KernelArg::OutAt(raw, 4 * at), KernelArg::U64(count as u64)];
            // SAFETY: qsa_round(float* x, u64 count) reads and writes `count` floats of raw from `at` (inside, checked above).
            unsafe { kernels.round.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        }
        if blocks > 0 {
            let mut arguments = [
                KernelArg::InAt(raw, 4 * from),
                KernelArg::Out(out),
                KernelArg::U32(u32_of(d)?),
                KernelArg::U64((blocks * d) as u64),
            ];
            // SAFETY: qsa_pool(const float* raw, float* out, u32 d, u64 count) reads 4 * count floats of raw from `from` and writes
            // `count` of out (inside, checked above).
            unsafe { kernels.pool.launch(grid(blocks * d)?, [BLOCK, 1, 1], &mut arguments) }?;
        }
        Ok(())
    }

    fn qsa_choose(
        &self,
        q: &GpuBuffer,
        pooled: &GpuBuffer,
        n: usize,
        first: usize,
        (heads, d): (usize, usize),
        top: usize,
        scale: f32,
        words: usize,
    ) -> Result<PooledBuffer> {
        let graph = kernels_of(self)?;
        let kernels = qsa_of(&graph)?;
        let seen = (first + n) / 4;
        assert!(
            words > seen / 32 && d.is_multiple_of(32) && top > 0,
            "a bit for every block, and rows for a warp's lanes"
        );
        need(q, 0, n * heads * d, 4)?;
        need(pooled, 0, seen * d, 2)?;
        let mut keep = self.scratch(n * words)?;
        let width = seen.max(1);
        let at_once = (QSA_SCORES_BYTES / (4 * width)).clamp(1, n.max(1));
        let mut scores = self.scratch(at_once * width)?;
        for t0 in (0..n).step_by(at_once) {
            let mut arguments = [
                KernelArg::InAt(q, 4 * t0 * heads * d),
                KernelArg::In(pooled),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::OutAt(keep.buffer_mut(), 4 * t0 * words),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::U32(u32_of(d)?),
                KernelArg::U32(u32_of(first + t0)?),
                KernelArg::U32(u32_of(top)?),
                KernelArg::F32(scale),
                KernelArg::U32(u32_of(width)?),
                KernelArg::U32(u32_of(words)?),
            ];
            let tokens = at_once.min(n - t0);
            // SAFETY: qsa_choose(const float* q, const u16* pooled, float* scores, u32* keep, u32 heads, u32 d, u32 first, u32 top,
            // float scale, u32 width, u32 words), a block of QSA_THREADS a token: token t reads heads * d floats of q and the
            // (first + t + 1) / 4 <= seen first rows of pooled (inside, checked above), and writes at most `width` floats of its
            // row of scores and `words` u32 of its row of keep (the sizes they were taken with).
            unsafe { kernels.choose.launch([u32_of(tokens)?, 1, 1], [QSA_THREADS, 1, 1], &mut arguments) }?;
        }
        Ok(keep)
    }

    fn attention_kept(
        &self,
        q: &GpuBuffer,
        kc: &GpuBuffer,
        vc: &GpuBuffer,
        ranges: &[(usize, usize)],
        (bounds, bounds_at): (&GpuBuffer, usize),
        out: &mut GpuBuffer,
        (n_head, n_head_kv): (usize, usize),
        kq_scale: f32,
        (keep, words): (&GpuBuffer, usize),
    ) -> Result<()> {
        let graph = kernels_of(self)?;
        let kernels = qsa_of(&graph)?;
        assert!(n_head_kv > 0 && n_head.is_multiple_of(n_head_kv), "query heads share key heads evenly");
        let (d, n, cached) = (256, ranges.len(), ranges.iter().map(|&(_, hi)| hi).max().unwrap_or(0));
        if n * n_head == 0 {
            return Ok(());
        }
        need(q, 0, n * n_head * d, 4)?;
        need(out, 0, n * n_head * d, 4)?;
        need(kc, 0, cached * n_head_kv * d, 2)?;
        need(vc, 0, cached * n_head_kv * d, 2)?;
        need(bounds, bounds_at, 2 * n, 4)?;
        need(keep, 0, n * words, 4)?;
        // A tile of 16 keys reads the bits of its 4 blocks from the word of its first, which holds them all.
        assert!(32 * words >= cached.div_ceil(16) * 4, "a bit for every block of every tile");
        let mut arguments = [
            KernelArg::In(q),
            KernelArg::In(kc),
            KernelArg::In(vc),
            KernelArg::InAt(bounds, 4 * bounds_at),
            KernelArg::Out(out),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::F32(kq_scale * std::f32::consts::LOG2_E),
            KernelArg::In(keep),
            KernelArg::U32(u32_of(words)?),
        ];
        let rows = (n * n_head / n_head_kv).div_ceil(64);
        // SAFETY: attention_flash_d256_kept(const float* q, const u16* kc, const u16* vc, const u32* range, float* out, u32 n, u32
        // n_head, u32 n_head_kv, float scale2, const u32* keep, u32 words): `launch_flash`'s kernel for heads of 256, which reads
        // and writes what that does (checked above; the caller promises that `bounds` holds `ranges`), and a row of `words` u32
        // of keep a token, below the word of its last tile (checked above).
        unsafe {
            kernels.attention.launch_with_shared(
                [u32_of(rows)?, u32_of(n_head_kv)?, 1],
                [128, 1, 1],
                kernels.shared,
                &mut arguments,
            )
        }?;
        Ok(())
    }

    fn new_kv(
        &self,
        widths: &[usize],
        capacities: &[usize],
        recurrent: Option<(&[bool], usize, usize, bool)>,
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    ) -> Result<Option<GpuKv>> {
        let layers = widths.len();
        // (K bytes, V bytes, convolution bytes, matrices bytes) of layer il. A layer with a recurrent state has no K
        // and V, unless `recurrent`'s last flag says its layers keep both (inkling2_loop's slots).
        let sizes = |il: usize| -> (usize, usize, usize, usize) {
            let capacity = capacities[il];
            let (k, v) = (types.0.row_bytes(widths[il]) * capacity, types.1.row_bytes(widths[il]) * capacity);
            match recurrent {
                Some((marks, conv, matrices, true)) if marks[il] => (k, v, 4 * conv, 4 * matrices),
                Some((marks, conv, matrices, false)) if marks[il] => (0, 0, 4 * conv, 4 * matrices),
                _ => (k, v, 0, 0),
            }
        };
        let total: u64 = (0..layers).map(&sizes).map(|(k, v, c, m)| (k + v + c + m) as u64).sum();
        let Ok(reservation) = self.budget().try_reserve(total) else { return Ok(None) };
        let allocate = |bytes: usize| -> Result<Option<GpuBuffer>> {
            match self.device().allocate_zeroed(bytes) {
                Ok(buffer) => Ok(Some(buffer)),
                Err(tensmath_cuda::Error::OutOfMemory { .. }) => Ok(None),
                Err(error) => Err(error.into()),
            }
        };
        // Every layer's buffers, or None where the GPU ran out of memory part-way.
        let attempt = || -> Result<Option<[Vec<GpuBuffer>; 4]>> {
            let (mut k, mut v, mut conv, mut matrices) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for il in 0..layers {
                let (kb, vb, c, m) = sizes(il);
                for (list, bytes) in [(&mut k, kb), (&mut v, vb), (&mut conv, c), (&mut matrices, m)] {
                    match allocate(bytes)? {
                        Some(buffer) => list.push(buffer),
                        None => return Ok(None),
                    }
                }
            }
            Ok(Some([k, v, conv, matrices]))
        };
        // Within the budget but out of memory: the pools' kept buffers, of the working memory and the copies, may
        // hold the room (as for `Gpu::scratch`). This happens, for example, when the placement's rate measurements
        // have just used a GPU that is almost full.
        let made = match attempt()? {
            Some(made) => made,
            None => {
                log::debug!("out of GPU memory for the KV cache's {} MiB: freeing the kept buffers", total >> 20);
                self.trim_pools();
                match attempt()? {
                    Some(made) => made,
                    None => return Ok(None),
                }
            }
        };
        let [k, v, conv, matrices] = made;
        Ok(Some(GpuKv {
            k,
            v,
            types,
            conv,
            matrices,
            stale: false,
            backend: self.device().clone(),
            budget: self.budget(),
            _reservation: reservation,
            window: None,
            spare: Default::default(),
            within: None,
            made: None,
        }))
    }

    fn top_logits(&self, x: &GpuBuffer, n: usize, count: usize, also: &[u32]) -> Result<Option<TopChoice>> {
        let serves = (1..=TOP_MOST).contains(&count)
            && n >= 256 * TOP_ROWS
            && also.len() <= n
            && also.iter().all(|&id| (id as usize) < n);
        if !serves {
            return Ok(None);
        }
        need(x, 0, n, 4)?;
        let blocks = n.div_ceil(256 * TOP_ROWS);
        let mut maxima = self.scratch(256 * blocks)?;
        let mut state = self.scratch(2 + 2 * TOP_CAP + also.len())?;
        let mut ids = self.scratch(also.len())?;
        if !also.is_empty() {
            let bits: Vec<f32> = also.iter().map(|&id| f32::from_bits(id)).collect();
            self.upload_f32(&bits, ids.buffer_mut(), 0)?;
        }
        let (n_u32, blocks_u32) = (u32_of(n)?, u32_of(blocks)?);
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::U32(n_u32),
            KernelArg::Out(maxima.buffer_mut()),
            KernelArg::U32(TOP_ROWS as u32),
        ];
        // SAFETY: top_maxima(const float* x, u32 n, u32* out, u32 rows), blocks of 256 threads: it reads
        // logits below n, which x holds (checked above), and writes 256 keys per block, which `maxima`
        // holds.
        unsafe { kernels_of(self)?.top_maxima.launch([blocks_u32, 1, 1], [256, 1, 1], &mut arguments) }?;
        let mut arguments = [
            KernelArg::In(maxima.buffer()),
            KernelArg::U32(blocks_u32),
            KernelArg::U32(count as u32),
            KernelArg::Out(state.buffer_mut()),
        ];
        // SAFETY: top_select(const u32* maxima, u32 blocks, u32 k, u32* state), one block of 256 threads: it
        // reads the 256 keys of each block and writes state[0] and state[1]; k is between 1 and 256.
        unsafe { kernels_of(self)?.top_select.launch([1, 1, 1], [256, 1, 1], &mut arguments) }?;
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::U32(n_u32),
            KernelArg::Out(state.buffer_mut()),
            KernelArg::U32(TOP_CAP as u32),
            KernelArg::In(ids.buffer()),
            KernelArg::U32(also.len() as u32),
        ];
        // SAFETY: top_collect(const float* x, u32 n, u32* state, u32 cap, const u32* also, u32 also_count),
        // a thread for every logit (and so for every id of `also`, of which there are no more): it reads
        // logits below n and those of the ids, all below n (checked above), and writes state[1], at most
        // `cap` ids and `cap` values after it, and `also.len()` values after those: what `state` holds.
        unsafe { kernels_of(self)?.top_collect.launch(grid(n)?, [BLOCK, 1, 1], &mut arguments) }?;
        let mut found = vec![0.0f32; 2 + 2 * TOP_CAP + also.len()];
        self.download_f32(state.buffer(), 0, &mut found)?;
        let reached = found[1].to_bits() as usize;
        if reached > TOP_CAP || reached < count {
            return Ok(None);
        }
        let mut best: Vec<(u32, f32)> =
            (0..reached).map(|s| (found[2 + s].to_bits(), found[2 + TOP_CAP + s])).collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        best.truncate(count);
        Ok(Some((best, found[2 + 2 * TOP_CAP..].to_vec())))
    }

    fn kv_store_quant(
        &self,
        src: &GpuBuffer,
        dst: &mut GpuBuffer,
        dst_row: usize,
        rows: usize,
        width: usize,
        ty: crate::model::kv_cache::CacheType,
    ) -> Result<()> {
        let row_bytes = ty.row_bytes(width);
        need(src, 0, rows * width, 4)?;
        need(dst, dst_row * row_bytes, rows * row_bytes, 1)?;
        if rows == 0 {
            return Ok(());
        }
        let mut arguments =
            [
                KernelArg::In(src),
                KernelArg::OutAt(dst, dst_row * row_bytes),
                KernelArg::U64(rows as u64),
                KernelArg::U32(u32::try_from(width).map_err(|_| Error::Unsupported {
                    path: Default::default(),
                    detail: "a cache row too wide".into(),
                })?),
                KernelArg::U32(ty.code()),
            ];
        // SAFETY: kv_store_quant(const float* src, unsigned char* dst, u64 rows, u32 width, u32 type), a thread per block
        // of 32 values: it reads rows * width floats of src and writes rows rows of kv_row_bytes(width, type) bytes of dst
        // (CacheType::row_bytes, the same size; inside, checked above).
        unsafe { kernels_of(self)?.kv_store_quant.launch(grid(rows * width / 32)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn kv_rotate_store(
        &self,
        q: &mut GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        stores: (&mut GpuBuffer, &mut GpuBuffer),
        dst_row: usize,
        rows: usize,
        widths: (usize, usize),
        rotations: (usize, usize),
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
        rope: Option<KvRope<'_>>,
    ) -> Result<()> {
        let ((qw, kvw), (rot_k, rot_v), (kt, vt)) = (widths, rotations, types);
        if let Some(r) = &rope {
            assert!(r.n_rot % 2 == 0 && r.n_rot <= rot_k, "RoPE of whole pairs inside each chunk (a whole head)");
            need(r.cs, r.cs_at, rows * r.n_rot, 4)?;
        }
        let chunk = |n: usize| n.is_power_of_two() && (32..=1024).contains(&n);
        assert!(
            chunk(rot_k) && chunk(rot_v) && rot_v <= rot_k && qw % rot_k == 0 && kvw % rot_k == 0 && kvw % rot_v == 0,
            "chunks of a power of two from 32 to 1,024 that divide the rows"
        );
        let (kd, vd) = stores;
        let (kb, vb) = (kt.row_bytes(kvw), vt.row_bytes(kvw));
        need(q, 0, rows * qw, 4)?;
        need(k, 0, rows * kvw, 4)?;
        need(v, 0, rows * kvw, 4)?;
        need(kd, dst_row * kb, rows * kb, 1)?;
        need(vd, dst_row * vb, rows * vb, 1)?;
        if rows == 0 {
            return Ok(());
        }
        let units = rows * (qw / rot_k + kvw / rot_k + kvw / rot_v);
        let blocks = u32::try_from(units).map_err(|_| Error::Unsupported {
            path: Default::default(),
            detail: "too many chunks for a launch".into(),
        })?;
        let mut arguments = [
            KernelArg::OutAt(q, 0),
            KernelArg::In(k),
            KernelArg::In(v),
            KernelArg::OutAt(kd, dst_row * kb),
            KernelArg::OutAt(vd, dst_row * vb),
            KernelArg::U64(rows as u64),
            KernelArg::U32(qw as u32),
            KernelArg::U32(kvw as u32),
            KernelArg::U32(rot_k as u32),
            KernelArg::U32(rot_v as u32),
            KernelArg::U32(kt.code()),
            KernelArg::U32(vt.code()),
            match &rope {
                Some(r) => KernelArg::InAt(r.cs, 4 * r.cs_at),
                None => KernelArg::In(k),
            },
            KernelArg::U32(rope.as_ref().map_or(0, |r| r.n_rot as u32)),
            KernelArg::U32(u32::from(rope.as_ref().is_some_and(|r| r.neox))),
            KernelArg::U32(u32::from(rope.is_some())),
            KernelArg::F32(rope.as_ref().and_then(|r| r.q_scale).unwrap_or(1.0)),
            KernelArg::U32(u32::from(rope.as_ref().is_some_and(|r| r.q_scale.is_some()))),
        ];
        // SAFETY: kv_rotate_store(float* q, const float* k, const float* v, unsigned char* kd, unsigned char* vd, u64
        // rows, u32 qw, u32 kvw, u32 rot_k, u32 rot_v, u32 type_k, u32 type_v, const float* cs, u32 n_rot, u32 neox, u32
        // rope, float q_scale, u32 has_q_scale), a block of rot_k threads per chunk: it reads and writes rows * qw floats
        // of q, reads rows * kvw floats of k and of v, and writes rows rows of kv_row_bytes(kvw, type) bytes of kd and vd
        // from dst_row (all inside, checked above); with rope it reads rows * n_rot floats of cs from cs_at (checked
        // above), and without it reads none of cs (k, passed in its place, is only a valid address).
        unsafe { kernels_of(self)?.kv_rotate_store.launch([blocks, 1, 1], [rot_k as u32, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn kv_dequant_half(
        &self,
        src: &GpuBuffer,
        first: usize,
        rows: usize,
        width: usize,
        ty: crate::model::kv_cache::CacheType,
    ) -> Result<PooledBuffer> {
        need(src, 0, rows * ty.row_bytes(width), 1)?;
        // Quantised rows are whole blocks of 32 values; the kernel takes 8 a thread.
        assert!(width.is_multiple_of(32), "a quantised cache's rows are whole blocks");
        let first = first.min(rows);
        let count = (rows - first) * width;
        let mut out = self.scratch((rows * width).div_ceil(2).max(1))?;
        if count > 0 {
            let mut arguments = [
                KernelArg::In(src),
                KernelArg::Out(out.buffer_mut()),
                KernelArg::U64(first as u64),
                KernelArg::U64(rows as u64),
                KernelArg::U32(u32::try_from(width).map_err(|_| Error::Unsupported {
                    path: Default::default(),
                    detail: "a cache row too wide".into(),
                })?),
                KernelArg::U32(ty.code()),
            ];
            // SAFETY: kv_dequant_half(const unsigned char* src, u16* dst, u64 first, u64 rows, u32 width, u32 type), a
            // thread per 8 values of rows first .. rows (width a multiple of 32, asserted above): it reads those rows
            // of src (inside, checked above) and writes their halves at the same places of `out` (taken for rows *
            // width / 2 floats), 16 bytes at a time from multiples of 16 bytes of a buffer the pool aligned.
            unsafe { kernels_of(self)?.kv_dequant_half.launch(grid(count / 8)?, [BLOCK, 1, 1], &mut arguments) }?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gather_rows(
        &self,
        src: &GpuBuffer,
        dst: &mut GpuBuffer,
        idx: &GpuBuffer,
        idx_at: usize,
        rows: usize,
        width: usize,
        src_rows: usize,
    ) -> Result<()> {
        need(src, 0, src_rows * width, 4)?;
        need(dst, 0, rows * width, 4)?;
        need(idx, idx_at, rows, 4)?;
        if rows * width == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(src),
            KernelArg::Out(dst),
            KernelArg::InAt(idx, 4 * idx_at),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U64((rows * width) as u64),
        ];
        // SAFETY: gather_rows(const float* src, float* dst, const u32* idx, u32 width, u64 count) writes
        // dst[0 .. rows * width] and reads idx[0 .. rows] and src rows idx[r], all inside the buffers
        // (checked above) as long as every index is below `src_rows`, which the caller promises: the
        // indices are token numbers below n, and src holds n rows.
        unsafe { kernels_of(self)?.gather_rows.launch(grid(rows * width)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_combine(
        &self,
        out: &mut GpuBuffer,
        g: &GpuBuffer,
        table: &GpuBuffer,
        rows_at: usize,
        weights_at: usize,
        n: usize,
        k: usize,
        width: usize,
        bias: Option<(&GpuBuffer, &GpuVec)>,
    ) -> Result<()> {
        need(out, 0, n * width, 4)?;
        need(g, 0, n * k * width, 4)?;
        need(table, rows_at, n * k, 4)?;
        need(table, weights_at, 2 * n * k, 4)?;
        if n * width == 0 {
            return Ok(());
        }
        // A placeholder where there is no bias: the kernel does not read it.
        let (ids, bias_buffer, has_bias) = match bias {
            Some((ids, b)) => {
                need(ids, 0, n * k, 4)?;
                (ids, &b.buffer, 1u32)
            }
            None => (g, g, 0u32),
        };
        let mut arguments = [
            KernelArg::Out(out),
            KernelArg::In(g),
            KernelArg::InAt(table, 4 * rows_at),
            KernelArg::InAt(table, 4 * weights_at),
            KernelArg::InAt(table, 4 * (weights_at + n * k)),
            KernelArg::U32(u32_of(k)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U64((n * width) as u64),
            KernelArg::In(ids),
            KernelArg::In(bias_buffer),
            KernelArg::U32(has_bias),
        ];
        // SAFETY: moe_combine(float* out, const float* g, const u32* rows, const float* w, const float* s,
        // u32 k, u32 width, u64 count, const u32* ids, const float* bias, u32 has_bias) writes out[0 .. n *
        // width], reads n * k rows, weights and scales, and rows of g below n * k (the caller's row numbers
        // index the n * k expert outputs), all inside (checked above); with has_bias, ids of those rows (n * k
        // u32, inside, checked above) and bias at ids[row] * width + j: the callers' ids are experts below the
        // model's count and the bias holds `width` values for each.
        unsafe { kernels_of(self)?.moe_combine.launch(grid(n * width)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_route(
        &self,
        p: &mut GpuBuffer,
        p_at: usize,
        n: usize,
        n_expert: usize,
        k: usize,
        rule: MoeRoute,
        bias: Option<&GpuVec>,
        down_scales: Option<&GpuVec>,
        ids: &mut GpuBuffer,
        ids_at: usize,
        table: &mut GpuBuffer,
        rows_at: usize,
        weights_at: usize,
        floor: f32,
    ) -> Result<()> {
        if rule.n_groups > 64 || (rule.n_groups > 1 && !n_expert.is_multiple_of(rule.n_groups)) {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{n_expert} experts in {} groups on the GPU (at most 64 groups)", rule.n_groups),
            });
        }
        if n_expert > 1024 || k > n_expert {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("{k} of {n_expert} experts on the GPU (at most 1024)"),
            });
        }
        need(p, p_at, n * n_expert, 4)?;
        need(ids, ids_at, n * k, 4)?;
        need(table, rows_at, n * k, 4)?;
        need(table, weights_at, 2 * n * k, 4)?;
        if let Some(b) = bias {
            assert!(b.len >= n_expert, "a selection bias per expert");
        }
        if let Some(s) = down_scales {
            assert!(s.len >= n_expert, "a down scale per expert");
        }
        if n * k == 0 {
            return Ok(());
        }
        // A missing input is a placeholder the kernel does not read.
        let placeholder = self.scratch(1)?;
        let bias_buffer = bias.map_or(placeholder.buffer(), |b| &b.buffer);
        let scales_buffer = down_scales.map_or(placeholder.buffer(), |s| &s.buffer);
        let (has_bias, has_scales) = (u32::from(bias.is_some()), u32::from(down_scales.is_some()));
        let mut arguments = [
            KernelArg::OutAt(p, 4 * p_at),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(n_expert)?),
            KernelArg::U32(u32_of(k)?),
            KernelArg::U32(rule.gating),
            KernelArg::In(bias_buffer),
            KernelArg::U32(has_bias),
            KernelArg::In(scales_buffer),
            KernelArg::U32(has_scales),
            KernelArg::OutAt(ids, 4 * ids_at),
            KernelArg::Out(table),
            KernelArg::U64(rows_at as u64),
            KernelArg::U64(weights_at as u64),
            KernelArg::F32(floor),
            KernelArg::U32(if rule.add_floor { 2 } else { u32::from(rule.renormalise) }),
            KernelArg::F32(rule.weights_scale),
            KernelArg::U32(u32_of(rule.n_groups)?),
            KernelArg::U32(u32_of(rule.n_group_used)?),
        ];
        let threads = u32_of(n_expert.next_multiple_of(32))?;
        // SAFETY: moe_route(float* p, u32 n, u32 n_expert, u32 k, u32 sigmoid_gating, const float* bias, u32
        // has_bias, const float* down_scales, u32 has_scales, u32* ids, float* table, u64 rows_at, u64
        // weights_at, float floor, u32 renormalise, float weights_scale, u32 n_groups, u32 n_group_used), a block
        // per token of a thread per expert in whole warps (n_expert at most 1024; n_groups at most 64, dividing
        // n_expert, checked above): it reads and writes n * n_expert floats of p, writes n * k ids and, in table,
        // n * k values from rows_at and 2 n k from weights_at (all inside, checked above), and reads bias[e] and
        // down_scales[e] for e < n_expert only when flagged (asserted long enough).
        unsafe { kernels_of(self)?.moe_route.launch([u32_of(n)?, 1, 1], [threads, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn head_gate(&self, a: &mut GpuBuffer, g: &GpuBuffer, count: usize, d: usize) -> Result<()> {
        need(a, 0, count, 4)?;
        assert!(d > 0 && count.is_multiple_of(d), "whole heads");
        need(g, 0, count / d, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments =
            [KernelArg::Out(a), KernelArg::In(g), KernelArg::U64(count as u64), KernelArg::U32(u32_of(d)?)];
        // SAFETY: head_gate(float* a, const float* g, u64 count, u32 d) touches a[0 .. count] and
        // g[0 .. count / d], which the buffers hold (checked above); d > 0 (asserted).
        unsafe { kernels_of(self)?.head_gate.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn bias_silu(&self, y: &mut GpuBuffer, b: &GpuVec, width: usize, count: usize) -> Result<()> {
        need(y, 0, count, 4)?;
        assert!(b.len == width && width > 0 && count.is_multiple_of(width), "a bias per column");
        if count == 0 {
            return Ok(());
        }
        let mut arguments =
            [KernelArg::Out(y), KernelArg::In(&b.buffer), KernelArg::U32(u32_of(width)?), KernelArg::U64(count as u64)];
        // SAFETY: bias_silu(float* y, const float* b, u32 width, u64 count) touches y[0 .. count] and b[0 .. width],
        // which the buffers hold (checked above, and b's length asserted).
        unsafe { kernels_of(self)?.bias_silu.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn hc_split(
        &self,
        y: &GpuBuffer,
        lo: &mut GpuBuffer,
        inject: &mut GpuBuffer,
        n: usize,
        (lr, hc): (usize, usize),
        inv: f32,
    ) -> Result<()> {
        assert!(lr > 0 && hc > 0, "values and streams");
        let count = n * (lr + hc);
        need(y, 0, count, 4)?;
        need(lo, 0, n * lr, 4)?;
        need(inject, 0, n * hc, 4)?;
        if n == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(y),
            KernelArg::Out(lo),
            KernelArg::Out(inject),
            KernelArg::U32(u32_of(lr)?),
            KernelArg::U32(u32_of(hc)?),
            KernelArg::F32(inv),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: hc_split(const float* y, float* lo, float* inject, u32 lr, u32 hc, float inv, u64 count) reads y[0 .. count]
        // and writes n rows of lr values of lo and of hc values of inject, which the buffers hold (checked above).
        unsafe { kernels_of(self)?.hc_split.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn hc_gate_mean(
        &self,
        g: &mut GpuBuffer,
        gate: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        (hc, d): (usize, usize),
        inv: f32,
    ) -> Result<()> {
        assert!(hc > 0 && d > 0, "streams of values");
        need(g, 0, n * hc * d, 4)?;
        need(gate, 0, n * hc * d, 4)?;
        need(out, 0, n * d, 4)?;
        if n == 0 {
            return Ok(());
        }
        let count = n * d;
        let mut arguments = [
            KernelArg::In(g),
            KernelArg::In(gate),
            KernelArg::Out(out),
            KernelArg::U32(u32_of(hc)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::F32(inv),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: hc_gate_mean(const float* g, const float* gate, float* out, u32 hc, u32 d, float inv, u64 count) reads
        // count hc values of g and of gate and writes out[0 .. count], which the buffers hold (checked above).
        unsafe { kernels_of(self)?.hc_gate_mean.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn hc_combine(
        &self,
        r: &mut GpuBuffer,
        o: &GpuBuffer,
        inject: &GpuBuffer,
        n: usize,
        hc: usize,
        d: usize,
    ) -> Result<()> {
        assert!(hc > 0 && d > 0, "streams of values");
        need(r, 0, n * hc * d, 4)?;
        need(o, 0, n * d, 4)?;
        need(inject, 0, n * hc, 4)?;
        if n == 0 {
            return Ok(());
        }
        let count = n * hc * d;
        let mut arguments = [
            KernelArg::Out(r),
            KernelArg::In(o),
            KernelArg::In(inject),
            KernelArg::U32(u32_of(hc)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: hc_combine(float* r, const float* o, const float* inject, u32 hc, u32 d, u64 count) touches
        // r[0 .. count], o[0 .. count / hc] and inject[0 .. count / d], which the buffers hold (checked above).
        unsafe { kernels_of(self)?.hc_combine.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn silu_inplace(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        need(x, 0, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::Out(x), KernelArg::U64(count as u64)];
        // SAFETY: silu_inplace(float* x, u64 count) touches x[0 .. count], which the buffer holds (checked above).
        unsafe { kernels_of(self)?.silu_inplace.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn relu_sqr(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        need(x, 0, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::Out(x), KernelArg::U64(count as u64)];
        // SAFETY: relu_sqr(float* x, u64 count) touches x[0 .. count], which the buffer holds (checked above).
        unsafe { kernels_of(self)?.relu_sqr.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba2_scan(
        &self,
        xbc: &GpuBuffer,
        zx: &GpuBuffer,
        dt_bias: &GpuVec,
        a: &GpuVec,
        d: &GpuVec,
        state: &mut GpuBuffer,
        y: &mut GpuBuffer,
        n: usize,
        (heads, p, groups, ns): (usize, usize, usize, usize),
        ch: usize,
        zw: usize,
        dt_at: usize,
        t0: usize,
    ) -> Result<()> {
        let di = heads * p;
        assert!(groups > 0 && heads.is_multiple_of(groups) && p > 0 && ns > 0, "whole groups of heads");
        assert!(ch == di + 2 * groups * ns && dt_at + heads <= zw, "the rows hold x, B, C and dt");
        assert!(dt_bias.len == heads && a.len == heads && d.len == heads, "one value per head");
        need(xbc, 0, (t0 + n) * ch, 4)?;
        need(zx, 0, (t0 + n) * zw, 4)?;
        need(state, 0, di * ns, 4)?;
        need(y, 0, (t0 + n) * di, 4)?;
        if n == 0 {
            return Ok(());
        }
        // A prompt's tokens: the state stays in registers, for the sizes the kernel is made for (rows aligned for loads of four).
        if n >= SCAN_HELD_FROM && (p, ns) == (64, 128) && ch.is_multiple_of(4) {
            let mut arguments = [
                KernelArg::In(xbc),
                KernelArg::In(zx),
                KernelArg::In(&dt_bias.buffer),
                KernelArg::In(&a.buffer),
                KernelArg::In(&d.buffer),
                KernelArg::Out(state),
                KernelArg::Out(y),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::U32(u32_of(groups)?),
                KernelArg::U32(u32_of(ch)?),
                KernelArg::U32(u32_of(zw)?),
                KernelArg::U32(u32_of(dt_at)?),
                KernelArg::U32(u32_of(t0)?),
            ];
            // SAFETY: mamba2_scan_held, a block of 64 threads a head, touches what mamba2_scan does below, for p = 64 and ns = 128;
            // B and C are read four values at a time from multiples of four (di, ns and ch are).
            unsafe { kernels_of(self)?.mamba2_scan_held.launch([u32_of(heads)?, 1, 1], [64, 1, 1], &mut arguments) }?;
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(xbc),
            KernelArg::In(zx),
            KernelArg::In(&dt_bias.buffer),
            KernelArg::In(&a.buffer),
            KernelArg::In(&d.buffer),
            KernelArg::Out(state),
            KernelArg::Out(y),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(p)?),
            KernelArg::U32(u32_of(groups)?),
            KernelArg::U32(u32_of(ns)?),
            KernelArg::U32(u32_of(ch)?),
            KernelArg::U32(u32_of(zw)?),
            KernelArg::U32(u32_of(dt_at)?),
            KernelArg::U32(u32_of(t0)?),
        ];
        // SAFETY: mamba2_scan reads xbc[t0 ch .. (t0 + n) ch], zx[t0 zw .. (t0 + n) zw] (dt_at + heads <= zw asserted), heads values of
        // dt_bias, a and d (asserted), and writes state[0 .. heads p ns] and y's rows t0 .. t0 + n; the buffers hold them
        // (checked above). One thread per row, heads * p of them.
        unsafe { kernels_of(self)?.mamba2_scan.launch(grid(di)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_gates(
        &self,
        f: &mut GpuBuffer,
        beta: &mut GpuBuffer,
        dt: &GpuVec,
        a: &GpuVec,
        heads: usize,
        s: usize,
        lower: f32,
        count_f: usize,
        count_beta: usize,
    ) -> Result<()> {
        need(f, 0, count_f, 4)?;
        need(beta, 0, count_beta, 4)?;
        assert!(dt.len == heads * s && a.len == heads, "a dt per channel and an a per head");
        let count = count_f.max(count_beta);
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(f),
            KernelArg::Out(beta),
            KernelArg::In(&dt.buffer),
            KernelArg::In(&a.buffer),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(s)?),
            KernelArg::F32(lower),
            KernelArg::U64(count_f as u64),
            KernelArg::U64(count_beta as u64),
        ];
        // SAFETY: kda_gates(float* f, float* beta, const float* dt, const float* a, u32 heads, u32 s, float lower,
        // u64 count_f, u64 count_beta): count_f values of f and count_beta of beta (inside, checked above), dt at
        // indices below heads * s and a below heads, which they hold (asserted above).
        unsafe { kernels_of(self)?.kda_gates.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_delta_kda(
        &self,
        conv: &GpuBuffer,
        decay: &GpuBuffer,
        beta: &GpuBuffer,
        state: &mut GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        hv: usize,
        s: usize,
        width: usize,
        snap: Option<(&mut GpuBuffer, usize)>,
        at: usize,
    ) -> Result<()> {
        if s == 0 || s > MAX_STATE || width < 3 * hv * s {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("a KDA delta step with state {s} and {hv} heads, rows of {width}"),
            });
        }
        need(conv, at * width, n * width, 4)?;
        need(decay, at * hv * s, n * hv * s, 4)?;
        need(beta, at * hv, n * hv, 4)?;
        need(state, 0, hv * s * s, 4)?;
        need(out, at * hv * s, n * hv * s, 4)?;
        let size = hv * s * s;
        if let Some((snaps, first)) = &snap {
            need(snaps, first * size, n * size, 4)?;
        }
        if n == 0 || hv == 0 {
            return Ok(());
        }
        let snapping = snap.is_some();
        // Without a window the pointer is not used; `conv` stands in for it.
        let snaps = match snap {
            Some((snaps, first)) => KernelArg::OutAt(snaps, 4 * first * size),
            None => KernelArg::In(conv),
        };
        // A state of 128 (Ling 3.0's) stays in registers, as `Gpu::gated_delta`'s: a thread per column for a token
        // or two, four for a prompt. The same operations in the same order every way.
        if s == 128 {
            let (kernel, parts) = match n >= DELTA_SHARED_FROM {
                true => (&kernels_of(self)?.gated_delta_kda_128_shared, 4),
                false => (&kernels_of(self)?.gated_delta_kda_128, 1),
            };
            let mut arguments = [
                KernelArg::InAt(conv, 4 * at * width),
                KernelArg::InAt(decay, 4 * at * hv * s),
                KernelArg::InAt(beta, 4 * at * hv),
                KernelArg::Out(state),
                KernelArg::OutAt(out, 4 * at * hv * s),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(hv)?),
                KernelArg::U32(u32_of(hv)?),
                KernelArg::U32(u32_of(width)?),
                KernelArg::F32((s as f32).sqrt()),
                snaps,
                KernelArg::U32(u32::from(snapping)),
            ];
            // SAFETY: gated_delta_kda_128 and gated_delta_kda_128_shared(const float* conv, const float* g, const
            // float* beta, float* state, float* out, u32 n, u32 hv, u32 hk, u32 width, float root, float* snaps, u32
            // snap), here with hk = hv and g the n * hv * 128 decay factors: one block of 128 threads per head, or
            // four for the shared one (s = 128, n >= 1, checked above), reading n rows of width of conv (q, k and v
            // inside, 3 * hv * s <= width), n * hv * 128 factors of decay and n * hv of beta, touching hv states of
            // 128 x 128, writing n * hv * 128 values of out and, with snap 1 only, n * hv * 128 * 128 of snaps from
            // slot `first`; all inside, checked above.
            unsafe { kernel.launch([u32_of(hv)?, parts, 1], [128, 1, 1], &mut arguments) }?;
            return Ok(());
        }
        let mut arguments = [
            KernelArg::InAt(conv, 4 * at * width),
            KernelArg::InAt(decay, 4 * at * hv * s),
            KernelArg::InAt(beta, 4 * at * hv),
            KernelArg::Out(state),
            KernelArg::OutAt(out, 4 * at * hv * s),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(hv)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32((s as f32).sqrt()),
            snaps,
            KernelArg::U32(u32::from(snapping)),
        ];
        // SAFETY: gated_delta_kda(const float* conv, const float* decay, const float* beta, float* state, float* out,
        // u32 n, u32 hv, u32 width, float root, float* snaps, u32 snap), one block of s threads per head: it reads n
        // rows of width of conv, within which q, k and v lie (3 * hv * s <= width, checked above), n * hv * s values
        // of decay and n * hv of beta, touches hv matrices of s * s of state, writes n * hv * s values of out, and
        // n * hv * s * s of snaps (from slot `first`) only with snap 1 (otherwise snaps, here `conv`, is not read or
        // written); all inside, checked above.
        unsafe { kernels_of(self)?.gated_delta_kda.launch([u32_of(hv)?, 1, 1], [u32_of(s)?, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ssm_gates(
        &self,
        beta: &mut GpuBuffer,
        alpha: &mut GpuBuffer,
        dt: &GpuVec,
        a: &GpuVec,
        heads: usize,
        count: usize,
    ) -> Result<()> {
        need(beta, 0, count, 4)?;
        need(alpha, 0, count, 4)?;
        assert!(dt.len == heads && a.len == heads, "one dt and one a per head");
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(beta),
            KernelArg::Out(alpha),
            KernelArg::In(&dt.buffer),
            KernelArg::In(&a.buffer),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: ssm_gates(float* beta, float* alpha, const float* dt, const float* a, u32 heads,
        // u64 count): count values of beta and alpha (inside, checked above) and dt and a at indices
        // below heads, which they hold (asserted above).
        unsafe { kernels_of(self)?.ssm_gates.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ssm_conv(
        &self,
        x: &GpuBuffer,
        state: &mut GpuBuffer,
        w: &GpuVec,
        y: &mut GpuBuffer,
        n: usize,
        width: usize,
        taps: usize,
        silu: bool,
        snap: Option<(&mut GpuBuffer, usize)>,
    ) -> Result<()> {
        if taps == 0 || taps > MAX_CONV {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("a convolution of {taps} taps; the GPU takes 1 to {MAX_CONV}"),
            });
        }
        need(x, 0, n * width, 4)?;
        need(y, 0, n * width, 4)?;
        need(state, 0, (taps - 1) * width, 4)?;
        assert_eq!(w.len, width * taps, "a kernel per channel");
        if width == 0 {
            return Ok(());
        }
        // The histories after each token, into slots `first ..` of a window (`StateWindow`), before `state`
        // changes.
        if let Some((snaps, first)) = snap {
            let size = (taps - 1) * width;
            need(snaps, first * size, n * size, 4)?;
            let mut arguments = [
                KernelArg::In(x),
                KernelArg::In(state),
                KernelArg::OutAt(snaps, 4 * first * size),
                KernelArg::U32(0),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(width)?),
                KernelArg::U32(u32_of(taps)?),
            ];
            // SAFETY: ssm_conv_history(const float* x, const float* state, float* snaps, u32 first, u32 n, u32
            // width, u32 taps) with first 0, one thread per channel: it reads what `ssm_conv` reads of x and state
            // (checked above) and writes n histories of (taps - 1) * width from slot `first` (checked above).
            unsafe { kernels_of(self)?.ssm_conv_history.launch(grid(width)?, [BLOCK, 1, 1], &mut arguments) }?;
        }
        // A prompt: a thread per (token, channel) for the sums, then the new history (forward.cu says why).
        if n > 1 {
            let channels = grid(width)?[0];
            let mut arguments = [
                KernelArg::In(x),
                KernelArg::In(state),
                KernelArg::In(&w.buffer),
                KernelArg::Out(y),
                KernelArg::U32(u32_of(width)?),
                KernelArg::U32(u32_of(taps)?),
                KernelArg::U32(u32::from(silu)),
            ];
            // SAFETY: ssm_conv_tokens(const float* x, const float* state, const float* w, float* y, u32 width,
            // u32 taps, u32 silu), grid (ceil(width / BLOCK), n), a thread per (token, channel): it reads the
            // rows of x and state that `ssm_conv` reads for the token (inside, checked above) and width *
            // taps weights (asserted above), and writes the token's row of y; taps <= MAX_CONV, the size of
            // its local arrays.
            unsafe {
                kernels_of(self)?.ssm_conv_tokens.launch([channels, u32_of(n)?, 1], [BLOCK, 1, 1], &mut arguments)
            }?;
            let mut arguments = [
                KernelArg::In(x),
                KernelArg::Out(state),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(width)?),
                KernelArg::U32(u32_of(taps)?),
            ];
            // SAFETY: ssm_conv_keep(const float* x, float* state, u32 n, u32 width, u32 taps), one thread per
            // channel: it reads the last rows of x and of state and writes taps - 1 rows of state (inside,
            // checked above), after the launch above has read them (launches of a stream run in order).
            unsafe { kernels_of(self)?.ssm_conv_keep.launch([channels, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::Out(state),
            KernelArg::In(&w.buffer),
            KernelArg::Out(y),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(u32_of(taps)?),
            KernelArg::U32(u32::from(silu)),
        ];
        // SAFETY: ssm_conv(const float* x, float* state, const float* w, float* y, u32 n, u32 width,
        // u32 taps, u32 silu), one thread per channel: it reads n rows of width of x and writes as many of y,
        // reads and writes taps - 1 rows of state, and reads width * taps weights (all inside, checked
        // and asserted above); taps <= MAX_CONV, the size of its local array.
        unsafe { kernels_of(self)?.ssm_conv.launch(grid(width)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_history_at(
        &self,
        x: &GpuBuffer,
        state: &GpuBuffer,
        dst: &mut GpuBuffer,
        dst_at: usize,
        t: usize,
        width: usize,
        taps: usize,
    ) -> Result<()> {
        if taps == 0 || taps > MAX_CONV || width == 0 {
            return Ok(());
        }
        let size = (taps - 1) * width;
        need(x, 0, (t + 1) * width, 4)?;
        need(state, 0, size, 4)?;
        need(dst, dst_at, size, 4)?;
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::In(state),
            KernelArg::OutAt(dst, 4 * dst_at),
            KernelArg::U32(u32_of(t)?),
            KernelArg::U32(u32_of(t + 1)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(u32_of(taps)?),
        ];
        // SAFETY: ssm_conv_history(const float* x, const float* state, float* snaps, u32 first, u32 n, u32 width,
        // u32 taps) with first t and n t + 1, one thread per channel: it reads rows up to t of x and the history in
        // state (checked above) and writes one history of (taps - 1) * width at dst_at (checked above).
        unsafe { kernels_of(self)?.ssm_conv_history.launch(grid(width)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_delta(
        &self,
        conv: &GpuBuffer,
        g: &GpuBuffer,
        beta: &GpuBuffer,
        state: &mut GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        hv: usize,
        hk: usize,
        s: usize,
        width: usize,
        fast: bool,
        snap: Option<(&mut GpuBuffer, usize)>,
        at: usize,
    ) -> Result<()> {
        let graph = kernels_of(self)?;
        if s == 0 || s > MAX_STATE || hk == 0 || !hv.is_multiple_of(hk) || width < 2 * hk * s + hv * s {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("a gated delta step with state {s}, {hv} value and {hk} key heads, rows of {width}"),
            });
        }
        // Tokens `at .. at + n` of the call's rows (a call split at a checkpoint, `KvCache::checkpoint_within`).
        need(conv, at * width, n * width, 4)?;
        need(g, at * hv, n * hv, 4)?;
        need(beta, at * hv, n * hv, 4)?;
        need(state, 0, hv * s * s, 4)?;
        need(out, at * hv * s, n * hv * s, 4)?;
        if n == 0 || hv == 0 {
            return Ok(());
        }
        let snapping = snap.is_some();
        // DECISION: in the fast mode, a prompt takes llama.cpp's chunked kernel where llama.cpp's CUDA backend
        // does (a state of 128, at least 64 tokens, 16 key heads and 16, 32, 48 or 64 value heads, compute
        // capability 8.6, 8.9, 12.0 or 12.1): `gated_delta_chunked` (delta.cu), the same steps and BF16
        // splitting, so the fast mode's numbers are llama.cpp's there, to the tensor cores' order of additions.
        // Elsewhere, and in the exact mode always, the token-by-token recurrence below. The chunked form rounds
        // differently (its BF16 split is a rounding, not only another order of additions), so on these GPUs the
        // fast mode's results differ from the CPU's here, as with its prompt attention. The rejected
        // alternative, the recurrence everywhere, would keep the devices alike but leave the fast mode's prompts
        // further from llama.cpp's on those GPUs.
        // UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/gated-delta-net-mma.cu select_gdn_mma_path
        let chunked = fast
            && !snapping
            && s == 128
            && n >= DELTA_CHUNKED_FROM
            && hk == 16
            && matches!(hv, 16 | 32 | 48 | 64)
            && matches!(self.capability, Some((8, 6) | (8, 9) | (12, 0) | (12, 1)));
        // The states after each token into slots `first ..` of a window (`StateWindow`), where asked; else the
        // pointer is not read.
        let size = hv * s * s;
        if let Some((snaps, first)) = &snap {
            need(snaps, first * size, n * size, 4)?;
        }
        if let (true, Some(kernel)) = (chunked, &graph.delta_chunked) {
            let mut arguments = [
                KernelArg::InAt(conv, 4 * at * width),
                KernelArg::InAt(g, 4 * at * hv),
                KernelArg::InAt(beta, 4 * at * hv),
                KernelArg::Out(state),
                KernelArg::OutAt(out, 4 * at * hv * s),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(hv)?),
                KernelArg::U32(u32_of(hk)?),
                KernelArg::U32(u32_of(width)?),
            ];
            let shared = DELTA_SHARED_BYTES;
            // SAFETY: gated_delta_chunked(const float* conv, const float* g, const float* beta, float* state,
            // float* out, u32 n, u32 hv, u32 hk, u32 width), grid (hv, 4) of 256 threads with the shared memory
            // allowed when it was loaded (DELTA_SHARED_BYTES): it reads n rows of width of conv (q, k and v
            // inside them, checked above), n * hv values of g and beta, touches hv states of 128 x 128 and writes
            // n * hv * 128 values of out (all inside, checked above).
            unsafe { kernel.launch_with_shared([u32_of(hv)?, 4, 1], [256, 1, 1], shared, &mut arguments) }?;
            return Ok(());
        }
        // A state of 128 (Qwen 3.5's) stays in registers: a thread per column for a token or two
        // (`gated_delta_128`), four threads per column for a prompt (`gated_delta_128_shared`, about twice
        // as fast a token). The same operations in the same order every way.
        let (kernel, parts) = match (s, n >= DELTA_SHARED_FROM) {
            (128, true) => (&kernels_of(self)?.gated_delta_128_shared, 4),
            (128, false) => (&kernels_of(self)?.gated_delta_128, 1),
            _ => (&kernels_of(self)?.gated_delta, 1),
        };
        // Without a window the pointer is not used; `conv` stands in for it.
        let snaps = match snap {
            Some((snaps, first)) => KernelArg::OutAt(snaps, 4 * first * size),
            None => KernelArg::In(conv),
        };
        let mut arguments = [
            KernelArg::InAt(conv, 4 * at * width),
            KernelArg::InAt(g, 4 * at * hv),
            KernelArg::InAt(beta, 4 * at * hv),
            KernelArg::Out(state),
            KernelArg::OutAt(out, 4 * at * hv * s),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(hv)?),
            KernelArg::U32(u32_of(hk)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32((s as f32).sqrt()),
            snaps,
            KernelArg::U32(u32::from(snapping)),
        ];
        // SAFETY: gated_delta, gated_delta_128 and gated_delta_128_shared(const float* conv, const float* g,
        // const float* beta, float* state, float* out, u32 n, u32 hv, u32 hk, u32 width, float root, float* snaps,
        // u32 snap), which write n * hv * s * s values of snaps (from slot `first`, checked above) only with snap
        // 1 (otherwise snaps, here `conv`, is not read or written), one block
        // of s threads per value head, or four of them for gated_delta_128_shared (the last two only for s =
        // 128, and n >= 1, checked above): it reads n rows of width of conv, within which q, k and v lie (2 * hk * s +
        // hv * s <= width, checked above), n * hv values of g and beta, touches hv matrices of s * s of state
        // and writes n * hv * s values of out (all inside, checked above).
        unsafe { kernel.launch([u32_of(hv)?, parts, 1], [u32_of(s)?, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn attention_bounds(ranges: &[(usize, usize)]) -> Result<Vec<u32>> {
        let mut bounds = Vec::with_capacity(2 * ranges.len());
        for &(lo, hi) in ranges {
            assert!(lo <= hi, "a run of cached tokens");
            bounds.extend([u32_of(lo)?, u32_of(hi)?]);
        }
        Ok(bounds)
    }

    fn reads_quantised(fast: bool, n: usize, d: usize, group: usize) -> bool {
        fast && n < FLASH_FROM && (matches!(d, 32 | 64 | 128) || (matches!(d, 256 | 512) && (1..=8).contains(&group)))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        q: &GpuBuffer,
        q_at: usize,
        kc: &GpuBuffer,
        vc: &GpuBuffer,
        ranges: &[(usize, usize)],
        bounds: &GpuBuffer,
        bounds_at: usize,
        out: &mut GpuBuffer,
        out_at: usize,
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        kq_scale: f32,
        fast: bool,
        sinks: Option<&GpuVec>,
        kv_type: crate::model::kv_cache::CacheType,
    ) -> Result<()> {
        let graph = kernels_of(self)?;
        let n = ranges.len();
        // A quantised cache (both K and V of `kv_type`) is read directly by the fast mode's decode kernels only; the caller
        // passes F16 rows otherwise (`Gpu::kv_dequant_half`).
        if kv_type.is_quantised() && !Self::reads_quantised(fast, n, d, n_head / n_head_kv.max(1)) {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: "this attention reads a quantised cache as F16 rows".into(),
            });
        }
        if let Some(s) = sinks {
            assert!(s.len >= n_head, "a sink per query head");
        }
        // A missing sink vector is a placeholder the kernels do not read.
        let no_sinks = self.scratch(1)?;
        let (sinks_buffer, has_sinks) = match sinks {
            Some(s) => (&s.buffer, 1u32),
            None => (no_sinks.buffer(), 0u32),
        };
        if d > MAX_HEAD {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("heads of {d} values; the GPU attention takes at most {MAX_HEAD}"),
            });
        }
        assert!(n_head_kv > 0 && n_head.is_multiple_of(n_head_kv), "query heads share key heads evenly");
        need(q, q_at, n * n_head * d, 4)?;
        need(out, out_at, n * n_head * d, 4)?;
        let cached = ranges.iter().map(|&(_, hi)| hi).max().unwrap_or(0);
        let kvw = n_head_kv * d;
        need(kc, 0, cached * kv_type.row_bytes(kvw), 1)?;
        need(vc, 0, cached * kv_type.row_bytes(kvw), 1)?;
        if n * n_head == 0 {
            return Ok(());
        }
        // FAST MODE ONLY: a prompt's attention in one pass on the tensor cores (flash.cu), where the GPU takes it
        // and has a kernel for heads of d values: not the exact mode's bits (docs/modes.md).
        // DECISION: the fast mode's GPU prompts round the query and the softmax weights to f16, as llama.cpp's
        // CUDA tensor-core kernel does by default, while the CPU's fast mode keeps the exact attention, as
        // llama.cpp's CPU flash attention rounds nothing beyond the f16 cache. So here the fast mode differs by
        // device, unlike its products, which are the same on every device: attention was a third
        // of a fast prompt's GPU time (Qwen3-0.6B, 512 tokens: 7.8 of 23.6 ms, now 2.5) and the CPU gains
        // nothing from the rounding. The weighted V sum stays f32 (llama.cpp's is f16), which costs no time
        // on the tensor cores.
        // Heads of 128 round more again (flash.cu's flash_regs: the scores in f16 runs of 32 values, the weighted V in
        // f16 over 128 keys, both added in f32), by the owner's choice of 2026-12-11 for speed where accuracy holds:
        // long prompts of Llama-3.1-8B 1.17 times as fast at 16k tokens, the KL divergence from the exact mode as
        // with f32 sums.
        // UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/fattn-mma-f16.cuh flash_attn_ext_f16
        if fast
            && n >= FLASH_FROM
            && let Some(kernel) = graph.flash.iter().find(|f| f.d == d)
        {
            need(bounds, bounds_at, 2 * n, 4)?;
            let places = (q_at, bounds_at, out_at);
            // SAFETY: q, out, kc and vc are long enough (checked above), and the caller promises that `bounds` holds `ranges`.
            unsafe {
                launch_flash(
                    kernel,
                    q,
                    kc,
                    vc,
                    bounds,
                    out,
                    places,
                    n,
                    n_head,
                    n_head_kv,
                    kq_scale,
                    sinks_buffer,
                    has_sinks,
                )
            }?;
            return Ok(());
        }
        // FAST MODE ONLY: fewer tokens (generating, or checking a draft's tokens) in one pass, as llama.cpp's CUDA
        // vector kernel computes them (the query scaled first, the keys widened from F16, an online softmax and
        // the weighted V sum in F32): not the exact mode's bits (docs/modes.md).
        // UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cuda/fattn-vec.cuh flash_attn_ext_vec
        // DECISION: in the fast mode, for heads of 32, 64 or 128 values, in spans of 128 keys. The exact order takes
        // three launches and writes the scores out. One kernel makes a token a few percent faster on small models
        // and the same on an 8B model, at contexts from a few tokens to 2,000. Heads of 256 (gemma) were about 3%
        // slower with it and keep the three kernels; spans of 64 and 256 were slower at long contexts.
        const DECODE_SPAN: usize = 128;
        // DECISION: the query heads that share a key head together (`attention_decode_group_d<d>`, spans of 128 keys)
        // where 4 to 8 share it and that still makes four blocks a multiprocessor or more (long contexts): each key
        // and value read once for all of them. Against a block a query head, a token is the same at contexts up to
        // 2,000 and 4 to 6% faster at 4,000. Rejected: grouped at every length (too few blocks, slower at short
        // contexts), spans of 64 (half the threads idle in the products), and groups of 2 (about 6% slower).
        const GROUP_SPAN: usize = 128;
        let shared_by = n_head / n_head_kv;
        let longest = ranges.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0);
        let grouped = matches!(d, 64 | 128)
            && (2..=8).contains(&shared_by)
            && n * n_head_kv * longest.div_ceil(GROUP_SPAN) >= 4 * self.multiprocessors();
        let wide = fast && n < FLASH_FROM && matches!(d, 256 | 512) && (1..=8).contains(&shared_by);
        if fast && n < FLASH_FROM && matches!(d, 32 | 64 | 128) || wide {
            need(bounds, bounds_at, 2 * n, 4)?;
            let grouped = grouped || wide;
            // attention_decode_wide_d<d>: spans of 32 to 128 keys, the longest that still gives every multiprocessor two
            // blocks, so that short runs (a sliding window, a short context) are not a handful of blocks.
            let wide_span = if wide {
                let blocks = |span: usize| n * n_head_kv * longest.div_ceil(span);
                [128, 96, 64, 32].into_iter().find(|&s| blocks(s) >= 2 * self.multiprocessors()).unwrap_or(32)
            } else {
                GROUP_SPAN
            };
            let span = if wide {
                wide_span
            } else if grouped {
                GROUP_SPAN
            } else {
                DECODE_SPAN
            };
            let parts = longest.div_ceil(span).max(1);
            let mut partial = self.scratch(if parts > 1 { n * n_head * parts * (d + 2) } else { 1 })?;
            let mut arguments = [
                KernelArg::InAt(q, 4 * q_at),
                KernelArg::In(kc),
                KernelArg::In(vc),
                KernelArg::InAt(bounds, 4 * bounds_at),
                KernelArg::Out(partial.buffer_mut()),
                KernelArg::OutAt(out, 4 * out_at),
                KernelArg::U32(u32_of(n_head)?),
                KernelArg::U32(u32_of(n_head_kv)?),
                KernelArg::U32(u32_of(d)?),
                KernelArg::F32(kq_scale),
                KernelArg::U32(u32_of(parts)?),
                KernelArg::In(sinks_buffer),
                KernelArg::U32(has_sinks),
            ];
            if grouped {
                // DECISION: groups of 4 take the kernel compiled for them (`decode_group_four`; the generic one with
                // TENSLIB_DECODE_GROUP4=0, to compare). The generic kernel runs its loops over the group's heads to 8
                // with the rest predicated off, which the card still issues: with a quantised cache it was held by
                // that arithmetic. Llama-3.1-8B after 32,000 tokens: Q4_0 store 45.0 -> 58.3 tokens a second, Q8_0
                // 42.9 -> 50.7, F16 42.3 -> 42.1 (it reads at the memory's speed either way); the same replies, and
                // the same speed after 1,000 tokens.
                let kernels = kernels_of(self)?;
                let kernel = if wide {
                    &kernels.attention_decode_wide[kv_type.code() as usize][usize::from(d == 512)]
                } else {
                    let by_size = match shared_by {
                        2 => &kernels.attention_decode_group2,
                        3 => &kernels.attention_decode_group3,
                        4 if decode_group_four() => &kernels.attention_decode_group4,
                        _ => &kernels.attention_decode_group,
                    };
                    &by_size[kv_type.code() as usize][usize::from(d == 128)]
                };
                let mut arguments = [
                    KernelArg::InAt(q, 4 * q_at),
                    KernelArg::In(kc),
                    KernelArg::In(vc),
                    KernelArg::InAt(bounds, 4 * bounds_at),
                    KernelArg::Out(partial.buffer_mut()),
                    KernelArg::OutAt(out, 4 * out_at),
                    KernelArg::U32(u32_of(n_head)?),
                    KernelArg::U32(u32_of(n_head_kv)?),
                    KernelArg::U32(u32_of(d)?),
                    KernelArg::F32(kq_scale),
                    KernelArg::U32(u32_of(parts)?),
                    KernelArg::In(sinks_buffer),
                    KernelArg::U32(has_sinks),
                    KernelArg::U32(u32_of(shared_by)?),
                    KernelArg::U32(u32_of(wide_span)?),
                ];
                // SAFETY: attention_decode_group_d<d> and attention_decode_wide_d<d>(the arguments of
                // attention_decode_part_d<d>, then u32 group; the wide one also u32 span, 32 to 128, which the group
                // kernels do not read), 128 threads, grid (n * n_head_kv, parts), parts = longest / span rounded up,
                // d 64 or 128 (group 2 to 8) or 256 or 512 (group 1 to 8), checked above: they read and write what
                // attention_decode_part_d<d> does (below), a block for a key head's query heads, part rows of d + 2.
                unsafe { kernel.launch([u32_of(n * n_head_kv)?, u32_of(parts)?, 1], [128, 1, 1], &mut arguments) }?;
            } else {
                // SAFETY: attention_decode_part_d<d>(const float* q, const u16* kc, const u16* vc, const u32* range, float*
                // part, float* out, u32 n_head, u32 n_head_kv, u32 d, float scale, u32 parts, const float* sinks, u32
                // has_sinks), 128 threads, grid (n * n_head, parts): it reads n tokens of n_head heads of d floats of
                // q and writes as many of out (inside, checked above), 2 * n u32 of range (the caller promises that
                // `bounds` holds `ranges`), the keys and values of each token's run (below the largest hi, inside,
                // checked above), and with parts > 1 writes n * n_head * parts rows of d + 2 floats of part (its
                // size); d is 32, 64 or 128; the sinks only with has_sinks (a sink
                // per head, asserted above).
                unsafe {
                    kernels_of(self)?.attention_decode_part[kv_type.code() as usize][match d {
                        32 => 0,
                        64 => 1,
                        _ => 2,
                    }]
                    .launch([u32_of(n * n_head)?, u32_of(parts)?, 1], [128, 1, 1], &mut arguments)
                }?;
            }
            if parts > 1 {
                let mut arguments = [
                    KernelArg::In(partial.buffer()),
                    KernelArg::OutAt(out, 4 * out_at),
                    KernelArg::U32(u32_of(n_head)?),
                    KernelArg::U32(u32_of(d)?),
                    KernelArg::U32(u32_of(parts)?),
                    KernelArg::In(sinks_buffer),
                    KernelArg::U32(has_sinks),
                ];
                // SAFETY: attention_decode_combine(const float* part, float* out, u32 n_head, u32 d, u32 parts,
                // const float* sinks, u32 has_sinks), 32 threads, n * n_head blocks: it reads the rows the launch
                // above wrote and writes n * n_head * d floats of out (inside, checked above).
                unsafe {
                    kernels_of(self)?.attention_decode_combine.launch(
                        [u32_of(n * n_head)?, 1, 1],
                        [32, 1, 1],
                        &mut arguments,
                    )
                }?;
            }
            return Ok(());
        }
        // Room for the longest run's scores, per head, in whole 16-byte pieces.
        let stride = ranges.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0).max(1).next_multiple_of(4);
        need(bounds, bounds_at, 2 * n, 4)?;
        let mut scores = self.scratch(n * n_head * stride)?;
        let scores_shape = (n, n_head, n_head_kv, d);
        attention_scores_into(
            self,
            (q, q_at),
            kc,
            (bounds, bounds_at),
            scores.buffer_mut(),
            scores_shape,
            kq_scale,
            cached,
            stride,
        )?;
        let shape = (n, n_head, n_head_kv, d);
        self.attention_weigh(bounds, bounds_at, &mut scores, stride, vc, cached, out, out_at, shape, sinks)?;
        // `scores` goes back to the pool when dropped here. A kernel still running on them
        // is not disturbed: the next user of a pooled buffer queues its work behind this one, on the
        // same stream.
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_weigh(
        &self,
        bounds: &GpuBuffer,
        bounds_at: usize,
        scores: &mut PooledBuffer,
        stride: usize,
        vc: &GpuBuffer,
        cached: usize,
        out: &mut GpuBuffer,
        out_at: usize,
        (n, n_head, n_head_kv, d): (usize, usize, usize, usize),
        sinks: Option<&GpuVec>,
    ) -> Result<()> {
        assert!(n_head_kv > 0 && n_head.is_multiple_of(n_head_kv), "query heads share key heads evenly");
        // The values' rows, F16, below the largest run's end.
        need(vc, 0, cached * n_head_kv * d, 2)?;
        if let Some(s) = sinks {
            assert!(s.len >= n_head, "a sink per query head");
        }
        let no_sinks = self.scratch(1)?;
        let (sinks_buffer, has_sinks) = match sinks {
            Some(s) => (&s.buffer, 1u32),
            None => (no_sinks.buffer(), 0u32),
        };
        need(bounds, bounds_at, 2 * n, 4)?;
        need(scores.buffer(), 0, n * n_head * stride, 4)?;
        need(out, out_at, n * n_head * d, 4)?;
        let group = n_head / n_head_kv;
        const TILED_FROM: usize = 16;
        // A prompt's rows a warp each, kept in shared memory (`attention_softmax_rows`), where they fit.
        const SOFTMAX_ROW: usize = 2048;
        if n >= TILED_FROM && stride <= SOFTMAX_ROW {
            let rows = n * n_head;
            let mut arguments = [
                KernelArg::InAt(bounds, 4 * bounds_at),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::U32(u32_of(rows)?),
                KernelArg::U32(u32_of(n_head)?),
                KernelArg::U64(stride as u64),
                KernelArg::In(sinks_buffer),
                KernelArg::U32(has_sinks),
            ];
            // SAFETY: attention_softmax_rows(const u32* range, float* scores, u32 rows, u32 n_head, u64 stride,
            // const float* sinks, u32 has_sinks; sinks[h] for h < n_head read only with has_sinks, asserted long
            // enough), a
            // warp per row, 4 to a block of 128 threads, ceil(rows / 4) blocks, 16 * stride bytes of dynamic
            // shared memory (at most 32 KiB, within what every launch may take): it reads 2 * n u32 of range and
            // rewrites, in place, the hi - lo <= stride scores of its row, stride apart, inside the n * n_head *
            // stride floats of `scores`, keeping them in its warp's stride floats of shared memory.
            unsafe {
                kernels_of(self)?.attention_softmax_rows.launch_with_shared(
                    [u32_of(rows.div_ceil(4))?, 1, 1],
                    [128, 1, 1],
                    u32_of(16 * stride)?,
                    &mut arguments,
                )
            }?;
        } else {
            let mut softmax_arguments = [
                KernelArg::InAt(bounds, 4 * bounds_at),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::U32(u32_of(n_head)?),
                KernelArg::U64(stride as u64),
                KernelArg::In(sinks_buffer),
                KernelArg::U32(has_sinks),
            ];
            // SAFETY: attention_softmax(const u32* range, float* scores, u32 n_head, u64 stride, const float*
            // sinks, u32 has_sinks; as attention_softmax_rows for the sinks), one block of 128
            // threads per (token, head), n * n_head blocks: it reads 2 * n u32 of range and rewrites, in place, the
            // hi - lo <= stride scores of its block, stride apart, inside the n * n_head * stride floats of
            // `scores`. The caller promises that `bounds` holds `ranges` (2 * n values, inside, checked above).
            unsafe {
                kernels_of(self)?.attention_softmax.launch(
                    [u32_of(n * n_head)?, 1, 1],
                    [128, 1, 1],
                    &mut softmax_arguments,
                )
            }?;
        }
        // The weighted sum (`kernels::dot::weighted_sum`), for any number of tokens: a warp per (token, query head)
        // unit and 8 values for a few units (`attention_values_lanes`), so that one token's attention has many
        // warps; for more, blocks of 16 units by 64 values or 8 by 128 (`attention_values_block_*`), which share
        // each row of values and each probability read. The same additions either way. Against one chain per value,
        // the lanes kernel makes generation after 4,000 tokens about 10% faster but takes prompts' values twice as
        // long as the blocks do; the blocks take long prompts' values in about the same time as one chain per value,
        // and short prompts' a little slower (about 1% of the prompt). Blocks of 8 or 16 units for heads of 128 run
        // at the same speed. A block that covers fewer values reads each probability more often: 32 values a block
        // took a 4,000-token prompt's values about 1.6 times as long as these blocks, and 16 values three times.
        const LANE_WARPS: usize = 4;
        // DECISION: four units a warp (`attention_values_lanes_4`) for a few tokens of heads of more than 256 values with
        // four or more query heads to a key head: deepseek2's latent attention (576), whose 20 or 16 heads share one;
        // each row of values read once for four, which takes a token's values about 30% faster there. For smaller
        // heads there are too few warps to share a long context out: with heads of 64 in groups of 7, generation
        // after 4,000 tokens would be about a fifth slower with it.
        let (function, units, values, threads) = if n * group <= 32 && group >= 4 && d > 256 {
            (&kernels_of(self)?.attention_values_lanes_4, 4, 8 * LANE_WARPS, 32 * LANE_WARPS as u32)
        } else if n * group <= 32 {
            (&kernels_of(self)?.attention_values_lanes, 1, 8 * LANE_WARPS, 32 * LANE_WARPS as u32)
        } else if d <= 64 {
            (&kernels_of(self)?.attention_values_block[0], 16, 64, 32 * 16)
        } else {
            (&kernels_of(self)?.attention_values_block[1], 8, 128, 32 * 16)
        };
        if !d.is_multiple_of(8) || !out_at.is_multiple_of(2) {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!(
                    "attention of heads of {d} values on the GPU, not a multiple of 8, or output at an odd float"
                ),
            });
        }
        let mut value_arguments = [
            KernelArg::In(vc),
            KernelArg::InAt(bounds, 4 * bounds_at),
            KernelArg::In(scores.buffer()),
            KernelArg::OutAt(out, 4 * out_at),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_head_kv)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U64(stride as u64),
        ];
        let grid = [u32_of((n * group).div_ceil(units))?, u32_of(d.div_ceil(values))?, u32_of(n_head_kv)?];
        // SAFETY: attention_values_lanes and attention_values_block_*(const u16* vc, const u32* range, const float*
        // scores, float* out, u32 n, u32 n_head, u32 n_head_kv, u32 d, u64 stride), with the threads and grid
        // (ceil(n * group / units), ceil(d / values), n_head_kv) of the kernel chosen: it reads 2 * n u32 of range
        // (the caller promises that `bounds` holds `ranges`), rows of vc below the largest hi, 8 halves at a time
        // from a multiple of 8 within a KV head's d (inside, checked above; 16-byte aligned since d is a multiple
        // of 8), the hi - lo <= stride probabilities of each (token, head) inside `scores`, and writes n tokens of
        // n_head heads of d floats of out (inside, checked above), two at a time from an even float (out_at even,
        // checked above, and d a multiple of 8).
        unsafe { function.launch(grid, [threads, 1, 1], &mut value_arguments) }?;
        Ok(())
    }
}

/// Launches one of flash.cu's kernels: the attention of `n` tokens, all of their heads of `kernel.d` values in one pass.
///
/// # Errors
///
/// [`crate::error::Error::Mem`] if the driver refuses.
///
/// # Safety
///
/// From the values `places` on, `q` and `out` hold n * n_head * d floats and `bounds` 2 * n u32, each token's run of cached
/// tokens, which `kc` and `vc` hold as F16 rows; and with `has_sinks`, `sinks` n_head floats.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_flash(
    kernel: &FlashKernel,
    q: &GpuBuffer,
    kc: &GpuBuffer,
    vc: &GpuBuffer,
    bounds: &GpuBuffer,
    out: &mut GpuBuffer,
    (q_at, bounds_at, out_at): (usize, usize, usize),
    n: usize,
    n_head: usize,
    n_head_kv: usize,
    kq_scale: f32,
    sinks_buffer: &GpuBuffer,
    has_sinks: u32,
) -> Result<()> {
    let d = kernel.d;
    let group = n_head / n_head_kv;
    let mut arguments = [
        KernelArg::InAt(q, 4 * q_at),
        KernelArg::In(kc),
        KernelArg::In(vc),
        KernelArg::InAt(bounds, 4 * bounds_at),
        KernelArg::OutAt(out, 4 * out_at),
        KernelArg::U32(u32_of(n)?),
        KernelArg::U32(u32_of(n_head)?),
        KernelArg::U32(u32_of(n_head_kv)?),
        KernelArg::F32(kq_scale * std::f32::consts::LOG2_E),
        KernelArg::In(sinks_buffer),
        KernelArg::U32(has_sinks),
    ];
    // SAFETY: attention_flash_d<d>(const float* q, const u16* kc, const u16* vc, const u32* range, float*
    // out, u32 n, u32 n_head, u32 n_head_kv, float scale2, const float* sinks, u32 has_sinks), 128 threads, `kernel.shared` bytes of dynamic
    // shared memory (allowed when the module was loaded), grid (ceil(n * group / 64), n_head_kv, d / DV): it reads
    // n tokens of n_head heads of d floats of q and writes as many of out (inside, checked above), 2 * n
    // u32 of range (the caller promises that `bounds` holds `ranges`), and cached tokens below the
    // largest hi, kvw halves each, of kc and vc (inside, checked above), 16 bytes at a time from offsets
    // that are multiples of 8 halves (d is a multiple of 16) of buffers the driver aligned.
    unsafe {
        kernel.function.launch_with_shared(
            [u32_of((n * group).div_ceil(kernel.rows))?, u32_of(n_head_kv)?, u32_of(d / kernel.dv)?],
            [u32_of(32 * kernel.warps)?, 1, 1],
            kernel.shared,
            &mut arguments,
        )
    }?;
    Ok(())
}

/// Whether groups of 4 query heads take `attention_decode_group4_d<d>`: yes unless the environment sets
/// TENSLIB_DECODE_GROUP4 to 0 (to compare with the generic kernel; the same arithmetic, so the same bits).
fn decode_group_four() -> bool {
    static FOUR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUR.get_or_init(|| std::env::var_os("TENSLIB_DECODE_GROUP4").is_none_or(|v| v != "0"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::kernels::cuda::testing::assert_same_bits;
    use crate::kernels::{self, dot, math};

    /// Runs on every machine: the PTX of this half in the repository was made from the source in the repository
    /// (the other half's is checked beside its own kernels).
    #[test]
    fn the_compiled_kernels_are_those_of_the_source() {
        use sha2::{Digest, Sha256};
        let pairs: [(&[u8], &str, &str); 4] = [
            (include_bytes!("graph/forward.cu"), FORWARD_PTX, "forward"),
            (include_bytes!("graph/flash.cu"), FLASH_PTX, "flash"),
            (include_bytes!("graph/vision_fast.cu"), VISION_FAST_PTX, "vision_fast"),
            (include_bytes!("graph/delta.cu"), DELTA_PTX, "delta"),
        ];
        // The hash covers the source and then the headers in name order (tools/build_cuda_kernels.sh).
        // The headers are tensmath-cuda's, as the build names it (`tensmath_cuda::HEADERS`, in name order).
        for (source, ptx, name) in pairs {
            let mut hasher = Sha256::new();
            hasher.update(source);
            for (_, header) in tensmath_cuda::HEADERS {
                hasher.update(header.as_bytes());
            }
            let hash: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(
                ptx.lines().next().unwrap(),
                format!("// source sha256: {hash}"),
                "graph/{name}.cu or a header of tensmath-cuda changed since graph/{name}.ptx was made; run tools/build_cuda_kernels.sh"
            );
        }
    }

    /// Set by measurements to compute a prompt's attention scores with `attention_scores_tiled` where
    /// `attention_scores_exact` would.
    pub(crate) static SCORES_EXACT_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn gpu() -> Option<(std::sync::Arc<Gpu>, std::sync::MutexGuard<'static, ()>)> {
        crate::kernels::cuda::testing::gpu()
    }

    /// Floats of mixed size and sign from an LCG: the same on every run.
    fn floats(seed: u64, n: usize, range: f32) -> Vec<f32> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * range
            })
            .collect()
    }

    /// Copies values to a fresh GPU buffer.
    fn on_gpu(gpu: &Gpu, values: &[f32]) -> GpuBuffer {
        let mut buffer = gpu.device().allocate(4 * values.len().max(1)).unwrap();
        gpu.upload_f32(values, &mut buffer, 0).unwrap();
        buffer
    }

    fn back(gpu: &Gpu, buffer: &GpuBuffer, count: usize) -> Vec<f32> {
        let mut values = vec![0.0f32; count];
        gpu.download_f32(buffer, 0, &mut values).unwrap();
        values
    }

    /// A quantised cache: the Hadamard rotation against a written-out `fwht` (scale, then butterflies, in float32)
    /// and its own inverse; Q8_0 and Q4_0 blocks against reference quantisers (`q8_0_block` in the arithmetic of an
    /// AVX quantiser, `q4_0_block`), read back by `kv_dequant_half` as `d * q` rounded to F16.
    // q8_0_block computes as ggml's AVX quantize_row_q8_0 does.
    #[test]
    fn a_quantised_cache_stores_and_rotates_as_defined() {
        let Some((gpu, _guard)) = gpu() else { return };
        // The rotation of chunks of 16 (a block of fewer threads than a warp), 64 and 256 (butterflies between lanes,
        // then one and three through shared memory), 512 values each time.
        for n in [16usize, 64, 256] {
            let x = floats(70 + n as u64, 512, 3.0);
            let mut want = x.clone();
            for chunk in want.chunks_mut(n) {
                let scale = 1.0f32 / (n as f32).sqrt();
                chunk.iter_mut().for_each(|v| *v *= scale);
                let mut span = 1;
                while span < n {
                    for i in (0..n).step_by(2 * span) {
                        for j in i..i + span {
                            let (u, v) = (chunk[j], chunk[j + span]);
                            chunk[j] = u + v;
                            chunk[j + span] = u - v;
                        }
                    }
                    span *= 2;
                }
            }
            let mut x_gpu = on_gpu(&gpu, &x);
            gpu.fwht(&mut x_gpu, 0, 512, n).unwrap();
            assert_same_bits(&format!("fwht of {n}"), &back(&gpu, &x_gpu, 512), &want);
            gpu.fwht(&mut x_gpu, 0, 512, n).unwrap();
            let again = back(&gpu, &x_gpu, 512);
            assert!(again.iter().zip(&x).all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1.0)), "its own inverse");
        }
        // The stores, read back: 4 blocks, one of zeros, one whose largest magnitude is negative.
        use crate::model::kv_cache::CacheType;
        let mut values = floats(71, 128, 5.0);
        values[32..64].iter_mut().for_each(|v| *v = 0.0);
        values[64 + 7] = -9.0;
        let src = on_gpu(&gpu, &values);
        for ty in [CacheType::Q8_0, CacheType::Q4_0] {
            let mut stored = gpu.device().allocate_zeroed(ty.row_bytes(128)).unwrap();
            gpu.kv_store_quant(&src, &mut stored, 0, 1, 128, ty).unwrap();
            let halves = gpu.kv_dequant_half(&stored, 0, 1, 128, ty).unwrap();
            let mut bytes = vec![0u8; 256];
            gpu.device().download(halves.buffer(), 0, &mut bytes).unwrap();
            let got: Vec<f32> =
                bytes.chunks(2).map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()).collect();
            for (b, block) in values.chunks(32).enumerate() {
                let want: Vec<f32> = match ty {
                    CacheType::Q8_0 => {
                        let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                        let d = half::f16::from_f32(amax / 127.0).to_f32();
                        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
                        block.iter().map(|v| half::f16::from_f32(d * (v * id).round_ties_even()).to_f32()).collect()
                    }
                    _ => {
                        let (mut amax, mut mx) = (0.0f32, 0.0f32);
                        for &v in block {
                            if amax < v.abs() {
                                (amax, mx) = (v.abs(), v);
                            }
                        }
                        let d32 = mx / -8.0;
                        let id = if d32 != 0.0 { 1.0 / d32 } else { 0.0 };
                        let d = half::f16::from_f32(d32).to_f32();
                        block
                            .iter()
                            .map(|v| {
                                let q = ((v * id + 8.5) as i32).min(15) as f32;
                                half::f16::from_f32((q - 8.0) * d).to_f32()
                            })
                            .collect()
                    }
                };
                assert_same_bits(&format!("{ty:?} block {b}"), &got[32 * b..32 * b + 32], &want);
            }
            // Rows from `first` on: the same halves at the same places as converting every row.
            let rows = 5;
            let many = on_gpu(&gpu, &floats(72, rows * 128, 4.0));
            let mut stored = gpu.device().allocate_zeroed(rows * ty.row_bytes(128)).unwrap();
            gpu.kv_store_quant(&many, &mut stored, 0, rows, 128, ty).unwrap();
            let halves_of = |first: usize| {
                let h = gpu.kv_dequant_half(&stored, first, rows, 128, ty).unwrap();
                let mut bytes = vec![0u8; 2 * rows * 128];
                gpu.device().download(h.buffer(), 0, &mut bytes).unwrap();
                bytes
            };
            let (all, from_three) = (halves_of(0), halves_of(3));
            assert_eq!(all[2 * 3 * 128..], from_three[2 * 3 * 128..], "{ty:?}: rows 3 and 4 converted alone");
        }
    }

    /// The fast mode's decode kernels reading a quantised cache directly (attention_decode_part_d<d>,
    /// attention_decode_group_d<d>, attention_decode_wide_d<d>), and the same calls on its F16 rows, against the CPU's
    /// attention over those F16 rows: they differ by the rounding of each d * q to F16 alone. Heads of 256 and 512 with
    /// groups of 8 (gemma-4: a sliding window, a long run in many spans, two tokens) and of 4, and heads of 128.
    #[test]
    fn the_fast_decode_reads_a_quantised_cache() {
        use crate::model::kv_cache::CacheType;
        let Some((gpu, _guard)) = gpu() else { return };
        for (n_head, n_head_kv, d, cached, ranges) in [
            (8, 1, 256, 700, vec![(188, 700)]),
            (8, 1, 512, 3000, vec![(0, 3000)]),
            // Short runs, in spans of fewer keys: 40 keys (two spans of 32), 300 (spans of 32 to 96 by the card).
            (8, 1, 256, 40, vec![(0, 40)]),
            (8, 1, 512, 300, vec![(0, 300)]),
            (16, 2, 256, 200, vec![(0, 199), (0, 200)]),
            (4, 1, 512, 100, vec![(0, 100)]),
            (32, 8, 128, 2500, vec![(0, 2500)]),
            // A long run: many spans of keys for the merge.
            (32, 8, 128, 10_000, vec![(0, 10_000)]),
            // Groups of 3 (Phi-4-mini: 24 query heads on 8) and 2, heads of 128 and 64, enough spans to be grouped.
            (24, 8, 128, 3000, vec![(0, 3000)]),
            (16, 8, 64, 3000, vec![(0, 2999), (0, 3000)]),
        ] {
            let kvw = n_head_kv * d;
            let q = floats(90 + d as u64, ranges.len() * n_head * d, 1.5);
            let kq_scale = 1.0 / (d as f32).sqrt();
            let bounds: Vec<f32> = Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
            let (q_gpu, bounds_gpu) = (on_gpu(&gpu, &q), on_gpu(&gpu, &bounds));
            for ty in [CacheType::Q8_0, CacheType::Q4_0] {
                let store = |seed: u64| {
                    let src = on_gpu(&gpu, &floats(seed, cached * kvw, 2.0));
                    let mut stored = gpu.device().allocate_zeroed(cached * ty.row_bytes(kvw)).unwrap();
                    gpu.kv_store_quant(&src, &mut stored, 0, cached, kvw, ty).unwrap();
                    let halves = gpu.kv_dequant_half(&stored, 0, cached, kvw, ty).unwrap();
                    let mut bytes = vec![0u8; 2 * cached * kvw];
                    gpu.device().download(halves.buffer(), 0, &mut bytes).unwrap();
                    let h: Vec<half::f16> =
                        bytes.chunks(2).map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]]))).collect();
                    (stored, halves, h)
                };
                let ((kq, kh, kc), (vq, vh, vc)) = (store(91), store(92));
                let want = cpu_attention(&q, &kc, &vc, &ranges, n_head, n_head_kv, d, kq_scale);
                let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (what, k, v, kind) in
                    [("directly", &kq, &vq, ty), ("as F16", kh.buffer(), vh.buffer(), CacheType::default())]
                {
                    let mut out = gpu.device().allocate(4 * want.len()).unwrap();
                    gpu.attention(
                        &q_gpu,
                        0,
                        k,
                        v,
                        &ranges,
                        &bounds_gpu,
                        0,
                        &mut out,
                        0,
                        n_head,
                        n_head_kv,
                        d,
                        kq_scale,
                        true,
                        None,
                        kind,
                    )
                    .unwrap();
                    let got = back(&gpu, &out, want.len());
                    let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(
                        worst <= 2e-3 * largest.max(1.0),
                        "{ty:?} read {what}, d {d}, {n_head}/{n_head_kv} heads, {} tokens: {worst} from the CPU's",
                        ranges.len()
                    );
                }
            }
        }
    }

    /// The rotation and store in one launch give the bytes of the separate kernels: Q rotated in chunks of 128, K and
    /// V stored as each type (K in chunks of 128, V of 64), three rows from row 2.
    #[test]
    fn the_rotation_and_store_in_one_launch_are_the_separate_ones() {
        use crate::model::kv_cache::CacheType;
        let Some((gpu, _guard)) = gpu() else { return };
        let (rows, qw, kvw, from) = (3, 512, 256, 2);
        let (q, k, v) = (floats(81, rows * qw, 4.0), floats(82, rows * kvw, 3.0), floats(83, rows * kvw, 2.0));
        for types in [(CacheType::Q8_0, CacheType::Q8_0), (CacheType::Q4_0, CacheType::Q8_0)] {
            let (kb, vb) = (types.0.row_bytes(kvw), types.1.row_bytes(kvw));
            let cache = |bytes: usize| gpu.device().allocate_zeroed((from + rows) * bytes).unwrap();
            let (mut kd1, mut vd1, mut kd2, mut vd2) = (cache(kb), cache(vb), cache(kb), cache(vb));
            let (mut q1, mut k1, mut v1) = (on_gpu(&gpu, &q), on_gpu(&gpu, &k), on_gpu(&gpu, &v));
            gpu.fwht(&mut q1, 0, rows * qw, 128).unwrap();
            gpu.fwht(&mut k1, 0, rows * kvw, 128).unwrap();
            gpu.fwht(&mut v1, 0, rows * kvw, 64).unwrap();
            gpu.kv_store_quant(&k1, &mut kd1, from, rows, kvw, types.0).unwrap();
            gpu.kv_store_quant(&v1, &mut vd1, from, rows, kvw, types.1).unwrap();
            let (mut q2, k2, v2) = (on_gpu(&gpu, &q), on_gpu(&gpu, &k), on_gpu(&gpu, &v));
            gpu.kv_rotate_store(&mut q2, &k2, &v2, (&mut kd2, &mut vd2), from, rows, (qw, kvw), (128, 64), types, None)
                .unwrap();
            assert_same_bits("q", &back(&gpu, &q2, rows * qw), &back(&gpu, &q1, rows * qw));
            for (name, a, b, bytes) in [("k", &kd1, &kd2, kb), ("v", &vd1, &vd2, vb)] {
                let (mut x, mut y) = (vec![0u8; (from + rows) * bytes], vec![0u8; (from + rows) * bytes]);
                gpu.device().download(a, 0, &mut x).unwrap();
                gpu.device().download(b, 0, &mut y).unwrap();
                assert!(x == y, "{name} {types:?}: the stored bytes differ");
            }
        }
        // With RoPE first (heads of 128, the whole chunk): as rope_qk, the query's scale and then the rotation and
        // store. All of a head, pairs side by side; 96 of 128 in neox pairs with a scale; 64 with another; the table
        // from element 5.
        for (n_rot, neox, q_scale) in [(128, false, None), (96, true, Some(0.125f32)), (64, false, Some(0.3))] {
            let types = (CacheType::Q8_0, CacheType::Q8_0);
            let mut table = vec![0.0f32; 5];
            table.extend(floats(84, rows * n_rot, 1.0));
            let cs = on_gpu(&gpu, &table);
            let (kb, vb) = (types.0.row_bytes(kvw), types.1.row_bytes(kvw));
            let cache = |bytes: usize| gpu.device().allocate_zeroed((from + rows) * bytes).unwrap();
            let (mut kd1, mut vd1, mut kd2, mut vd2) = (cache(kb), cache(vb), cache(kb), cache(vb));
            let (mut q1, mut k1, v1) = (on_gpu(&gpu, &q), on_gpu(&gpu, &k), on_gpu(&gpu, &v));
            gpu.rope_qk(&mut q1, &mut k1, &cs, 5, rows, qw / 128, kvw / 128, 128, n_rot, neox).unwrap();
            if let Some(scale) = q_scale {
                gpu.scale(&mut q1, 0, rows * qw, scale).unwrap();
            }
            gpu.kv_rotate_store(&mut q1, &k1, &v1, (&mut kd1, &mut vd1), from, rows, (qw, kvw), (128, 64), types, None)
                .unwrap();
            let (mut q2, k2, v2) = (on_gpu(&gpu, &q), on_gpu(&gpu, &k), on_gpu(&gpu, &v));
            let rope = KvRope { cs: &cs, cs_at: 5, n_rot, neox, q_scale };
            let stores = (&mut kd2, &mut vd2);
            gpu.kv_rotate_store(&mut q2, &k2, &v2, stores, from, rows, (qw, kvw), (128, 64), types, Some(rope))
                .unwrap();
            assert_same_bits(&format!("q, RoPE of {n_rot}"), &back(&gpu, &q2, rows * qw), &back(&gpu, &q1, rows * qw));
            for (name, a, b, bytes) in [("k", &kd1, &kd2, kb), ("v", &vd1, &vd2, vb)] {
                let (mut x, mut y) = (vec![0u8; (from + rows) * bytes], vec![0u8; (from + rows) * bytes]);
                gpu.device().download(a, 0, &mut x).unwrap();
                gpu.device().download(b, 0, &mut y).unwrap();
                assert!(x == y, "{name}, RoPE of {n_rot}: the stored bytes differ");
            }
        }
    }

    /// The CPU's attention for one layer, as `Model::attention` computes it.
    #[allow(clippy::too_many_arguments)]
    fn cpu_attention(
        q: &[f32],
        kc: &[half::f16],
        vc: &[half::f16],
        ranges: &[(usize, usize)],
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        kq_scale: f32,
    ) -> Vec<f32> {
        let kvw = n_head_kv * d;
        let mut out = vec![0.0f32; ranges.len() * n_head * d];
        for (t, &(lo, hi)) in ranges.iter().enumerate() {
            for h in 0..n_head {
                let kv_head = h / (n_head / n_head_kv);
                let qh = &q[(t * n_head + h) * d..(t * n_head + h + 1) * d];
                let row = |c: &[half::f16], j: usize| -> Vec<f32> {
                    c[j * kvw + kv_head * d..j * kvw + (kv_head + 1) * d].iter().map(|v| v.to_f32()).collect()
                };
                let mut scores: Vec<f32> = (lo..hi).map(|j| kq_scale * dot::dot(qh, &row(kc, j))).collect();
                kernels::softmax(&mut scores);
                let o = &mut out[(t * n_head + h) * d..(t * n_head + h + 1) * d];
                let rows: Vec<Vec<f32>> = (lo..hi).map(|j| row(vc, j)).collect();
                let terms = (lo..hi).zip(&scores).zip(&rows).map(|((j, &s), r)| (j, s, &r[..]));
                kernels::dot::weighted_sum(o, terms, &mut Vec::new());
            }
        }
        out
    }

    /// `Model::linear_attention`'s gated delta rule, written out as the CPU computes it: state[h] (key index
    /// i, value index j) decays, the read sum over i in order, the update, the output sum over i in order.
    #[allow(clippy::too_many_arguments)]
    fn cpu_gated_delta(
        conv: &[f32],
        g: &[f32],
        beta: &[f32],
        state: &mut [f32],
        n: usize,
        hv: usize,
        hk: usize,
        s: usize,
        width: usize,
    ) -> Vec<f32> {
        let kd = hk * s;
        let root = (s as f32).sqrt();
        let mut out = vec![0.0f32; n * hv * s];
        for h in 0..hv {
            let kh = h % hk;
            let st = &mut state[h * s * s..(h + 1) * s * s];
            for t in 0..n {
                let row = &conv[t * width..(t + 1) * width];
                let (qq, kk, vv) =
                    (&row[kh * s..(kh + 1) * s], &row[kd + kh * s..kd + (kh + 1) * s], &row[2 * kd + h * s..]);
                let decay = math::exp(g[t * hv + h]);
                st.iter_mut().for_each(|x| *x *= decay);
                let mut read = vec![0.0f32; s];
                for (i, &ki) in kk.iter().enumerate() {
                    for (r, &x) in read.iter_mut().zip(&st[i * s..(i + 1) * s]) {
                        *r += ki * x;
                    }
                }
                let b = beta[t * hv + h];
                let delta: Vec<f32> = (0..s).map(|j| (vv[j] - read[j]) * b).collect();
                for (i, &ki) in kk.iter().enumerate() {
                    for (x, &dj) in st[i * s..(i + 1) * s].iter_mut().zip(&delta) {
                        *x += ki * dj;
                    }
                }
                let mut acc = vec![0.0f32; s];
                for (i, &qi) in qq.iter().enumerate() {
                    for (r, &x) in acc.iter_mut().zip(&st[i * s..(i + 1) * s]) {
                        *r += qi * x;
                    }
                }
                for j in 0..s {
                    out[(t * hv + h) * s + j] = acc[j] / root;
                }
            }
        }
        out
    }

    /// The GPU's gated delta rule gives the CPU's bits: with a state of 128 (kept in registers) and of 64,
    /// for one token and for runs of tokens, with a state that is carried from one call to the next.
    #[test]
    fn gated_delta_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (s, hv, hk) in [(128usize, 4usize, 2usize), (64, 2, 1)] {
            let width = 2 * hk * s + hv * s;
            let mut want_state = floats(70 + s as u64, hv * s * s, 0.5);
            let mut state_gpu = on_gpu(&gpu, &want_state);
            for (call, n) in [1usize, 37, 5, 2, 64].into_iter().enumerate() {
                let conv = floats(71 + call as u64, n * width, 1.0);
                let g = floats(72 + call as u64, n * hv, 0.3);
                let beta: Vec<f32> = floats(73 + call as u64, n * hv, 0.5).iter().map(|b| 0.5 + b).collect();
                let want = cpu_gated_delta(&conv, &g, &beta, &mut want_state, n, hv, hk, s, width);
                let (conv_gpu, g_gpu, beta_gpu) = (on_gpu(&gpu, &conv), on_gpu(&gpu, &g), on_gpu(&gpu, &beta));
                let mut out = gpu.device().allocate(4 * want.len()).unwrap();
                gpu.gated_delta(
                    &conv_gpu,
                    &g_gpu,
                    &beta_gpu,
                    &mut state_gpu,
                    &mut out,
                    n,
                    hv,
                    hk,
                    s,
                    width,
                    false,
                    None,
                    0,
                )
                .unwrap();
                assert_same_bits(&format!("gated delta, state {s}, call {call}"), &back(&gpu, &out, want.len()), &want);
                assert_same_bits(
                    &format!("gated delta state after call {call}, state {s}"),
                    &back(&gpu, &state_gpu, want_state.len()),
                    &want_state,
                );
            }
        }
    }

    /// bailingmoe3's delta rule (`gated_delta` of model/recurrent.rs with `Decay::PerChannel`), written out as the
    /// CPU computes it: row i of head h's state multiplied by decay[(t * hv + h) * s + i], then as
    /// `cpu_gated_delta` with as many key heads as value heads.
    #[allow(clippy::too_many_arguments)]
    fn cpu_gated_delta_kda(
        conv: &[f32],
        decay: &[f32],
        beta: &[f32],
        state: &mut [f32],
        n: usize,
        hv: usize,
        s: usize,
        width: usize,
    ) -> Vec<f32> {
        let kd = hv * s;
        let root = (s as f32).sqrt();
        let mut out = vec![0.0f32; n * hv * s];
        for h in 0..hv {
            let st = &mut state[h * s * s..(h + 1) * s * s];
            for t in 0..n {
                let row = &conv[t * width..(t + 1) * width];
                let (qq, kk, vv) =
                    (&row[h * s..(h + 1) * s], &row[kd + h * s..kd + (h + 1) * s], &row[2 * kd + h * s..]);
                let factors = &decay[(t * hv + h) * s..(t * hv + h + 1) * s];
                for (row, &f) in st.chunks_exact_mut(s).zip(factors) {
                    row.iter_mut().for_each(|x| *x *= f);
                }
                let mut read = vec![0.0f32; s];
                for (i, &ki) in kk.iter().enumerate() {
                    for (r, &x) in read.iter_mut().zip(&st[i * s..(i + 1) * s]) {
                        *r += ki * x;
                    }
                }
                let b = beta[t * hv + h];
                let delta: Vec<f32> = (0..s).map(|j| (vv[j] - read[j]) * b).collect();
                for (i, &ki) in kk.iter().enumerate() {
                    for (x, &dj) in st[i * s..(i + 1) * s].iter_mut().zip(&delta) {
                        *x += ki * dj;
                    }
                }
                let mut acc = vec![0.0f32; s];
                for (i, &qi) in qq.iter().enumerate() {
                    for (r, &x) in acc.iter_mut().zip(&st[i * s..(i + 1) * s]) {
                        *r += qi * x;
                    }
                }
                for j in 0..s {
                    out[(t * hv + h) * s + j] = acc[j] / root;
                }
            }
        }
        out
    }

    /// The GPU's KDA delta rule gives the CPU's bits, for one token and for runs of tokens, with a state carried
    /// from one call to the next, for Ling 3.0's state of 128 (both register kernels) and a smaller one (the plain
    /// kernel).
    #[test]
    fn kda_delta_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (s, hv) in [(128usize, 3usize), (64, 2)] {
            let width = 3 * hv * s;
            let mut want_state = floats(80 + s as u64, hv * s * s, 0.5);
            let mut state_gpu = on_gpu(&gpu, &want_state);
            // For a state of 128, 1 token takes gated_delta_kda_128 and 37, 2 and 9 the shared kernel; 64, the plain one.
            for (call, n) in [1usize, 37, 2, 9].into_iter().enumerate() {
                let conv = floats(81 + call as u64, n * width, 1.0);
                // Factors in (0, 1], as exp of a log decay at or below 0.
                let decay: Vec<f32> =
                    floats(82 + call as u64, n * hv * s, 2.0).iter().map(|g| math::exp(-g.abs())).collect();
                let beta: Vec<f32> = floats(83 + call as u64, n * hv, 0.5).iter().map(|b| 0.5 + b).collect();
                let want = cpu_gated_delta_kda(&conv, &decay, &beta, &mut want_state, n, hv, s, width);
                let (conv_gpu, decay_gpu, beta_gpu) = (on_gpu(&gpu, &conv), on_gpu(&gpu, &decay), on_gpu(&gpu, &beta));
                let mut out = gpu.device().allocate(4 * want.len()).unwrap();
                gpu.gated_delta_kda(
                    &conv_gpu,
                    &decay_gpu,
                    &beta_gpu,
                    &mut state_gpu,
                    &mut out,
                    n,
                    hv,
                    s,
                    width,
                    None,
                    0,
                )
                .unwrap();
                assert_same_bits(&format!("KDA delta, state {s}, call {call}"), &back(&gpu, &out, want.len()), &want);
                assert_same_bits(
                    &format!("KDA delta state after call {call}, state {s}"),
                    &back(&gpu, &state_gpu, want_state.len()),
                    &want_state,
                );
            }
        }
    }

    /// The GPU's KDA gates give the CPU's bits (`Model::kda_attention`): exp(sigmoid((f + dt) * a) * lower) per
    /// channel and sigmoid(beta) per head.
    #[test]
    fn kda_gates_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (n, heads, s, lower) = (7usize, 3usize, 64usize, -5.0f32);
        let f = floats(90, n * heads * s, 3.0);
        let beta = floats(91, n * heads, 3.0);
        let dt = floats(92, heads * s, 1.0);
        let a: Vec<f32> = floats(93, heads, 1.0).iter().map(|x| 0.5 + x.abs()).collect();
        let want_f: Vec<f32> = f
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let c = i % (heads * s);
                math::exp(math::sigmoid((x + dt[c]) * a[c / s]) * lower)
            })
            .collect();
        let want_beta: Vec<f32> = beta.iter().map(|&b| math::sigmoid(b)).collect();
        let (mut f_gpu, mut beta_gpu) = (on_gpu(&gpu, &f), on_gpu(&gpu, &beta));
        let (dt_gpu, a_gpu) = (gpu.upload_vector(&dt).unwrap().unwrap(), gpu.upload_vector(&a).unwrap().unwrap());
        gpu.kda_gates(&mut f_gpu, &mut beta_gpu, &dt_gpu, &a_gpu, heads, s, lower, n * heads * s, n * heads).unwrap();
        assert_same_bits("KDA decay factors", &back(&gpu, &f_gpu, want_f.len()), &want_f);
        assert_same_bits("KDA beta", &back(&gpu, &beta_gpu, want_beta.len()), &want_beta);
    }

    /// Rows moved to a buffer's front are those rows, whether the two places overlap, touch or lie apart, and by many copies or
    /// few.
    #[test]
    fn rows_move_to_the_front_of_their_buffer() {
        let Some((gpu, _guard)) = gpu() else { return };
        let bytes: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        for (from, len) in [(0, 64), (64, 0), (4, 4000), (64, 100), (64, 64), (500, 3596), (3000, 1000), (448, 3584)] {
            let mut buffer = gpu.device().allocate(bytes.len()).unwrap();
            gpu.device().upload(&bytes, &mut buffer, 0).unwrap();
            super::move_to_front(gpu.device(), &mut buffer, from, len).unwrap();
            let mut got = vec![0u8; len];
            gpu.device().download(&buffer, 0, &mut got).unwrap();
            assert_eq!(got, bytes[from..from + len], "{len} bytes from {from}");
        }
    }

    /// qwen4exp's mixer kernels against the CPU's arithmetic (`Model::hc_mix`'s steps, `Model::hc_combine`) and
    /// `kernels::silu`.
    #[test]
    fn hyper_kernels_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (n, hc, d) = (3usize, 4usize, 40usize);
        let inv = 1.0f32 / hc as f32;
        let (g, gate) = (floats(140, n * hc * d, 3.0), floats(145, n * hc * d, 5.0));
        let mut want = vec![0.0f32; n * d];
        for t in 0..n {
            let out = &mut want[t * d..(t + 1) * d];
            for s in 0..hc {
                let at = (t * hc + s) * d;
                for ((o, v), w) in out.iter_mut().zip(&g[at..at + d]).zip(&gate[at..at + d]) {
                    let v = v * math::sigmoid(*w);
                    *o = if s == 0 { v } else { *o + v };
                }
            }
            out.iter_mut().for_each(|v| *v *= inv);
        }
        let mut out = on_gpu(&gpu, &vec![0.0f32; n * d]);
        gpu.hc_gate_mean(&mut on_gpu(&gpu, &g), &on_gpu(&gpu, &gate), &mut out, n, (hc, d), inv).unwrap();
        assert_same_bits("hc mean", &back(&gpu, &out, n * d), &want);
        // The steps between the mixer's products: the first lr of a token's values through silu, the last hc as they are.
        let lr = d - hc;
        let scaled: Vec<f32> = g[..n * d].iter().map(|v| v * inv).collect();
        let mut want_lo: Vec<f32> = scaled.chunks(d).flat_map(|row| &row[..lr]).copied().collect();
        crate::kernels::silu(&mut want_lo);
        let want_inject: Vec<f32> = scaled.chunks(d).flat_map(|row| &row[lr..]).copied().collect();
        let (mut lo, mut inject) = (on_gpu(&gpu, &vec![0.0; n * lr]), on_gpu(&gpu, &vec![0.0; n * hc]));
        gpu.hc_split(&on_gpu(&gpu, &g[..n * d]), &mut lo, &mut inject, n, (lr, hc), inv).unwrap();
        assert_same_bits("hc split, silu", &back(&gpu, &lo, n * lr), &want_lo);
        assert_same_bits("hc split, inject", &back(&gpu, &inject, n * hc), &want_inject);
        let (r, o, inject) = (floats(141, n * hc * d, 2.0), floats(142, n * d, 2.0), floats(143, n * hc, 4.0));
        let mut want = r.clone();
        for t in 0..n {
            for s in 0..hc {
                let scale = 2.0 * math::sigmoid(inject[t * hc + s]);
                for i in 0..d {
                    want[(t * hc + s) * d + i] += o[t * d + i] * scale;
                }
            }
        }
        let mut r_gpu = on_gpu(&gpu, &r);
        gpu.hc_combine(&mut r_gpu, &on_gpu(&gpu, &o), &on_gpu(&gpu, &inject), n, hc, d).unwrap();
        assert_same_bits("hc combine", &back(&gpu, &r_gpu, n * hc * d), &want);
        let x = floats(144, 500, 8.0);
        let mut want = x.clone();
        crate::kernels::silu(&mut want);
        let mut x_gpu = on_gpu(&gpu, &x);
        gpu.silu_inplace(&mut x_gpu, x.len()).unwrap();
        assert_same_bits("silu", &back(&gpu, &x_gpu, x.len()), &want);
    }

    /// nemochonk's kernels against the CPU functions: the bounded activation, the streams' read and write, the gates, and
    /// the delta product over two calls (the state carried between them), with the state after each token kept too.
    #[test]
    fn nemochonk_kernels_give_the_bits_of_the_cpu() {
        use crate::model::nemochonk::{DeltaSizes, delta_product, relu2_clamped};
        let Some((gpu, _guard)) = gpu() else { return };
        let vector = |v: &[f32]| gpu.upload_vector(v).unwrap().unwrap();
        let x = floats(210, 1000, 40.0);
        let mut want = x.clone();
        relu2_clamped(&mut want, 16.0);
        let mut x_gpu = on_gpu(&gpu, &x);
        nemochonk::relu_sqr_clamped(&gpu, &mut x_gpu, x.len(), 16.0).unwrap();
        assert_same_bits("bounded relu2", &back(&gpu, &x_gpu, x.len()), &want);
        // Three streams of 300 values: read from value 40 on; written with a mix that is diagonal but for one weight.
        let (hc, len, from) = (3usize, 300usize, 40usize);
        let (streams, y, w) = (floats(211, hc * len, 3.0), floats(212, len, 3.0), floats(213, hc, 1.0));
        let want: Vec<f32> =
            (from..len).map(|i| (0..hc).fold(0.0f32, |acc, s| acc + streams[s * len + i] * w[s])).collect();
        let (mut s_gpu, mut out) = (on_gpu(&gpu, &streams), on_gpu(&gpu, &vec![0.0f32; len - from]));
        nemochonk::streams_read(&gpu, &s_gpu, &vector(&w), &mut out, len, from, len - from).unwrap();
        assert_same_bits("streams read", &back(&gpu, &out, len - from), &want);
        let m = [0.98f32, 0.0, 0.0, 0.0, 0.97, 0.1, 0.0, 0.0, 0.99, 0.3, 0.2, 0.7];
        let want: Vec<f32> = (0..hc * len)
            .map(|at| {
                let (s, i) = (at / len, at % len);
                let mixed = (0..hc)
                    .filter(|r| m[s * hc + r] != 0.0)
                    .fold(0.0f32, |acc, r| acc + streams[r * len + i] * m[s * hc + r]);
                mixed + y[i] * m[hc * hc + s]
            })
            .collect();
        nemochonk::streams_write(&gpu, &mut s_gpu, &on_gpu(&gpu, &y), &vector(&m), hc, len).unwrap();
        assert_same_bits("streams write", &back(&gpu, &s_gpu, hc * len), &want);
        // The gates and the delta product: calls of 1, 5 and 2 tokens.
        let sizes = DeltaSizes { heads: 3, d: 128, v: 64, updates: 3 };
        let (heads, width, size) = (3usize, 3 * (128 + 3 * (128 + 64)), 3 * 128 * 64);
        let (dt, a) = (floats(214, heads, 1.0), floats(215, heads, 1.0).iter().map(|v| -v.abs()).collect::<Vec<_>>());
        let mut state = floats(216, size, 0.1);
        let mut state_gpu = on_gpu(&gpu, &state);
        for (call, n) in [1usize, 5, 2].into_iter().enumerate() {
            let seed = 220 + 10 * call as u64;
            let (conv, alpha, beta) =
                (floats(seed, n * width, 0.2), floats(seed + 1, n * heads, 2.0), floats(seed + 2, n * heads * 3, 2.0));
            let (mut a_gpu, mut b_gpu) = (on_gpu(&gpu, &alpha), on_gpu(&gpu, &beta));
            nemochonk::delta_product_gates(&gpu, &mut a_gpu, &mut b_gpu, &vector(&dt), &vector(&a), n, sizes).unwrap();
            let g: Vec<f32> =
                alpha.iter().enumerate().map(|(i, v)| math::softplus(v + dt[i % heads]) * a[i % heads]).collect();
            let beta: Vec<f32> = beta.iter().map(|&v| math::sigmoid(v)).collect();
            assert_same_bits("decays", &back(&gpu, &a_gpu, n * heads), &g);
            assert_same_bits("betas", &back(&gpu, &b_gpu, n * heads * 3), &beta);
            let part = |from: usize, to: usize| -> Vec<f32> {
                conv.chunks_exact(width).flat_map(|r| r[from..to].iter().copied()).collect()
            };
            let (q, k, v) = (part(0, 384), part(384, 1536), part(1536, width));
            let decay: Vec<f32> = g.iter().map(|&g| math::exp(g)).collect();
            // A token at a time, for the state after each; the kernel takes them in one call.
            let (mut want, mut states) = (Vec::new(), Vec::new());
            for t in 0..n {
                let row = |x: &[f32]| x[t * x.len() / n..(t + 1) * x.len() / n].to_vec();
                let (q, k, v, decay, beta) = (row(&q), row(&k), row(&v), row(&decay), row(&beta));
                want.extend(delta_product(&q, &k, &v, &decay, &beta, &mut state, 1, sizes));
                states.extend_from_slice(&state);
            }
            let mut out = on_gpu(&gpu, &vec![0.0f32; n * heads * 64]);
            let mut snaps = on_gpu(&gpu, &vec![0.0f32; (n + 1) * size]);
            let conv_gpu = on_gpu(&gpu, &conv);
            // Without the states kept too, on a copy of the state: the same output.
            let (mut copy, mut plain) = (on_gpu(&gpu, &back(&gpu, &state_gpu, size)), on_gpu(&gpu, &want));
            nemochonk::delta_product(&gpu, &conv_gpu, &a_gpu, &b_gpu, &mut copy, &mut plain, n, width, sizes, None, 0)
                .unwrap();
            let snap = Some((&mut snaps, 1));
            nemochonk::delta_product(
                &gpu,
                &conv_gpu,
                &a_gpu,
                &b_gpu,
                &mut state_gpu,
                &mut out,
                n,
                width,
                sizes,
                snap,
                0,
            )
            .unwrap();
            assert_same_bits("delta product", &back(&gpu, &out, want.len()), &want);
            assert_same_bits("delta product, no states kept", &back(&gpu, &plain, want.len()), &want);
            assert_same_bits("its state", &back(&gpu, &state_gpu, size), &state);
            assert_same_bits("its state, none kept", &back(&gpu, &copy, size), &state);
            assert_same_bits("states after each token", &back(&gpu, &snaps, (n + 1) * size)[size..], &states);
        }
    }

    /// nemotron_h_moe's kernels against the CPU functions: the convolution's bias and silu, relu2, and the Mamba-2
    /// scan with its skip over two calls (the state carried between them), with heads of other size than the state
    /// (as in Nemotron 3.5 Lightning, 64 rows of 128 values) and two heads per group.
    #[test]
    fn nemotron_kernels_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        // bias, then silu
        let (width, rows) = (24usize, 5usize);
        let y = floats(110, width * rows, 6.0);
        let b = floats(111, width, 2.0);
        let mut want: Vec<f32> = y.iter().enumerate().map(|(i, v)| v + b[i % width]).collect();
        math::silu_slice(&mut want);
        let mut y_gpu = on_gpu(&gpu, &y);
        gpu.bias_silu(&mut y_gpu, &gpu.upload_vector(&b).unwrap().unwrap(), width, y.len()).unwrap();
        assert_same_bits("bias and silu", &back(&gpu, &y_gpu, y.len()), &want);
        // relu2
        let x = floats(112, 1000, 4.0);
        let mut want = x.clone();
        crate::model::nemotron_h::relu2(&mut want);
        let mut x_gpu = on_gpu(&gpu, &x);
        gpu.relu_sqr(&mut x_gpu, x.len()).unwrap();
        assert_same_bits("relu2", &back(&gpu, &x_gpu, x.len()), &want);
        // the scan, two calls, the second a token at a time; the second sizes are those whose state is held in registers, more tokens
        // than it takes in at once and not a whole number of times as many
        for (shape, calls) in [((4usize, 8usize, 2usize, 16usize), [3usize, 4]), ((4, 64, 2, 128), [37, 2])] {
            let (heads, p, groups, ns) = shape;
            let (di, ch) = (heads * p, heads * p + 2 * groups * ns);
            let (zw, dt_at) = (di + ch + heads + 3, di + ch);
            let dt_bias = floats(113, heads, 1.0);
            let a: Vec<f32> = floats(114, heads, 1.0).iter().map(|v| -0.2 - v.abs()).collect();
            let d = floats(115, heads, 1.0);
            let mut cpu_state = vec![0.0f32; di * ns];
            let mut state_gpu = on_gpu(&gpu, &vec![0.0f32; di * ns]);
            let (bias_g, a_g, d_g) = [&dt_bias, &a, &d].map(|v| gpu.upload_vector(v).unwrap().unwrap()).into();
            for (call, n) in calls.into_iter().enumerate() {
                let xbc = floats(120 + call as u64, n * ch, 2.0);
                let zx = floats(130 + call as u64, n * zw, 3.0);
                let (mut x, mut bm, mut cm, mut dt) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for t in 0..n {
                    let row = &xbc[t * ch..(t + 1) * ch];
                    x.extend_from_slice(&row[..di]);
                    bm.extend_from_slice(&row[di..di + groups * ns]);
                    cm.extend_from_slice(&row[di + groups * ns..]);
                    dt.extend(zx[t * zw + dt_at..t * zw + dt_at + heads].iter().zip(&dt_bias).map(|(v, b)| v + b));
                }
                let mut want =
                    crate::model::nemotron_h::ssm_scan(&x, &dt, &a, &bm, &cm, &mut cpu_state, n, heads, p, groups, ns);
                for (i, (yv, xv)) in want.iter_mut().zip(&x).enumerate() {
                    *yv += xv * d[(i % di) / p];
                }
                let mut y_gpu = on_gpu(&gpu, &vec![0.0f32; n * di]);
                let (xbc_g, zx_g) = (on_gpu(&gpu, &xbc), on_gpu(&gpu, &zx));
                let sizes = (heads, p, groups, ns);
                if call == 0 {
                    gpu.mamba2_scan(
                        &xbc_g,
                        &zx_g,
                        &bias_g,
                        &a_g,
                        &d_g,
                        &mut state_gpu,
                        &mut y_gpu,
                        n,
                        sizes,
                        ch,
                        zw,
                        dt_at,
                        0,
                    )
                    .unwrap();
                } else {
                    // A token at a time (as where the state after each is kept): the same values.
                    for t in 0..n {
                        let (x, z, b) = (&xbc_g, &zx_g, &bias_g);
                        gpu.mamba2_scan(x, z, b, &a_g, &d_g, &mut state_gpu, &mut y_gpu, 1, sizes, ch, zw, dt_at, t)
                            .unwrap();
                    }
                }
                assert_same_bits("Mamba-2 scan", &back(&gpu, &y_gpu, n * di), &want);
                // The GPU's state is each head's CPU state transposed.
                let got = back(&gpu, &state_gpu, di * ns);
                let mut transposed = vec![0.0f32; di * ns];
                for h in 0..heads {
                    for i in 0..p {
                        for j in 0..ns {
                            transposed[(h * ns + j) * p + i] = cpu_state[(h * p + i) * ns + j];
                        }
                    }
                }
                assert_same_bits("Mamba-2 state", &got, &transposed);
            }
        }
    }

    /// A window of states (`StateWindow`, speculative decoding): the gated delta kernels and `ssm_conv_history`
    /// write the states after each token of a call, which are the states a call of just those tokens leaves.
    #[test]
    fn the_states_after_each_token_are_kept() {
        let Some((gpu, _guard)) = gpu() else { return };
        // A state of 128 for 1 token (gated_delta_128), 2 and 9 (gated_delta_128_shared from DELTA_SHARED_FROM);
        // of 64 (gated_delta).
        for (s, hv, hk) in [(128usize, 4usize, 2usize), (64, 2, 1)] {
            let width = 2 * hk * s + hv * s;
            for n in [1usize, 2, 5, 9] {
                let start = floats(80 + s as u64, hv * s * s, 0.5);
                let conv = floats(81 + n as u64, n * width, 1.0);
                let g = floats(82 + n as u64, n * hv, 0.3);
                let beta: Vec<f32> = floats(83 + n as u64, n * hv, 0.5).iter().map(|b| 0.5 + b).collect();
                let (conv_gpu, g_gpu, beta_gpu) = (on_gpu(&gpu, &conv), on_gpu(&gpu, &g), on_gpu(&gpu, &beta));
                let mut state_gpu = on_gpu(&gpu, &start);
                let mut out = gpu.device().allocate(4 * n * hv * s).unwrap();
                let size = hv * s * s;
                // Slots 1 .. n + 1 of a window of n + 2.
                let mut snaps = gpu.device().allocate_zeroed(4 * (n + 2) * size).unwrap();
                gpu.gated_delta(
                    &conv_gpu,
                    &g_gpu,
                    &beta_gpu,
                    &mut state_gpu,
                    &mut out,
                    n,
                    hv,
                    hk,
                    s,
                    width,
                    false,
                    Some((&mut snaps, 1)),
                    0,
                )
                .unwrap();
                let slots = back(&gpu, &snaps, (n + 2) * size);
                let mut want = start.clone();
                for t in 0..n {
                    let row = &conv[t * width..(t + 1) * width];
                    cpu_gated_delta(
                        row,
                        &g[t * hv..(t + 1) * hv],
                        &beta[t * hv..(t + 1) * hv],
                        &mut want,
                        1,
                        hv,
                        hk,
                        s,
                        width,
                    );
                    assert_same_bits(
                        &format!("state {s}, {n} tokens, after token {t}"),
                        &slots[(t + 1) * size..(t + 2) * size],
                        &want,
                    );
                }
                assert_same_bits(&format!("state {s}, {n} tokens, the state"), &back(&gpu, &state_gpu, size), &want);
            }
        }
        // The convolution's histories: those calls of one token leave, one after another.
        let (width, taps) = (40usize, 4usize);
        let hist = (taps - 1) * width;
        for n in [1usize, 3, 6] {
            let x = floats(90 + n as u64, n * width, 1.0);
            let w = floats(91, width * taps, 1.0);
            let start = floats(92, hist, 1.0);
            let w_gpu = gpu.upload_vector(&w).unwrap().unwrap();
            let (x_gpu, mut state) = (on_gpu(&gpu, &x), on_gpu(&gpu, &start));
            let mut y = gpu.device().allocate(4 * n * width).unwrap();
            let mut snaps = gpu.device().allocate_zeroed(4 * (n + 1) * hist).unwrap();
            gpu.ssm_conv(&x_gpu, &mut state, &w_gpu, &mut y, n, width, taps, true, Some((&mut snaps, 1))).unwrap();
            let slots = back(&gpu, &snaps, (n + 1) * hist);
            let mut one = on_gpu(&gpu, &start);
            for t in 0..n {
                let xt = on_gpu(&gpu, &x[t * width..(t + 1) * width]);
                let mut yt = gpu.device().allocate(4 * width).unwrap();
                gpu.ssm_conv(&xt, &mut one, &w_gpu, &mut yt, 1, width, taps, true, None).unwrap();
                assert_same_bits(
                    &format!("history, {n} tokens, after token {t}"),
                    &slots[(t + 1) * hist..(t + 2) * hist],
                    &back(&gpu, &one, hist),
                );
            }
        }
    }

    /// The chunked gated delta rule, emulated on the CPU: per value head and chunk of 16
    /// tokens, the nine steps of delta.cu's header with the same BF16 splitting and order of products; each
    /// tensor-core MMA taken as the exact sum of its 16 products added to the accumulator (NVIDIA does not
    /// specify the order inside one). State [key][value]; the same arguments as `cpu_gated_delta`.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn cpu_gated_delta_chunked(
        conv: &[f32],
        g: &[f32],
        beta: &[f32],
        state: &mut [f32],
        n: usize,
        hv: usize,
        hk: usize,
        width: usize,
    ) -> Vec<f32> {
        const D: usize = 128;
        const C: usize = 16;
        let bf16 = |x: f32| -> f32 {
            let u = x.to_bits();
            f32::from_bits(((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16)
        };
        let split = |x: f32| -> (f32, f32) {
            let h = bf16(x);
            (h, bf16(x - h))
        };
        // acc += sum over k of a(k) b(k), K values 16 at a time, three MMAs a step: lo hi, hi lo, hi hi.
        let product = |mut acc: f32, a: &dyn Fn(usize) -> (f32, f32), b: &dyn Fn(usize) -> (f32, f32), k: usize| {
            for k0 in (0..k).step_by(16) {
                for (la, lb) in [(true, false), (false, true), (false, false)] {
                    let s: f64 = (k0..k0 + 16)
                        .map(|i| {
                            let (ah, al) = a(i);
                            let (bh, bl) = b(i);
                            f64::from(if la { al } else { ah }) * f64::from(if lb { bl } else { bh })
                        })
                        .sum();
                    acc = (f64::from(acc) + s) as f32;
                }
            }
            acc
        };
        let (kd, scale) = (hk * D, 1.0f32 / (D as f32).sqrt());
        let mut out = vec![0.0f32; n * hv * D];
        for h in 0..hv {
            let kh = h % hk;
            let st = &mut state[h * D * D..(h + 1) * D * D];
            for t0 in (0..n).step_by(C) {
                let valid = C.min(n - t0);
                let row = |t: usize| &conv[(t0 + t) * width..(t0 + t + 1) * width];
                let q: Vec<Vec<(f32, f32)>> = (0..C)
                    .map(|t| (0..D).map(|d| split(if t < valid { row(t)[kh * D + d] * scale } else { 0.0 })).collect())
                    .collect();
                let k: Vec<Vec<(f32, f32)>> = (0..C)
                    .map(|t| (0..D).map(|d| split(if t < valid { row(t)[kd + kh * D + d] } else { 0.0 })).collect())
                    .collect();
                // Step 3: Hillis-Steele over 32 lanes, then + 0.
                let mut pre: Vec<f32> = (0..32).map(|t| if t < valid { g[(t0 + t) * hv + h] } else { 0.0 }).collect();
                for offset in [1usize, 2, 4, 8, 16] {
                    let before = pre.clone();
                    for lane in offset..32 {
                        pre[lane] = before[lane] + before[lane - offset];
                    }
                }
                let prefix: Vec<f32> = pre[..C].iter().map(|v| v + 0.0).collect();
                let bt: Vec<f32> = (0..C).map(|t| if t < valid { beta[(t0 + t) * hv + h] } else { 0.0 }).collect();
                let sp: Vec<(f32, f32)> = st.iter().map(|&x| split(x)).collect();
                // Steps 4 and 5.
                let mut delta = vec![vec![(0.0f32, 0.0f32); D]; C];
                let mut base = vec![vec![0.0f32; D]; C];
                for t in 0..C {
                    let decay = (prefix[t]).exp();
                    for v in 0..D {
                        let qs = product(0.0, &|i| q[t][i], &|i| sp[i * D + v], D);
                        let ks = product(0.0, &|i| k[t][i], &|i| sp[i * D + v], D);
                        let vv = if t < valid { row(t)[2 * kd + h * D + v] } else { 0.0 };
                        delta[t][v] = split(bt[t] * (-decay).mul_add(ks, vv));
                        base[t][v] = decay * qs;
                    }
                }
                let mut lower = [[0.0f32; C]; C];
                let mut p = [[(0.0f32, 0.0f32); C]; C];
                for r in 0..C {
                    for c in 0..C {
                        if r < valid && c <= r {
                            let e = (prefix[r] - prefix[c]).exp();
                            let gram = product(0.0, &|i| k[r][i], &|i| k[c][i], D) * e;
                            if c < r {
                                lower[r][c] = gram * bt[r];
                            }
                            p[r][c] = split(product(0.0, &|i| q[r][i], &|i| k[c][i], D) * e);
                        }
                    }
                }
                // Step 6.
                let mut inverse = [[(0.0f32, 0.0f32); C]; C];
                for r in 0..C {
                    let mut x = [0.0f32; C];
                    for c in 0..C {
                        x[c] = if c == r {
                            1.0
                        } else if c < r {
                            -lower[r][c]
                        } else {
                            0.0
                        };
                    }
                    for pivot in (1..r).rev() {
                        let xp = x[pivot];
                        for c in 0..pivot {
                            x[c] = (-xp).mul_add(lower[pivot][c], x[c]);
                        }
                    }
                    for c in 0..C {
                        inverse[r][c] = split(x[c]);
                    }
                }
                // Steps 7 and 8.
                let mut solved = vec![vec![(0.0f32, 0.0f32); D]; C];
                for t in 0..C {
                    for v in 0..D {
                        solved[t][v] = split(product(0.0, &|i| inverse[t][i], &|i| delta[i][v], C));
                    }
                }
                for t in 0..valid {
                    for v in 0..D {
                        out[((t0 + t) * hv + h) * D + v] =
                            base[t][v] + product(0.0, &|i| p[t][i], &|i| solved[i][v], C);
                    }
                }
                // Step 9.
                let last = prefix[valid - 1];
                let u: Vec<Vec<(f32, f32)>> = (0..C)
                    .map(|t| {
                        (0..D).map(|v| split((solved[t][v].0 + solved[t][v].1) * (last - prefix[t]).exp())).collect()
                    })
                    .collect();
                let decay = last.exp();
                for i in 0..D {
                    for v in 0..D {
                        let acc = st[i * D + v] * decay;
                        st[i * D + v] = product(acc, &|t| k[t][i], &|t| u[t][v], C);
                    }
                }
            }
        }
        out
    }

    /// The fast mode's chunked gated delta rule (delta.cu) where the fast mode takes it: the steps of the emulation
    /// above to within the tensor cores' own order of additions, for a whole number of
    /// chunks, a last partial chunk, and a second call that carries the state; and near the recurrence.
    #[test]
    fn chunked_gated_delta_follows_its_reference_steps() {
        let Some((gpu, _guard)) = gpu() else { return };
        if kernels_of(&gpu).unwrap().delta_chunked.is_none()
            || !matches!(gpu.capability, Some((8, 6) | (8, 9) | (12, 0) | (12, 1)))
        {
            eprintln!("note: not a GPU that takes the chunked kernel; nothing to check");
            return;
        }
        let (s, hv, hk) = (128usize, 16usize, 16usize);
        let width = 2 * hk * s + hv * s;
        let mut want_state = floats(80, hv * s * s, 0.05);
        let mut near_state = want_state.clone();
        let mut state_gpu = on_gpu(&gpu, &want_state);
        for (call, n) in [64usize, 70, 100].into_iter().enumerate() {
            // Inputs of a model's size: q and k of norm about 1, decays below 1, beta in (0, 1).
            let conv: Vec<f32> = floats(81 + call as u64, n * width, 1.0)
                .iter()
                .enumerate()
                .map(|(i, &x)| if i % width < 2 * hk * s { x * 0.15 } else { x })
                .collect();
            let g: Vec<f32> = floats(82 + call as u64, n * hv, 0.5).iter().map(|x| -x.abs()).collect();
            let beta: Vec<f32> = floats(83 + call as u64, n * hv, 0.5).iter().map(|b| 0.5 + b).collect();
            let want = cpu_gated_delta_chunked(&conv, &g, &beta, &mut want_state, n, hv, hk, width);
            let near = cpu_gated_delta(&conv, &g, &beta, &mut near_state, n, hv, hk, s, width);
            let (conv_gpu, g_gpu, beta_gpu) = (on_gpu(&gpu, &conv), on_gpu(&gpu, &g), on_gpu(&gpu, &beta));
            let mut out = gpu.device().allocate(4 * want.len()).unwrap();
            gpu.gated_delta(&conv_gpu, &g_gpu, &beta_gpu, &mut state_gpu, &mut out, n, hv, hk, s, width, true, None, 0)
                .unwrap();
            let got = back(&gpu, &out, want.len());
            let got_state = back(&gpu, &state_gpu, want_state.len());
            let worst = |a: &[f32], b: &[f32]| {
                let scale = b.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / scale
            };
            let rms = |a: &[f32], b: &[f32]| {
                let d: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum::<f64>() / a.len() as f64;
                let m: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum::<f64>() / b.len() as f64;
                (d / m).sqrt()
            };
            // Typical results: from the emulated steps about 1e-6 (outputs and state) in root mean square, of the
            // values' own, and from the recurrence about 6e-6; the largest differences around 1e-5 of the largest
            // value. The kernel is several times closer to llama.cpp's steps than to the recurrence.
            let (out_rms, state_rms) = (rms(&got, &want), rms(&got_state, &want_state));
            let (out_far, state_far) = (rms(&got, &near), rms(&got_state, &near_state));
            let (out_err, state_err) = (worst(&got, &want), worst(&got_state, &want_state));
            eprintln!(
                "call {call} ({n} tokens), root mean square: from the reference steps {out_rms:.1e} out, {state_rms:.1e} state; \
                 from the recurrence {out_far:.1e}, {state_far:.1e}"
            );
            assert!(
                out_rms < 4e-6 && state_rms < 2e-6,
                "call {call}: {out_rms:e}, {state_rms:e} from the reference steps"
            );
            assert!(2.0 * out_rms < out_far && 2.0 * state_rms < state_far, "call {call}: not the reference steps");
            assert!(out_err < 3e-5 && state_err < 3e-5, "call {call}: {out_err:e}, {state_err:e} at worst");
        }
    }

    /// The convolution of qwen35 (with silu) and lfm2 (without), a token at a time and for prompts (which a
    /// thread per token and channel computes), call after call on one history, against the CPU's `conv_window`.
    #[test]
    fn the_convolution_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (width, taps, silu) in [(300usize, 4usize, true), (130, 3, false), (64, 1, true)] {
            let w = floats(40 + width as u64, width * taps, 1.0);
            let w_gpu = gpu.upload_vector(&w).unwrap().unwrap();
            let mut history = floats(41, (taps - 1) * width, 1.0);
            let mut state = gpu.device().allocate(4 * history.len().max(1)).unwrap();
            gpu.upload_f32(&history, &mut state, 0).unwrap();
            for (call, n) in [1usize, 2, 40, 1, 3].into_iter().enumerate() {
                let x = floats(42 + call as u64, n * width, 2.0);
                let mut want = crate::model::recurrent::conv_window(&mut history, &x, &w, n, width, taps);
                if silu {
                    crate::kernels::silu(&mut want);
                }
                let x_gpu = on_gpu(&gpu, &x);
                let mut y = gpu.device().allocate(4 * want.len()).unwrap();
                gpu.ssm_conv(&x_gpu, &mut state, &w_gpu, &mut y, n, width, taps, silu, None).unwrap();
                let what = format!("convolution of {taps} taps, {width} channels, call {call}");
                assert_same_bits(&what, &back(&gpu, &y, want.len()), &want);
                assert_same_bits(&format!("history after the {what}"), &back(&gpu, &state, history.len()), &history);
            }
        }
    }

    #[test]
    fn attention_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let (mut flash_cases, mut decode_cases, mut group_cases) = (0, 0, 0);
        // A causal run per token, a sliding window, a single token, and runs not a multiple of 32.
        for (n_head, n_head_kv, d, cached, ranges) in [
            (4, 2, 64, 70, vec![(0, 68), (0, 69), (0, 70)]),
            (8, 8, 128, 40, vec![(30, 40), (0, 1), (5, 37)]),
            (2, 1, 256, 3, vec![(0, 3)]),
            // One token after a long conversation, as when generating; and after a longer one, more than 32
            // spans of keys for the fast way's merge.
            (14, 2, 64, 1500, vec![(0, 1500)]),
            (8, 8, 128, 5000, vec![(0, 5000)]),
            // Prompts (16 tokens or more take the tiled scores): causal, 40 tokens, two tiles and part of a
            // third; a sliding window of 20 over 37 tokens with heads of 80 values (not whole tiles of
            // 32); and a tile with a token that sees nothing.
            (4, 2, 64, 40, (0..40).map(|t| (0, t + 1)).collect()),
            (2, 1, 80, 37, (0..37).map(|t: usize| ((t + 1).saturating_sub(20), t + 1)).collect()),
            (8, 8, 96, 30, (0..18).map(|t| if t == 5 { (7, 7) } else { (t % 9, 30 - t % 7) }).collect()),
            // Prompts with heads longer than one staged piece of 128: 256 and 512 (gemma-4), 136 (the whole
            // groups of 32 end where a piece does, the tail after them), 200 (the tail inside the last piece).
            (2, 1, 256, 20, (0..20).map(|t| (0, t + 1)).collect()),
            (8, 1, 512, 16, (0..16).map(|t| (0, t + 1)).collect()),
            (2, 2, 136, 18, (0..18).map(|t| (0, t + 1)).collect()),
            (4, 1, 200, 17, (0..17).map(|t: usize| ((t + 1).saturating_sub(9), t + 1)).collect()),
            // Prompts whose scores `attention_scores_exact` computes (heads of a multiple of 32): groups of 7
            // query heads (units not whole tiles), heads of 64, 96 and 128 padded to whole groups of 128, after
            // earlier cached tokens, with a sliding window, and a token that sees nothing.
            (14, 2, 64, 90, (0..70).map(|t| (0, t + 21)).collect()),
            (4, 4, 96, 50, (0..50).map(|t: usize| ((t + 1).saturating_sub(13), t + 1)).collect()),
            (8, 2, 128, 33, (0..33).map(|t| if t == 4 { (9, 9) } else { (0, t + 1) }).collect()),
            // Heads of 128 over three tiles of 64 keys, the last part of one, after 50 earlier cached tokens: the
            // fast mode's two stages of K and V (flash.cu) taking turns.
            (4, 2, 128, 150, (0..100).map(|t| (0, t + 51)).collect()),
            (2, 1, 512, 40, (0..40).map(|t| (0, t + 1)).collect()),
            // The fast mode's grouped kernel for few tokens (attention_decode_group_d<d>: groups of 4 to 8, enough key
            // heads by spans of 128 keys for four blocks a multiprocessor): one token after 2,500 keys, heads of 128;
            // a window over keys 100 .. 5,000, heads of 64; two tokens.
            (32, 8, 128, 2500, vec![(0, 2500)]),
            (16, 4, 64, 5000, vec![(100, 5000)]),
            (32, 8, 64, 2600, vec![(0, 2599), (0, 2600)]),
            // deepseek2's absorbed attention: 4 query heads of 576 on one key head, one token and a prompt.
            (4, 1, 576, 300, vec![(0, 300)]),
            (4, 1, 576, 40, (0..40).map(|t| (0, t + 1)).collect()),
            // All 20 of GLM-4.7-Flash's heads at once, one token and a prompt: the values in chunks of 24 (the
            // halving stops at 72, which 20 heads cannot share; `Gpu::attention`).
            (20, 1, 576, 60, vec![(0, 60)]),
            (20, 1, 576, 30, (0..30).map(|t| (0, t + 1)).collect()),
        ] {
            let kvw = n_head_kv * d;
            let to_half = |v: Vec<f32>| -> Vec<half::f16> { v.into_iter().map(half::f16::from_f32).collect() };
            let kc = to_half(floats(60 + d as u64, cached * kvw, 2.0));
            let vc = to_half(floats(61 + d as u64, cached * kvw, 2.0));
            let q = floats(62 + d as u64, ranges.len() * n_head * d, 1.5);
            let kq_scale = 1.0 / (d as f32).sqrt();
            let want = cpu_attention(&q, &kc, &vc, &ranges, n_head, n_head_kv, d, kq_scale);
            let halves = |c: &[half::f16]| -> GpuBuffer {
                let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut buffer = gpu.device().allocate(bytes.len()).unwrap();
                gpu.device().upload(&bytes, &mut buffer, 0).unwrap();
                buffer
            };
            let (kc_gpu, vc_gpu, q_gpu) = (halves(&kc), halves(&vc), on_gpu(&gpu, &q));
            let mut out = gpu.device().allocate(4 * want.len()).unwrap();
            let bounds: Vec<f32> = Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
            let bounds_gpu = on_gpu(&gpu, &bounds);
            gpu.attention(
                &q_gpu,
                0,
                &kc_gpu,
                &vc_gpu,
                &ranges,
                &bounds_gpu,
                0,
                &mut out,
                0,
                n_head,
                n_head_kv,
                d,
                kq_scale,
                false,
                None,
                Default::default(),
            )
            .unwrap();
            assert_same_bits(&format!("attention d {d}"), &back(&gpu, &out, want.len()), &want);
            // The fast mode's prompts (flash.cu, 16 tokens or more, heads of 64, 80, 96, 128, 256 or 512): Q and the
            // softmax weights rounded to f16, the sums in f32 in another order, so close to the CPU's. Its calls of
            // fewer tokens with heads of 32, 64 or 128 (attention_decode_part_d<d>): all in f32 in another order.
            let mut fast = gpu.device().allocate(4 * want.len()).unwrap();
            gpu.attention(
                &q_gpu,
                0,
                &kc_gpu,
                &vc_gpu,
                &ranges,
                &bounds_gpu,
                0,
                &mut fast,
                0,
                n_head,
                n_head_kv,
                d,
                kq_scale,
                true,
                None,
                Default::default(),
            )
            .unwrap();
            let got = back(&gpu, &fast, want.len());
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            // Q and each weight are rounded to f16 (2^-11 of their size): on these values (outputs up to 2) the
            // largest difference is about 6e-4 (d 256), well within the bound below.
            let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                worst <= 2e-3 * largest.max(1.0),
                "fast attention d {d} n {}: {worst} from the CPU's",
                ranges.len()
            );
            if ranges.len() >= 16 && gpu.flash_takes(d) {
                flash_cases += 1;
            }
            if ranges.len() < 16 && matches!(d, 32 | 64 | 128) {
                decode_cases += 1;
                let longest = ranges.iter().map(|&(lo, hi)| hi - lo).max().unwrap_or(0);
                if (2..=8).contains(&(n_head / n_head_kv))
                    && ranges.len() * n_head_kv * longest.div_ceil(128) >= 4 * gpu.multiprocessors()
                {
                    group_cases += 1;
                }
            }
        }
        assert!(flash_cases >= 6, "the fast way ran on {flash_cases} cases");
        assert!(decode_cases >= 3, "the fast way for few tokens ran on {decode_cases} cases");
        assert!(group_cases >= 2 || gpu.multiprocessors() > 40, "the grouped way ran on {group_cases} cases");
    }

    /// flash.cu's heads of 128, 256 and 512 sum the scores in f16 runs; keys and queries so large that a run passes
    /// f16's range must take the f32 sums instead, and give the CPU's values, not infinities or NaN.
    #[test]
    fn flash_scores_beyond_f16_take_f32() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (n_head, n_head_kv, d) in [(4, 1, 128), (2, 1, 256), (8, 1, 512)] {
            flash_scores_beyond_f16(&gpu, n_head, n_head_kv, d);
        }
    }

    fn flash_scores_beyond_f16(gpu: &Gpu, n_head: usize, n_head_kv: usize, d: usize) {
        let cached = 40;
        if !gpu.flash_takes(d) {
            return;
        }
        let ranges: Vec<(usize, usize)> = (0..40).map(|t| (0, t + 1)).collect();
        let to_half = |v: Vec<f32>| -> Vec<half::f16> { v.into_iter().map(half::f16::from_f32).collect() };
        // Whole numbers, which f16 holds exactly (queries to 64, keys to 2,048), so that the rounding of Q to f16 changes
        // nothing: a run of 32 products reaches hundreds of thousands (beyond f16's 65,504) and every score passes
        // SCORE_LIMIT, so every tile must take the f32 sums.
        let whole = |v: Vec<f32>, top: f32| -> Vec<f32> { v.into_iter().map(|x| (x * top).round()).collect() };
        let kc = to_half(whole(floats(70, cached * n_head_kv * d, 1.0), 2048.0));
        let vc = to_half(floats(71, cached * n_head_kv * d, 2.0));
        let q = whole(floats(72, ranges.len() * n_head * d, 1.0), 64.0);
        let kq_scale = 1.0 / (d as f32).sqrt();
        let want = cpu_attention(&q, &kc, &vc, &ranges, n_head, n_head_kv, d, kq_scale);
        let halves = |c: &[half::f16]| -> GpuBuffer {
            let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut buffer = gpu.device().allocate(bytes.len()).unwrap();
            gpu.device().upload(&bytes, &mut buffer, 0).unwrap();
            buffer
        };
        let (kc_gpu, vc_gpu, q_gpu) = (halves(&kc), halves(&vc), on_gpu(gpu, &q));
        let bounds: Vec<f32> = Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
        let bounds_gpu = on_gpu(gpu, &bounds);
        let mut fast = gpu.device().allocate(4 * want.len()).unwrap();
        gpu.attention(
            &q_gpu,
            0,
            &kc_gpu,
            &vc_gpu,
            &ranges,
            &bounds_gpu,
            0,
            &mut fast,
            0,
            n_head,
            n_head_kv,
            d,
            kq_scale,
            true,
            None,
            Default::default(),
        )
        .unwrap();
        let got = back(gpu, &fast, want.len());
        assert!(got.iter().all(|v| v.is_finite()), "flash attention, heads of {d}: a value that is not finite");
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(
            worst <= 2e-3 * largest.max(1.0),
            "fast attention with large scores, heads of {d}: {worst} from the CPU's"
        );
    }

    /// qwen4exp's sparse attention (flash.cu) against the CPU: the pooled means, the blocks chosen (with equal scores, fewer blocks
    /// than are wanted, and unfinished ones), and the attention over them. The index keys are whole numbers, so that sums are
    /// exact in any order and the choice is the CPU's to the bit.
    #[test]
    fn sparse_attention_gives_the_choice_and_the_values_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        if !gpu.qsa_takes() {
            return;
        }
        let on_gpu = |v: &[f32]| {
            let mut b = gpu.device().allocate(4 * v.len().max(1)).unwrap();
            gpu.upload_f32(v, &mut b, 0).unwrap();
            b
        };
        let mut state = 7u32;
        let mut next = |span: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 9) % span
        };
        let (heads, d) = (4, 128);
        for (first, n, top) in [(0, 40, 4), (3, 61, 8), (130, 64, 8), (1021, 33, 200), (2047, 18, 512), (2600, 70, 512)]
        {
            let blocks = (first + n) / 4;
            // Raw keys and their means.
            let raw: Vec<f32> = (0..4 * blocks * d).map(|_| next(9) as f32 - 4.0).collect();
            let (mut raw_gpu, mut mean_gpu) = (on_gpu(&raw), on_gpu(&vec![0.0; blocks * d]));
            gpu.qsa_pool(&mut raw_gpu, (0, raw.len()), 0, &mut mean_gpu, blocks, d).unwrap();
            let mut means = vec![0.0; blocks * d];
            gpu.download_f32(&mean_gpu, 0, &mut means).unwrap();
            for (i, &mean) in means.iter().enumerate() {
                let (b, j) = (i / d, i % d);
                assert_eq!(mean, (0..4).map(|k| raw[(4 * b + k) * d + j]).sum::<f32>() * 0.25);
            }
            // Few different scores, many of them 0: the ties go to the lower block.
            let pooled: Vec<f32> =
                (0..blocks * d).map(|i| if i % d < 6 { next(3) as f32 - 1.0 } else { 0.0 }).collect();
            let q: Vec<f32> = (0..n * heads * d).map(|i| if i % d < 6 { next(3) as f32 - 1.0 } else { 0.0 }).collect();
            let mut pooled_gpu = gpu.device().allocate(2 * pooled.len().max(2)).unwrap();
            gpu.kv_store(&on_gpu(&pooled), 0, &mut pooled_gpu, 0, pooled.len()).unwrap();
            let words = (first + n).div_ceil(16) * 4 / 32 + 1;
            let keep = gpu.qsa_choose(&on_gpu(&q), &pooled_gpu, n, first, (heads, d), top, 0.5, words).unwrap();
            let mut bits = vec![0.0f32; n * words];
            gpu.download_f32(keep.buffer(), 0, &mut bits).unwrap();
            let kept = |t: usize, b: usize| bits[t * words + b / 32].to_bits() >> (b % 32) & 1 == 1;
            for t in 0..n {
                let seen = (first + t + 1) / 4;
                let score = |b: usize| -> f32 {
                    let dots = (0..heads).map(|h| {
                        (0..d).map(|j| q[(t * heads + h) * d + j] * pooled[b * d + j]).sum::<f32>().max(0.0) * 0.5
                    });
                    dots.sum()
                };
                let mut order: Vec<usize> = (0..seen).collect();
                order.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
                order.truncate(top);
                for b in 0..seen {
                    assert_eq!(kept(t, b), order.contains(&b), "first {first}, token {t}, block {b} of {seen}");
                }
                assert!(kept(t, seen), "its own block");
            }
            // The attention over the rows kept, as `Model::attend_rows` reads them, against plain sums.
            let (n_head, n_kv, w) = (4, 2, 256);
            let cached = first + n;
            let row = |next: &mut dyn FnMut(u32) -> u32, len: usize| -> Vec<f32> {
                (0..len).map(|_| (next(17) as f32 - 8.0) / 64.0).collect()
            };
            let (aq, k, v) =
                (row(&mut next, n * n_head * w), row(&mut next, cached * n_kv * w), row(&mut next, cached * n_kv * w));
            let half = |x: &[f32]| {
                let mut b = gpu.device().allocate(2 * x.len()).unwrap();
                gpu.kv_store(&on_gpu(x), 0, &mut b, 0, x.len()).unwrap();
                b
            };
            let ranges: Vec<(usize, usize)> = (0..n).map(|t| (0, first + t + 1)).collect();
            let bounds: Vec<f32> = Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
            let mut out = on_gpu(&vec![0.0; n * n_head * w]);
            let (bounds, kc, vc) = (on_gpu(&bounds), half(&k), half(&v));
            let counts = (n_head, n_kv);
            let bits = (keep.buffer(), words);
            gpu.attention_kept(&on_gpu(&aq), &kc, &vc, &ranges, (&bounds, 0), &mut out, counts, 1.0, bits).unwrap();
            let mut got = vec![0.0; n * n_head * w];
            gpu.download_f32(&out, 0, &mut got).unwrap();
            for t in (0..n).step_by(7) {
                for h in 0..n_head {
                    let at = |c: usize| (c * n_kv + h / (n_head / n_kv)) * w;
                    let rows: Vec<usize> = (0..=first + t).filter(|&c| kept(t, c / 4)).collect();
                    let query = &aq[(t * n_head + h) * w..][..w];
                    let scores: Vec<f64> = rows
                        .iter()
                        .map(|&c| query.iter().zip(&k[at(c)..]).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum())
                        .collect();
                    let most = scores.iter().copied().fold(f64::MIN, f64::max);
                    let weights: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
                    let sum: f64 = weights.iter().sum();
                    for j in (0..w).step_by(13) {
                        let want: f64 =
                            rows.iter().zip(&weights).map(|(&c, p)| p * f64::from(v[at(c) + j])).sum::<f64>() / sum;
                        let it = f64::from(got[(t * n_head + h) * w + j]);
                        assert!(
                            (it - want).abs() < 2e-3,
                            "first {first}, token {t}, head {h}, value {j}: {it}, not {want}"
                        );
                    }
                }
            }
        }
    }

    /// flash.cu's kernels for latent attention against the CPU's values: heads of 192 with values of 128 (the cache's rows padded
    /// with zeros, which must not reach the output), and rows of 576 shared by every head whose last 512 are the value.
    /// Causal prompts of one tile and of many, after earlier cached tokens, a sliding window, a token that sees nothing,
    /// and scores beyond f16's range.
    #[test]
    fn latent_flash_gives_the_values_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        let causal = |n: usize, past: usize| -> Vec<(usize, usize)> { (0..n).map(|t| (0, past + t + 1)).collect() };
        let window: Vec<(usize, usize)> = (0..90).map(|t: usize| ((t + 1).saturating_sub(37), t + 1)).collect();
        let blind: Vec<(usize, usize)> = (0..40).map(|t| if t == 5 { (9, 9) } else { (t % 7, t + 3) }).collect();
        let mut ran = 0;
        for (n_head, n_head_kv, d, dv) in [(16, 16, 192, 128), (2, 2, 192, 128), (20, 1, 576, 512), (4, 1, 576, 512)] {
            if !gpu.latent_flash_takes(d, dv) {
                continue;
            }
            for (ranges, large) in [
                (causal(16, 0), false),
                (causal(130, 0), false),
                (causal(33, 200), false),
                (window.clone(), false),
                (blind.clone(), false),
                (causal(40, 0), true),
                // A few tokens after many: the kernel that shares the keys out in spans.
                (vec![(0, 1500)], false),
                (vec![(3, 5)], false),
                (vec![(0, 700), (9, 11), (650, 702)], false),
                (vec![(0, 40)], true),
            ] {
                if ranges.len() < FLASH_FROM && d != 576 {
                    continue;
                }
                ran += 1;
                let cached = ranges.iter().map(|r| r.1).max().unwrap();
                let to_half = |v: Vec<f32>| -> Vec<half::f16> { v.into_iter().map(half::f16::from_f32).collect() };
                let whole = |v: Vec<f32>, top: f32| -> Vec<f32> { v.into_iter().map(|x| (x * top).round()).collect() };
                let kvw = n_head_kv * d;
                let (mut kc, mut q) = (floats(80, cached * kvw, 2.0), floats(81, ranges.len() * n_head * d, 1.5));
                if large {
                    // As in `flash_scores_beyond_f16`: whole numbers, so that the queries' rounding changes nothing.
                    (kc, q) = (whole(kc, 1024.0), whole(q, 40.0));
                }
                let kc = to_half(kc);
                // The value rows as the cache has them: dv values, then zeros. With one key head they are the end of the key's.
                let mut vc = to_half(floats(82, cached * kvw, 2.0));
                for (row, key) in vc.chunks_mut(d).zip(kc.chunks(d)) {
                    if n_head_kv == 1 {
                        row[..dv].copy_from_slice(&key[d - dv..]);
                    }
                    row[dv..].fill(half::f16::ZERO);
                }
                let kq_scale = 1.0 / (d as f32).sqrt();
                let all = cpu_attention(&q, &kc, &vc, &ranges, n_head, n_head_kv, d, kq_scale);
                let want: Vec<f32> = all.chunks(d).flat_map(|row| row[..dv].iter().copied()).collect();
                let halves = |c: &[half::f16]| -> GpuBuffer {
                    let bytes: Vec<u8> = c.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let mut buffer = gpu.device().allocate(bytes.len()).unwrap();
                    gpu.device().upload(&bytes, &mut buffer, 0).unwrap();
                    buffer
                };
                let bounds: Vec<f32> =
                    Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
                let (kc_gpu, vc_gpu, q_gpu, bounds_gpu) =
                    (halves(&kc), halves(&vc), on_gpu(&gpu, &q), on_gpu(&gpu, &bounds));
                let mut out = gpu.device().allocate(4 * want.len()).unwrap();
                let (heads, shape) = ((n_head, n_head_kv), (d, dv));
                gpu.latent_flash(&q_gpu, &kc_gpu, &vc_gpu, &ranges, &bounds_gpu, 0, &mut out, heads, shape, kq_scale)
                    .unwrap();
                let got = back(&gpu, &out, want.len());
                let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(
                    got.iter().all(|v| v.is_finite()) && worst <= 2e-3 * largest.max(1.0),
                    "{n_head} heads of {d}, values of {dv}, {} tokens, large {large}: {worst} from the CPU's (up to {largest})",
                    ranges.len()
                );
            }
        }
        assert!(ran == 32 || !gpu.flash_takes(128), "{ran} cases ran");
    }

    /// Not a check: times the attention kernel alone for one token against a long cache, the step of
    /// generating late in a conversation.
    /// `cargo test --release --features cuda --lib kernels::cuda::forward::tests::time_ -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_attention_kernel() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (n_head, n_head_kv, d) in [(14, 2, 64), (32, 8, 128), (8, 1, 256)] {
            for cached in [100usize, 1500, 6000] {
                let kvw = n_head_kv * d;
                let halves = |v: Vec<f32>| -> GpuBuffer {
                    let bytes: Vec<u8> = v.into_iter().flat_map(|x| half::f16::from_f32(x).to_le_bytes()).collect();
                    let mut buffer = gpu.device().allocate(bytes.len()).unwrap();
                    gpu.device().upload(&bytes, &mut buffer, 0).unwrap();
                    buffer
                };
                let (kc, vc) = (halves(floats(1, cached * kvw, 2.0)), halves(floats(2, cached * kvw, 2.0)));
                let q = on_gpu(&gpu, &floats(3, n_head * d, 1.5));
                let ranges = vec![(0, cached)];
                let bounds: Vec<f32> =
                    Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
                let bounds_gpu = on_gpu(&gpu, &bounds);
                let mut out = gpu.device().allocate(4 * n_head * d).unwrap();
                let mut run = || {
                    gpu.attention(
                        &q,
                        0,
                        &kc,
                        &vc,
                        &ranges,
                        &bounds_gpu,
                        0,
                        &mut out,
                        0,
                        n_head,
                        n_head_kv,
                        d,
                        0.1,
                        false,
                        None,
                        Default::default(),
                    )
                    .unwrap()
                };
                run();
                gpu.device().synchronize().unwrap();
                let reps = 50;
                let start = std::time::Instant::now();
                for _ in 0..reps {
                    run();
                }
                gpu.device().synchronize().unwrap();
                let us = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
                eprintln!("heads {n_head:2}/{n_head_kv} of {d:3}, {cached:4} cached: {us:8.1} us");
            }
        }
    }

    /// Not a check: the attention of a whole prompt (each token sees the cached tokens up to its own), at the
    /// head shapes of the test models.
    #[test]
    #[ignore = "a measurement, run by hand"]
    fn time_the_prompt_attention() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (n_head, n_head_kv, d) in [(14, 2, 64), (32, 8, 64), (32, 32, 96), (8, 1, 256)] {
            for n in [128usize, 512] {
                let kvw = n_head_kv * d;
                let halves = |v: Vec<f32>| -> GpuBuffer {
                    let bytes: Vec<u8> = v.into_iter().flat_map(|x| half::f16::from_f32(x).to_le_bytes()).collect();
                    let mut buffer = gpu.device().allocate(bytes.len()).unwrap();
                    gpu.device().upload(&bytes, &mut buffer, 0).unwrap();
                    buffer
                };
                let (kc, vc) = (halves(floats(1, n * kvw, 2.0)), halves(floats(2, n * kvw, 2.0)));
                let q = on_gpu(&gpu, &floats(3, n * n_head * d, 1.5));
                let ranges: Vec<(usize, usize)> = (0..n).map(|t| (0, t + 1)).collect();
                let bounds: Vec<f32> =
                    Gpu::attention_bounds(&ranges).unwrap().into_iter().map(f32::from_bits).collect();
                let bounds_gpu = on_gpu(&gpu, &bounds);
                let mut out = gpu.device().allocate(4 * n * n_head * d).unwrap();
                let mut run = || {
                    gpu.attention(
                        &q,
                        0,
                        &kc,
                        &vc,
                        &ranges,
                        &bounds_gpu,
                        0,
                        &mut out,
                        0,
                        n_head,
                        n_head_kv,
                        d,
                        0.1,
                        false,
                        None,
                        Default::default(),
                    )
                    .unwrap()
                };
                run();
                gpu.device().synchronize().unwrap();
                let reps = 20;
                let start = std::time::Instant::now();
                for _ in 0..reps {
                    run();
                }
                gpu.device().synchronize().unwrap();
                let us = start.elapsed().as_secs_f64() / reps as f64 * 1e6;
                eprintln!("heads {n_head:2}/{n_head_kv:2} of {d:3}, {n:3} tokens: {us:8.1} us");
            }
        }
    }

    /// `top_logits` against the same choice made here over all the logits: random logits, a few ties
    /// around the last place, NaN of both signs, both zeros and the infinities; and many ties, which it
    /// declines.
    #[test]
    fn the_best_logits_chosen_on_the_gpu_are_the_best() {
        let Some((gpu, _guard)) = gpu() else { return };
        let best_of = |logits: &[f32], count: usize| -> Vec<(u32, u32)> {
            let mut all: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            all.truncate(count);
            all.into_iter().map(|(id, v)| (id, v.to_bits())).collect()
        };
        for (case, n) in [(0, 151_936usize), (1, 32_000), (2, 262_144), (3, 4096), (4, 151_936)] {
            let mut logits = floats(40 + case, n, 12.0);
            match case {
                1 => {
                    // Ties around every place, and the special values.
                    for i in (0..n).step_by(97) {
                        logits[i] = 11.5;
                    }
                    logits[17] = f32::NAN;
                    logits[4001] = -f32::NAN;
                    logits[333] = f32::INFINITY;
                    logits[334] = f32::NEG_INFINITY;
                    logits[5002] = -0.0;
                    logits[40] = 0.0;
                }
                // Neighbours alike, as tokens of one family are: a ramp with noise.
                2 => logits.iter_mut().enumerate().for_each(|(i, v)| *v = *v * 0.01 + (i / 1000) as f32),
                // Every logit one of 23 values: thousands tie at any place.
                4 => logits.iter_mut().enumerate().for_each(|(i, v)| *v = (i % 23) as f32),
                _ => {}
            }
            let x = on_gpu(&gpu, &logits);
            let also: Vec<u32> = [0u32, 5, 17, 333, 4001, (n - 1) as u32].into_iter().collect();
            for count in [1usize, 40, 104, TOP_MOST] {
                let got = gpu.top_logits(&x, n, count, &also).unwrap();
                if case == 4 {
                    assert!(got.is_none(), "{n} logits of 23 values, the best {count}");
                    continue;
                }
                let (best, values) = got.unwrap_or_else(|| panic!("case {case}, the best {count}: not served"));
                let best: Vec<(u32, u32)> = best.into_iter().map(|(id, v)| (id, v.to_bits())).collect();
                assert_eq!(best, best_of(&logits, count), "case {case}, the best {count}");
                assert_eq!(
                    values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    also.iter().map(|&id| logits[id as usize].to_bits()).collect::<Vec<_>>(),
                    "case {case}: the logits asked for as well"
                );
            }
            // What it does not serve, it declines.
            assert!(gpu.top_logits(&x, n, 0, &[]).unwrap().is_none());
            assert!(gpu.top_logits(&x, n, TOP_MOST + 1, &[]).unwrap().is_none());
            assert!(gpu.top_logits(&x, n, 4, &[n as u32]).unwrap().is_none());
        }
    }
}
