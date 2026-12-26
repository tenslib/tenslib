//! # Models on an Apple GPU
//!
//! The Apple side of [`super::gpu`]: in a build with the `metal` feature and without `cuda`, the GPU pass's names
//! come from here. tensmath-metal is the half that needs no model, with tensmath-cuda's names and arguments, as
//! tensmath-cuda is NVIDIA's; this module adds what the pass takes from tenslib's own NVIDIA side (`cuda/graph.rs`):
//! the KV cache in GPU memory ([`GpuKv`]) and the model's steps (`steps.rs`), each giving the bits of NVIDIA's (and so
//! of the CPU's in the exact mode). A step not ported says so, and the model then takes its general way.

#[allow(unsafe_code)]
mod attention;
#[allow(unsafe_code)]
mod inkling;
#[allow(unsafe_code)]
mod kv;
#[allow(unsafe_code)]
mod moe;
#[allow(unsafe_code)]
pub(crate) mod nemochonk;
#[allow(unsafe_code)]
mod recurrent;
mod steps;
#[allow(unsafe_code)]
mod vision;

use std::sync::{Arc, Mutex};

pub use tensmath_metal::*;

pub(crate) use crate::kernels::steps::{MoeRoute, TopChoice};

/// The largest head the attention takes.
pub const MAX_HEAD: usize = 576;

/// The largest convolution kernel the GPU takes.
pub const MAX_CONV: usize = 16;

/// What tensmath-cuda's budget gives for memory counted against it; a Mac's GPU memory is its own memory, counted
/// by the system: nothing to hold.
#[derive(Debug)]
pub(crate) struct Reservation;

/// The error of a step not ported to Apple GPUs yet.
fn not_yet(step: &str) -> crate::error::Error {
    crate::error::Error::Unsupported { path: Default::default(), detail: format!("{step} is not on Apple GPUs yet") }
}

/// A count as the 32-bit integer a kernel takes.
fn u32_of(value: usize) -> crate::error::Result<u32> {
    u32::try_from(value).map_err(|_| crate::error::Error::Unsupported {
        path: Default::default(),
        detail: format!("{value} is over 32 bits"),
    })
}

/// The Mac's GPU for the tests, if there is one, and a guard that makes the tests that use it take turns.
#[cfg(test)]
pub mod testing {
    use std::sync::{Arc, Mutex, MutexGuard};

    use tensmath_metal::Gpu;

    static TURN: Mutex<()> = Mutex::new(());

    /// The GPU, or None where there is no Metal device (a test then passes without it).
    pub fn gpu() -> Option<(Arc<Gpu>, MutexGuard<'static, ()>)> {
        let guard = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        Gpu::open().ok().map(|gpu| (Arc::new(gpu), guard))
    }
}

/// The id tensmem gives the GPU: `metal:0`.
pub fn device_id(_ordinal: u32) -> tensmem::DeviceId {
    tensmem::DeviceId::new(tensmem::DeviceKind::Metal, 0)
}

/// `out.len()` bytes of `src` from byte `offset`, after the kernels queued before (tensmath-cuda's
/// `gpu.device().download`).
///
/// # Errors
///
/// [`crate::error::Error::Mem`] if the range is outside the buffer or a kernel failed.
pub(crate) fn download_bytes(gpu: &Gpu, src: &GpuBuffer, offset: usize, out: &mut [u8]) -> crate::error::Result<()> {
    Ok(gpu.download_bytes(src, offset, out)?)
}

/// The keys and values of every layer, in GPU memory, as `crate::model::KvCache` keeps them on the CPU (rows of
/// `width` values per token and layer, of the cache's types, room for `capacity` tokens), and a recurrent layer's
/// state in `conv` and `matrices`: NVIDIA's `GpuKv` (`cuda/graph.rs`), on Apple's GPU.
#[derive(Debug)]
pub struct GpuKv {
    pub(crate) k: Vec<GpuBuffer>,
    pub(crate) v: Vec<GpuBuffer>,
    /// How K and V are stored (`crate::model::kv_cache::CacheType`).
    pub(crate) types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    pub(crate) conv: Vec<GpuBuffer>,
    pub(crate) matrices: Vec<GpuBuffer>,
    /// Set when the cache was emptied: the recurrent states must be zeroed before they are read.
    pub(crate) stale: bool,
    gpu: Arc<Gpu>,
    /// The recurrent states after each token of the calls since a point ([`StateWindow`]).
    pub(crate) window: Option<StateWindow>,
    /// The memory of the last checkpoint dropped, for the next.
    spare: Arc<Mutex<Option<GpuBuffer>>>,
    /// A checkpoint asked for inside the next call, after this many tokens, and the one made.
    pub(crate) within: Option<usize>,
    pub(crate) made: Option<(usize, SavedRecurrent)>,
}

/// The recurrent states of a cache after each of a few tokens, for speculative decoding (NVIDIA's `StateWindow`):
/// slot `s` holds the states after the first `start + s` tokens.
#[derive(Debug)]
pub(crate) struct StateWindow {
    start: usize,
    filled: usize,
    slots: usize,
    pub(crate) conv: Vec<GpuBuffer>,
    pub(crate) matrices: Vec<GpuBuffer>,
}

/// [`GpuKv`]'s recurrent states copied for a checkpoint: in GPU memory (one buffer, the states one after another,
/// which goes back to the cache's spare when dropped), or in host memory.
#[derive(Debug)]
// `Host` is NVIDIA's way where its budget has no room: kept for the same matches, never made here.
#[allow(dead_code)]
pub(crate) enum SavedRecurrent {
    Device { copy: Option<(GpuBuffer, Reservation)>, spare: Arc<Mutex<Option<GpuBuffer>>> },
    Host(Vec<Vec<u8>>),
}

impl Drop for SavedRecurrent {
    fn drop(&mut self) {
        if let SavedRecurrent::Device { copy, spare } = self {
            let mut spare = spare.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if spare.is_none() {
                *spare = copy.take().map(|(buffer, _)| buffer);
            }
        }
    }
}

/// Copies all of `src` over the start of `dst`, or `len` bytes from byte `from` of `src` to byte `to` of `dst`: the
/// states are whole floats.
fn copy(
    gpu: &Gpu,
    src: &GpuBuffer,
    from: usize,
    dst: &mut GpuBuffer,
    to: usize,
    len: usize,
) -> crate::error::Result<()> {
    Ok(gpu.copy_f32(src, from / 4, dst, to / 4, len / 4)?)
}

impl GpuKv {
    /// Every layer's buffers, zeroed: `widths[il]` values a token for layer il, `capacities[il]` tokens; a layer that
    /// `recurrent` marks has its state (and K and V too where its last flag says so).
    pub(crate) fn new(
        gpu: &Gpu,
        widths: &[usize],
        capacities: &[usize],
        recurrent: Option<(&[bool], usize, usize, bool)>,
        types: (crate::model::kv_cache::CacheType, crate::model::kv_cache::CacheType),
    ) -> crate::error::Result<Option<GpuKv>> {
        let sizes = |il: usize| -> (usize, usize, usize, usize) {
            let capacity = capacities[il];
            let (k, v) = (types.0.row_bytes(widths[il]) * capacity, types.1.row_bytes(widths[il]) * capacity);
            match recurrent {
                Some((marks, conv, matrices, true)) if marks[il] => (k, v, 4 * conv, 4 * matrices),
                Some((marks, conv, matrices, false)) if marks[il] => (0, 0, 4 * conv, 4 * matrices),
                _ => (k, v, 0, 0),
            }
        };
        let (mut k, mut v, mut conv, mut matrices) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for il in 0..widths.len() {
            let (kb, vb, c, m) = sizes(il);
            for (list, bytes) in [(&mut k, kb), (&mut v, vb), (&mut conv, c), (&mut matrices, m)] {
                list.push(gpu.zeroed(bytes)?);
            }
        }
        Ok(Some(GpuKv {
            k,
            v,
            types,
            conv,
            matrices,
            stale: false,
            gpu: Arc::new(gpu.clone()),
            window: None,
            spare: Arc::default(),
            within: None,
            made: None,
        }))
    }

    /// The first `rows` rows of layer `layer`'s keys (`key`) or values, rows of `row_bytes` bytes, copied to host
    /// memory: a prompt cache's copy.
    pub(crate) fn download_rows(
        &self,
        layer: usize,
        key: bool,
        first: usize,
        rows: usize,
        row_bytes: usize,
    ) -> crate::error::Result<Vec<u8>> {
        let buffer = if key { &self.k[layer] } else { &self.v[layer] };
        let mut bytes = vec![0u8; rows * row_bytes];
        if !bytes.is_empty() {
            self.gpu.download_bytes(buffer, first * row_bytes, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// Writes `bytes` (whole rows) into layer `layer`'s keys (`key`) or values from byte `at`.
    pub(crate) fn upload_rows(&mut self, layer: usize, key: bool, at: usize, bytes: &[u8]) -> crate::error::Result<()> {
        let buffer = if key { &mut self.k[layer] } else { &mut self.v[layer] };
        if !bytes.is_empty() {
            self.gpu.upload_bytes(bytes, buffer, at)?;
        }
        Ok(())
    }

    /// Moves `count` rows from row `from` to the front of the keys and values of each layer `layers` marks (NVIDIA's
    /// `GpuKv::move_rows_to_front`): through a buffer of their own, as the two ranges may overlap. Rows are whole
    /// floats (the model keeps window layers to their window only then).
    pub(crate) fn move_rows_to_front(
        &mut self,
        layers: &[bool],
        widths: &[usize],
        from: usize,
        count: usize,
    ) -> crate::error::Result<()> {
        if from == 0 || count == 0 {
            return Ok(());
        }
        let largest = (0..layers.len())
            .filter(|&il| layers[il])
            .map(|il| self.types.0.row_bytes(widths[il]).max(self.types.1.row_bytes(widths[il])))
            .max()
            .unwrap_or(0);
        if largest == 0 {
            return Ok(());
        }
        let mut moving = self.gpu.zeroed(largest * count)?;
        for il in (0..layers.len()).filter(|&il| layers[il]) {
            for (key, ty) in [(true, self.types.0), (false, self.types.1)] {
                let row = ty.row_bytes(widths[il]);
                let buffer = if key { &mut self.k[il] } else { &mut self.v[il] };
                copy(&self.gpu, buffer, from * row, &mut moving, 0, count * row)?;
                copy(&self.gpu, &moving, 0, buffer, 0, count * row)?;
            }
        }
        Ok(())
    }

    /// A copy of every recurrent state (`conv`, then `matrices`), for `KvCache::checkpoint`.
    pub(crate) fn save_recurrent(&self) -> crate::error::Result<SavedRecurrent> {
        let Some((mut buffer, reservation)) = self.checkpoint_buffer()? else { unreachable!("always made here") };
        let mut at = 0;
        for state in self.conv.iter().chain(&self.matrices) {
            copy(&self.gpu, state, 0, &mut buffer, at, state.len())?;
            at += state.len();
        }
        Ok(self.saved(buffer, reservation))
    }

    /// Memory for a checkpoint's copies of every recurrent state, one after another: the spare a dropped checkpoint
    /// left, or new memory.
    pub(crate) fn checkpoint_buffer(&self) -> crate::error::Result<Option<(GpuBuffer, Reservation)>> {
        let total: usize = self.conv.iter().chain(&self.matrices).map(GpuBuffer::len).sum();
        let reused = {
            let mut spare = self.spare.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            spare.take().filter(|buffer| buffer.len() >= total)
        };
        let buffer = match reused {
            Some(buffer) => buffer,
            None => self.gpu.zeroed(total.max(4))?,
        };
        Ok(Some((buffer, Reservation)))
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

    /// A checkpoint of the copies in `buffer`.
    pub(crate) fn saved(&self, buffer: GpuBuffer, reservation: Reservation) -> SavedRecurrent {
        SavedRecurrent::Device { copy: Some((buffer, reservation)), spare: Arc::clone(&self.spare) }
    }

    /// Makes room for a window of `slots` states, once (a window of as many slots or more is kept).
    pub(crate) fn prepare_window(&mut self, slots: usize) -> crate::error::Result<bool> {
        if self.window.as_ref().is_some_and(|w| w.slots >= slots) {
            return Ok(true);
        }
        let copies = |states: &[GpuBuffer]| -> crate::error::Result<Vec<GpuBuffer>> {
            states.iter().map(|s| Ok(self.gpu.zeroed((slots * s.len()).max(4))?)).collect()
        };
        let (conv, matrices) = (copies(&self.conv)?, copies(&self.matrices)?);
        self.window = Some(StateWindow { start: 0, filled: 0, slots, conv, matrices });
        Ok(true)
    }

    /// Opens the window at a cache of `len` tokens: the states now into slot 0.
    pub(crate) fn open_window(&mut self, len: usize) -> crate::error::Result<()> {
        if self.stale {
            self.zero_recurrent()?;
            self.stale = false;
        }
        let Some(w) = self.window.as_mut() else { return Ok(()) };
        for (state, slots) in self.conv.iter().zip(&mut w.conv).chain(self.matrices.iter().zip(&mut w.matrices)) {
            copy(&self.gpu, state, 0, slots, 0, state.len())?;
        }
        (w.start, w.filled) = (len, 1);
        Ok(())
    }

    /// For a call of `n` tokens on a cache of `len`: the first slot its states go to, where the window is open and
    /// holds the states up to `len` and room for these; else None, and the window closes.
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

    /// Goes back to the states after the first `to` tokens, where the window holds them. False where it does not.
    pub(crate) fn rewind(&mut self, to: usize) -> crate::error::Result<bool> {
        let Some(w) = self.window.as_mut() else { return Ok(false) };
        if to < w.start || to - w.start >= w.filled {
            return Ok(false);
        }
        let slot = to - w.start;
        for (state, slots) in self.conv.iter_mut().zip(&w.conv).chain(self.matrices.iter_mut().zip(&w.matrices)) {
            let len = state.len();
            copy(&self.gpu, slots, slot * len, state, 0, len)?;
        }
        w.filled = slot + 1;
        self.stale = false;
        Ok(true)
    }

    /// Puts back the states [`GpuKv::save_recurrent`] copied.
    ///
    /// # Panics
    ///
    /// If `saved` was not made by this cache.
    pub(crate) fn load_recurrent(&mut self, saved: &SavedRecurrent) -> crate::error::Result<()> {
        let count = self.conv.len() + self.matrices.len();
        let gpu = Arc::clone(&self.gpu);
        let states = self.conv.iter_mut().chain(self.matrices.iter_mut());
        match saved {
            SavedRecurrent::Device { copy: held, .. } => {
                let (held, _) = held.as_ref().expect("a checkpoint keeps its copy until dropped");
                let mut at = 0;
                for state in states {
                    let len = state.len();
                    copy(&gpu, held, at, state, 0, len)?;
                    at += len;
                }
            }
            SavedRecurrent::Host(bytes) => {
                assert_eq!(bytes.len(), count, "states of this cache");
                for (state, bytes) in states.zip(bytes) {
                    gpu.upload_bytes(bytes, state, 0)?;
                }
            }
        }
        self.stale = false;
        Ok(())
    }

    /// Sets every recurrent state back to zero, the state before the first token.
    pub(crate) fn zero_recurrent(&mut self) -> crate::error::Result<()> {
        for buffer in self.conv.iter_mut().chain(self.matrices.iter_mut()) {
            let floats = buffer.len() / 4;
            self.gpu.fill_zero_f32(buffer, 0, floats)?;
        }
        Ok(())
    }
}
