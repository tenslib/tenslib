//! # Models on an NVIDIA GPU
//!
//! Two halves:
//!
//! - tensmath-cuda, a library of its own: what needs no model. The GPU and its memory, weights kept there in their
//!   file's format, the matrix products of both modes for every format, and the operations on rows of values, each
//!   the bits of tensmath's function of the same name.
//! - `graph`, here: the model's own steps (the KV cache, attention, the mixtures' routing, the recurrent states, the
//!   vision towers), kernels of this library that a [`Gpu`] gains as methods, which `crate::model::gpu` strings
//!   together with the first half into a whole forward pass.
//!
//! Everything is used through this module's names.

pub(crate) mod graph;

pub use tensmath_cuda::*;

pub(crate) use graph::{FLASH_FROM, SavedRecurrent};
pub use graph::{GpuKv, MAX_CONV, MAX_HEAD};

/// `out.len()` bytes of `src` from byte `offset`: the device's download, which waits for the kernels queued before.
///
/// # Errors
///
/// [`crate::error::Error::Mem`] if the range is outside the buffer or the driver fails.
pub(crate) fn download_bytes(gpu: &Gpu, src: &GpuBuffer, offset: usize, out: &mut [u8]) -> crate::error::Result<()> {
    Ok(gpu.device().download(src, offset, out)?)
}

/// The id tensmem gives GPU `ordinal`: `cuda:<ordinal>`, as placements and messages name devices.
pub fn device_id(ordinal: u32) -> tensmem::DeviceId {
    tensmem::DeviceId::new(tensmem::DeviceKind::Cuda, ordinal)
}
