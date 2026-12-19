//! # The GPU this build drives
//!
//! tenslib drives one kind of GPU a build: NVIDIA's with the `cuda` feature (Linux and Windows), and Apple's with the
//! `metal` feature on macOS (`kernels::metal`). No machine has both: macOS has had no NVIDIA
//! driver since Apple silicon, and Apple's GPUs are in Macs alone. So the device is chosen when the library is
//! built, here, and the code that runs a model on a GPU (`crate::model::gpu`, the vision towers' GPU steps, the KV
//! cache's GPU half, a matrix's residency) names the GPU's types and steps through this module alone, the same names
//! whichever device it is. What exists on NVIDIA's alone (weights streamed over PCIe with page-locked memory; a GPU
//! opened by its CUDA ordinal) names `kernels::cuda` directly.
//!
//! DECISION (2026-12-15, the maintainers', within the owner's go-ahead for a device-neutral pass): the device is a
//! build-time choice behind this module, not a type parameter of the pass. The pass is unchanged for NVIDIA (no
//! generic code, no change in what runs), and the Apple side gives the same names. A runtime choice (a trait the pass
//! is generic over) is what two kinds of GPU on one platform would need; none is planned.

#[cfg(feature = "cuda")]
pub use super::cuda::*;
#[cfg(feature = "cuda")]
pub(crate) use super::cuda::{FLASH_FROM, SavedRecurrent};
// The model's own steps, whichever the GPU (`steps.rs`): brought into scope together, `use kernels::gpu::steps::*`.
#[cfg(feature = "cuda")]
pub(crate) use super::cuda::download_bytes;
#[cfg(not(feature = "cuda"))]
pub use super::metal::*;
#[cfg(not(feature = "cuda"))]
pub(crate) use super::metal::{SavedRecurrent, download_bytes};
pub(crate) use super::steps;
pub(crate) use super::steps::{MoeRoute, TopChoice};
