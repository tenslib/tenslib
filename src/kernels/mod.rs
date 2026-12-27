//! # Kernels: a model's matrices, on the CPU or a GPU
//!
//! The weight matrix of a model ([`Matrix`]: a tensor of the file, where its products are computed, and in which
//! mode) and the products with it (`linear` and its forms), sent to the device the matrix is on:
//!
//! ```text
//!   linear(x, w) --> w on a GPU?  -- yes --> cuda (the GPU kernels, with the `cuda` feature)
//!                         |
//!                         +-- no ---> tensmath's `linear`: the rows as stored, exactly or fast
//! ```
//!
//! The arithmetic of the CPU is tensmath's, re-exported here under the names it had in this module: the dot
//! product's definition ([`mod@dot`]), the fast mode's packing and integer products ([`packing`], [`packed`]), the
//! math functions ([`math`]), the graph's operations on rows (`rms_norm`, `softmax`, `rope`, ...), the Hadamard
//! transforms ([`hadamard`]) and the thread pool ([`pool`]). Every value has one definition there, and the GPU
//! kernels (`cuda`) are written to the same definitions and tested against them.
//!
//! A matrix's products are exact or fast ([`Precision`], [`Matrix::set_precision`]): exact gives the same bits on
//! every device; fast packs the activations into 8-bit blocks for faster products, in each device's own
//! arithmetic, with results a little different.
//!
//! ## Layout
//!
//! Activations are row-major `[n, width]` slices of f32: `n` tokens, one row each. A weight `W` of
//! canonical shape `[out, in]` is applied as `x @ W.T`.

// These modules may hold `unsafe` code (the crate denies it elsewhere; see the crate docs, "Unsafe code").
#[allow(unsafe_code)]
#[cfg(feature = "cuda")]
pub mod cuda;
// Apple GPUs (`metal/`): what the GPU pass needs, on tensmath-metal (being built). A build with both features drives
// NVIDIA's (`gpu.rs`), and the Apple side is left out of it.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub mod metal;
// The GPU this build drives, under the names the GPU pass uses (`gpu.rs`).
#[cfg(gpu)]
pub mod gpu;
// A model's own steps on the GPU, declared once for both GPUs (`steps.rs`).
#[cfg(gpu)]
pub(crate) mod steps;
// The CPU arithmetic, tensmath's: the dot product's definition, the fast mode's packing and integer products, the
// math functions, the Hadamard transforms, the thread pool, and the graph's operations on rows of f32.
pub use tensmath::ops::{
    RopeParams, geglu, gelu_erf, gelu_tanh, l2_norm, layer_norm, layer_norm_scaled, rms_norm, rope, rope_apply,
    rope_table, rope_table_multi, silu, situ, softmax, softmax_with_sink, swiglu, swiglu_oai,
};
pub use tensmath::{dot, hadamard, math, packed, packing, pool};
// The exact GELU gate in float32, the same bits on every device.
mod gelu;
pub use gelu::{geglu_erf, gelu_exact};

pub use dot::dot;
// The two modes of a product (exact, the same bits on every device; fast, llama.cpp's packed 8-bit products),
// defined with the CPU's products in tensmath; the GPU's are `cuda`'s.
pub use tensmath::linear::Precision;

use tensmath::linear::{self as cpu, FastCpu, StoredRows};

use crate::canonical::CanonicalTensor;
use crate::dtype::DTypeId;
use crate::error::Result;

/// Where products with a [`Matrix`] are computed. The paths differ only here and in the code that asks
/// (`Matrix::gpu_weights`, `Matrix::on_gpu`); callers of the products do not see which.
#[cfg(gpu)]
#[derive(Debug, Clone)]
enum Residency {
    /// In CPU memory; the CPU computes the products.
    Cpu,
    /// Copied to a GPU when the model was placed ([`Matrix::place_on_gpu`]); that GPU computes them.
    Gpu(std::sync::Arc<gpu::GpuWeights>),
    /// In CPU memory, and copied to this GPU for each use by its forward pass ([`Matrix::stream_to`]).
    Streamed(std::sync::Arc<gpu::Gpu>),
}

/// The memory left to everything else on the system when a model's file stays in the page cache
/// ([`file_stays_cached`]): at least this much, and at least a quarter of the memory (or of a container's limit).
#[cfg(any(feature = "cuda", test))]
const CACHE_RESERVE_MIN: u64 = 4 << 30;

/// Whether a model file's pages stay in the page cache after its weights are copied to the GPU
/// ([`Matrix::place_on_gpu_cached`]), so that a later load reads memory, not the disk: when all of the model's
/// `weight_bytes` (those copied and those the CPU keeps reading) fit in what is `available` with a reserve left
/// over, a quarter of `total` and at least [`CACHE_RESERVE_MIN`].
///
/// `available` is the kernel's figure for what new work may take without swapping (`MemAvailable`: free memory
/// and the page cache it can drop; within a container, the same under its limit), and `total` the memory or the
/// container's limit (`tensmem`'s `DeviceInfo` of the CPU). Unknown figures (not Linux) keep nothing.
///
/// DECISION: conditional. Always dropping the copied pages (the rejected alternative) lets a model larger than
/// memory load and keeps the weights the CPU reads from being crowded out, but then every load reads the whole
/// file from the disk: a 16 GiB model takes about half a minute to load from a SATA SSD, against a few seconds from
/// the page cache. The pages kept are clean file pages, which the
/// kernel drops first when memory is asked for and never writes to swap: the reserve is what is left before even
/// that happens.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn file_stays_cached_in(weight_bytes: u64, available: Option<u64>, total: Option<u64>) -> bool {
    let (Some(available), Some(total)) = (available, total) else { return false };
    let reserve = (total / 4).max(CACHE_RESERVE_MIN);
    // A sum past what a u64 holds does not fit.
    weight_bytes.checked_add(reserve).is_some_and(|needed| needed <= available)
}

/// [`file_stays_cached_in`] with this system's figures now.
#[cfg(feature = "cuda")]
pub(crate) fn file_stays_cached(weight_bytes: u64) -> bool {
    use tensmem::backend::MemoryBackend;
    let cpu = tensmem::backend::cpu::CpuBackend::new().info();
    let total = cpu.limit.as_ref().map(|l| l.bytes).or(cpu.total_bytes);
    let keep = file_stays_cached_in(weight_bytes, cpu.free_bytes, total);
    let gib = |b: Option<u64>| b.map_or(f64::NAN, |b| b as f64 / (1u64 << 30) as f64);
    log::debug!(
        "the model's file {} in the page cache after its weights are copied to the GPU: {:.1} GiB of weights, {:.1} \
         GiB available of {:.1}",
        if keep { "stays" } else { "does not stay" },
        gib(Some(weight_bytes)),
        gib(cpu.free_bytes),
        gib(total)
    );
    keep
}

/// A weight matrix `[rows, cols]` read straight from the model file, in its stored dtype.
///
/// Rows are dequantised on the fly when used, one at a time, so a quantised model stays quantised in
/// memory. A 3-D tensor `[E, rows, cols]` (the experts of a mixture of experts) is seen as `E * rows`
/// rows.
#[derive(Debug, Clone)]
pub struct Matrix {
    dtype: DTypeId,
    rows: usize,
    cols: usize,
    /// Bytes per row.
    row_bytes: usize,
    tensor: CanonicalTensor,
    /// Where products with these weights are computed. The rows stay readable on the CPU through
    /// `tensor` whatever this says (an embedding lookup needs one row, not a product).
    #[cfg(gpu)]
    residency: Residency,
    /// Exact or fast products.
    precision: Precision,
    /// A Hadamard-folded weight's input transform, applied to the input of every product
    /// ([`Matrix::with_input_transform`]).
    input: Option<hadamard::InputTransform>,
    /// A latent token embedding's transform, applied to every row [`rows`] looks up ([`Matrix::with_latent_rows`]).
    latent: Option<std::sync::Arc<hadamard::Hadamard>>,
    /// Whether products with these weights may take 4-bit activations (the 4-bit prompt mode); false where the
    /// file's `general.tensor_extra.prec_a4` marks the tensor so ([`Matrix::set_a4`]).
    a4: bool,
}

impl Matrix {
    /// Wraps a tensor whose last axis is `cols` and whose other axes together give `rows`.
    ///
    /// # Panics
    ///
    /// If the tensor's byte size is not `rows` whole rows. The GGUF and safetensors readers have already
    /// checked every tensor's size against its shape and type, so this means a reader bug.
    pub fn new(tensor: CanonicalTensor) -> Self {
        let cols = tensor.shape.last().copied().unwrap_or(1) as usize;
        let rows = (tensor.element_count() as usize).checked_div(cols).unwrap_or(0);
        let row_bytes = tensor.data.len().checked_div(rows).unwrap_or(0);
        assert_eq!(row_bytes * rows, tensor.data.len(), "{}: not a whole number of rows", tensor.name);
        Matrix {
            dtype: tensor.dtype,
            rows,
            cols,
            row_bytes,
            tensor,
            #[cfg(gpu)]
            residency: Residency::Cpu,
            precision: Precision::Exact,
            input: None,
            latent: None,
            a4: true,
        }
    }

    /// Allows or forbids 4-bit activations for products with these weights (the file's
    /// `general.tensor_extra.prec_a4`); allowed until this says otherwise.
    pub fn set_a4(&mut self, allowed: bool) {
        self.a4 = allowed;
    }

    /// Whether products with these weights may take 4-bit activations ([`Matrix::set_a4`]).
    pub fn a4(&self) -> bool {
        self.a4
    }

    /// The same weights, Hadamard-folded: every product's input goes through `transform` first.
    pub fn with_input_transform(mut self, transform: hadamard::InputTransform) -> Self {
        self.input = Some(transform);
        self
    }

    /// The same table, its rows latent: every row [`rows`] looks up goes through
    /// [`hadamard::latent_rows`] (a table the file names in `inverse_weight_names`).
    pub fn with_latent_rows(mut self, hadamard: std::sync::Arc<hadamard::Hadamard>) -> Self {
        self.latent = Some(hadamard);
        self
    }

    /// The input transform of a Hadamard-folded weight, if this is one.
    pub fn input_transform(&self) -> Option<&hadamard::InputTransform> {
        self.input.as_ref()
    }

    /// Whether products or lookups with this matrix go through a Hadamard transform.
    pub fn hadamard_folded(&self) -> bool {
        self.input.is_some() || self.latent.is_some()
    }

    /// Chooses exact or fast products with this matrix, on whichever device computes them; exact until
    /// this is called.
    pub fn set_precision(&mut self, precision: Precision) {
        self.precision = precision;
    }

    /// Exact or fast products.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// How a fast product with these weights is computed on the CPU.
    fn fast_cpu(&self) -> FastCpu {
        cpu::fast_cpu(self.dtype, self.row_bytes, self.cols)
    }

    /// The weights as the CPU's products read them: the rows as stored (tensmath's `linear`).
    ///
    /// # Errors
    ///
    /// If the weights cannot be read.
    fn stored(&self) -> Result<StoredRows<'_>> {
        Ok(StoredRows::new(self.dtype, self.tensor.data.bytes()?, self.row_bytes, self.cols))
    }

    /// The size of the stored weights, in bytes.
    pub fn byte_len(&self) -> usize {
        self.tensor.data.len()
    }

    /// Whether the weights are in CPU memory: computed by the CPU, or copied to a GPU for each use (streamed),
    /// rather than placed on a GPU.
    pub(crate) fn in_cpu_memory(&self) -> bool {
        #[cfg(gpu)]
        return !matches!(self.residency, Residency::Gpu(_));
        #[cfg(not(gpu))]
        true
    }

    /// Whether the weights stay in CPU memory and are copied to a GPU for each use of its forward pass.
    pub(crate) fn is_streamed(&self) -> bool {
        #[cfg(gpu)]
        return matches!(self.residency, Residency::Streamed(_));
        #[cfg(not(gpu))]
        false
    }

    /// Where the stored weights' bytes are: a handle of its own on the buffer (the mapped file), for a thread
    /// that reads them in ahead of their use.
    #[cfg(feature = "cuda")]
    pub(crate) fn data(&self) -> crate::canonical::TensorData {
        self.tensor.data.clone()
    }

    /// The stored weights' bytes, in the mapped file where they lie in one.
    ///
    /// # Errors
    ///
    /// As [`crate::canonical::TensorData::bytes`].
    pub(crate) fn bytes(&self) -> Result<&[u8]> {
        self.tensor.data.bytes()
    }

    /// Back to the CPU: its products computed there again, and the GPU's copy given up
    /// (`Model::leave_gpu`).
    #[cfg(gpu)]
    pub(crate) fn leave_gpu(&mut self) {
        self.residency = Residency::Cpu;
    }

    /// Copies the weights to `gpu`, so that products with this matrix are computed there. The
    /// results are the same bits as on the CPU (`kernels::cuda`).
    ///
    /// Returns false, and leaves the matrix on the CPU, when the weights cannot go there: their
    /// format has no GPU kernel, or the GPU has no room left for weights.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Mem`] if the driver fails otherwise.
    #[cfg(gpu)]
    pub fn place_on_gpu(&mut self, gpu: &std::sync::Arc<gpu::Gpu>) -> Result<bool> {
        self.place_on_gpu_cached(gpu, false)
    }

    /// [`Matrix::place_on_gpu`], with the choice of what becomes of a mapped file's pages for these bytes once the
    /// GPU has its copy: dropped from the page cache (`keep_cached` false), so that the weights still read on the
    /// CPU keep their place in memory; or left there (`file_stays_cached` says when there is room), so that the
    /// next load of the file reads memory, not the disk. A row read later (an embedding shared with the output)
    /// comes from the cache or back from the file.
    ///
    /// # Errors
    ///
    /// As for [`Matrix::place_on_gpu`].
    #[cfg(gpu)]
    pub fn place_on_gpu_cached(&mut self, gpu: &std::sync::Arc<gpu::Gpu>, keep_cached: bool) -> Result<bool> {
        let bytes = self.tensor.data.bytes()?;
        let Some(weights) = gpu::GpuWeights::upload(gpu, self.dtype, bytes, self.row_bytes, self.cols)? else {
            return Ok(false);
        };
        self.residency = Residency::Gpu(std::sync::Arc::new(weights));
        if !keep_cached {
            self.tensor.data.advise(tensmem::mmap::AccessHint::NotNeeded);
        }
        Ok(true)
    }

    /// A copy of the weights in `gpu`'s staging memory, for one use (given back when dropped): what a product
    /// outside the forward pass reads where the weights are not placed. `None` where `gpu` has no kernel for
    /// the format.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Mem`] if `gpu` has no room for the copy, or the bytes cannot be read.
    #[cfg(gpu)]
    pub(crate) fn stage_on(&self, gpu: &std::sync::Arc<gpu::Gpu>) -> Result<Option<gpu::GpuWeights>> {
        Ok(gpu::GpuWeights::stage(gpu, self.dtype, self.tensor.data.bytes()?, self.row_bytes, self.cols)?)
    }

    /// Leaves the weights in CPU memory and has `gpu` copy them in for each use by its forward pass
    /// (`model::gpu`), where they did not fit beside the rest. Products
    /// outside that pass are still computed on the CPU.
    ///
    /// Returns false, and changes nothing, where `gpu` has no kernel for these weights.
    #[cfg(gpu)]
    pub fn stream_to(&mut self, gpu: &std::sync::Arc<gpu::Gpu>) -> bool {
        let whole = crate::quant::value_count(self.dtype, self.row_bytes) == Some(self.cols);
        if !gpu.supports(self.dtype) || !whole {
            return false;
        }
        self.residency = Residency::Streamed(std::sync::Arc::clone(gpu));
        true
    }

    /// The GPU that copies these weights in for each use ([`Matrix::stream_to`]), if they are streamed.
    #[cfg(gpu)]
    pub(crate) fn streamed_to(&self) -> Option<&std::sync::Arc<gpu::Gpu>> {
        match &self.residency {
            Residency::Streamed(gpu) => Some(gpu),
            _ => None,
        }
    }

    /// The products of rows `first .. first + rows` with the `n` rows of `x`, computed on the CPU whatever the
    /// residency, in the layout of the GPU's products (row r's `n` values at `r * n`): for a streamed matrix
    /// whose batch is too small to be worth the copy (`model::gpu`).
    ///
    /// # Errors
    ///
    /// If the weights cannot be read.
    #[cfg(gpu)]
    pub(crate) fn products_on_cpu(&self, x: &[f32], n: usize, first: usize, rows: usize) -> Result<Vec<f32>> {
        self.products_on_cpu_as(self.precision, x, n, first, rows)
    }

    /// [`Matrix::products_on_cpu`] in the mode given rather than the matrix's own (timing them both,
    /// `model::gpu`'s `Streaming`).
    #[cfg(gpu)]
    pub(crate) fn products_on_cpu_as(
        &self,
        precision: Precision,
        x: &[f32],
        n: usize,
        first: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let mut on_cpu = self.clone();
        on_cpu.residency = Residency::Cpu;
        on_cpu.precision = precision;
        matrix_products(x, n, &on_cpu, first, rows)
    }

    /// What a copy of the weights to a GPU needs: their format, their bytes, the bytes of one row and the
    /// values of one row.
    #[cfg(feature = "cuda")]
    pub(crate) fn staging_source(&self) -> (DTypeId, &crate::canonical::TensorData, usize, usize) {
        (self.dtype, &self.tensor.data, self.row_bytes, self.cols)
    }

    /// The weights on the GPU for one use by its forward pass: the resident copy, or for streamed weights a
    /// copy made now ([`cuda::GpuWeights::stage`]); `None` for weights that are on the CPU only.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Mem`] if the copy fails.
    #[cfg(gpu)]
    pub(crate) fn on_gpu(&self) -> Result<Option<gpu::OnGpu<'_>>> {
        Ok(match &self.residency {
            Residency::Cpu => None,
            Residency::Gpu(weights) => Some(gpu::OnGpu::Resident(weights)),
            Residency::Streamed(gpu) => {
                let bytes = self.tensor.data.bytes()?;
                gpu::GpuWeights::stage(gpu, self.dtype, bytes, self.row_bytes, self.cols)?.map(gpu::OnGpu::Staged)
            }
        })
    }

    /// Tells the operating system that the weights will be read soon, when they lie in a mapped file,
    /// so that it reads them in ahead of the first product.
    pub fn prefetch(&self) {
        self.tensor.data.advise(tensmem::mmap::AccessHint::WillNeed);
    }

    /// The copy of the weights on a GPU, if they were placed there.
    #[cfg(gpu)]
    pub(crate) fn gpu_weights(&self) -> Option<&gpu::GpuWeights> {
        match &self.residency {
            Residency::Gpu(weights) => Some(weights),
            _ => None,
        }
    }

    /// Where products with this matrix are computed: the CPU, or the GPU the weights were placed on.
    pub fn device(&self) -> tensmem::DeviceId {
        #[cfg(gpu)]
        if let Some(gpu) = self.gpu_weights() {
            return crate::kernels::gpu::device_id(gpu.ordinal());
        }
        tensmem::DeviceId::CPU
    }

    /// The weights' stored format.
    pub fn dtype(&self) -> DTypeId {
        self.dtype
    }

    /// Number of rows (`out`).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (`in`).
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The canonical shape of the underlying tensor.
    pub fn shape(&self) -> &[u64] {
        &self.tensor.shape
    }

    /// The tensor name, for messages.
    pub fn name(&self) -> &str {
        &self.tensor.name
    }

    /// Dequantises row `r` into `out` (cleared first).
    ///
    /// # Errors
    ///
    /// If the dtype cannot be converted to f32 (see [`crate::dtype::to_f32`]).
    pub fn row(&self, r: usize, out: &mut Vec<f32>) -> Result<()> {
        out.clear();
        self.append_row(r, out)
    }

    /// Dequantises row `r` and appends its values to `out`.
    ///
    /// # Errors
    ///
    /// As for [`Matrix::row`].
    pub fn append_row(&self, r: usize, out: &mut Vec<f32>) -> Result<()> {
        let bytes = self.tensor.data.bytes()?;
        Ok(crate::dtype::to_f32(self.dtype, &bytes[r * self.row_bytes..(r + 1) * self.row_bytes], out)?)
    }

    /// The whole tensor as f32 (for small tensors such as norm weights).
    ///
    /// # Errors
    ///
    /// As for [`Matrix::row`].
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        crate::dtype::to_f32(self.dtype, self.tensor.data.bytes()?, &mut out)?;
        Ok(out)
    }
}

/// `linear(x, w, b, s)`, a product with an optional scale and bias, for rows `row_offset .. row_offset + out` of
/// `w`:
///
/// ```text
///   y = (x @ w.T) * s + b          x: [n, in], w: [out, in], y: [n, out]
/// ```
///
/// `row_offset` selects one expert's rows of a 3-D expert tensor; it is 0 for an ordinary weight.
///
/// Work is split over output rows: each task dequantises one weight row once and multiplies it with
/// all `n` input rows.
///
/// # Errors
///
/// If a weight row cannot be dequantised.
#[allow(clippy::too_many_arguments)]
pub fn linear_rows(
    x: &[f32],
    n: usize,
    w: &Matrix,
    row_offset: usize,
    out: usize,
    bias: Option<&[f32]>,
    scale: Option<f32>,
) -> Result<Vec<f32>> {
    let cols = w.cols();
    debug_assert_eq!(x.len(), n * cols);
    let transformed;
    let x = match &w.input {
        Some(transform) => {
            transformed = transform.apply(x, n)?;
            &transformed[..]
        }
        None => x,
    };
    let by_output = matrix_products(x, n, w, row_offset, out)?;
    Ok(cpu::lay_out_affine(&by_output, n, out, bias, scale))
}

/// Activations made ready once (packed, or rounded to bfloat16) for many products with matrices that take the
/// same form, such as a mixture's experts: [`linear_rows_prepared`]. The form is the one [`linear_rows`] makes
/// for every call, so the values are the same (tensmath's `linear::PreparedInput`).
pub struct PreparedInput(cpu::PreparedInput);

impl PreparedInput {
    /// `x`, `n` rows, made ready for products with `w` and with any matrix of the same precision and fast form.
    pub fn new(x: Vec<f32>, n: usize, w: &Matrix) -> Self {
        let form = (w.precision == Precision::Fast).then(|| w.fast_cpu());
        PreparedInput(cpu::PreparedInput::new(x, n, w.cols(), form))
    }

    /// The activations as given.
    pub fn values(&self) -> &[f32] {
        self.0.values()
    }
}

/// [`linear_rows`] on an input made ready beforehand: the same values. A matrix on a GPU, or one that takes
/// another form than the input was made for, is computed from the activations as given, as [`linear_rows`].
///
/// # Errors
///
/// If a weight row cannot be read.
pub fn linear_rows_prepared(
    input: &PreparedInput,
    w: &Matrix,
    row_offset: usize,
    out: usize,
    bias: Option<&[f32]>,
    scale: Option<f32>,
) -> Result<Vec<f32>> {
    let n = input.0.n();
    if w.input.is_some() {
        // A folded expert's input is transformed as any folded weight's ([`linear_rows`]), with nothing shared.
        return linear_rows(input.values(), n, w, row_offset, out, bias, scale);
    }
    let form = (w.precision == Precision::Fast).then(|| w.fast_cpu());
    #[cfg(gpu)]
    let on_gpu = w.gpu_weights().is_some();
    #[cfg(not(gpu))]
    let on_gpu = false;
    if on_gpu || form != input.0.form() {
        return linear_rows(input.values(), n, w, row_offset, out, bias, scale);
    }
    let by_output = input.0.products(&w.stored()?, row_offset, out)?;
    Ok(cpu::lay_out_affine(&by_output, n, out, bias, scale))
}

/// Rows `ids` of `m`, dequantised, one after another: what [`Matrix::row`] gives for each, shared out over the
/// thread pool a few rows a task. Gathering a prompt's embeddings one row after another on one thread took
/// about a third of gemma-4-E2B's 512-token prompt on the GPU (its per-layer table, 8,960 values a token).
///
/// # Errors
///
/// As for [`Matrix::row`].
pub fn rows(m: &Matrix, ids: &[u32]) -> Result<Vec<f32>> {
    let mut out = cpu::gather(&m.stored()?, ids)?;
    if let Some(hadamard) = &m.latent {
        hadamard::latent_rows(hadamard, &mut out, m.cols())?;
    }
    Ok(out)
}

/// The stored bytes of rows `ids` of `m`, one after another, gathered on the thread pool: what a GPU that
/// decodes `m`'s format turns into [`rows`]' values there (`Gpu::decode_rows`), a fraction of the bytes of f32.
///
/// # Errors
///
/// If the tensor's bytes cannot be read.
#[cfg_attr(not(gpu), allow(dead_code))]
pub(crate) fn stored_rows(m: &Matrix, ids: &[u32]) -> Result<Vec<u8>> {
    Ok(cpu::gather_stored(&m.stored()?, ids))
}

/// The products of rows `row_offset .. row_offset + out` of `w` with the `n` rows of `x`, row r's `n` values
/// together (the layout of tensmath's `linear::products`): on the GPU if the weights are there, on the CPU otherwise, exactly or fast as
/// the matrix's [`Precision`] says. Exact values are the same bits on either device.
fn matrix_products(x: &[f32], n: usize, w: &Matrix, row_offset: usize, out: usize) -> Result<Vec<f32>> {
    #[cfg(gpu)]
    if let Some(gpu) = w.gpu_weights() {
        return Ok(gpu.products(row_offset, out, x, n, w.precision)?);
    }
    Ok(cpu::products(x, n, &w.stored()?, w.precision, row_offset, out)?)
}

/// The products of a [`linear_group`] of which at least one part is on a GPU, laid out as the shared
/// CPU pass would: part after part.
///
/// When every part is on the same GPU, which is the usual case, they go in one call
/// ([`cuda::products_of`]): one copy of the activations there and one of the results back. Otherwise
/// each part is computed where its weights are.
#[cfg(gpu)]
fn group_products_with_gpu(x: &[f32], n: usize, parts: &[LinearPart<'_>], total: usize) -> Result<Vec<f32>> {
    let on_gpu: Option<Vec<(&gpu::GpuWeights, usize, usize)>> =
        parts.iter().map(|(w, _, _)| w.gpu_weights().map(|gpu| (gpu, 0, w.rows()))).collect();
    let precision = parts[0].0.precision;
    if let Some(on_gpu) = on_gpu
        && on_gpu.iter().all(|(gpu, _, _)| gpu.ordinal() == on_gpu[0].0.ordinal())
        && parts.iter().all(|(w, _, _)| w.precision == precision)
    {
        return Ok(gpu::products_of(&on_gpu, x, n, precision)?);
    }
    let mut by_output = Vec::with_capacity(total * n);
    for (w, _, _) in parts {
        by_output.extend(matrix_products(x, n, w, 0, w.rows())?);
    }
    Ok(by_output)
}

/// Never called: a build without GPU support has no part on a GPU.
#[cfg(not(gpu))]
fn group_products_with_gpu(_: &[f32], _: usize, _: &[LinearPart<'_>], _: usize) -> Result<Vec<f32>> {
    unreachable!("no matrix is on a GPU in a build without the `cuda` feature")
}

/// One part of a [`linear_group`]: a weight with its optional bias and scale.
pub type LinearPart<'a> = (&'a Matrix, Option<&'a [f32]>, Option<f32>);

/// Several `linear`s that share the input `x`, in one parallel pass (for example Q, K and V).
///
/// The result is the same as calling [`linear`] once per part. Doing them together matters for speed:
/// each parallel pass has a fixed cost to wake the worker threads, which for the small matrices of a
/// one-token step is as large as the work itself.
///
/// # Errors
///
/// If a weight row cannot be dequantised.
pub fn linear_group(x: &[f32], n: usize, parts: &[LinearPart<'_>]) -> Result<Vec<Vec<f32>>> {
    // Hadamard-folded parts read a transformed input: the parts that read the same input are computed together,
    // each such input made once.
    let first_input = parts.first().and_then(|(w, _, _)| w.input.as_ref());
    if parts.iter().any(|(w, _, _)| w.input.as_ref() != first_input) {
        let mut outputs: Vec<Option<Vec<f32>>> = vec![None; parts.len()];
        while let Some(p) = outputs.iter().position(Option::is_none) {
            let input = parts[p].0.input.as_ref();
            let same: Vec<usize> =
                (p..parts.len()).filter(|&q| outputs[q].is_none() && parts[q].0.input.as_ref() == input).collect();
            let subset: Vec<LinearPart<'_>> = same.iter().map(|&q| parts[q]).collect();
            for (q, out) in same.into_iter().zip(linear_group(x, n, &subset)?) {
                outputs[q] = Some(out);
            }
        }
        // The loop ends when every part has its output.
        return Ok(outputs.into_iter().flatten().collect());
    }
    let transformed;
    let x = match first_input {
        Some(transform) => {
            transformed = transform.apply(x, n)?;
            &transformed[..]
        }
        None => x,
    };
    let cols = parts.first().map_or(0, |(w, _, _)| w.cols());
    debug_assert!(parts.iter().all(|(w, _, _)| w.cols() == cols));
    // Global row r belongs to the part whose range contains it.
    let mut starts = Vec::with_capacity(parts.len() + 1);
    let mut total = 0;
    for (w, _, _) in parts {
        starts.push(total);
        total += w.rows();
    }
    starts.push(total);
    // With a part on a GPU there is nothing to share: the one pass over all parts exists to wake the
    // CPU's worker threads once, and a GPU product wakes none. Each part is then computed where its
    // weights are, and the results laid out as the shared pass would.
    #[cfg(gpu)]
    let on_gpu = parts.iter().any(|(w, _, _)| w.gpu_weights().is_some());
    #[cfg(not(gpu))]
    let on_gpu = false;
    // On the CPU, one pass over all the parts (tensmath's `linear::group_products`): the worker threads woken
    // once, and in the fast mode each packing of the activations made once.
    let by_output = if on_gpu {
        group_products_with_gpu(x, n, parts, total)?
    } else {
        let stored: Vec<(StoredRows<'_>, Precision)> =
            parts.iter().map(|(w, _, _)| Ok((w.stored()?, w.precision))).collect::<Result<_>>()?;
        cpu::group_products(x, n, &stored)?
    };
    let mut outputs = Vec::with_capacity(parts.len());
    for (p, (w, bias, scale)) in parts.iter().enumerate() {
        let s = scale.unwrap_or(1.0);
        outputs.push(cpu::lay_out(&by_output, starts[p], n, w.rows(), |o, v| v * s + bias.map_or(0.0, |b| b[o])));
    }
    Ok(outputs)
}

/// `linear` over all rows of `w`.
///
/// # Errors
///
/// As for [`linear_rows`].
pub fn linear(x: &[f32], n: usize, w: &Matrix, bias: Option<&[f32]>, scale: Option<f32>) -> Result<Vec<f32>> {
    linear_rows(x, n, w, 0, w.rows(), bias, scale)
}

#[cfg(test)]
mod tests {
    /// A model's file stays cached only with the reserve left over: a quarter of the memory, at least 4 GiB.
    #[test]
    fn a_file_stays_cached_only_with_a_reserve_left() {
        const GIB: u64 = 1 << 30;
        let stays = |weights: u64, available: u64, total: u64| {
            super::file_stays_cached_in(weights * GIB, Some(available * GIB), Some(total * GIB))
        };
        // A container of 32 GiB with 31 available (its reserve 8): 16 and 23 GiB of weights stay, 24 do not.
        assert!(stays(16, 31, 32) && stays(23, 31, 32) && !stays(24, 31, 32));
        // The same model with other programs using memory: 20 available leaves room for 12, not 16.
        assert!(stays(12, 20, 32) && !stays(16, 20, 32));
        // A small machine: the reserve is 4 GiB, not a quarter of 8.
        assert!(stays(2, 6, 8) && !stays(3, 6, 8));
        // A large one: a quarter of 128 GiB is kept free.
        assert!(stays(60, 100, 128) && !stays(70, 100, 128));
        // Unknown figures (not Linux): nothing is kept.
        assert!(!super::file_stays_cached_in(GIB, None, Some(64 * GIB)));
        assert!(!super::file_stays_cached_in(GIB, Some(64 * GIB), None));
        // Sizes that would overflow do not wrap into "fits".
        assert!(!super::file_stays_cached_in(u64::MAX, Some(u64::MAX), Some(8 * GIB)));
    }

    use super::*;

    /// A matrix of `rows` random rows of `cols` values of a block format, its block scales finite and
    /// modest (random bytes elsewhere), held in memory.
    fn random_matrix(dtype: DTypeId, rows: usize, cols: usize, seed: u64) -> Matrix {
        let (block_bytes, values, scales): (usize, usize, &[usize]) = match dtype {
            DTypeId::GgmlQ4_0 => (18, 32, &[0]),
            DTypeId::GgmlQ5_0 => (22, 32, &[0]),
            DTypeId::GgmlQ8_0 => (34, 32, &[0]),
            DTypeId::GgmlQ4K => (144, 256, &[0, 2]),
            DTypeId::GgmlQ5K => (176, 256, &[0, 2]),
            DTypeId::GgmlQ6K => (210, 256, &[208]),
            _ => unreachable!("a block format of the fast mode"),
        };
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        let mut bytes: Vec<u8> = (0..rows * cols / values * block_bytes).map(|_| next() as u8).collect();
        for blk in bytes.chunks_exact_mut(block_bytes) {
            for &at in scales {
                let scale = (next() % 1000) as f32 / 1e4;
                blk[at..at + 2].copy_from_slice(&crate::dtype::f32_to_f16_bits(scale).to_le_bytes());
            }
        }
        let backend = tensmem::backend::cpu::CpuBackend::new();
        let mut buffer = tensmem::MemoryBackend::allocate(&backend, bytes.len()).unwrap();
        buffer.host_range_mut(0, bytes.len()).unwrap().copy_from_slice(&bytes);
        Matrix::new(CanonicalTensor {
            name: format!("{dtype:?}"),
            dtype,
            shape: vec![rows as u64, cols as u64],
            data: crate::canonical::TensorData::new(std::sync::Arc::new(buffer), 0, bytes.len()).unwrap(),
            attrs: Default::default(),
        })
    }

    const FAST_FORMATS: [DTypeId; 6] =
        [DTypeId::GgmlQ4_0, DTypeId::GgmlQ5_0, DTypeId::GgmlQ8_0, DTypeId::GgmlQ4K, DTypeId::GgmlQ5K, DTypeId::GgmlQ6K];

    /// A matrix's fast products are `packed::products` of the packed activations, whichever way they are
    /// reached: alone, as part of a group of several formats, or by rows of an expert tensor.
    #[test]
    fn fast_products_of_a_matrix_are_the_packed_products() {
        let cols = 512;
        let n = 3;
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 7919) % 211) as f32 / 50.0 - 2.0).collect();
        let mut parts = Vec::new();
        for (k, dtype) in FAST_FORMATS.into_iter().enumerate() {
            let mut w = random_matrix(dtype, 19, cols, k as u64);
            w.set_precision(Precision::Fast);
            let FastCpu::Integer(packing) = w.fast_cpu() else { panic!("{dtype:?} has integer products") };
            let input = packing::PackedRows::pack(&x, n, cols, packing);
            let mut want = vec![0.0f32; 19 * n];
            packed::products(dtype, w.tensor.data.bytes().unwrap(), w.row_bytes, &input, &mut want);
            let got = linear(&x, n, &w, None, None).unwrap();
            for r in 0..19 {
                for t in 0..n {
                    assert_eq!(got[t * 19 + r].to_bits(), want[r * n + t].to_bits(), "{dtype:?} row {r} token {t}");
                }
            }
            // Rows 5 .. 12, as an expert's rows are taken.
            let some = linear_rows(&x, n, &w, 5, 7, None, None).unwrap();
            for r in 0..7 {
                for t in 0..n {
                    assert_eq!(some[t * 7 + r].to_bits(), want[(5 + r) * n + t].to_bits(), "{dtype:?} rows from 5");
                }
            }
            parts.push((w, want));
        }
        // All six formats in one group: each part as it is alone.
        let group: Vec<LinearPart<'_>> = parts.iter().map(|(w, _)| (w, None, None)).collect();
        let outputs = linear_group(&x, n, &group).unwrap();
        for ((w, want), got) in parts.iter().zip(&outputs) {
            for r in 0..19 {
                for t in 0..n {
                    assert_eq!(got[t * 19 + r].to_bits(), want[r * n + t].to_bits(), "{:?} in a group", w.dtype);
                }
            }
        }
    }

    /// Not a check: the CPU's exact and fast products on random weights in memory, per format, for one
    /// token (weights larger than the last-level cache) and for prompts.
    /// `cargo test --release --lib time_the_cpu_products -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn time_the_cpu_products() {
        // CHECK_THREADS=k times the products on k threads (the default: the pool's).
        if let Ok(threads) = std::env::var("CHECK_THREADS") {
            pool::set_threads(threads.parse().expect("a number of threads"));
        }
        for dtype in FAST_FORMATS {
            for (rows, cols, n) in [(8192, 4096, 1), (2048, 2048, 64), (2048, 2048, 512)] {
                let mut w = random_matrix(dtype, rows, cols, 1);
                let x: Vec<f32> = (0..n * cols).map(|i| ((i * 7919) % 211) as f32 / 50.0 - 2.0).collect();
                let mut time = |precision: Precision| {
                    w.set_precision(precision);
                    let _ = linear(&x, n, &w, None, None).unwrap();
                    let runs = if n == 1 { 20 } else { 3 };
                    let start = std::time::Instant::now();
                    for _ in 0..runs {
                        std::hint::black_box(linear(&x, n, &w, None, None).unwrap());
                    }
                    start.elapsed().as_secs_f64() / runs as f64
                };
                let (exact, fast) = (time(Precision::Exact), time(Precision::Fast));
                let macs = (rows * cols * n) as f64;
                println!(
                    "{dtype:?} {rows} x {cols}, {n:3} tokens: exact {:8.2} ms ({:6.1} GMAC/s), fast {:8.2} ms ({:6.1} GMAC/s)",
                    exact * 1e3,
                    macs / exact / 1e9,
                    fast * 1e3,
                    macs / fast / 1e9
                );
            }
        }
    }
}
