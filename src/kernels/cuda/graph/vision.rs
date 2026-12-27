//! # The steps of a vision tower on the GPU
//!
//! A picture's patches go through the blocks of a vision tower ([`crate::vision`]) as a prompt goes through a
//! language model: products, norms, attention. Most of the steps are the forward pass's (the products of
//! `linear.cu` and `exact.cu`, the RMS norm, the residual add, `geglu`); the kernels at the end of `forward.cu`,
//! `vision_*`, are the others, and this file launches them. Each copies a function of the CPU tower bit for
//! bit, so that a picture gives the same embeddings on either device; the tests of `cuda.rs`'s parent compare
//! them.
//!
//! The attention is every patch with every patch, so its scores are made a tile of queries at a time (the whole
//! row of a query is softmaxed at once).

use tensmath_cuda::Function;
use tensmath_cuda::GpuBuffer;
use tensmath_cuda::KernelArg;

use super::{Gpu, u32_of};
use crate::error::Result;
use crate::kernels::Matrix;
use crate::kernels::steps::VisionGpu;
use tensmath_cuda::GpuWeights;

/// Threads in a block of the elementwise kernels (ops.rs's `BLOCK`).
const BLOCK: u32 = 256;

/// The most floats a tile's scores may take, 64 MiB: the tile is as many queries as fit. (More are no faster, and fewer are not
/// either from 32 MiB on for a picture of 6,528 patches; the memory is wanted beside a model that fills the GPU.)
const SCORE_FLOATS: usize = 16 << 20;

/// Checks that `buffer` holds `floats` values from its start.
fn need(buffer: &GpuBuffer, floats: usize) -> Result<()> {
    Ok(buffer.check_range(0, 4 * floats)?)
}

impl VisionGpu for Gpu {
    fn stage_matrix(self: &std::sync::Arc<Self>, matrix: &Matrix) -> Result<Option<GpuWeights>> {
        matrix.stage_on(self)
    }

    fn vision_add_bias(&self, y: &mut GpuBuffer, bias: &GpuBuffer, count: usize, width: usize) -> Result<()> {
        need(y, count)?;
        need(bias, width)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let mut arguments =
            [KernelArg::Out(y), KernelArg::In(bias), KernelArg::U64(count as u64), KernelArg::U32(u32_of(width)?)];
        // SAFETY: vision_add_bias(float* y, const float* bias, u64 count, u32 width): `count` floats of y and `width`
        // of bias, inside (checked above).
        unsafe { super::kernels_of(self)?.vision_add_bias.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn vision_layer_norm(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, rows * width)?;
        need(y, rows * width)?;
        need(w, width)?;
        need(b, width)?;
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::Out(y),
            KernelArg::In(w),
            KernelArg::In(b),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: vision_layer_norm(const float* x, float* y, const float* w, const float* b, u32 width, float eps),
        // a warp a row: `rows` rows of `width` floats of x and y, `width` of w and of b, inside (checked above).
        unsafe {
            super::kernels_of(self)?.vision_layer_norm.launch([u32_of(rows)?, 1, 1], [32, 1, 1], &mut arguments)
        }?;
        Ok(())
    }

    fn vision_rms_norm_to(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        need(x, rows * width)?;
        need(y, rows * width)?;
        need(w, width)?;
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::Out(y),
            KernelArg::In(w),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(eps),
        ];
        // SAFETY: rms_norm(const float* x, float* y, const float* w, u32 width, float eps), a block a row: `rows`
        // rows of `width` floats of x and y and `width` of w, inside (checked above).
        unsafe { self.ops().rms_norm.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn vision_rms_norm(&self, x: &mut GpuBuffer, w: &GpuBuffer, rows: usize, width: usize, eps: f32) -> Result<()> {
        need(x, rows * width)?;
        need(w, width)?;
        if rows == 0 {
            return Ok(());
        }
        let mut arguments = [KernelArg::Out(x), KernelArg::In(w), KernelArg::U32(u32_of(width)?), KernelArg::F32(eps)];
        // SAFETY: rms_norm_in_place(float* x, const float* w, u32 width, float eps), a block a row: `rows` rows of
        // `width` floats of x and `width` of w, inside (checked above).
        unsafe { self.ops().rms_norm_in_place.launch([u32_of(rows)?, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn vision_add(&self, x: &mut GpuBuffer, y: &GpuBuffer, count: usize) -> Result<()> {
        Ok(self.add(x, 0, y, 0, count)?)
    }

    fn vision_clamp(&self, x: &GpuBuffer, y: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()> {
        need(x, count)?;
        need(y, count)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::Out(y),
            KernelArg::U64(count as u64),
            KernelArg::F32(low),
            KernelArg::F32(high),
        ];
        // SAFETY: vision_clamp(const float* x, float* y, u64 count, float low, float high): `count` floats of each.
        unsafe { super::kernels_of(self)?.vision_clamp.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn vision_clamp_in_place(&self, x: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()> {
        need(x, count)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let mut arguments =
            [KernelArg::Out(x), KernelArg::U64(count as u64), KernelArg::F32(low), KernelArg::F32(high)];
        // SAFETY: vision_clamp_in_place(float* x, u64 count, float low, float high): `count` floats of x, inside.
        unsafe {
            super::kernels_of(self)?.vision_clamp_in_place.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments)
        }?;
        Ok(())
    }

    fn vision_gelu_tanh(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        need(x, count)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let k = (2.0 / std::f32::consts::PI).sqrt();
        let mut arguments = [KernelArg::Out(x), KernelArg::U64(count as u64), KernelArg::F32(k)];
        // SAFETY: vision_gelu_tanh(float* x, u64 count, float k): `count` floats of x, inside.
        unsafe { super::kernels_of(self)?.vision_gelu_tanh.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn geglu_erf(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()> {
        need(g, count)?;
        need(u, count)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let mut arguments = [KernelArg::Out(g), KernelArg::In(u), KernelArg::U64(count as u64)];
        // SAFETY: geglu_erf(float* g, const float* u, u64 count): `count` floats of each, inside.
        unsafe { super::kernels_of(self)?.geglu_erf.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn vision_gelu_exact(&self, x: &mut GpuBuffer, count: usize) -> Result<()> {
        need(x, count)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let mut arguments = [KernelArg::Out(x), KernelArg::U64(count as u64)];
        // SAFETY: vision_gelu_exact(float* x, u64 count): `count` floats of x, inside.
        unsafe { super::kernels_of(self)?.vision_gelu_exact.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn vision_geglu(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()> {
        need(g, count)?;
        need(u, count)?;
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let k = (2.0 / std::f32::consts::PI).sqrt();
        let mut arguments = [KernelArg::Out(g), KernelArg::In(u), KernelArg::U64(count as u64), KernelArg::F32(k)];
        // SAFETY: geglu(float* g, const float* u, u64 count, float k): `count` floats of each, inside.
        unsafe { self.ops().geglu.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn vision_by_head(
        &self,
        src: &GpuBuffer,
        stride: usize,
        off: usize,
        dst: &mut GpuBuffer,
        turns: Option<&GpuBuffer>,
        n: usize,
        heads: usize,
        d: usize,
        part: usize,
    ) -> Result<()> {
        need(src, (n - 1) * stride + off + heads * d)?;
        need(dst, heads * n * d)?;
        if let Some(turns) = turns {
            need(turns, n * d)?;
        }
        let count = n * heads * (d / 2);
        let blocks = u32::try_from(count.div_ceil(BLOCK as usize)).map_err(|_| too_large())?;
        let mut arguments = [
            KernelArg::In(src),
            KernelArg::U64(stride as u64),
            KernelArg::U32(u32_of(off)?),
            KernelArg::Out(dst),
            match turns {
                Some(turns) => KernelArg::In(turns),
                None => KernelArg::U64(0),
            },
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(part)?),
        ];
        // SAFETY: vision_by_head(const float* src, u64 stride, u32 off, float* dst, const float* turns, u32 n, u32
        // heads, u32 d, u32 part): reads the n rows of src and writes heads * n * d floats of dst, inside (checked
        // above); a zero `turns` is a null pointer, which the kernel tests.
        unsafe { super::kernels_of(self)?.vision_by_head.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn vision_attention(
        &self,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        heads: usize,
        d: usize,
        divisor: f32,
    ) -> Result<()> {
        self.vision_attention_in_tiles(q, k, v, out, n, heads, d, divisor, SCORE_FLOATS)
    }

    fn vision_attention_in_tiles(
        &self,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &mut GpuBuffer,
        n: usize,
        heads: usize,
        d: usize,
        divisor: f32,
        score_floats: usize,
    ) -> Result<()> {
        attention_in_tiles(self, q, k, v, out, n, heads, d, divisor, score_floats, true)
    }
}

fn too_large() -> crate::error::Error {
    crate::error::Error::Unsupported { path: Default::default(), detail: "a GPU step over too many values".into() }
}

/// [`VisionGpu::vision_attention`] with tiles of at most `score_floats` scores, and with the streamed scores where
/// `stream` allows them and the head has a size they take (a test compares the two).
#[allow(clippy::too_many_arguments)]
fn attention_in_tiles(
    gpu: &Gpu,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &mut GpuBuffer,
    n: usize,
    heads: usize,
    d: usize,
    divisor: f32,
    score_floats: usize,
    stream: bool,
) -> Result<()> {
    need(q, heads * n * d)?;
    need(k, heads * n * d)?;
    need(v, heads * n * d)?;
    need(out, n * heads * d)?;
    if !d.is_multiple_of(8) || d > 128 {
        return Err(crate::error::Error::Unsupported {
            path: Default::default(),
            detail: format!("a vision tower's heads of {d} values on the GPU, not a multiple of 8 up to 128"),
        });
    }
    let graph = super::kernels_of(gpu)?;
    let tile = (score_floats / (heads * n).max(1)).clamp(1, n);
    // Whole tiles of the streamed scores' 32 queries, where there are as many.
    let tile = if tile >= 32 { tile - tile % 32 } else { tile };
    let stride = n.next_multiple_of(4);
    let mut scores = gpu.scratch(tile * heads * stride)?;
    let mut totals = gpu.scratch(tile * heads)?;
    let stream = gpu.exact().filter(|_| stream && d >= 32).map(|e| &e.attention_stream);
    // What the streamed scores take of a head; the values left over are added after them.
    let whole = d - d % 32;
    // `count` rows of every head from row `first` on, in the streamed scores' lane order.
    let lanes = |src: &GpuBuffer, dst: &mut GpuBuffer, first: usize, count: usize| -> Result<()> {
        let mut arguments = [
            KernelArg::In(src),
            KernelArg::Out(dst),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(first)?),
            KernelArg::U32(u32_of(count)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(whole)?),
        ];
        let blocks = u32_of((heads * count * whole).div_ceil(BLOCK as usize))?;
        // SAFETY: vision_lanes(src, dst, n, first, count, heads, d, whole), a thread a value: reads rows first .. first + count
        // <= n of each head of src ([heads, n, d], checked above) and writes heads * count * whole floats of dst (its
        // callers below make it so large).
        Ok(unsafe { graph.vision_lanes.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?)
    };
    // Every query sees all of the keys, the run [0, n): what the streamed scores read of each query of a tile.
    let mut ranges = gpu.scratch(2 * tile)?;
    let (mut ql, mut kl) = (None, None);
    if stream.is_some() {
        let n32 = u32_of(n)?;
        let bytes: Vec<u8> = (0..tile).flat_map(|_| [0u32, n32]).flat_map(u32::to_le_bytes).collect();
        gpu.device().upload(&bytes, ranges.buffer_mut(), 0)?;
        ql = Some(gpu.scratch(heads * tile * whole)?);
        lanes(k, kl.insert(gpu.scratch(heads * n * whole)?).buffer_mut(), 0, n)?;
    }
    let mut first = 0;
    while first < n {
        let t = tile.min(n - first);
        // The scores, not yet divided.
        if let (Some(kernel), Some(ql), Some(kl)) = (stream, &mut ql, &kl) {
            lanes(q, ql.buffer_mut(), first, t)?;
            let mut arguments = [
                KernelArg::In(kl.buffer()),
                KernelArg::In(ql.buffer()),
                KernelArg::In(ranges.buffer()),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::U32(u32_of(whole)?),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(t)?),
                KernelArg::U32(1),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::F32(1.0),
                KernelArg::U64(stride as u64),
            ];
            let grid = [u32_of(t.div_ceil(32))?, u32_of(n.div_ceil(tensmath_cuda::STREAM_KEY_SPAN))?, u32_of(heads)?];
            // SAFETY: attention_scores_stream(kl, ql, range, scores, d, keys, n, g, n_head, kq_scale, stride), launched as
            // `attention` in graph.rs does, for `heads` key heads of one query head each: whole a multiple of 32, at most
            // 128; it reads n rows of `whole` floats a head of kl and t of ql (written above), 2 * t u32 of range, and
            // writes the n <= stride scores of each of the t * heads rows of `scores` (sized for a full tile).
            unsafe {
                kernel.launch_with_shared(grid, [256, 1, 1], tensmath_cuda::STREAM_SHARED_BYTES, &mut arguments)
            }?;
            if whole < d {
                let mut arguments = [
                    KernelArg::In(q),
                    KernelArg::In(k),
                    KernelArg::Out(scores.buffer_mut()),
                    KernelArg::U32(u32_of(n)?),
                    KernelArg::U32(u32_of(heads)?),
                    KernelArg::U32(u32_of(d)?),
                    KernelArg::U32(u32_of(whole)?),
                    KernelArg::U32(u32_of(first)?),
                    KernelArg::U32(u32_of(t)?),
                    KernelArg::U64(stride as u64),
                ];
                // SAFETY: vision_scores_tail(q, k, scores, n, heads, d, whole, q_first, count, stride), blocks of 256 threads
                // for 16 queries of a head by 64 keys: reads q and k ([heads, n, d], checked above), fewer than 32 values of
                // a row, and rewrites the n scores of the t * heads rows written above.
                unsafe {
                    graph.vision_scores_tail.launch(
                        [u32_of(t.div_ceil(16))?, u32_of(heads)?, u32_of(n.div_ceil(64))?],
                        [256, 1, 1],
                        &mut arguments,
                    )
                }?;
            }
        } else {
            let mut arguments = [
                KernelArg::In(q),
                KernelArg::In(k),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::U32(u32_of(d)?),
                KernelArg::U32(u32_of(first)?),
                KernelArg::U32(u32_of(t)?),
                KernelArg::U64(stride as u64),
            ];
            // SAFETY: vision_scores(q, k, scores, n, heads, d, q_first, count, stride), blocks of 128 threads for 16 queries of a
            // head by 32 keys: reads q and k ([heads, n, d], checked above; 16 bytes at a time from a multiple of 4 floats, d
            // being a multiple of 8) and writes n <= stride scores of t * heads rows of `scores` (sized for a full tile).
            unsafe {
                graph.vision_scores.launch(
                    [u32_of(t.div_ceil(16))?, u32_of(heads)?, u32_of(n.div_ceil(32))?],
                    [128, 1, 1],
                    &mut arguments,
                )
            }?;
        }
        let mut softmax = [
            KernelArg::Out(scores.buffer_mut()),
            KernelArg::Out(totals.buffer_mut()),
            KernelArg::U32(u32_of(t * heads)?),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U64(stride as u64),
            KernelArg::F32(divisor),
        ];
        // SAFETY: vision_softmax(scores, totals, rows, n, stride, divisor), four rows to a block of 128 threads: rewrites
        // the n <= stride scores of t * heads rows in place and writes a total for each (both sized for a full tile).
        unsafe { graph.vision_softmax.launch([u32_of((t * heads).div_ceil(4))?, 1, 1], [128, 1, 1], &mut softmax) }?;
        let mut values = [
            KernelArg::In(scores.buffer()),
            KernelArg::In(totals.buffer()),
            KernelArg::In(v),
            KernelArg::Out(out),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(d)?),
            KernelArg::U32(u32_of(first)?),
            KernelArg::U32(u32_of(t)?),
            KernelArg::U64(stride as u64),
        ];
        // SAFETY: vision_values(scores, totals, v, out, n, heads, d, q_first, count, stride), blocks of 512 threads for
        // 16 queries of a head by 64 values: reads t * heads rows and totals, written above, and v ([heads, n, d], 16
        // bytes at a time from a multiple of 4 floats: d is a multiple of 8), and writes the t queries' rows of `out`
        // ([n, heads * d]), two floats at a time from an even one, all inside (checked above).
        unsafe {
            graph.vision_values.launch(
                [u32_of(t.div_ceil(16))?, u32_of(heads)?, u32_of(d.div_ceil(64))?],
                [512, 1, 1],
                &mut values,
            )
        }?;
        first += t;
    }
    Ok(())
}

/// The dynamic shared memory of `vision_product_f16`: two stages of 128 rows of weights and twice 64 of activations, 64 halves a row
/// and 8 of padding.
const PRODUCT_SHARED: u32 = 2 * 2 * (128 + 2 * 64) * 72;

/// `vision_fast.cu`'s kernels: the fast mode's products with F16 weights, and the layout its attention (flash.cu) reads.
#[derive(Debug)]
pub(crate) struct FastKernels {
    pack: Function,
    product: Function,
    heads: Function,
    narrow: Function,
}

impl FastKernels {
    pub(super) fn load(module: &tensmath_cuda::Module) -> tensmath_cuda::Result<Self> {
        let product = module.function("vision_product_f16")?;
        product.allow_shared(PRODUCT_SHARED)?;
        Ok(FastKernels {
            pack: module.function("vision_pack_f16")?,
            product,
            heads: module.function("vision_heads")?,
            narrow: module.function("vision_narrow")?,
        })
    }
}

fn fast_kernels(graph: &super::GraphKernels) -> Result<&FastKernels> {
    graph.vision_fast.as_ref().ok_or_else(|| crate::error::Error::Unsupported {
        path: Default::default(),
        detail: "this GPU has no fast kernels for vision towers".into(),
    })
}

/// Whether [`product_f16`] takes `n` rows through `w`: F16 weights whose rows are whole 16-byte pieces, on a GPU with the tensor
/// cores for them.
pub(crate) fn product_f16_covers(gpu: &Gpu, w: &GpuWeights, n: usize) -> bool {
    n >= 16
        && w.dtype() == crate::dtype::DTypeId::Float16
        && w.cols().is_multiple_of(8)
        && super::kernels_of(gpu).is_ok_and(|k| k.vision_fast.is_some())
}

/// FAST MODE ONLY: `n` rows of `x` from value `x_at` on through the F16 weights `w`, on the tensor cores, a row of outputs after the
/// other into `dst` from value `dst_at` on. Near the exact products (vision_fast.cu).
///
/// # Errors
///
/// [`crate::error::Error::Unsupported`] where [`product_f16_covers`] does not hold, [`crate::error::Error::Mem`] for a buffer too
/// small or no room.
pub(crate) fn product_f16(
    gpu: &Gpu,
    w: &GpuWeights,
    (x, x_at): (&GpuBuffer, usize),
    n: usize,
    (dst, dst_at): (&mut GpuBuffer, usize),
) -> Result<()> {
    let (cols, rows) = (w.cols(), w.total_rows());
    if !product_f16_covers(gpu, w, n) {
        return Err(crate::error::Error::Unsupported {
            path: Default::default(),
            detail: format!("no fast product of {n} rows with weights of {cols} columns here"),
        });
    }
    need(x, x_at + n * cols)?;
    need(dst, dst_at + n * rows)?;
    let graph = super::kernels_of(gpu)?;
    let fast = fast_kernels(&graph)?;
    // Two halves a value.
    let (mut halves, mut scales) = (gpu.scratch(n * cols)?, gpu.scratch(n)?);
    let mut arguments = [
        KernelArg::InAt(x, 4 * x_at),
        KernelArg::Out(halves.buffer_mut()),
        KernelArg::Out(scales.buffer_mut()),
        KernelArg::U32(u32_of(n)?),
        KernelArg::U32(u32_of(cols)?),
    ];
    // SAFETY: vision_pack_f16(x, y, scales, n, cols), four rows to a block of 128 threads: reads n rows of cols floats of x
    // (checked above) and writes twice as many halves and n floats, which the two buffers hold.
    unsafe { fast.pack.launch([u32_of(n.div_ceil(4))?, 1, 1], [128, 1, 1], &mut arguments) }?;
    let mut arguments = [
        KernelArg::In(w.memory()),
        KernelArg::In(halves.buffer()),
        KernelArg::In(scales.buffer()),
        KernelArg::OutAt(dst, 4 * dst_at),
        KernelArg::U32(u32_of(cols)?),
        KernelArg::U32(u32_of(n)?),
        KernelArg::U32(u32_of(rows)?),
    ];
    // SAFETY: vision_product_f16(w, x, scales, y, cols, n, rows), blocks of 256 threads for 128 rows of weights by 64 of x: reads
    // the weights' rows of cols halves and what was packed above, 16 bytes at a time from multiples of 8 halves (cols is one)
    // of buffers the driver aligned, and writes n * rows floats of dst (checked above).
    unsafe {
        fast.product.launch_with_shared(
            [u32_of(n.div_ceil(64))?, u32_of(rows.div_ceil(128))?, 1],
            [256, 1, 1],
            PRODUCT_SHARED,
            &mut arguments,
        )
    }?;
    Ok(())
}

/// The values a head of `d` takes in the fast mode's attention: `d` where flash.cu has kernels for it, the next size with zeros
/// after the head's own for Qwen's 72, and none where the tower's attention goes the exact way.
pub(crate) fn fast_head(gpu: &Gpu, d: usize) -> Option<usize> {
    use crate::kernels::steps::GraphGpu;
    let wide = if d == 72 { 80 } else { d };
    let there = super::kernels_of(gpu).is_ok_and(|k| k.vision_fast.is_some());
    (there && gpu.flash_takes(wide)).then_some(wide)
}

/// FAST MODE ONLY: [`VisionGpu::vision_by_head`] into the layout flash.cu reads: each patch's heads side by side, `wide` values each
/// ([`fast_head`]), as F16 with `half` (keys and values) and as floats without (queries).
///
/// # Errors
///
/// [`crate::error::Error::Mem`] for a buffer too small.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fast_heads(
    gpu: &Gpu,
    (src, stride, off): (&GpuBuffer, usize, usize),
    dst: &mut GpuBuffer,
    turns: Option<&GpuBuffer>,
    (n, heads, d, wide): (usize, usize, usize, usize),
    part: usize,
    half: bool,
) -> Result<()> {
    if n * heads * d == 0 {
        return Ok(());
    }
    need(src, (n - 1) * stride + off + heads * d)?;
    need(dst, if half { (n * heads * wide).div_ceil(2) } else { n * heads * wide })?;
    if let Some(turns) = turns {
        need(turns, n * d)?;
    }
    assert!(d.is_multiple_of(2) && part >= 2 && part.is_multiple_of(2) && d.is_multiple_of(part) && wide >= d);
    let graph = super::kernels_of(gpu)?;
    let mut arguments = [
        KernelArg::In(src),
        KernelArg::U64(stride as u64),
        KernelArg::U32(u32_of(off)?),
        KernelArg::Out(dst),
        turns.map_or(KernelArg::U64(0), KernelArg::In),
        KernelArg::U32(u32_of(n)?),
        KernelArg::U32(u32_of(heads)?),
        KernelArg::U32(u32_of(d)?),
        KernelArg::U32(u32_of(wide)?),
        KernelArg::U32(u32_of(part)?),
        KernelArg::U32(u32::from(half)),
    ];
    let blocks = u32_of((n * heads * wide / 2).div_ceil(BLOCK as usize))?;
    // SAFETY: vision_heads(src, stride, off, dst, turns, n, heads, d, dp, part, half), a thread for two values of dst: reads the n rows
    // of src and, unless it is null, n * d floats of turns, and writes n * heads * wide values of dst (all checked above).
    unsafe { fast_kernels(&graph)?.heads.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
    Ok(())
}

/// FAST MODE ONLY: [`VisionGpu::vision_attention`] on the tensor cores (flash.cu), from what [`fast_heads`] laid out: `q` as floats,
/// `k` and `v` as F16.
///
/// # Errors
///
/// [`crate::error::Error::Mem`] for a buffer too small or no room.
pub(crate) fn fast_attention(
    gpu: &Gpu,
    [q, k, v]: [&GpuBuffer; 3],
    out: &mut GpuBuffer,
    (n, heads, d, wide): (usize, usize, usize, usize),
    divisor: f32,
) -> Result<()> {
    need(out, n * heads * d)?;
    need(q, n * heads * wide)?;
    need(k, (n * heads * wide).div_ceil(2))?;
    need(v, (n * heads * wide).div_ceil(2))?;
    let graph = super::kernels_of(gpu)?;
    let of_size = || graph.flash.iter().find(|f| f.d == wide);
    let kernel = graph.flash_f32.as_ref().filter(|f| f.d == wide).or_else(of_size).ok_or_else(|| {
        crate::error::Error::Unsupported {
            path: Default::default(),
            detail: format!("no fast attention for heads of {wide} values"),
        }
    })?;
    let n32 = u32_of(n)?;
    let bytes: Vec<u8> = (0..n).flat_map(|_| [0u32, n32]).flat_map(u32::to_le_bytes).collect();
    let mut bounds = gpu.scratch(2 * n)?;
    gpu.device().upload(&bytes, bounds.buffer_mut(), 0)?;
    let no_sinks = gpu.scratch(1)?;
    let attend = |out: &mut GpuBuffer| {
        let (bounds, sinks) = (bounds.buffer(), no_sinks.buffer());
        // SAFETY: q and `out` hold n * heads * wide floats (checked above, or made so below), k and v as many halves, which every
        // query's run [0, n) stays inside; no sinks.
        unsafe {
            super::launch_flash(kernel, q, k, v, bounds, out, (0, 0, 0), n, heads, heads, 1.0 / divisor, sinks, 0)
        }
    };
    if wide == d {
        return attend(out);
    }
    let mut padded = gpu.scratch(n * heads * wide)?;
    attend(padded.buffer_mut())?;
    let mut arguments = [
        KernelArg::In(padded.buffer()),
        KernelArg::Out(out),
        KernelArg::U64((n * heads) as u64),
        KernelArg::U32(u32_of(d)?),
        KernelArg::U32(u32_of(wide)?),
    ];
    let blocks = u32_of((n * heads * d).div_ceil(BLOCK as usize))?;
    // SAFETY: vision_narrow(src, dst, count, d, dp), a thread a value: reads count heads of dp floats, written above, and writes as
    // many of d floats of out (checked above).
    unsafe { fast_kernels(&graph)?.narrow.launch([blocks, 1, 1], [BLOCK, 1, 1], &mut arguments) }?;
    Ok(())
}

/// Weights copied to the GPU on a queue of their own, while kernels run on the pass's: a tower's next block during one block.
pub(crate) struct CopyAhead {
    gpu: std::sync::Arc<Gpu>,
    copies: tensmath_cuda::Stream,
    /// Completes when the last block queued has been copied.
    copied: tensmath_cuda::Event,
    weights: Vec<GpuWeights>,
    /// What is being copied, held until it has been.
    from: Vec<crate::canonical::TensorData>,
}

impl CopyAhead {
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the driver refuses a queue.
    pub(crate) fn new(gpu: &std::sync::Arc<Gpu>) -> Result<Self> {
        let (copies, copied) = (gpu.device().new_stream()?, gpu.device().new_event()?);
        Ok(CopyAhead { gpu: std::sync::Arc::clone(gpu), copies, copied, weights: Vec::new(), from: Vec::new() })
    }

    /// Queues the copies of a block's weights, in place of any queued before and not taken. Where one cannot be (no room, or no
    /// kernel for its format), none is.
    pub(crate) fn queue(&mut self, block: &[&Matrix]) {
        self.stop();
        if !matches!(self.queue_all(block), Ok(true)) {
            self.stop();
        }
    }

    fn queue_all(&mut self, block: &[&Matrix]) -> Result<bool> {
        for matrix in block {
            let (dtype, data, row_bytes, cols) = matrix.staging_source();
            self.from.push(data.clone());
            // SAFETY: `from` keeps the bytes, which nothing changes, until the copies have been waited for: `stop`, before it
            // lets them go, and so `drop`.
            let staged =
                unsafe { GpuWeights::stage_async(&self.gpu, dtype, data.bytes()?, row_bytes, cols, &self.copies) }?;
            let Some(staged) = staged else { return Ok(false) };
            self.weights.push(staged);
        }
        self.copies.record(&self.copied)?;
        Ok(true)
    }

    /// The weights queued last, none if they could not be: the kernels queued from now on wait for the copies.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the driver refuses.
    pub(crate) fn take(&mut self) -> Result<Vec<GpuWeights>> {
        if !self.weights.is_empty() {
            self.gpu.device().default_stream().wait(&self.copied)?;
        }
        Ok(std::mem::take(&mut self.weights))
    }

    /// Waits for the copies queued, and lets go of what was not taken.
    fn stop(&mut self) {
        let _ = self.copies.synchronize();
        self.weights.clear();
        self.from.clear();
    }
}

impl Drop for CopyAhead {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::cuda::testing::{assert_same_bits, gpu};
    use crate::vision::qwen3vl::{gelu_tanh, layer_norm};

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

    fn put(gpu: &Gpu, values: &[f32]) -> tensmath_cuda::pool::PooledBuffer {
        let mut buffer = gpu.scratch(values.len()).unwrap();
        gpu.upload_f32(values, buffer.buffer_mut(), 0).unwrap();
        buffer
    }

    fn back(gpu: &Gpu, buffer: &GpuBuffer, len: usize) -> Vec<f32> {
        let mut out = vec![0.0; len];
        gpu.download_f32(buffer, 0, &mut out).unwrap();
        out
    }

    /// The layer norm, GELU, bias and clamp give the bits of the CPU tower's, for widths that are and are not whole
    /// warps.
    #[test]
    fn the_towers_elementwise_steps_give_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for width in [768, 770, 64, 31] {
            let rows = 5;
            let x = floats(width as u64, rows * width, 3.0);
            let (w, b) = (floats(7, width, 2.0), floats(8, width, 1.0));
            let mut want = x.clone();
            layer_norm(&mut want, width, &w, &b, 1e-6);
            let (xg, wg, bg) = (put(&gpu, &x), put(&gpu, &w), put(&gpu, &b));
            let mut yg = gpu.scratch(x.len()).unwrap();
            gpu.vision_layer_norm(xg.buffer(), yg.buffer_mut(), wg.buffer(), bg.buffer(), rows, width, 1e-6).unwrap();
            assert_same_bits(&format!("layer norm of width {width}"), &back(&gpu, yg.buffer(), x.len()), &want);
        }
        let x = floats(3, 5000, 6.0);
        let mut want = x.clone();
        gelu_tanh(&mut want);
        let mut xg = put(&gpu, &x);
        gpu.vision_gelu_tanh(xg.buffer_mut(), x.len()).unwrap();
        assert_same_bits("gelu", &back(&gpu, xg.buffer(), x.len()), &want);
        let u = floats(5, 5000, 2.0);
        let mut want = x.clone();
        crate::kernels::geglu_erf(&mut want, &u);
        let (mut xg, ug) = (put(&gpu, &x), put(&gpu, &u));
        gpu.geglu_erf(xg.buffer_mut(), ug.buffer(), x.len()).unwrap();
        assert_same_bits("exact gelu", &back(&gpu, xg.buffer(), x.len()), &want);
        let (mut want, mut xg) = (x.clone(), put(&gpu, &x));
        crate::kernels::gelu_exact(&mut want);
        gpu.vision_gelu_exact(xg.buffer_mut(), x.len()).unwrap();
        assert_same_bits("exact gelu, no gate", &back(&gpu, xg.buffer(), x.len()), &want);
        let bias = floats(4, 100, 1.0);
        let want: Vec<f32> = x.iter().enumerate().map(|(i, v)| v + bias[i % 100]).collect();
        let mut xg = put(&gpu, &x);
        gpu.vision_add_bias(xg.buffer_mut(), put(&gpu, &bias).buffer(), x.len(), 100).unwrap();
        assert_same_bits("bias", &back(&gpu, xg.buffer(), x.len()), &want);
        let want: Vec<f32> = x.iter().map(|v| v.clamp(-1.5, 2.0)).collect();
        let (xg, mut yg) = (put(&gpu, &x), gpu.scratch(x.len()).unwrap());
        gpu.vision_clamp(xg.buffer(), yg.buffer_mut(), x.len(), -1.5, 2.0).unwrap();
        assert_same_bits("clamp", &back(&gpu, yg.buffer(), x.len()), &want);
        let mut xg = put(&gpu, &x);
        gpu.vision_clamp_in_place(xg.buffer_mut(), x.len(), -1.5, 2.0).unwrap();
        assert_same_bits("clamp in place", &back(&gpu, xg.buffer(), x.len()), &want);
    }

    /// The fast mode's products with F16 weights and its attention are near the exact ones: rows and columns that are not whole
    /// tiles, rows far too large and far too small for F16 as they are, and heads that need padding.
    #[test]
    fn the_fast_mode_is_near_the_exact() {
        let Some((gpu, _guard)) = gpu() else { return };
        if super::super::kernels_of(&gpu).unwrap().vision_fast.is_none() {
            return;
        }
        for (rows, cols, n) in [(64usize, 64usize, 64usize), (100, 72, 77), (17, 1160, 130), (200, 8, 16)] {
            let weights = floats(cols as u64, rows * cols, 1.0);
            let halves: Vec<half::f16> = weights.iter().map(|&v| half::f16::from_f32(v)).collect();
            let bytes: Vec<u8> = halves.iter().flat_map(|v| v.to_le_bytes()).collect();
            let dtype = crate::dtype::DTypeId::Float16;
            let w = GpuWeights::stage(&gpu, dtype, &bytes, 2 * cols, cols).unwrap().unwrap();
            let mut x = floats(7, n * cols, 1.0);
            // Row 1 past F16's largest value, row 2 below its smallest, row 3 zeros.
            x[cols..2 * cols].iter_mut().for_each(|v| *v *= 1e9);
            x[2 * cols..3 * cols].iter_mut().for_each(|v| *v *= 1e-12);
            x[3 * cols..4 * cols].fill(0.0);
            let (xg, mut out) = (put(&gpu, &x), gpu.scratch(n * rows).unwrap());
            assert!(super::product_f16_covers(&gpu, &w, n));
            super::product_f16(&gpu, &w, (xg.buffer(), 0), n, (out.buffer_mut(), 0)).unwrap();
            for (t, (got, x)) in back(&gpu, out.buffer(), n * rows).chunks(rows).zip(x.chunks(cols)).enumerate() {
                for (r, &got) in got.iter().enumerate() {
                    let terms =
                        halves[r * cols..][..cols].iter().zip(x).map(|(w, &x)| f64::from(w.to_f32()) * f64::from(x));
                    let (sum, size) = terms.fold((0.0, 0.0), |(sum, size), v| (sum + v, size + v.abs()));
                    let off = (f64::from(got) - sum).abs();
                    assert!(off <= 2e-6 * size, "{rows} x {cols}, row {t}, output {r}: {got} for {sum}");
                }
            }
        }
        for (n, heads, d, part) in [(77, 3, 64, 64), (300, 2, 128, 2), (161, 3, 72, 72), (90, 2, 80, 40)] {
            let wide = super::fast_head(&gpu, d).unwrap();
            let width = heads * d;
            let rows = floats(n as u64, n * 3 * width, 2.0);
            let turns: Vec<f32> = floats(9, n * d / 2, 3.0).iter().flat_map(|a| [a.cos(), a.sin()]).collect();
            let (src, turned) = (put(&gpu, &rows), put(&gpu, &turns));
            let mut exact = [0; 3].map(|_| gpu.scratch(n * width).unwrap());
            let mut fast = [0; 3].map(|_| gpu.scratch(n * heads * wide).unwrap());
            for i in 0..3 {
                let (turns, part) = if i < 2 { (Some(turned.buffer()), part) } else { (None, d) };
                let from = (src.buffer(), 3 * width, i * width);
                gpu.vision_by_head(from.0, from.1, from.2, exact[i].buffer_mut(), turns, n, heads, d, part).unwrap();
                super::fast_heads(&gpu, from, fast[i].buffer_mut(), turns, (n, heads, d, wide), part, i > 0).unwrap();
            }
            let divisor = (d as f32).sqrt();
            let (mut want, mut got) = (gpu.scratch(n * width).unwrap(), gpu.scratch(n * width).unwrap());
            let [q, k, v] = &exact;
            gpu.vision_attention(q.buffer(), k.buffer(), v.buffer(), want.buffer_mut(), n, heads, d, divisor).unwrap();
            let [q, k, v] = &fast;
            super::fast_attention(
                &gpu,
                [q.buffer(), k.buffer(), v.buffer()],
                got.buffer_mut(),
                (n, heads, d, wide),
                divisor,
            )
            .unwrap();
            let (want, got) = (back(&gpu, want.buffer(), n * width), back(&gpu, got.buffer(), n * width));
            let off = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(off < 1e-2, "{n} patches, {heads} heads of {d}: {off}");
        }
    }

    /// Laying a product out by head, with and without the rotary turns, and the attention over every patch (scores,
    /// softmax, weighted sum) give the bits of the CPU's (`vision::by_head`, `vision::attend`): patch counts that
    /// are not whole warps or key tiles, head sizes with a tail past 32 values, and tiles of few queries.
    #[test]
    fn attention_over_every_patch_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (n, heads, d) in [
            (77, 3, 64),
            (130, 2, 40),
            (5, 4, 32),
            (257, 2, 64),
            (300, 2, 128),
            (161, 3, 72),
            (90, 2, 80),
            (70, 2, 8),
            (64, 2, 96),
        ] {
            let width = heads * d;
            let stride = 3 * width;
            let qkv = floats(n as u64 + d as u64, n * stride, 2.0);
            let turns: Vec<f32> = floats(9, n * d, 1.0);
            let qkv_g = put(&gpu, &qkv);
            let turns_g = put(&gpu, &turns);
            // By head, copied.
            let qkv_ref = &qkv;
            let part = |off: usize| move |p: usize| &qkv_ref[p * stride + off..p * stride + off + width];
            let copy = |from: &[f32], to: &mut [f32], _: usize| to.copy_from_slice(from);
            let want_v = crate::vision::by_head(part(2 * width), n, heads, d, copy);
            let mut vg = gpu.scratch(heads * n * d).unwrap();
            gpu.vision_by_head(qkv_g.buffer(), stride, 2 * width, vg.buffer_mut(), None, n, heads, d, d).unwrap();
            assert_same_bits("by head", &back(&gpu, vg.buffer(), heads * n * d), &want_v);
            // By head, turned in parts of the head (one part, as Qwen's tower has, and two, as Gemma's).
            for parts in [1usize, 2] {
                let size = d / parts;
                let half = size / 2;
                let turned = |from: &[f32], to: &mut [f32], p: usize| {
                    for j in 0..d / 2 {
                        let (c, s) =
                            (turns[(p * (d / 2) + j) * 2 % (n * d)], turns[(p * (d / 2) + j) * 2 % (n * d) + 1]);
                        let (a, b) = ((j / half) * size + j % half, (j / half) * size + j % half + half);
                        to[a] = from[a] * c - from[b] * s;
                        to[b] = from[a] * s + from[b] * c;
                    }
                };
                let want = crate::vision::by_head(part(0), n, heads, d, turned);
                let mut qg = gpu.scratch(heads * n * d).unwrap();
                gpu.vision_by_head(
                    qkv_g.buffer(),
                    stride,
                    0,
                    qg.buffer_mut(),
                    Some(turns_g.buffer()),
                    n,
                    heads,
                    d,
                    size,
                )
                .unwrap();
                assert_same_bits(
                    &format!("turned by head, {parts} parts"),
                    &back(&gpu, qg.buffer(), heads * n * d),
                    &want,
                );
            }
            // Attention.
            let (q, k) = (
                crate::vision::by_head(part(0), n, heads, d, copy),
                crate::vision::by_head(part(width), n, heads, d, copy),
            );
            let divisor = (d as f32).sqrt();
            let want = crate::vision::attend(&q, &k, &want_v, n, heads, d, divisor);
            let (qg, kg, vg) = (put(&gpu, &q), put(&gpu, &k), put(&gpu, &want_v));
            for (score_floats, stream) in [(1 << 20, true), (3 * heads * n, true), (37 * heads * n, false)] {
                let mut out = gpu.scratch(n * width).unwrap();
                super::attention_in_tiles(
                    &gpu,
                    qg.buffer(),
                    kg.buffer(),
                    vg.buffer(),
                    out.buffer_mut(),
                    n,
                    heads,
                    d,
                    divisor,
                    score_floats,
                    stream,
                )
                .unwrap();
                assert_same_bits(
                    &format!("attention of {n} patches, {heads} heads of {d}, tiles of {score_floats}"),
                    &back(&gpu, out.buffer(), n * width),
                    &want,
                );
            }
        }
    }
}
