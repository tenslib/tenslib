//! # A vision tower's blocks on the GPU
//!
//! What a tower does between the patch embedding and the merger (or pooler) is the same kind of work as a language
//! model's prompt: products, norms, attention over every patch. [`Run`] holds what a picture's pass needs on the GPU
//! (the working buffers, the weights copied in for one use) and offers the steps; each tower's `blocks_on_gpu`
//! strings them together as its CPU code does, and the steps give that code's bits (`kernels/cuda/graph/vision.rs`).
//!
//! A picture's weights are copied to the GPU's staging memory a block at a time, for that block's products, and given
//! back: nothing of the tower stays on the GPU between pictures, so it takes no room from the language model.
//!
//! The pass is queued as it is written and waited for at the end of each block, where what the block used is let go
//! (the GPU's working memory is reused in order, but a copy of weights must not be given back while a queued product
//! still reads it).

use std::sync::Arc;

use crate::kernels::gpu::GpuBuffer;
use crate::kernels::gpu::pool::PooledBuffer;

use crate::error::{Error, Result};
use crate::kernels::Matrix;
#[cfg(feature = "cuda")]
use crate::kernels::cuda::graph::vision as fast;
use crate::kernels::gpu::steps::*;
use crate::kernels::gpu::{Gpu, GpuWeights, launch_products};

/// Which of a block's three inputs of the attention ([`Run::lay_out`]).
#[derive(Debug, Clone, Copy)]
pub(super) enum Of {
    Queries,
    Keys,
    Values,
}

/// The queries, keys and values of a picture's patches, laid out for the attention ([`Run::heads`]).
pub(super) struct Heads {
    q: PooledBuffer,
    k: PooledBuffer,
    v: PooledBuffer,
    heads: usize,
    d: usize,
    /// The fast mode's layout, and the values a head takes in it (`fast_head`).
    #[cfg(feature = "cuda")]
    wide: Option<usize>,
}

/// A picture's pass on one GPU.
pub(super) struct Run {
    gpu: Arc<Gpu>,
    /// The fast mode, on a GPU that has it for a tower: products with F16 weights and the attention on the tensor cores.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    fast: bool,
    /// What the block being run uses and must not give back before the GPU is done with it.
    buffers: Vec<PooledBuffer>,
    weights: Vec<GpuWeights>,
    /// The next block's weights, being copied in ([`Run::copy_ahead`]).
    #[cfg(feature = "cuda")]
    ahead: Option<fast::CopyAhead>,
}

impl Run {
    /// A pass on `gpu`, the language model's own where the session runs there: the memory it holds or keeps for reuse
    /// ([`Gpu::hold_working_memory`], the pools) is given back first, since a model that fills the GPU leaves a tower none.
    ///
    /// With `fast`, the fast mode where the GPU has it (`kernels/cuda/graph/vision_fast.cu`): not the CPU's bits.
    pub(super) fn new(gpu: &Arc<Gpu>, fast: bool) -> Self {
        #[cfg(feature = "cuda")]
        {
            gpu.give_up_held();
            gpu.trim_pools();
        }
        Run {
            gpu: Arc::clone(gpu),
            fast,
            buffers: Vec::new(),
            weights: Vec::new(),
            #[cfg(feature = "cuda")]
            ahead: fast::CopyAhead::new(gpu).ok(),
        }
    }

    /// A buffer for `floats` values.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU has no room.
    pub(super) fn buffer(&self, floats: usize) -> Result<PooledBuffer> {
        Ok(self.gpu.scratch(floats)?)
    }

    /// A buffer holding `values`, kept until the end of the block.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU has no room.
    pub(super) fn upload(&mut self, values: &[f32]) -> Result<usize> {
        let mut buffer = self.gpu.scratch(values.len())?;
        self.gpu.upload_f32(values, buffer.buffer_mut(), 0)?;
        self.buffers.push(buffer);
        Ok(self.buffers.len() - 1)
    }

    /// The buffer [`Run::upload`] returned the place of.
    pub(super) fn held(&self, place: usize) -> &GpuBuffer {
        self.buffers[place].buffer()
    }

    /// `dst = x * w^T (+ bias)`: `n` rows of `x` through the matrix `w` (the products of the exact mode, in the
    /// CPU's bits) into `dst`, laid out a row of `w.rows()` values a patch. The weights are copied in for this use.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU has no room; [`Error::Unsupported`] for weights in a format the GPU has no kernel
    /// for.
    pub(super) fn linear(
        &mut self,
        w: &Matrix,
        bias: Option<&[f32]>,
        x: &GpuBuffer,
        n: usize,
        dst: &mut GpuBuffer,
    ) -> Result<()> {
        let (rows, cols) = (w.rows(), w.cols());
        let staged = self.gpu.stage_matrix(w)?.ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: format!("the GPU has no kernel for the format of {}", w.name()),
        })?;
        self.product(&staged, (rows, cols), (x, 0), n, (dst, 0))?;
        self.weights.push(staged);
        if let Some(bias) = bias {
            let place = self.upload(bias)?;
            self.gpu.vision_add_bias(dst, self.buffers[place].buffer(), n * rows, rows)?;
        }
        Ok(())
    }

    /// Queues the copies of the next block's weights beside the work queued so far, for the [`Run::next_block`] that asks for
    /// them. Where that cannot be (no room for two blocks' weights, or a GPU that reads them where they are), nothing
    /// happens, and that call copies them.
    pub(super) fn copy_ahead(&mut self, block: &[&Matrix]) {
        #[cfg(feature = "cuda")]
        if let Some(ahead) = &mut self.ahead {
            ahead.queue(block);
        }
        #[cfg(not(feature = "cuda"))]
        let _ = block;
    }

    /// Starts a block: its weights are at the places 0, 1, ... of [`Run::apply`], in `block`'s order. They are those of the last
    /// [`Run::copy_ahead`], which must have been given the same block, or copied now.
    ///
    /// # Errors
    ///
    /// As for [`Run::linear`].
    pub(super) fn next_block(&mut self, block: &[&Matrix]) -> Result<()> {
        self.weights.clear();
        #[cfg(feature = "cuda")]
        if let Some(ahead) = &mut self.ahead {
            self.weights = ahead.take()?;
            assert!(self.weights.is_empty() || self.weights.len() == block.len(), "the block that was copied ahead");
        }
        for w in &block[self.weights.len()..] {
            self.weights.push(self.gpu.stage_matrix(w)?.ok_or_else(|| Error::Unsupported {
                path: Default::default(),
                detail: format!("the GPU has no kernel for the format of {}", w.name()),
            })?);
        }
        Ok(())
    }

    /// `n` rows of `x` from value `x_at` on through the block's weights `place` ([`Run::next_block`]; `rows` x `cols`), into `dst` from value
    /// `dst_at` on: [`Run::linear`]'s product without a bias.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU has no room.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply(
        &mut self,
        place: usize,
        (rows, cols): (usize, usize),
        (x, x_at): (&GpuBuffer, usize),
        n: usize,
        (dst, dst_at): (&mut GpuBuffer, usize),
    ) -> Result<()> {
        self.product(&self.weights[place], (rows, cols), (x, x_at), n, (dst, dst_at))
    }

    /// `n` rows of `x` through the weights `w`, laid out a row of `rows` values a patch.
    fn product(
        &self,
        w: &GpuWeights,
        (rows, cols): (usize, usize),
        (x, x_at): (&GpuBuffer, usize),
        n: usize,
        (dst, dst_at): (&mut GpuBuffer, usize),
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.fast && fast::product_f16_covers(&self.gpu, w, n) {
            return fast::product_f16(&self.gpu, w, (x, x_at), n, (dst, dst_at));
        }
        let mut by = self.gpu.scratch(rows * n)?;
        launch_products(&[(w, 0, rows)], x, x_at, n * cols, n, by.buffer_mut())?;
        // `by` goes back to the pool here: whoever takes it next queues its work behind this.
        self.gpu.finish_rows(by.buffer(), 0, dst, dst_at, None, 0, n, rows, rows, false, 1.0)?;
        Ok(())
    }

    /// Room for the queries, keys and values of `n` patches, `heads` heads of `d` values, laid out for the attention.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU has no room.
    pub(super) fn heads(&self, n: usize, heads: usize, d: usize) -> Result<Heads> {
        #[cfg(feature = "cuda")]
        let wide = if self.fast { fast::fast_head(&self.gpu, d) } else { None };
        #[cfg(not(feature = "cuda"))]
        let wide: Option<usize> = None;
        // The fast mode's keys and values are halves.
        let (q, kv) = wide.map_or((n * heads * d, n * heads * d), |w| (n * heads * w, (n * heads * w).div_ceil(2)));
        Ok(Heads {
            q: self.buffer(q)?,
            k: self.buffer(kv)?,
            v: self.buffer(kv)?,
            heads,
            d,
            #[cfg(feature = "cuda")]
            wide,
        })
    }

    /// Lays `n` patches' queries, keys or values (`which`) out by head from the rows of `src` (value `off` of a row on, `stride` a
    /// row), turned by `turns` in parts of `part` values where given: [`VisionGpu::vision_by_head`].
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] for a buffer too small.
    pub(super) fn lay_out(
        &self,
        into: &mut Heads,
        which: Of,
        (src, stride, off): (&GpuBuffer, usize, usize),
        turns: Option<(&GpuBuffer, usize)>,
        n: usize,
    ) -> Result<()> {
        let (heads, d) = (into.heads, into.d);
        let (turns, part) = turns.map_or((None, d), |(turns, part)| (Some(turns), part));
        #[cfg(feature = "cuda")]
        let wide = into.wide;
        let dst = match which {
            Of::Queries => &mut into.q,
            Of::Keys => &mut into.k,
            Of::Values => &mut into.v,
        };
        #[cfg(feature = "cuda")]
        if let Some(wide) = wide {
            let half = !matches!(which, Of::Queries);
            let shape = (n, heads, d, wide);
            return fast::fast_heads(&self.gpu, (src, stride, off), dst.buffer_mut(), turns, shape, part, half);
        }
        self.gpu.vision_by_head(src, stride, off, dst.buffer_mut(), turns, n, heads, d, part)
    }

    /// The attention of every one of the `n` patches laid out over all of them, into `dst`: [`VisionGpu::vision_attention`].
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if the GPU has no room.
    pub(super) fn attend(&self, of: &Heads, n: usize, divisor: f32, dst: &mut GpuBuffer) -> Result<()> {
        let [q, k, v] = [of.q.buffer(), of.k.buffer(), of.v.buffer()];
        #[cfg(feature = "cuda")]
        if let Some(wide) = of.wide {
            return fast::fast_attention(&self.gpu, [q, k, v], dst, (n, of.heads, of.d, wide), divisor);
        }
        self.gpu.vision_attention(q, k, v, dst, n, of.heads, of.d, divisor)
    }

    /// A merger's two products with the exact GELU between them, `rows` rows of `x`, back on the host. (That GELU, `gelu_erf`, is
    /// computed there: a few milliseconds.) Ends the block.
    ///
    /// # Errors
    ///
    /// As for [`Run::linear`].
    pub(super) fn merger(
        &mut self,
        first: &(Matrix, Vec<f32>),
        second: &(Matrix, Vec<f32>),
        x: &GpuBuffer,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let (inner, out) = (rows * first.0.rows(), rows * second.0.rows());
        let (mut between, mut done) = (self.buffer(inner)?, self.buffer(out)?);
        self.linear(&first.0, Some(&first.1), x, rows, between.buffer_mut())?;
        let mut h = self.download(between.buffer(), inner)?;
        crate::kernels::gelu_erf(&mut h);
        self.gpu.upload_f32(&h, between.buffer_mut(), 0)?;
        self.linear(&second.0, Some(&second.1), between.buffer(), rows, done.buffer_mut())?;
        let done = self.download(done.buffer(), out)?;
        self.end_block()?;
        Ok(done)
    }

    /// Waits for the GPU, and gives back what the block used.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if a kernel failed.
    pub(super) fn end_block(&mut self) -> Result<()> {
        self.gpu.synchronize()?;
        self.weights.clear();
        self.buffers.clear();
        Ok(())
    }

    /// `values` copied back to the host.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] if a kernel failed.
    pub(super) fn download(&self, from: &GpuBuffer, floats: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; floats];
        self.gpu.download_f32(from, 0, &mut out)?;
        Ok(out)
    }
}

/// What the pass took goes back to the GPU, for the language model.
#[cfg(feature = "cuda")]
impl Drop for Run {
    fn drop(&mut self) {
        self.ahead = None;
        let _ = self.gpu.synchronize();
        self.weights.clear();
        self.buffers.clear();
        self.gpu.trim_pools();
    }
}
