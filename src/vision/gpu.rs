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
use crate::kernels::gpu::steps::*;
use crate::kernels::gpu::{Gpu, GpuWeights, launch_products};

/// A picture's pass on one GPU.
pub(super) struct Run {
    gpu: Arc<Gpu>,
    /// What the block being run uses and must not give back before the GPU is done with it.
    buffers: Vec<PooledBuffer>,
    weights: Vec<GpuWeights>,
}

impl Run {
    pub(super) fn new(gpu: &Arc<Gpu>) -> Self {
        Run { gpu: Arc::clone(gpu), buffers: Vec::new(), weights: Vec::new() }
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
        let mut by = self.gpu.scratch(rows * n)?;
        launch_products(&[(&staged, 0, rows)], x, 0, n * cols, n, by.buffer_mut())?;
        self.gpu.finish_rows(by.buffer(), 0, dst, 0, None, 0, n, rows, rows, false, 1.0)?;
        self.weights.push(staged);
        self.buffers.push(by);
        if let Some(bias) = bias {
            let place = self.upload(bias)?;
            self.gpu.vision_add_bias(dst, self.buffers[place].buffer(), n * rows, rows)?;
        }
        Ok(())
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
