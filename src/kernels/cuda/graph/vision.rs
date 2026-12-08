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
//! row of a query is softmaxed at once, with the pass's own `attention_softmax`).

use tensmath_cuda::GpuBuffer;
use tensmath_cuda::KernelArg;

use super::{Gpu, u32_of};
use crate::error::Result;
use crate::kernels::Matrix;
use tensmath_cuda::GpuWeights;

/// Threads in a block of the elementwise kernels (ops.rs's `BLOCK`).
const BLOCK: u32 = 256;

/// Threads of `vision_scores`' blocks (`SCORE_TOKENS` in forward.cu).
const SCORE_TOKENS: u32 = 128;

/// The most floats a tile's scores may take, 128 MiB: the tile is as many queries as fit.
const SCORE_FLOATS: usize = 32 << 20;

/// Checks that `buffer` holds `floats` values from its start.
fn need(buffer: &GpuBuffer, floats: usize) -> Result<()> {
    Ok(buffer.check_range(0, 4 * floats)?)
}

/// The vision towers' steps on a [`Gpu`].
pub(crate) trait VisionGpu {
    /// A copy of `matrix`'s weights for one use, in the staging memory (given back when dropped), where the GPU has a
    /// kernel for its format.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU has no room for the copy.
    fn stage_matrix(self: &std::sync::Arc<Self>, matrix: &Matrix) -> Result<Option<GpuWeights>>;

    /// `x = x + bias[i % width]` for `count` values.
    fn vision_add_bias(&self, y: &mut GpuBuffer, bias: &GpuBuffer, count: usize, width: usize) -> Result<()>;

    /// The tower's layer norm of `rows` rows of `width` values of `x` into `y`, with weight `w` and bias `b`.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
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
    ) -> Result<()>;

    /// `rms_norm` of `rows` rows of `width` values of `x` into `y` with weights `w` (a plain buffer of `width`
    /// floats).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
    fn vision_rms_norm_to(
        &self,
        x: &GpuBuffer,
        y: &mut GpuBuffer,
        w: &GpuBuffer,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()>;

    /// `rms_norm` of `rows` rows of `width` values in place with weights `w` (a plain buffer of `width` floats).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
    fn vision_rms_norm(&self, x: &mut GpuBuffer, w: &GpuBuffer, rows: usize, width: usize, eps: f32) -> Result<()>;

    /// `x = x + y` for `count` values.
    fn vision_add(&self, x: &mut GpuBuffer, y: &GpuBuffer, count: usize) -> Result<()>;

    /// `y = clamp(x, low, high)` for `count` values.
    fn vision_clamp(&self, x: &GpuBuffer, y: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()>;

    /// `x = clamp(x, low, high)` in place for `count` values.
    fn vision_clamp_in_place(&self, x: &mut GpuBuffer, count: usize, low: f32, high: f32) -> Result<()>;

    /// The tower's GELU in place for `count` values.
    fn vision_gelu_tanh(&self, x: &mut GpuBuffer, count: usize) -> Result<()>;

    /// `geglu`: `g = gelu(g) * u` in place on `g`, for `count` values.
    fn vision_geglu(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize) -> Result<()>;

    /// The `n` rows of `src` (`stride` values apart, the head `h` of a row from value `off + h * d`) laid out by
    /// head into `dst` ([heads, n, d]), turned by `turns` (per patch, `d / 2` pairs of cos and sin) where given,
    /// in parts of `part` values (`vision_by_head` in forward.cu).
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] for a buffer too small.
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
    ) -> Result<()>;

    /// Attention of every one of `n` patches over all of them, for `heads` heads of `d` values (`q`, `k` and `v` laid
    /// out by head, [heads, n, d]): scores `dot / divisor`, their softmax, and the weighted sum of the values, into
    /// `out` ([n, heads * d]). A tile of queries at a time, so that the scores of a tile fit.
    ///
    /// # Errors
    ///
    /// [`crate::error::Error::Mem`] if the GPU runs out of memory.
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
    ) -> Result<()>;

    /// [`Gpu::vision_attention`] with the most floats of scores a tile may take given (a test makes it small, to
    /// run several tiles).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;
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

    #[allow(clippy::too_many_arguments)]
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
        need(q, heads * n * d)?;
        need(k, heads * n * d)?;
        need(v, heads * n * d)?;
        need(out, n * heads * d)?;
        let tile = (score_floats / (heads * n).max(1)).clamp(1, n);
        let stride = n;
        let mut scores = self.scratch(tile * heads * stride)?;
        // Every query sees all of the keys: the run [0, n).
        let n32 = u32_of(n)?;
        let range: Vec<u32> = (0..tile).flat_map(|_| [0u32, n32]).collect();
        let mut ranges = self.scratch(range.len())?;
        let bytes: Vec<u8> = range.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.device().upload(&bytes, ranges.buffer_mut(), 0)?;
        let mut first = 0;
        while first < n {
            let t = tile.min(n - first);
            let mut arguments = [
                KernelArg::In(q),
                KernelArg::In(k),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::U32(u32_of(d)?),
                KernelArg::U32(u32_of(first)?),
                KernelArg::U64(stride as u64),
                KernelArg::F32(divisor),
            ];
            // SAFETY: vision_scores(q, k, scores, n, heads, d, q_first, stride, divisor): reads q and k ([heads, n, d],
            // checked above) and writes t * heads rows of `stride` >= n floats of scores (sized for a full tile).
            unsafe {
                super::kernels_of(self)?.vision_scores.launch(
                    [u32_of(n.div_ceil(SCORE_TOKENS as usize))?, u32_of(t * heads)?, 1],
                    [SCORE_TOKENS, 1, 1],
                    &mut arguments,
                )
            }?;
            let mut softmax = [
                KernelArg::In(ranges.buffer()),
                KernelArg::Out(scores.buffer_mut()),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::U64(stride as u64),
                KernelArg::U64(0),
                KernelArg::U32(0),
            ];
            // SAFETY: attention_softmax(range, scores, n_head, stride, sinks, has_sinks): the rows (t, h) of the tile,
            // each of the run [0, n) the `ranges` buffer gives every query; no sinks (a null pointer, not read).
            unsafe {
                super::kernels_of(self)?.attention_softmax.launch([u32_of(t * heads)?, 1, 1], [128, 1, 1], &mut softmax)
            }?;
            let mut weighted = [
                KernelArg::In(scores.buffer()),
                KernelArg::In(v),
                KernelArg::Out(out),
                KernelArg::U32(u32_of(n)?),
                KernelArg::U32(u32_of(heads)?),
                KernelArg::U32(u32_of(d)?),
                KernelArg::U32(u32_of(first)?),
                KernelArg::U64(stride as u64),
            ];
            // SAFETY: vision_weighted(scores, v, out, n, heads, d, q_first, stride): reads t * heads softmaxed rows and v,
            // writes the t queries' rows of `out` ([n, heads * d]), all inside (checked above).
            unsafe {
                super::kernels_of(self)?.vision_weighted.launch(
                    [u32_of(t * heads)?, 1, 1],
                    [u32_of(d)?, 1, 1],
                    &mut weighted,
                )
            }?;
            first += t;
        }
        Ok(())
    }
}

fn too_large() -> crate::error::Error {
    crate::error::Error::Unsupported { path: Default::default(), detail: "a GPU step over too many values".into() }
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

    /// Laying a product out by head, with and without the rotary turns, and the attention over every patch (scores,
    /// softmax, weighted sum) give the bits of the CPU's (`vision::by_head`, `vision::attend`): patch counts that
    /// are not whole warps or key tiles, head sizes with a tail past 32 values, and tiles of few queries.
    #[test]
    fn attention_over_every_patch_gives_the_bits_of_the_cpu() {
        let Some((gpu, _guard)) = gpu() else { return };
        for (n, heads, d) in [(77, 3, 64), (130, 2, 40), (5, 4, 32), (257, 2, 64)] {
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
            for score_floats in [1 << 20, 3 * heads * n] {
                let mut out = gpu.scratch(n * width).unwrap();
                gpu.vision_attention_in_tiles(
                    qg.buffer(),
                    kg.buffer(),
                    vg.buffer(),
                    out.buffer_mut(),
                    n,
                    heads,
                    d,
                    divisor,
                    score_floats,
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
