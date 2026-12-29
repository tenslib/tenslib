//! inkling2_loop's steps on the GPU (`ink_*` of forward.cu), each the bits of its CPU function in
//! `crate::model::inkling`: the depth mix, the clipping, the short convolutions, the controllers' last step and the
//! attention scores with the relative-position bias.

use tensmath_cuda::GpuBuffer;
use tensmath_cuda::KernelArg;

use super::{BLOCK, Gpu, MAX_CONV, grid, need, u32_of};
use crate::error::{Error, Result};
use crate::kernels::steps::InklingGpu;

/// The most states [`Gpu::ink_mix`] takes (`INK_MIX_MAX` in forward.cu).
pub(crate) const INK_MIX_MAX: usize = 64;

impl InklingGpu for Gpu {
    #[allow(clippy::too_many_arguments)]
    fn ink_mix(
        &self,
        states: &GpuBuffer,
        count: usize,
        stride: usize,
        t0: usize,
        n: usize,
        query: &GpuBuffer,
        nq: usize,
        embd: usize,
        out: &mut GpuBuffer,
    ) -> Result<()> {
        if count == 0 || count > INK_MIX_MAX {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("a depth mix of {count} states on the GPU (at most {INK_MIX_MAX})"),
            });
        }
        need(states, 0, (count - 1) * stride + (t0 + n) * embd, 4)?;
        need(query, 0, nq * embd, 4)?;
        need(out, 0, nq * n * embd, 4)?;
        if n == 0 {
            return Ok(());
        }
        let root = (embd as f32).sqrt();
        let mut arguments = [
            KernelArg::In(states),
            KernelArg::U32(u32_of(count)?),
            KernelArg::U64(stride as u64),
            KernelArg::U32(u32_of(t0)?),
            KernelArg::In(query),
            KernelArg::Out(out),
            KernelArg::U32(u32_of(nq)?),
            KernelArg::U32(u32_of(embd)?),
            KernelArg::F32(root),
        ];
        // SAFETY: ink_mix(const float* states, u32 count, u64 stride, u32 t0, const float* query, float* out, u32 nq,
        // u32 embd, float root), grid (n, nq), 128 threads: it reads rows t0 .. t0 + n of `count` states `stride`
        // apart, nq * embd floats of query, and writes nq * n * embd floats of out (all inside, checked above);
        // count <= INK_MIX_MAX, the size of its shared weights (checked above).
        unsafe { super::kernels_of(self)?.ink_mix.launch([u32_of(n)?, u32_of(nq)?, 1], [128, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ink_clip(
        &self,
        x: &mut GpuBuffer,
        x_at: usize,
        scale: Option<&GpuBuffer>,
        tau: Option<&GpuBuffer>,
        rows: usize,
        heads: usize,
        width: usize,
        limit: f32,
    ) -> Result<()> {
        need(x, x_at, rows * heads * width, 4)?;
        let no = self.scratch(1)?;
        if let Some(s) = scale {
            need(s, 0, heads * width, 4)?;
        }
        if let Some(t) = tau {
            need(t, 0, rows, 4)?;
        }
        let units = rows * heads;
        if units == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::OutAt(x, 4 * x_at),
            KernelArg::In(scale.unwrap_or(no.buffer())),
            KernelArg::U32(u32::from(scale.is_some())),
            KernelArg::In(tau.unwrap_or(no.buffer())),
            KernelArg::U32(u32::from(tau.is_some())),
            KernelArg::U32(u32_of(rows)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::F32(limit),
        ];
        // SAFETY: ink_clip(float* x, const float* scale, u32 has_scale, const float* tau, u32 has_tau, u32 rows, u32
        // heads, u32 width, float limit), a warp per head, four to a block of 128 threads: it rewrites rows * heads *
        // width floats of x from x_at, reads heads * width of scale and rows of tau only where flagged (inside,
        // checked above).
        unsafe {
            super::kernels_of(self)?.ink_clip.launch([u32_of(units.div_ceil(4))?, 1, 1], [128, 1, 1], &mut arguments)
        }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ink_conv(
        &self,
        x: &GpuBuffer,
        kernel: &GpuBuffer,
        taps: Option<(&GpuBuffer, usize)>,
        hist: &mut GpuBuffer,
        hist_at: usize,
        out: &mut GpuBuffer,
        n: usize,
        width: usize,
        nc: usize,
        snaps: Option<(&mut GpuBuffer, usize, usize)>,
    ) -> Result<()> {
        if nc == 0 || nc > MAX_CONV {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("a short convolution of {nc} taps on the GPU (at most {MAX_CONV})"),
            });
        }
        need(x, 0, n * width, 4)?;
        need(out, 0, n * width, 4)?;
        need(kernel, 0, width * nc, 4)?;
        need(hist, hist_at, (nc - 1) * width, 4)?;
        let no = self.scratch(1)?;
        let (taps_buffer, heads) = match taps {
            Some((t, heads)) => {
                assert!(heads > 0 && width.is_multiple_of(heads), "the taps' heads divide the width");
                need(t, 0, n * heads * nc, 4)?;
                (t, heads)
            }
            None => (no.buffer(), 1),
        };
        let root = (((if taps.is_some() { 2 } else { 1 }) * nc + 1) as f32).sqrt();
        let mut none = self.scratch(1)?;
        let (snap_buffer, snap, stride, first, snap_at) = match snaps {
            Some((buffer, first, stride)) => {
                need(buffer, hist_at, (first + n.max(1) - 1) * stride + (nc - 1) * width, 4)?;
                (buffer, 1u32, stride, first, hist_at)
            }
            None => (none.buffer_mut(), 0, 0, 0, 0),
        };
        let mut arguments = [
            KernelArg::In(x),
            KernelArg::In(kernel),
            KernelArg::In(taps_buffer),
            KernelArg::U32(u32::from(taps.is_some())),
            KernelArg::OutAt(hist, 4 * hist_at),
            KernelArg::Out(out),
            KernelArg::U32(u32_of(n)?),
            KernelArg::U32(u32_of(width)?),
            KernelArg::U32(u32_of(nc)?),
            KernelArg::U32(u32_of(heads)?),
            KernelArg::F32(root),
            KernelArg::OutAt(snap_buffer, 4 * snap_at),
            KernelArg::U32(snap),
            KernelArg::U64(stride as u64),
            KernelArg::U64(first as u64),
        ];
        // SAFETY: ink_conv(const float* x, const float* kernel, const float* taps, u32 has_taps, float* hist, float*
        // out, u32 n, u32 width, u32 nc, u32 heads, float root, float* snaps, u32 snap, u64 snap_stride, u64 first), a
        // thread per channel: it reads n * width floats of x, width * nc of kernel, n * heads * nc of taps only with
        // has_taps, rewrites (nc - 1) * width of hist from hist_at, writes n * width of out, and with snap (nc - 1) *
        // width floats at each of copies first .. first + n of snaps from hist_at (all inside, checked above); nc <=
        // MAX_CONV, its window's size.
        unsafe { super::kernels_of(self)?.ink_conv.launch(grid(width)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    fn ink_control(
        &self,
        forget: &mut GpuBuffer,
        cur: &GpuBuffer,
        gain: &GpuBuffer,
        msg: &GpuBuffer,
        msg_at: usize,
        count: usize,
    ) -> Result<()> {
        need(forget, 0, count, 4)?;
        need(cur, 0, count, 4)?;
        need(gain, 0, count, 4)?;
        need(msg, msg_at, count, 4)?;
        if count == 0 {
            return Ok(());
        }
        let mut arguments = [
            KernelArg::Out(forget),
            KernelArg::In(cur),
            KernelArg::In(gain),
            KernelArg::InAt(msg, 4 * msg_at),
            KernelArg::U64(count as u64),
        ];
        // SAFETY: ink_control(float* forget, const float* cur, const float* gain, const float* msg, u64 count), a
        // thread per value: it touches `count` floats of each (inside, checked above).
        unsafe { super::kernels_of(self)?.ink_control.launch(grid(count)?, [BLOCK, 1, 1], &mut arguments) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ink_scores(
        &self,
        q: &GpuBuffer,
        kc: &GpuBuffer,
        r: &GpuBuffer,
        sink: &GpuBuffer,
        rel_bias: &GpuBuffer,
        positions: &GpuBuffer,
        cpos_at: usize,
        pos_at: usize,
        bounds_at: usize,
        scores: &mut GpuBuffer,
        (n, n_head, n_head_kv, d): (usize, usize, usize, usize),
        (n_rel, extent, cached, stride): (usize, usize, usize, usize),
    ) -> Result<()> {
        assert!(n_head_kv > 0 && n_head.is_multiple_of(n_head_kv), "query heads share key heads evenly");
        need(q, 0, n * n_head * d, 4)?;
        need(kc, 0, cached * n_head_kv * d, 2)?;
        need(r, 0, n * n_head * n_rel, 4)?;
        need(sink, 0, n * n_head, 4)?;
        need(rel_bias, 0, extent * n_rel, 4)?;
        need(positions, cpos_at, cached, 4)?;
        need(positions, pos_at, n, 4)?;
        need(positions, bounds_at, 2 * n, 4)?;
        need(scores, 0, n * n_head * stride, 4)?;
        if n * n_head == 0 || stride == 0 {
            return Ok(());
        }
        // The dot products as every family's exact order has them, a scale of 1 leaving them as they are; then the division
        // by the root and the bias. (A kernel of its own did it all until 2026-12-28, a thread a dot product reading its
        // key by itself: 7.2 of the 10.3 s of a 4,084-token prompt of Inkling-2-Mini on an RTX 5060 Ti.)
        let shape = (n, n_head, n_head_kv, d);
        super::attention_scores_into(self, (q, 0), kc, (positions, bounds_at), scores, shape, 1.0, cached, stride)?;
        let mut arguments = [
            KernelArg::In(r),
            KernelArg::In(sink),
            KernelArg::In(rel_bias),
            KernelArg::InAt(positions, 4 * cpos_at),
            KernelArg::InAt(positions, 4 * pos_at),
            KernelArg::InAt(positions, 4 * bounds_at),
            KernelArg::Out(scores),
            KernelArg::U32(u32_of(n_head)?),
            KernelArg::U32(u32_of(n_rel)?),
            KernelArg::U32(u32_of(extent)?),
            KernelArg::F32((d as f32).sqrt()),
            KernelArg::U64(stride as u64),
        ];
        // SAFETY: ink_bias(const float* r, const float* sink, const float* rel_bias, const u32* cpos, const u32* pos, const
        // u32* range, float* scores, u32 n_head, u32 n_rel, u32 extent, float root, u64 stride), grid (n * n_head,
        // ceil(stride / 128)), 128 threads: it reads n * n_head rows of n_rel floats of r and one of sink, the positions
        // of each token's run (below `cached`), n positions and 2 * n run ends (the caller promises the runs end at or below
        // `cached` and are at most `stride` long, and that the distances below `extent` index rel_bias), and reads and
        // writes each run's scores inside the n * n_head * stride floats of `scores` (all inside, checked above).
        unsafe {
            super::kernels_of(self)?.ink_bias.launch(
                [u32_of(n * n_head)?, u32_of(stride.div_ceil(128))?, 1],
                [128, 1, 1],
                &mut arguments,
            )
        }?;
        Ok(())
    }
}
