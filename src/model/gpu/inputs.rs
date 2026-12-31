//! A product's input in the GPU pass and the forms the fast mode makes of it once each (`FastInput`, `MoeInput`),
//! and the products that read them (`product_into`, `products_one_merged`).

use super::*;

/// One input of a step's products, `n` rows of `cols` values, and the forms of it the product kernels read,
/// each made when a product first needs it, so that the products that share an input share them too: in the
/// fast mode its packings (`kernels::cuda::fast`) and, for BF16 weights, its rounding to bfloat16; for many
/// tokens its rows in the order `linear_exact_f32` reads them.
pub(super) struct FastInput<'a> {
    pub(super) x: &'a crate::kernels::gpu::GpuBuffer,
    pub(super) at: usize,
    pub(super) cols: usize,
    pub(super) n: usize,
    /// The fast mode.
    pub(super) on: bool,
    /// The 4-bit prompt mode applies to this input's NVFP4 and MXFP4 products (`Model::set_fp4_prompts`), and its
    /// packings, each made once.
    pub(super) fp4: bool,
    pub(super) fp4_packed: Vec<crate::kernels::gpu::PackedFp4>,
    pub(super) q8_0: Option<kernels::gpu::Packed>,
    pub(super) q8k: Option<kernels::gpu::Packed>,
    /// Q4_1's and Q5_1's packing.
    pub(super) q8_1: Option<kernels::gpu::Packed>,
    /// The input as the fast mode's exact products read it for some formats (rounded to bfloat16 for BF16
    /// weights, packed and dequantised for the formats packed without integer kernels), each made once.
    // UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cpu/ggml-cpu.c type_traits_cpu: each format's vec_dot_type
    pub(super) rewritten: Vec<(Rewrite, crate::kernels::gpu::pool::PooledBuffer)>,
    /// The input rounded to bfloat16 as 16 bits, for the tensor cores (`kernels/cuda/bf16.cu`).
    pub(super) halves: Option<crate::kernels::gpu::pool::PooledBuffer>,
    /// The input, and its rewritten forms, in lane order (`kernels::cuda::in_lanes`).
    pub(super) lanes: Option<crate::kernels::gpu::pool::PooledBuffer>,
    pub(super) rewritten_lanes: Vec<(Rewrite, crate::kernels::gpu::pool::PooledBuffer)>,
}

impl<'a> FastInput<'a> {
    pub(super) fn new(model: &Model, x: &'a crate::kernels::gpu::GpuBuffer, at: usize, cols: usize, n: usize) -> Self {
        let on = model.precision == crate::model::Precision::Fast;
        let fp4 = on && model.fp4_prompts && n >= crate::model::FP4_FROM_TOKENS;
        FastInput {
            x,
            at,
            cols,
            n,
            on,
            fp4,
            fp4_packed: Vec::new(),
            q8_0: None,
            q8k: None,
            q8_1: None,
            rewritten: Vec::new(),
            halves: None,
            lanes: None,
            rewritten_lanes: Vec::new(),
        }
    }

    /// What the exact products with `w` read in place of this input ([`GpuWeights::fast_rewrite`] in the fast
    /// mode; None in the exact mode).
    pub(super) fn rewrite_for(&self, w: &kernels::gpu::GpuWeights) -> Option<Rewrite> {
        if self.on { w.fast_rewrite() } else { None }
    }

    /// The input packed as `packing`, packed now if it was not yet.
    pub(super) fn packed(&mut self, gpu: &Gpu, packing: kernels::gpu::Packing) -> Result<&kernels::gpu::Packed> {
        let slot = match packing {
            kernels::gpu::Packing::Q8_0 => &mut self.q8_0,
            kernels::gpu::Packing::Q8K => &mut self.q8k,
            kernels::gpu::Packing::Q8_1 => &mut self.q8_1,
        };
        if slot.is_none() {
            *slot = Some(gpu.pack(self.x, self.at, self.n, self.cols, packing)?);
        }
        Ok(slot.as_ref().expect("packed above"))
    }

    /// Whether a product of `w` with this input is laid out by its own launch for many tokens
    /// ([`product_into`]): on the tensor cores, or by `linear_exact_f32`. Then a matrix that holds several
    /// projections is multiplied a projection at a time; otherwise (one token, a few) in one launch, since
    /// launches of parts of a matrix keep the GPU less busy than one of the whole (Phi-3.5, one token: 3%
    /// slower in parts).
    pub(super) fn lays_out(&self, gpu: &Gpu, w: &Weights) -> bool {
        let a4 = w.matrix.a4();
        // Products the CPU computes come back through working memory and `finish`.
        let Some(w) = w.gpu.as_deref() else { return false };
        if self.fp4 && gpu.fp4_covers(w) && a4 {
            return true;
        }
        if self.on && Gpu::products_fast_cover(&[(w, 0, 0)], self.n).is_some() {
            return self.n >= kernels::gpu::FAST_TOKENS;
        }
        if self.on && gpu.bf16_mma_covers(w, self.n) {
            return true;
        }
        self.n > 1 && kernels::gpu::exact_lays_out(gpu, self.n, self.cols)
    }

    /// The input rewritten as `rewrite` says, made now if it was not yet.
    pub(super) fn rewritten(&mut self, gpu: &Gpu, rewrite: Rewrite) -> Result<&crate::kernels::gpu::GpuBuffer> {
        if !self.rewritten.iter().any(|(r, _)| *r == rewrite) {
            let made = gpu.rewrite(self.x, self.at, self.n, self.cols, rewrite)?;
            self.rewritten.push((rewrite, made));
        }
        Ok(self.rewritten.iter().find(|(r, _)| *r == rewrite).expect("made above").1.buffer())
    }

    /// The input packed for the 4-bit products of `dtype` weights, packed now if it was not yet.
    pub(super) fn fp4_packed(
        &mut self,
        gpu: &Gpu,
        dtype: tensmath::DTypeId,
    ) -> Result<&crate::kernels::gpu::PackedFp4> {
        if !self.fp4_packed.iter().any(|p| p.dtype() == dtype) {
            let packed = gpu.pack_fp4(self.x, self.at, self.n, self.cols, dtype)?;
            self.fp4_packed.push(packed);
        }
        Ok(self.fp4_packed.iter().find(|p| p.dtype() == dtype).expect("packed above"))
    }

    /// The input rounded to bfloat16 as 16 bits, made now if it was not yet.
    pub(super) fn halves(&mut self, gpu: &Gpu) -> Result<&crate::kernels::gpu::GpuBuffer> {
        if self.halves.is_none() {
            self.halves = Some(gpu.pack_bf16(self.x, self.at, self.n * self.cols)?);
        }
        Ok(self.halves.as_ref().expect("packed above").buffer())
    }

    /// The input in lane order, or with `rewrite` the rewritten input, reordered now if it was not yet.
    pub(super) fn in_lanes(&mut self, gpu: &Gpu, rewrite: Option<Rewrite>) -> Result<&crate::kernels::gpu::GpuBuffer> {
        let (n, cols) = (self.n, self.cols);
        if let Some(rewrite) = rewrite {
            if !self.rewritten_lanes.iter().any(|(r, _)| *r == rewrite) {
                let lanes = kernels::gpu::in_lanes(gpu, self.rewritten(gpu, rewrite)?, 0, n, cols)?;
                self.rewritten_lanes.push((rewrite, lanes));
            }
            return Ok(self.rewritten_lanes.iter().find(|(r, _)| *r == rewrite).expect("made above").1.buffer());
        }
        if self.lanes.is_none() {
            self.lanes = Some(kernels::gpu::in_lanes(gpu, self.x, self.at, n, cols)?);
        }
        Ok(self.lanes.as_ref().expect("reordered above").buffer())
    }
}

/// The product of rows `first .. first + rows` of `w` with the tokens of `input`, laid out into `dst`: token
/// `t`'s values from element `dst_at + t * stride`, with `v * scale + bias` when `affine` (what the product
/// kernels and then `finish` write). The fast kernels in the fast mode when `w`'s format has them, the exact
/// ones otherwise.
///
/// One token, and many tokens where `linear_exact_f32` or the tensor cores take them (prompts), are written by
/// the product's own launch; the cases between (2 to 15 tokens, rows that are not whole groups of 32 values,
/// older GPUs) go through working memory and `finish`. The same bits either way.
#[allow(clippy::too_many_arguments)]
pub(super) fn product_into(
    gpu: &Gpu,
    input: &mut FastInput,
    w: &Weights,
    first: usize,
    rows: usize,
    dst: &mut crate::kernels::gpu::GpuBuffer,
    dst_at: usize,
    stride: usize,
    bias: Option<&GpuVec>,
    affine: bool,
    scale: f32,
) -> Result<()> {
    let a4 = w.matrix.a4();
    let Some(w) = w.gpu.as_deref() else {
        return product_on_cpu_into(gpu, input, w.matrix, first, rows, dst, dst_at, stride, bias, affine, scale);
    };
    let (n, cols) = (input.n, input.cols);
    let laid = kernels::gpu::Laid { at: dst_at, stride, bias, affine, scale };
    // The 4-bit prompt mode's products (`Model::set_fp4_prompts`): NVFP4 weights, the input packed to NVFP4.
    if input.fp4 && gpu.fp4_covers(w) && a4 {
        let packed = input.fp4_packed(gpu, w.dtype())?;
        return Ok(gpu.product_fp4_laid(w, first, rows, packed, dst, laid)?);
    }
    let part = [(w, first, rows)];
    if input.on
        && let Some(packing) = Gpu::products_fast_cover(&part, n)
    {
        let packed = input.packed(gpu, packing)?;
        if n == 1 {
            return Ok(gpu.product_fast_into(w, first, rows, packed, dst, dst_at, bias, affine, scale)?);
        }
        if n >= kernels::gpu::FAST_TOKENS {
            return Ok(gpu.product_mma_laid(w, first, rows, packed, dst, laid)?);
        }
        let mut by = gpu.scratch(rows * n)?;
        gpu.products_fast(&part, packed, by.buffer_mut())?;
        return Ok(gpu.finish_rows(by.buffer(), 0, dst, dst_at, bias, first, n, rows, stride, affine, scale)?);
    }
    // The fast mode's BF16 products of many tokens on the tensor cores (`kernels/cuda/bf16.cu`), where the GPU
    // has them: the same exact products added in the tensor cores' order, not the CPU's bits.
    if input.on && gpu.bf16_mma_covers(w, n) {
        let halves = input.halves(gpu)?;
        return Ok(gpu.product_bf16_laid(w, first, rows, halves, n, dst, laid)?);
    }
    // The exact kernels, which in the fast mode read some formats' input rewritten, as llama.cpp's CPU backend
    // converts the input to each format's vec_dot_type: BF16 weights' input rounded to bfloat16, the input of
    // formats packed without integer kernels here packed and dequantised.
    // UPSTREAM llama.cpp f6d944f6d5d3 ggml/src/ggml-cpu/ggml-cpu.c type_traits_cpu
    let rewrite = input.rewrite_for(w);
    if n > 1 && kernels::gpu::exact_lays_out(gpu, n, cols) {
        let lanes = input.in_lanes(gpu, rewrite)?;
        return Ok(kernels::gpu::launch_exact_laid(w, first, rows, lanes, n, dst, laid)?);
    }
    let (x, x_at) = match rewrite {
        Some(r) => (input.rewritten(gpu, r)?, 0),
        None => (input.x, input.at),
    };
    if n == 1 {
        return Ok(gpu.product_one_into(w, first, rows, x, x_at, dst, dst_at, bias, affine, scale)?);
    }
    let mut by = gpu.scratch(rows * n)?;
    kernels::gpu::launch_products(&part, x, x_at, n * cols, n, by.buffer_mut())?;
    Ok(gpu.finish_rows(by.buffer(), 0, dst, dst_at, bias, first, n, rows, stride, affine, scale)?)
}

/// One token's products with two or three matrices of the pass that share their input (Q, K and V; gate and
/// up), or two or three row ranges of one matrix (a fused QKV or gate-up), in one launch where they can share
/// it ([`Gpu::product_one_parts`], [`Gpu::product_fast_parts`]): what [`product_into`] writes for each part
/// `(weights, first row, rows, dst, bias, affine, scale)` from element 0 of its dst, the same bits. Returns
/// false, having done nothing, where they cannot (more than one token, a matrix the CPU computes, formats or
/// widths that differ); the caller then takes its other way.
#[allow(clippy::type_complexity)]
pub(super) fn products_one_merged(
    gpu: &Gpu,
    input: &mut FastInput,
    parts: Vec<(&Weights, usize, usize, &mut crate::kernels::gpu::GpuBuffer, Option<&GpuVec>, bool, f32)>,
) -> Result<bool> {
    if input.n != 1 {
        return Ok(false);
    }
    let Some(on_gpu) = parts.iter().map(|(w, ..)| w.gpu.as_deref()).collect::<Option<Vec<_>>>() else {
        return Ok(false);
    };
    let covered: Vec<_> = on_gpu.iter().zip(&parts).map(|(w, (_, first, rows, ..))| (*w, *first, *rows)).collect();
    let fast = if input.on { Gpu::products_fast_cover(&covered, 1) } else { None };
    let mut ones: Vec<kernels::gpu::OnePart> = on_gpu
        .iter()
        .zip(parts)
        .map(|(w, (_, first_row, rows, dst, bias, affine, scale))| kernels::gpu::OnePart {
            weights: w,
            first_row,
            rows,
            dst,
            dst_at: 0,
            bias,
            affine,
            scale,
        })
        .collect();
    if let Some(packing) = fast {
        let packed = input.packed(gpu, packing)?;
        return Ok(gpu.product_fast_parts(&mut ones, packed)?);
    }
    // In the fast mode the exact kernels serve only parts that `product_into` would give to them, all with the same
    // input: none with fast products of its own, each reading the input rewritten alike. Parts of packings that
    // differ (an IQ4_NL file's Q and K, packed as Q8_0, beside its V of Q5_K, packed as Q8_K) are left to the
    // caller, a part at a time; the exact kernels would give them the exact mode's values.
    if input.on {
        let rewrite = input.rewrite_for(on_gpu[0]);
        if on_gpu.iter().any(|w| w.fast_packing().is_some() || input.rewrite_for(w) != rewrite) {
            return Ok(false);
        }
    }
    // The exact kernels, which in the fast mode read some formats' input rewritten, as in `product_into`.
    if let Some(rewrite) = input.rewrite_for(on_gpu[0]) {
        let x = input.rewritten(gpu, rewrite)?;
        return Ok(gpu.product_one_parts(&mut ones, x, 0)?);
    }
    let (x, at) = (input.x, input.at);
    Ok(gpu.product_one_parts(&mut ones, x, at)?)
}

/// The input of a product of all experts ([`Model::experts_on_gpu`] for many tokens), `rows` rows of `cols`
/// values, and the forms the fast mode makes of it once each: packed (as Q8_0 or Q8_K) for the formats
/// it packs, rounded to bfloat16 for BF16 weights, and in the 4-bit prompt mode packed to the 4-bit format of
/// NVFP4 or MXFP4 experts. In the exact mode, and for weights the fast mode does not pack (F32, F16), the
/// products read it as it is.
pub(super) struct MoeInput<'a> {
    pub(super) x: &'a crate::kernels::gpu::GpuBuffer,
    /// The rows of `x`, and where each row of the input is among them: u32 from the start of the buffer, each token's row
    /// once for each of its experts. None where `x` is the input as it is.
    pub(super) of: Option<(usize, &'a crate::kernels::gpu::GpuBuffer)>,
    /// `x` laid out row by row as `of` says, for the products that read it as it is.
    pub(super) laid: Option<crate::kernels::gpu::pool::PooledBuffer>,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) fast: bool,
    /// The 4-bit prompt mode applies to this input's products of NVFP4 and MXFP4 experts allowed it.
    pub(super) fp4: bool,
    pub(super) fp4_packed: Vec<crate::kernels::gpu::PackedFp4>,
    pub(super) q8_0: Option<kernels::gpu::Packed>,
    pub(super) q8k: Option<kernels::gpu::Packed>,
    /// Q4_1's and Q5_1's packing.
    pub(super) q8_1: Option<kernels::gpu::Packed>,
    /// The input rewritten for the fast mode's exact products ([`GpuWeights::fast_rewrite`]), each made once.
    pub(super) rewritten: Vec<(Rewrite, crate::kernels::gpu::pool::PooledBuffer)>,
}

impl<'a> MoeInput<'a> {
    pub(super) fn new(x: &'a crate::kernels::gpu::GpuBuffer, rows: usize, cols: usize, fast: bool, fp4: bool) -> Self {
        MoeInput {
            x,
            of: None,
            laid: None,
            rows,
            cols,
            fast,
            fp4,
            fp4_packed: Vec::new(),
            q8_0: None,
            q8k: None,
            q8_1: None,
            rewritten: Vec::new(),
        }
    }

    /// The input whose row r is row `idx[r]` of the `n` rows of `x`: a token's values are packed once, and the packed
    /// row copied for each of its experts, the bytes of packing each copy. (Copying first took 8 times the packing and 4
    /// times the memory for Qwen3-30B-A3B's 8 experts a token.)
    pub(super) fn gathered(
        x: &'a crate::kernels::gpu::GpuBuffer,
        n: usize,
        idx: &'a crate::kernels::gpu::GpuBuffer,
        rows: usize,
        cols: usize,
        fast: bool,
        fp4: bool,
    ) -> Self {
        MoeInput { of: Some((n, idx)), ..MoeInput::new(x, rows, cols, fast, fp4) }
    }

    /// Lays the input out row by row, if it is not and has to be.
    fn lay(&mut self, gpu: &Gpu) -> Result<()> {
        if let (Some((n, idx)), None) = (self.of, &self.laid) {
            let mut laid = gpu.scratch(self.rows * self.cols)?;
            gpu.gather_rows(self.x, laid.buffer_mut(), idx, 0, self.rows, self.cols, n)?;
            self.laid = Some(laid);
        }
        Ok(())
    }

    fn pack(&mut self, gpu: &Gpu, packing: kernels::gpu::Packing) -> Result<kernels::gpu::Packed> {
        #[cfg(feature = "cuda")]
        if let (Some((n, idx)), None) = (self.of, &self.laid) {
            let once = gpu.pack(self.x, 0, n, self.cols, packing)?;
            return Ok(gpu.gather_packed(&once, idx, 0, self.rows)?);
        }
        self.lay(gpu)?;
        let x = self.laid.as_ref().map_or(self.x, |l| l.buffer());
        Ok(gpu.pack(x, 0, self.rows, self.cols, packing)?)
    }

    fn pack_fp4(&mut self, gpu: &Gpu, dtype: tensmath::DTypeId) -> Result<crate::kernels::gpu::PackedFp4> {
        #[cfg(feature = "cuda")]
        if let (Some((n, idx)), None) = (self.of, &self.laid) {
            let once = gpu.pack_fp4(self.x, 0, n, self.cols, dtype)?;
            return Ok(gpu.gather_packed_fp4(&once, idx, 0, self.rows)?);
        }
        self.lay(gpu)?;
        let x = self.laid.as_ref().map_or(self.x, |l| l.buffer());
        Ok(gpu.pack_fp4(x, 0, self.rows, self.cols, dtype)?)
    }

    /// The products of `w`'s experts with this input, run by run: [`Gpu::products_moe_fp4`] in the 4-bit prompt
    /// mode for weights it covers that allow it (`a4`, the tensor's `prec_a4`), [`Gpu::products_moe_fast`] on the
    /// packed input in the fast mode where `w` is packed, [`Gpu::products_moe_exact`] otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn product(
        &mut self,
        gpu: &Gpu,
        w: &kernels::gpu::GpuWeights,
        a4: bool,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        runs: &[(usize, usize, usize)],
        table: &crate::kernels::gpu::GpuBuffer,
        runs_at: usize,
        dst: &mut crate::kernels::gpu::GpuBuffer,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let ld = rows;
        if self.fp4 && a4 && gpu.fp4_covers(w) {
            let dtype = w.dtype();
            if !self.fp4_packed.iter().any(|p| p.dtype() == dtype) {
                let packed = self.pack_fp4(gpu, dtype)?;
                self.fp4_packed.push(packed);
            }
            let packed = self.fp4_packed.iter().find(|p| p.dtype() == dtype).expect("packed above");
            return Ok(gpu.products_moe_fp4(
                w,
                n_expert,
                expert_rows,
                row_offset,
                rows,
                runs,
                table,
                runs_at,
                packed,
                dst,
                ld,
                scales,
                affine,
            )?);
        }
        if self.fast
            && let Some(packing) = w.fast_packing()
        {
            let made = match packing {
                kernels::gpu::Packing::Q8_0 => self.q8_0.is_some(),
                kernels::gpu::Packing::Q8K => self.q8k.is_some(),
                kernels::gpu::Packing::Q8_1 => self.q8_1.is_some(),
            };
            let new = if made { None } else { Some(self.pack(gpu, packing)?) };
            let slot = match packing {
                kernels::gpu::Packing::Q8_0 => &mut self.q8_0,
                kernels::gpu::Packing::Q8K => &mut self.q8k,
                kernels::gpu::Packing::Q8_1 => &mut self.q8_1,
            };
            if new.is_some() {
                *slot = new;
            }
            let packed = slot.as_ref().expect("packed above");
            return Ok(gpu.products_moe_fast(
                w,
                n_expert,
                expert_rows,
                row_offset,
                rows,
                runs,
                table,
                runs_at,
                packed,
                dst,
                ld,
                scales,
                affine,
            )?);
        }
        self.lay(gpu)?;
        let x = self.laid.as_ref().map_or(self.x, |l| l.buffer());
        if self.fast
            && let Some(rewrite) = w.fast_rewrite()
        {
            // As llama.cpp's CPU backend does: BF16 weights' activations rounded to bfloat16 first; those of
            // formats packed without integer kernels packed and dequantised.
            if !self.rewritten.iter().any(|(r, _)| *r == rewrite) {
                let made = gpu.rewrite(x, 0, self.rows, self.cols, rewrite)?;
                self.rewritten.push((rewrite, made));
            }
            let rounded = self.rewritten.iter().find(|(r, _)| *r == rewrite).expect("made above").1.buffer();
            return Ok(gpu.products_moe_exact(
                w,
                n_expert,
                expert_rows,
                row_offset,
                rows,
                runs,
                table,
                runs_at,
                rounded,
                dst,
                ld,
                scales,
                affine,
            )?);
        }
        Ok(gpu.products_moe_exact(
            w,
            n_expert,
            expert_rows,
            row_offset,
            rows,
            runs,
            table,
            runs_at,
            x,
            dst,
            ld,
            scales,
            affine,
        )?)
    }
}

/// [`product_into`] for weights the CPU computes: the activations are copied to the host, the products
/// come back, and the same `finish` lays them out.
#[allow(clippy::too_many_arguments)]
pub(super) fn product_on_cpu_into(
    gpu: &Gpu,
    input: &FastInput,
    w: &kernels::Matrix,
    first: usize,
    rows: usize,
    dst: &mut crate::kernels::gpu::GpuBuffer,
    dst_at: usize,
    stride: usize,
    bias: Option<&GpuVec>,
    affine: bool,
    scale: f32,
) -> Result<()> {
    let (n, cols) = (input.n, input.cols);
    let mut x = vec![0.0f32; n * cols];
    gpu.download_f32(input.x, input.at, &mut x)?;
    let products = w.products_on_cpu(&x, n, first, rows)?;
    let mut by = gpu.scratch(rows * n)?;
    gpu.upload_f32(&products, by.buffer_mut(), 0)?;
    Ok(gpu.finish_rows(by.buffer(), 0, dst, dst_at, bias, first, n, rows, stride, affine, scale)?)
}
