//! # The vision tower of Gemma 4 (`gemma4v`)
//!
//! Turns a picture into the embeddings Gemma 4's language model reads, one for every 48 x 48 pixels:
//!
//! ```text
//!   Image --preprocess--> pixels [3, H', W'] in [0, 1]   scaled to about `max_soft_tokens` embeddings,
//!                                                        H', W' multiples of 48
//!         --patches-----> [n, 768]                        16 x 16 pixels each, row by row; 2 v - 1, one kernel
//!         + positions     two learned tables, one read by the patch's column, one by its row
//!         --16 blocks---> x += norm(attention(norm(x)))   Q and K normed per head, V normed without weights,
//!                                                         rotary positions: half a head by column, half by row
//!                         x += norm(ffn(norm(x)))         gelu(gate) * up, then down
//!         --pool--------> [n / 9, 768]                    the mean of 3 x 3 patches, times sqrt(768)
//!         --embed-------> [n / 9, n_out]                  a norm without weights, one linear
//! ```
//!
//! Every linear of the tower may clamp what it reads and what it gives to bounds stored beside its weight.
//!
//! As with Qwen3.5's tower ([`super::qwen3vl`]) this is the graph as transformers computes it, with tenslib's
//! defined sums; the projector-file size rule is the choice
//! [`SizeRule::LlamaCpp`]. The file's audio encoder is not read.

// UPSTREAM transformers v5.22.2 src/transformers/models/gemma4/image_processing_gemma4.py
// get_aspect_ratio_preserving_size, Gemma4ImageProcessor
// UPSTREAM transformers v5.22.2 src/transformers/models/gemma4/modeling_gemma4.py Gemma4ClippableLinear,
// Gemma4VisionModel, Gemma4VisionPooler, Gemma4MultimodalEmbedder

use crate::canonical::{CanonicalFile, Metadata};
use crate::error::{Error, Result};
#[cfg(gpu)]
use crate::kernels::gpu::steps::*;
use crate::kernels::{self, Matrix, dot, pool};

use super::image::Image;
use super::resize::resize_bicubic_aa;
use super::{Embeddings, Pixels, SizeRule};

/// How many embeddings a picture gets, about: transformers' `max_soft_tokens`, 280 unless a caller asks for
/// another of 70, 140, 280, 560 and 1120.
pub const DEFAULT_SOFT_TOKENS: usize = 280;

/// The size an image of `height` x `width` is resized to: the largest with the same proportions whose sides are
/// multiples of `pool * patch` pixels and whose patches are at most `max_soft_tokens * pool * pool`.
///
/// This is transformers' rule: the picture is always scaled, up or down, so that it gives close to
/// `max_soft_tokens` embeddings.
///
/// # Errors
///
/// A message for an image so small or so narrow that both sides would be nothing.
// UPSTREAM transformers v5.22.2 src/transformers/models/gemma4/image_processing_gemma4.py
// get_aspect_ratio_preserving_size
pub fn target_size(
    height: usize,
    width: usize,
    patch: usize,
    pool: usize,
    max_soft_tokens: usize,
) -> std::result::Result<(usize, usize), String> {
    let max_patches = max_soft_tokens * pool * pool;
    let side = pool * patch;
    let (h, w) = (height as f64, width as f64);
    let factor = ((max_patches * patch * patch) as f64 / (h * w)).sqrt();
    let th = (factor * h / side as f64).floor() as usize * side;
    let tw = (factor * w / side as f64).floor() as usize * side;
    let max_side = (max_patches / (pool * pool)) * side;
    match (th, tw) {
        (0, 0) => Err("the image is too small for the model".to_string()),
        (0, _) => Ok((side, ((w / h).floor() as usize * side).min(max_side))),
        (_, 0) => Ok((((h / w).floor() as usize * side).min(max_side), side)),
        _ => Ok((th, tw)),
    }
}

/// A linear that may clamp its input and its output (transformers' `Gemma4ClippableLinear`).
#[derive(Debug)]
struct Clamped {
    weight: Matrix,
    input: Option<(f32, f32)>,
    output: Option<(f32, f32)>,
}

impl Clamped {
    /// `clamp_linear(W, name, x)` for `n` rows of `x`.
    fn apply(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let clamped;
        let x = match self.input {
            Some((low, high)) => {
                clamped = x.iter().map(|v| v.clamp(low, high)).collect::<Vec<f32>>();
                &clamped
            }
            None => x,
        };
        let mut y = kernels::linear(x, n, &self.weight, None, None)?;
        if let Some((low, high)) = self.output {
            y.iter_mut().for_each(|v| *v = v.clamp(low, high));
        }
        Ok(y)
    }
}

/// One block's weights.
#[derive(Debug)]
struct Block {
    norm1: Vec<f32>,
    q: Clamped,
    k: Clamped,
    v: Clamped,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out: Clamped,
    attn_post_norm: Vec<f32>,
    norm2: Vec<f32>,
    gate: Clamped,
    up: Clamped,
    down: Clamped,
    ffn_post_norm: Vec<f32>,
}

/// The tower and its embedder, read from a projector file.
#[derive(Debug)]
pub struct Tower {
    /// The GPU the blocks run on for a picture of enough patches ([`Tower::set_gpu`]).
    #[cfg(gpu)]
    gpu: Option<std::sync::Arc<crate::kernels::gpu::Gpu>>,
    /// Whether the GPU takes the fast mode ([`super::Projector::set_precision`]).
    #[cfg(gpu)]
    fast: bool,
    patch_size: usize,
    pool: usize,
    width: usize,
    heads: usize,
    eps: f32,
    out_width: usize,
    /// The patch kernel, `[width, 3 * patch * patch]`.
    patch: Vec<f32>,
    /// The two position tables, by column and by row, each `table` rows of `width`.
    positions: [Vec<f32>; 2],
    table: usize,
    blocks: Vec<Block>,
    /// Whose size rule; for the publisher's, how many embeddings a picture gets, about.
    sizing: (SizeRule, usize),
    /// `v.std_bias` and `v.std_scale`, in files whose model standardizes the pooled values.
    standardize: Option<(Vec<f32>, Vec<f32>)>,
    projection: Clamped,
}

impl Tower {
    /// Reads the tower from a projector file whose `clip.vision.projector_type` is `gemma4v`.
    ///
    /// Each linear that clamps has four 1-value F32 tensors beside its `.weight`: `.input_min`, `.input_max`,
    /// `.output_min` and `.output_max`; a bound the file lacks is no bound.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a missing key or tensor, or a tensor of another shape than the keys give.
    pub fn read(file: &CanonicalFile) -> Result<Self> {
        let path = &file.provenance.source_path;
        let bad = |detail: String| Error::Unsupported { path: path.clone(), detail };
        let meta: &Metadata = &file.metadata;
        let number = |key: &str| {
            (meta.get(key).and_then(|v| v.as_u64()).map(|v| v as usize))
                .ok_or_else(|| bad(format!("the projector file has no {key}")))
        };
        let (patch_size, width) = (number("clip.vision.patch_size")?, number("clip.vision.embedding_length")?);
        let (layers, heads) = (number("clip.vision.block_count")?, number("clip.vision.attention.head_count")?);
        let (inner, out_width) = (number("clip.vision.feed_forward_length")?, number("clip.vision.projection_dim")?);
        // The pooling is 3 x 3 when the file does not say: the converter writes no scale factor, and llama.cpp
        // takes 3.
        // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams (GEMMA4V)
        let pool = number("clip.vision.projector.scale_factor").unwrap_or(3);
        let eps = (meta.get("clip.vision.attention.layer_norm_epsilon").and_then(|v| v.as_f64()))
            .ok_or_else(|| bad("the projector file has no clip.vision.attention.layer_norm_epsilon".into()))?
            as f32;
        // Sizes no tower has (real ones: patches of 16, a pool of 3, widths near 1,152) are refused, so that the
        // products of them stay small.
        if patch_size > 1024 || pool > 64 || width > 1 << 16 {
            return Err(bad(format!("a vision tower of patches {patch_size}, pool {pool} and width {width}")));
        }
        if heads == 0
            || !width.is_multiple_of(heads)
            || !(width / heads).is_multiple_of(4)
            || pool == 0
            || patch_size == 0
        {
            return Err(bad(format!("a vision tower of width {width} with {heads} heads cannot be run")));
        }
        let d = width / heads;

        let values = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let tensor = file.require_tensor(name)?;
            if tensor.shape.iter().map(|&d| d as usize).ne(shape.iter().copied()) {
                return Err(bad(format!("{name} has the shape {:?}, not {shape:?}", tensor.shape)));
            }
            Matrix::new(tensor.clone()).to_vec()
        };
        // A bound of a clippable linear: one number, where the file has it.
        let bound = |name: &str| -> Result<Option<f32>> {
            match file.tensor(name) {
                Some(tensor) => Ok(Matrix::new(tensor.clone()).to_vec()?.first().copied()),
                None => Ok(None),
            }
        };
        let range = |name: &str, side: &str| -> Result<Option<(f32, f32)>> {
            let (low, high) = (bound(&format!("{name}.{side}_min"))?, bound(&format!("{name}.{side}_max"))?);
            Ok((low.is_some() || high.is_some())
                .then(|| (low.unwrap_or(f32::NEG_INFINITY), high.unwrap_or(f32::INFINITY))))
        };
        let linear = |name: &str, rows: usize, cols: usize| -> Result<Clamped> {
            let tensor = file.require_tensor(&format!("{name}.weight"))?;
            if tensor.shape != [rows as u64, cols as u64] {
                return Err(bad(format!("{name}.weight has the shape {:?}, not [{rows}, {cols}]", tensor.shape)));
            }
            Ok(Clamped {
                weight: Matrix::new(tensor.clone()),
                input: range(name, "input")?,
                output: range(name, "output")?,
            })
        };

        let patch = values("v.patch_embd.weight", &[width, 3, patch_size, patch_size])?;
        let table = file.require_tensor("v.position_embd.weight")?.shape.get(1).copied().unwrap_or(0) as usize;
        let mut both = values("v.position_embd.weight", &[2, table, width])?;
        let by_row = both.split_off(table * width);
        let blocks = (0..layers)
            .map(|layer| {
                let at = |part: &str| format!("v.blk.{layer}.{part}");
                Ok(Block {
                    norm1: values(&at("ln1.weight"), &[width])?,
                    q: linear(&at("attn_q"), width, width)?,
                    k: linear(&at("attn_k"), width, width)?,
                    v: linear(&at("attn_v"), width, width)?,
                    q_norm: values(&at("attn_q_norm.weight"), &[d])?,
                    k_norm: values(&at("attn_k_norm.weight"), &[d])?,
                    out: linear(&at("attn_out"), width, width)?,
                    attn_post_norm: values(&at("attn_post_norm.weight"), &[width])?,
                    norm2: values(&at("ln2.weight"), &[width])?,
                    gate: linear(&at("ffn_gate"), inner, width)?,
                    up: linear(&at("ffn_up"), inner, width)?,
                    down: linear(&at("ffn_down"), width, inner)?,
                    ffn_post_norm: values(&at("ffn_post_norm.weight"), &[width])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let standardize = match file.tensor("v.std_bias") {
            Some(_) => Some((values("v.std_bias", &[width])?, values("v.std_scale", &[width])?)),
            None => None,
        };
        Ok(Self {
            #[cfg(gpu)]
            gpu: None,
            #[cfg(gpu)]
            fast: false,
            sizing: (SizeRule::LlamaCpp, DEFAULT_SOFT_TOKENS),
            patch_size,
            pool,
            width,
            heads,
            eps,
            out_width,
            patch,
            positions: [both, by_row],
            table,
            blocks,
            standardize,
            projection: linear("mm.input_projection", out_width, width)?,
        })
    }

    /// The width of the embeddings: the language model's.
    pub fn out_width(&self) -> usize {
        self.out_width
    }

    /// Has the blocks run on `gpu` for pictures of at least [`super::GPU_FROM_PATCHES`] patches (`None`: on the CPU).
    #[cfg(gpu)]
    pub fn set_gpu(&mut self, gpu: Option<std::sync::Arc<crate::kernels::gpu::Gpu>>) {
        self.gpu = gpu;
    }

    /// Whether that GPU computes in the fast mode, where it has one for a tower.
    #[cfg(gpu)]
    pub(super) fn set_fast(&mut self, fast: bool) {
        self.fast = fast;
    }

    /// The blocks on the GPU: `x` ([n, width], after the patch embedding and the positions) goes through every block
    /// and comes back in place; the steps are those of the CPU's loop in embed, in the same order, each giving its
    /// bits (`kernels/cuda/graph/vision.rs`).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] where the GPU has no room, [`Error::Unsupported`] for weights it has no kernel for.
    #[cfg(gpu)]
    fn blocks_on_gpu(
        &self,
        gpu: &std::sync::Arc<crate::kernels::gpu::Gpu>,
        x: &mut [f32],
        n: usize,
        turns: &[(f32, f32)],
    ) -> Result<()> {
        let (width, heads) = (self.width, self.heads);
        let d = width / heads;
        let inner = self.blocks.first().map_or(0, |layer| layer.gate.weight.rows());
        let mut run = super::gpu::Run::new(gpu, self.fast);
        let mut state = run.buffer(n * width)?;
        gpu.upload_f32(x, state.buffer_mut(), 0)?;
        let mut h = run.buffer(n * width)?;
        let (mut q, mut k, mut v) = (run.buffer(n * width)?, run.buffer(n * width)?, run.buffer(n * width)?);
        let mut heads_of = run.heads(n, heads, d)?;
        let (mut attended, mut o) = (run.buffer(n * width)?, run.buffer(n * width)?);
        let mut spare = run.buffer(n * width.max(inner))?;
        let turns: Vec<f32> = turns.iter().flat_map(|&(cos, sin)| [cos, sin]).collect();
        let mut turns_gpu = run.buffer(turns.len())?;
        gpu.upload_f32(&turns, turns_gpu.buffer_mut(), 0)?;
        let ones = vec![1.0f32; width.max(d)];
        // A linear that may clamp what it reads and what it gives (Clamped::apply).
        let clamped = |run: &mut super::gpu::Run,
                       c: &Clamped,
                       x: &crate::kernels::gpu::GpuBuffer,
                       spare: &mut crate::kernels::gpu::pool::PooledBuffer,
                       dst: &mut crate::kernels::gpu::GpuBuffer|
         -> Result<()> {
            let (rows, cols) = (c.weight.rows(), c.weight.cols());
            match c.input {
                Some((low, high)) => {
                    gpu.vision_clamp(x, spare.buffer_mut(), n * cols, low, high)?;
                    run.linear(&c.weight, None, spare.buffer(), n, dst)?;
                }
                None => run.linear(&c.weight, None, x, n, dst)?,
            }
            if let Some((low, high)) = c.output {
                gpu.vision_clamp_in_place(dst, n * rows, low, high)?;
            }
            Ok(())
        };
        for layer in &self.blocks {
            let w1 = run.upload(&layer.norm1)?;
            gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), run.held(w1), n, width, self.eps)?;
            clamped(&mut run, &layer.q, h.buffer(), &mut spare, q.buffer_mut())?;
            clamped(&mut run, &layer.k, h.buffer(), &mut spare, k.buffer_mut())?;
            clamped(&mut run, &layer.v, h.buffer(), &mut spare, v.buffer_mut())?;
            // Each head's Q and K normed with the head's weights, V without weights.
            let (wq, wk, wv) = (run.upload(&layer.q_norm)?, run.upload(&layer.k_norm)?, run.upload(&ones[..d])?);
            gpu.vision_rms_norm(q.buffer_mut(), run.held(wq), n * heads, d, self.eps)?;
            gpu.vision_rms_norm(k.buffer_mut(), run.held(wk), n * heads, d, self.eps)?;
            gpu.vision_rms_norm(v.buffer_mut(), run.held(wv), n * heads, d, self.eps)?;
            // Rotary positions in two parts of half a head: the first by the patch's column, the second by its row.
            let turned = Some((turns_gpu.buffer(), d / 2));
            run.lay_out(&mut heads_of, super::gpu::Of::Queries, (q.buffer(), width, 0), turned, n)?;
            run.lay_out(&mut heads_of, super::gpu::Of::Keys, (k.buffer(), width, 0), turned, n)?;
            run.lay_out(&mut heads_of, super::gpu::Of::Values, (v.buffer(), width, 0), None, n)?;
            run.attend(&heads_of, n, 1.0, attended.buffer_mut())?;
            clamped(&mut run, &layer.out, attended.buffer(), &mut spare, o.buffer_mut())?;
            let wp = run.upload(&layer.attn_post_norm)?;
            gpu.vision_rms_norm(o.buffer_mut(), run.held(wp), n, width, self.eps)?;
            gpu.vision_add(state.buffer_mut(), o.buffer(), n * width)?;
            let w2 = run.upload(&layer.norm2)?;
            gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), run.held(w2), n, width, self.eps)?;
            let (mut gate, mut up) = (run.buffer(n * inner)?, run.buffer(n * inner)?);
            clamped(&mut run, &layer.gate, h.buffer(), &mut spare, gate.buffer_mut())?;
            clamped(&mut run, &layer.up, h.buffer(), &mut spare, up.buffer_mut())?;
            gpu.vision_geglu(gate.buffer_mut(), up.buffer(), n * inner)?;
            clamped(&mut run, &layer.down, gate.buffer(), &mut spare, o.buffer_mut())?;
            let wf = run.upload(&layer.ffn_post_norm)?;
            gpu.vision_rms_norm(o.buffer_mut(), run.held(wf), n, width, self.eps)?;
            gpu.vision_add(state.buffer_mut(), o.buffer(), n * width)?;
            run.end_block()?;
        }
        x.copy_from_slice(&run.download(state.buffer(), n * width)?);
        Ok(())
    }

    /// Sizes pictures by `rule` from here on; the publisher's with about `max_soft_tokens` embeddings a picture
    /// ([`DEFAULT_SOFT_TOKENS`] for `None`).
    pub fn set_size_rule(&mut self, rule: SizeRule, max_soft_tokens: Option<usize>) {
        self.sizing = (rule, max_soft_tokens.unwrap_or(DEFAULT_SOFT_TOKENS));
    }

    /// Whose size rule pictures are resized by.
    pub fn size_rule(&self) -> SizeRule {
        self.sizing.0
    }

    /// The size a picture of `height` x `width` pixels is resized to, by the tower's size rule.
    ///
    /// transformers' rule ([`target_size`]) always scales the picture to about `max_soft_tokens` embeddings.
    /// The projector-file rule rounds each side to the nearest multiple of 48 and scales only when the picture would
    /// give fewer than 70 or more than 280 embeddings, so a picture keeps about its own resolution.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-image.cpp mtmd_image_preprocessor_dyn_size::get_target_size
    // UPSTREAM llama.cpp a9d9b7e28652 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams: set_limit_image_tokens,
    // set_default_max_tokens
    fn size(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let block = self.pool * self.patch_size;
        match self.sizing {
            (SizeRule::Publisher, tokens) => target_size(height, width, self.patch_size, self.pool, tokens)
                .map_err(|detail| Error::Unsupported { path: Default::default(), detail }),
            (SizeRule::LlamaCpp, _) => {
                let area = block * block;
                // 70 to 280 embeddings by default (from llama.cpp a9d9b7e28652, the processor's max_soft_tokens; 1120
                // before).
                Ok(super::llama_size(height, width, block, 70 * area, 280 * area, false))
            }
        }
    }

    /// The grid of embeddings a picture of `height` x `width` pixels gets (rows, then embeddings in a row),
    /// without computing them.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a picture too small or too narrow ([`target_size`]).
    pub fn grid(&self, height: usize, width: usize) -> Result<(usize, usize)> {
        let block = self.pool * self.patch_size;
        let (height, width) = self.size(height, width)?;
        Ok((height / block, width / block))
    }

    /// The picture as the tower reads it: resized by the tower's size rule, each value `v / 255`.
    ///
    /// As transformers does: the 8-bit picture is resized with torchvision's antialiased bicubic filter, then
    /// divided by 255 with no further normalisation (mean 0, std 1); the tower maps the values to [-1, 1] (2x - 1).
    // UPSTREAM transformers v5.22.2 src/transformers/models/gemma4/image_processing_gemma4.py Gemma4ImageProcessor
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a picture too small or too narrow ([`target_size`]).
    pub fn preprocess(&self, image: &Image) -> Result<Pixels> {
        let (height, width) = self.size(image.height, image.width)?;
        let resized;
        let rgb = if (height, width) == (image.height, image.width) {
            &image.rgb
        } else {
            resized = resize_bicubic_aa(&image.rgb, image.height, image.width, 3, height, width);
            &resized
        };
        let mut values = vec![0.0f32; 3 * height * width];
        for (c, plane) in values.chunks_exact_mut(height * width).enumerate() {
            for (value, pixel) in plane.iter_mut().zip(rgb.as_chunks::<3>().0) {
                *value = f32::from(pixel[c]) / 255.0;
            }
        }
        Ok(Pixels { height, width, values })
    }

    /// The embeddings of preprocessed pixels: the tower's blocks, the pooling and the projection into the
    /// language model's width.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for pixels whose sides are not multiples of the pooled patch (48 pixels) or whose
    /// grid is beyond the position tables; a weight's own error if it cannot be read.
    pub fn embed(&self, pixels: &Pixels) -> Result<Embeddings> {
        let (ps, pooled, width, heads) = (self.patch_size, self.pool, self.width, self.heads);
        let block = ps * pooled;
        let unsupported = |detail: String| Error::Unsupported { path: Default::default(), detail };
        let whole = pixels.height.is_multiple_of(block) && pixels.width.is_multiple_of(block);
        if !whole || pixels.height == 0 || pixels.width == 0 {
            return Err(unsupported(format!(
                "an image of {} x {} pixels is not whole patches",
                pixels.width, pixels.height
            )));
        }
        let (gh, gw) = (pixels.height / ps, pixels.width / ps);
        if gh > self.table || gw > self.table {
            return Err(unsupported(format!("an image of {gw} x {gh} patches is beyond the tower's positions")));
        }
        let n = gh * gw;

        // The patches row by row, each [3, ps, ps] as one row, mapped to [-1, 1], through the kernel; then the
        // column's and the row's learned position.
        let patch_len = 3 * ps * ps;
        let mut patches = vec![0.0f32; n * patch_len];
        for (p, patch) in patches.chunks_exact_mut(patch_len).enumerate() {
            let (y, x) = (p / gw, p % gw);
            for c in 0..3 {
                for i in 0..ps {
                    let from = c * pixels.height * pixels.width + (y * ps + i) * pixels.width + x * ps;
                    for (to, value) in patch[(c * ps + i) * ps..][..ps].iter_mut().zip(&pixels.values[from..from + ps])
                    {
                        *to = value * 2.0 - 1.0;
                    }
                }
            }
        }
        let mut x = vec![0.0f32; n * width];
        pool::global().for_each_chunk_mut(&mut x, width, |p, row| {
            let patch = &patches[p * patch_len..(p + 1) * patch_len];
            let (by_col, by_row) = (&self.positions[0][(p % gw) * width..], &self.positions[1][(p / gw) * width..]);
            for (o, value) in row.iter_mut().enumerate() {
                *value = dot::dot(patch, &self.patch[o * patch_len..(o + 1) * patch_len]) + by_col[o] + by_row[o];
            }
        });
        drop(patches);

        // Rotary positions: in each half of a head, pair i is (i, i + half/2) with the angle pos * 100^(-2i/half).
        let d = width / heads;
        let half = d / 2;
        let quarter = half / 2;
        let turn = |place: usize, i: usize| {
            // The power, the cos and the sin are tensmath's own (`math`), the same bits on every machine, which the
            // platform's are not.
            let frequency = crate::kernels::math::pow64(100.0, -(i as f64) * 2.0 / half as f64) as f32;
            let angle = (place as f64 * f64::from(frequency)) as f32;
            let (sin, cos) = crate::kernels::math::sin_cos(angle);
            (cos, sin)
        };
        // For each patch: the turns of the first half (by its column), then of the second (by its row).
        let mut turns = vec![(0.0f32, 0.0f32); n * half];
        for (p, turns) in turns.chunks_exact_mut(half).enumerate() {
            for i in 0..quarter {
                turns[i] = turn(p % gw, i);
                turns[quarter + i] = turn(p / gw, i);
            }
        }
        let turned = |from: &[f32], to: &mut [f32], p: usize| {
            let turns = &turns[p * half..(p + 1) * half];
            for (part, turns) in turns.chunks_exact(quarter).enumerate() {
                let (from, to) = (&from[part * half..][..half], &mut to[part * half..][..half]);
                for (i, &(cos, sin)) in turns.iter().enumerate() {
                    let (u, v) = (from[i], from[quarter + i]);
                    to[i] = u * cos - v * sin;
                    to[quarter + i] = u * sin + v * cos;
                }
            }
        };
        let as_is = |from: &[f32], to: &mut [f32], _: usize| to.copy_from_slice(from);
        let ones = vec![1.0f32; width.max(d)];

        // The blocks: on the GPU for a picture of many patches, where there is one and it has the room; the same
        // bits on either.
        #[cfg(gpu)]
        let on_gpu = match &self.gpu {
            Some(gpu) if n >= super::GPU_FROM_PATCHES => match self.blocks_on_gpu(gpu, &mut x, n, &turns) {
                Ok(()) => true,
                Err(e) => {
                    log::info!("the vision tower runs on the CPU ({e})");
                    false
                }
            },
            _ => false,
        };
        #[cfg(not(gpu))]
        let on_gpu = false;
        for layer in self.blocks.iter().filter(|_| !on_gpu) {
            let mut h = x.clone();
            kernels::rms_norm(&mut h, width, self.eps, &layer.norm1);
            let (mut q, mut k, mut v) = (layer.q.apply(&h, n)?, layer.k.apply(&h, n)?, layer.v.apply(&h, n)?);
            // Each head's Q and K normed with the head's weights, V without weights.
            kernels::rms_norm(&mut q, d, self.eps, &layer.q_norm);
            kernels::rms_norm(&mut k, d, self.eps, &layer.k_norm);
            kernels::rms_norm(&mut v, d, self.eps, &ones[..d]);
            let q = super::by_head(|p| &q[p * width..(p + 1) * width], n, heads, d, turned);
            let k = super::by_head(|p| &k[p * width..(p + 1) * width], n, heads, d, turned);
            let v = super::by_head(|p| &v[p * width..(p + 1) * width], n, heads, d, as_is);
            let attended = super::attend(&q, &k, &v, n, heads, d, 1.0);
            let mut o = layer.out.apply(&attended, n)?;
            kernels::rms_norm(&mut o, width, self.eps, &layer.attn_post_norm);
            for (value, o) in x.iter_mut().zip(&o) {
                *value += o;
            }
            let mut h = x.clone();
            kernels::rms_norm(&mut h, width, self.eps, &layer.norm2);
            let (mut gate, up) = (layer.gate.apply(&h, n)?, layer.up.apply(&h, n)?);
            kernels::geglu(&mut gate, &up);
            let mut h = layer.down.apply(&gate, n)?;
            kernels::rms_norm(&mut h, width, self.eps, &layer.ffn_post_norm);
            for (value, h) in x.iter_mut().zip(&h) {
                *value += h;
            }
        }

        // The pooler: the mean of each pool x pool patches, times sqrt(width); then the embedder.
        let (rows, cols) = (gh / pooled, gw / pooled);
        let scale = (width as f32).sqrt();
        let mut g = vec![0.0f32; rows * cols * width];
        for (cell, mean) in g.chunks_exact_mut(width).enumerate() {
            let (cy, cx) = (cell / cols, cell % cols);
            for dy in 0..pooled {
                for dx in 0..pooled {
                    let patch = &x[((cy * pooled + dy) * gw + cx * pooled + dx) * width..][..width];
                    for (sum, value) in mean.iter_mut().zip(patch) {
                        *sum += value;
                    }
                }
            }
            for value in mean.iter_mut() {
                *value = *value / (pooled * pooled) as f32 * scale;
            }
        }
        if let Some((bias, by)) = &self.standardize {
            for row in g.chunks_exact_mut(width) {
                for ((value, bias), by) in row.iter_mut().zip(bias).zip(by) {
                    *value = (*value - bias) * by;
                }
            }
        }
        kernels::rms_norm(&mut g, width, self.eps, &ones[..width]);
        let values = self.projection.apply(&g, rows * cols)?;
        Ok(Embeddings { rows, cols, width: self.out_width, values })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes as transformers computes them: 500 x 333 becomes 960 x 624 (260 embeddings), 672 x 480
    /// becomes 912 x 672 (266) with the default and stays 672 x 480 with 140 soft tokens; a strip keeps one side
    /// of 48 pixels.
    #[test]
    fn sizes_are_transformers() {
        assert_eq!(target_size(333, 500, 16, 3, 280), Ok((624, 960)));
        assert_eq!(target_size(480, 672, 16, 3, 280), Ok((672, 912)));
        assert_eq!(target_size(480, 672, 16, 3, 140), Ok((480, 672)));
        assert_eq!(target_size(10, 4000, 16, 3, 280), Ok((48, 13440)));
        assert_eq!(target_size(4000, 10, 16, 3, 280), Ok((13440, 48)));
        // llama.cpp's rule: 500 x 333 becomes 480 x 336 (70 embeddings), 672 x 480 stays 672 x 480 (140).
        let llama = |h, w| crate::vision::llama_size(h, w, 48, 70 * 2304, 1120 * 2304, false);
        assert_eq!((llama(333, 500), llama(480, 672), llama(672, 912)), ((336, 480), (480, 672), (672, 912)));
    }
}
