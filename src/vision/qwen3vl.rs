//! # The vision tower of Qwen3-VL and Qwen3.5 (`qwen3vl_merger`)
//!
//! Turns a picture into the embeddings Qwen3.5's language model reads, one for every 32 x 32 pixels:
//!
//! ```text
//!   Image --preprocess--> pixels [3, H', W']        H', W' multiples of 32 (smart_resize), (v/255 - mean)/std
//!         --patches-----> [n, 768]                  16 x 16 pixels each, in merge order; two kernels, as the
//!                                                   picture is both frames of a "temporal patch" of 2
//!         + positions     a learned table, read bilinearly at each patch's place in the grid
//!         --12 blocks---> x += attention(norm(x))   every patch sees every patch; 2-D rotary positions
//!                         x += ffn(norm(x))         GELU (tanh form)
//!         --merger------> [n / 4, n_out]            norm, the 4 patches of a 2 x 2 block side by side,
//!                                                   linear, GELU (exact), linear
//! ```
//!
//! "Merge order" is the order the patches keep through the tower: the 2 x 2 blocks row by row, and inside a
//! block its four patches row by row. So the four patches of a block are neighbours, and the embeddings come out
//! in the order of the merged grid, row after row, which is the order the language model reads them in.
//!
//! This is the graph as transformers computes it, in 32-bit floats, with tenslib's own defined order for sums
//! (`kernels::dot`): the exact mode. The patch convolution is not rounded to F16, GELU is computed rather than
//! read from a table, and pictures are resized by [`super::resize`]; the projector-file size limits are the choice
//! [`SizeRule::LlamaCpp`]. Videos are not handled.
//!
//! Qwen3-VL's projector adds DeepStack: after some blocks (8, 16 and 24 of 27 for Qwen3-VL-8B) the state is merged
//! 2 x 2 as the merger merges it, and normed and projected by that block's own two linears; each output row is the
//! merger's embedding followed by those vectors.

// UPSTREAM transformers v5.22.2 src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py smart_resize
// UPSTREAM transformers v5.22.2 src/transformers/models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionModel,
// Qwen3VLVisionPatchMerger
// UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/models/qwen3vl.cpp mtmd_graph_qwen3vl::build

use crate::canonical::CanonicalFile;
use crate::error::{Error, Result};
#[cfg(gpu)]
use crate::kernels::gpu::steps::*;
use crate::kernels::{self, Matrix, dot, pool};

/// The most embeddings a picture gives by the projector-file rule unless asked for more: 46 x 46.
// UPSTREAM llama.cpp a9d9b7e28652 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams: set_default_max_tokens
const MAX_TOKENS: usize = 2116;

use super::image::Image;
use super::resize::resize_bicubic_aa;
use super::{Embeddings, Pixels, SizeRule};

/// The limits of an image's size in pixels, between which `smart_resize` keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// An image with fewer pixels is enlarged to at least this many.
    pub min_pixels: usize,
    /// An image with more pixels is reduced to at most this many.
    pub max_pixels: usize,
}

impl Default for Limits {
    /// The publisher's (Qwen/Qwen3.5-0.8B `preprocessor_config.json`): 65,536 to 16,777,216 pixels, that is 64 to
    /// 16,384 embeddings.
    fn default() -> Self {
        Self { min_pixels: 65_536, max_pixels: 16_777_216 }
    }
}

/// Python's `round`: to the nearest whole number, a half to the even one.
fn round_half_even(x: f64) -> f64 {
    let floor = x.floor();
    match x - floor {
        d if d < 0.5 => floor,
        d if d > 0.5 => floor + 1.0,
        _ if floor % 2.0 == 0.0 => floor,
        _ => floor + 1.0,
    }
}

/// The size an image of `height` x `width` is resized to: each side a multiple of `factor`, the whole within
/// `limits`.
///
/// transformers' `smart_resize`: each side rounded half to even to a multiple of `factor`, then scaled down to fit
/// `max_pixels` or up to reach `min_pixels`.
// UPSTREAM transformers v5.22.2 src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py smart_resize
pub fn smart_resize(height: usize, width: usize, factor: usize, limits: Limits) -> (usize, usize) {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let mut hb = round_half_even(h / f) * f;
    let mut wb = round_half_even(w / f) * f;
    if hb * wb > limits.max_pixels as f64 {
        let beta = (h * w / limits.max_pixels as f64).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < limits.min_pixels as f64 {
        let beta = (limits.min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    (hb as usize, wb as usize)
}

/// A picture resized to `height` x `width`, then each value `(v / 255 - mean) / std`: three planes (red, green,
/// blue) of `height * width` values.
pub(super) fn preprocess(image: &Image, (height, width): (usize, usize), mean: [f32; 3], std: [f32; 3]) -> Pixels {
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
            *value = (f32::from(pixel[c]) / 255.0 - mean[c]) / std[c];
        }
    }
    Pixels { height, width, values }
}

/// `layer_norm(x, w, b, eps)` over each row of `width` values in place, in PyTorch's order (tensmath's
/// `ops::layer_norm`, which the GPU's `vision_layer_norm` gives the bits of).
pub(crate) fn layer_norm(x: &mut [f32], width: usize, weight: &[f32], bias: &[f32], eps: f32) {
    kernels::layer_norm(x, width, eps, weight, bias);
}

pub(crate) use kernels::{gelu_erf, gelu_tanh};

/// One block's weights.
#[derive(Debug)]
struct Block {
    norm1: (Vec<f32>, Vec<f32>),
    qkv: (Matrix, Vec<f32>),
    out: (Matrix, Vec<f32>),
    norm2: (Vec<f32>, Vec<f32>),
    up: (Matrix, Vec<f32>),
    down: (Matrix, Vec<f32>),
    /// A DeepStack block's own merger (`v.deepstack.{bid}.*`): a norm over the merged values, and two linears.
    deepstack: Option<DeepStack>,
}

/// The weights of a DeepStack block's merger.
#[derive(Debug)]
struct DeepStack {
    norm: (Vec<f32>, Vec<f32>),
    fc1: (Matrix, Vec<f32>),
    fc2: (Matrix, Vec<f32>),
}

/// The tower and its merger, read from a projector file.
#[derive(Debug)]
pub struct Tower {
    /// The GPU the blocks run on for a picture of enough patches ([`Tower::set_gpu`]).
    #[cfg(gpu)]
    gpu: Option<std::sync::Arc<crate::kernels::gpu::Gpu>>,
    /// Whether the GPU takes the fast mode ([`super::Projector::set_precision`]).
    #[cfg(gpu)]
    fast: bool,
    patch_size: usize,
    merge: usize,
    width: usize,
    heads: usize,
    eps: f32,
    /// The width of the merger's embedding (`projection_dim`); each output row has it once for the embedding and
    /// once for each DeepStack block.
    out_width: usize,
    mean: [f32; 3],
    std: [f32; 3],
    /// The two patch kernels, each `[width, 3 * patch * patch]`, and their bias.
    patch: [Vec<f32>; 2],
    patch_bias: Vec<f32>,
    /// Whose size rule, and its limits in pixels.
    sizing: (SizeRule, Limits),
    /// The learned positions, a square of `side * side` rows of `width`.
    positions: Vec<f32>,
    side: usize,
    blocks: Vec<Block>,
    post_norm: (Vec<f32>, Vec<f32>),
    merger: [(Matrix, Vec<f32>); 2],
}

impl Tower {
    /// Reads the tower from a projector file whose `clip.projector_type` is `qwen3vl_merger`.
    ///
    /// The keys and tensors are those of a GGUF projector file of this kind.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a missing key or tensor, or a tensor of another shape than the keys give.
    pub fn read(file: &CanonicalFile) -> Result<Self> {
        let path = &file.provenance.source_path;
        let bad = |detail: String| Error::Unsupported { path: path.clone(), detail };
        let meta = &file.metadata;
        let number = |key: &str| {
            (meta.get(key).and_then(|v| v.as_u64()).map(|v| v as usize))
                .ok_or_else(|| bad(format!("the projector file has no {key}")))
        };
        let (patch_size, width) = (number("clip.vision.patch_size")?, number("clip.vision.embedding_length")?);
        let (layers, heads) = (number("clip.vision.block_count")?, number("clip.vision.attention.head_count")?);
        let (inner, out_width) = (number("clip.vision.feed_forward_length")?, number("clip.vision.projection_dim")?);
        // The merge is 2 x 2 when the file does not say, as in llama.cpp.
        // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams (QWEN3VL)
        let merge = number("clip.vision.spatial_merge_size").unwrap_or(2);
        let eps = (meta.get("clip.vision.attention.layer_norm_epsilon").and_then(|v| v.as_f64()))
            .ok_or_else(|| bad("the projector file has no clip.vision.attention.layer_norm_epsilon".into()))?
            as f32;
        // Sizes no tower has (real ones: patches of 14 or 16, a merge of 2, widths near 1,280) are refused, so that
        // the products of them below stay small.
        if patch_size > 1024 || merge > 64 || width > 1 << 16 {
            return Err(bad(format!("a vision tower of patches {patch_size}, merge {merge} and width {width}")));
        }
        if heads == 0 || width % heads != 0 || (width / heads) % 4 != 0 || merge == 0 || patch_size == 0 {
            return Err(bad(format!("a vision tower of width {width} with {heads} heads cannot be run")));
        }
        let three = |key: &str| -> Result<[f32; 3]> {
            let values = meta.get(key).and_then(|v| v.as_array()).map(float_values).unwrap_or_default();
            <[f32; 3]>::try_from(values).map_err(|_| bad(format!("{key} of the projector file is not three numbers")))
        };
        let (mean, std) = (three("clip.vision.image_mean")?, three("clip.vision.image_std")?);

        let values = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let tensor = file.require_tensor(name)?;
            if tensor.shape.iter().map(|&d| d as usize).ne(shape.iter().copied()) {
                return Err(bad(format!("{name} has the shape {:?}, not {shape:?}", tensor.shape)));
            }
            Matrix::new(tensor.clone()).to_vec()
        };
        let linear = |name: &str, rows: usize, cols: usize| -> Result<(Matrix, Vec<f32>)> {
            let tensor = file.require_tensor(&format!("{name}.weight"))?;
            if tensor.shape != [rows as u64, cols as u64] {
                return Err(bad(format!("{name}.weight has the shape {:?}, not [{rows}, {cols}]", tensor.shape)));
            }
            Ok((Matrix::new(tensor.clone()), values(&format!("{name}.bias"), &[rows])?))
        };
        let norm = |name: &str| -> Result<(Vec<f32>, Vec<f32>)> {
            Ok((values(&format!("{name}.weight"), &[width])?, values(&format!("{name}.bias"), &[width])?))
        };

        let kernel = [width, 3, patch_size, patch_size];
        let patch = [values("v.patch_embd.weight", &kernel)?, values("v.patch_embd.weight.1", &kernel)?];
        let table = file.require_tensor("v.position_embd.weight")?;
        let side = (table.shape.first().copied().unwrap_or(0) as f64).sqrt().round() as usize;
        let positions = values("v.position_embd.weight", &[side * side, width])?;
        let merged = merge * merge * width;
        let blocks = (0..layers)
            .map(|layer| {
                let at = |part: &str| format!("v.blk.{layer}.{part}");
                // As llama.cpp does, the DeepStack blocks are found by their tensors;
                // clip.vision.is_deepstack_layers is not read.
                // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_tensors
                let ds = |part: &str| format!("v.deepstack.{layer}.{part}");
                let deepstack = match file.tensor(&ds("fc1.weight")) {
                    Some(_) => Some(DeepStack {
                        norm: (values(&ds("norm.weight"), &[merged])?, values(&ds("norm.bias"), &[merged])?),
                        fc1: linear(&ds("fc1"), merged, merged)?,
                        fc2: linear(&ds("fc2"), out_width, merged)?,
                    }),
                    None => None,
                };
                Ok(Block {
                    norm1: norm(&at("ln1"))?,
                    qkv: linear(&at("attn_qkv"), 3 * width, width)?,
                    out: linear(&at("attn_out"), width, width)?,
                    norm2: norm(&at("ln2"))?,
                    up: linear(&at("ffn_up"), inner, width)?,
                    down: linear(&at("ffn_down"), width, inner)?,
                    deepstack,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // The projector-file rule's limits are 8 to 2116 embeddings by default, that is 8192 to 2166784 pixels, replaced
        // by the file's clip.vision.image_min_pixels and image_max_pixels when present (a larger maximum is lowered).
        // UPSTREAM llama.cpp a9d9b7e28652 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams (QWEN3VL)
        let area = (patch_size * merge) * (patch_size * merge);
        let llama = Limits {
            min_pixels: number("clip.vision.image_min_pixels").unwrap_or(8 * area),
            // At most 2116 embeddings (46 x 46) by default, which also lowers a larger limit of the file's.
            max_pixels: match number("clip.vision.image_max_pixels").ok() {
                Some(file) if file > MAX_TOKENS * area => {
                    log::warn!(
                        "the projector file allows pictures of {file} pixels; they are limited to {} ({MAX_TOKENS} \
                         embeddings)",
                        MAX_TOKENS * area
                    );
                    MAX_TOKENS * area
                }
                Some(file) => file,
                None => MAX_TOKENS * area,
            },
        };
        Ok(Self {
            #[cfg(gpu)]
            gpu: None,
            #[cfg(gpu)]
            fast: false,
            sizing: (SizeRule::LlamaCpp, llama),
            patch_size,
            merge,
            width,
            heads,
            eps,
            out_width,
            mean,
            std,
            patch,
            patch_bias: values("v.patch_embd.bias", &[width])?,
            positions,
            side,
            blocks,
            post_norm: norm("v.post_ln")?,
            merger: [linear("mm.0", merged, merged)?, linear("mm.2", out_width, merged)?],
        })
    }

    /// The width of an output row, which the language model takes: the embedding's, and as much again for each
    /// DeepStack block (the model's `input_width`).
    pub fn out_width(&self) -> usize {
        self.out_width * (1 + self.blocks.iter().filter(|b| b.deepstack.is_some()).count())
    }

    /// Sizes pictures by `rule` from here on: the publisher's with `limits` (its own defaults for `None`), or
    /// the projector-file rule with the limits it has for this file (the file's keys, else 8 to 4,096 embeddings).
    pub fn set_size_rule(&mut self, rule: SizeRule, limits: Option<Limits>) {
        let area = (self.patch_size * self.merge) * (self.patch_size * self.merge);
        self.sizing = match rule {
            SizeRule::Publisher => (rule, limits.unwrap_or_default()),
            SizeRule::LlamaCpp if self.sizing.0 == SizeRule::LlamaCpp => self.sizing,
            SizeRule::LlamaCpp => {
                (rule, limits.unwrap_or(Limits { min_pixels: 8 * area, max_pixels: MAX_TOKENS * area }))
            }
        };
    }

    /// Whose size rule pictures are resized by.
    pub fn size_rule(&self) -> SizeRule {
        self.sizing.0
    }

    /// The size a picture of `height` x `width` pixels is resized to, by the tower's size rule: transformers'
    /// [`smart_resize`], or the projector-file rule's: the same in 32-bit floats, with its own limits.
    fn size(&self, height: usize, width: usize) -> (usize, usize) {
        let block = self.patch_size * self.merge;
        let (rule, limits) = self.sizing;
        match rule {
            SizeRule::Publisher => smart_resize(height, width, block, limits),
            SizeRule::LlamaCpp => super::llama_size(height, width, block, limits.min_pixels, limits.max_pixels, true),
        }
    }

    /// The grid of embeddings a picture of `height` x `width` pixels gets (rows, then embeddings in a row),
    /// without computing them: one for each merged patch of the size it is resized to.
    pub fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        let block = self.patch_size * self.merge;
        let (height, width) = self.size(height, width);
        (height / block, width / block)
    }

    /// The picture as the tower reads it: resized so that its sides are multiples of 32 pixels and its size is
    /// within the size rule's limits, then each value `(v / 255 - mean) / std`.
    ///
    /// As transformers does: the 8-bit picture is resized with torchvision's antialiased bicubic filter
    /// ([`super::resize`]), then each value becomes (value / 255 - mean) / std (0.5 and 0.5 for Qwen3.5).
    pub fn preprocess(&self, image: &Image) -> Pixels {
        preprocess(image, self.size(image.height, image.width), self.mean, self.std)
    }

    /// The embeddings of preprocessed pixels: the tower's blocks, the merger and the DeepStack features.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for pixels whose sides are not multiples of the merged patch (32 pixels); a
    /// weight's own error if it cannot be read.
    pub fn embed(&self, pixels: &Pixels) -> Result<Embeddings> {
        let (ps, m, width) = (self.patch_size, self.merge, self.width);
        let block = ps * m;
        let whole = pixels.height.is_multiple_of(block) && pixels.width.is_multiple_of(block);
        if !whole || pixels.height == 0 || pixels.width == 0 {
            let detail = format!("an image of {} x {} pixels is not whole patches", pixels.width, pixels.height);
            return Err(Error::Unsupported { path: Default::default(), detail });
        }
        let (gh, gw) = (pixels.height / ps, pixels.width / ps);
        let n = gh * gw;
        // merge_order: the place (row, column) in the grid of each patch, in the tower's order.
        let mut places = Vec::with_capacity(n);
        for by in 0..gh / m {
            for bx in 0..gw / m {
                for dy in 0..m {
                    for dx in 0..m {
                        places.push((by * m + dy, bx * m + dx));
                    }
                }
            }
        }

        // The patches, each [3, ps, ps] as one row, through both kernels.
        let patch_len = 3 * ps * ps;
        let mut patches = vec![0.0f32; n * patch_len];
        for (patch, &(y, x)) in patches.chunks_exact_mut(patch_len).zip(&places) {
            for c in 0..3 {
                for i in 0..ps {
                    let from = c * pixels.height * pixels.width + (y * ps + i) * pixels.width + x * ps;
                    patch[(c * ps + i) * ps..(c * ps + i + 1) * ps].copy_from_slice(&pixels.values[from..from + ps]);
                }
            }
        }
        let mut x = vec![0.0f32; n * width];
        pool::global().for_each_chunk_mut(&mut x, width, |p, row| {
            let patch = &patches[p * patch_len..(p + 1) * patch_len];
            for (o, value) in row.iter_mut().enumerate() {
                let kernel = o * patch_len..(o + 1) * patch_len;
                let first = dot::dot(patch, &self.patch[0][kernel.clone()]);
                *value = first + dot::dot(patch, &self.patch[1][kernel]) + self.patch_bias[o];
            }
        });
        drop(patches);

        // Learned positions: the square table read bilinearly, corners aligned, at each patch's place.
        let side = self.side;
        let step = |cells: usize| (side - 1) as f64 / (cells.max(2) - 1) as f64;
        let (step_y, step_x) = (step(gh), step(gw));
        for (row, &(py, px)) in x.chunks_exact_mut(width).zip(&places) {
            let (fy, fx) = (py as f64 * step_y, px as f64 * step_x);
            let (y0, x0) = (fy.floor() as usize, fx.floor() as usize);
            let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
            let (wy, wx) = ((fy - y0 as f64) as f32, (fx - x0 as f64) as f32);
            let at = |y: usize, x: usize| &self.positions[(y * side + x) * width..(y * side + x + 1) * width];
            let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            for (i, value) in row.iter_mut().enumerate() {
                let position =
                    a[i] * (1.0 - wy) * (1.0 - wx) + b[i] * (1.0 - wy) * wx + c[i] * wy * (1.0 - wx) + d[i] * wy * wx;
                *value += position;
            }
        }

        // 2-D rotary positions: a quarter of a head's pairs turn with the row, a quarter with the column.
        let d = width / self.heads;
        let quarter = d / 4;
        let mut turns = vec![(0.0f32, 0.0f32); n * (d / 2)];
        for (turn, &(py, px)) in turns.chunks_exact_mut(d / 2).zip(&places) {
            for i in 0..quarter {
                // The power, the cos and the sin are tensmath's own (`math`), the same bits on every machine, which
                // the platform's are not.
                let frequency = crate::kernels::math::pow64(10000.0, -(i as f64) / quarter as f64) as f32;
                for (pair, place) in [(i, py), (quarter + i, px)] {
                    let angle = (place as f64 * f64::from(frequency)) as f32;
                    let (sin, cos) = crate::kernels::math::sin_cos(angle);
                    turn[pair] = (cos, sin);
                }
            }
        }

        // The blocks and the mergers: on the GPU for a picture of many patches, where there is one and it has the room; the
        // same bits on either.
        #[cfg(gpu)]
        let from_gpu = match &self.gpu {
            Some(gpu) if n >= super::GPU_FROM_PATCHES => (self.on_gpu(gpu, &x, n, &turns))
                .inspect_err(|e| log::info!("the vision tower runs on the CPU ({e})"))
                .ok(),
            _ => None,
        };
        #[cfg(not(gpu))]
        let from_gpu = None;
        let (embedding, features) = match from_gpu {
            Some(done) => done,
            None => self.on_cpu(x, n, &turns)?,
        };
        // Each output row is the merger's embedding followed by the DeepStack vectors, in increasing block order.
        let out = self.out_width;
        let values = if features.is_empty() {
            embedding
        } else {
            let mut values = Vec::with_capacity(embedding.len() * (1 + features.len()));
            for r in 0..n / (m * m) {
                values.extend_from_slice(&embedding[r * out..(r + 1) * out]);
                for f in &features {
                    values.extend_from_slice(&f[r * out..(r + 1) * out]);
                }
            }
            values
        };
        Ok(Embeddings { rows: gh / m, cols: gw / m, width: self.out_width(), values })
    }

    /// The blocks and the mergers from the state before them, `x` ([n, width]): the merger's embeddings and the DeepStack
    /// features in block order, each `n / merge^2` rows of `out_width`.
    fn on_cpu(&self, mut x: Vec<f32>, n: usize, turns: &[(f32, f32)]) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let width = self.width;
        let mut features = Vec::new();
        for layer in &self.blocks {
            let mut h = x.clone();
            layer_norm(&mut h, width, &layer.norm1.0, &layer.norm1.1, self.eps);
            let qkv = kernels::linear(&h, n, &layer.qkv.0, Some(&layer.qkv.1), None)?;
            let attended = self.attention(&qkv, n, turns);
            let o = kernels::linear(&attended, n, &layer.out.0, Some(&layer.out.1), None)?;
            for (value, o) in x.iter_mut().zip(&o) {
                *value += o;
            }
            let mut h = x.clone();
            layer_norm(&mut h, width, &layer.norm2.0, &layer.norm2.1, self.eps);
            let mut h = kernels::linear(&h, n, &layer.up.0, Some(&layer.up.1), None)?;
            gelu_tanh(&mut h);
            let h = kernels::linear(&h, n, &layer.down.0, Some(&layer.down.1), None)?;
            for (value, h) in x.iter_mut().zip(&h) {
                *value += h;
            }
            if let Some(ds) = &layer.deepstack {
                features.push(self.deepstack_features(ds, &x, n)?);
            }
        }
        // The merger: a norm for each patch, the patches of a block side by side, two linears.
        layer_norm(&mut x, width, &self.post_norm.0, &self.post_norm.1, 1e-6);
        let merged = n / (self.merge * self.merge);
        let mut h = kernels::linear(&x, merged, &self.merger[0].0, Some(&self.merger[0].1), None)?;
        gelu_erf(&mut h);
        Ok((kernels::linear(&h, merged, &self.merger[1].0, Some(&self.merger[1].1), None)?, features))
    }

    /// A DeepStack block's features from the state after the block, `x` ([n, width] in merge order).
    ///
    /// The block's output (after its feed-forward residual, before the next block) is merged 2 x 2 as the merger
    /// merges it (the 4 patches side by side, in merge order), layer-normed with `v.deepstack.{bid}.norm` over those
    /// 4 * n_embd values (with the tower's epsilon), then goes through fc1, the exact (erf) GELU as in transformers,
    /// and fc2. In merge order a block's patches are consecutive rows, so the merged rows are `x` read `m * m` rows
    /// at a time.
    // UPSTREAM transformers v5.22.2 src/transformers/models/qwen3_vl/modeling_qwen3_vl.py Qwen3VLVisionPatchMerger
    fn deepstack_features(&self, ds: &DeepStack, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let merged = n / (self.merge * self.merge);
        let mut h = x.to_vec();
        layer_norm(&mut h, ds.norm.0.len(), &ds.norm.0, &ds.norm.1, self.eps);
        let mut h = kernels::linear(&h, merged, &ds.fc1.0, Some(&ds.fc1.1), None)?;
        gelu_erf(&mut h);
        kernels::linear(&h, merged, &ds.fc2.0, Some(&ds.fc2.1), None)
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

    /// [`Tower::on_cpu`] on the GPU: the same steps in the same order, each giving its bits (`kernels/cuda/graph/vision.rs`).
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] where the GPU has no room, [`Error::Unsupported`] for weights it has no kernel for.
    #[cfg(gpu)]
    fn on_gpu(
        &self,
        gpu: &std::sync::Arc<crate::kernels::gpu::Gpu>,
        x: &[f32],
        n: usize,
        turns: &[(f32, f32)],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let mut features = Vec::new();
        let merged = n / (self.merge * self.merge);
        let (width, heads) = (self.width, self.heads);
        let d = width / heads;
        let mut run = super::gpu::Run::new(gpu, self.fast);
        let mut state = run.buffer(n * width)?;
        gpu.upload_f32(x, state.buffer_mut(), 0)?;
        let mut h = run.buffer(n * width)?;
        let (mut qkv, mut attended, mut o) =
            (run.buffer(n * 3 * width)?, run.buffer(n * width)?, run.buffer(n * width)?);
        let mut heads_of = run.heads(n, heads, d)?;
        let turns: Vec<f32> = turns.iter().flat_map(|&(cos, sin)| [cos, sin]).collect();
        let mut turns_gpu = run.buffer(turns.len())?;
        gpu.upload_f32(&turns, turns_gpu.buffer_mut(), 0)?;
        let turns = turns_gpu;
        let divisor = (d as f32).sqrt();
        for layer in &self.blocks {
            let (w1, b1) = (run.upload(&layer.norm1.0)?, run.upload(&layer.norm1.1)?);
            gpu.vision_layer_norm(state.buffer(), h.buffer_mut(), run.held(w1), run.held(b1), n, width, self.eps)?;
            run.linear(&layer.qkv.0, Some(&layer.qkv.1), h.buffer(), n, qkv.buffer_mut())?;
            let turned = Some((turns.buffer(), d));
            run.lay_out(&mut heads_of, super::gpu::Of::Queries, (qkv.buffer(), 3 * width, 0), turned, n)?;
            run.lay_out(&mut heads_of, super::gpu::Of::Keys, (qkv.buffer(), 3 * width, width), turned, n)?;
            run.lay_out(&mut heads_of, super::gpu::Of::Values, (qkv.buffer(), 3 * width, 2 * width), None, n)?;
            run.attend(&heads_of, n, divisor, attended.buffer_mut())?;
            run.linear(&layer.out.0, Some(&layer.out.1), attended.buffer(), n, o.buffer_mut())?;
            gpu.vision_add(state.buffer_mut(), o.buffer(), n * width)?;
            let (w2, b2) = (run.upload(&layer.norm2.0)?, run.upload(&layer.norm2.1)?);
            gpu.vision_layer_norm(state.buffer(), h.buffer_mut(), run.held(w2), run.held(b2), n, width, self.eps)?;
            let inner = layer.up.0.rows();
            let mut up = run.buffer(n * inner)?;
            run.linear(&layer.up.0, Some(&layer.up.1), h.buffer(), n, up.buffer_mut())?;
            gpu.vision_gelu_tanh(up.buffer_mut(), n * inner)?;
            run.linear(&layer.down.0, Some(&layer.down.1), up.buffer(), n, o.buffer_mut())?;
            gpu.vision_add(state.buffer_mut(), o.buffer(), n * width)?;
            run.end_block()?;
            // A DeepStack block's features, from the state after it as the CPU's loop has it.
            if let Some(ds) = &layer.deepstack {
                let wide = ds.norm.0.len();
                let (w, b) = (run.upload(&ds.norm.0)?, run.upload(&ds.norm.1)?);
                gpu.vision_layer_norm(
                    state.buffer(),
                    h.buffer_mut(),
                    run.held(w),
                    run.held(b),
                    merged,
                    wide,
                    self.eps,
                )?;
                features.push(run.merger(&ds.fc1, &ds.fc2, h.buffer(), merged)?);
            }
        }
        let (w, b) = (run.upload(&self.post_norm.0)?, run.upload(&self.post_norm.1)?);
        gpu.vision_layer_norm(state.buffer(), h.buffer_mut(), run.held(w), run.held(b), n, width, 1e-6)?;
        Ok((run.merger(&self.merger[0], &self.merger[1], h.buffer(), merged)?, features))
    }

    /// Attention of every patch over every patch: `qkv` is `[n, 3 * width]` (Q, then K, then V); the result is
    /// `[n, width]`, the heads side by side. Q and K get their rotary positions, the pairs (i, i + d/2).
    fn attention(&self, qkv: &[f32], n: usize, turns: &[(f32, f32)]) -> Vec<f32> {
        let (width, heads) = (self.width, self.heads);
        let d = width / heads;
        let half = d / 2;
        let part = |part: usize| move |p: usize| &qkv[p * 3 * width + part * width..][..width];
        let turned = |from: &[f32], to: &mut [f32], p: usize| {
            for (i, &(cos, sin)) in turns[p * half..(p + 1) * half].iter().enumerate() {
                let (a, b) = (from[i], from[half + i]);
                to[i] = a * cos - b * sin;
                to[half + i] = a * sin + b * cos;
            }
        };
        let as_is = |from: &[f32], to: &mut [f32], _: usize| to.copy_from_slice(from);
        let q = super::by_head(part(0), n, heads, d, turned);
        let k = super::by_head(part(1), n, heads, d, turned);
        let v = super::by_head(part(2), n, heads, d, as_is);
        super::attend(&q, &k, &v, n, heads, d, (d as f32).sqrt())
    }
}

/// An array of numbers as f32.
pub(super) fn float_values(array: &crate::canonical::ArrayValue) -> Vec<f32> {
    use crate::canonical::ArrayValue;
    match array {
        ArrayValue::F32(values) => values.clone(),
        ArrayValue::F64(values) => values.iter().map(|&v| v as f32).collect(),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes as transformers computes them: a 672 x 480 image is kept, a 500 x 333 one becomes 512 x 320, a 96 x 64
    /// one is enlarged to 320 x 224 (min_pixels), and a very large one is reduced to fit max_pixels.
    #[test]
    fn sizes_are_smart_resizes() {
        let limits = Limits::default();
        assert_eq!(smart_resize(480, 672, 32, limits), (480, 672));
        assert_eq!(smart_resize(333, 500, 32, limits), (320, 512));
        assert_eq!(smart_resize(64, 96, 32, limits), (224, 320));
        let (h, w) = smart_resize(6000, 9000, 32, limits);
        assert!(h * w <= limits.max_pixels && h % 32 == 0 && w % 32 == 0 && h * w > limits.max_pixels * 9 / 10);
        // A half goes to the even multiple, as Python's round does: 48 / 32 = 1.5 -> 2, 80 / 32 = 2.5 -> 2.
        let small = Limits { min_pixels: 0, max_pixels: usize::MAX };
        assert_eq!(smart_resize(48, 80, 32, small), (64, 64));
        // llama.cpp's limits: the same sizes between them; a picture below 65536 pixels is enlarged by
        // transformers and kept by llama.cpp, and one above 4194304 pixels is reduced by llama.cpp only.
        let llama = |h, w| crate::vision::llama_size(h, w, 32, 8192, 4_194_304, true);
        assert_eq!((llama(480, 672), llama(333, 500), llama(128, 160)), ((480, 672), (320, 512), (128, 160)));
        // (llama.cpp's own lower limit, 8 embeddings: the 96 x 64 picture has 6.)
        assert_eq!(llama(64, 96), (96, 128));
        assert_eq!(crate::vision::llama_size(48, 80, 32, 0, 0, true), (64, 64));
        let (h, w) = llama(1500, 2875);
        assert!(h * w <= 4_194_304 && h % 32 == 0 && w % 32 == 0 && h * w > 4_000_000, "{h} x {w}");
        assert_eq!(smart_resize(1500, 2875, 32, limits), (1504, 2880));
    }
}
