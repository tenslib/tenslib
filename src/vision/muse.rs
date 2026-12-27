//! # Muse Glimmer's vision tower (`muse-glimmer-1.5`, and `muse-glimmer` for 1.0)
//!
//! ```text
//!   picture ----size, Lanczos----> pixels           whole cells of 28 x 28, nearest the picture's shape; (v / 255 - mean) / std
//!           --patches-----------> [n, width]        14 x 14 pixels each: a kernel for each of a clip's two frames, a still
//!                                                   picture being both; the learned positions added; LayerNorm
//!           --blocks------------> x += attention(ln(x))    within windows of 32 x 32 patches; over the whole picture in
//!                                                          every fourth block and the last; 2-D rotary positions
//!                                 x += down(gelu(up(ln(x))))   the exact GELU
//!           --LayerNorm, join---> [n / 4, 4 width]  the 4 patches of a 2 x 2 block, value by value
//!           --projection--------> [n / 4, out]      three linears without bias, the exact GELU after the first two
//! ```
//!
//! The language model reads `<|image_start|>`, the embeddings row by row, `<|image_end|>`, at ordinary positions one after the
//! other, and norms each embedding as it does a token's.
//!
//! The patches are kept window by window, so that a window is a run of rows, on the CPU and the GPU alike.
//!
//! The tower magnifies small differences: a few of a picture's rows are ten times as long as the others, and which ones they are
//! changes with the last bits of the pixels. So the two references (the projector-file rule and the publisher's, [`SizeRule`]),
//! which resize a picture and its positions a little differently, give embeddings several per cent apart.
//!
//! Not here: videos.

// UPSTREAM llama.cpp 9835ebd03ce7 tools/mtmd/models/muse-glimmer.cpp clip_graph_muse_glimmer::build
// UPSTREAM transformers v5.22.2 src/transformers/models/muse_glimmer/modeling_muse_glimmer.py MuseGlimmerVisionModel

use super::image::Image;
use super::qwen3vl::{float_values, layer_norm};
use super::resize::{Filter, resize};
use super::{Embeddings, Pixels, SizeRule};
use crate::canonical::CanonicalFile;
use crate::error::{Error, Result};
#[cfg(gpu)]
use crate::kernels::gpu::steps::*;
use crate::kernels::{self, Matrix, dot, pool};

/// Every which block attends over the whole picture; the last one does too.
const WHOLE_EVERY: usize = 4;
/// The most embeddings of a picture where the projector file alone says how to size it, and the publisher's own limit.
// UPSTREAM llama.cpp 9835ebd03ce7 tools/mtmd/mtmd-model.cpp (PROJECTOR_TYPE_MUSE_GLIMMER_1_5): set_default_max_tokens(32 * 32)
const MAX_TOKENS: usize = 1024;
const PUBLISHER_MAX_TOKENS: usize = 4096;
/// The patches the feed-forward takes at a time on the GPU: it is six times as wide as the state.
#[cfg(gpu)]
const FFN_PATCHES: usize = 1024;

/// A weight and its bias.
type Affine = (Matrix, Vec<f32>);
/// A LayerNorm's weight and bias.
type Norm = (Vec<f32>, Vec<f32>);

/// One block's weights.
#[derive(Debug)]
struct Block {
    norm1: Norm,
    q: Affine,
    k: Affine,
    v: Affine,
    out: Affine,
    norm2: Norm,
    up: Affine,
    down: Affine,
}

#[cfg(gpu)]
impl Block {
    /// The block's matrices, in the order [`Tower::on_gpu`] takes them by place.
    fn matrices(&self) -> [&Matrix; 6] {
        [&self.q.0, &self.k.0, &self.v.0, &self.out.0, &self.up.0, &self.down.0]
    }
}

/// The tower and its projection, read from a projector file.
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
    out_width: usize,
    mean: [f32; 3],
    std: [f32; 3],
    /// Whose choices, and the most embeddings of a picture.
    sizing: (SizeRule, usize),
    /// The patch kernel, `[width, 3 * patch * patch]`: the sum of the two frames' kernels.
    patch: Vec<f32>,
    /// The learned positions, a square of `side * side` rows of `width`; `side` is a window's side too.
    positions: Vec<f32>,
    side: usize,
    /// Muse Glimmer 1.0's reading of the positions: resized with the grid's sides exchanged, and added in raster order.
    exchanged: bool,
    pre_norm: Norm,
    blocks: Vec<Block>,
    post_norm: Norm,
    project: [Matrix; 3],
}

/// The windows of a grid of patches, and where each patch is.
struct Windows {
    /// The grid's place (row, column) of each patch, window by window, row by row in each.
    places: Vec<(usize, usize)>,
    /// The first patch of each window, and the end.
    starts: Vec<usize>,
}

impl Windows {
    fn new(gh: usize, gw: usize, side: usize) -> Self {
        let (mut places, mut starts) = (Vec::with_capacity(gh * gw), vec![0]);
        for top in (0..gh).step_by(side) {
            for left in (0..gw).step_by(side) {
                for y in top..gh.min(top + side) {
                    places.extend((left..gw.min(left + side)).map(|x| (y, x)));
                }
                starts.push(places.len());
            }
        }
        Self { places, starts }
    }

    /// The runs of patches block `index` of `blocks` attends within.
    fn of_block(&self, index: usize, blocks: usize) -> Vec<(usize, usize)> {
        if (index + 1).is_multiple_of(WHOLE_EVERY) || index + 1 == blocks {
            return vec![(0, self.places.len())];
        }
        self.starts.windows(2).map(|w| (w[0], w[1])).collect()
    }
}

/// The grid (rows, columns) of cells of `cell` x `cell` pixels for a picture of `height` x `width`: of the whole numbers around
/// its size in cells, scaled down to `most` cells where it has more, those nearest its shape.
///
/// On a tie the projector-file rule takes more cells. The publisher's takes the first of a Python set, whose order is not
/// written anywhere: it was the one with fewer cells in every tie met, which is what is done here.
// UPSTREAM llama.cpp 9835ebd03ce7 tools/mtmd/mtmd-image.cpp muse_glimmer_grid_size
// UPSTREAM transformers v5.22.2 src/transformers/models/muse_glimmer/image_processing_muse_glimmer.py smart_resize
fn grid_of(height: usize, width: usize, cell: usize, most: usize, rule: SizeRule) -> (usize, usize) {
    let (mut rows, mut cols) = (height as f64 / cell as f64, width as f64 / cell as f64);
    let ratio = if rows > 0.0 { cols / rows } else { 1.0 };
    if rows * cols > most as f64 {
        rows = (most as f64 / ratio).sqrt();
        cols = rows * ratio;
    }
    let shape = height as f64 / width as f64;
    let mut best: Option<(f64, usize, usize)> = None;
    for a in [rows.floor() as usize, rows.ceil() as usize] {
        for b in [cols.floor() as usize, cols.ceil() as usize] {
            if a < 1 || b < 1 || a * b > most {
                continue;
            }
            let far = (a as f64 / b as f64 - shape).abs();
            let better = best.is_none_or(|(least, x, y)| {
                let tie = match rule {
                    SizeRule::LlamaCpp => a * b > x * y,
                    SizeRule::Publisher => a * b < x * y,
                };
                far < least || (far == least && tie)
            });
            if better {
                best = Some((far, a, b));
            }
        }
    }
    let round = |x: f64| match rule {
        SizeRule::LlamaCpp => x.round(),
        SizeRule::Publisher => x.round_ties_even(),
    };
    best.map_or((round(rows).max(1.0) as usize, round(cols).max(1.0) as usize), |(_, a, b)| (a, b))
}

/// Where a resized side of `n` positions reads a table's side of `side`: for each, the two rows and their weights. Bilinear with the
/// corners not aligned; a row outside the table is its edge for the projector-file rule, and nothing for the publisher's.
fn taps(n: usize, side: usize, rule: SizeRule) -> Vec<[(usize, f32); 2]> {
    let last = side as f32 - 1.0;
    (0..n)
        .map(|i| {
            let from = (i as f32 + 0.5) / (n as f32 / side as f32) - 0.5;
            let low = from.floor();
            let held = |row: f32| row.clamp(0.0, last);
            match rule {
                SizeRule::LlamaCpp => {
                    let part = (from - held(low)).clamp(0.0, 1.0);
                    [(held(low) as usize, 1.0 - part), (held(low + 1.0) as usize, part)]
                }
                SizeRule::Publisher => {
                    let part = from - low;
                    let within = |row: f32, weight: f32| if (0.0..=last).contains(&row) { weight } else { 0.0 };
                    [(held(low) as usize, within(low, 1.0 - part)), (held(low + 1.0) as usize, within(low + 1.0, part))]
                }
            }
        })
        .collect()
}

impl Tower {
    /// Reads the tower from a projector file whose `clip.projector_type` is `muse-glimmer-1.5` or `muse-glimmer`.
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
        let merge = number("clip.vision.spatial_merge_size").unwrap_or(2);
        let eps = (meta.get("clip.vision.attention.layer_norm_epsilon").and_then(|v| v.as_f64()))
            .ok_or_else(|| bad("the projector file has no clip.vision.attention.layer_norm_epsilon".into()))?
            as f32;
        // Sizes no tower has are refused, so that the products of them below stay small.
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
        let values = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let tensor = file.require_tensor(name)?;
            if tensor.shape.iter().map(|&d| d as usize).ne(shape.iter().copied()) {
                return Err(bad(format!("{name} has the shape {:?}, not {shape:?}", tensor.shape)));
            }
            Matrix::new(tensor.clone()).to_vec()
        };
        let matrix = |name: &str, rows: usize, cols: usize| -> Result<Matrix> {
            let tensor = file.require_tensor(name)?;
            if tensor.shape != [rows as u64, cols as u64] {
                return Err(bad(format!("{name} has the shape {:?}, not [{rows}, {cols}]", tensor.shape)));
            }
            Ok(Matrix::new(tensor.clone()))
        };
        let affine = |name: &str, rows: usize, cols: usize| -> Result<Affine> {
            Ok((matrix(&format!("{name}.weight"), rows, cols)?, values(&format!("{name}.bias"), &[rows])?))
        };
        let norm = |name: &str| -> Result<Norm> {
            Ok((values(&format!("{name}.weight"), &[width])?, values(&format!("{name}.bias"), &[width])?))
        };

        // DECISION: a still picture is both frames of a patch, so its product with the two kernels is one with their sum, which
        // is what files made before December 2026 hold in the first alone.
        let kernel = [width, 3, patch_size, patch_size];
        let mut patch = values("v.patch_embd.weight", &kernel)?;
        if file.tensor("v.patch_embd.weight.1").is_some() {
            patch.iter_mut().zip(values("v.patch_embd.weight.1", &kernel)?).for_each(|(a, b)| *a += b);
        }
        let table = file.require_tensor("v.position_embd.weight")?;
        let side = (table.shape.first().copied().unwrap_or(0) as f64).sqrt().round() as usize;
        if side == 0 || !side.is_multiple_of(merge) {
            return Err(bad(format!("a table of {side} x {side} positions")));
        }
        let joined = merge * merge * width;
        let between = file.require_tensor("mm.0.weight")?.shape.first().copied().unwrap_or(0) as usize;
        let blocks = (0..layers)
            .map(|layer| {
                let at = |part: &str| format!("v.blk.{layer}.{part}");
                Ok(Block {
                    norm1: norm(&at("ln1"))?,
                    q: affine(&at("attn_q"), width, width)?,
                    k: affine(&at("attn_k"), width, width)?,
                    v: affine(&at("attn_v"), width, width)?,
                    out: affine(&at("attn_out"), width, width)?,
                    norm2: norm(&at("ln2"))?,
                    up: affine(&at("ffn_up"), inner, width)?,
                    down: affine(&at("ffn_down"), width, inner)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            #[cfg(gpu)]
            gpu: None,
            #[cfg(gpu)]
            fast: false,
            patch_size,
            merge,
            width,
            heads,
            eps,
            out_width,
            mean: three("clip.vision.image_mean")?,
            std: three("clip.vision.image_std")?,
            sizing: (SizeRule::LlamaCpp, MAX_TOKENS),
            patch,
            positions: values("v.position_embd.weight", &[side * side, width])?,
            side,
            exchanged: meta
                .get("clip.vision.projector_type")
                .or_else(|| meta.get("clip.projector_type"))
                .and_then(|v| v.as_str())
                == Some("muse-glimmer"),
            pre_norm: norm("v.pre_ln")?,
            blocks,
            post_norm: norm("v.post_ln")?,
            project: [
                matrix("mm.0.weight", between, joined)?,
                matrix("mm.1.weight", between, between)?,
                matrix("mm.2.weight", out_width, between)?,
            ],
        })
    }

    /// The width of an embedding: the language model's.
    pub fn out_width(&self) -> usize {
        self.out_width
    }

    /// Takes `rule`'s choices from here on (a picture's size, the resizing of its pixels and of the positions), with at most
    /// `tokens` embeddings a picture (`None`: the rule's own limit, 4,096 for the publisher's and 1,024 for a projector file).
    pub fn set_size_rule(&mut self, rule: SizeRule, tokens: Option<usize>) {
        let own = match rule {
            SizeRule::Publisher => PUBLISHER_MAX_TOKENS,
            SizeRule::LlamaCpp => MAX_TOKENS,
        };
        self.sizing = (rule, tokens.unwrap_or(own).max(1));
    }

    /// Whose choices the tower takes.
    pub fn size_rule(&self) -> SizeRule {
        self.sizing.0
    }

    /// The grid of embeddings a picture of `height` x `width` pixels gets (rows, then embeddings in a row).
    pub fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        grid_of(height, width, self.patch_size * self.merge, self.sizing.1, self.sizing.0)
    }

    /// The picture as the tower reads it: stretched to its grid's whole cells with a Lanczos filter, then each value
    /// `(v / 255 - mean) / std`.
    pub fn preprocess(&self, image: &Image) -> Pixels {
        let cell = self.patch_size * self.merge;
        let (rows, cols) = self.grid(image.height, image.width);
        let filter = match self.sizing.0 {
            SizeRule::LlamaCpp => Filter::LanczosPillow,
            SizeRule::Publisher => Filter::Lanczos,
        };
        let (height, width) = (rows * cell, cols * cell);
        let rgb = resize(&image.rgb, image.height, image.width, 3, height, width, filter);
        let mut values = vec![0.0f32; 3 * height * width];
        for (c, plane) in values.chunks_exact_mut(height * width).enumerate() {
            for (value, pixel) in plane.iter_mut().zip(rgb.as_chunks::<3>().0) {
                *value = (f32::from(pixel[c]) / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        Pixels { height, width, values }
    }

    /// The embeddings of preprocessed pixels.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for pixels whose sides are not multiples of the joined patches (28 pixels); a weight's own
    /// error if it cannot be read.
    pub fn embed(&self, pixels: &Pixels) -> Result<Embeddings> {
        let (ps, m, width) = (self.patch_size, self.merge, self.width);
        let cell = ps * m;
        let whole = pixels.height.is_multiple_of(cell) && pixels.width.is_multiple_of(cell);
        if !whole || pixels.height == 0 || pixels.width == 0 {
            let detail = format!("an image of {} x {} pixels is not whole patches", pixels.width, pixels.height);
            return Err(Error::Unsupported { path: Default::default(), detail });
        }
        let (gh, gw) = (pixels.height / ps, pixels.width / ps);
        let windows = Windows::new(gh, gw, self.side);
        let mut x = self.patches(pixels, gh, gw, &windows);
        layer_norm(&mut x, width, &self.pre_norm.0, &self.pre_norm.1, self.eps);
        let turns = self.turns(&windows);
        // On the GPU for a picture of many patches, where there is one and it has the room; the same bits on either.
        #[cfg(gpu)]
        let from_gpu = match &self.gpu {
            Some(gpu) if windows.places.len() >= super::GPU_FROM_PATCHES => (self
                .on_gpu(gpu, &x, &turns, &windows, gw))
            .inspect_err(|e| log::info!("the vision tower runs on the CPU ({e})"))
            .ok(),
            _ => None,
        };
        #[cfg(not(gpu))]
        let from_gpu = None;
        let values = match from_gpu {
            Some(values) => values,
            None => self.on_cpu(x, &turns, &windows, gw)?,
        };
        Ok(Embeddings { rows: gh / m, cols: gw / m, width: self.out_width, values })
    }

    /// The state before the first norm: each patch through the kernel, with its learned position added.
    fn patches(&self, pixels: &Pixels, gh: usize, gw: usize, windows: &Windows) -> Vec<f32> {
        let (ps, width, side) = (self.patch_size, self.width, self.side);
        let patch_len = 3 * ps * ps;
        let rule = self.sizing.0;
        // 1.0 resizes the table to the grid with its sides exchanged, and takes it in raster order all the same.
        let (rows, cols) = if self.exchanged { (gw, gh) } else { (gh, gw) };
        let (by_row, by_col) = (taps(rows, side, rule), taps(cols, side, rule));
        let mut x = vec![0.0f32; gh * gw * width];
        pool::global().for_each_chunk_mut(&mut x, width, |p, state| {
            let (y, x) = windows.places[p];
            let mut patch = vec![0.0f32; patch_len];
            for (line, to) in patch.chunks_exact_mut(ps).enumerate() {
                let (c, i) = (line / ps, line % ps);
                let from = (c * pixels.height + y * ps + i) * pixels.width + x * ps;
                to.copy_from_slice(&pixels.values[from..from + ps]);
            }
            let raster = y * gw + x;
            let (row, col) = (&by_row[raster / cols], &by_col[raster % cols]);
            let at = |r: usize, c: usize| &self.positions[(r * side + c) * width..][..width];
            let corners =
                [at(row[0].0, col[0].0), at(row[0].0, col[1].0), at(row[1].0, col[0].0), at(row[1].0, col[1].0)];
            let (a, b) = ([row[0].1, row[1].1], [col[0].1, col[1].1]);
            for (o, value) in state.iter_mut().enumerate() {
                let position = corners[0][o] * a[0] * b[0]
                    + corners[1][o] * a[0] * b[1]
                    + corners[2][o] * a[1] * b[0]
                    + corners[3][o] * a[1] * b[1];
                *value = dot::dot(&patch, &self.patch[o * patch_len..][..patch_len]) + position;
            }
        });
        x
    }

    /// The cosine and sine each pair of a head's values turns by, `d / 2` pairs a patch: the first half of them by the patch's
    /// column, the others by its row, both counted from 1.
    fn turns(&self, windows: &Windows) -> Vec<(f32, f32)> {
        let half = self.width / self.heads / 2;
        let quarter = half / 2;
        let frequencies: Vec<f32> =
            (0..quarter).map(|i| kernels::math::pow64(10000.0, -(i as f64) / quarter as f64) as f32).collect();
        let mut turns = vec![(0.0f32, 0.0f32); windows.places.len() * half];
        for (turn, &(y, x)) in turns.chunks_exact_mut(half).zip(&windows.places) {
            for (i, turn) in turn.iter_mut().enumerate() {
                let place = if i < quarter { x + 1 } else { y + 1 };
                let angle = (place as f64 * f64::from(frequencies[i % quarter])) as f32;
                let (sin, cos) = kernels::math::sin_cos(angle);
                *turn = (cos, sin);
            }
        }
        turns
    }

    /// The blocks and the projection from the normed state `x`: the embeddings, row by row of the joined grid.
    fn on_cpu(&self, mut x: Vec<f32>, turns: &[(f32, f32)], windows: &Windows, gw: usize) -> Result<Vec<f32>> {
        let width = self.width;
        let n = windows.places.len();
        let linear = |h: &[f32], rows: usize, w: &Affine| kernels::linear(h, rows, &w.0, Some(&w.1), None);
        for (index, layer) in self.blocks.iter().enumerate() {
            let mut h = x.clone();
            layer_norm(&mut h, width, &layer.norm1.0, &layer.norm1.1, self.eps);
            let (q, k, v) = (linear(&h, n, &layer.q)?, linear(&h, n, &layer.k)?, linear(&h, n, &layer.v)?);
            let mut attended = Vec::with_capacity(n * width);
            for (start, end) in windows.of_block(index, self.blocks.len()) {
                let (rows, pairs) = (start * width..end * width, width / self.heads / 2);
                attended.extend(
                    self.attention([&q[rows.clone()], &k[rows.clone()], &v[rows]], &turns[start * pairs..end * pairs]),
                );
            }
            let o = linear(&attended, n, &layer.out)?;
            x.iter_mut().zip(&o).for_each(|(value, o)| *value += o);
            let mut h = x.clone();
            layer_norm(&mut h, width, &layer.norm2.0, &layer.norm2.1, self.eps);
            let mut h = linear(&h, n, &layer.up)?;
            kernels::gelu_exact(&mut h);
            let h = linear(&h, n, &layer.down)?;
            x.iter_mut().zip(&h).for_each(|(value, h)| *value += h);
        }
        layer_norm(&mut x, width, &self.post_norm.0, &self.post_norm.1, self.eps);
        let joined = n / (self.merge * self.merge);
        let mut h = kernels::linear(&self.joined(&x, windows, gw), joined, &self.project[0], None, None)?;
        kernels::gelu_exact(&mut h);
        let mut h = kernels::linear(&h, joined, &self.project[1], None, None)?;
        kernels::gelu_exact(&mut h);
        kernels::linear(&h, joined, &self.project[2], None, None)
    }

    /// Attention of a run of patches over itself: `q`, `k` and `v` are `[patches, width]`; the result too, the heads side by side.
    /// Q's and K's pairs turn where they are, a value and the one beside it.
    fn attention(&self, [q, k, v]: [&[f32]; 3], turns: &[(f32, f32)]) -> Vec<f32> {
        let (width, heads) = (self.width, self.heads);
        let (n, d) = (q.len() / width, width / heads);
        let half = d / 2;
        let turned = |from: &[f32], to: &mut [f32], p: usize| {
            for (i, &(cos, sin)) in turns[p * half..(p + 1) * half].iter().enumerate() {
                let (a, b) = (from[2 * i], from[2 * i + 1]);
                to[2 * i] = a * cos - b * sin;
                to[2 * i + 1] = a * sin + b * cos;
            }
        };
        let as_is = |from: &[f32], to: &mut [f32], _: usize| to.copy_from_slice(from);
        let qh = super::by_head(|p| &q[p * width..][..width], n, heads, d, turned);
        let kh = super::by_head(|p| &k[p * width..][..width], n, heads, d, turned);
        let vh = super::by_head(|p| &v[p * width..][..width], n, heads, d, as_is);
        super::attend(&qh, &kh, &vh, n, heads, d, (d as f32).sqrt())
    }

    /// The projection's input: for each block of patches, row by row of the joined grid, and each value of the width, that value of
    /// the block's four patches.
    fn joined(&self, x: &[f32], windows: &Windows, gw: usize) -> Vec<f32> {
        let (m, width) = (self.merge, self.width);
        let mut row_of = vec![0usize; windows.places.len()];
        for (row, &(y, x)) in windows.places.iter().enumerate() {
            row_of[y * gw + x] = row;
        }
        let across = gw / m;
        let mut joined = vec![0.0f32; x.len()];
        pool::global().for_each_chunk_mut(&mut joined, m * m * width, |t, group| {
            let (by, bx) = (t / across, t % across);
            for i in 0..m * m {
                let row = row_of[(by * m + i / m) * gw + bx * m + i % m];
                for (j, &value) in x[row * width..(row + 1) * width].iter().enumerate() {
                    group[j * m * m + i] = value;
                }
            }
        });
        joined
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

    /// [`Tower::on_cpu`] on the GPU: the same steps in the same order, each giving its bits. The next block's weights are
    /// copied in while one block is computed.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] where the GPU has no room, [`Error::Unsupported`] for weights it has no kernel for.
    #[cfg(gpu)]
    fn on_gpu(
        &self,
        gpu: &std::sync::Arc<crate::kernels::gpu::Gpu>,
        x: &[f32],
        turns: &[(f32, f32)],
        windows: &Windows,
        gw: usize,
    ) -> Result<Vec<f32>> {
        use super::gpu::Of;
        let (width, heads, n) = (self.width, self.heads, windows.places.len());
        let d = width / heads;
        let inner = self.blocks.first().map_or(0, |b| b.up.0.rows());
        let mut run = super::gpu::Run::new(gpu, self.fast);
        // All that is copied from the host but the weights, before the first kernel is queued.
        let upload = |values: &[f32]| -> Result<_> {
            let mut buffer = gpu.scratch(values.len())?;
            gpu.upload_f32(values, buffer.buffer_mut(), 0)?;
            Ok(buffer)
        };
        let small = (self.blocks.iter())
            .map(|b| {
                [&b.norm1.0, &b.norm1.1, &b.q.1, &b.k.1, &b.v.1, &b.out.1, &b.norm2.0, &b.norm2.1, &b.up.1, &b.down.1]
                    .into_iter()
                    .map(|values| upload(values))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let post = [upload(&self.post_norm.0)?, upload(&self.post_norm.1)?];
        // A window's turns are a buffer of its own, as the attention counts its patches from 0.
        let pairs = d / 2;
        let flat = |start: usize, end: usize| -> Vec<f32> {
            turns[start * pairs..end * pairs].iter().flat_map(|&(c, s)| [c, s]).collect()
        };
        let runs: Vec<(usize, usize)> = windows.starts.windows(2).map(|w| (w[0], w[1])).collect();
        let window_turns = runs.iter().map(|&(a, b)| upload(&flat(a, b))).collect::<Result<Vec<_>>>()?;
        let all_turns = upload(&flat(0, n))?;

        let mut state = upload(x)?;
        let (mut h, mut work) = (run.buffer(n * width)?, run.buffer(n * width)?);
        let mut laid = [run.buffer(n * width)?, run.buffer(n * width)?, run.buffer(n * width)?];
        let at_once = n.min(FFN_PATCHES);
        let mut u = run.buffer(at_once * inner)?;
        let divisor = (d as f32).sqrt();

        let last = [&self.project[0], &self.project[1], &self.project[2]];
        let after = |block: usize| self.blocks.get(block).map_or(last.to_vec(), |b| b.matrices().to_vec());
        for (index, small) in small.iter().enumerate() {
            let [norm1, bias1, q, k, v, out, norm2, bias2, up, down] = small.as_slice() else { unreachable!() };
            run.next_block(&after(index))?;
            gpu.vision_layer_norm(state.buffer(), h.buffer_mut(), norm1.buffer(), bias1.buffer(), n, width, self.eps)?;
            for (i, (rows, bias)) in laid.iter_mut().zip([q, k, v]).enumerate() {
                run.apply(i, (width, width), (h.buffer(), 0), n, (rows.buffer_mut(), 0))?;
                gpu.vision_add_bias(rows.buffer_mut(), bias.buffer(), n * width, width)?;
            }
            let whole = [(0, n)];
            let whole_picture = windows.of_block(index, self.blocks.len()).len() == 1;
            let of: &[(usize, usize)] = if whole_picture { &whole } else { &runs };
            for (w, &(start, end)) in of.iter().enumerate() {
                let (m, turns) = (end - start, if whole_picture { &all_turns } else { &window_turns[w] });
                let mut heads_of = run.heads(m, heads, d)?;
                for (i, which) in [Of::Queries, Of::Keys, Of::Values].into_iter().enumerate() {
                    // Q and K turn in parts of two values, a pair being two neighbours; V is only laid out.
                    let turns = (i < 2).then(|| (turns.buffer(), 2));
                    run.lay_out(&mut heads_of, which, (laid[i].buffer(), width, start * width), turns, m)?;
                }
                let mut attended = run.buffer(m * width)?;
                run.attend(&heads_of, m, divisor, attended.buffer_mut())?;
                run.apply(3, (width, width), (attended.buffer(), 0), m, (h.buffer_mut(), start * width))?;
            }
            gpu.vision_add_bias(h.buffer_mut(), out.buffer(), n * width, width)?;
            gpu.vision_add(state.buffer_mut(), h.buffer(), n * width)?;
            gpu.vision_layer_norm(state.buffer(), h.buffer_mut(), norm2.buffer(), bias2.buffer(), n, width, self.eps)?;
            for first in (0..n).step_by(FFN_PATCHES) {
                let (m, at) = (FFN_PATCHES.min(n - first), first * width);
                run.apply(4, (inner, width), (h.buffer(), at), m, (u.buffer_mut(), 0))?;
                gpu.vision_add_bias(u.buffer_mut(), up.buffer(), m * inner, inner)?;
                gpu.vision_gelu_exact(u.buffer_mut(), m * inner)?;
                run.apply(5, (width, inner), (u.buffer(), 0), m, (work.buffer_mut(), at))?;
            }
            gpu.vision_add_bias(work.buffer_mut(), down.buffer(), n * width, width)?;
            gpu.vision_add(state.buffer_mut(), work.buffer(), n * width)?;
            // The block is queued: while it runs, the copy.
            run.copy_ahead(&after(index + 1));
            run.end_block()?;
        }
        run.next_block(&last)?;
        gpu.vision_layer_norm(state.buffer(), h.buffer_mut(), post[0].buffer(), post[1].buffer(), n, width, self.eps)?;
        let joined = self.joined(&run.download(h.buffer(), n * width)?, windows, gw);
        gpu.upload_f32(&joined, work.buffer_mut(), 0)?;
        let (mm, rows, between) = (self.merge * self.merge, n / (self.merge * self.merge), self.project[0].rows());
        let (mut a, mut b) = (run.buffer(rows * between)?, run.buffer(rows * between)?);
        let mut done = run.buffer(rows * self.out_width)?;
        run.apply(0, (between, mm * width), (work.buffer(), 0), rows, (a.buffer_mut(), 0))?;
        gpu.vision_gelu_exact(a.buffer_mut(), rows * between)?;
        run.apply(1, (between, between), (a.buffer(), 0), rows, (b.buffer_mut(), 0))?;
        gpu.vision_gelu_exact(b.buffer_mut(), rows * between)?;
        run.apply(2, (self.out_width, between), (b.buffer(), 0), rows, (done.buffer_mut(), 0))?;
        run.download(done.buffer(), rows * self.out_width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes both references give (a tie goes to more cells in one and to fewer in the other).
    #[test]
    fn a_picture_gets_the_grid_nearest_its_shape() {
        use SizeRule::{LlamaCpp, Publisher};
        assert_eq!(grid_of(333, 500, 28, 1024, LlamaCpp), (12, 18));
        assert_eq!(grid_of(333, 500, 28, 1024, Publisher), (12, 18));
        assert_eq!(grid_of(480, 672, 28, 1024, LlamaCpp), (17, 24));
        assert_eq!(grid_of(500, 500, 28, 1024, LlamaCpp), (18, 18));
        assert_eq!(grid_of(500, 500, 28, 4096, Publisher), (17, 17));
        assert_eq!(grid_of(5, 5, 28, 1024, LlamaCpp), (1, 1));
        let (rows, cols) = grid_of(4000, 6000, 28, 1024, LlamaCpp);
        assert!(rows * cols <= 1024 && rows * cols > 950, "{rows} x {cols}");
    }

    /// The windows cover the grid once, the partial ones at the right and the bottom, and every fourth block and the last
    /// take the whole picture.
    #[test]
    fn windows_are_runs_of_patches() {
        let windows = Windows::new(6, 10, 4);
        assert_eq!(windows.starts, [0, 16, 32, 40, 48, 56, 60]);
        assert_eq!((windows.places[16], windows.places[40], windows.places[59]), ((0, 4), (4, 0), (5, 9)));
        let mut seen = windows.places.clone();
        seen.sort_unstable();
        assert!(seen.into_iter().eq((0..60).map(|p| (p / 10, p % 10))));
        let whole = |index| windows.of_block(index, 50) == [(0, 60)];
        assert!(!whole(0) && whole(3) && !whole(48) && whole(49) && whole(47));
    }

    /// Outside the table a position is its edge for a projector file, and fades to nothing for the publisher.
    #[test]
    fn the_positions_edge_follows_the_rule() {
        let edge = taps(8, 4, SizeRule::LlamaCpp);
        assert_eq!(edge[0], [(0, 1.0), (0, 0.0)]);
        assert_eq!(edge[1], [(0, 0.75), (1, 0.25)]);
        assert_eq!(edge[7], [(3, 0.75), (3, 0.25)]);
        let fades = taps(8, 4, SizeRule::Publisher);
        assert_eq!(fades[0], [(0, 0.0), (0, 0.75)]);
        assert_eq!(fades[7], [(3, 0.75), (3, 0.0)]);
    }
}
