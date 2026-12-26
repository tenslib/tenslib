//! # The vision tower of Qwen2.5-VL (`qwen2.5vl_merger`)
//!
//! Turns a picture into the embeddings Qwen2.5-VL's language model (`qwen2vl`) reads, one for every 28 x 28 pixels:
//!
//! ```text
//!   Image --preprocess--> pixels [3, H', W']        H', W' multiples of 28 (smart_resize), (v/255 - mean)/std
//!         --patches-----> [n, 1280]                 14 x 14 pixels each, in merge order; two kernels (the two
//!                                                   frames of a temporal patch), no bias, no position table
//!         --32 blocks---> x += attention(rms(x))    2-D rotary positions; within a window of 4 x 4 merged
//!                                                   patches, but every 8th block over the whole picture
//!                         x += ffn(rms(x))          SiLU-gated
//!         --merger------> [n / 4, n_out]            RMSNorm, the 4 patches of a 2 x 2 block side by side,
//!                                                   linear, GELU (exact), linear
//! ```
//!
//! The preprocessing, the merge order of the patches and the rotary positions are Qwen3-VL's (`qwen3vl.rs`, whose
//! helpers this uses).
//!
//! As for Qwen3-VL this is the graph as transformers computes it, in 32-bit floats with tenslib's own order of
//! sums, the exact mode: the patch convolution's inputs are not rounded to F16, and the merger's GELU is the
//! exact (erf) one.

// UPSTREAM transformers v5.22.2 src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
// Qwen2_5_VisionTransformerPretrainedModel, Qwen2_5_VLPatchMerger
// UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/models/qwen2vl.cpp mtmd_graph_qwen2vl::build

use crate::canonical::CanonicalFile;
use crate::error::{Error, Result};
#[cfg(gpu)]
use crate::kernels::gpu::steps::*;
use crate::kernels::{self, Matrix, dot, pool};

/// The most embeddings a picture gives by the projector-file rule unless asked for more: 46 x 46.
// UPSTREAM llama.cpp a9d9b7e28652 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams: set_default_max_tokens
const MAX_TOKENS: usize = 2116;

use super::image::Image;
use super::qwen3vl::{Limits, float_values, preprocess, smart_resize};
use super::{Embeddings, Pixels, SizeRule};

/// One block's weights: two RMSNorm weights, the attention's four linears and the gated feed-forward's three, each
/// with its bias.
#[derive(Debug)]
struct Block {
    norm1: Vec<f32>,
    q: (Matrix, Vec<f32>),
    k: (Matrix, Vec<f32>),
    v: (Matrix, Vec<f32>),
    out: (Matrix, Vec<f32>),
    norm2: Vec<f32>,
    gate: (Matrix, Vec<f32>),
    up: (Matrix, Vec<f32>),
    down: (Matrix, Vec<f32>),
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
    out_width: usize,
    /// Block `il` attends to the whole picture when `(il + 1) % full_every == 0` (`n_wa_pattern`), else within windows.
    full_every: usize,
    /// A window's side in merged patches (`window_size / patch_size / merge`).
    window: usize,
    mean: [f32; 3],
    std: [f32; 3],
    /// The two patch kernels, each `[width, 3 * patch * patch]`.
    patch: [Vec<f32>; 2],
    sizing: (SizeRule, Limits),
    blocks: Vec<Block>,
    post_norm: Vec<f32>,
    merger: [(Matrix, Vec<f32>); 2],
}

/// The publisher's limits (Qwen/Qwen2.5-VL-3B-Instruct `preprocessor_config.json`): 3,136 to 12,845,056 pixels.
const PUBLISHER: Limits = Limits { min_pixels: 3136, max_pixels: 12_845_056 };

impl Tower {
    /// Reads the tower from a projector file whose `clip.projector_type` is `qwen2.5vl_merger`.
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
        let full_every = number("clip.vision.n_wa_pattern")?;
        // The attention window is 112 pixels when the file does not say, as in llama.cpp.
        // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-subcontext.cpp mtmd_subcontext::encode: attn_window_size
        let window_pixels = number("clip.vision.window_size").unwrap_or(112);
        let merge = 2;
        let eps = (meta.get("clip.vision.attention.layer_norm_epsilon").and_then(|v| v.as_f64()))
            .ok_or_else(|| bad("the projector file has no clip.vision.attention.layer_norm_epsilon".into()))?
            as f32;
        // Sizes no tower has (real ones: patches of 14, widths near 1,280) are refused, so that the products of them
        // below stay small; and a patch size of 0 before it is divided by.
        if patch_size == 0 || patch_size > 1024 || width > 1 << 16 {
            return Err(bad(format!("a vision tower of patches {patch_size} and width {width}")));
        }
        let window = window_pixels / patch_size / merge;
        if heads == 0
            || width % heads != 0
            || (width / heads) % 4 != 0
            || patch_size == 0
            || full_every == 0
            || window == 0
        {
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
        let kernel = [width, 3, patch_size, patch_size];
        let patch = [values("v.patch_embd.weight", &kernel)?, values("v.patch_embd.weight.1", &kernel)?];
        let blocks = (0..layers)
            .map(|layer| {
                let at = |part: &str| format!("v.blk.{layer}.{part}");
                Ok(Block {
                    norm1: values(&at("ln1.weight"), &[width])?,
                    q: linear(&at("attn_q"), width, width)?,
                    k: linear(&at("attn_k"), width, width)?,
                    v: linear(&at("attn_v"), width, width)?,
                    out: linear(&at("attn_out"), width, width)?,
                    norm2: values(&at("ln2.weight"), &[width])?,
                    gate: linear(&at("ffn_gate"), inner, width)?,
                    up: linear(&at("ffn_up"), inner, width)?,
                    down: linear(&at("ffn_down"), width, inner)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // The projector-file rule's limits are 8 to 2116 embeddings by default (6272 to 1658944 pixels), replaced by the
        // file's clip.vision.image_min_pixels and image_max_pixels when present (a larger maximum is lowered).
        // UPSTREAM llama.cpp a9d9b7e28652 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams (QWEN25VL)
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
        let merged = merge * merge * width;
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
            full_every,
            window,
            mean,
            std,
            patch,
            blocks,
            post_norm: values("v.post_ln.weight", &[width])?,
            merger: [linear("mm.0", merged, merged)?, linear("mm.2", out_width, merged)?],
        })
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

    /// The width of an output row, which the language model takes.
    pub fn out_width(&self) -> usize {
        self.out_width
    }

    /// Sizes pictures by `rule` from here on: the publisher's with `limits` (its own for `None`), or the projector-file
    /// rule with the limits it has for this file.
    pub fn set_size_rule(&mut self, rule: SizeRule, limits: Option<Limits>) {
        let area = (self.patch_size * self.merge) * (self.patch_size * self.merge);
        self.sizing = match rule {
            SizeRule::Publisher => (rule, limits.unwrap_or(PUBLISHER)),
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

    /// The size a picture of `height` x `width` pixels is resized to: `smart_resize` with a factor of 28, by
    /// transformers' limits or the projector-file rule's.
    fn size(&self, height: usize, width: usize) -> (usize, usize) {
        let block = self.patch_size * self.merge;
        let (rule, limits) = self.sizing;
        match rule {
            SizeRule::Publisher => smart_resize(height, width, block, limits),
            SizeRule::LlamaCpp => super::llama_size(height, width, block, limits.min_pixels, limits.max_pixels, true),
        }
    }

    /// The grid of embeddings a picture of `height` x `width` pixels gets (rows, then embeddings in a row).
    pub fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        let block = self.patch_size * self.merge;
        let (height, width) = self.size(height, width);
        (height / block, width / block)
    }

    /// The picture as the tower reads it: resized, then each value `(v / 255 - mean) / std`.
    pub fn preprocess(&self, image: &Image) -> Pixels {
        preprocess(image, self.size(image.height, image.width), self.mean, self.std)
    }

    /// The embeddings of preprocessed pixels: the tower's blocks and the merger.
    ///
    /// In a windowed block a patch attends only to the patches of its window; in a full block (one whose index
    /// plus 1 is a multiple of n_wa_pattern) to all. The
    /// patches go through the blocks in window order (the windows row by row from the top left, the merged patches of a
    /// window row by row, each with its four patches), so that a window's patches are neighbours, and come back to
    /// merge order before the merger.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for pixels whose sides are not multiples of the merged patch (28 pixels); a weight's
    /// own error if it cannot be read.
    // UPSTREAM transformers v5.22.2 src/transformers/vision_utils.py get_vision_window_index
    // UPSTREAM transformers v5.22.2 src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
    // Qwen2_5_VisionTransformerPretrainedModel.permute_input_for_window_attn
    pub fn embed(&self, pixels: &Pixels) -> Result<Embeddings> {
        let (ps, m, width) = (self.patch_size, self.merge, self.width);
        let block = ps * m;
        let whole = pixels.height.is_multiple_of(block) && pixels.width.is_multiple_of(block);
        if !whole || pixels.height == 0 || pixels.width == 0 {
            let detail = format!("an image of {} x {} pixels is not whole patches", pixels.width, pixels.height);
            return Err(Error::Unsupported { path: Default::default(), detail });
        }
        let (gh, gw) = (pixels.height / ps, pixels.width / ps);
        let (mh, mw) = (gh / m, gw / m);
        let n = gh * gw;
        // The merged patches in window order, and the windows' runs in it: a window of `window` x `window` merged
        // patches from the top left, the last row and column of windows cut short.
        let w = self.window;
        let mut merged_order: Vec<usize> = (0..mh * mw).collect();
        merged_order.sort_by_key(|&t| ((t / mw) / w, (t % mw) / w, t));
        let window_of = |t: usize| ((t / mw) / w, (t % mw) / w);
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (i, &t) in merged_order.iter().enumerate() {
            match runs.last_mut() {
                Some((_, end)) if window_of(merged_order[i - 1]) == window_of(t) => *end = (i + 1) * m * m,
                _ => runs.push((i * m * m, (i + 1) * m * m)),
            }
        }
        // Each patch's place (row, column) in the grid, in window order: merged patch t's four patches, row by row.
        let mut places = Vec::with_capacity(n);
        for &t in &merged_order {
            let (by, bx) = (t / mw, t % mw);
            for dy in 0..m {
                for dx in 0..m {
                    places.push((by * m + dy, bx * m + dx));
                }
            }
        }

        // The patches, each [3, ps, ps] as one row, through both kernels; no bias.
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
                *value = dot::dot(patch, &self.patch[0][kernel.clone()]) + dot::dot(patch, &self.patch[1][kernel]);
            }
        });
        drop(patches);

        // 2-D rotary positions, Qwen3-VL's: a quarter of a head's pairs turn with the row, a quarter with the column.
        let d = width / self.heads;
        let quarter = d / 4;
        let mut turns = vec![(0.0f32, 0.0f32); n * (d / 2)];
        for (turn, &(py, px)) in turns.chunks_exact_mut(d / 2).zip(&places) {
            for i in 0..quarter {
                let frequency = crate::kernels::math::pow64(10000.0, -(i as f64) / quarter as f64) as f32;
                for (pair, place) in [(i, py), (quarter + i, px)] {
                    let angle = (place as f64 * f64::from(frequency)) as f32;
                    let (sin, cos) = crate::kernels::math::sin_cos(angle);
                    turn[pair] = (cos, sin);
                }
            }
        }

        let whole_picture = [(0, n)];
        // The blocks: on the GPU for a picture of many patches, where there is one and it has the room; the same bits
        // on either.
        #[cfg(gpu)]
        let on_gpu = match &self.gpu {
            Some(gpu) if n >= super::GPU_FROM_PATCHES => match self.blocks_on_gpu(gpu, &mut x, &turns, &runs) {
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
        for (il, layer) in self.blocks.iter().enumerate().filter(|_| !on_gpu) {
            let full = (il + 1) % self.full_every == 0;
            let mut h = x.clone();
            kernels::rms_norm(&mut h, width, self.eps, &layer.norm1);
            let q = kernels::linear(&h, n, &layer.q.0, Some(&layer.q.1), None)?;
            let k = kernels::linear(&h, n, &layer.k.0, Some(&layer.k.1), None)?;
            let v = kernels::linear(&h, n, &layer.v.0, Some(&layer.v.1), None)?;
            let attended = self.attention(&q, &k, &v, &turns, if full { &whole_picture } else { &runs });
            let o = kernels::linear(&attended, n, &layer.out.0, Some(&layer.out.1), None)?;
            x.iter_mut().zip(&o).for_each(|(value, o)| *value += o);
            let mut h = x.clone();
            kernels::rms_norm(&mut h, width, self.eps, &layer.norm2);
            let mut g = kernels::linear(&h, n, &layer.gate.0, Some(&layer.gate.1), None)?;
            let u = kernels::linear(&h, n, &layer.up.0, Some(&layer.up.1), None)?;
            kernels::swiglu(&mut g, &u);
            let f = kernels::linear(&g, n, &layer.down.0, Some(&layer.down.1), None)?;
            x.iter_mut().zip(&f).for_each(|(value, f)| *value += f);
        }

        // Back to merge order: merged patch merged_order[i]'s four rows are rows 4 i .. 4 i + 4 here.
        let group = m * m * width;
        let mut natural = vec![0.0f32; n * width];
        for (i, &t) in merged_order.iter().enumerate() {
            natural[t * group..(t + 1) * group].copy_from_slice(&x[i * group..(i + 1) * group]);
        }
        // The merger: an RMSNorm for each patch, the patches of a block side by side, two linears.
        kernels::rms_norm(&mut natural, width, self.eps, &self.post_norm);
        let merged = n / (m * m);
        let mut h = kernels::linear(&natural, merged, &self.merger[0].0, Some(&self.merger[0].1), None)?;
        kernels::gelu_erf(&mut h);
        let values = kernels::linear(&h, merged, &self.merger[1].0, Some(&self.merger[1].1), None)?;
        Ok(Embeddings { rows: mh, cols: mw, width: self.out_width, values })
    }

    /// The blocks on the GPU: `x` ([n, width] in window order, after the patch embedding) goes through every block and
    /// comes back in place. The steps are those of the CPU's loop in `embed`, in the same order, each giving its bits;
    /// a windowed block's attention runs window by window, each as the CPU's [`super::attend`] over that window.
    ///
    /// # Errors
    ///
    /// [`Error::Mem`] where the GPU has no room, [`Error::Unsupported`] for weights it has no kernel for; `x` is then
    /// as it was.
    #[cfg(gpu)]
    fn blocks_on_gpu(
        &self,
        gpu: &std::sync::Arc<crate::kernels::gpu::Gpu>,
        x: &mut [f32],
        turns: &[(f32, f32)],
        runs: &[(usize, usize)],
    ) -> Result<()> {
        let (width, heads) = (self.width, self.heads);
        let n = x.len() / width;
        let d = width / heads;
        let mut run = super::gpu::Run::new(gpu, self.fast);
        let mut state = run.buffer(n * width)?;
        gpu.upload_f32(x, state.buffer_mut(), 0)?;
        let mut h = run.buffer(n * width)?;
        let (mut q, mut k, mut v) = (run.buffer(n * width)?, run.buffer(n * width)?, run.buffer(n * width)?);
        let (mut attended, mut o) = (run.buffer(n * width)?, run.buffer(n * width)?);
        let longest = runs.iter().map(|&(a, b)| b - a).max().unwrap_or(n).max(n);
        let mut heads_of = run.heads(longest, heads, d)?;
        let mut part = run.buffer(longest * width)?;
        // Each run's rotary turns, a buffer of its own (the by-head step reads them from its first patch).
        let mut turned = Vec::new();
        for &(start, end) in runs.iter().chain([&(0, n)]) {
            let values: Vec<f32> = turns[start * (d / 2)..end * (d / 2)].iter().flat_map(|&(c, s)| [c, s]).collect();
            let mut buffer = run.buffer(values.len())?;
            gpu.upload_f32(&values, buffer.buffer_mut(), 0)?;
            turned.push(buffer);
        }
        let whole = turned.len() - 1;
        let divisor = (d as f32).sqrt();
        for (il, layer) in self.blocks.iter().enumerate() {
            let full = (il + 1) % self.full_every == 0;
            let w1 = run.upload(&layer.norm1)?;
            gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), run.held(w1), n, width, self.eps)?;
            run.linear(&layer.q.0, Some(&layer.q.1), h.buffer(), n, q.buffer_mut())?;
            run.linear(&layer.k.0, Some(&layer.k.1), h.buffer(), n, k.buffer_mut())?;
            run.linear(&layer.v.0, Some(&layer.v.1), h.buffer(), n, v.buffer_mut())?;
            let these: Vec<(usize, usize, usize)> = if full {
                vec![(0, n, whole)]
            } else {
                runs.iter().enumerate().map(|(i, &(a, b))| (a, b, i)).collect()
            };
            for (start, end, t) in these {
                let len = end - start;
                let turns = Some((turned[t].buffer(), d));
                run.lay_out(&mut heads_of, super::gpu::Of::Queries, (q.buffer(), width, start * width), turns, len)?;
                run.lay_out(&mut heads_of, super::gpu::Of::Keys, (k.buffer(), width, start * width), turns, len)?;
                run.lay_out(&mut heads_of, super::gpu::Of::Values, (v.buffer(), width, start * width), None, len)?;
                run.attend(&heads_of, len, divisor, part.buffer_mut())?;
                gpu.copy_f32(part.buffer(), 0, attended.buffer_mut(), start * width, len * width)?;
            }
            run.linear(&layer.out.0, Some(&layer.out.1), attended.buffer(), n, o.buffer_mut())?;
            gpu.vision_add(state.buffer_mut(), o.buffer(), n * width)?;
            let w2 = run.upload(&layer.norm2)?;
            gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), run.held(w2), n, width, self.eps)?;
            let inner = layer.up.0.rows();
            let (mut g, mut u) = (run.buffer(n * inner)?, run.buffer(n * inner)?);
            run.linear(&layer.gate.0, Some(&layer.gate.1), h.buffer(), n, g.buffer_mut())?;
            run.linear(&layer.up.0, Some(&layer.up.1), h.buffer(), n, u.buffer_mut())?;
            gpu.gate(g.buffer_mut(), 0, u.buffer(), 0, n * inner, None)?;
            run.linear(&layer.down.0, Some(&layer.down.1), g.buffer(), n, o.buffer_mut())?;
            gpu.vision_add(state.buffer_mut(), o.buffer(), n * width)?;
            run.end_block()?;
        }
        x.copy_from_slice(&run.download(state.buffer(), n * width)?);
        Ok(())
    }

    /// Attention within each run of patches (a window, or the whole picture): `q`, `k` and `v` are `[n, width]`; the
    /// result is `[n, width]`, the heads side by side. Q and K get their rotary positions, the pairs (i, i + d/2).
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], turns: &[(f32, f32)], runs: &[(usize, usize)]) -> Vec<f32> {
        let (width, heads) = (self.width, self.heads);
        let d = width / heads;
        let half = d / 2;
        let mut out = vec![0.0f32; q.len()];
        for &(start, end) in runs {
            let n = end - start;
            let turned = |from: &[f32], to: &mut [f32], p: usize| {
                let at = (start + p) * half;
                for (i, &(cos, sin)) in turns[at..at + half].iter().enumerate() {
                    let (a, b) = (from[i], from[half + i]);
                    to[i] = a * cos - b * sin;
                    to[half + i] = a * sin + b * cos;
                }
            };
            let as_is = |from: &[f32], to: &mut [f32], _: usize| to.copy_from_slice(from);
            let qh = super::by_head(|p| &q[(start + p) * width..][..width], n, heads, d, turned);
            let kh = super::by_head(|p| &k[(start + p) * width..][..width], n, heads, d, turned);
            let vh = super::by_head(|p| &v[(start + p) * width..][..width], n, heads, d, as_is);
            let attended = super::attend(&qh, &kh, &vh, n, heads, d, (d as f32).sqrt());
            out[start * width..end * width].copy_from_slice(&attended);
        }
        out
    }
}
