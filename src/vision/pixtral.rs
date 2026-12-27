//! # The vision tower of Mistral's models (`pixtral`)
//!
//! Turns a picture into the embeddings the language model reads, one for every 28 x 28 pixels, and one after each row of
//! them but the last:
//!
//! ```text
//!   Image --preprocess--> pixels [3, H', W']        H', W' multiples of 28, the longer side at most 1540; (v/255 - mean)/std
//!         --patches-----> [n, width]                14 x 14 pixels each, row by row; one kernel, no bias; an RMSNorm
//!         --blocks------> x += attention(rms(x))    2-D rotary positions, over the whole picture
//!                         x += ffn(rms(x))          SiLU-gated; no biases
//!         --merger------> [n / 4, 4 width]          RMSNorm, then the 4 patches of a 2 x 2 block woven value by value,
//!                         [n / 4, n_out]            a linear back to the width, a linear, GELU (tanh), a linear
//!         --rows--------> [r c + r - 1, n_out]      the embedding of [IMG_BREAK] after each of the r rows but the last
//! ```
//!
//! **The rotary positions.** Of a head's `d` values the first half turn with the patch's row and the second with its column,
//! each value with the one beside it (0 with 1, 2 with 3). The frequencies are those of a one-dimensional RoPE over all `d`
//! values, dealt out in turn: the rows take the 1st, 3rd, 5th ..., the columns the 2nd, 4th ...
//!
//! In 32-bit floats with tenslib's own order of sums, the exact mode. DECISION: the patches' pixels and the attention's keys and
//! values are not rounded to F16, as llama.cpp rounds them on the CPU whatever the file holds. With both roundings put in, NemoChonk
//! Nano's first norm is within 4e-7 of llama.cpp's and the first block's output within 6e-6, which rounding then carries to 2e-4
//! (the median) at the last. Without them the embeddings differ by 1e-3 of their size (the median) and a few of them by a
//! tenth or more: those magnify any rounding, a change of 1e-6 in the first norm's output some thousands of times.

// UPSTREAM llama.cpp b3c4781 tools/mtmd/models/pixtral.cpp mtmd_graph_pixtral::build
// UPSTREAM llama.cpp b3c4781 tools/mtmd/mtmd-graph.cpp mtmd_graph::build_vit, build_rope_2d

use super::image::Image;
use super::qwen3vl::float_values;
use super::{Embeddings, Pixels};
use crate::canonical::{CanonicalFile, CanonicalTensor};
use crate::error::{Error, Result};
#[cfg(gpu)]
use crate::kernels::gpu::steps::*;
use crate::kernels::{self, Matrix, pool};

/// One block's weights: two RMSNorm weights, the attention's four linears and the gated feed-forward's three.
#[derive(Debug)]
struct Block {
    norm1: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    norm2: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

#[cfg(gpu)]
impl Block {
    /// The block's matrices, in the order [`Tower::on_gpu`] takes them by place.
    fn matrices(&self) -> [&Matrix; 7] {
        [&self.q, &self.k, &self.v, &self.out, &self.gate, &self.up, &self.down]
    }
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
    freq_base: f32,
    out_width: usize,
    /// The longer side of a resized picture, in pixels, at most.
    longest: usize,
    mean: [f32; 3],
    std: [f32; 3],
    /// The patch kernel, `[width, 3 * patch * patch]`: a patch is one product with it.
    patch: Matrix,
    pre_norm: Vec<f32>,
    blocks: Vec<Block>,
    merge_norm: Vec<f32>,
    merger: Matrix,
    project: [Matrix; 2],
    /// The embedding of `[IMG_BREAK]`.
    row_end: Vec<f32>,
}

impl Tower {
    /// Reads the tower from a projector file whose `clip.projector_type` is `pixtral`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a missing key or tensor, a tensor of another shape than the keys give, or a file of the
    /// first Pixtral's kind (no patch merger, pictures sized and resized otherwise), which nothing here was checked with.
    // UPSTREAM llama.cpp b3c4781 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams, load_tensors (PIXTRAL)
    pub fn read(file: &CanonicalFile) -> Result<Self> {
        let path = &file.provenance.source_path;
        let bad = |detail: String| Error::Unsupported { path: path.clone(), detail };
        let meta = &file.metadata;
        let number = |key: &str| {
            (meta.get(key).and_then(|v| v.as_u64()).map(|v| v as usize))
                .ok_or_else(|| bad(format!("the projector file has no {key}")))
        };
        let real = |key: &str| meta.get(key).and_then(|v| v.as_f64()).map(|v| v as f32);
        let (patch_size, width) = (number("clip.vision.patch_size")?, number("clip.vision.embedding_length")?);
        let (layers, heads) = (number("clip.vision.block_count")?, number("clip.vision.attention.head_count")?);
        let (inner, out_width) = (number("clip.vision.feed_forward_length")?, number("clip.vision.projection_dim")?);
        let eps = real("clip.vision.attention.layer_norm_epsilon")
            .ok_or_else(|| bad("the projector file has no clip.vision.attention.layer_norm_epsilon".into()))?;
        let merge = number("clip.vision.spatial_merge_size").unwrap_or(1);
        let longest = number("clip.vision.preproc_image_size").unwrap_or(0);
        let resize = meta.get("clip.vision.image_resize_algo").and_then(|v| v.as_str());
        if merge != 2 || longest == 0 || resize != Some("bicubic_opencv") {
            return Err(bad("vision towers of the kind 'pixtral' are supported as Mistral's newer models have them \
                            (patches merged two by two, pictures resized as their own library does), not this file's"
                .into()));
        }
        // Mistral's file says whether the projector has biases (`adapter_bias`); this one's kind has none.
        if file.tensors.iter().any(|t| t.name.ends_with(".bias")) {
            return Err(bad("a 'pixtral' vision tower with biases is not supported yet".into()));
        }
        // Sizes no tower has are refused, so that the products of them below stay small, and before they are divided by.
        if patch_size == 0 || patch_size > 1024 || width > 1 << 16 || longest > 1 << 16 {
            return Err(bad(format!(
                "a vision tower of patches {patch_size}, width {width} and pictures of {longest}"
            )));
        }
        if heads == 0 || width % heads != 0 || (width / heads) % 4 != 0 {
            return Err(bad(format!("a vision tower of width {width} with {heads} heads cannot be run")));
        }
        let three = |key: &str| -> Result<[f32; 3]> {
            let values = meta.get(key).and_then(|v| v.as_array()).map(float_values).unwrap_or_default();
            <[f32; 3]>::try_from(values).map_err(|_| bad(format!("{key} of the projector file is not three numbers")))
        };
        let tensor = |name: &str, shape: &[usize]| -> Result<&CanonicalTensor> {
            let tensor = file.require_tensor(name)?;
            if tensor.shape.iter().map(|&d| d as usize).ne(shape.iter().copied()) {
                return Err(bad(format!("{name} has the shape {:?}, not {shape:?}", tensor.shape)));
            }
            Ok(tensor)
        };
        let values = |name: &str, shape: &[usize]| Matrix::new(tensor(name, shape)?.clone()).to_vec();
        let linear = |name: &str, rows: usize, cols: usize| -> Result<Matrix> {
            Ok(Matrix::new(tensor(&format!("{name}.weight"), &[rows, cols])?.clone()))
        };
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
            freq_base: real("clip.rope.freq_base").unwrap_or(10_000.0),
            out_width,
            longest,
            mean: three("clip.vision.image_mean")?,
            std: three("clip.vision.image_std")?,
            patch: {
                let kernel = tensor("v.patch_embd.weight", &[width, 3, patch_size, patch_size])?.clone();
                Matrix::new(CanonicalTensor {
                    shape: vec![width as u64, (3 * patch_size * patch_size) as u64],
                    ..kernel
                })
            },
            pre_norm: values("v.pre_ln.weight", &[width])?,
            blocks,
            merge_norm: values("mm.input_norm.weight", &[width])?,
            merger: linear("mm.patch_merger", width, merge * merge * width)?,
            project: [linear("mm.1", out_width, width)?, linear("mm.2", out_width, out_width)?],
            row_end: values("v.token_embd.img_break", &[out_width])?,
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

    /// The size a picture of `height` x `width` pixels is resized to: scaled down until its longer side is at most
    /// [`Tower::longest`] (each side to the nearest whole pixel, a half to the even one), then each side up to a multiple of
    /// 28. The publisher's own rule and the projector file's are the same one.
    // UPSTREAM llama.cpp b3c4781 tools/mtmd/mtmd-image.cpp mtmd_image_preprocessor_longest_edge::get_target_size
    fn size(&self, height: usize, width: usize) -> (usize, usize) {
        let block = self.patch_size * self.merge;
        let ratio = height.max(width) as f64 / self.longest as f64;
        let (height, width) = if ratio > 1.0 {
            let scaled = |edge: usize| ((edge as f64 / ratio).round_ties_even() as usize).max(1);
            (scaled(height), scaled(width))
        } else {
            (height, width)
        };
        (height.max(1).next_multiple_of(block), width.max(1).next_multiple_of(block))
    }

    /// The rows of merged patches a picture of `height` x `width` pixels gets, and the patches in a row.
    fn merged(&self, height: usize, width: usize) -> (usize, usize) {
        let block = self.patch_size * self.merge;
        let (height, width) = self.size(height, width);
        (height / block, width / block)
    }

    /// The embeddings a picture of `height` x `width` pixels gets, as one row of them: each row's, with one after every row
    /// but the last.
    pub fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        let (rows, cols) = self.merged(height, width);
        (1, rows * cols + rows - 1)
    }

    /// The picture as the tower reads it: resized ([`resize_cubic`]), then each value `(v / 255 - mean) / std`.
    pub fn preprocess(&self, image: &Image) -> Pixels {
        let (height, width) = self.size(image.height, image.width);
        // White behind a transparent picture, as the publisher's own preprocessing has it.
        let resized = resize_cubic(&image.over_white(), height, width);
        let mut values = vec![0.0f32; 3 * height * width];
        for (c, plane) in values.chunks_exact_mut(height * width).enumerate() {
            for (value, pixel) in plane.iter_mut().zip(resized.as_chunks::<3>().0) {
                *value = (pixel[c] / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        Pixels { height, width, values }
    }

    /// The embeddings of preprocessed pixels: the tower's blocks, the merger, and the end of each row.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for pixels whose sides are not multiples of the merged patch (28 pixels); a weight's own
    /// error if it cannot be read.
    pub fn embed(&self, pixels: &Pixels) -> Result<Embeddings> {
        let (ps, m) = (self.patch_size, self.merge);
        let block = ps * m;
        let whole = pixels.height.is_multiple_of(block) && pixels.width.is_multiple_of(block);
        if !whole || pixels.height == 0 || pixels.width == 0 {
            let detail = format!("an image of {} x {} pixels is not whole patches", pixels.width, pixels.height);
            return Err(Error::Unsupported { path: Default::default(), detail });
        }
        let (gh, gw) = (pixels.height / ps, pixels.width / ps);
        let n = gh * gw;
        // The patches, row by row, each [3, ps, ps] as one row.
        let patch_len = 3 * ps * ps;
        let mut patches = vec![0.0f32; n * patch_len];
        pool::global().for_each_chunk_mut(&mut patches, patch_len, |p, patch| {
            let (y, x) = (p / gw, p % gw);
            for (line, to) in patch.chunks_exact_mut(ps).enumerate() {
                let (c, i) = (line / ps, line % ps);
                let from = (c * pixels.height + y * ps + i) * pixels.width + x * ps;
                to.copy_from_slice(&pixels.values[from..from + ps]);
            }
        });
        let turns = self.turns(gh, gw);
        let merged = n / (m * m);
        // On the GPU for a picture of many patches, where there is one and it has the room; the same bits on either.
        #[cfg(gpu)]
        let from_gpu = match &self.gpu {
            Some(gpu) if n >= super::GPU_FROM_PATCHES => (self.on_gpu(gpu, &patches, &turns, gw))
                .inspect_err(|e| log::info!("the vision tower runs on the CPU ({e})"))
                .ok(),
            _ => None,
        };
        #[cfg(not(gpu))]
        let from_gpu = None;
        let h = match from_gpu {
            Some(h) => h,
            None => self.on_cpu(&patches, &turns, gw)?,
        };
        let (mh, mw) = (gh / m, gw / m);
        let mut values = Vec::with_capacity((merged + mh) * self.out_width);
        for (row, embeddings) in h.chunks_exact(mw * self.out_width).enumerate() {
            if row > 0 {
                values.extend_from_slice(&self.row_end);
            }
            values.extend_from_slice(embeddings);
        }
        Ok(Embeddings { rows: 1, cols: merged + mh - 1, width: self.out_width, values })
    }

    /// The patches' rows (a grid `gw` wide) through the tower to the merged patches' embeddings, `[n / 4, out_width]`.
    fn on_cpu(&self, patches: &[f32], turns: &[(f32, f32)], gw: usize) -> Result<Vec<f32>> {
        let width = self.width;
        let n = patches.len() / self.patch.cols();
        let mut x = kernels::linear(patches, n, &self.patch, None, None)?;
        kernels::rms_norm(&mut x, width, self.eps, &self.pre_norm);
        for layer in &self.blocks {
            let mut h = x.clone();
            kernels::rms_norm(&mut h, width, self.eps, &layer.norm1);
            let [q, k, v] = [&layer.q, &layer.k, &layer.v].map(|w| kernels::linear(&h, n, w, None, None));
            let attended = self.attention(&q?, &k?, &v?, turns);
            let o = kernels::linear(&attended, n, &layer.out, None, None)?;
            x.iter_mut().zip(&o).for_each(|(value, o)| *value += o);
            let mut h = x.clone();
            kernels::rms_norm(&mut h, width, self.eps, &layer.norm2);
            let mut g = kernels::linear(&h, n, &layer.gate, None, None)?;
            let u = kernels::linear(&h, n, &layer.up, None, None)?;
            kernels::swiglu(&mut g, &u);
            let f = kernels::linear(&g, n, &layer.down, None, None)?;
            x.iter_mut().zip(&f).for_each(|(value, f)| *value += f);
        }
        kernels::rms_norm(&mut x, width, self.eps, &self.merge_norm);
        let merged = n / (self.merge * self.merge);
        let h = kernels::linear(&self.woven(&x, gw), merged, &self.merger, None, None)?;
        let mut h = kernels::linear(&h, merged, &self.project[0], None, None)?;
        kernels::gelu_tanh(&mut h);
        kernels::linear(&h, merged, &self.project[1], None, None)
    }

    /// The merger's input: for each block of patches and each value of the width, that value of the block's four patches, row
    /// by row.
    fn woven(&self, x: &[f32], gw: usize) -> Vec<f32> {
        let (m, width) = (self.merge, self.width);
        let mw = gw / m;
        let mut woven = vec![0.0f32; x.len()];
        pool::global().for_each_chunk_mut(&mut woven, m * m * width, |t, group| {
            let (by, bx) = (t / mw, t % mw);
            for i in 0..m * m {
                let p = (by * m + i / m) * gw + bx * m + i % m;
                for (j, &value) in x[p * width..(p + 1) * width].iter().enumerate() {
                    group[j * m * m + i] = value;
                }
            }
        });
        woven
    }

    /// The cosine and sine each pair of a head's values turns by, `d / 2` pairs for each patch of a `gh` x `gw` grid: the
    /// first half of them by the patch's row, the others by its column.
    fn turns(&self, gh: usize, gw: usize) -> Vec<(f32, f32)> {
        let d = self.width / self.heads;
        let (half, quarter) = (d / 2, d / 4);
        // The 1-D frequencies base^(-2 i / d): the rows take those of even i, the columns those of odd i.
        let frequency =
            |i: usize| crate::kernels::math::pow64(f64::from(self.freq_base), -2.0 * i as f64 / d as f64) as f32;
        let mut turns = vec![(0.0f32, 0.0f32); gh * gw * half];
        for (p, turn) in turns.chunks_exact_mut(half).enumerate() {
            for (i, turn) in turn.iter_mut().enumerate() {
                let (place, which) = if i < quarter { (p / gw, 2 * i) } else { (p % gw, 2 * (i - quarter) + 1) };
                let (sin, cos) = crate::kernels::math::sin_cos((place as f64 * f64::from(frequency(which))) as f32);
                *turn = (cos, sin);
            }
        }
        turns
    }

    /// Attention of every patch over the whole picture: `q`, `k` and `v` are `[n, width]`; the result too, the heads side by
    /// side. Q's and K's pairs turn where they are, a value and the one beside it.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], turns: &[(f32, f32)]) -> Vec<f32> {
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
        patches: &[f32],
        turns: &[(f32, f32)],
        gw: usize,
    ) -> Result<Vec<f32>> {
        let (width, heads, patch_len) = (self.width, self.heads, self.patch.cols());
        let n = patches.len() / patch_len;
        let d = width / heads;
        let inner = self.blocks.first().map_or(0, |b| b.up.rows());
        use super::gpu::Of;
        let mut run = super::gpu::Run::new(gpu, self.fast);
        // All that is copied from the host but the weights, before the first kernel is queued.
        let upload = |values: &[f32]| -> Result<_> {
            let mut buffer = gpu.scratch(values.len())?;
            gpu.upload_f32(values, buffer.buffer_mut(), 0)?;
            Ok(buffer)
        };
        let norms =
            (self.blocks.iter()).map(|b| Ok([upload(&b.norm1)?, upload(&b.norm2)?])).collect::<Result<Vec<_>>>()?;
        let (pre_norm, merge_norm) = (upload(&self.pre_norm)?, upload(&self.merge_norm)?);
        let turned = upload(&turns.iter().flat_map(|&(c, s)| [c, s]).collect::<Vec<f32>>())?;
        let pixels = upload(patches)?;

        // Few buffers: the tower is as wide as a language model, and a photo is thousands of patches. The feed-forward, three
        // times as wide, takes the patches FFN_PATCHES at a time.
        let (mut state, mut h, mut work) = (run.buffer(n * width)?, run.buffer(n * width)?, run.buffer(n * width)?);
        let mut heads_of = run.heads(n, heads, d)?;
        let at_once = n.min(FFN_PATCHES);
        let (mut g, mut u) = (run.buffer(at_once * inner)?, run.buffer(at_once * inner)?);
        let divisor = (d as f32).sqrt();

        let last = [&self.merger, &self.project[0], &self.project[1]];
        let after = |block: usize| self.blocks.get(block).map_or(last.to_vec(), |b| b.matrices().to_vec());
        run.next_block(&[&self.patch])?;
        run.apply(0, (width, patch_len), (pixels.buffer(), 0), n, (h.buffer_mut(), 0))?;
        gpu.vision_rms_norm_to(h.buffer(), state.buffer_mut(), pre_norm.buffer(), n, width, self.eps)?;
        run.copy_ahead(&after(0));
        run.end_block()?;
        for (index, [norm1, norm2]) in norms.iter().enumerate() {
            run.next_block(&after(index))?;
            gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), norm1.buffer(), n, width, self.eps)?;
            for (i, which) in [Of::Queries, Of::Keys, Of::Values].into_iter().enumerate() {
                run.apply(i, (width, width), (h.buffer(), 0), n, (work.buffer_mut(), 0))?;
                // Q and K turn in parts of two values, a pair being two neighbours; V is only laid out.
                let turns = (i < 2).then(|| (turned.buffer(), 2));
                run.lay_out(&mut heads_of, which, (work.buffer(), width, 0), turns, n)?;
            }
            run.attend(&heads_of, n, divisor, work.buffer_mut())?;
            run.apply(3, (width, width), (work.buffer(), 0), n, (h.buffer_mut(), 0))?;
            gpu.vision_add(state.buffer_mut(), h.buffer(), n * width)?;
            gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), norm2.buffer(), n, width, self.eps)?;
            for first in (0..n).step_by(FFN_PATCHES) {
                let (m, at) = (FFN_PATCHES.min(n - first), first * width);
                run.apply(4, (inner, width), (h.buffer(), at), m, (g.buffer_mut(), 0))?;
                run.apply(5, (inner, width), (h.buffer(), at), m, (u.buffer_mut(), 0))?;
                gpu.gate(g.buffer_mut(), 0, u.buffer(), 0, m * inner, None)?;
                run.apply(6, (width, inner), (g.buffer(), 0), m, (work.buffer_mut(), at))?;
            }
            gpu.vision_add(state.buffer_mut(), work.buffer(), n * width)?;
            // The block is queued: while it runs, the copy.
            run.copy_ahead(&after(index + 1));
            run.end_block()?;
        }
        run.next_block(&last)?;
        gpu.vision_rms_norm_to(state.buffer(), h.buffer_mut(), merge_norm.buffer(), n, width, self.eps)?;
        let woven = self.woven(&run.download(h.buffer(), n * width)?, gw);
        gpu.upload_f32(&woven, work.buffer_mut(), 0)?;
        let (mm, merged, out) = (self.merge * self.merge, n / (self.merge * self.merge), self.out_width);
        run.apply(0, (width, mm * width), (work.buffer(), 0), merged, (h.buffer_mut(), 0))?;
        let (mut wide, mut done) = (run.buffer(merged * out)?, run.buffer(merged * out)?);
        run.apply(1, (out, width), (h.buffer(), 0), merged, (wide.buffer_mut(), 0))?;
        gpu.vision_gelu_tanh(wide.buffer_mut(), merged * out)?;
        run.apply(2, (out, out), (wide.buffer(), 0), merged, (done.buffer_mut(), 0))?;
        run.download(done.buffer(), merged * out)
    }
}

/// The patches a feed-forward takes at a time on the GPU ([`Tower::on_gpu`]).
#[cfg(gpu)]
const FFN_PATCHES: usize = 512;

/// The picture resized to `height` x `width` as OpenCV's `INTER_CUBIC` does it on floats: each new pixel from the 4 x 4
/// around its place, the picture's edge repeated outside it, with the cubic of a = -0.75; not smoothed first when made
/// smaller, and not cut to 0 ..= 255. Rows of (red, green, blue) values.
// UPSTREAM llama.cpp b3c4781 tools/mtmd/mtmd-image.cpp mtmd_image_f32::resize_bicubic_opencv
fn resize_cubic(image: &Image, height: usize, width: usize) -> Vec<f32> {
    if (height, width) == (image.height, image.width) {
        return image.rgb.iter().map(|&v| f32::from(v)).collect();
    }
    // For each new row or column: the four it reads, and their weights.
    let filters = |from: usize, to: usize| -> Vec<([usize; 4], [f32; 4])> {
        const A: f32 = -0.75;
        let scale = from as f64 / to as f64;
        (0..to)
            .map(|i| {
                let place = ((i as f64 + 0.5) * scale - 0.5) as f32;
                let base = place.floor();
                let x = place - base;
                let y = 1.0 - x;
                let at = |j: i64| (base as i64 + j - 1).clamp(0, from as i64 - 1) as usize;
                let w0 = A * x * y * y;
                let w1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
                let w2 = ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0;
                ([at(0), at(1), at(2), at(3)], [w0, w1, w2, 1.0 - w0 - w1 - w2])
            })
            .collect()
    };
    let (rows, cols) = (filters(image.height, height), filters(image.width, width));
    let mut out = vec![0.0f32; 3 * height * width];
    pool::global().for_each_chunk_mut(&mut out, 3 * width, |y, line| {
        let (from_rows, row_weights) = &rows[y];
        for (pixel, (from_cols, col_weights)) in line.as_chunks_mut::<3>().0.iter_mut().zip(&cols) {
            for (&row, &wr) in from_rows.iter().zip(row_weights) {
                for (&col, &wc) in from_cols.iter().zip(col_weights) {
                    let weight = wc * wr;
                    let from = &image.rgb[3 * (row * image.width + col)..][..3];
                    pixel.iter_mut().zip(from).for_each(|(sum, &v)| *sum += f32::from(v) * weight);
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture resized to its own size is itself; one of a single colour stays so at any size; and a doubled ramp keeps its
    /// order and its ends near the picture's (the cubic goes past them a little, which is not cut off).
    #[test]
    fn the_cubic_resize_keeps_what_it_should() {
        let picture = |height: usize, width: usize, rgb: Vec<u8>| Image { height, width, rgb, alpha: None };
        let ramp = picture(1, 4, [0u8, 80, 160, 240].iter().flat_map(|&v| [v; 3]).collect());
        assert_eq!(resize_cubic(&ramp, 1, 4)[..6], [0.0, 0.0, 0.0, 80.0, 80.0, 80.0]);
        let flat = picture(3, 5, vec![77; 45]);
        assert!(resize_cubic(&flat, 7, 2).iter().all(|v| (v - 77.0).abs() < 1e-3));
        let wide: Vec<f32> = resize_cubic(&ramp, 1, 8).as_chunks::<3>().0.iter().map(|p| p[0]).collect();
        assert!(wide.windows(2).all(|w| w[0] < w[1]), "{wide:?}");
        assert!(wide[0] < 0.0 && wide[0] > -20.0 && wide[7] > 240.0, "{wide:?}");
    }
}
