//! # Image input: from a picture to the embeddings a language model reads
//!
//! A model that takes images has a second network beside its language model, a *vision tower* with a
//! *projector*, which turns a picture into a row of embeddings. The language model reads them in the place of
//! token embeddings.
//!
//! ```text
//!   picture.png --decode--> Image (RGB, 8 bits) --preprocess--> pixels (f32) --tower + projector--> embeddings
//!                 [image]                         [resize]                      one module a kind of tower
//! ```
//!
//! The tower and projector come from a projector file (a GGUF file of its own)
//! or from the model's directory; each kind of tower has its own module, with its preprocessing, its graph, and
//! where its embeddings go.
//!
//! [`Projector`] is the whole of it for a caller: open the projector file, give it a picture, get embeddings.
//!
//! Towers so far: Qwen's ([`qwen3vl`], [`qwen25vl`]), Gemma 4's ([`gemma4v`]), Mistral's ([`pixtral`]) and Muse Glimmer's
//! ([`muse`]). They compute in the exact mode's arithmetic,
//! but for an NVIDIA GPU in a session of the fast mode ([`Projector::set_precision`]): the patch embedding and the merger or pooler on the CPU, and the blocks (nearly all the time, and
//! quadratic in the patches) on the GPU when the session is on one and the picture has [`GPU_FROM_PATCHES`] patches
//! or more, giving the CPU's bits (`kernels/cuda/graph/vision.rs`; [`Projector::set_gpu`]). Giving the embeddings to a
//! language model is the session's work (`session::Request::images`, `Model::forward_embeddings`). Not written
//! yet: audio.

use std::path::Path;

use crate::error::{Error, Result};
use crate::formats::policy::ReadOptions;

#[doc(hidden)]
pub mod directory;
pub use directory::has_tower;
#[doc(hidden)]
pub mod gemma4v;
#[cfg(gpu)]
mod gpu;
pub mod image;
#[doc(hidden)]
pub mod muse;
#[doc(hidden)]
pub mod pixtral;
#[doc(hidden)]
pub mod qwen25vl;
#[doc(hidden)]
pub mod qwen3vl;
#[doc(hidden)]
pub mod resize;

/// A picture as a tower reads it: three planes (red, green, blue) of `height` rows of `width` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Pixels {
    /// Rows.
    pub height: usize,
    /// Values in a row.
    pub width: usize,
    /// `3 * height * width` values, plane after plane.
    pub values: Vec<f32>,
}

/// What a tower makes of a picture: a grid of embeddings, one for each place a language model reads.
#[derive(Debug, Clone, PartialEq)]
pub struct Embeddings {
    /// Rows of the grid.
    pub rows: usize,
    /// Embeddings in a row.
    pub cols: usize,
    /// Values of an embedding: the language model's width.
    pub width: usize,
    /// `rows * cols` embeddings of `width` values, row after row: the order the language model reads them in.
    pub values: Vec<f32>,
}

/// A picture of at least this many patches has its tower's blocks run on the GPU, where there is one: below it the CPU is as quick,
/// as the GPU's copying of the weights takes the same time however small the picture. Measured 2026-12-26, milliseconds on the
/// CPU and the GPU: an RTX 5060 Ti with Qwen3-VL-8B's tower 185 and 200 at 48 patches, 380 and 214 at 100, 1,131 and 228 at
/// 280; an M6 with Qwen3.5-0.8B's 35 and 37 at 64, 191 and 68 at 280.
#[cfg(gpu)]
pub const GPU_FROM_PATCHES: usize = 64;

/// Whose rule decides the size a picture is resized to. The two references size pictures differently, and a
/// projector file does not carry its publisher's settings.
///
/// The rule follows where the image settings come from: with the publisher's directory, its
/// `preprocessor_config.json` as transformers applies it; with a projector file alone, the projector-file rule
/// ([`SizeRule::LlamaCpp`]), in which the file's `clip.vision.image_min_pixels` and `image_max_pixels` take the
/// place of its default limits when present.
///
/// A [`Projector`] opened from its file uses the projector-file rule; [`Projector::use_publisher_sizes`] and
/// [`Projector::set_size_rule`] change it, and a session does so for a model read from its publisher's directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SizeRule {
    /// The publisher's, as transformers applies it: Qwen's pixel limits (65,536 to 16,777,216), Gemma 4's
    /// number of embeddings (about 280 whatever the picture's size).
    Publisher,
    /// The projector-file rule: a picture keeps about its own size, within limits in embeddings (Qwen 8 to
    /// 4,096, Gemma 4 70 to 1,120).
    LlamaCpp,
}

/// The size the projector-file rule resizes a picture of `height` x `width` to: each side rounded
/// to a multiple of `align` (a half to the even multiple with `half_even`, else away from zero), the whole
/// scaled down to at most `max_pixels` or up to at least `min_pixels`. In 32-bit floats.
///
// UPSTREAM llama.cpp 7bcbc04fb tools/mtmd/mtmd-image.cpp 121-158.
pub(crate) fn llama_size(
    height: usize,
    width: usize,
    align: usize,
    min_pixels: usize,
    max_pixels: usize,
    half_even: bool,
) -> (usize, usize) {
    let f = align as f32;
    let round_by = |x: f32| {
        let q = x / f;
        (if half_even { q.round_ties_even() } else { q.round() }) as usize * align
    };
    let (h, w) = (height as f32, width as f32);
    let (mut h_bar, mut w_bar) = (round_by(h).max(align), round_by(w).max(align));
    if max_pixels > 0 && h_bar * w_bar > max_pixels {
        let beta = (h * w / max_pixels as f32).sqrt();
        h_bar = ((h / beta / f).floor() as usize * align).max(align);
        w_bar = ((w / beta / f).floor() as usize * align).max(align);
    } else if min_pixels > 0 && h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f32 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as usize * align;
        w_bar = (w * beta / f).ceil() as usize * align;
    }
    (h_bar, w_bar)
}

/// How a picture's embeddings are placed for the language model's rotary positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placing {
    /// On a grid (Qwen's): every embedding at the picture's first position in time, and at its own row and
    /// column; the picture takes as many positions as its longer side.
    Grid,
    /// In a line (Gemma 4's): each embedding the next ordinary position.
    Line,
}

/// A projector file's network: a vision tower and its projector. More kinds are added as they are written: a `match` on it
/// should have an arm for the others.
// To be `#[non_exhaustive]` at the next release that may break (0.6.1 added Muse).
#[derive(Debug)]
pub enum Projector {
    /// Qwen3-VL's and Qwen3.5's (`clip.projector_type` `qwen3vl_merger`).
    Qwen3Vl(Box<qwen3vl::Tower>),
    /// Qwen2.5-VL's (`clip.projector_type` `qwen2.5vl_merger`).
    Qwen25Vl(Box<qwen25vl::Tower>),
    /// Gemma 4's (`clip.vision.projector_type` `gemma4v`).
    Gemma4(Box<gemma4v::Tower>),
    /// Mistral's newer models', NemoChonk Nano's among them (`clip.projector_type` `pixtral`).
    Pixtral(Box<pixtral::Tower>),
    /// Muse Glimmer's (`clip.vision.projector_type` `muse-glimmer-1.5` or `muse-glimmer`).
    Muse(Box<muse::Tower>),
}

impl Projector {
    /// Opens a projector file, or a model directory that holds its own vision tower (`directory`: Qwen3.5, Gemma 4).
    ///
    /// A projector file is a GGUF file of its own, beside the language model's: `general.architecture` is `clip`,
    /// `general.type` is `mmproj`, and its `clip.*` keys name the kind of tower (`clip.projector_type`, or
    /// `clip.vision.projector_type` and `clip.audio.projector_type` when the file holds both encoders).
    ///
    /// # Errors
    ///
    /// The GGUF reader's; [`Error::Unsupported`] for a file that is no projector, or one whose kind of tower is
    /// not written here.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd-model.cpp mtmd_model_loader::load_hparams
    pub fn open(path: &Path) -> Result<Self> {
        // A model directory is its own projector: the converter's file made in memory (`directory`), sized by the
        // publisher's settings, which the directory holds.
        if path.is_dir() {
            let mut projector = Self::from_file(&directory::projector_file(path)?, path)?;
            projector.use_publisher_sizes(path);
            return Ok(projector);
        }
        let file = crate::formats::gguf::read_file(path, &ReadOptions::default())?;
        Self::from_file(&file, path)
    }

    /// The tower a projector file (or a directory's, made in memory) holds.
    fn from_file(file: &crate::canonical::CanonicalFile, path: &Path) -> Result<Self> {
        let bad = |detail: String| Error::Unsupported { path: path.to_path_buf(), detail };
        let text = |key: &str| file.metadata.get(key).and_then(|v| v.as_str());
        if text("general.architecture") != Some("clip") {
            return Err(bad("this is not a projector file (its general.architecture is not 'clip')".into()));
        }
        match text("clip.vision.projector_type").or_else(|| text("clip.projector_type")) {
            Some("qwen3vl_merger") => Ok(Self::Qwen3Vl(Box::new(qwen3vl::Tower::read(file)?))),
            Some("qwen2.5vl_merger") => Ok(Self::Qwen25Vl(Box::new(qwen25vl::Tower::read(file)?))),
            Some("gemma4v") => Ok(Self::Gemma4(Box::new(gemma4v::Tower::read(file)?))),
            Some("pixtral") => Ok(Self::Pixtral(Box::new(pixtral::Tower::read(file)?))),
            Some("muse-glimmer-1.5" | "muse-glimmer") => Ok(Self::Muse(Box::new(muse::Tower::read(file)?))),
            Some(other) => Err(bad(format!("vision towers of the kind '{other}' are not supported yet"))),
            None => Err(bad("the projector file does not say what kind it is (clip.projector_type)".into())),
        }
    }

    /// The width of the embeddings, which must be the language model's (the projector file's
    /// `clip.vision.projection_dim` must equal the language model's width).
    pub fn out_width(&self) -> usize {
        match self {
            Self::Qwen3Vl(tower) => tower.out_width(),
            Self::Qwen25Vl(tower) => tower.out_width(),
            Self::Gemma4(tower) => tower.out_width(),
            Self::Pixtral(tower) => tower.out_width(),
            Self::Muse(tower) => tower.out_width(),
        }
    }

    /// The text of the token a chat template writes where a picture goes; its one token is replaced by the
    /// picture's embeddings.
    ///
    /// Qwen's chat template writes `<|vision_start|><|image_pad|><|vision_end|>` for a picture. For Gemma 4,
    /// transformers' processor replaces the template's image token with the begin-of-image token `<|image>`, the
    /// image token once for each embedding, and the end-of-image token `<image|>`, and puts the embeddings in
    /// place of the image tokens.
    // UPSTREAM transformers v5.22.2 src/transformers/models/gemma4/processing_gemma4.py
    // Gemma4Processor.replace_image_token
    pub fn placeholder(&self) -> &'static str {
        match self {
            Self::Qwen3Vl(_) | Self::Qwen25Vl(_) => "<|image_pad|>",
            Self::Gemma4(_) => "<|image|>",
            Self::Pixtral(_) => "[IMG]",
            Self::Muse(_) => "<|patch|>",
        }
    }

    /// How this kind's embeddings are placed ([`Placing`]).
    pub fn placing(&self) -> Placing {
        match self {
            // Qwen2-VL's embeddings, as Qwen3-VL's: the one at merged row r, column c has the positions (pos_0,
            // pos_0 + r, pos_0 + c, 0), and the picture takes max(rows, cols) positions.
            // UPSTREAM llama.cpp f6d944f6d5d3 tools/mtmd/mtmd.cpp mtmd_image_tokens_get_decoder_pos,
            // mtmd_image_tokens_get_n_pos
            Self::Qwen3Vl(_) | Self::Qwen25Vl(_) => Placing::Grid,
            Self::Gemma4(_) | Self::Pixtral(_) | Self::Muse(_) => Placing::Line,
        }
    }

    /// The texts of the tokens that go before and after a picture's embeddings where the chat template does
    /// not write them itself: Gemma 4's begin and end of image, Mistral's end alone. Qwen's template writes its own.
    // UPSTREAM llama.cpp b3c4781 tools/mtmd/mtmd.cpp mtmd_context::init_vision (PIXTRAL)
    pub fn around(&self) -> (Option<&'static str>, Option<&'static str>) {
        match self {
            Self::Qwen3Vl(_) | Self::Qwen25Vl(_) => (None, None),
            Self::Gemma4(_) => (Some("<|image>"), Some("<image|>")),
            Self::Pixtral(_) => (None, Some("[IMG_END]")),
            Self::Muse(_) => (Some("<|image_start|>"), Some("<|image_end|>")),
        }
    }

    /// Has the tower's blocks run on `gpu` for a picture of many patches ([`GPU_FROM_PATCHES`]), the same bits as on
    /// the CPU; `None` runs them on the CPU. Where the GPU has no room or no kernel for the weights' format the blocks
    /// run on the CPU all the same.
    #[cfg(gpu)]
    pub fn set_gpu(&mut self, gpu: Option<std::sync::Arc<crate::kernels::gpu::Gpu>>) {
        match self {
            Self::Qwen3Vl(tower) => tower.set_gpu(gpu),
            Self::Qwen25Vl(tower) => tower.set_gpu(gpu),
            Self::Gemma4(tower) => tower.set_gpu(gpu),
            Self::Pixtral(tower) => tower.set_gpu(gpu),
            Self::Muse(tower) => tower.set_gpu(gpu),
        }
    }

    /// How the GPU of [`Projector::set_gpu`] computes: exactly (the default, the CPU's bits) or, on an NVIDIA GPU with the tensor
    /// cores for it (RTX 30 series on), in the fast mode, which computes the attention and the products with F16 weights on them,
    /// near the exact values. The CPU and Apple GPUs compute exactly in both.
    #[cfg(gpu)]
    pub fn set_precision(&mut self, precision: crate::model::Precision) {
        let fast = precision == crate::model::Precision::Fast;
        match self {
            Self::Qwen3Vl(tower) => tower.set_fast(fast),
            Self::Qwen25Vl(tower) => tower.set_fast(fast),
            Self::Gemma4(tower) => tower.set_fast(fast),
            Self::Pixtral(tower) => tower.set_fast(fast),
            Self::Muse(tower) => tower.set_fast(fast),
        }
    }

    /// Sizes pictures by `rule` from here on, with the rule's own defaults (the publisher's: Qwen3.5's limits,
    /// Gemma 4's 280 embeddings).
    pub fn set_size_rule(&mut self, rule: SizeRule) {
        match self {
            Self::Qwen3Vl(tower) => tower.set_size_rule(rule, None),
            Self::Qwen25Vl(tower) => tower.set_size_rule(rule, None),
            Self::Gemma4(tower) => tower.set_size_rule(rule, None),
            // Its one rule is both.
            Self::Pixtral(_) => {}
            Self::Muse(tower) => tower.set_size_rule(rule, None),
        }
    }

    /// Sizes pictures as the publisher's `directory` says, from here on: Qwen's `preprocessor_config.json`
    /// (`size.shortest_edge` and `size.longest_edge`, its limits in pixels), Gemma 4's `processor_config.json`
    /// (`image_processor.max_soft_tokens`). A directory without the file gives the publisher's defaults.
    pub fn use_publisher_sizes(&mut self, directory: &Path) {
        let read = |file: &str| -> Option<serde_json::Value> {
            serde_json::from_str(&std::fs::read_to_string(directory.join(file)).ok()?).ok()
        };
        let number = |value: &serde_json::Value| value.as_u64().map(|n| n as usize);
        match self {
            Self::Qwen3Vl(tower) => {
                let size = read("preprocessor_config.json").map(|config| config["size"].clone());
                let limits = size.and_then(|size| {
                    Some(qwen3vl::Limits {
                        min_pixels: number(&size["shortest_edge"])?,
                        max_pixels: number(&size["longest_edge"])?,
                    })
                });
                tower.set_size_rule(SizeRule::Publisher, limits);
            }
            // Qwen2.5-VL's preprocessor_config.json says min_pixels and max_pixels.
            Self::Qwen25Vl(tower) => {
                let config = read("preprocessor_config.json");
                let limits = config.and_then(|config| {
                    Some(qwen3vl::Limits {
                        min_pixels: number(&config["min_pixels"])?,
                        max_pixels: number(&config["max_pixels"])?,
                    })
                });
                tower.set_size_rule(SizeRule::Publisher, limits);
            }
            Self::Gemma4(tower) => {
                let tokens = (read("processor_config.json"))
                    .and_then(|config| number(&config["image_processor"]["max_soft_tokens"]));
                tower.set_size_rule(SizeRule::Publisher, tokens);
            }
            Self::Pixtral(_) => {}
            // Muse Glimmer's processor_config.json: max_image_tokens, beside or inside image_processor.
            Self::Muse(tower) => {
                let tokens = read("processor_config.json").and_then(|config| {
                    number(&config["image_processor"]["max_image_tokens"])
                        .or_else(|| number(&config["max_image_tokens"]))
                });
                tower.set_size_rule(SizeRule::Publisher, tokens);
            }
        }
    }

    /// Whose size rule pictures are resized by ([`SizeRule`]).
    pub fn size_rule(&self) -> SizeRule {
        match self {
            Self::Qwen3Vl(tower) => tower.size_rule(),
            Self::Qwen25Vl(tower) => tower.size_rule(),
            Self::Gemma4(tower) => tower.size_rule(),
            Self::Pixtral(_) => SizeRule::LlamaCpp,
            Self::Muse(tower) => tower.size_rule(),
        }
    }

    /// The grid of embeddings a picture gets (rows, then embeddings in a row), without computing them.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a picture the tower cannot take (Gemma 4: one too small or too narrow).
    pub fn grid(&self, image: &image::Image) -> Result<(usize, usize)> {
        match self {
            Self::Qwen3Vl(tower) => Ok(tower.grid(image.height, image.width)),
            Self::Qwen25Vl(tower) => Ok(tower.grid(image.height, image.width)),
            Self::Gemma4(tower) => tower.grid(image.height, image.width),
            Self::Pixtral(tower) => Ok(tower.grid(image.height, image.width)),
            Self::Muse(tower) => Ok(tower.grid(image.height, image.width)),
        }
    }

    /// The embeddings of a picture, resized by the projector's size rule.
    ///
    /// # Errors
    ///
    /// The tower's.
    pub fn embed(&self, image: &image::Image) -> Result<Embeddings> {
        // A picture is many patches at once: long jobs, on every thread of the pool (`kernels::pool`, "Two widths").
        crate::kernels::pool::wide(|| match self {
            Self::Qwen3Vl(tower) => tower.embed(&tower.preprocess(image)),
            Self::Qwen25Vl(tower) => tower.embed(&tower.preprocess(image)),
            Self::Gemma4(tower) => tower.embed(&tower.preprocess(image)?),
            Self::Pixtral(tower) => tower.embed(&tower.preprocess(image)),
            Self::Muse(tower) => tower.embed(&tower.preprocess(image)),
        })
    }
}

/// Rows of `heads * d` values (`row(p)` for each of `n` patches) laid out by head, `[heads][n][d]`, each head's
/// `d` values passed through `place(from, to, p)`.
///
/// A patch's query reads every key and value of its head; read in place (a head's 64 values of every row) they
/// would not stay in the processor's cache. The sums that follow are the same either way.
pub(crate) fn by_head<'a>(
    row: impl Fn(usize) -> &'a [f32],
    n: usize,
    heads: usize,
    d: usize,
    place: impl Fn(&[f32], &mut [f32], usize),
) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * n * d];
    for p in 0..n {
        let from = row(p);
        for head in 0..heads {
            place(&from[head * d..(head + 1) * d], &mut out[(head * n + p) * d..][..d], p);
        }
    }
    out
}

/// Attention of every patch over every patch, as every tower's blocks have it: for each head, a query's scores
/// with all keys (the defined dot product, divided by `divisor`), their softmax, and the weighted sum of the
/// values with it (`kernels::dot::weighted_sum`, a key's place its index). `q`, `k` and `v` are laid out by head
/// ([`by_head`]); the result is `[n, heads * d]`, the heads side by side.
pub(crate) fn attend(q: &[f32], k: &[f32], v: &[f32], n: usize, heads: usize, d: usize, divisor: f32) -> Vec<f32> {
    use crate::kernels::{self, dot, pool};
    let width = heads * d;
    let mut out = vec![0.0f32; n * width];
    pool::global().for_each_chunk_mut(&mut out, width, |query, row| {
        let mut scores = vec![0.0f32; n];
        let mut lanes = Vec::new();
        for head in 0..heads {
            let q = &q[(head * n + query) * d..][..d];
            let (keys, values) = (&k[head * n * d..][..n * d], &v[head * n * d..][..n * d]);
            for (score, key) in scores.iter_mut().zip(keys.chunks_exact(d)) {
                *score = dot::dot(q, key) / divisor;
            }
            kernels::softmax(&mut scores);
            let terms = scores.iter().zip(values.chunks_exact(d)).enumerate().map(|(key, (&w, value))| (key, w, value));
            dot::weighted_sum(&mut row[head * d..(head + 1) * d], terms, &mut lanes);
        }
    });
    out
}
