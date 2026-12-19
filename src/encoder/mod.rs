//! # BERT: an encoder that makes embeddings
//!
//! The BERT encoders, run for embeddings (XLM-RoBERTa, as in bge-m3, is `bert`'s graph, with its
//! position table already cut in the GGUF file and a Unigram vocabulary): every token's
//! embedding (token, token type 0 and learned position) layer-normalised, then blocks of bidirectional attention and
//! a GELU feed-forward, each followed by a residual add and a layer norm. There is no causal mask, no RoPE, no cache
//! and no output projection: the result is each token's final hidden state, which [`crate::embedding`] pools and
//! normalises (CLS then L2 for bge).
//!
//! ```text
//!   tokens -> token + type 0 + position -> layer norm -> n_layer x + q, k, v -> attention (every token sees every
//!                                                                  |   token) -> out -> + x -> layer norm
//!                                                                  + up -> gelu -> down -> + x -> layer norm -> rows
//! ```
//!
//! An [`Encoder`] has no chat: it is opened for embeddings alone, on the CPU (a model of 33 million parameters needs
//! no more). Everything is float32; the products are [`crate::kernels::linear`]'s.
//!
//! nomic-bert (nomic-embed-text-v1.5) is the same graph with no position table but NEOX RoPE on Q and K, one fused
//! Q, K, V projection, and a SiLU-gated feed-forward with no biases.

// UPSTREAM llama.cpp f6d944f6d5d3 src/models/bert.cpp llama_model_bert::load_arch_hparams, load_arch_tensors
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/bert.cpp llama_model_bert::graph::graph: the graph of all three kinds
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/nomic-bert.cpp llama_model_nomic_bert::load_arch_tensors
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/nomic-bert-moe.cpp llama_model_nomic_bert_moe::load_arch_tensors

#[doc(hidden)]
pub mod directory;
pub use directory::is_directory_encoder;

use std::path::{Path, PathBuf};

use crate::canonical::{CanonicalFile, TypedValue};
use crate::embedding::{self, Embedder, Pooling, Reranked};
use crate::error::{Error, Result};
use crate::formats::policy::ReadOptions;
use crate::kernels::{self, Matrix};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::gguf::GgufTokenizer;

/// A linear layer: weights and a bias.
#[derive(Debug, Clone)]
struct Linear {
    w: Matrix,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn apply(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        kernels::linear(x, n, &self.w, self.bias.as_deref(), None)
    }
}

/// A layer norm's weight and bias.
#[derive(Debug, Clone)]
struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct Block {
    /// Q, K and V separately, or one fused projection of 3 * n_embd rows.
    qkv: Qkv,
    out: Linear,
    out_norm: Norm,
    ffn: Ffn,
    layer_norm: Norm,
}

/// A block's feed-forward.
#[derive(Debug, Clone)]
enum Ffn {
    /// bert: `down(gelu(up(x)))`.
    Gelu { up: Linear, down: Linear },
    /// nomic-bert: `down(silu(gate(x)) * up(x))`.
    Gated { gate: Linear, up: Linear, down: Linear },
    /// nomic-bert-moe's expert blocks: each token takes `used` of the experts, each `down(gelu(up(x)))`, weighted by the
    /// router's softmax probability (not renormalised).
    Experts {
        router: Matrix,
        up: Matrix,
        down: Matrix,
        n_expert: usize,
        used: usize,
        n_ff: usize,
        /// The publisher's shared bias, added after the experts' weighted sum (only a directory has it).
        bias: Option<Vec<f32>>,
    },
}

/// Which graph a file has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Bert,
    NomicBert,
    NomicBertMoe,
}

impl Kind {
    fn of(file: &CanonicalFile) -> Option<Self> {
        match file.metadata.get("general.architecture").and_then(TypedValue::as_str) {
            Some("bert") => Some(Kind::Bert),
            Some("nomic-bert") => Some(Kind::NomicBert),
            Some("nomic-bert-moe") => Some(Kind::NomicBertMoe),
            _ => None,
        }
    }

    /// The prefix of the file's `{arch}.*` keys.
    fn name(self) -> &'static str {
        match self {
            Kind::Bert => "bert",
            Kind::NomicBert => "nomic-bert",
            Kind::NomicBertMoe => "nomic-bert-moe",
        }
    }
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
enum Qkv {
    Separate { q: Linear, k: Linear, v: Linear },
    Fused(Linear),
}

/// A BERT encoder read from a GGUF file.
#[derive(Debug)]
pub struct Encoder {
    path: PathBuf,
    name: String,
    kind: Kind,
    n_embd: usize,
    n_head: usize,
    n_ctx: usize,
    eps: f32,
    pooling: Pooling,
    tokenizer: Tokenizer,
    token_embd: Matrix,
    /// Row 0 of `token_types.weight`, added to every token (every token is given type 0).
    token_type: Option<Vec<f32>>,
    /// The learned position table (bert); nomic-bert has none and rotates Q and K instead.
    pos_embd: Option<Matrix>,
    /// nomic-bert's RoPE: the parameters and the rotated values of each head (the whole head).
    rope: Option<(kernels::RopeParams, usize)>,
    embd_norm: Norm,
    blocks: Vec<Block>,
    /// The classification head of rank pooling: `cls` (a dense layer with an activation) and `cls.output`; a reranker has
    /// at least the second.
    head: Head,
    /// Whether scores that the published model does not give are allowed ([`Encoder::allow_unpublished_scores`]).
    unpublished: bool,
    /// The exact GELU in place of the tanh form (a directory's request, for the publisher's model).
    exact_gelu: bool,
    /// `dense_2.weight`: sentence-transformers' Dense module after the pooling, `n_embd_out` rows of `n_embd`, no bias.
    dense_out: Option<Matrix>,
    /// The width of an embedding: `{arch}.embedding_length_out`, else `n_embd`.
    n_embd_out: usize,
}

/// The classification head of a BERT cross-encoder or reranker (`build_pooling`, rank).
#[derive(Debug, Clone, Default)]
struct Head {
    /// `cls.weight` and `cls.bias`: `n_embd` rows.
    dense: Option<Linear>,
    /// `classifier.activation`: what follows `dense` (tanh when the file says nothing).
    activation: Activation,
    /// `cls.output`: `n_cls_out` rows; the score is the first value.
    out: Option<Linear>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Activation {
    #[default]
    Tanh,
    Silu,
}

impl Encoder {
    /// Whether the GGUF file at `path` is one this module reads (`general.architecture` is `bert`, `nomic-bert` or `nomic-bert-moe`),
    /// without reading its tensors.
    pub fn is_encoder(file: &CanonicalFile) -> bool {
        Kind::of(file).is_some()
    }

    /// Opens a BERT model from a GGUF file, or from a Hugging Face model directory ([`directory`]).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a file that is not `bert`, a causal one, or one that holds no pooling it can use;
    /// [`Error::Malformed`] and [`Error::RuleViolation`] for a file whose keys or tensors do not make a valid
    /// model; read and tokenizer errors.
    pub fn open(path: &Path, read: &ReadOptions) -> Result<Self> {
        // A BERT model directory is read as the file the converter would make of it (`directory`).
        let file =
            if path.is_dir() { directory::encoder_file(path)? } else { crate::formats::gguf::read_file(path, read)? };
        Self::from_file(&file, path)
    }

    /// As [`Encoder::open`], from a file already read.
    ///
    /// # Errors
    ///
    /// As [`Encoder::open`].
    pub fn from_file(file: &CanonicalFile, path: &Path) -> Result<Self> {
        let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
        let unsupported = |detail: String| Error::Unsupported { path: path.to_path_buf(), detail };
        let kind = Kind::of(file).ok_or_else(|| {
            unsupported("this file is not a bert or nomic-bert model (its general.architecture)".into())
        })?;
        let prefix = kind.name();
        let rule = |detail: String| Error::RuleViolation {
            path: path.to_path_buf(),
            rule: &crate::rules::MODEL_HYPERPARAMETERS,
            detail,
        };
        let wrong_shape = |detail: String| Error::RuleViolation {
            path: path.to_path_buf(),
            rule: &crate::rules::MODEL_TENSOR_SHAPES,
            detail,
        };
        let key = |name: &str| format!("{prefix}.{name}");
        let uint = |name: &str| {
            file.metadata
                .get(&key(name))
                .and_then(TypedValue::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| malformed(format!("{prefix}.{name} is required but missing")))
        };
        let (n_embd, n_layer, n_head, n_ff) = (
            uint("embedding_length")?,
            uint("block_count")?,
            uint("attention.head_count")?,
            uint("feed_forward_length")?,
        );
        let n_ctx = uint("context_length")?;
        if n_head == 0 || !n_embd.is_multiple_of(n_head) {
            return Err(malformed(format!(
                "{prefix}.embedding_length {n_embd} is not a whole number of {n_head} heads"
            )));
        }
        // "the converter writes false; the graph below is non-causal".
        if file.metadata.get(&key("attention.causal")).and_then(TypedValue::as_bool) == Some(true) {
            return Err(unsupported(format!("a causal {prefix} file: a {prefix} encoder attends both ways")));
        }
        let eps = file
            .metadata
            .get(&key("attention.layer_norm_epsilon"))
            .and_then(TypedValue::as_f64)
            .ok_or_else(|| malformed(format!("{prefix}.attention.layer_norm_epsilon is required but missing")))?
            as f32;
        let pooling = file
            .metadata
            .get(&key("pooling_type"))
            .and_then(TypedValue::as_u64)
            .and_then(Pooling::from_gguf)
            .unwrap_or_default();
        // The token-type count is a tokenizer key, and llama.cpp's loader refuses 0.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bert.cpp llama_model_bert::load_arch_tensors
        let types = file.metadata.get("tokenizer.ggml.token_type_count").and_then(TypedValue::as_u64).unwrap_or(0);
        if types == 0 {
            return Err(rule("tokenizer.ggml.token_type_count is missing or 0".into()));
        }
        // nomic-bert: NEOX RoPE over the whole head (rope.dimension_count; "the whole head", asserted by the
        // converter), the base from rope.freq_base, scaled linearly at most.
        let rope = match kind {
            Kind::Bert => None,
            Kind::NomicBert | Kind::NomicBertMoe => {
                let d = n_embd / n_head;
                let n_rot = uint("rope.dimension_count").unwrap_or(d);
                if n_rot == 0 || n_rot > d || !n_rot.is_multiple_of(2) {
                    return Err(rule(format!("rope.dimension_count {n_rot} for heads of {d}")));
                }
                let scaling = file.metadata.get(&key("rope.scaling.type")).and_then(TypedValue::as_str);
                if matches!(scaling, Some("yarn" | "longrope")) {
                    return Err(unsupported(format!("nomic-bert with {} RoPE scaling", scaling.unwrap_or_default())));
                }
                let base = file.metadata.get(&key("rope.freq_base")).and_then(TypedValue::as_f64).unwrap_or(10000.0);
                let factor = file.metadata.get(&key("rope.scaling.factor")).and_then(TypedValue::as_f64).unwrap_or(1.0);
                let linear = !matches!(scaling, None | Some("none")) && factor > 0.0;
                let params = kernels::RopeParams {
                    freq_base: base as f32,
                    freq_scale: if linear { (1.0 / factor) as f32 } else { 1.0 },
                    ext_factor: 0.0,
                    attn_factor: 1.0,
                    beta_fast: crate::model::config::yarn_defaults::BETA_FAST,
                    beta_slow: crate::model::config::yarn_defaults::BETA_SLOW,
                    n_ctx_orig: n_ctx,
                };
                Some((params, n_rot))
            }
        };
        // A directory read for the publisher's model asks for its exact GELU and has its experts' bias.
        let exact_gelu = file.metadata.get("tenslib.encoder.gelu").and_then(TypedValue::as_str) == Some("exact");
        if kind == Kind::NomicBertMoe && !exact_gelu {
            // A file made by llama.cpp's converter lacks the experts' shared bias, so say how far off it is.
            log::warn!(
                "{}: a nomic-bert-moe GGUF file lacks the experts' shared bias, so the vectors are close to the \
                 publisher's but not the same (pooled cosine about 0.9996); open the model's directory for the publisher's",
                path.display()
            );
        }
        let gguf_tokenizer = GgufTokenizer::from_metadata(&file.metadata, path)?;
        let n_vocab = gguf_tokenizer.n_vocab();
        let tokenizer = Tokenizer::Gguf(Box::new(gguf_tokenizer));

        // A tensor of a listed shape: the stored one must be it, outer dimensions of size 1 aside.
        let tensor = |name: &str, shape: &[usize]| -> Result<Option<Matrix>> {
            let Some(t) = file.tensor(name) else { return Ok(None) };
            let unit_free = |s: &[u64]| -> Vec<u64> { s.iter().copied().skip_while(|&d| d == 1).collect() };
            let want: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            if unit_free(&t.shape) != unit_free(&want) {
                return Err(wrong_shape(format!("{name} has shape {:?}; a {prefix} model's is {want:?}", t.shape)));
            }
            Ok(Some(Matrix::new(t.clone())))
        };
        let need = |name: &str, shape: &[usize]| -> Result<Matrix> {
            tensor(name, shape)?
                .ok_or_else(|| Error::MissingTensor { path: path.to_path_buf(), name: name.to_string() })
        };
        let vector = |name: &str, len: usize| -> Result<Vec<f32>> { need(name, &[len])?.to_vec() };
        let optional_vector = |name: &str, len: usize| -> Result<Option<Vec<f32>>> {
            tensor(name, &[len])?.map(|m| m.to_vec()).transpose()
        };
        let linear = |role: &str, rows: usize, cols: usize| -> Result<Linear> {
            Ok(Linear {
                w: need(&format!("{role}.weight"), &[rows, cols])?,
                bias: optional_vector(&format!("{role}.bias"), rows)?,
            })
        };
        let norm = |role: &str| -> Result<Norm> {
            Ok(Norm {
                w: vector(&format!("{role}.weight"), n_embd)?,
                b: optional_vector(&format!("{role}.bias"), n_embd)?.unwrap_or_else(|| vec![0.0; n_embd]),
            })
        };
        let token_embd = need("token_embd.weight", &[n_vocab, n_embd])?;
        let token_type = match tensor("token_types.weight", &[types as usize, n_embd])? {
            Some(m) => {
                let mut row = Vec::new();
                m.row(0, &mut row)?;
                Some(row)
            }
            None => None,
        };
        // bert's learned absolute positions; nomic-bert has none.
        let pos_embd = match kind {
            Kind::Bert => Some(need("position_embd.weight", &[n_ctx, n_embd])?),
            Kind::NomicBert | Kind::NomicBertMoe => None,
        };
        let embd_norm = norm("token_embd_norm")?;
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = |role: &str| format!("blk.{il}.{role}");
            let qkv = if kind != Kind::Bert || file.tensor(&p("attn_qkv.weight")).is_some() {
                Qkv::Fused(linear(&p("attn_qkv"), 3 * n_embd, n_embd)?)
            } else {
                Qkv::Separate {
                    q: linear(&p("attn_q"), n_embd, n_embd)?,
                    k: linear(&p("attn_k"), n_embd, n_embd)?,
                    v: linear(&p("attn_v"), n_embd, n_embd)?,
                }
            };
            let ffn = match kind {
                Kind::Bert => {
                    Ffn::Gelu { up: linear(&p("ffn_up"), n_ff, n_embd)?, down: linear(&p("ffn_down"), n_embd, n_ff)? }
                }
                // A block with experts has ffn_gate_inp, ffn_up_exps and ffn_down_exps, the others ffn_up and
                // ffn_down; the blocks with `il % moe_every_n_layers == 1` have experts.
                Kind::NomicBertMoe if file.tensor(&p("ffn_gate_inp.weight")).is_some() => {
                    let (n_expert, used) = (uint("expert_count")?, uint("expert_used_count")?);
                    if used == 0 || used > n_expert {
                        return Err(rule(format!("expert_used_count {used} of {n_expert} experts")));
                    }
                    Ffn::Experts {
                        router: need(&p("ffn_gate_inp.weight"), &[n_expert, n_embd])?,
                        up: need(&p("ffn_up_exps.weight"), &[n_expert, n_ff, n_embd])?,
                        down: need(&p("ffn_down_exps.weight"), &[n_expert, n_embd, n_ff])?,
                        n_expert,
                        used,
                        n_ff,
                        bias: optional_vector(&p("ffn_exps.bias"), n_embd)?,
                    }
                }
                Kind::NomicBertMoe => {
                    Ffn::Gelu { up: linear(&p("ffn_up"), n_ff, n_embd)?, down: linear(&p("ffn_down"), n_embd, n_ff)? }
                }
                // Every nomic-bert block has ffn_gate; no biases are read.
                Kind::NomicBert => Ffn::Gated {
                    gate: linear(&p("ffn_gate"), n_ff, n_embd)?,
                    up: linear(&p("ffn_up"), n_ff, n_embd)?,
                    down: linear(&p("ffn_down"), n_embd, n_ff)?,
                },
            };
            blocks.push(Block {
                qkv,
                out: linear(&p("attn_output"), n_embd, n_embd)?,
                out_norm: norm(&p("attn_output_norm"))?,
                ffn,
                layer_norm: norm(&p("layer_output_norm"))?,
            });
        }
        let activation = match file.metadata.get(&key("classifier.activation")).and_then(TypedValue::as_str) {
            None | Some("tanh") => Activation::Tanh,
            Some("silu") => Activation::Silu,
            Some(other) => {
                return Err(unsupported(format!("classifier.activation {other:?} (tanh and silu are read)")));
            }
        };
        let head = Head {
            dense: match tensor("cls.weight", &[n_embd, n_embd])? {
                Some(w) => Some(Linear { w, bias: optional_vector("cls.bias", n_embd)? }),
                None => None,
            },
            activation,
            out: match file.tensor("cls.output.weight") {
                Some(t) => {
                    let rows = t.shape.first().copied().unwrap_or(0) as usize;
                    Some(linear("cls.output", rows, n_embd)?)
                }
                None => None,
            },
        };
        // A Dense module after the pooling (sentence-transformers' 2_Dense): needed when the embedding's width is another.
        // UPSTREAM llama.cpp a9d9b7e28652 src/llama-graph.cpp llm_graph_context::build_dense_out
        let n_embd_out =
            file.metadata.get(&key("embedding_length_out")).and_then(TypedValue::as_u64).map_or(n_embd, |v| v as usize);
        let dense_out = tensor("dense_2.weight", &[n_embd_out, n_embd])?;
        if dense_out.is_none() && n_embd_out != n_embd {
            return Err(Error::MissingTensor { path: path.to_path_buf(), name: "dense_2.weight".into() });
        }
        let name = file.metadata.get("general.name").and_then(TypedValue::as_str).unwrap_or(prefix).to_string();
        Ok(Encoder {
            path: path.to_path_buf(),
            name,
            kind,
            n_embd,
            n_head,
            n_ctx,
            eps,
            pooling,
            tokenizer,
            token_embd,
            token_type,
            pos_embd,
            rope,
            embd_norm,
            blocks,
            head,
            unpublished: false,
            exact_gelu,
            dense_out,
            n_embd_out,
        })
    }

    /// Whether this model scores a query and a document: its file has a classification head (`cls.output`).
    pub fn can_rerank(&self) -> bool {
        self.head.out.is_some()
    }

    /// Whether the scores rank as the published model's. A BERT sequence classifier's GGUF file from an older
    /// converter has `cls.output` and no `cls`: the converter dropped the pooler (`tanh(dense(CLS))`) that the
    /// published model applies before the classifier, so its scores rank documents in the opposite order. With
    /// `cls` the ranking is the published model's; the scores still differ from it because a document's tokens are
    /// given type 0 here, not 1.
    // The older converter: before llama.cpp f6d944f6d5d3, whose graph gives a document's tokens type 0 too.
    pub fn scores_are_published(&self) -> bool {
        self.head.dense.is_some() || self.head.out.is_none()
    }

    /// Lets a file whose scores are not the published model's ([`Encoder::scores_are_published`]) be used, to give
    /// its scores as they are: for checking against another implementation. Off by default, so that nobody ranks
    /// documents with such scores unawares.
    pub fn allow_unpublished_scores(&mut self, allow: bool) {
        self.unpublished = allow;
    }

    /// The tokens of a query and a document for scoring, `format_prompt_rerank`: each tokenised alone, no special
    /// tokens added and special-token text not parsed, joined as BOS (when `add_bos_token`), the query, EOS (else SEP)
    /// when `add_eos_token`, SEP when `add_sep_token`, the `document`, EOS when `add_eos_token`:
    /// `[CLS] query [SEP] document [SEP]` for a BERT vocabulary.
    ///
    /// # Errors
    ///
    /// Tokenizer errors, and [`Error::Unsupported`] for a vocabulary that is not a GGUF one.
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/server/server-common.cpp format_prompt_rerank
    pub fn rerank_tokens(&self, query: &str, document: &str) -> Result<Vec<u32>> {
        let Tokenizer::Gguf(t) = &self.tokenizer else {
            return Err(Error::Unsupported {
                path: self.path.clone(),
                detail: "reranking needs a GGUF vocabulary".into(),
            });
        };
        let mut out = Vec::new();
        if t.add_bos() {
            out.extend(t.bos());
        }
        out.extend(t.encode(query, false, false)?);
        if t.add_eos() {
            out.extend(t.eos().or(t.sep()));
        }
        if t.add_sep() {
            out.extend(t.sep());
        }
        out.extend(t.encode(document, false, false)?);
        if t.add_eos() {
            out.extend(t.eos());
        }
        Ok(out)
    }

    /// The score of one pair's `tokens`: the first value of rank pooling, the `[CLS]` row through `cls` and its activation
    /// (when the file has `cls`) and `cls.output`, returned as computed, without a sigmoid.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a model without a classification head, or whose scores are not the published model's
    /// (unless [`Encoder::allow_unpublished_scores`] allows them); the errors of [`Encoder::hidden_states`].
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_pooling (LLAMA_POOLING_TYPE_RANK)
    pub fn rank(&self, tokens: &[u32]) -> Result<f32> {
        let unsupported = |detail: String| Error::Unsupported { path: self.path.clone(), detail };
        let Some(out) = &self.head.out else {
            return Err(unsupported("this model has no classification head (cls.output): it does not rerank".into()));
        };
        if !self.scores_are_published() && !self.unpublished {
            return Err(unsupported(
                "this BERT sequence classifier has no pooler tensor (cls) in its file, made by an older converter: \
                 scored without it, documents rank in the opposite order to the published model. Convert it again \
                 with a converter that keeps the pooler, or open the model's directory"
                    .into(),
            ));
        }
        let hidden = self.hidden_states(tokens)?;
        let mut row = hidden[..self.n_embd].to_vec();
        if let Some(dense) = &self.head.dense {
            row = dense.apply(&row, 1)?;
            match self.head.activation {
                Activation::Tanh => row.iter_mut().for_each(|v| *v = kernels::math::tanh(*v)),
                Activation::Silu => kernels::silu(&mut row),
            }
        }
        Ok(out.apply(&row, 1)?[0])
    }

    /// Puts the encoder's weight matrices on the GPU `choice` names, so that the products of every block (the projections and the
    /// feed-forward) run there, in the very bits the CPU gives (the exact mode's products); the embedding tables, the layer norms,
    /// the attention and the pooling stay on the CPU. As many matrices as fit go, in the order they are used. Returns where it runs:
    /// `cpu`, or the GPU's name with the share on it.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when a GPU is asked for by number and this build has no GPU support; [`Error::Mem`] and the
    /// driver's errors when it cannot be used (for `Auto`, the CPU is used instead).
    pub fn place_on(&mut self, choice: crate::session::DeviceChoice) -> Result<String> {
        use crate::session::DeviceChoice;
        let ordinal = match choice {
            DeviceChoice::Cpu => return Ok("cpu".to_string()),
            DeviceChoice::Auto => 0,
            DeviceChoice::Cuda(ordinal) => ordinal,
            // An encoder's GPU code is NVIDIA's alone for now: on a Mac it runs on the CPU.
            DeviceChoice::Metal => return Ok("cpu".to_string()),
        };
        #[cfg(not(feature = "cuda"))]
        {
            match choice {
                DeviceChoice::Cuda(_) => Err(Error::Unsupported {
                    path: self.path.clone(),
                    detail: format!(
                        "cuda:{ordinal} was asked for, and this program was built without NVIDIA GPU support"
                    ),
                }),
                _ => Ok("cpu".to_string()),
            }
        }
        #[cfg(feature = "cuda")]
        {
            let gpu = match kernels::cuda::Gpu::open(ordinal) {
                Ok(gpu) => gpu,
                Err(_) if choice == DeviceChoice::Auto => return Ok("cpu".to_string()),
                Err(error) => return Err(error.into()),
            };
            let mut room = gpu.available_for_weights();
            let (mut placed, mut total) = (0usize, 0usize);
            let weight_bytes: u64 = self.matrices_mut().iter().map(|m| m.byte_len() as u64).sum();
            let keep_cached = kernels::file_stays_cached(weight_bytes);
            for matrix in self.matrices_mut() {
                total += 1;
                if (matrix.byte_len() as u64) <= room && matrix.place_on_gpu_cached(&gpu, keep_cached)? {
                    room = room.saturating_sub(matrix.byte_len() as u64);
                    placed += 1;
                }
            }
            Ok(format!("{} ({placed} of {total} weight matrices)", crate::kernels::cuda::device_id(gpu.ordinal())))
        }
    }

    /// The weight matrices of the blocks and the head, in the order they are used.
    #[cfg(feature = "cuda")]
    fn matrices_mut(&mut self) -> Vec<&mut Matrix> {
        let mut all: Vec<&mut Matrix> = Vec::new();
        for block in &mut self.blocks {
            match &mut block.qkv {
                Qkv::Separate { q, k, v } => all.extend([&mut q.w, &mut k.w, &mut v.w]),
                Qkv::Fused(f) => all.push(&mut f.w),
            }
            all.push(&mut block.out.w);
            match &mut block.ffn {
                Ffn::Gelu { up, down } => all.extend([&mut up.w, &mut down.w]),
                Ffn::Gated { gate, up, down } => all.extend([&mut gate.w, &mut up.w, &mut down.w]),
                // The experts stay on the CPU: a token reads two of eight experts' rows.
                Ffn::Experts { .. } => {}
            }
        }
        all.extend(self.head.dense.iter_mut().chain(self.head.out.iter_mut()).map(|l| &mut l.w));
        all
    }

    /// The architecture's name in the file: `bert` or `nomic-bert`.
    pub fn architecture(&self) -> &'static str {
        self.kind.name()
    }

    /// The model's name (`general.name`).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The file it was read from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The width of the hidden states.
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    /// The width of an embedding: the hidden states', or the Dense module's output when the file has one.
    pub fn embedding_width(&self) -> usize {
        self.n_embd_out
    }

    /// The tokenizer (WordPiece).
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// `layer_norm(x, w, b)` of each row, in place, in the order of tensmath's `ops::layer_norm_scaled`.
    fn layer_norm(&self, x: &mut [f32], norm: &Norm) {
        kernels::layer_norm_scaled(x, self.n_embd, self.eps, &norm.w, &norm.b);
    }

    /// Every token's hidden state after the last block: `n * n_embd` values.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for no tokens or more than the position table has rows, a token id outside the
    /// vocabulary, and the errors of the products.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        // A text is many tokens at once: long jobs, on every thread of the pool (`kernels::pool`, "Two widths").
        crate::kernels::pool::wide(|| self.hidden_states_of(tokens))
    }

    /// [`Self::hidden_states`], on the threads its caller chose.
    fn hidden_states_of(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let unsupported = |detail: String| Error::Unsupported { path: self.path.clone(), detail };
        let n = tokens.len();
        if n == 0 {
            return Err(unsupported("no tokens to run".into()));
        }
        if n > self.n_ctx {
            return Err(unsupported(format!(
                "the input ({n} tokens) is longer than the model's {} positions",
                self.n_ctx
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.token_embd.rows()) {
            return Err(unsupported(format!(
                "token id {t} is outside the vocabulary of {} tokens",
                self.token_embd.rows()
            )));
        }
        let d = self.n_embd;
        let mut x = kernels::rows(&self.token_embd, tokens)?;
        // The token type, row 0 for every token, then the position: `W(POS_EMBD)[pos] + x`.
        // UPSTREAM llama.cpp f6d944f6d5d3 src/models/bert.cpp llama_model_bert::graph::graph
        if let Some(kind) = &self.token_type {
            for row in x.chunks_exact_mut(d) {
                for (v, k) in row.iter_mut().zip(kind) {
                    *v += k;
                }
            }
        }
        // bert: the learned position, `W(POS_EMBD)[pos] + x`; nomic-bert rotates Q and K below.
        if let Some(table) = &self.pos_embd {
            let positions: Vec<u32> = (0..n as u32).collect();
            let pos = kernels::rows(table, &positions)?;
            for (v, p) in x.iter_mut().zip(&pos) {
                *v += p;
            }
        }
        self.layer_norm(&mut x, &self.embd_norm);
        for block in &self.blocks {
            let (q, k, v) = match &block.qkv {
                Qkv::Separate { q, k, v } => (q.apply(&x, n)?, k.apply(&x, n)?, v.apply(&x, n)?),
                Qkv::Fused(f) => {
                    let y = f.apply(&x, n)?;
                    let (mut q, mut k, mut v) =
                        (Vec::with_capacity(n * d), Vec::with_capacity(n * d), Vec::with_capacity(n * d));
                    for row in y.chunks_exact(3 * d) {
                        q.extend_from_slice(&row[..d]);
                        k.extend_from_slice(&row[d..2 * d]);
                        v.extend_from_slice(&row[2 * d..]);
                    }
                    (q, k, v)
                }
            };
            let (mut q, mut k) = (q, k);
            if let Some((params, n_rot)) = &self.rope {
                // NEOX RoPE of Q and K by position (ARCH-NOMIC-BERT, graph `rope(..., "NEOX", p)`).
                let positions: Vec<usize> = (0..n).collect();
                let table = kernels::rope_table(&positions, *n_rot, params, None);
                let d_head = d / self.n_head;
                kernels::rope_apply(&mut q, &table, self.n_head, d_head, *n_rot, true);
                kernels::rope_apply(&mut k, &table, self.n_head, d_head, *n_rot, true);
            }
            let a = block.out.apply(&self.attention(&q, &k, &v, n), n)?;
            for (xi, ai) in x.iter_mut().zip(&a) {
                *xi += ai;
            }
            self.layer_norm(&mut x, &block.out_norm);
            let f = match &block.ffn {
                Ffn::Gelu { up, down } => {
                    let mut f = up.apply(&x, n)?;
                    gelu(&mut f, self.exact_gelu);
                    down.apply(&f, n)?
                }
                Ffn::Gated { gate, up, down } => {
                    let mut g = gate.apply(&x, n)?;
                    kernels::swiglu(&mut g, &up.apply(&x, n)?);
                    down.apply(&g, n)?
                }
                Ffn::Experts { router, up, down, n_expert, used, n_ff, bias } => {
                    let mut f = Self::experts(self.exact_gelu, &x, n, (router, up, down), (*n_expert, *used, *n_ff))?;
                    // The publisher's bias, to every token, after the weighted sum.
                    if let Some(bias) = bias {
                        for row in f.chunks_exact_mut(d) {
                            for (v, b) in row.iter_mut().zip(bias) {
                                *v += b;
                            }
                        }
                    }
                    f
                }
            };
            for (xi, fi) in x.iter_mut().zip(&f) {
                *xi += fi;
            }
            self.layer_norm(&mut x, &block.layer_norm);
        }
        Ok(x)
    }

    /// nomic-bert-moe's expert block: the router's softmax over
    /// all the experts, the `used` with the largest probability (the lower index on equal ones), each token's
    /// weights those probabilities as they are, and each chosen expert `down(gelu(up(x)))` with the tanh GELU; the
    /// weighted outputs are added in the order the experts were chosen. A token's rows are those of the product of the
    /// token alone (`kernels::linear_rows`), so the grouping of tokens by expert changes no bits.
    ///
    /// The publisher's own model adds one more bias to the sum (`mlp.experts.bias`), which the converter drops; a GGUF
    /// file has none to add.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-graph.cpp llm_graph_context::build_moe_ffn
    fn experts(
        exact_gelu: bool,
        x: &[f32],
        n: usize,
        (router, up, down): (&Matrix, &Matrix, &Matrix),
        (n_expert, used, n_ff): (usize, usize, usize),
    ) -> Result<Vec<f32>> {
        let d = router.cols();
        let mut probs = kernels::linear_rows(x, n, router, 0, n_expert, None, None)?;
        let mut chosen = Vec::with_capacity(n * used);
        let mut weights = Vec::with_capacity(n * used);
        for p in probs.chunks_exact_mut(n_expert) {
            kernels::softmax(p);
            let mut order: Vec<usize> = (0..n_expert).collect();
            order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            for &e in &order[..used] {
                chosen.push(e);
                weights.push(p[e]);
            }
        }
        let mut out = vec![0.0f32; n * d];
        let mut outputs = vec![0.0f32; n * used * d];
        for e in 0..n_expert {
            let slots: Vec<usize> = (0..n * used).filter(|&i| chosen[i] == e).collect();
            if slots.is_empty() {
                continue;
            }
            let rows: Vec<f32> = slots.iter().flat_map(|&i| &x[i / used * d..(i / used + 1) * d]).copied().collect();
            let mut h = kernels::linear_rows(&rows, slots.len(), up, e * n_ff, n_ff, None, None)?;
            gelu(&mut h, exact_gelu);
            let y = kernels::linear_rows(&h, slots.len(), down, e * d, d, None, None)?;
            for (row, &i) in y.chunks_exact(d).zip(&slots) {
                outputs[i * d..(i + 1) * d].copy_from_slice(row);
            }
        }
        for t in 0..n {
            for slot in 0..used {
                let i = t * used + slot;
                for (o, y) in out[t * d..(t + 1) * d].iter_mut().zip(&outputs[i * d..(i + 1) * d]) {
                    *o += y * weights[i];
                }
            }
        }
        Ok(out)
    }

    /// Bidirectional attention: every token's query against every token's key (no mask), the scores scaled by
    /// `1 / sqrt(d)`, softmaxed, and the weighted sum of the values; heads side by side in the `n * n_embd` result.
    ///
    /// Each head's keys and values are laid out together first, so that a task (a head and a block of queries) reads
    /// them from the processor's cache: a task for one query, which met every head's rows a stride apart, took five
    /// times as long. The dot product is eight running sums added in a fixed order (the same bits whatever the
    /// processor), the weighted sum adds the values in key order.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], n: usize) -> Vec<f32> {
        const BLOCK: usize = 32;
        let (heads, d) = (self.n_head, self.n_embd / self.n_head);
        let width = self.n_embd;
        let scale = 1.0 / (d as f32).sqrt();
        // [head][token][d]
        let by_head = |x: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; heads * n * d];
            for (t, row) in x.chunks_exact(width).enumerate() {
                for h in 0..heads {
                    out[(h * n + t) * d..(h * n + t + 1) * d].copy_from_slice(&row[h * d..(h + 1) * d]);
                }
            }
            out
        };
        let (qh, kh, vh) = (by_head(q), by_head(k), by_head(v));
        let blocks = n.div_ceil(BLOCK);
        // The result by head and query, padded to whole blocks: a task owns one block's rows of one head.
        let mut result = vec![0.0f32; heads * blocks * BLOCK * d];
        kernels::pool::global().for_each_chunk_mut(&mut result, BLOCK * d, |task, rows| {
            let (h, block) = (task / blocks, task % blocks);
            let keys = &kh[h * n * d..(h + 1) * n * d];
            let values = &vh[h * n * d..(h + 1) * n * d];
            let mut scores = vec![0.0f32; n];
            for (r, row) in rows.chunks_exact_mut(d).enumerate() {
                let i = block * BLOCK + r;
                if i >= n {
                    break;
                }
                let query = &qh[(h * n + i) * d..(h * n + i + 1) * d];
                for (s, key) in scores.iter_mut().zip(keys.chunks_exact(d)) {
                    *s = dot8(query, key) * scale;
                }
                kernels::softmax(&mut scores);
                for (&w, value) in scores.iter().zip(values.chunks_exact(d)) {
                    for (acc, vv) in row.iter_mut().zip(value) {
                        *acc += w * vv;
                    }
                }
            }
        });
        let mut out = vec![0.0f32; n * width];
        for h in 0..heads {
            for i in 0..n {
                let from = (h * blocks * BLOCK + i) * d;
                out[i * width + h * d..i * width + (h + 1) * d].copy_from_slice(&result[from..from + d]);
            }
        }
        out
    }
}

/// The dot product of two vectors of equal length as eight running sums over interleaved values, added in a fixed order,
/// then the values past a multiple of eight: the same bits on every processor, and fast where the compiler can use
/// vectors (it cannot reorder a sum of one lane).
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let ((wa, ra), (wb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in wa.iter().zip(wb) {
        for l in 0..8 {
            lanes[l] += x[l] * y[l];
        }
    }
    let mut sum = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    for (x, y) in ra.iter().zip(rb) {
        sum += x * y;
    }
    sum
}

/// The feed-forward's GELU in place: the tanh form (the default), or the exact one of the publisher's
/// model for a directory that asks for it (`tenslib.encoder.gelu`). Both are tensmath's (`ops::gelu_tanh`, `gelu_erf`).
fn gelu(x: &mut [f32], exact: bool) {
    if exact { kernels::gelu_erf(x) } else { kernels::gelu_tanh(x) }
}

impl Embedder for Encoder {
    fn pooling(&self) -> Pooling {
        self.pooling
    }

    fn embedding_tokens(&self, text: &str) -> Result<Vec<u32>> {
        self.tokenizer.encode(text, true, true)
    }

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    fn set_pooling(&mut self, pooling: Pooling) {
        self.pooling = pooling;
    }

    fn rerank(&mut self, query: &str, documents: &[String]) -> Result<Reranked> {
        let mut scores = Vec::with_capacity(documents.len());
        let mut tokens = 0;
        for document in documents {
            let ids = self.rerank_tokens(query, document)?;
            tokens += ids.len();
            scores.push(self.rank(&ids)?);
        }
        Ok(Reranked { scores, tokens })
    }

    fn embed(&mut self, tokens: &[u32], normalize: i32) -> Result<Vec<f32>> {
        let unsupported = |detail: String| Error::Unsupported { path: self.path.clone(), detail };
        let d = self.n_embd;
        let n = tokens.len();
        let hidden = self.hidden_states(tokens)?;
        let mut pooled = match self.pooling {
            Pooling::Cls => hidden[..d].to_vec(),
            Pooling::Last => hidden[(n - 1) * d..].to_vec(),
            Pooling::Mean => {
                let weight = 1.0 / n as f32;
                let mut sum = vec![0.0f32; d];
                for row in hidden.chunks_exact(d) {
                    for (s, v) in sum.iter_mut().zip(row) {
                        *s += v * weight;
                    }
                }
                sum
            }
            other => {
                return Err(unsupported(format!(
                    "this model's pooling is {}: it gives no single vector",
                    other.name()
                )));
            }
        };
        if let Some(w) = &self.dense_out {
            pooled = kernels::linear(&pooled, 1, w, None, None)?;
        }
        embedding::normalize(&mut pooled, normalize)?;
        Ok(pooled)
    }
}

#[cfg(test)]
mod tests {
    use super::{Encoder, dot8};
    use crate::canonical::{CanonicalTensor, Metadata, TensorData};
    use crate::kernels::Matrix;

    /// A float32 matrix of `shape` (outermost first) holding `values`.
    fn matrix(shape: &[u64], values: &[f32]) -> Matrix {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Matrix::new(CanonicalTensor {
            name: "t".into(),
            dtype: crate::dtype::DTypeId::Float32,
            shape: shape.to_vec(),
            data: TensorData::from_bytes(&bytes).unwrap(),
            attrs: Metadata::new(),
        })
    }

    /// nomic-bert-moe's block: the router's softmax over all the experts, the best `used` with
    /// their probabilities as the weights (not renormalised), each expert `down(gelu(up(x)))`, the lower index first on
    /// equal probabilities. Two experts of width 1 on a width-2 input: expert 0 doubles the first value, expert 1 passes
    /// the second; a router that prefers expert 1 by `ln 3`, so the probabilities are 1/4 and 3/4.
    #[test]
    fn the_expert_block_weights_experts_by_the_routers_probabilities() {
        let router = matrix(&[2, 2], &[0.0, 0.0, 0.0, 3.0f32.ln()]);
        // up: [expert, row, column] = e0: [[1, 0]], e1: [[0, 1]]; down: e0: [[1], [0]], e1: [[0], [1]] ([expert, out, in]).
        let up = matrix(&[2, 1, 2], &[1.0, 0.0, 0.0, 1.0]);
        let down = matrix(&[2, 2, 1], &[1.0, 0.0, 0.0, 1.0]);
        let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh());
        let x = [2.0f32, 1.0];
        // Both experts used: out = 1/4 * [gelu(2), 0] + 3/4 * [0, gelu(1)].
        let both = Encoder::experts(false, &x, 1, (&router, &up, &down), (2, 2, 1)).unwrap();
        assert!((both[0] - 0.25 * gelu(2.0)).abs() < 1e-5, "{both:?}");
        assert!((both[1] - 0.75 * gelu(1.0)).abs() < 1e-5, "{both:?}");
        // Only the best used: expert 1 alone, with its weight 3/4 and not 1.
        let best = Encoder::experts(false, &x, 1, (&router, &up, &down), (2, 1, 1)).unwrap();
        assert!(best[0].abs() < 1e-7 && (best[1] - 0.75 * gelu(1.0)).abs() < 1e-5, "{best:?}");
    }

    /// The eight lanes and the tail: the sum of a vector with every length from 0 to 40 against the same values added in
    /// double precision, and the same bits on repeating.
    #[test]
    fn the_dot_product_adds_what_it_should() {
        let a: Vec<f32> = (0..40).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..40).map(|i| (i as f32 * 0.11).cos()).collect();
        for len in 0..=40 {
            let want: f64 = a[..len].iter().zip(&b[..len]).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            let got = dot8(&a[..len], &b[..len]);
            assert!((f64::from(got) - want).abs() < 1e-5, "{len}: {got} against {want}");
            assert_eq!(got.to_bits(), dot8(&a[..len], &b[..len]).to_bits());
        }
        assert_eq!(dot8(&[], &[]), 0.0);
    }
}
