//! # Hugging Face checkpoints, described in GGUF terms
//!
//! tenslib's model code ([`crate::model`]) describes a model in GGUF's terms: GGUF metadata keys
//! (`llama.block_count`) and GGUF tensor names (`blk.0.attn_q.weight`). A Hugging Face directory holds the same
//! model under other names (`num_hidden_layers`, `model.layers.0.self_attn.q_proj.weight`), and for the llama
//! architecture with the rows of two weights in another order.
//!
//! This module takes the step between the two as the GGUF converter (`convert_hf_to_gguf.py`) takes it, but in
//! memory, so that one model builder serves both kinds of file:
//!
//! ```text
//!   config.json --> config_dict()  the dict the converter reads: config.json plus the defaults
//!        |                         transformers would add
//!        v
//!   gguf_metadata()                {arch}.block_count, {arch}.attention.head_count, ...
//!                                  (the converter's common keys, then the class's own keys)
//!
//!   *.safetensors --> names        filters, then the per-architecture name table
//!        |            values       llama: the Q and K rows are reordered
//!        |                         gemma3: 1 is added to every norm weight
//!        |            extra        llama: rope_freqs.weight; phi3: the two rope_factors tensors,
//!        |                         computed from config.json
//!        v
//!   CanonicalFile with GGUF names and keys --> crate::model::Model::from_canonical
//! ```
//!
//! Nothing is written to disk and the weights are not copied, apart from the reordered Q and K tensors
//! of a llama checkpoint and the norm weights of a gemma3 one. Tensors keep their stored dtype (F32, F16
//! or BF16); converting them to another dtype, as the converter does for its output file, is not needed
//! to run the model.
//!
//! The tables this follows (which config keys become which GGUF keys, the tensor names, and the defaults of
//! transformers' config classes) are generated into [`crate::generated::hf_convert`].
//!
//! LFM2-MoE, Qwen 3.5 (dense and MoE) and Gemma 4 are renamed by hand-checked tables of their own, with their
//! value changes (v_reorder, plus_one, neg_exp, squeeze, trim_vocab, gate_half, up_half), not by the generic
//! name table, which does not hold their checkpoints' names. v_reorder is Qwen 3.5's linear-attention V-head
//! reorder, for the checkpoints with more value heads than key heads (4B and larger). Experts stored one tensor
//! each (LFM2-MoE, the MTP layer of Qwen 3.5 MoE) are stacked into one tensor per block, and Qwen 3.5 MoE's
//! fused gate and up experts are split in two; both copy the expert weights into memory once.
//!
//! ## Not covered
//!
//! - Converter classes other than LlamaModel, Qwen2Model, Qwen3Model, Gemma3Model, Phi3MiniModel,
//!   LFM2Model, LFM2MoeModel, Qwen3_5TextModel, Qwen3_5MoeTextModel, Gemma4Model, Spark2_5Model,
//!   GraniteModel, SmolLM3Model, LFM3Model, K2HorizonModel, MellumModel, FlintModel and BailingMoeV3Model, and
//!   registered `model_type`s other than llama, mistral, qwen2, qwen3, gemma3_text, phi3, granite, smollm3, lfm2,
//!   lfm2_moe, qwen3_5_text, qwen3_5_moe_text, gemma4_text, mellum and flint (with the composites qwen3_5,
//!   qwen3_5_moe and gemma4). The lfm2, qwen3_5, gemma4, mellum and flint types take the defaults of
//!   transformers 5, under which their directories are converted. A `model_type` neither transformers version
//!   registers (spark2_5, lfm3 and k2_horizon, whose directories name their own config classes) is read from
//!   config.json unchanged, as the converter does when transformers cannot load the config; so is
//!   bailing_hybrid (Ling 3.0), which only transformers 4.57.6 converts and does not register.
//! - What the six newest classes write for checkpoints no published model has, refused before the weights
//!   are read: LFM3's vision and audio checkpoints (a nested text config), Granite 4 Vision's
//!   `deepstack_mapping`, K2-Horizon's experts and value experts, Mellum's MTP blocks, and a flint router bias
//!   kept by `router_expert_bias`, for which the flint name table has no row. Refused as well: a config.json
//!   without `model_type`, and a mistral one with `layer_types`, which transformers reads as ministral.
//!   PhiMoeModel (Phi-3.5 MoE) is another architecture. Gemma 3 with a vision tower has a composite config and
//!   is refused with the other composite configs.
//! - Composite configs other than qwen3_5, qwen3_5_moe and gemma4 (a `text_config`, or one of the five
//!   keys the converter renames to it). For those three the text config is completed and merged over the top
//!   level.
//! - Qwen3 rerankers and Qwen3 checkpoints with a `linear.weight` output projection: the converter writes
//!   them, this reader refuses them.
//! - EAGLE-3 draft models and checkpoints with `block_sparse_moe.experts` tensors, which LlamaModel converts
//!   by paths not followed here, and quantised checkpoints (`quantization_config`), which the converter
//!   dequantises in a hook that is not followed here.
//! - Keys the loaders do not read: `attention.causal`, `attention.layer_norm_epsilon`, `rope.freq_base_swa`
//!   (written for gemma3, gemma4, spark2_5, lfm3 and mellum, whose loaders read it), the expert group keys,
//!   the pooling and classifier keys, and the `general.*` and `tokenizer.*` keys. The tokenizer is read
//!   from its own files ([`crate::tokenizer::hf`]).
//! - The derived `layer_types` list of qwen2 and qwen3 configs. No key written here depends on it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

mod arch_keys;
mod engram;
mod inkling;
mod names;
mod rope;
mod tensors;
mod vocab;
pub use arch_keys::Phi3RopeFactors;
pub use arch_keys::gemma4_rope_freqs;
pub use arch_keys::lfm3_rope_freqs;
pub use arch_keys::phi3_rope_factors;
use arch_keys::*;
pub use names::NameMap;
pub use names::Renamed;
pub use names::permute_rows;
use names::*;
pub use rope::llama3_rope_freqs;
use rope::*;
use tensors::*;
pub use vocab::tokenizer_keys;

use serde_json::{Map, Value};

use super::config::Architecture;
use crate::canonical::{CanonicalFile, CanonicalTensor, Metadata, Provenance, TensorData, TypedValue, Warning};
use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::formats::hf_dir::{HfDirectory, ShardedWeights};
use crate::formats::policy::ReadOptions;
use crate::generated::hf_convert::{
    HF_ARCHITECTURES, HF_COMPOSITES_5, HF_CONFIG_COMMON, HF_CONFIG_COMMON_5, HF_CONFIG_DEFAULTS, HF_CONFIG_DEFAULTS_5,
    HF_DEFAULTS_TRANSFORMERS_5_VERSION, HF_DEFAULTS_TRANSFORMERS_VERSION, HF_DROP_SUFFIXES, HF_HAND_TABLES,
    HF_LOOKUP_SUFFIXES, HF_REGISTERED_MODEL_TYPES, HF_REGISTERED_MODEL_TYPES_5, HF_TENSOR_NAMES, HfHandRow,
};

/// The format name used in messages and as the provenance of the converted file.
const FORMAT: &str = "hf-checkpoint";

/// The GGUF name of the tensor the converter computes for llama3 RoPE.
const ROPE_FREQS: &str = "rope_freqs.weight";
/// The GGUF names of the two tensors the converter writes for a Phi config with RoPE factor lists.
const ROPE_FACTORS_LONG: &str = "rope_factors_long.weight";
const ROPE_FACTORS_SHORT: &str = "rope_factors_short.weight";

/// A Hugging Face checkpoint after the conversion step: ready for [`crate::model::Model`].
#[derive(Debug, Clone)]
pub struct HfCheckpoint {
    /// The tensors under their GGUF names, with the `{arch}.*` metadata keys. Its provenance carries
    /// the warnings of the conversion and of every shard read.
    pub file: CanonicalFile,
    /// The config dict the keys were derived from (config.json with transformers' defaults).
    pub config: Map<String, Value>,
    /// `vocab_size` of the config: the number of rows of the embedding.
    pub n_vocab: usize,
}

impl HfCheckpoint {
    /// Reads the weights of `dir` and converts names, keys and (llama) Q/K rows.
    ///
    /// # Errors
    ///
    /// - Errors of [`HfDirectory::read_weights`], [`config_dict`] and [`gguf_metadata`].
    /// - [`Error::Unsupported`] for the checkpoints listed under "Not covered" in the module
    ///   documentation, and for a tensor the architecture's name table does not list.
    /// - [`Error::Malformed`] when two tensors get the same GGUF name, or a Q or K tensor cannot be
    ///   split into heads.
    pub fn load(dir: &HfDirectory, options: &ReadOptions) -> Result<Self> {
        Self::load_inner(dir, dir.read_weights(options)?)
    }

    /// [`load`](Self::load) for planning a conversion: every tensor's name, shape and dtype are as `load` gives them,
    /// but the tensors made by stacking or splitting experts (the steps that copy whole experts' weights) hold zeros,
    /// so that a large mixture is planned without reading or copying its experts. Their bytes must not be used.
    ///
    /// # Errors
    ///
    /// As [`load`](Self::load).
    pub fn load_shapes(dir: &HfDirectory, options: &ReadOptions) -> Result<Self> {
        Self::load_weights_shapes(dir, dir.read_weights(options)?)
    }

    /// [`load_shapes`](Self::load_shapes) with the directory's weights as the caller has them.
    pub(crate) fn load_weights_shapes(dir: &HfDirectory, weights: ShardedWeights) -> Result<Self> {
        let _shapes = tensors::ShapesOnly::set();
        Self::load_inner(dir, weights)
    }

    fn load_inner(dir: &HfDirectory, weights: ShardedWeights) -> Result<Self> {
        let config_path = dir.root.join("config.json");
        let (config, converter, mut warnings) = config_dict(&dir.config, &config_path)?;
        let mut metadata = gguf_metadata(&config, &converter, &config_path)?;
        let n_vocab = config
            .get("vocab_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| malformed(&config_path, "vocab_size is missing or not a number".into()))?
            as usize;
        // These classes' set_gguf_parameters also write the pooling a sentence-transformers directory names
        // (Qwen3-Embedding); Qwen3Model and Qwen3VLTextModel inherit Qwen2Model's.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2Model.set_gguf_parameters
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3_5TextModel.set_gguf_parameters
        if matches!(converter.class, "Qwen2Model" | "Qwen3Model" | "Qwen3_5TextModel" | "Qwen3VLTextModel")
            && let Some(pooling) = sentence_transformers_pooling(&dir.root)?
        {
            metadata.insert(format!("{}.pooling_type", converter.arch.name()), TypedValue::U32(pooling));
        }
        // A Qwen3 reranker gets the rank pooling, the labels yes and no, and a chat template named rerank.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3Model.set_gguf_parameters
        if converter.class == "Qwen3Model" && tensors::qwen3_is_reranker(&dir.root, &config, &converter)? {
            let arch = converter.arch.name();
            metadata.insert(format!("{arch}.pooling_type"), TypedValue::U32(4));
            metadata.insert(
                format!("{arch}.classifier.output_labels"),
                TypedValue::Array(crate::canonical::ArrayValue::String(vec!["yes".into(), "no".into()])),
            );
            metadata.insert(
                "tokenizer.chat_template.rerank".into(),
                TypedValue::String(tensors::QWEN3_RERANK_TEMPLATE.into()),
            );
        }
        let mut tensors = convert_tensors(
            &dir.root,
            &weights.tensors().collect::<Vec<_>>(),
            &config,
            &converter,
            &Default::default(),
        )?;
        // Some tensors of the converted file are computed from config.json rather than taken from the checkpoint.
        // LlamaModel and its subclasses add rope_freqs.weight for llama3 RoPE scaling; a checkpoint that already
        // holds a tensor of that name would give the file two, so it is refused.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.generate_extra_tensors
        if converter.follows_llama_model()
            && let Some(factors) = llama3_rope_freqs(&config, &config_path)?
        {
            if tensors.iter().any(|tensor| tensor.name == ROPE_FREQS) {
                return Err(malformed(
                    &dir.root,
                    format!("the checkpoint already has a tensor that becomes {ROPE_FREQS}"),
                ));
            }
            tensors.push(generated_tensor(ROPE_FREQS, &factors)?);
        }
        // Phi3MiniModel computes the long and short RoPE factor tensors from config.json, and with them the
        // rope.scaling.attn_factor key.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/phi.py Phi3MiniModel.generate_extra_tensors
        if converter.class == "Phi3MiniModel"
            && let Some(factors) = phi3_rope_factors(&config, &config_path)?
        {
            for name in [ROPE_FACTORS_LONG, ROPE_FACTORS_SHORT] {
                if tensors.iter().any(|tensor| tensor.name == name) {
                    return Err(malformed(
                        &dir.root,
                        format!("the checkpoint already has a tensor that becomes {name}"),
                    ));
                }
            }
            tensors.push(generated_tensor(ROPE_FACTORS_LONG, &factors.long)?);
            tensors.push(generated_tensor(ROPE_FACTORS_SHORT, &factors.short)?);
            metadata.insert("phi3.rope.scaling.attn_factor".into(), TypedValue::F32(factors.attn_factor));
        }
        // Gemma4Model and LFM3Model always add rope_freqs.weight: it masks the frequency pairs that partial RoPE
        // leaves unrotated in the full-attention blocks (1 for a rotated pair, 1e30 for the rest).
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4Model.generate_extra_tensors
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm3.py LFM3Model.generate_extra_tensors
        let generated = match converter.class {
            "Gemma4Model" | "Gemma4UnifiedModel" => Some(gemma4_rope_freqs(&config, &config_path)?),
            "LFM3Model" => Some(lfm3_rope_freqs(&config, &config_path)?),
            _ => None,
        };
        if let Some(values) = generated {
            if tensors.iter().any(|tensor| tensor.name == ROPE_FREQS) {
                return Err(malformed(
                    &dir.root,
                    format!("the checkpoint already has a tensor that becomes {ROPE_FREQS}"),
                ));
            }
            tensors.push(generated_tensor(ROPE_FREQS, &values)?);
        }
        for file in &weights.files {
            warnings.extend(file.provenance.warnings.iter().cloned());
        }
        warnings.extend(weights.warnings.iter().cloned());
        let provenance = Provenance { format_id: FORMAT, version: None, source_path: dir.root.clone(), warnings };
        Ok(HfCheckpoint { file: CanonicalFile { tensors, metadata, provenance }, config, n_vocab })
    }
}

/// The renaming and reshaping of a directory's tensors, applied to some of them at a time (`crate::convert`): the
/// same rules as [`HfCheckpoint::load`]'s, without the tensors computed from config.json.
pub(crate) struct TensorRules {
    root: std::path::PathBuf,
    config: Map<String, Value>,
    converter: Converter,
    kept: tensors::Kept,
}

impl TensorRules {
    /// The rules for the directory `dir`.
    pub(crate) fn new(dir: &HfDirectory) -> Result<Self> {
        let (config, converter, _) = config_dict(&dir.config, &dir.root.join("config.json"))?;
        Ok(TensorRules { root: dir.root.clone(), config, converter, kept: Default::default() })
    }

    /// The GGUF tensors `weights` gives. A tensor that needs another one of the checkpoint that is not among them (a
    /// block's other experts, its scales) is an error.
    pub(crate) fn apply(&self, weights: &[&CanonicalTensor]) -> Result<Vec<CanonicalTensor>> {
        convert_tensors(&self.root, weights, &self.config, &self.converter, &self.kept)
    }

    /// The names, shapes and formats [`apply`](Self::apply) gives, without long tensors' bytes.
    pub(crate) fn apply_shapes(&self, weights: &[&CanonicalTensor]) -> Result<Vec<CanonicalTensor>> {
        let _shapes = tensors::ShapesOnly::set();
        self.apply(weights)
    }
}

/// Which convert_hf_to_gguf class handles a checkpoint, and as what.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Converter {
    /// `architectures[0]` of config.json (the converter's `hf_arch`).
    pub hf_arch: String,
    /// The converter class registered for that name: `LlamaModel`, `Qwen2Model`, `Qwen3Model`,
    /// `Gemma3Model` or `Phi3MiniModel`.
    pub class: &'static str,
    /// The architecture the class writes, which decides the graph tenslib runs.
    pub arch: Architecture,
}

impl Converter {
    /// Whether the class is LlamaModel or one of its subclasses tenslib follows (GraniteModel, SmolLM3Model),
    /// which inherit its tensor filter, its Q and K permutation, its `vocab_size` and `rope.dimension_count`
    /// keys and its llama3 `rope_freqs` tensor. SmolLM3Model adds nothing of its own.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/granite.py GraniteModel: subclasses LlamaModel
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py SmolLM3Model: subclasses LlamaModel
    pub fn follows_llama_model(&self) -> bool {
        matches!(self.class, "LlamaModel" | "GraniteModel" | "SmolLM3Model")
    }
}

/// The pooling a sentence-transformers directory names, as a GGUF file's `pooling_type` code (1 mean, 2 cls,
/// 3 last), or `None` where it names none.
///
/// The pooling module is the `path` of the first entry of `modules.json` whose `type` ends with `Pooling`. Its
/// `config.json` decides: the first of `pooling_mode_mean_tokens`, `pooling_mode_cls_token` and
/// `pooling_mode_lasttoken` that is true in Python's sense, else a `pooling_mode` of `mean`, `cls` or `lasttoken`.
/// Without a pooling module, an `embedding_config.json` whose `pooling` is `last_token` gives last-token pooling;
/// a missing or null `pooling` (or no such file) gives `None`.
///
/// # Errors
///
/// [`Error::Unsupported`] where the converter raises: a mode it does not know, or a Pooling module without its
/// config.json.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel._try_set_pooling_type
pub(crate) fn sentence_transformers_pooling(root: &Path) -> Result<Option<u32>> {
    let read =
        |file: &str| -> Option<Value> { serde_json::from_str(&std::fs::read_to_string(root.join(file)).ok()?).ok() };
    // Python's truth: true, a number other than 0, a string or array that is not empty.
    let truthy = |v: &Value| match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Null => false,
    };
    let path = read("modules.json").and_then(|modules| {
        modules.as_array()?.iter().find(|m| m["type"].as_str().is_some_and(|t| t.ends_with("Pooling")))?["path"]
            .as_str()
            .map(str::to_string)
    });
    match path {
        Some(path) => {
            let config = read(&format!("{path}/config.json")).ok_or_else(|| {
                unsupported(root, format!("modules.json names a Pooling module but {path}/config.json is missing"))
            })?;
            let on = |key: &str| config.get(key).is_some_and(truthy);
            Ok(Some(if on("pooling_mode_mean_tokens") {
                1
            } else if on("pooling_mode_cls_token") {
                2
            } else if on("pooling_mode_lasttoken") {
                3
            } else {
                match config.get("pooling_mode").and_then(Value::as_str) {
                    Some("mean") => 1,
                    Some("cls") => 2,
                    Some("lasttoken") => 3,
                    _ => {
                        return Err(unsupported(
                            root,
                            "this Pooling module's mode is not mean, cls or last token, the poolings an embedding \
                             model can have here"
                                .into(),
                        ));
                    }
                }
            }))
        }
        None => match read("embedding_config.json").map(|c| c.get("pooling").cloned().unwrap_or(Value::Null)) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(p)) if p == "last_token" => Ok(Some(3)),
            Some(other) => Err(unsupported(root, format!("embedding_config.json's pooling {other} is not last_token"))),
        },
    }
}

fn malformed(path: &Path, detail: String) -> Error {
    Error::Malformed { path: path.to_path_buf(), format: FORMAT, detail }
}

fn unsupported(path: &Path, detail: String) -> Error {
    Error::Unsupported { path: path.to_path_buf(), detail }
}

/// Python's `x is not None`, for a JSON value that may also be absent.
fn not_none(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| !v.is_null())
}

/// The converter's `find_hparam(names, optional=True)`: the value of the first listed name that is a key of
/// the dict. A key whose value is null still ends the search, so later names are not tried and the result
/// is `None`.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.find_hparam
fn find_hparam<'a>(dict: &'a Map<String, Value>, names: &[&str]) -> Option<&'a Value> {
    let first_present = names.iter().find_map(|name| dict.get(*name))?;
    not_none(Some(first_present))
}

/// The GGUF tokenizer keys the converter would write for a directory with a SentencePiece `tokenizer.model`
/// and no `tokenizer.json` (`tokenizer::hf_vocab::sentencepiece_keys`), with the converter class registered for
/// `architectures[0]` of its `config.json`.
///
/// # Errors
///
/// As [`config_dict`] and `sentencepiece_keys`.
pub fn sentencepiece_keys(dir: &crate::formats::hf_dir::HfDirectory) -> Result<crate::canonical::Metadata> {
    let (_, converter, _) = config_dict(&dir.config, &dir.root)?;
    crate::tokenizer::hf_vocab::sentencepiece_keys(&dir.root, &dir.config, converter.class)
}

/// Builds the dict the converter reads its keys from, and finds the converter class.
///
/// convert_hf_to_gguf does not read config.json itself. It asks transformers for the model's config
/// object, which has every default of the config class filled in, and reads that. tenslib has no
/// transformers, so the defaults come from a generated table of transformers' config classes, the keys
/// those classes derive are computed here the same way, and one warning says so.
///
/// Returns the dict, the converter, and the warnings.
///
/// # Errors
///
/// - [`Error::Malformed`] if config.json is not an object or has no usable `architectures`.
/// - [`Error::Unsupported`] for a composite config, a `model_type` without a defaults table here, or
///   an architecture whose converter class tenslib does not follow.
///
/// # Panics
///
/// If a generated defaults table is not a JSON object, which the generator guarantees it is.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.load_hparams
pub fn config_dict(config: &Value, path: &Path) -> Result<(Map<String, Value>, Converter, Vec<Warning>)> {
    let top = config.as_object().ok_or_else(|| malformed(path, "config.json is not a JSON object".into()))?;
    // A composite config tenslib reads (Qwen 3.5, Gemma 4): the model type and its text model type.
    let composite = top
        .get("model_type")
        .and_then(Value::as_str)
        .and_then(|model_type| HF_COMPOSITES_5.iter().find(|(name, _, _)| *name == model_type));

    // The converter renames five keys of vision and audio wrappers to text_config, and TextModel merges
    // text_config over the top level. tenslib follows the merge for the composite types of HF_COMPOSITES_5
    // and refuses the rest.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.load_hparams: the five renames
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.__init__: the merge
    // Qwen3-VL (model_type qwen3_vl, transformers 4.57's composite): read below, its text_config as it stands.
    let qwen3_vl = top.get("model_type").and_then(Value::as_str) == Some("qwen3_vl");
    let inkling = top.get("model_type").and_then(Value::as_str) == Some("inkling2_loop");
    // DeepSeek-V4.1's deepseek_v41 is no type transformers registers either, so the converter reads config.json
    // as it stands, with its text_config merged over the top level.
    let deepseek41 = top.get("model_type").and_then(Value::as_str) == Some("deepseek_v41");
    for key in ["text_config", "llm_config", "lm_config", "thinker_config", "language_config", "lfm"] {
        if top.contains_key(key)
            && !(key == "text_config" && (composite.is_some() || qwen3_vl || inkling || deepseek41))
        {
            return Err(unsupported(
                path,
                format!("config.json has {key:?}: composite (vision or audio) configs are not supported yet"),
            ));
        }
    }
    // DECISION: gpt-oss's own MXFP4 experts are read; any other quantised checkpoint is refused. The converter
    // leaves gpt-oss's MXFP4 experts quantised and repacks them into GGUF MXFP4 blocks, so its file holds MXFP4
    // experts whatever output type is asked for, and reading them as they are gives the same weights. Other
    // quantised checkpoints the converter dequantises, which this reader does not do yet; reading them without
    // that step would give wrong weights.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gpt_oss.py GptOssModel.dequant_model
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gpt_oss.py GptOssModel.generate_extra_tensors
    let gpt_oss = top.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str)
        == Some("GptOssForCausalLM");
    // Likewise Inkling-2-Mini's NVFP4 and MXFP8 experts, laid out as its hf_quant_config.json says, which the
    // converter repacks or decodes.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2Model.dequant_model
    if let Some(quantization) = not_none(top.get("quantization_config")) {
        let method = quantization.get("quant_method").and_then(Value::as_str);
        // FP8 weights with block scales, which DeepseekV41Model and Glm5NextModel dequantize (`tensors::fp8_setting`);
        // DeepseekV41Model refuses a scale format other than ue8m0.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model.__init__: the scale_fmt check
        let hf_first =
            top.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str);
        let fp8 = method == Some("fp8")
            && match hf_first {
                Some("DeepseekV41ForCausalLM") => {
                    quantization.get("scale_fmt").and_then(Value::as_str).is_none_or(|f| f == "ue8m0")
                }
                Some("Glm5NextForConditionalGeneration") => true,
                _ => false,
            };
        if !(gpt_oss && method == Some("mxfp4")) && !(inkling && method == Some("modelopt")) && !fp8 {
            return Err(unsupported(
                path,
                "config.json has a quantization_config: quantised Hugging Face checkpoints are not supported yet \
                 (but gpt-oss's own MXFP4 experts)"
                    .into(),
            ));
        }
    }

    // The converter class is chosen by architectures[0].
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py get_model_architecture
    let hf_arch =
        top.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str).ok_or_else(
            || malformed(path, "config.json has no architectures[0], which chooses the converter".into()),
        )?;
    let (_, class, arch_name) = HF_ARCHITECTURES.iter().find(|(name, _, _)| *name == hf_arch).ok_or_else(|| {
        unsupported(
            path,
            format!(
                "architectures[0] is {hf_arch:?}; tenslib follows the converter classes LlamaModel, Qwen2Model, \
                 Qwen3Model, Gemma3Model, Phi3MiniModel, LFM2Model, LFM2MoeModel, Qwen3_5TextModel, \
                 Qwen3_5MoeTextModel, Gemma4Model, Gemma4UnifiedModel, Spark2_5Model, GraniteModel, SmolLM3Model, LFM3Model, \
                 K2HorizonModel, MellumModel, FlintModel, BailingMoeV3Model, Qwen3NextModel, HunYuanModel, Qwen3MoeModel, \
                 Qwen3VLTextModel and GptOssModel only"
            ),
        )
    })?;
    let arch = match *arch_name {
        "llama" => Architecture::Llama,
        "qwen2" => Architecture::Qwen2,
        "gemma3" => Architecture::Gemma3,
        "phi3" => Architecture::Phi3,
        "lfm2" => Architecture::Lfm2,
        "lfm2moe" => Architecture::Lfm2Moe,
        "qwen35" => Architecture::Qwen35,
        "qwen35moe" => Architecture::Qwen35Moe,
        "spark2_5" => Architecture::Spark2_5,
        "gemma4" => Architecture::Gemma4,
        "granite" => Architecture::Granite,
        "smollm3" => Architecture::Smollm3,
        "lfm3" => Architecture::Lfm3,
        "k2-horizon" => Architecture::K2Horizon,
        "mellum" => Architecture::Mellum,
        "flint" => Architecture::Flint,
        "bailingmoe3" => Architecture::BailingMoe3,
        "qwen3next" => Architecture::Qwen3Next,
        "qwen3" => Architecture::Qwen3,
        "hunyuan-dense" => Architecture::HunyuanDense,
        "qwen3moe" => Architecture::Qwen3Moe,
        "qwen3vl" => Architecture::Qwen3Vl,
        "gpt-oss" => Architecture::GptOss,
        "deepseek2" => Architecture::Deepseek2,
        "qwen2vl" => Architecture::Qwen2Vl,
        "inkling2_loop" => Architecture::Inkling2Loop,
        "deepseek4" => Architecture::Deepseek4,
        "deepseek41" => Architecture::Deepseek41,
        "glm5-next" => Architecture::Glm5Next,
        "muse-glimmer" => Architecture::MuseGlimmer,
        // NemotronHModel writes nemotron_h_moe when the config has num_experts_per_tok, else nemotron_h, the dense
        // model, which tenslib does not run.
        // UPSTREAM llama.cpp a9d9b7e28652 conversion/nemotron.py NemotronHModel.__init__
        "nemotron_h" if top.contains_key("num_experts_per_tok") => Architecture::NemotronHMoe,
        "nemotron_h" => {
            return Err(unsupported(
                path,
                "this Nemotron-H checkpoint has no experts (nemotron_h): only the model with experts (nemotron_h_moe) is \
                 supported"
                    .into(),
            ));
        }
        other => unreachable!("the generated table lists the converter classes, and {other} is not one of them"),
    };
    // DECISION: LFM3Model is also registered for the LFM3 vision and audio-and-vision checkpoints, whose
    // config.json holds the text model in a nested text_config that the converter merges over the top level.
    // tenslib runs the text checkpoint only, Lfm3ForCausalLM; the others are refused rather than read with keys
    // that are not where this reader looks.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm3.py LFM3Model: its registered architectures
    if class == &"LFM3Model" && hf_arch != "Lfm3ForCausalLM" {
        return Err(unsupported(
            path,
            format!("architectures[0] is {hf_arch:?}: tenslib runs LFM3's text checkpoints (Lfm3ForCausalLM) only"),
        ));
    }
    // DECISION: DeepseekV2Model is also registered for DeepSeek-V3 (FP8 checkpoints), the DeepSeek-OCR, Kimi-VL and
    // Youtu checkpoints. The name table was checked on DeepSeek-V2-Lite and GLM-4.7-Flash only, and no FP8
    // checkpoint was run, so tenslib reads those two and refuses the others rather than guess.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV2Model: its registered architectures
    if class == &"DeepseekV2Model" && hf_arch != "DeepseekV2ForCausalLM" {
        return Err(unsupported(
            path,
            format!(
                "architectures[0] is {hf_arch:?}: tenslib reads DeepSeek-V2's and GLM-4.7-Flash's checkpoints only"
            ),
        ));
    }
    // DECISION: Qwen2VLModel is registered for Qwen2-VL, Qwen2.5-VL and Qwen2.5-Omni. tenslib's name table and its
    // vision tower follow Qwen2.5-VL only (Qwen2-VL's tower differs and was not checked), so its checkpoints alone
    // are read.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwenvl.py Qwen2VLModel: its registered architectures
    if class == &"Qwen2VLModel" && hf_arch != "Qwen2_5_VLForConditionalGeneration" {
        return Err(unsupported(
            path,
            format!("architectures[0] is {hf_arch:?}: tenslib reads Qwen2.5-VL's checkpoints only of this family"),
        ));
    }
    let converter = Converter { hf_arch: hf_arch.to_string(), class, arch };

    // DECISION: Qwen3-VL's config.json is transformers 4.57's composite qwen3_vl, whose text_config (Qwen3VLTextConfig,
    // model_type qwen3_vl_text) the defaults table cannot complete: the table knows qwen3_vl only as the source of a
    // text config built when none is given, and has no defaults for qwen3_vl_text. TextModel.__init__ merges
    // text_config over the top level, its values winning, and Qwen3VLTextModel reads the vision config from the top
    // level (its deepstack layer count). So the dict is config.json's top level with its text_config merged over it,
    // as they stand, when the text config states the keys whose defaults would change what the converter writes
    // (head_dim, num_key_value_heads, rope_theta); otherwise the config is refused rather than completed with
    // guessed defaults. Qwen/Qwen3-VL-8B-Instruct's config.json states them all.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.__init__: the merge
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen3vl.py Qwen3VLTextModel.set_gguf_parameters, _vision_config
    // DECISION: Qwen2.5-VL's config.json (model_type qwen2_5_vl, transformers 4's composite) keeps its text settings at
    // the top level, from which transformers copies them into the text config, and TextModel merges that back over
    // the top level. So the dict is the top level as it stands, when it states the keys whose defaults would change
    // what the converter writes; otherwise refused, as for Qwen3-VL above. Qwen/Qwen2.5-VL-3B-Instruct's config.json
    // states them all.
    if top.get("model_type").and_then(Value::as_str) == Some("qwen2_5_vl") {
        for key in ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "rope_theta"] {
            if not_none(top.get(key)).is_none() {
                return Err(unsupported(
                    path,
                    format!("this qwen2_5_vl config.json has no {key}; tenslib does not complete it with defaults"),
                ));
            }
        }
        return Ok((top.clone(), converter, Vec::new()));
    }
    // Inkling-2's config.json is read by the converter's own loader, as it stands, because transformers would add
    // MXFP8 defaults and could replace the original layer schedule; TextModel then merges its text_config over the
    // top level. inkling2_loop is no type transformers registers.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py _load_inkling2_hparams
    if inkling || deepseek41 {
        let mut merged = top.clone();
        if let Some(Value::Object(text)) = top.get("text_config") {
            for (key, value) in text {
                merged.insert(key.clone(), value.clone());
            }
        }
        return Ok((merged, converter, Vec::new()));
    }
    if qwen3_vl {
        let text = match top.get("text_config") {
            Some(Value::Object(text)) => text,
            _ => return Err(unsupported(path, "this qwen3_vl config.json has no text_config object".into())),
        };
        for key in ["head_dim", "num_key_value_heads", "rope_theta", "hidden_size", "num_hidden_layers"] {
            if not_none(text.get(key)).is_none() {
                return Err(unsupported(
                    path,
                    format!(
                        "this qwen3_vl text_config has no {key}; tenslib does not have transformers' defaults for \
                         qwen3_vl_text to complete it"
                    ),
                ));
            }
        }
        let mut merged = top.clone();
        for (key, value) in text {
            merged.insert(key.clone(), value.clone());
        }
        return Ok((merged, converter, Vec::new()));
    }

    // DECISION: a model_type without a table entry is refused. Going on with only the common defaults and a
    // warning was the alternative; it is rejected because a runtime that guessed a head size wrongly would
    // produce wrong text rather than a file somebody can inspect.
    // A composite config's text part is completed as its own config class would complete it, and then merged
    // over the top level, its values winning, as TextModel.__init__ does. The third field of HF_COMPOSITES_5
    // lists the top-level keys a composite copies into its text config; gemma4, qwen3_5 and qwen3_5_moe copy
    // none, and build a text_config when config.json has none.
    let text_part: Map<String, Value>;
    let given: &Map<String, Value> = match composite {
        Some((_, text_type, copied)) => {
            let mut text = match top.get("text_config") {
                Some(Value::Object(text)) => text.clone(),
                None => Map::new(),
                Some(_) => return Err(malformed(path, "text_config is not an object".into())),
            };
            text.entry("model_type").or_insert_with(|| Value::from(*text_type));
            for key in *copied {
                if let Some(value) = top.get(*key) {
                    text.insert((*key).into(), value.clone());
                }
            }
            text_part = text;
            &text_part
        }
        None => top,
    };
    // transformers 5.22.2 refuses a config.json without model_type, while 4.57.6 takes the class of the longest
    // registered model_type that occurs anywhere in the directory's path. DECISION: refused, as the dict cannot be
    // known from the tables, and guessing from a path could silently pick the wrong defaults.
    let model_type = given
        .get("model_type")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed(path, "config.json has no model_type".into()))?;
    // transformers cannot load a config.json whose model_type it does not register, even when an auto_map names
    // the repository's own config class, because the converter does not allow remote code; the converter then
    // reads config.json unchanged. So a model_type outside both versions' lists is taken as it stands (which
    // version would run makes no difference). The text_config renames refused above leave nothing to do.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.load_hparams: the fallback to config.json
    if !HF_REGISTERED_MODEL_TYPES.contains(&model_type) && !HF_REGISTERED_MODEL_TYPES_5.contains(&model_type) {
        return Ok((given.clone(), converter, Vec::new()));
    }
    // BailingMoeV3Model's directories convert under transformers 4.57.6, which does not register bailing_hybrid,
    // so the dict there is config.json as it stands; under 5.22.2 the conversion fails. The one version that
    // converts these directories leaves the config unchanged.
    if model_type == "bailing_hybrid" {
        return Ok((given.clone(), converter, Vec::new()));
    }
    // DECISION: qwen3_next is registered by transformers but the defaults table has no entry for it, so the config
    // is taken as config.json has it. The published checkpoint's config.json states every key the converter reads
    // (hidden_size, the linear-attention sizes, the experts), and the converter itself fails on a missing one, as
    // it reads them with hparams[...].
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3NextModel.set_gguf_parameters
    if model_type == "qwen3_next" {
        return Ok((given.clone(), converter, Vec::new()));
    }
    // DECISION: hunyuan_v1_dense likewise: registered by transformers, absent from the defaults table, taken as
    // config.json has it when it states the two keys whose defaults would change what the converter writes: head_dim
    // (HunYuanModel.set_gguf_parameters reads hparams["head_dim"] for its scaled RoPE base, a KeyError if absent)
    // and num_key_value_heads (the base's attention.head_count_kv). Without them the config is refused rather than
    // completed with defaults this crate does not have. Hy-MT2-7B's config.json states both, and every other key
    // HunYuanModel reads.
    if model_type == "hunyuan_v1_dense" {
        for key in ["head_dim", "num_key_value_heads"] {
            if not_none(given.get(key)).is_none() {
                return Err(unsupported(
                    path,
                    format!(
                        "this hunyuan_v1_dense config.json has no {key}; tenslib does not have transformers' defaults \
                         for hunyuan_v1_dense to complete it"
                    ),
                ));
            }
        }
        return Ok((given.clone(), converter, Vec::new()));
    }
    // transformers reads a mistral config.json that has layer_types as ministral. DECISION: refused, as the
    // table has no ministral defaults.
    // UPSTREAM transformers v5.22.2 src/transformers/models/auto/configuration_auto.py AutoConfig.from_pretrained
    if model_type == "mistral" && given.contains_key("layer_types") {
        return Err(unsupported(
            path,
            "a mistral config with layer_types is read by transformers as ministral, whose defaults tenslib does \
             not have"
                .into(),
        ));
    }
    // Repositories whose tokenizer files or model type transformers 4.57.6 cannot load (LFM2.5, Gemma 4, Qwen 3.5)
    // are converted under transformers 5, so their dict is that version's. The model types converted under 5
    // take the 5.x defaults table.
    let (class_defaults, common, version) = match HF_CONFIG_DEFAULTS_5.iter().find(|(name, _)| *name == model_type) {
        Some((_, defaults)) => (*defaults, HF_CONFIG_COMMON_5, HF_DEFAULTS_TRANSFORMERS_5_VERSION),
        None => {
            let (_, defaults) = HF_CONFIG_DEFAULTS.iter().find(|(name, _)| *name == model_type).ok_or_else(|| {
                unsupported(
                    path,
                    format!(
                        "model_type {model_type:?} has no transformers defaults in tenslib (its table has \
                             {}), so the keys transformers would add are unknown",
                        HF_CONFIG_DEFAULTS.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", ")
                    ),
                )
            })?;
            (*defaults, HF_CONFIG_COMMON, HF_DEFAULTS_TRANSFORMERS_VERSION)
        }
    };

    // A default applies only when config.json lacks the key: a key given as null reaches the config class as None
    // and stays null unless one of the derived keys below replaces it. The class's defaults come first because
    // they include the common keys whose default the class changes.
    let mut dict = given.clone();
    for defaults in [class_defaults, common] {
        let defaults: Map<String, Value> =
            serde_json::from_str(defaults).expect("the generated defaults tables are JSON objects");
        for (key, value) in defaults {
            dict.entry(key).or_insert(value);
        }
    }

    // The derived keys: those the config classes compute when they are built, rather than take as defaults.
    let heads = dict.get("num_attention_heads").and_then(Value::as_u64);
    // llama, mistral, qwen2, qwen3 and phi3 set num_key_value_heads to num_attention_heads when it is null, and
    // llama and phi3 also when it is absent; for mistral, qwen2 and qwen3 an absent key got the table's constant
    // above. gemma3_text, lfm2 and lfm2_moe keep a null.
    if !matches!(model_type, "gemma3_text" | "lfm2" | "lfm2_moe")
        && not_none(dict.get("num_key_value_heads")).is_none()
        && let Some(heads) = heads
    {
        dict.insert("num_key_value_heads".into(), heads.into());
    }
    if model_type == "llama" {
        // llama's head_dim, when absent or null, is hidden_size // num_attention_heads.
        let hidden = dict.get("hidden_size").and_then(Value::as_u64);
        if not_none(dict.get("head_dim")).is_none()
            && let (Some(hidden), Some(heads)) = (hidden, heads.filter(|&h| h > 0))
        {
            dict.insert("head_dim".into(), (hidden / heads).into());
        }
        // llama copies a rope_scaling's `type` to `rope_type`.
        if let Some(Value::Object(scaling)) = dict.get_mut("rope_scaling")
            && let Some(kind) = scaling.get("type").cloned()
        {
            scaling.insert("rope_type".into(), kind);
        }
    }
    if matches!(model_type, "qwen2" | "qwen3") {
        // qwen2 and qwen3 keep sliding_window (4096 when absent) only when use_sliding_window is true; otherwise
        // it is null, even when config.json gives a value.
        let window = if dict.get("use_sliding_window").and_then(Value::as_bool) == Some(true) {
            given.get("sliding_window").cloned().unwrap_or_else(|| 4096.into())
        } else {
            Value::Null
        };
        dict.insert("sliding_window".into(), window);
    }

    if model_type == "gemma3_text" {
        // gemma3_text sets _sliding_window_pattern from sliding_window_pattern (6 when absent), replacing any
        // _sliding_window_pattern config.json gives, and halves the window to sliding_window // 2 + 1 when
        // use_bidirectional_attention is true. An absent sliding_window is 4096. layer_types is derived too;
        // nothing written here reads it.
        let pattern = given.get("sliding_window_pattern").cloned().unwrap_or_else(|| 6.into());
        dict.insert("_sliding_window_pattern".into(), pattern);
        let mut window = given.get("sliding_window").cloned().unwrap_or_else(|| 4096.into());
        if dict.get("use_bidirectional_attention").and_then(Value::as_bool) == Some(true)
            && let Some(size) = window.as_u64()
        {
            window = (size / 2 + 1).into();
        }
        dict.insert("sliding_window".into(), window);
    }

    // llama.cpp runs 1 to 512 blocks. A larger count is refused here, before the lists of one entry a block below
    // are made from it (a config.json is a stranger's: 2^32 blocks would be gigabytes of list).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-hparams.h LLAMA_MAX_LAYERS
    if let Some(n) = dict.get("num_hidden_layers").and_then(Value::as_u64).filter(|&n| n > 512) {
        return Err(malformed(path, format!("num_hidden_layers is {n}; at most 512 blocks are supported")));
    }

    if model_type == "lfm2" && !given.contains_key("layer_types") {
        // lfm2 builds an absent layer_types from num_hidden_layers: full_attention at the indices of
        // full_attn_idxs (every block when that is absent too), conv elsewhere.
        let n = dict.get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(0);
        let full: std::collections::HashSet<u64> = match dict.get("full_attn_idxs").and_then(Value::as_array) {
            Some(indices) => indices.iter().filter_map(Value::as_u64).collect(),
            None => (0..n).collect(),
        };
        let types: Vec<Value> =
            (0..n).map(|i| Value::from(if full.contains(&i) { "full_attention" } else { "conv" })).collect();
        dict.insert("layer_types".into(), Value::Array(types));
    }

    if model_type == "lfm2_moe"
        && let Some(tie) = given.get("tie_embedding")
    {
        // lfm2_moe's config class takes tie_embedding as tie_word_embeddings.
        dict.insert("tie_word_embeddings".into(), tie.clone());
    }

    if matches!(model_type, "qwen3_5_text" | "qwen3_5_moe_text") && !given.contains_key("layer_types") {
        // qwen3_5_text and qwen3_5_moe_text build an absent layer_types from num_hidden_layers: block i is
        // full_attention when (i + 1) is a multiple of full_attention_interval (4 when absent), linear_attention
        // otherwise.
        let n = dict.get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(0);
        let interval = dict.get("full_attention_interval").and_then(Value::as_u64).filter(|&i| i > 0).unwrap_or(4);
        let types: Vec<Value> = (0..n)
            .map(|i| Value::from(if (i + 1) % interval == 0 { "full_attention" } else { "linear_attention" }))
            .collect();
        dict.insert("layer_types".into(), Value::Array(types));
    }
    if matches!(model_type, "gemma4_text" | "gemma4_unified_text") {
        // gemma4_text builds an absent layer_types from num_hidden_layers (every sixth block full_attention, the
        // others sliding_attention), and forces the last block to full_attention whatever the file says.
        let n = dict.get("num_hidden_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
        let mut types: Vec<Value> = match given.get("layer_types") {
            Some(Value::Array(types)) => types.clone(),
            _ => (0..n)
                .map(|i| Value::from(if (i + 1) % 6 == 0 { "full_attention" } else { "sliding_attention" }))
                .collect(),
        };
        if let Some(last) = types.last_mut() {
            *last = Value::from("full_attention");
        }
        dict.insert("layer_types".into(), Value::Array(types.clone()));
        // An absent per_layer_config is built too: each full_attention block gets head_dim = global_head_dim
        // (512 when absent) and, unless attention_k_eq_v is false, num_key_value_heads =
        // num_global_key_value_heads; global_head_dim itself is then taken out of the dict. (The defaults table
        // has filled rope_parameters, the other key the class fills.)
        if !given.contains_key("per_layer_config") {
            let head = not_none(dict.get("global_head_dim")).cloned().unwrap_or_else(|| 512.into());
            let k_eq_v = dict.get("attention_k_eq_v").and_then(Value::as_bool) != Some(false);
            let kv = dict.get("num_global_key_value_heads").cloned().unwrap_or(Value::Null);
            let mut config = Map::new();
            for (i, t) in types.iter().enumerate() {
                if t.as_str() == Some("full_attention") {
                    let mut entry = Map::new();
                    entry.insert("head_dim".into(), head.clone());
                    if k_eq_v {
                        entry.insert("num_key_value_heads".into(), kv.clone());
                    }
                    config.insert(i.to_string(), Value::Object(entry));
                }
            }
            dict.insert("per_layer_config".into(), Value::Object(config));
            dict.remove("global_head_dim");
        }
    }
    if composite.is_some() {
        // The merge: the top level, completed with the common keys, under the text config.
        let common: Map<String, Value> =
            serde_json::from_str(HF_CONFIG_COMMON_5).expect("the generated defaults tables are JSON objects");
        let mut merged = top.clone();
        for (key, value) in common {
            merged.entry(key).or_insert(value);
        }
        for (key, value) in dict {
            merged.insert(key, value);
        }
        dict = merged;
    }

    // NemotronHModel counts the blocks from layers_block_type where the config has it (num_hidden_layers is not a key
    // of NemotronHConfig's). A config with the older hybrid_override_pattern (a letter a block) has its list made from that by transformers; here
    // the list beside it is the class's default of four blocks, so the pattern is what counts.
    // UPSTREAM llama.cpp a9d9b7e28652 conversion/nemotron.py NemotronHModel.__init__
    if converter.class == "NemotronHModel" {
        let count = match (dict.get("hybrid_override_pattern"), dict.get("layers_block_type")) {
            (Some(Value::String(pattern)), _) => Some(pattern.chars().count()),
            (_, Some(Value::Array(types))) => Some(types.len()),
            _ => None,
        };
        if let Some(count) = count {
            dict.insert("num_hidden_layers".into(), Value::from(count));
        }
    }

    // Without transformers itself, one warning says that keys depending on its defaults may differ from what
    // llama.cpp's converter would write.
    let warnings = vec![Warning {
        rule: None,
        message: format!(
            "{DEFAULTS_NOTE} {version} defaults, not by transformers itself; keys that depend on its \
             defaults (head_dim, num_key_value_heads, sliding_window) may differ from llama.cpp's conversion"
        ),
    }];
    Ok((dict, converter, warnings))
}

/// The beginning of [`config_dict`]'s warning that config.json was completed from tenslib's table of transformers'
/// defaults: [`is_defaults_note`] knows it by this.
const DEFAULTS_NOTE: &str = "config.json was completed from tenslib's table of transformers";

/// Whether `warning` is [`config_dict`]'s that config.json was completed from tenslib's table of transformers'
/// defaults: a session shows it as a note (`Session::notes`), since it changes nothing a user can see or do.
pub(crate) fn is_defaults_note(warning: &Warning) -> bool {
    warning.rule.is_none() && warning.message.starts_with(DEFAULTS_NOTE)
}

/// Writes the `{arch}.*` keys convert_hf_to_gguf would write for this config: the rows of
/// `TextModel.set_gguf_parameters` that the loaders read, then the class's own keys. Phi3MiniModel
/// replaces the base rows with its own list (`phi3_keys`).
///
/// `dict` is the result of [`config_dict`].
///
/// # Errors
///
/// - [`Error::Malformed`] where the converter itself would fail: no layer count, a required key that
///   is null, a value of the wrong type, YaRN scaling without its original context length.
/// - [`Error::Unsupported`] for an EAGLE-3 draft and for `llama3` RoPE on the llama architecture.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.set_gguf_parameters
pub fn gguf_metadata(dict: &Map<String, Value>, converter: &Converter, path: &Path) -> Result<Metadata> {
    let arch = converter.arch.name();
    // GraniteModel takes head_dim out of the config, with a warning, before the common keys are written, so
    // head_dim is never used and key_length and value_length are not written.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/granite.py GraniteModel.set_gguf_parameters
    // HunYuanModel likewise takes num_experts out before the common keys, so they hold no expert_count (some
    // HunYuan VL variants set num_experts to 1 without being mixtures of experts); it puts the value back
    // afterwards only when it is above 1.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/hunyuan.py HunYuanModel.set_gguf_parameters
    let without_head_dim;
    let dict = if converter.class == "GraniteModel" && dict.contains_key("head_dim") {
        let mut popped = dict.clone();
        popped.remove("head_dim");
        without_head_dim = popped;
        &without_head_dim
    } else if converter.class == "HunYuanModel" && dict.contains_key("num_experts") {
        let mut popped = dict.clone();
        popped.remove("num_experts");
        without_head_dim = popped;
        &without_head_dim
    } else if matches!(converter.class, "DeepseekV2Model" | "Glm4MoeLiteModel") {
        // Before the common keys, DeepseekV2Model sets num_key_value_heads to 1 (its multi-head latent attention
        // is converted as attention with one key-value group) and rms_norm_eps to 1e-6 when absent.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV2Model.set_gguf_parameters
        let mut changed = dict.clone();
        changed.insert("num_key_value_heads".into(), Value::from(1));
        changed.entry("rms_norm_eps").or_insert_with(|| Value::from(1e-6));
        without_head_dim = changed;
        &without_head_dim
    } else {
        dict
    };
    let mut metadata = Metadata::new();
    metadata.insert("general.architecture".into(), TypedValue::String(arch.into()));

    // gguf-py writes counts as u32 and floats as f32.
    // UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/gguf_writer.py GGUFWriter.add_block_count, GGUFWriter.add_uint32
    let uint = |name: &str, value: &Value| -> Result<TypedValue> {
        value
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .map(TypedValue::U32)
            .ok_or_else(|| malformed(path, format!("{name} is {value}, not a count that fits 32 bits")))
    };
    let float = |name: &str, value: &Value| -> Result<TypedValue> {
        value
            .as_f64()
            .map(|v| TypedValue::F32(v as f32))
            .ok_or_else(|| malformed(path, format!("{name} is {value}, not a number")))
    };

    // Phi3MiniModel.set_gguf_parameters does not call the common one, so only its own keys are written.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/phi.py Phi3MiniModel.set_gguf_parameters
    if converter.class == "Phi3MiniModel" {
        phi3_keys(dict, path, &mut metadata)?;
        return Ok(metadata);
    }

    // LlamaModel treats a config with draft_vocab_size and one layer as an EAGLE-3 draft and converts it to
    // another architecture; tenslib refuses it, with the same test.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.__init__
    if converter.follows_llama_model()
        && dict.contains_key("draft_vocab_size")
        && dict.get("num_hidden_layers").and_then(Value::as_u64) == Some(1)
    {
        return Err(unsupported(path, "this is an EAGLE-3 draft model, which is not supported".into()));
    }

    // block_count is always written; the converter fails when none of the names is present.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.__init__
    let layers = find_hparam(dict, &["n_layers", "num_hidden_layers", "n_layer", "num_layers"])
        .ok_or_else(|| malformed(path, "config.json has no layer count (num_hidden_layers)".into()))?;
    metadata.insert(format!("{arch}.block_count"), uint("the layer count", layers)?);
    // Glm4MoeLiteModel (GLM-4.7-Flash) keeps its MTP blocks unless they are switched off or
    // num_nextn_predict_layers is 0, and counts them in block_count.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/glm.py Glm4MoeLiteModel.__init__
    if converter.class == "Glm4MoeLiteModel"
        && let (Some(main), Some(nextn)) =
            (layers.as_u64(), not_none(dict.get("num_nextn_predict_layers")).and_then(Value::as_u64).filter(|&n| n > 0))
    {
        metadata.insert(format!("{arch}.block_count"), uint("the layer count", &Value::from(main + nextn))?);
    }

    // The common keys: each is written only when find_hparam finds a value that is not null.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.set_gguf_parameters
    let count_rows: [(&str, &[&str]); 9] = [
        (
            "context_length",
            &[
                "max_position_embeddings",
                "n_ctx",
                "n_positions",
                "max_length",
                "max_sequence_length",
                "model_max_length",
            ],
        ),
        ("embedding_length", &["hidden_size", "n_embd", "dim"]),
        (
            "feed_forward_length",
            &[
                "prefix_dense_intermediate_size",
                "dense_intermediate_size",
                "intermediate_size",
                "n_inner",
                "hidden_dim",
            ],
        ),
        ("attention.head_count", &["num_attention_heads", "n_head", "n_heads"]),
        ("attention.head_count_kv", &["num_key_value_heads", "n_kv_heads"]),
        ("expert_count", &["num_local_experts", "num_experts", "n_routed_experts"]),
        ("expert_used_count", &["num_experts_per_tok", "num_experts_per_token", "top_k_experts"]),
        // The expert group counts, each written when present.
        ("expert_group_count", &["n_group"]),
        ("expert_group_used_count", &["topk_group"]),
    ];
    for (key, names) in count_rows {
        if let Some(value) = find_hparam(dict, names) {
            metadata.insert(format!("{arch}.{key}"), uint(names[0], value)?);
        }
    }
    // The router's score function, under any of eight names, as gguf-py's ExpertGatingFuncType: softmax 1,
    // sigmoid 2, sqrtsoftplus 4. The converter raises for any other value.
    if let Some(value) = not_none(find_hparam(
        dict,
        &[
            "score_function",
            "scoring_func",
            "score_func",
            "moe_router_activation",
            "moe_router_activation_func",
            "expert_selection_fn",
            "router_score_func",
            "router_score_function",
        ],
    )) {
        let gating = match value.as_str() {
            Some("softmax") => 1,
            Some("sigmoid") => 2,
            Some("sqrtsoftplus") => 4,
            _ => return Err(malformed(path, format!("the router's score function is {value}; the converter raises"))),
        };
        metadata.insert(format!("{arch}.expert_gating_func"), TypedValue::U32(gating));
    }
    if let Some(value) = find_hparam(dict, &["rms_norm_eps", "norm_eps"]) {
        metadata.insert(format!("{arch}.attention.layer_norm_rms_epsilon"), float("rms_norm_eps", value)?);
    }
    // key_length and value_length are both written only when the dict has a head_dim that is not null.
    if let Some(value) = not_none(dict.get("head_dim")) {
        metadata.insert(format!("{arch}.attention.key_length"), uint("head_dim", value)?);
        metadata.insert(format!("{arch}.attention.value_length"), uint("head_dim", value)?);
    }

    rope_keys(dict, converter, path, &mut metadata)?;

    // The class's own keys. Qwen2Model adds only pooling keys, and
    // Qwen3Model only keys for a reranker; a chat does not read either.
    if converter.class == "Gemma3Model" {
        gemma3_keys(dict, path, &mut metadata)?;
    }
    if converter.class == "LFM2Model" {
        lfm2_keys(dict, path, &mut metadata)?;
    }
    if converter.class == "LFM2MoeModel" {
        lfm2moe_keys(dict, path, &mut metadata)?;
    }
    if converter.class == "Spark2_5Model" {
        spark2_5_keys(dict, path, &mut metadata)?;
    }
    if matches!(converter.class, "Qwen3_5TextModel" | "Qwen3_5MoeTextModel" | "Qwen3NextModel") {
        qwen35_keys(dict, converter, path, &mut metadata)?;
    }
    if matches!(converter.class, "Gemma4Model" | "Gemma4UnifiedModel") {
        gemma3_keys_as("gemma4", dict, path, &mut metadata)?;
        gemma4_keys(dict, path, &mut metadata)?;
    }
    // Gemma4UnifiedModel (gemma-4-12B-it) is Gemma4Model and the suppressed tokens of generation_config.json.
    // UPSTREAM llama.cpp a9d9b7e28652 conversion/gemma.py Gemma4UnifiedModel.set_gguf_parameters
    if converter.class == "Gemma4UnifiedModel" {
        suppress_tokens_key(path, &mut metadata)?;
    }
    match converter.class {
        "GraniteModel" => granite_keys(dict, path, &mut metadata)?,
        "LFM3Model" => lfm3_keys(dict, path, &mut metadata)?,
        "K2HorizonModel" => k2_horizon_keys(dict, path, &mut metadata)?,
        "MellumModel" => mellum_keys(dict, path, &mut metadata)?,
        "FlintModel" => flint_keys(dict, path, &mut metadata)?,
        "BailingMoeV3Model" => bailingmoe3_keys(dict, path, &mut metadata)?,
        "HunYuanModel" => hunyuan_keys(dict, path, &mut metadata)?,
        "Qwen3MoeModel" => qwen2moe_keys("qwen3moe", dict, path, &mut metadata)?,
        "Qwen3VLTextModel" => qwen3vl_keys(dict, path, &mut metadata)?,
        "GptOssModel" => gpt_oss_keys(dict, path, &mut metadata)?,
        "Inkling2LoopModel" => inkling2_keys(dict, path, &mut metadata)?,
        "DeepseekV4Model" => deepseek4_keys(dict, path, &mut metadata, false)?,
        "DeepseekV41Model" => deepseek41_keys(dict, path, &mut metadata)?,
        "Glm5NextModel" => glm5_next_keys(dict, path, &mut metadata)?,
        "MuseGlimmerModel" => muse_glimmer_keys(dict, path, &mut metadata)?,
        "NemotronHModel" => nemotron_h_keys(dict, path, &mut metadata)?,
        "DeepseekV2Model" | "Glm4MoeLiteModel" => deepseek2_keys(dict, converter.class, path, &mut metadata)?,
        _ => {}
    }
    if converter.follows_llama_model() {
        // LlamaModel reads hparams['vocab_size'] directly, so a null reaches gguf-py, which fails; this stops
        // with an error instead.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.set_gguf_parameters
        let vocab = not_none(dict.get("vocab_size"))
            .ok_or_else(|| malformed(path, "vocab_size is null or missing; the converter fails here".into()))?;
        metadata.insert(format!("{arch}.vocab_size"), uint("vocab_size", vocab)?);
        // rope_dim = hparams.get('head_dim'), else hparams['hidden_size'] // hparams['num_attention_heads'].
        let rope_dim = match not_none(dict.get("head_dim")) {
            Some(head_dim) => uint("head_dim", head_dim)?,
            None => {
                let number = |name: &str| {
                    dict.get(name)
                        .and_then(Value::as_u64)
                        .filter(|&v| v > 0)
                        .ok_or_else(|| malformed(path, format!("{name} is missing or not a positive number")))
                };
                uint("the head size", &Value::from(number("hidden_size")? / number("num_attention_heads")?))?
            }
        };
        metadata.insert(format!("{arch}.rope.dimension_count"), rope_dim);
    }
    Ok(metadata)
}

#[cfg(test)]
mod tests;

/// `tokenizer.ggml.suppress_tokens`, from `suppress_tokens` in the `generation_config.json` beside `config_path`
/// (gemma4_unified), as 32-bit integers; nothing where the file or the key is absent or null.
///
/// # Errors
///
/// [`Error::Malformed`] for a list that is not of whole numbers in i32's range, and the file's read errors.
// UPSTREAM llama.cpp a9d9b7e28652 conversion/gemma.py Gemma4UnifiedModel._get_suppress_tokens
fn suppress_tokens_key(config_path: &Path, metadata: &mut Metadata) -> Result<()> {
    let Some(dir) = config_path.parent() else { return Ok(()) };
    let file = dir.join("generation_config.json");
    if !file.is_file() {
        return Ok(());
    }
    let generation = crate::formats::hf_dir::read_json(&file, 64 << 20)?;
    let Some(list) = not_none(generation.get("suppress_tokens")) else { return Ok(()) };
    let ids = list
        .as_array()
        .and_then(|a| a.iter().map(|v| v.as_i64().and_then(|i| i32::try_from(i).ok())).collect::<Option<Vec<i32>>>())
        .ok_or_else(|| malformed(&file, "suppress_tokens is not a list of token ids".into()))?;
    metadata.insert(
        "tokenizer.ggml.suppress_tokens".into(),
        crate::canonical::TypedValue::Array(crate::canonical::ArrayValue::I32(ids)),
    );
    Ok(())
}
