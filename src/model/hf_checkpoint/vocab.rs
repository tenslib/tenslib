//! # The tokenizer keys of a converted checkpoint
//!
//! llama.cpp's converter writes a model's tokenizer into the GGUF file it makes (`tokenizer.ggml.*`), and which of
//! its writers it uses depends on the converter class that handles the checkpoint. This module picks the writer as
//! the converter does for each class tenslib follows, and adds or changes the keys the class adds or changes after
//! it. The writers themselves are tenstok's (`tokenizer::hf_vocab`).
//!
//! ```text
//!   config.json architectures[0] --> converter class --> writer
//!                                                          bpe_keys (tokenizer.json, byte-level BPE)
//!                                                          sentencepiece_keys (tokenizer.model)
//!                                                          then the class's own keys (an EOT id, a padded size, ...)
//! ```
//!
//! ## Not covered
//!
//! Refused by name, with the writer they would need: CodeLlama's vocabulary from a `tokenizer.json`, Mistral's
//! `tekken.json`, InternS1, Nemotron's transcription model, LFM3's audio and omni checkpoints, and a HunYuan directory
//! without `tokenizer.json`.

// UPSTREAM llama.cpp f6d944f6d5d3 conversion/*.py: each class's set_vocab (llama.py LlamaModel, qwen.py, gemma.py,
// phi.py, nemotron.py NemotronHModel, inkling2.py Inkling2Model, hunyuan.py HunYuanModel, muse.py MuseGlimmerModel,
// lfm3.py LFM3Model) and conversion/base.py TextModel._set_vocab_glm, which the functions below follow.

use std::path::Path;

use serde_json::Value;

use crate::canonical::{ArrayValue, Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::formats::hf_dir::HfDirectory;
use crate::tokenizer::hf_vocab::{BaseKind, bpe_keys};

/// The GGUF tokenizer keys llama.cpp's converter writes for the directory `dir`, by the converter class registered
/// for its `config.json`'s `architectures[0]`.
///
/// # Errors
///
/// - As [`super::config_dict`] (an architecture tenslib does not follow is refused there).
/// - [`Error::Unsupported`] for the directories listed under "Not covered" in the module documentation.
/// - As tenstok's `bpe_keys` and `sentencepiece_keys`, where the converter would stop, or a file cannot be read.
pub fn tokenizer_keys(dir: &HfDirectory) -> Result<Metadata> {
    let (dict, converter, _) = super::config_dict(&dir.config, &dir.root)?;
    let mut out = class_keys(dir, &converter)?;
    // A Qwen3 reranker: Qwen3Model's set_gguf_parameters adds a chat template named rerank (and with it the list of
    // named templates).
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3Model.set_gguf_parameters
    if converter.class == "Qwen3Model" && super::tensors::qwen3_is_reranker(&dir.root, &dict, &converter)? {
        out.insert(
            "tokenizer.chat_template.rerank".into(),
            TypedValue::String(super::tensors::QWEN3_RERANK_TEMPLATE.into()),
        );
        let mut names = match out.get("tokenizer.chat_templates") {
            Some(TypedValue::Array(ArrayValue::String(names))) => names.clone(),
            _ => Vec::new(),
        };
        if !names.iter().any(|n| n == "rerank") {
            names.push("rerank".into());
            names.sort();
        }
        out.insert("tokenizer.chat_templates".into(), TypedValue::Array(ArrayValue::String(names)));
    }
    Ok(out)
}

/// [`tokenizer_keys`] without what a class's set_gguf_parameters adds.
fn class_keys(dir: &HfDirectory, converter: &super::Converter) -> Result<Metadata> {
    let root = &dir.root;
    let refuse = |detail: String| Error::Unsupported { path: root.clone(), detail };
    let has = |name: &str| root.join(name).is_file();
    // TextModel's set_vocab sees config.json with its text_config's keys on top.
    let mut config = dir.config.as_object().cloned().unwrap_or_default();
    if let Some(text) = dir.config.get("text_config").and_then(Value::as_object) {
        config.extend(text.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    let bpe = || bpe_keys(root, BaseKind::Default, None, None);
    let sentencepiece = |class: &str| crate::tokenizer::hf_vocab::sentencepiece_keys(root, &dir.config, class);
    let class = converter.class;
    match class {
        "Qwen2Model" | "Qwen3Model" | "Qwen3VLTextModel" | "Qwen2VLModel" => {
            if converter.hf_arch == "InternS1ForConditionalGeneration" {
                return Err(refuse("InternS1's tokenizer writer is not followed".into()));
            }
            if has("tokenizer.model") { sentencepiece("Qwen2Model") } else { bpe() }
        }
        "LlamaModel" | "GraniteModel" | "SmolLM3Model" => llama(dir, &config, &refuse, &sentencepiece, &bpe),
        "Gemma3Model" => {
            if has("tokenizer.model") {
                sentencepiece("Gemma3Model")
            } else {
                bpe()
            }
        }
        "Gemma4Model" | "Gemma4UnifiedModel" => crate::tokenizer::hf_vocab::gemma4_keys(root, &dir.config),
        "Phi3MiniModel" => {
            let tc = read_json(root, "tokenizer_config.json")?;
            if tc.as_ref().and_then(|t| t.get("tokenizer_class")).and_then(Value::as_str) == Some("GPT2Tokenizer") {
                bpe()
            } else {
                sentencepiece("Phi3MiniModel")
            }
        }
        "LFM3Model" => {
            if matches!(dir.config.get("model_type").and_then(Value::as_str), Some("lfm3_audio" | "lfm3_omni")) {
                Err(refuse(
                    "LFM3's audio and omni chat templates, which the converter class makes, are not followed".into(),
                ))
            } else {
                bpe()
            }
        }
        "MuseGlimmerModel" => {
            // The BPE writer, then the EOT id: the id of "<|eot|>", where there is one.
            let mut out = bpe()?;
            if let Some(id) = token_id(root, "<|eot|>")? {
                out.insert("tokenizer.ggml.eot_token_id".into(), TypedValue::U32(id));
            }
            Ok(out)
        }
        "NemotronHModel" => {
            if converter.hf_arch == "Nemotron3_5TranscribeForConditionalGeneration" {
                return Err(refuse("Nemotron's transcription model is not followed".into()));
            }
            // The vocabulary size rounded up to a multiple of 8, and the base writer without its decode round trip.
            let size =
                config.get("vocab_size").and_then(Value::as_u64).ok_or_else(|| refuse("no vocab_size".into()))?;
            bpe_keys(root, BaseKind::NemotronH, Some(size.next_multiple_of(8) as usize), None)
        }
        "Inkling2LoopModel" => {
            // The BPE writer's tokens cut to the unpadded vocabulary, EOS and EOT both config.json's eos_token_id, and
            // no BOS added.
            let mut out = bpe()?;
            let keep = config
                .get("unpadded_vocab_size")
                .and_then(Value::as_u64)
                .ok_or_else(|| refuse("no unpadded_vocab_size".into()))? as usize;
            if let Some(TypedValue::Array(ArrayValue::String(tokens))) = out.get("tokenizer.ggml.tokens") {
                let tokens = tokens[..keep.min(tokens.len())].to_vec();
                out.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
            }
            if let Some(TypedValue::Array(ArrayValue::I32(types))) = out.get("tokenizer.ggml.token_type") {
                let types = types[..keep.min(types.len())].to_vec();
                out.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
            }
            let eos =
                config.get("eos_token_id").and_then(Value::as_u64).ok_or_else(|| refuse("no eos_token_id".into()))?;
            let eos = u32::try_from(eos).map_err(|_| refuse("eos_token_id over 32 bits".into()))?;
            out.insert("tokenizer.ggml.eos_token_id".into(), TypedValue::U32(eos));
            out.insert("tokenizer.ggml.eot_token_id".into(), TypedValue::U32(eos));
            out.insert("tokenizer.ggml.add_bos_token".into(), TypedValue::Bool(false));
            Ok(out)
        }
        "HunYuanModel" => {
            if !has("tokenizer.json") {
                return Err(refuse("HunYuan's tiktoken tokenizer (the repository's own code) is not followed".into()));
            }
            let mut out = bpe()?;
            // A negative pad_token_id: the special vocabulary does not look for a pad token.
            if config.get("pad_token_id").and_then(Value::as_i64).unwrap_or(0) < 0 {
                out.remove("tokenizer.ggml.padding_token_id");
            }
            if let Some(eod) = config.get("eod_token_id").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok()) {
                out.insert("tokenizer.ggml.eos_token_id".into(), TypedValue::U32(eod));
            }
            let generation = read_json(root, "generation_config.json")?;
            if let Some(list) = generation.as_ref().and_then(|g| g.get("eos_token_id")).and_then(Value::as_array)
                && list.len() >= 2
                && let Some(eot) = list[0].as_u64().and_then(|v| u32::try_from(v).ok())
            {
                out.insert("tokenizer.ggml.eot_token_id".into(), TypedValue::U32(eot));
            }
            Ok(out)
        }
        "Glm4MoeLiteModel" | "Glm5NextModel" => glm(root, bpe()?),
        // The classes whose set_vocab is the BPE writer alone (their own, or TextModel's, inherited).
        "LFM2Model"
        | "LFM2MoeModel"
        | "Qwen3_5TextModel"
        | "Qwen3_5MoeTextModel"
        | "Spark2_5Model"
        | "K2HorizonModel"
        | "MellumModel"
        | "FlintModel"
        | "Qwen3NextModel"
        | "DeepseekV4Model"
        | "DeepseekV41Model"
        | "BailingMoeV3Model"
        | "GptOssModel"
        | "Qwen3MoeModel"
        | "DeepseekV2Model" => {
            if converter.hf_arch == "InternS1ForConditionalGeneration" {
                return Err(refuse("InternS1's tokenizer writer is not followed".into()));
            }
            bpe()
        }
        other => Err(refuse(format!("the tokenizer writer of the converter class {other} is not followed"))),
    }
}

/// LlamaModel's set_vocab (GraniteModel and SmolLM3Model inherit it): `add_space_prefix` from tokenizer_config.json's
/// `add_prefix_space`, the SentencePiece writer where there is a `tokenizer.model`, else the BPE writer; a vocabulary
/// of 49,152 (SmolLM's) adds no BOS.
fn llama(
    dir: &HfDirectory,
    config: &serde_json::Map<String, Value>,
    refuse: &dyn Fn(String) -> Error,
    sentencepiece: &dyn Fn(&str) -> Result<Metadata>,
    bpe: &dyn Fn() -> Result<Metadata>,
) -> Result<Metadata> {
    let root = &dir.root;
    if root.join("tokenizer.model").is_file() {
        // tenstok's writer follows LlamaModel's whole set_vocab for this case (the prefix flag, CodeLlama, SmolLM).
        return sentencepiece("LlamaModel");
    }
    if root.join("tekken.json").is_file() && !root.join("tokenizer.json").is_file() {
        return Err(refuse("Mistral's tekken.json tokenizer is not followed".into()));
    }
    // The converter tries LlamaHfVocab first, which takes a Llama 2 style tokenizer.json (BPE with byte fallback and a
    // Sequence decoder) and refuses the rest; those go to the BPE writer.
    let tj = read_json(root, "tokenizer.json")?.ok_or_else(|| refuse("no tokenizer.json or tokenizer.model".into()))?;
    let model = &tj["model"];
    let llama3 = model["type"] == "BPE"
        && model.get("ignore_merges").and_then(Value::as_bool).unwrap_or(false)
        && !model.get("byte_fallback").and_then(Value::as_bool).unwrap_or(true);
    let llama2 = model["type"] == "BPE"
        && model.get("byte_fallback").and_then(Value::as_bool).unwrap_or(false)
        && tj.get("decoder").and_then(|d| d.get("type")).and_then(Value::as_str) == Some("Sequence");
    let size = config.get("vocab_size").and_then(Value::as_u64).unwrap_or(32000);
    if size == 32016 {
        return Err(refuse("CodeLlama's extra special tokens from a tokenizer.json are not followed".into()));
    }
    let mut out = Metadata::new();
    let tc = read_json(root, "tokenizer_config.json")?;
    if let Some(flag) = tc.as_ref().and_then(|t| t.get("add_prefix_space")).and_then(Value::as_bool) {
        out.insert("tokenizer.ggml.add_space_prefix".into(), TypedValue::Bool(flag));
    }
    let keys = if !llama3 && llama2 { crate::tokenizer::hf_vocab::llama_hf_keys(root, &dir.config)? } else { bpe()? };
    for (key, value) in keys.iter() {
        out.insert(key.to_string(), value.clone());
    }
    if size == 49152 {
        out.insert("tokenizer.ggml.add_bos_token".into(), TypedValue::Bool(false));
    }
    Ok(out)
}

/// `_set_vocab_glm`: the BPE writer's keys, then four ids from the added tokens, each only where the files did not set
/// it: BOS "[gMASK]", EOT "<|user|>", UNK "<|endoftext|>", EOM "<|observation|>".
fn glm(root: &Path, mut out: Metadata) -> Result<Metadata> {
    let tj = read_json(root, "tokenizer.json")?.unwrap_or(Value::Null);
    let mut added: Vec<(String, u64)> = tj["added_tokens"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|a| Some((a["content"].as_str()?.to_string(), a["id"].as_u64()?)))
        .collect();
    let tc = read_json(root, "tokenizer_config.json")?.unwrap_or(Value::Null);
    for (key, a) in tc.get("added_tokens_decoder").and_then(Value::as_object).into_iter().flatten() {
        if let (Some(content), Ok(id)) = (a["content"].as_str(), key.parse::<u64>())
            && !added.iter().any(|(c, _)| c == content)
        {
            added.push((content.to_string(), id));
        }
    }
    for (key, text) in [
        ("bos_token_id", "[gMASK]"),
        ("eot_token_id", "<|user|>"),
        ("unknown_token_id", "<|endoftext|>"),
        ("eom_token_id", "<|observation|>"),
    ] {
        let id = added.iter().find(|(c, _)| c == text).map(|&(_, id)| id).ok_or_else(|| Error::Malformed {
            path: root.join("tokenizer.json"),
            format: "hf-tokenizer",
            detail: format!("no added token {text:?}, which the converter needs here"),
        })?;
        let key = format!("tokenizer.ggml.{key}");
        if out.get(&key).is_none() {
            out.insert(key, TypedValue::U32(u32::try_from(id).unwrap_or(u32::MAX)));
        }
    }
    Ok(out)
}

/// The id of the token with this text: an added token's first, else the model vocabulary's (`token_to_id`).
fn token_id(root: &Path, text: &str) -> Result<Option<u32>> {
    let Some(tj) = read_json(root, "tokenizer.json")? else { return Ok(None) };
    let added = tj["added_tokens"].as_array().into_iter().flatten().find(|a| a["content"].as_str() == Some(text));
    let id = match added {
        Some(a) => a["id"].as_u64(),
        None => match &tj["model"]["vocab"] {
            Value::Object(map) => map.get(text).and_then(Value::as_u64),
            Value::Array(list) => list.iter().position(|e| e[0].as_str() == Some(text)).map(|i| i as u64),
            _ => None,
        },
    };
    Ok(id.and_then(|v| u32::try_from(v).ok()))
}

/// A JSON file of the directory, or `None` where it is not there.
fn read_json(root: &Path, name: &str) -> Result<Option<Value>> {
    let path = root.join(name);
    if !path.is_file() {
        return Ok(None);
    }
    crate::formats::hf_dir::read_json(&path, 64 << 20).map(Some)
}
