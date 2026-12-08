//! # A BERT model directory, read as the GGUF file it converts to
//!
//! A BERT model published as a Hugging Face directory (bge-small-en-v1.5, bert-base-uncased) holds its weights in
//! `model.safetensors`, its configuration in `config.json`, its WordPiece vocabulary in `tokenizer.json` and how it
//! pools in `1_Pooling/config.json`. This module turns them into what `convert_hf_to_gguf.py` would write for it:
//! the tensors under their GGUF names and the `bert.*` and `tokenizer.ggml.*` keys, in memory, so that
//! [`super::Encoder::from_file`] reads a directory as it reads a GGUF file.
//!
//! ```text
//!   model.safetensors --rename (hf_rewrites, the table)--> tensors of a bert GGUF file
//!   config.json, 1_Pooling/config.json ------------------> bert.* keys
//!   tokenizer.json, tokenizer_config.json --vocab_bert---> tokenizer.ggml.* keys
//! ```
//!
//! The tensors are renamed and not transformed (checked byte for byte against the converter's F32 file); the keys
//! and the vocabulary are those the converter's BertModel class writes.
//!
//! ## Not covered
//!
//! The converter's other `bert`-graph classes (XLM-RoBERTa's position offset and Unigram vocabulary, CamemBERT's,
//! jina's), a directory whose only weights are a PyTorch `pytorch_model.bin`, and a vocabulary without a
//! `tokenizer.json`. The tokenizer's `add_*_token` flags and the pre-tokenizer hash of
//! `tokenizer.ggml.pre` are not written: a GGUF file's WordPiece tokenizer does not use them.

// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py BertModel (set_gguf_parameters, set_vocab, filter_tensors)

use std::path::Path;

use serde_json::Value;

use crate::canonical::{ArrayValue, CanonicalFile, CanonicalTensor, Metadata, Provenance, TypedValue};
use crate::error::{Error, Result};
use crate::formats::hf_dir::HfDirectory;
use crate::formats::policy::ReadOptions;

fn unsupported(root: &Path, detail: impl Into<String>) -> Error {
    Error::Unsupported { path: root.to_path_buf(), detail: detail.into() }
}

/// Whether `root` is a model directory this module reads: its `config.json` names BERT.
pub fn is_directory_encoder(root: &Path) -> bool {
    root.is_dir()
        && std::fs::read_to_string(root.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|config| config["architectures"][0].as_str().map(str::to_string))
            .is_some_and(|name| {
                matches!(
                    name.as_str(),
                    "BertModel"
                        | "BertForMaskedLM"
                        | "BertForSequenceClassification"
                        | "XLMRobertaModel"
                        | "XLMRobertaForSequenceClassification"
                        | "NomicBertModel"
                )
            })
}

/// The GGUF names of a checkpoint tensor of BertModel, `None` for what the converter drops (the position ids, the
/// pooler and the pretraining heads).
///
/// Before the lookup the name is rewritten, in this order: a leading `bert.` is removed, a final `.gamma` becomes
/// `.weight` and `.beta` `.bias`.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py BertModel.filter_tensors
// UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/tensor_mapping.py TensorNameMap: the GGUF names
fn gguf_name(name: &str) -> Option<String> {
    // XLM-RoBERTa checkpoints put their tensors under `roberta.`, which the converter removes first.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py XLMRobertaModel.filter_tensors
    let name = name.strip_prefix("roberta.").unwrap_or(name);
    let name = name.strip_prefix("bert.").unwrap_or(name);
    let name = match (name.strip_suffix(".gamma"), name.strip_suffix(".beta")) {
        (Some(base), _) => format!("{base}.weight"),
        (_, Some(base)) => format!("{base}.bias"),
        _ => name.to_string(),
    };
    let (stem, kind) = name.rsplit_once('.')?;
    let part = |role: &str| Some(format!("{role}.{kind}"));
    match stem {
        "embeddings.word_embeddings" => return part("token_embd"),
        "embeddings.position_embeddings" => return part("position_embd"),
        "embeddings.token_type_embeddings" => return part("token_types"),
        "embeddings.LayerNorm" => return part("token_embd_norm"),
        "classifier" | "classifier.out_proj" => return part("cls.output"),
        // A sequence classifier's head with a dense layer (XLM-RoBERTa's): `cls`, then `cls.output`.
        "classifier.dense" => return part("cls"),
        _ => {}
    }
    let (block, tail) = stem.strip_prefix("encoder.layer.")?.split_once('.')?;
    let role = match tail {
        "attention.self.query" => "attn_q",
        "attention.self.key" => "attn_k",
        "attention.self.value" => "attn_v",
        "attention.output.dense" => "attn_output",
        "attention.output.LayerNorm" => "attn_output_norm",
        "intermediate.dense" => "ffn_up",
        "output.dense" => "ffn_down",
        "output.LayerNorm" => "layer_output_norm",
        _ => return None,
    };
    Some(format!("blk.{block}.{role}.{kind}"))
}

fn read_json(root: &Path, file: &str) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(root.join(file)).ok()?).ok()
}

/// How the model pools, from the sentence-transformers Pooling module.
///
/// When `modules.json` lists a Pooling module, its mode gives the pooling type (1 mean, 2 cls, 3 last) and any other
/// mode is refused, as the converter does; the helper is the one the text models share
/// ([`crate::model::hf_checkpoint::sentence_transformers_pooling`]).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel._try_set_pooling_type
fn pooling_type(root: &Path) -> Result<Option<u32>> {
    crate::model::hf_checkpoint::sentence_transformers_pooling(root)
}

/// The vocabulary's keys, as the converter's BertModel writes them.
///
/// The tokens by id (the model's vocabulary and the added tokens), `[PADn]` where an id is missing; an added token that is
/// special is CONTROL and kept as it is, a continuation `##x` becomes `x` and every other token U+2581 and its text; the
/// type count from `type_vocab_size`; the normalizer's `lowercase` and `strip_accents`; the ids of the named special
/// tokens, with [CLS] standing in for BOS and [SEP] for EOS.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py BertModel.set_vocab
// UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/vocab.py SpecialVocab: the special tokens' ids
fn vocabulary(root: &Path, config: &Value, meta: &mut Metadata) -> Result<()> {
    const NORMAL: i32 = 1;
    const CONTROL: i32 = 3;
    const UNUSED: i32 = 5;
    let tokenizer = read_json(root, "tokenizer.json").ok_or_else(|| {
        unsupported(
            root,
            "no tokenizer.json: the converter builds the vocabulary through transformers from other files",
        )
    })?;
    let config_file = read_json(root, "tokenizer_config.json").unwrap_or(Value::Null);
    let model = &tokenizer["model"];
    // An older tokenizer.json has no `type`: a model with `continuing_subword_prefix` is WordPiece (as `tokenizer::hf`).
    let wordpiece = match model["type"].as_str() {
        Some(kind) => kind == "WordPiece",
        None => model.get("continuing_subword_prefix").is_some(),
    };
    if !wordpiece {
        return Err(unsupported(root, "the tokenizer is not WordPiece, which a bert model's GGUF vocabulary is"));
    }
    let mut by_id: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    for (text, id) in model["vocab"].as_object().into_iter().flatten() {
        if let Some(id) = id.as_u64() {
            by_id.insert(id, text.clone());
        }
    }
    let mut special: std::collections::HashSet<u64> = std::collections::HashSet::new();
    for added in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        if let (Some(id), Some(text)) = (added["id"].as_u64(), added["content"].as_str()) {
            by_id.insert(id, text.to_string());
            if added["special"].as_bool() == Some(true) {
                special.insert(id);
            }
        }
    }
    // The named special tokens are special whatever else the files say (`special_vocab` and `vocab_base`).
    let named = ["bos", "eos", "unk", "sep", "pad", "cls", "mask"]
        .map(|k| config_file[format!("{k}_token")].as_str().map(str::to_string));
    let id_of = |text: &str| by_id.iter().find(|(_, t)| t.as_str() == text).map(|(&id, _)| id);
    for text in named.iter().flatten() {
        if let Some(id) = id_of(text) {
            special.insert(id);
        }
    }
    let size = config["vocab_size"].as_u64().map_or(by_id.len(), |n| n as usize);
    if by_id.keys().next_back().is_some_and(|&max| max as usize >= size) {
        return Err(unsupported(root, "a token id is not below vocab_size (the converter asserts it)"));
    }
    let (mut tokens, mut types) = (Vec::with_capacity(size), Vec::with_capacity(size));
    for id in 0..size as u64 {
        let (text, kind) = match by_id.get(&id) {
            None => (format!("[PAD{id}]"), UNUSED),
            Some(text) if special.contains(&id) => (text.clone(), CONTROL),
            Some(text) => (text.clone(), NORMAL),
        };
        // `vocab_bert`: a CONTROL token as it is, a continuation without its '##', every other token with U+2581.
        tokens.push(if kind == CONTROL {
            text
        } else if let Some(rest) = text.strip_prefix("##") {
            rest.to_string()
        } else {
            format!("\u{2581}{text}")
        });
        types.push(kind);
    }
    meta.insert("tokenizer.ggml.model".into(), TypedValue::String("bert".into()));
    meta.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(tokens)));
    meta.insert("tokenizer.ggml.token_type".into(), TypedValue::Array(ArrayValue::I32(types)));
    meta.insert(
        "tokenizer.ggml.token_type_count".into(),
        TypedValue::U32(config["type_vocab_size"].as_u64().unwrap_or(1) as u32),
    );
    // The normalizer: BertNormalizer's `lowercase` and `strip_accents`, where they are booleans.
    fn normalizer(x: &Value, meta: &mut Metadata) {
        match x["type"].as_str() {
            Some("Lowercase") => {
                meta.insert("tokenizer.ggml.normalizer.lowercase".into(), TypedValue::Bool(true));
            }
            Some("StripAccents") => {
                meta.insert("tokenizer.ggml.normalizer.strip_accents".into(), TypedValue::Bool(true));
            }
            Some("BertNormalizer") => {
                for key in ["lowercase", "strip_accents"] {
                    if let Some(on) = x[key].as_bool() {
                        meta.insert(format!("tokenizer.ggml.normalizer.{key}"), TypedValue::Bool(on));
                    }
                }
            }
            Some("Sequence") => {
                for y in x["normalizers"].as_array().into_iter().flatten() {
                    normalizer(y, meta);
                }
            }
            _ => {}
        }
    }
    normalizer(&tokenizer["normalizer"], meta);
    // The ids of the special tokens (gguf-py's SpecialVocab): the names in tokenizer_config.json, CLS standing in for BOS
    // and SEP for EOS; then, where the template of tokenizer.json's post-processor ([CLS] $A [SEP]) names a first and a last
    // special token, those for BOS and EOS; then the `{type}_token_id` of config.json for any type still without one.
    let [bos, eos, unk, sep, pad, cls, mask] = named;
    let template = {
        let single = tokenizer["post_processor"]["single"].as_array().cloned().unwrap_or_default();
        let id_of_piece =
            |piece: Option<&Value>| piece.and_then(|p| p["SpecialToken"]["id"].as_str()).map(str::to_string);
        (id_of_piece(single.first()), if single.len() > 1 { id_of_piece(single.last()) } else { None })
    };
    let bos = bos.or_else(|| cls.clone()).or(template.0);
    let eos = eos.or_else(|| sep.clone()).or(template.1);
    for (key, text) in
        [("bos", bos), ("eos", eos), ("unknown", unk), ("seperator", sep), ("padding", pad), ("mask", mask)]
    {
        let from_name = text.as_deref().and_then(id_of);
        let config_key = match key {
            "unknown" => "unk_token_id".to_string(),
            "seperator" => "sep_token_id".to_string(),
            "padding" => "pad_token_id".to_string(),
            other => format!("{other}_token_id"),
        };
        let id = from_name.or_else(|| config[&config_key].as_u64());
        if let Some(id) = id.filter(|&id| (id as usize) < size) {
            meta.insert(format!("tokenizer.ggml.{key}_token_id"), TypedValue::U32(id as u32));
        }
    }
    let _ = &cls;
    if let Some(clean) = config_file["clean_up_tokenization_spaces"].as_bool() {
        meta.insert("tokenizer.ggml.clean_spaces".into(), TypedValue::Bool(clean));
    }
    Ok(())
}

/// `tensor` without its first `rows` rows (the position table of XLM-RoBERTa, `position_offset`), in float32.
fn without_first_rows(root: &Path, tensor: CanonicalTensor, rows: usize) -> Result<CanonicalTensor> {
    let [n, width] = match tensor.shape.as_slice() {
        [n, w] => [*n as usize, *w as usize],
        _ => return Err(unsupported(root, "the position table is not a matrix")),
    };
    let mut values: Vec<f32> = Vec::new();
    crate::dtype::to_f32(tensor.dtype, tensor.data.bytes()?, &mut values)?;
    if n < rows || values.len() != n * width {
        return Err(unsupported(root, "the position table has fewer rows than pad_token_id + 1"));
    }
    let bytes: Vec<u8> = values[rows * width..].iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(CanonicalTensor {
        dtype: crate::dtype::DTypeId::Float32,
        shape: vec![(n - rows) as u64, width as u64],
        data: crate::canonical::TensorData::from_bytes(&bytes)?,
        ..tensor
    })
}

/// A Nomic BERT checkpoint's tensor as the converter writes it, and how its values change.
enum Nomic {
    /// Written as it is.
    Plain(String),
    /// `expert_view`: one `[experts * n_inner, n_embd]` tensor split per expert, `[experts, n_inner, n_embd]` (same bytes).
    View(String),
    /// `expert_view_t`: the same split, each expert's matrix then transposed, `[experts, n_embd, n_inner]`.
    ViewTransposed(String),
    /// The experts' shared bias, which the converter drops and the publisher's model adds: kept under the name
    /// `blk.{N}.ffn_exps.bias`, which only this reader writes.
    ExpertsBias(String),
}

/// The GGUF name of a NomicBertModel checkpoint tensor, `None` for what the converter drops.
///
/// The names of nomic-embed-text-v1.5's gated blocks (`mlp.fc11` up, `mlp.fc12` gate, `mlp.fc2`), of v2-moe's dense
/// blocks (`mlp.fc1`, `mlp.fc2`) and of its expert blocks (the router, and `mlp.experts.mlp.w1` and `w2`, which have
/// no `.weight` suffix); BertModel's own drops (`embeddings.position_ids`, `pooler.dense.*`) apply, and a leading
/// `model.` is removed.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py NomicBertModel.filter_tensors, NomicBertModel.modify_tensors
// UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/tensor_mapping.py TensorNameMap: the nomic-bert entries
fn nomic_name(name: &str) -> Option<Nomic> {
    let name = name.strip_prefix("model.").unwrap_or(name);
    let top = match name {
        "embeddings.word_embeddings.weight" => Some("token_embd.weight"),
        "embeddings.token_type_embeddings.weight" => Some("token_types.weight"),
        "emb_ln.weight" => Some("token_embd_norm.weight"),
        "emb_ln.bias" => Some("token_embd_norm.bias"),
        _ => None,
    };
    if let Some(top) = top {
        return Some(Nomic::Plain(top.into()));
    }
    let (block, tail) = name.strip_prefix("encoder.layers.")?.split_once('.')?;
    let role = |r: &str| format!("blk.{block}.{r}");
    Some(match tail {
        "attn.Wqkv.weight" => Nomic::Plain(role("attn_qkv.weight")),
        "attn.Wqkv.bias" => Nomic::Plain(role("attn_qkv.bias")),
        "attn.out_proj.weight" => Nomic::Plain(role("attn_output.weight")),
        "attn.out_proj.bias" => Nomic::Plain(role("attn_output.bias")),
        "norm1.weight" => Nomic::Plain(role("attn_output_norm.weight")),
        "norm1.bias" => Nomic::Plain(role("attn_output_norm.bias")),
        "norm2.weight" => Nomic::Plain(role("layer_output_norm.weight")),
        "norm2.bias" => Nomic::Plain(role("layer_output_norm.bias")),
        "mlp.fc11.weight" | "mlp.fc1.weight" => Nomic::Plain(role("ffn_up.weight")),
        "mlp.fc1.bias" => Nomic::Plain(role("ffn_up.bias")),
        "mlp.fc12.weight" => Nomic::Plain(role("ffn_gate.weight")),
        "mlp.fc2.weight" => Nomic::Plain(role("ffn_down.weight")),
        "mlp.fc2.bias" => Nomic::Plain(role("ffn_down.bias")),
        "mlp.router.layer.weight" => Nomic::Plain(role("ffn_gate_inp.weight")),
        "mlp.experts.mlp.w1" => Nomic::View(role("ffn_up_exps.weight")),
        "mlp.experts.mlp.w2" => Nomic::ViewTransposed(role("ffn_down_exps.weight")),
        "mlp.experts.bias" => Nomic::ExpertsBias(role("ffn_exps.bias")),
        _ => return None,
    })
}

/// A float32 tensor of `shape` holding `values`.
fn f32_tensor(name: String, shape: Vec<u64>, values: &[f32]) -> Result<CanonicalTensor> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(CanonicalTensor {
        name,
        dtype: crate::dtype::DTypeId::Float32,
        shape,
        data: crate::canonical::TensorData::from_bytes(&bytes)?,
        attrs: Metadata::new(),
    })
}

/// The GGUF file a Nomic BERT directory makes (nomic-embed-text-v1.5, nomic-embed-text-v2-moe), in memory.
///
/// The hyperparameters are read through nomic's GPT-2-style names (`n_layer`, `n_embd`, `n_inner`, `n_head`,
/// `layer_norm_epsilon`, `rotary_emb_base`, `num_experts`), `context_length` is `n_positions` as
/// `NomicBertModel.__init__` rewrites it, and the vocabulary is BertModel's for a WordPiece `tokenizer.json` and
/// XLM-RoBERTa's for a Unigram one.
///
/// DECISION: from the publisher's directory a nomic-bert-moe model keeps each expert block's shared bias
/// (`mlp.experts.bias`, which the converter drops) and uses the exact GELU, as the publisher's code does; the file says
/// so in the key `tenslib.encoder.gelu` (`exact`), which only this reader writes. The vectors are then the publisher's
/// (pooled cosine 0.9996 from the converted GGUF file's). Following the converter instead was the alternative:
/// it gives the converted file's vectors rather than the publisher's, for a directory that is the publisher's own.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py NomicBertModel.__init__
fn nomic_file(root: &Path, directory: &HfDirectory) -> Result<CanonicalFile> {
    let config = &directory.config;
    let uint = |key: &str| config[key].as_u64().map(|v| v as u32);
    let need = |key: &str| uint(key).ok_or_else(|| unsupported(root, format!("config.json has no {key}")));
    let moe = uint("moe_every_n_layers").is_some_and(|n| n != 0);
    let arch = if moe { "nomic-bert-moe" } else { "nomic-bert" };
    let mut meta = Metadata::new();
    meta.insert("general.architecture".into(), TypedValue::String(arch.into()));
    let name = root.file_name().and_then(|n| n.to_str()).unwrap_or(arch);
    meta.insert("general.name".into(), TypedValue::String(name.split('@').next().unwrap_or(name).into()));
    // NomicBertModel.__init__: n_positions 8192 with max_trained_positions 2048 is written as 2048; 2048 with 2048 as 512;
    // any other pair raises.
    let context = match (uint("max_position_embeddings"), uint("n_positions"), uint("max_trained_positions")) {
        (Some(n), _, _) => n,
        (None, Some(8192), Some(2048)) => 2048,
        (None, Some(2048), Some(2048)) => 512,
        _ => return Err(unsupported(root, "n_positions and max_trained_positions are a pair the converter refuses")),
    };
    let ff =
        uint("n_inner").or(uint("intermediate_size")).ok_or_else(|| unsupported(root, "config.json has no n_inner"))?;
    for (key, value) in [
        ("context_length", context),
        ("embedding_length", need("n_embd")?),
        ("feed_forward_length", ff),
        ("block_count", need("n_layer")?),
        ("attention.head_count", need("n_head")?),
    ] {
        meta.insert(format!("{arch}.{key}"), TypedValue::U32(value));
    }
    let eps = config["layer_norm_epsilon"]
        .as_f64()
        .ok_or_else(|| unsupported(root, "config.json has no layer_norm_epsilon"))?;
    meta.insert(format!("{arch}.attention.layer_norm_epsilon"), TypedValue::F32(eps as f32));
    meta.insert(format!("{arch}.attention.causal"), TypedValue::Bool(false));
    if let Some(base) = config["rotary_emb_base"].as_f64() {
        meta.insert(format!("{arch}.rope.freq_base"), TypedValue::F32(base as f32));
    }
    if let Some(head_dim) = uint("head_dim") {
        meta.insert(format!("{arch}.attention.key_length"), TypedValue::U32(head_dim));
        meta.insert(format!("{arch}.attention.value_length"), TypedValue::U32(head_dim));
    }
    if let Some(pooling) = pooling_type(root)? {
        meta.insert(format!("{arch}.pooling_type"), TypedValue::U32(pooling));
    }
    let experts = uint("num_experts").unwrap_or(0) as usize;
    if moe {
        meta.insert(format!("{arch}.moe_every_n_layers"), TypedValue::U32(need("moe_every_n_layers")?));
        meta.insert(format!("{arch}.expert_count"), TypedValue::U32(need("num_experts")?));
        meta.insert(format!("{arch}.expert_used_count"), TypedValue::U32(need("moe_top_k")?));
        meta.insert("tenslib.encoder.gelu".into(), TypedValue::String("exact".into()));
    }
    // The vocabulary by the model type of tokenizer.json (`vocab_xlmroberta` for a Unigram one).
    let tokenizer = read_json(root, "tokenizer.json").ok_or_else(|| unsupported(root, "no tokenizer.json"))?;
    match tokenizer["model"]["type"].as_str() {
        Some("Unigram") => {
            for (key, value) in crate::tokenizer::hf_vocab::vocab_xlmroberta(root, config, moe)?.iter() {
                meta.insert(key.to_string(), value.clone());
            }
        }
        _ => vocabulary(root, config, &mut meta)?,
    }
    let weights = directory.read_weights(&ReadOptions::default()).map_err(|e| match e {
        Error::Io { .. } => unsupported(root, "no safetensors weights (a pytorch_model.bin is not read)"),
        other => other,
    })?;
    let (n_inner, n_embd) = (ff as usize, need("n_embd")? as usize);
    let mut tensors: Vec<CanonicalTensor> = Vec::new();
    for file in &weights.files {
        for tensor in &file.tensors {
            let Some(mapped) = nomic_name(&tensor.name) else { continue };
            let values = |t: &CanonicalTensor| -> Result<Vec<f32>> {
                let mut out = Vec::new();
                crate::dtype::to_f32(t.dtype, t.data.bytes()?, &mut out)?;
                Ok(out)
            };
            tensors.push(match mapped {
                Nomic::Plain(name) | Nomic::ExpertsBias(name) => CanonicalTensor { name, ..tensor.clone() },
                Nomic::View(name) => {
                    if experts == 0 || tensor.shape != [(experts * n_inner) as u64, n_embd as u64] {
                        return Err(unsupported(
                            root,
                            format!("{}: shape {:?} is not [experts * n_inner, n_embd]", tensor.name, tensor.shape),
                        ));
                    }
                    CanonicalTensor {
                        name,
                        shape: vec![experts as u64, n_inner as u64, n_embd as u64],
                        ..tensor.clone()
                    }
                }
                Nomic::ViewTransposed(name) => {
                    if experts == 0 || tensor.shape != [(experts * n_inner) as u64, n_embd as u64] {
                        return Err(unsupported(
                            root,
                            format!("{}: shape {:?} is not [experts * n_inner, n_embd]", tensor.name, tensor.shape),
                        ));
                    }
                    let all = values(tensor)?;
                    let mut out = vec![0.0f32; all.len()];
                    for e in 0..experts {
                        let m = &all[e * n_inner * n_embd..(e + 1) * n_inner * n_embd];
                        for r in 0..n_inner {
                            for c in 0..n_embd {
                                out[e * n_inner * n_embd + c * n_inner + r] = m[r * n_embd + c];
                            }
                        }
                    }
                    f32_tensor(name, vec![experts as u64, n_embd as u64, n_inner as u64], &out)?
                }
            });
        }
    }
    if tensors.is_empty() {
        return Err(unsupported(root, "the directory's weights hold no Nomic BERT tensors"));
    }
    let provenance =
        Provenance { format_id: "gguf", version: None, source_path: root.to_path_buf(), warnings: Vec::new() };
    Ok(CanonicalFile { tensors, metadata: meta, provenance })
}

/// The GGUF file a BERT model directory makes, in memory.
///
/// # Errors
///
/// [`Error::Unsupported`] for a directory that is not BERT, whose weights are not safetensors, whose pooling mode the
/// converter does not write, or whose vocabulary is not a WordPiece `tokenizer.json`; the readers' errors.
pub fn encoder_file(root: &Path) -> Result<CanonicalFile> {
    if !is_directory_encoder(root) {
        return Err(unsupported(root, "this is not a BERT model directory (its config.json does not name BertModel)"));
    }
    let directory = HfDirectory::open(root)?;
    let config = &directory.config;
    if config["architectures"][0].as_str() == Some("NomicBertModel") {
        return nomic_file(root, &directory);
    }
    let number = |key: &str| {
        config[key].as_u64().map(|v| v as u32).ok_or_else(|| unsupported(root, format!("config.json has no {key}")))
    };
    let xlm = config["architectures"][0].as_str().is_some_and(|a| a.starts_with("XLMRoberta"));
    // XLMRobertaModel: "position embeddings start at pad_token_id + 1, so just chop down the weight tensor", and
    // max_position_embeddings is lowered by the same number.
    let position_offset = match (xlm, config["pad_token_id"].as_u64()) {
        (true, Some(pad)) => Some(pad as usize + 1),
        _ => None,
    };
    let mut meta = Metadata::new();
    meta.insert("general.architecture".into(), TypedValue::String("bert".into()));
    let name = root.file_name().and_then(|n| n.to_str()).unwrap_or("bert");
    meta.insert("general.name".into(), TypedValue::String(name.split('@').next().unwrap_or(name).into()));
    for (key, value) in [
        ("context_length", number("max_position_embeddings")? - position_offset.unwrap_or(0) as u32),
        ("embedding_length", number("hidden_size")?),
        ("feed_forward_length", number("intermediate_size")?),
        ("block_count", number("num_hidden_layers")?),
        ("attention.head_count", number("num_attention_heads")?),
    ] {
        meta.insert(format!("bert.{key}"), TypedValue::U32(value));
    }
    let eps =
        config["layer_norm_eps"].as_f64().ok_or_else(|| unsupported(root, "config.json has no layer_norm_eps"))?;
    meta.insert("bert.attention.layer_norm_epsilon".into(), TypedValue::F32(eps as f32));
    meta.insert("bert.attention.causal".into(), TypedValue::Bool(false));
    if let Some(pooling) = pooling_type(root)? {
        meta.insert("bert.pooling_type".into(), TypedValue::U32(pooling));
    }
    if xlm {
        // XLM-RoBERTa's vocabulary: the Unigram vocabulary of sentencepiece.bpe.model.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py BertModel._xlmroberta_set_vocab
        for (key, value) in crate::tokenizer::hf_vocab::vocab_xlmroberta(root, config, false)?.iter() {
            meta.insert(key.to_string(), value.clone());
        }
    } else {
        vocabulary(root, config, &mut meta)?;
    }
    // BertModel.set_gguf_parameters: a sequence classifier's labels, `classifier.output_labels`, unless they are the two
    // placeholders LABEL_0 and LABEL_1 (then the converter forgets them).
    if let Some(labels) = config["id2label"].as_object().filter(|l| !l.is_empty()) {
        let mut by_id: Vec<(&String, &Value)> = labels.iter().collect();
        by_id.sort_by_key(|(k, _)| k.parse::<u64>().unwrap_or(u64::MAX));
        let names: Vec<String> = by_id.iter().filter_map(|(_, v)| v.as_str().map(str::to_string)).collect();
        if !(names.len() == 2 && labels.get("0").and_then(Value::as_str) == Some("LABEL_0")) {
            meta.insert("bert.classifier.output_labels".into(), TypedValue::Array(ArrayValue::String(names)));
        }
    }

    let weights = directory.read_weights(&ReadOptions::default()).map_err(|e| match e {
        Error::Io { .. } => unsupported(root, "no safetensors weights (a pytorch_model.bin is not read)"),
        other => other,
    })?;
    // BertForSequenceClassification has its own converter class, which renames pooler.dense to classifier.dense:
    // the pooler is kept as `cls`, and the file gets bert.classifier.activation `tanh`. BertModel still drops it.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/bert.py BertForSequenceClassification
    let keeps_pooler = config["architectures"][0].as_str() == Some("BertForSequenceClassification");
    if keeps_pooler {
        meta.insert("bert.classifier.activation".into(), TypedValue::String("tanh".into()));
    }
    let mut tensors: Vec<CanonicalTensor> = Vec::new();
    for file in &weights.files {
        for tensor in &file.tensors {
            let pooler = tensor.name.strip_prefix("bert.").unwrap_or(&tensor.name).strip_prefix("pooler.dense.");
            let name = match pooler {
                Some(kind) if keeps_pooler => Some(format!("cls.{kind}")),
                _ => gguf_name(&tensor.name),
            };
            if let Some(gguf) = name {
                let mut renamed = CanonicalTensor { name: gguf, ..tensor.clone() };
                if let (Some(offset), "position_embd.weight") = (position_offset, renamed.name.as_str()) {
                    renamed = without_first_rows(root, renamed, offset)?;
                }
                tensors.push(renamed);
            }
        }
    }
    if tensors.is_empty() {
        return Err(unsupported(root, "the directory's weights hold no BERT tensors"));
    }
    let provenance =
        Provenance { format_id: "gguf", version: None, source_path: root.to_path_buf(), warnings: Vec::new() };
    Ok(CanonicalFile { tensors, metadata: meta, provenance })
}

#[cfg(test)]
mod tests {
    use super::gguf_name;

    /// The table of `bert_tensor_names_to_gguf` and its rewrites: the leading `bert.`, `gamma` and `beta`, and what is
    /// dropped.
    #[test]
    fn checkpoint_names_become_the_converters() {
        let name = |s: &str| gguf_name(s);
        assert_eq!(name("embeddings.word_embeddings.weight").as_deref(), Some("token_embd.weight"));
        assert_eq!(name("bert.embeddings.LayerNorm.gamma").as_deref(), Some("token_embd_norm.weight"));
        assert_eq!(name("embeddings.LayerNorm.beta").as_deref(), Some("token_embd_norm.bias"));
        assert_eq!(name("encoder.layer.7.attention.self.key.bias").as_deref(), Some("blk.7.attn_k.bias"));
        assert_eq!(
            name("encoder.layer.7.attention.output.LayerNorm.weight").as_deref(),
            Some("blk.7.attn_output_norm.weight")
        );
        assert_eq!(name("encoder.layer.11.intermediate.dense.weight").as_deref(), Some("blk.11.ffn_up.weight"));
        assert_eq!(name("encoder.layer.11.output.dense.weight").as_deref(), Some("blk.11.ffn_down.weight"));
        assert_eq!(name("encoder.layer.0.output.LayerNorm.bias").as_deref(), Some("blk.0.layer_output_norm.bias"));
        assert_eq!(name("classifier.weight").as_deref(), Some("cls.output.weight"));
        for dropped in
            ["embeddings.position_ids", "pooler.dense.weight", "cls.predictions.bias", "cls.seq_relationship.weight"]
        {
            assert_eq!(name(dropped), None, "{dropped}");
        }
    }
}
