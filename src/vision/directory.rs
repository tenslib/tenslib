//! # A vision tower from a Hugging Face model directory
//!
//! A model published as a directory holds its vision tower's weights beside the language model's (`model.visual.*`
//! for Qwen3.5, `model.vision_tower.*` and `model.embed_vision.*` for Gemma 4, `model.vision_tower.*`, `model.vision_adapter.*` and
//! `model.vision_projection.*` for Muse Glimmer). A GGUF converter writes them,
//! renamed and rearranged, as a second GGUF, the projector file; this module does the same in memory, so that a
//! directory shows pictures without that file:
//!
//! ```text
//!   model directory --read weights--> tensors by their checkpoint names
//!                   --rename, rearrange the few that need it--> the tensors of a projector file
//!                   --config.json, preprocessor_config.json--> its `clip.*` keys
//!                   --> a CanonicalFile, which the towers read as they read a projector GGUF
//! ```
//!
//! The weights are not widened or copied where they need no rearranging: a BF16 matrix stays BF16 (the products
//! widen each row to float32, which gives exactly the values of an F32 projector file), and the file's
//! 1-element and patch-kernel tensors, which the converter writes as float32, are made float32 here.
//!
//! The names, the rearrangements (a Conv3d kernel's two temporal frames, the patch projection from HWC to CHW order,
//! a 0-dimensional bound as a 1-element vector), the keys and the data types are those of the GGUF converter.
//! The result was compared with the converter's output byte for byte (154 of 154 tensors for Qwen/Qwen3.5-0.8B,
//! 659 of 659 for google/gemma-4-E2B-it).
//!
//! This module does not read the audio tower of Gemma 4 or the language model's tensors.

// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen3vl.py Qwen3VLVisionModel.set_gguf_parameters, .modify_tensors
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwenvl.py Qwen2VLVisionModel.set_gguf_parameters, .modify_tensors
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4VisionAudioModel.set_gguf_parameters, .modify_tensors

use std::path::Path;

use serde_json::Value;

use crate::canonical::{ArrayValue, CanonicalFile, CanonicalTensor, Metadata, Provenance, TensorData, TypedValue};
use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::formats::hf_dir::HfDirectory;
use crate::formats::policy::ReadOptions;

/// Which kind of tower a directory holds, from its `config.json`'s architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Qwen3Vl,
    Qwen25Vl,
    Gemma4,
    Muse,
}

fn unsupported(root: &Path, detail: impl Into<String>) -> Error {
    Error::Unsupported { path: root.to_path_buf(), detail: detail.into() }
}

/// The kind of vision tower the directory's `config.json` names, where it holds one.
fn kind_of(config: &Value) -> Option<Kind> {
    let architecture = config["architectures"][0].as_str()?;
    let has_tower = config.get("vision_config").is_some_and(|vision| !vision.is_null());
    match architecture {
        "Qwen3_5ForConditionalGeneration" | "Qwen3VLForConditionalGeneration" if has_tower => Some(Kind::Qwen3Vl),
        "Qwen2_5_VLForConditionalGeneration" if has_tower => Some(Kind::Qwen25Vl),
        "Gemma4ForConditionalGeneration" if has_tower => Some(Kind::Gemma4),
        "MuseGlimmerForConditionalGeneration" if has_tower => Some(Kind::Muse),
        _ => None,
    }
}

/// Whether the model directory `root` holds a vision tower this crate can run: its `config.json` says it is a
/// model with one (Qwen3.5, Qwen3-VL, Gemma 4), without reading any weights.
pub fn has_tower(root: &Path) -> bool {
    root.is_dir()
        && std::fs::read_to_string(root.join("config.json"))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .is_some_and(|config| kind_of(&config).is_some())
}

/// What the converter does to a tensor besides renaming it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transform {
    None,
    /// `x[:, :, 0]` of a Conv3d kernel `[out, in, 2, ps, ps]`.
    Frame0,
    /// `x[:, :, 1]`.
    Frame1,
    /// `x.reshape(n, ps, ps, 3).permute(0, 3, 1, 2)`.
    PatchHwcToChw,
    /// A 0-dimensional tensor as a 1-element vector.
    UnsqueezeScalar,
    /// Third `i` of a fused tensor along its first axis (Q, K or V of a vision qkv).
    Third(usize),
    /// Frame `i` of a patch projection over two frames, `[out, 2 * 3 * ps * ps]`, as a kernel `[out, 3, ps, ps]`.
    LinearFrame(usize),
    /// The rows of each of `heads` heads, the first half of which turn with the second (transformers' `rotate_half`), reordered so
    /// that a pair is two neighbours: rows 2 j and 2 j + 1 are the head's rows j and j + d / 2.
    PairRows {
        /// The heads.
        heads: usize,
    },
}

/// What a checkpoint tensor becomes: the names it has in a projector file, each with what is done to it.
type Renamed = Vec<(String, Transform)>;

/// The name Qwen's tower has `name` in a projector file, and what is done to it. `None` for what the converter drops
/// (the language model's tensors) and for what this module does not convert.
fn qwen_name(name: &str) -> Option<Renamed> {
    let rest = name.strip_prefix("model.visual.")?;
    let one = |gguf: String| Some(vec![(gguf, Transform::None)]);
    match rest {
        "patch_embed.proj.weight" => Some(vec![
            ("v.patch_embd.weight".into(), Transform::Frame0),
            ("v.patch_embd.weight.1".into(), Transform::Frame1),
        ]),
        "patch_embed.proj.bias" => one("v.patch_embd.bias".into()),
        "pos_embed.weight" => one("v.position_embd.weight".into()),
        _ => {
            if let Some(tail) = rest.strip_prefix("merger.") {
                let (part, kind) = tail.rsplit_once('.')?;
                let part = match part {
                    "norm" => "v.post_ln",
                    "linear_fc1" => "mm.0",
                    "linear_fc2" => "mm.2",
                    _ => return None,
                };
                return one(format!("{part}.{kind}"));
            }
            let (block, tail) = rest.strip_prefix("blocks.")?.split_once('.')?;
            let (part, kind) = tail.rsplit_once('.')?;
            let part = match part {
                "norm1" => "ln1",
                "norm2" => "ln2",
                "attn.qkv" => "attn_qkv",
                "attn.proj" => "attn_out",
                "mlp.linear_fc1" => "ffn_up",
                "mlp.linear_fc2" => "ffn_down",
                _ => return None,
            };
            one(format!("v.blk.{block}.{part}.{kind}"))
        }
    }
}

/// The name a Qwen3-VL DeepStack merger tensor has in a projector file, given the config's
/// `vision_config.deepstack_visual_indexes`.
///
/// `model.visual.deepstack_merger_list.{D}.{norm,linear_fc1,linear_fc2}.{weight,bias}` becomes
/// `v.deepstack.{L}.{norm,fc1,fc2}.*`, where L is entry D of `vision_config.deepstack_visual_indexes` (8, 16, 24
/// for Qwen3-VL-8B). `None` for any other name; an index beyond the list makes the converter fail, and is an
/// error here.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen3vl.py Qwen3VLVisionModel.modify_tensors
fn qwen_deepstack_name(root: &Path, name: &str, indexes: &[u64]) -> Result<Option<Renamed>> {
    let Some(rest) = name.strip_prefix("model.visual.deepstack_merger_list.") else {
        return Ok(None);
    };
    let bad = || unsupported(root, format!("{name}: not a DeepStack merger tensor"));
    let (d, tail) = rest.split_once('.').ok_or_else(bad)?;
    let (part, kind) = tail.rsplit_once('.').ok_or_else(bad)?;
    let part = match part {
        "norm" => "norm",
        "linear_fc1" => "fc1",
        "linear_fc2" => "fc2",
        _ => return Err(bad()),
    };
    let d: usize = d.parse().map_err(|_| bad())?;
    let layer = indexes
        .get(d)
        .ok_or_else(|| unsupported(root, format!("{name}: deepstack_visual_indexes has {} entries", indexes.len())))?;
    Ok(Some(vec![(format!("v.deepstack.{layer}.{part}.{kind}"), Transform::None)]))
}

/// As [`qwen_name`], for Qwen2.5-VL's tower.
///
/// Only `visual.*` tensors are kept. The joint `attn.qkv` rows (and bias) are split in three, Q, K and V in that
/// order, and the Conv3d patch kernel into its two temporal frames.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwenvl.py Qwen2VLVisionModel.modify_tensors
fn qwen25_name(name: &str) -> Option<Renamed> {
    let rest = name.strip_prefix("visual.")?;
    let one = |gguf: String| Some(vec![(gguf, Transform::None)]);
    match rest {
        "patch_embed.proj.weight" => {
            return Some(vec![
                ("v.patch_embd.weight".into(), Transform::Frame0),
                ("v.patch_embd.weight.1".into(), Transform::Frame1),
            ]);
        }
        "merger.ln_q.weight" => return one("v.post_ln.weight".into()),
        _ => {}
    }
    if let Some(tail) = rest.strip_prefix("merger.mlp.") {
        let (index, kind) = tail.split_once('.')?;
        return match index {
            "0" | "2" => one(format!("mm.{index}.{kind}")),
            _ => None,
        };
    }
    let (block, tail) = rest.strip_prefix("blocks.")?.split_once('.')?;
    let (part, kind) = tail.rsplit_once('.')?;
    if part == "attn.qkv" {
        return Some(
            ["attn_q", "attn_k", "attn_v"]
                .iter()
                .enumerate()
                .map(|(i, q)| (format!("v.blk.{block}.{q}.{kind}"), Transform::Third(i)))
                .collect(),
        );
    }
    let part = match part {
        "norm1" => "ln1",
        "norm2" => "ln2",
        "attn.proj" => "attn_out",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        _ => return None,
    };
    one(format!("v.blk.{block}.{part}.{kind}"))
}

/// As [`qwen_name`], for Gemma 4's tower.
fn gemma_name(name: &str) -> Option<Renamed> {
    let one = |gguf: String, transform| Some(vec![(gguf, transform)]);
    match name {
        "model.embed_vision.embedding_projection.weight" => {
            return one("mm.input_projection.weight".into(), Transform::None);
        }
        "model.vision_tower.patch_embedder.input_proj.weight" => {
            return one("v.patch_embd.weight".into(), Transform::PatchHwcToChw);
        }
        "model.vision_tower.patch_embedder.position_embedding_table" => {
            return one("v.position_embd.weight".into(), Transform::None);
        }
        // The larger models standardize the pooled values (`standardize: true`): std_bias and std_scale become
        // v.std_bias and v.std_scale, of 1152 values, F32, without a .weight suffix and without a transform.
        // UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/tensor_mapping.py V_STD_BIAS, V_STD_SCALE
        "model.vision_tower.std_bias" => return one("v.std_bias".into(), Transform::None),
        "model.vision_tower.std_scale" => return one("v.std_scale".into(), Transform::None),
        _ => {}
    }
    let rest = name.strip_prefix("model.vision_tower.encoder.layers.")?;
    let (block, tail) = rest.split_once('.')?;
    let norm = |part: &str| one(format!("v.blk.{block}.{part}.weight"), Transform::None);
    match tail {
        "input_layernorm.weight" => return norm("ln1"),
        "post_attention_layernorm.weight" => return norm("attn_post_norm"),
        "pre_feedforward_layernorm.weight" => return norm("ln2"),
        "post_feedforward_layernorm.weight" => return norm("ffn_post_norm"),
        "self_attn.q_norm.weight" => return norm("attn_q_norm"),
        "self_attn.k_norm.weight" => return norm("attn_k_norm"),
        _ => {}
    }
    // A linear: its weight (`.linear.weight`) and its four bounds, beside it.
    let (layer, field) = tail.rsplit_once('.')?;
    let (layer, field) = match field {
        "weight" => (layer.strip_suffix(".linear")?, "weight"),
        "input_min" | "input_max" | "output_min" | "output_max" => (layer, field),
        _ => return None,
    };
    let part = match layer {
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_out",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        _ => return None,
    };
    let transform = if field == "weight" { Transform::None } else { Transform::UnsqueezeScalar };
    one(format!("v.blk.{block}.{part}.{field}"), transform)
}

/// A new float32 tensor of `values`.
/// The name Muse Glimmer's tower has `name` in a projector file, and what is done to it; `heads` is the tower's.
// UPSTREAM llama.cpp 9835ebd03ce7 conversion/muse_glimmer.py MuseGlimmerVisionModel.modify_tensors
fn muse_name(name: &str, heads: usize) -> Option<Renamed> {
    let one = |gguf: String| Some(vec![(gguf, Transform::None)]);
    match name {
        "model.vision_adapter.fc1.weight" => return one("mm.0.weight".into()),
        "model.vision_adapter.fc2.weight" => return one("mm.1.weight".into()),
        "model.vision_projection.weight" => return one("mm.2.weight".into()),
        _ => {}
    }
    let rest = name.strip_prefix("model.vision_tower.")?;
    if rest == "patch_embedder.patch_embedding.weight" {
        return Some(vec![
            ("v.patch_embd.weight".into(), Transform::LinearFrame(0)),
            ("v.patch_embd.weight.1".into(), Transform::LinearFrame(1)),
        ]);
    }
    if rest == "patch_embedder.position_embedding_table.weight" {
        return one("v.position_embd.weight".into());
    }
    let (part, kind) = rest.rsplit_once('.')?;
    match part {
        "ln_pre" => return one(format!("v.pre_ln.{kind}")),
        "ln_post" => return one(format!("v.post_ln.{kind}")),
        _ => {}
    }
    let (block, part) = part.strip_prefix("layers.")?.split_once('.')?;
    let (part, transform) = match part {
        "norm1" => ("ln1", Transform::None),
        "norm2" => ("ln2", Transform::None),
        "attn.q_proj" => ("attn_q", Transform::PairRows { heads }),
        "attn.k_proj" => ("attn_k", Transform::PairRows { heads }),
        "attn.v_proj" => ("attn_v", Transform::None),
        "attn.proj" => ("attn_out", Transform::None),
        "mlp.fc1" => ("ffn_up", Transform::None),
        "mlp.fc2" => ("ffn_down", Transform::None),
        _ => return None,
    };
    Some(vec![(format!("v.blk.{block}.{part}.{kind}"), transform)])
}

fn f32_tensor(name: String, shape: Vec<u64>, values: &[f32]) -> Result<CanonicalTensor> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data = TensorData::from_bytes(&bytes)?;
    Ok(CanonicalTensor { name, dtype: DTypeId::Float32, shape, data, attrs: Metadata::new() })
}

/// What a tensor becomes under `transform`: itself for none, else a float32 tensor of the rearranged values.
fn transformed(root: &Path, gguf: String, tensor: &CanonicalTensor, transform: Transform) -> Result<CanonicalTensor> {
    if transform == Transform::None {
        return Ok(CanonicalTensor { name: gguf, ..tensor.clone() });
    }
    // The first, second or last third of the first axis: whole rows, taken as the stored bytes.
    if let Transform::Third(i) = transform {
        let rows = tensor.shape.first().copied().unwrap_or(0);
        if rows == 0 || !rows.is_multiple_of(3) {
            return Err(unsupported(root, format!("{}: {:?} is not three equal parts", tensor.name, tensor.shape)));
        }
        let part = tensor.data.len() / 3;
        let data = TensorData::from_bytes(&tensor.data.bytes()?[i * part..(i + 1) * part])?;
        let mut shape = tensor.shape.clone();
        shape[0] = rows / 3;
        return Ok(CanonicalTensor { name: gguf, shape, data, ..tensor.clone() });
    }
    // Whole rows in another order, taken as the stored bytes.
    if let Transform::PairRows { heads } = transform {
        let rows = tensor.shape.first().copied().unwrap_or(0) as usize;
        if rows == 0 || heads == 0 || !rows.is_multiple_of(2 * heads) {
            return Err(unsupported(
                root,
                format!("{}: {:?} is not {heads} heads of pairs", tensor.name, tensor.shape),
            ));
        }
        let (bytes, d) = (tensor.data.bytes()?, rows / heads);
        let row = bytes.len() / rows;
        let mut ordered = Vec::with_capacity(bytes.len());
        for r in 0..rows {
            let (head, i) = (r / d, r % d);
            let from = head * d + i / 2 + i % 2 * (d / 2);
            ordered.extend_from_slice(&bytes[from * row..(from + 1) * row]);
        }
        return Ok(CanonicalTensor { name: gguf, data: TensorData::from_bytes(&ordered)?, ..tensor.clone() });
    }
    let mut values = Vec::new();
    crate::dtype::to_f32(tensor.dtype, tensor.data.bytes()?, &mut values)?;
    let shape: Vec<usize> = tensor.shape.iter().map(|&d| d as usize).collect();
    let bad = |what: &str| unsupported(root, format!("{}: {what} (shape {:?})", tensor.name, tensor.shape));
    match transform {
        Transform::None | Transform::Third(_) | Transform::PairRows { .. } => unreachable!("returned above"),
        Transform::LinearFrame(frame) => {
            let [n, columns] = shape[..] else { return Err(bad("not a patch projection")) };
            let ps = ((columns / 6) as f64).sqrt().round() as usize;
            if ps * ps * 6 != columns {
                return Err(bad("its rows are not two frames of patches of 3 channels"));
            }
            let half = columns / 2;
            let chosen: Vec<f32> =
                values.chunks_exact(columns).flat_map(|row| &row[frame * half..(frame + 1) * half]).copied().collect();
            f32_tensor(gguf, vec![n as u64, 3, ps as u64, ps as u64], &chosen)
        }
        Transform::Frame0 | Transform::Frame1 => {
            let [out, channels, frames, h, w] = shape[..] else { return Err(bad("not a Conv3d kernel")) };
            let frame = usize::from(transform == Transform::Frame1);
            if frame >= frames {
                return Err(bad("has fewer temporal frames than the table says"));
            }
            let mut chosen = Vec::with_capacity(out * channels * h * w);
            for o in 0..out {
                for c in 0..channels {
                    let at = ((o * channels + c) * frames + frame) * h * w;
                    chosen.extend_from_slice(&values[at..at + h * w]);
                }
            }
            f32_tensor(gguf, vec![out as u64, channels as u64, h as u64, w as u64], &chosen)
        }
        Transform::PatchHwcToChw => {
            let [n, columns] = shape[..] else { return Err(bad("not a patch projection")) };
            let ps = ((columns / 3) as f64).sqrt().round() as usize;
            if ps * ps * 3 != columns {
                return Err(bad("its rows are not patches of 3 channels"));
            }
            let mut chosen = vec![0.0f32; values.len()];
            for row in 0..n {
                for c in 0..3 {
                    for y in 0..ps {
                        for x in 0..ps {
                            chosen[((row * 3 + c) * ps + y) * ps + x] = values[row * columns + (y * ps + x) * 3 + c];
                        }
                    }
                }
            }
            f32_tensor(gguf, vec![n as u64, 3, ps as u64, ps as u64], &chosen)
        }
        Transform::UnsqueezeScalar => {
            if !shape.is_empty() {
                return Err(bad("is not a scalar"));
            }
            f32_tensor(gguf, vec![1], &values)
        }
    }
}

fn read_json(root: &Path, file: &str) -> Result<Value> {
    let path = root.join(file);
    let text = std::fs::read_to_string(&path).map_err(|source| Error::Io { path: path.clone(), source })?;
    serde_json::from_str(&text).map_err(|e| unsupported(root, format!("{file}: {e}")))
}

/// The projector file's keys, from the directory's configuration.
///
/// Each key comes from where the GGUF converter takes it.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen3vl.py Qwen3VLVisionModel.set_gguf_parameters
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4VisionAudioModel.set_gguf_parameters
fn keys(root: &Path, config: &Value, kind: Kind) -> Result<Metadata> {
    let missing = |what: &str| unsupported(root, format!("the directory's configuration has no {what}"));
    let vision = &config["vision_config"];
    let text = config.get("text_config").filter(|t| !t.is_null()).unwrap_or(config);
    let number = |names: &[&str]| names.iter().find_map(|name| vision[name].as_u64()).map(|n| n as u32);
    let mut meta = Metadata::new();
    let mut put = |key: &str, value: TypedValue| {
        meta.insert(key.to_string(), value);
    };
    put("general.architecture", TypedValue::String("clip".into()));
    put("general.type", TypedValue::String("mmproj".into()));
    put("clip.has_vision_encoder", TypedValue::Bool(true));
    put("clip.use_gelu", TypedValue::Bool(true));
    let projection = text["hidden_size"].as_u64().ok_or_else(|| missing("text hidden_size"))?;
    put("clip.vision.projection_dim", TypedValue::U32(projection as u32));
    for (key, names, what) in [
        ("clip.vision.patch_size", &["patch_size"][..], "vision patch_size"),
        ("clip.vision.embedding_length", &["hidden_size", "width", "vt_hidden_size"][..], "vision hidden_size"),
        (
            "clip.vision.feed_forward_length",
            &["intermediate_size", "vt_intermediate_size"][..],
            "vision intermediate_size",
        ),
        (
            "clip.vision.block_count",
            &["n_layers", "num_hidden_layers", "n_layer", "num_layers", "depth", "layers", "encoder_layers"][..],
            "vision depth",
        ),
        ("clip.vision.attention.head_count", &["num_attention_heads", "num_heads", "heads"][..], "vision num_heads"),
    ] {
        put(key, TypedValue::U32(number(names).ok_or_else(|| missing(what))?));
    }
    // The image normalisation: the processor's, in the file the publisher gives it in.
    let processor = match kind {
        Kind::Qwen3Vl | Kind::Qwen25Vl => read_json(root, "preprocessor_config.json")?,
        Kind::Gemma4 | Kind::Muse => read_json(root, "processor_config.json")?["image_processor"].clone(),
    };
    for (key, field) in [("clip.vision.image_mean", "image_mean"), ("clip.vision.image_std", "image_std")] {
        let values: Option<Vec<f32>> =
            processor[field].as_array().map(|a| a.iter().filter_map(|v| v.as_f64().map(|v| v as f32)).collect());
        let values = values.filter(|v| v.len() == 3).ok_or_else(|| missing(field))?;
        put(key, TypedValue::Array(ArrayValue::F32(values)));
    }
    match kind {
        Kind::Qwen3Vl => {
            put("clip.projector_type", TypedValue::String("qwen3vl_merger".into()));
            // clip.vision.image_size is the vision config's image_size or, when it has none, as the converter
            // computes it, int(sqrt(num_position_embeddings, default 2304) * patch_size, default 16). Nothing
            // here reads it (the picture's size comes from the processor's own limits).
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen3vl.py Qwen3VLVisionModel.__init__
            let size = match vision["image_size"].as_u64() {
                Some(size) => size,
                None => {
                    let positions = vision["num_position_embeddings"].as_u64().unwrap_or(2304) as f64;
                    let patch = vision["patch_size"].as_u64().unwrap_or(16) as f64;
                    (positions.sqrt() * patch) as u64
                }
            };
            put("clip.vision.image_size", TypedValue::U32(size as u32));
            if let Some(merge) = vision["spatial_merge_size"].as_u64() {
                put("clip.vision.spatial_merge_size", TypedValue::U32(merge as u32));
            }
            // The vision config has no epsilon: the converter writes the text config's rms_norm_eps.
            let eps = text["rms_norm_eps"].as_f64().unwrap_or(1e-6);
            put("clip.vision.attention.layer_norm_epsilon", TypedValue::F32(eps as f32));
            let depth = number(&["depth", "num_hidden_layers"]).unwrap_or(0) as usize;
            let deepstack: Vec<usize> = vision["deepstack_visual_indexes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|i| i.as_u64().map(|i| i as usize))
                .collect();
            put(
                "clip.vision.is_deepstack_layers",
                TypedValue::Array(ArrayValue::Bool((0..depth).map(|i| deepstack.contains(&i)).collect())),
            );
        }
        Kind::Qwen25Vl => {
            // As the converter writes them for model_type qwen2_5_vl: projector type qwen2.5vl_merger, use_silu,
            // n_wa_pattern one more than the first of fullatt_block_indexes (each next index must be that much
            // further, or the converter fails), the layer-norm epsilon the top-level rms_norm_eps (default 1e-6),
            // image_size the vision config's (default 560).
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwenvl.py Qwen2VLVisionModel.set_gguf_parameters
            meta.remove("clip.use_gelu");
            let mut put = |key: &str, value: TypedValue| {
                meta.insert(key.to_string(), value);
            };
            put("clip.projector_type", TypedValue::String("qwen2.5vl_merger".into()));
            put("clip.use_silu", TypedValue::Bool(true));
            put("clip.vision.image_size", TypedValue::U32(vision["image_size"].as_u64().unwrap_or(560) as u32));
            let full: Vec<u64> =
                vision["fullatt_block_indexes"].as_array().into_iter().flatten().filter_map(Value::as_u64).collect();
            let pattern = full.first().map(|f| f + 1).ok_or_else(|| missing("vision fullatt_block_indexes"))?;
            if full.windows(2).any(|w| w[1] - w[0] != pattern) {
                return Err(unsupported(root, format!("fullatt_block_indexes {full:?} are not evenly spaced")));
            }
            put("clip.vision.n_wa_pattern", TypedValue::U32(pattern as u32));
            let eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-6);
            put("clip.vision.attention.layer_norm_epsilon", TypedValue::F32(eps as f32));
        }
        Kind::Gemma4 => {
            put("clip.vision.projector_type", TypedValue::String("gemma4v".into()));
            // transformers' tower normalises with the vision config's rms_norm_eps; llama.cpp's converter writes its
            // layer_norm_eps, else 1e-6. Gemma 4's configs give rms_norm_eps 1e-6 and no layer_norm_eps, so both
            // come to the same; a config with only layer_norm_eps is read as the converter reads it.
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma4VisionAudioModel.set_gguf_parameters
            let eps = vision["rms_norm_eps"].as_f64().or(vision["layer_norm_eps"].as_f64()).unwrap_or(1e-6);
            put("clip.vision.attention.layer_norm_epsilon", TypedValue::F32(eps as f32));
        }
        Kind::Muse => {}
    }
    if kind == Kind::Muse {
        // 1.5 says use_ij_pos_encoding; 1.0, whose positions are read otherwise, does not.
        let of =
            if vision["use_ij_pos_encoding"].as_bool() == Some(true) { "muse-glimmer-1.5" } else { "muse-glimmer" };
        meta.insert("clip.vision.projector_type".into(), TypedValue::String(of.into()));
        let eps = vision["layer_norm_eps"].as_f64().ok_or_else(|| missing("vision layer_norm_eps"))?;
        meta.insert("clip.vision.attention.layer_norm_epsilon".into(), TypedValue::F32(eps as f32));
        let merge = vision["merge_size"].as_u64().unwrap_or(2);
        meta.insert("clip.vision.spatial_merge_size".into(), TypedValue::U32(merge as u32));
    }
    Ok(meta)
}

/// The projector file a model directory's vision tower makes, in memory.
///
/// # Errors
///
/// [`Error::Unsupported`] for a directory with no vision tower this crate runs, or a configuration that lacks what the
/// converter requires; the readers' errors for its weights.
pub fn projector_file(root: &Path) -> Result<CanonicalFile> {
    let directory = HfDirectory::open(root)?;
    let kind =
        kind_of(&directory.config).ok_or_else(|| unsupported(root, "this model directory has no vision tower"))?;
    let metadata = keys(root, &directory.config, kind)?;
    let weights = directory.read_weights(&ReadOptions::default())?;
    let rename = match kind {
        Kind::Qwen3Vl => qwen_name,
        Kind::Qwen25Vl => qwen25_name,
        Kind::Gemma4 | Kind::Muse => gemma_name,
    };
    let heads = directory.config["vision_config"]["num_attention_heads"].as_u64().unwrap_or(0) as usize;
    let deepstack: Vec<u64> = directory.config["vision_config"]["deepstack_visual_indexes"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_u64)
        .collect();
    let mut tensors = Vec::new();
    for file in &weights.files {
        for tensor in &file.tensors {
            let renamed = match kind {
                Kind::Qwen3Vl => match qwen_deepstack_name(root, &tensor.name, &deepstack)? {
                    Some(renamed) => Some(renamed),
                    None => rename(&tensor.name),
                },
                Kind::Qwen25Vl | Kind::Gemma4 => rename(&tensor.name),
                Kind::Muse => muse_name(&tensor.name, heads),
            };
            for (gguf, transform) in renamed.into_iter().flatten() {
                tensors.push(transformed(root, gguf, tensor, transform)?);
            }
        }
    }
    if tensors.is_empty() {
        return Err(unsupported(root, "the directory's weights hold no vision tower"));
    }
    let provenance =
        Provenance { format_id: "gguf", version: None, source_path: root.to_path_buf(), warnings: Vec::new() };
    Ok(CanonicalFile { tensors, metadata, provenance })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(rename: fn(&str) -> Option<Renamed>, hf: &str) -> Vec<String> {
        rename(hf).into_iter().flatten().map(|(gguf, _)| gguf).collect()
    }

    /// Qwen2.5-VL's names: the joint qkv becomes three tensors, the merger's
    /// norm and linears their projector names, the language model's are dropped.
    #[test]
    fn qwen25_names_follow_the_table() {
        assert_eq!(
            names(qwen25_name, "visual.blocks.3.attn.qkv.bias"),
            ["v.blk.3.attn_q.bias", "v.blk.3.attn_k.bias", "v.blk.3.attn_v.bias"]
        );
        assert_eq!(names(qwen25_name, "visual.blocks.0.mlp.gate_proj.weight"), ["v.blk.0.ffn_gate.weight"]);
        assert_eq!(names(qwen25_name, "visual.merger.ln_q.weight"), ["v.post_ln.weight"]);
        assert_eq!(names(qwen25_name, "visual.merger.mlp.2.bias"), ["mm.2.bias"]);
        assert_eq!(
            names(qwen25_name, "visual.patch_embed.proj.weight"),
            ["v.patch_embd.weight", "v.patch_embd.weight.1"]
        );
        assert!(names(qwen25_name, "model.layers.0.mlp.up_proj.weight").is_empty());
    }

    /// The converter's names: a Conv3d kernel is two tensors, the language model's are dropped.
    #[test]
    fn checkpoint_names_become_the_projector_files() {
        assert_eq!(
            names(qwen_name, "model.visual.patch_embed.proj.weight"),
            ["v.patch_embd.weight", "v.patch_embd.weight.1"]
        );
        assert_eq!(names(qwen_name, "model.visual.blocks.7.attn.qkv.bias"), ["v.blk.7.attn_qkv.bias"]);
        assert_eq!(names(qwen_name, "model.visual.blocks.7.mlp.linear_fc2.weight"), ["v.blk.7.ffn_down.weight"]);
        assert_eq!(names(qwen_name, "model.visual.merger.linear_fc1.bias"), ["mm.0.bias"]);
        assert_eq!(names(qwen_name, "model.visual.merger.norm.weight"), ["v.post_ln.weight"]);
        assert!(names(qwen_name, "model.language_model.layers.0.mlp.up_proj.weight").is_empty());
        let root = Path::new("/model");
        let deepstack = |name: &str| {
            qwen_deepstack_name(root, name, &[8, 16, 24])
                .map(|r| r.into_iter().flatten().map(|(g, _)| g).collect::<Vec<String>>())
        };
        assert_eq!(
            deepstack("model.visual.deepstack_merger_list.1.linear_fc2.bias").unwrap(),
            vec!["v.deepstack.16.fc2.bias".to_string()]
        );
        assert_eq!(
            deepstack("model.visual.deepstack_merger_list.0.norm.weight").unwrap(),
            ["v.deepstack.8.norm.weight"]
        );
        assert!(deepstack("model.visual.merger.norm.weight").unwrap().is_empty());
        assert!(deepstack("model.visual.deepstack_merger_list.3.norm.weight").is_err());
        assert_eq!(
            names(gemma_name, "model.vision_tower.encoder.layers.3.self_attn.o_proj.linear.weight"),
            ["v.blk.3.attn_out.weight"]
        );
        assert_eq!(
            names(gemma_name, "model.vision_tower.encoder.layers.3.mlp.down_proj.output_max"),
            ["v.blk.3.ffn_down.output_max"]
        );
        assert_eq!(
            names(gemma_name, "model.vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight"),
            ["v.blk.0.ln2.weight"]
        );
        assert_eq!(names(gemma_name, "model.embed_vision.embedding_projection.weight"), ["mm.input_projection.weight"]);
        assert_eq!(names(gemma_name, "model.vision_tower.std_bias"), ["v.std_bias"]);
        assert_eq!(names(gemma_name, "model.vision_tower.std_scale"), ["v.std_scale"]);
        assert_eq!(
            names(gemma_name, "model.vision_tower.patch_embedder.position_embedding_table"),
            ["v.position_embd.weight"]
        );
        assert!(names(gemma_name, "model.audio_tower.layers.0.self_attn.q_proj.weight").is_empty());
    }

    /// The rearrangements: a Conv3d kernel's frames, a patch row's order, and a scalar.
    #[test]
    fn tensors_are_rearranged_as_the_converter_does() {
        let root = Path::new("/model");
        let make = |shape: Vec<u64>, values: Vec<f32>| f32_tensor("x".into(), shape, &values).unwrap();
        let read = |t: &CanonicalTensor| {
            let mut out = Vec::new();
            crate::dtype::to_f32(t.dtype, t.data.bytes().unwrap(), &mut out).unwrap();
            out
        };
        // [out 2, in 1, 2 frames, 2, 2]: frame 0 holds 0..3 then 8..11, frame 1 holds 4..7 then 12..15.
        let kernel = make(vec![2, 1, 2, 2, 2], (0..16).map(|v| v as f32).collect());
        let f0 = transformed(root, "a".into(), &kernel, Transform::Frame0).unwrap();
        let f1 = transformed(root, "b".into(), &kernel, Transform::Frame1).unwrap();
        assert_eq!((f0.shape.clone(), read(&f0)), (vec![2, 1, 2, 2], vec![0., 1., 2., 3., 8., 9., 10., 11.]));
        assert_eq!(read(&f1), vec![4., 5., 6., 7., 12., 13., 14., 15.]);
        // A patch of 2 x 2 pixels in (row, column, channel) order becomes (channel, row, column).
        let hwc: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let chw = transformed(root, "c".into(), &make(vec![1, 12], hwc), Transform::PatchHwcToChw).unwrap();
        assert_eq!(chw.shape, vec![1, 3, 2, 2]);
        assert_eq!(read(&chw), vec![0., 3., 6., 9., 1., 4., 7., 10., 2., 5., 8., 11.]);
        let scalar = transformed(root, "d".into(), &make(vec![], vec![2.5]), Transform::UnsqueezeScalar).unwrap();
        assert_eq!((scalar.shape.clone(), read(&scalar)), (vec![1], vec![2.5]));
        assert!(transformed(root, "e".into(), &make(vec![2], vec![1., 2.]), Transform::UnsqueezeScalar).is_err());
    }

    /// Muse Glimmer's names, its two-frame projection cut in two, and a head's rows as pairs of neighbours.
    #[test]
    fn muse_tensors_become_the_projector_files() {
        let named = |name| muse_name(name, 2).map(|r| r.into_iter().map(|(n, _)| n).collect::<Vec<_>>());
        assert_eq!(named("model.vision_adapter.fc2.weight").unwrap(), ["mm.1.weight"]);
        assert_eq!(named("model.vision_tower.layers.7.attn.proj.bias").unwrap(), ["v.blk.7.attn_out.bias"]);
        assert_eq!(named("model.vision_tower.ln_pre.weight").unwrap(), ["v.pre_ln.weight"]);
        assert!(named("model.language_model.layers.0.mlp.up_proj.weight").is_none());
        let root = Path::new("nowhere");
        let rows: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let q = f32_tensor("q".into(), vec![8, 1], &rows).unwrap();
        let paired = transformed(root, "q".into(), &q, Transform::PairRows { heads: 2 }).unwrap();
        let mut values = Vec::new();
        crate::dtype::to_f32(paired.dtype, paired.data.bytes().unwrap(), &mut values).unwrap();
        assert_eq!(values, [0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
        let patch = f32_tensor("p".into(), vec![2, 6], &(0..12).map(|v| v as f32).collect::<Vec<_>>()).unwrap();
        let second = transformed(root, "p".into(), &patch, Transform::LinearFrame(1)).unwrap();
        values.clear();
        crate::dtype::to_f32(second.dtype, second.data.bytes().unwrap(), &mut values).unwrap();
        assert_eq!((second.shape, values), (vec![2, 3, 1, 1], vec![3.0, 4.0, 5.0, 9.0, 10.0, 11.0]));
    }
}
