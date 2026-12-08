//! Tensor names: a checkpoint's names as the converter renames them (`NameMap`), and the Q and K row
//! permutation of LlamaModel.

use super::*;

/// What the converter does with one checkpoint tensor name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Renamed {
    /// The tensor is not written (a vision tower, an attention mask buffer, ...).
    Dropped,
    /// The tensor is written under this GGUF name.
    Gguf(String),
}

/// The name table of one architecture with `{bid}` filled in for every block.
#[derive(Debug, Clone)]
pub struct NameMap {
    converter: Converter,
    /// Hugging Face base name (no `.weight` or `.bias`) to GGUF base name.
    by_hf_name: HashMap<String, String>,
}

/// TextModel's drop test: name prefixes and fragments of the vision, audio and speech parts of multimodal
/// checkpoints.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.filter_tensors
pub(super) const TEXT_MODEL_DROP_PREFIXES: [&str; 11] = [
    "mlp",
    "vit.",
    "vpm.",
    "siglip2.",
    "conformer.",
    "connector.",
    "merger.",
    "resampler.",
    "sound_encoder.",
    "sound_projection.",
    "speech_embeddings.",
];
/// The fragments of the same test (`'visual.' in name or ...`).
pub(super) const TEXT_MODEL_DROP_FRAGMENTS: [&str; 16] = [
    "visual.",
    "vision.",
    "audio.",
    "talker.",
    "vision_",
    "audio_",
    "token2wav.",
    "code2wav.",
    "projector.",
    "pre_mm_projector_norm",
    "image_newline",
    "view_seperator",
    "patch_embed",
    "patch_embedding",
    "patch_merger.",
    "patch_merge_mlp.",
];

impl NameMap {
    /// Builds the table for `converter` and a model of `n_layer` blocks.
    ///
    /// # Panics
    ///
    /// If the generated tables lack the architecture, which their generator guarantees they do not.
    pub fn new(converter: &Converter, n_layer: usize) -> Self {
        let (_, table) = HF_TENSOR_NAMES
            .iter()
            .find(|(arch, _)| *arch == converter.arch.name())
            .expect("the generated tables have a name table for every architecture tenslib runs");
        let mut by_hf_name = HashMap::new();
        // A later entry wins on a repeated Hugging Face name, as in gguf-py's TensorNameMap.
        for (gguf, hf_names) in *table {
            for hf in *hf_names {
                if hf.contains("{bid}") || gguf.contains("{bid}") {
                    for bid in 0..n_layer {
                        let bid = bid.to_string();
                        by_hf_name.insert(hf.replace("{bid}", &bid), gguf.replace("{bid}", &bid));
                    }
                } else {
                    by_hf_name.insert(hf.to_string(), gguf.to_string());
                }
            }
        }
        NameMap { converter: converter.clone(), by_hf_name }
    }

    /// The checkpoint name as the converter class sees it in `modify_tensors`: after the filters,
    /// before the table lookup. `None` when a filter drops the tensor.
    ///
    /// The class's own `filter_tensors` runs first, then TextModel's drop test, then ModelBase's rewrites, as
    /// the chain of `filter_tensors` methods runs them; the names the converter's tensor loop skips are dropped
    /// too.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.filter_tensors, TextModel.filter_tensors
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.prepare_tensors: the skipped buffers
    pub(super) fn filtered(&self, name: &str) -> Option<String> {
        let mut name = name.to_string();
        // LlamaModel removes every occurrence of `text_model.` from the name, wherever it is (for SmolVLM),
        // before TextModel's filter.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.filter_tensors
        if self.converter.follows_llama_model() {
            name = name.replace("text_model.", "");
        }
        // LFM3Model drops the audio and image tensors by their prefixes, tested on the stored name, and removes
        // a leading `lfm.`.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm3.py LFM3Model.filter_tensors, LFM3Model._media_prefixes
        if self.converter.class == "LFM3Model" {
            const MEDIA: [&str; 9] = [
                "encoder.",
                "mlp.",
                "codebook_embedding.",
                "depth_embeddings.",
                "depth_linear.",
                "depthformer.",
                "mask_embedding",
                "model.codebook_embedding.",
                "model.depth_decoder.",
            ];
            if MEDIA.iter().any(|prefix| name.starts_with(prefix)) {
                return None;
            }
            if let Some(rest) = name.strip_prefix("lfm.") {
                name = rest.to_string();
            }
        }
        // LFM2Model drops audio tensors and renames `lfm.` to `model.`. The audio tensors are those TextModel's
        // drop test below removes as well.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2Model.filter_tensors
        if self.converter.class == "LFM2Model" {
            name = name.replace("lfm.", "model.");
        }
        // TextModel: the test looks at the name without a leading 'model.', but keeps the name.
        let local = name.strip_prefix("model.").unwrap_or(&name);
        if TEXT_MODEL_DROP_PREFIXES.iter().any(|p| local.starts_with(p))
            || TEXT_MODEL_DROP_FRAGMENTS.iter().any(|f| local.contains(f))
        {
            return None;
        }
        // ModelBase's two rewrites.
        if name.ends_with("e_score_correction_bias") {
            name = name.replace("e_score_correction_bias", "e_score_correction.bias");
        }
        name = name.replace("language_model.", "");
        // The tensor loop's drop list: buffers that are not weights.
        if HF_DROP_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
            return None;
        }
        // The class's own rename: LlamaModel and Qwen2Model prefix 'model.' when architectures[0] is
        // the bare model class, whose checkpoint has no such prefix. Qwen3Model's test is Qwen2Model's,
        // which its own class name never satisfies.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.modify_tensors
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2Model.modify_tensors
        let bare = match self.converter.class {
            "LlamaModel" => self.converter.hf_arch == "LlamaModel",
            _ => self.converter.hf_arch == "Qwen2Model",
        };
        if bare {
            name = format!("model.{name}");
        }
        Some(name)
    }

    /// The GGUF name of the checkpoint tensor `name`.
    ///
    /// The lookup strips a `.weight` or `.bias` suffix, looks the rest up, and puts the suffix back.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a name the table does not list (the converter raises "Can not map
    /// tensor"), and for `block_sparse_moe.experts` tensors.
    // The suffixes as gguf-py's TensorNameMap strips them (lookup_suffixes).
    // UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/tensor_mapping.py TensorNameMap.get_name
    pub fn rename(&self, name: &str, path: &Path) -> Result<Renamed> {
        let Some(filtered) = self.filtered(name) else { return Ok(Renamed::Dropped) };
        // LlamaModel merges per-expert block_sparse_moe.experts tensors into one tensor per block, which this
        // reader does not do, so such a checkpoint is refused.
        if filtered.contains("block_sparse_moe.experts") {
            return Err(unsupported(path, format!("{name}: per-expert tensors need merging, which is not supported")));
        }
        let (base, suffix) = HF_LOOKUP_SUFFIXES
            .iter()
            .find_map(|suffix| filtered.strip_suffix(suffix).map(|base| (base, *suffix)))
            .unwrap_or((&filtered, ""));
        match self.by_hf_name.get(base) {
            Some(gguf) => Ok(Renamed::Gguf(format!("{gguf}{suffix}"))),
            None => Err(unsupported(
                path,
                format!("tensor {name:?} has no GGUF name in the {} table", self.converter.arch.name()),
            )),
        }
    }

    /// For a llama checkpoint, the number of heads whose rows the converter reorders in tensor `name`
    /// (`n_head` for Q, the key/value head count for K), or `None` when the tensor is left alone.
    ///
    /// LlamaModel (and the subclasses tenslib follows) permutes names ending in `q_proj.weight` or `q_proj.bias`
    /// with `n_head` heads, and `k_proj.weight` or `k_proj.bias` with the key/value head count when that is
    /// given, else `n_head`. No other class does.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.modify_tensors, LlamaModel.permute
    pub(super) fn permuted_heads(&self, filtered: &str, dict: &Map<String, Value>) -> Option<u64> {
        if !self.converter.follows_llama_model() {
            return None;
        }
        // The head counts under the names LlamaModel.modify_tensors looks them up by.
        let n_head = find_hparam(dict, &["n_heads", "num_attention_heads"]).and_then(Value::as_u64)?;
        let n_head_kv = find_hparam(dict, &["n_kv_heads", "num_key_value_heads"]).and_then(Value::as_u64);
        if filtered.ends_with("q_proj.weight") || filtered.ends_with("q_proj.bias") {
            Some(n_head)
        } else if filtered.ends_with("k_proj.weight") || filtered.ends_with("k_proj.bias") {
            Some(n_head_kv.unwrap_or(n_head))
        } else {
            None
        }
    }
}

/// Reorders the rows of a Q or K tensor from the Hugging Face layout to a GGUF llama file's.
///
/// Within each head, Hugging Face keeps the two values of a RoPE pair half a head apart (rows `j` and
/// `j + half`); a GGUF llama file's graph rotates neighbours (rows `2j` and `2j + 1`). So each head's
/// rows are interleaved:
///
/// ```text
///   before, one head of 6 rows:  a0 a1 a2 b0 b1 b2
///   after:                       a0 b0 a1 b1 a2 b2
/// ```
///
/// The converter's `w.reshape(n_head, 2, rows // n_head // 2, *rest).swapaxes(1, 2).reshape(w.shape)` only
/// reorders whole rows (axis 0), so `bytes` may be of any dtype whose rows are equal runs of bytes.
///
/// Returns `None` when `rows` is not `n_head` times an even number, or `bytes` is not `rows` equal
/// rows.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/llama.py LlamaModel.permute
pub fn permute_rows(bytes: &[u8], rows: usize, n_head: usize) -> Option<Vec<u8>> {
    if rows == 0 || n_head == 0 || !rows.is_multiple_of(n_head * 2) || !bytes.len().is_multiple_of(rows) {
        return None;
    }
    let row_bytes = bytes.len() / rows;
    let per_head = rows / n_head;
    let half = per_head / 2;
    let mut out = Vec::with_capacity(bytes.len());
    for head in 0..n_head {
        for j in 0..half {
            for part in 0..2 {
                let source = head * per_head + part * half + j;
                out.extend_from_slice(&bytes[source * row_bytes..(source + 1) * row_bytes]);
            }
        }
    }
    Some(out)
}
