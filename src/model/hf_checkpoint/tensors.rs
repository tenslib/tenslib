//! The checkpoint's tensors in GGUF form: renamed, permuted, stacked per expert, or transformed as the
//! hand-checked tables say (`convert_tensors`).

use super::*;

/// Copies `bytes` into a new CPU buffer and describes all of it.
///
/// In a shapes-only load ([`ShapesOnly`]) a long tensor's bytes are not kept (a mebibyte and more: the tensors computed
/// from config.json, whose bytes are used, are far shorter).
pub(super) fn owned_data(bytes: &[u8]) -> Result<TensorData> {
    if ShapesOnly::on() && bytes.len() >= 1 << 20 {
        return unfilled(bytes.len());
    }
    TensorData::from_bytes(bytes)
}

/// The converter's test for a Qwen3 reranker (`_is_qwen3_reranker`), which decides whether
/// Qwen3Model writes a classifier tensor in place of, or beside, the output head.
///
/// It holds when the directory's README.md, lowercased, has a `# qwen3-reranker` or `# qwen3-vl-reranker`
/// heading; when the directory's own name, the config's `_name_or_path` or `model_type`, or the first
/// architectures entry, lowercased, contains `qwen3-reranker` or `qwen3-vl-reranker`; or when that architectures
/// entry, lowercased, contains `sequenceclassification`.
///
/// So the answer depends on what the directory is called and on its README, not only on the weights.
///
/// # Errors
///
/// [`Error::Io`] when README.md exists and cannot be read.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3Model._is_qwen3_reranker
pub(super) fn qwen3_is_reranker(root: &Path, dict: &Map<String, Value>, converter: &Converter) -> Result<bool> {
    const MARKS: [&str; 2] = ["qwen3-reranker", "qwen3-vl-reranker"];
    let readme = root.join("README.md");
    if readme.is_file() {
        let bytes = std::fs::read(&readme).map_err(|source| Error::Io { path: readme.clone(), source })?;
        let text = String::from_utf8_lossy(&bytes).to_lowercase();
        if MARKS.iter().any(|mark| text.contains(&format!("# {mark}"))) {
            return Ok(true);
        }
    }
    let config_text = |key: &str| dict.get(key).and_then(Value::as_str).unwrap_or("").to_lowercase();
    let hf_arch = converter.hf_arch.to_lowercase();
    let hints = [
        root.file_name().map(|name| name.to_string_lossy().to_lowercase()).unwrap_or_default(),
        config_text("_name_or_path"),
        config_text("model_type"),
        hf_arch.clone(),
    ];
    Ok(hints.iter().any(|hint| MARKS.iter().any(|mark| hint.contains(mark)))
        || hf_arch.contains("sequenceclassification"))
}

/// The text of the chat template named `rerank` that Qwen3Model writes for a reranker.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3Model.set_gguf_parameters
pub(super) const QWEN3_RERANK_TEMPLATE: &str = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {document}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

/// The ids of the tokens "yes" and "no" in the directory's `tokenizer.json` (the converter asks AutoTokenizer's
/// `convert_tokens_to_ids`), as `[yes, no]`.
///
/// # Errors
///
/// [`Error::Unsupported`] without a `tokenizer.json` holding both tokens.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3Model._find_rerank_config
pub(super) fn qwen3_yes_no(root: &Path) -> Result<[usize; 2]> {
    let text = std::fs::read_to_string(root.join("tokenizer.json")).map_err(|_| {
        unsupported(root, "a Qwen3 reranker needs a tokenizer.json to find the ids of \"yes\" and \"no\"".into())
    })?;
    let json: Value = serde_json::from_str(&text).map_err(|e| malformed(root, format!("tokenizer.json: {e}")))?;
    let id = |word: &str| -> Result<usize> {
        let in_added = json["added_tokens"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|t| t["content"].as_str() == Some(word))
            .and_then(|t| t["id"].as_u64());
        in_added
            .or_else(|| json["model"]["vocab"][word].as_u64())
            .map(|id| id as usize)
            .ok_or_else(|| unsupported(root, format!("tokenizer.json has no token {word:?}")))
    };
    Ok([id("yes")?, id("no")?])
}

/// `cls.output.weight` of a reranker: the rows `ids` (`[yes, no]`) of the output head `head`, `[2, n_embd]` in float32.
fn qwen3_cls_output(root: &Path, head: &CanonicalTensor, ids: [usize; 2]) -> Result<CanonicalTensor> {
    let [rows, width] = match head.shape.as_slice() {
        [r, w] => [*r as usize, *w as usize],
        _ => return Err(malformed(root, format!("{}: shape {:?} is not [vocabulary, n_embd]", head.name, head.shape))),
    };
    let mut all: Vec<f32> = Vec::new();
    crate::dtype::to_f32(head.dtype, head.data.bytes()?, &mut all)?;
    if all.len() != rows * width || ids.iter().any(|&id| id >= rows) {
        return Err(malformed(root, format!("{}: no rows for the tokens \"yes\" and \"no\"", head.name)));
    }
    let values: Vec<u8> =
        ids.iter().flat_map(|&id| all[id * width..(id + 1) * width].iter().flat_map(|v| v.to_le_bytes())).collect();
    Ok(CanonicalTensor {
        name: "cls.output.weight".into(),
        dtype: DTypeId::Float32,
        shape: vec![2, width as u64],
        data: owned_data(&values)?,
        attrs: head.attrs.clone(),
    })
}

/// What Gemma3Model.modify_tensors changes in one tensor, or `None` for a tensor it only renames.
///
/// A name ending in `norm.weight` gets 1 added to every value; `token_embd` keeps only as many rows as the
/// tokenizer has tokens (with `tokenizer.model`, the length of the list `_create_vocab_sentencepiece` builds).
///
/// The converter turns a BF16 tensor into F32 before the class sees it, so it adds the 1 in F32 for a BF16 or F32
/// source and in F16 for an F16 one, and it stores norm weights as F32. So the result here is an F32 tensor: for
/// an F16 source the sum is rounded to F16 first, as the converter's addition is.
///
/// Transformers computes Gemma's norm as `x * (1 + weight)`; a GGUF file's norm weight is the whole multiplier,
/// which is why the converter adds the 1.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma3Model.modify_tensors, Gemma3Model.norm_shift
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.prepare_tensors: the conversion to F32
pub(super) fn gemma3_tensor(
    root: &Path,
    filtered: &str,
    gguf_name: &str,
    tensor: &CanonicalTensor,
    dict: &Map<String, Value>,
) -> Result<Option<CanonicalTensor>> {
    if filtered.ends_with("norm.weight") {
        let bytes = tensor.data.bytes()?;
        let mut values: Vec<f32> = Vec::new();
        crate::dtype::to_f32(tensor.dtype, bytes, &mut values)?;
        let shifted: Vec<u8> = values
            .iter()
            .map(|&x| match tensor.dtype {
                DTypeId::Float16 => half::f16::from_f32(x + 1.0).to_f32(),
                _ => x + 1.0,
            })
            .flat_map(f32::to_le_bytes)
            .collect();
        return Ok(Some(CanonicalTensor {
            name: gguf_name.to_owned(),
            dtype: DTypeId::Float32,
            shape: tensor.shape.clone(),
            data: owned_data(&shifted)?,
            attrs: tensor.attrs.clone(),
        }));
    }
    if gguf_name == "token_embd.weight" {
        // The token list `_create_vocab_sentencepiece` builds has vocab_size_per_layer_input, else vocab_size,
        // else the tokenizer's own count of entries.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel._create_vocab_sentencepiece
        let size = ["vocab_size_per_layer_input", "vocab_size"]
            .iter()
            .find_map(|name| dict.get(*name).and_then(Value::as_u64).filter(|&v| v != 0));
        let rows = tensor.shape.first().copied().unwrap_or(0);
        // DECISION: a config without a vocabulary size is refused. The converter would count the
        // pieces of tokenizer.model, or the entries of tokenizer.json; no Gemma 3 config lacks the key,
        // and the model builder needs it too.
        let size = size.ok_or_else(|| malformed(root, "config.json has no vocab_size".into()))?;
        if rows > size {
            let row_bytes = tensor.data.len() / rows as usize;
            let kept = &tensor.data.bytes()?[..row_bytes * size as usize];
            let mut shape = tensor.shape.clone();
            shape[0] = size;
            return Ok(Some(CanonicalTensor {
                name: gguf_name.to_owned(),
                dtype: tensor.dtype,
                shape,
                data: owned_data(kept)?,
                attrs: tensor.attrs.clone(),
            }));
        }
    }
    Ok(None)
}

/// A checkpoint name in the form the hand tables are matched in: without the `language_model.` segment
/// ModelBase deletes, and without a leading `model.` (the tables' text forms drop it too).
pub(super) fn hand_local(name: &str) -> String {
    let name = name.replace("language_model.", "");
    name.strip_prefix("model.").unwrap_or(&name).to_string()
}

/// Matches `local` against a hand-table pattern (already in local form): `{N}` stands for a block
/// number, `{E}` for an expert number and `{L}` for the first MTP block, `l`. Returns the block and
/// expert numbers matched, each when the pattern has it.
pub(super) fn hand_match(pattern: &str, local: &str, l: usize) -> Option<(Option<usize>, Option<usize>)> {
    let pattern = pattern.replace("{L}", &l.to_string());
    let (mut block, mut expert) = (None, None);
    let (mut pat, mut rest) = (pattern.as_str(), local);
    while let Some(open) = pat.find('{') {
        rest = rest.strip_prefix(&pat[..open])?;
        let close = open + pat[open..].find('}')?;
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let value: usize = rest[..digits].parse().ok()?;
        match &pat[open + 1..close] {
            "N" => block = Some(value),
            "E" => expert = Some(value),
            _ => return None,
        }
        rest = &rest[digits..];
        pat = &pat[close + 1..];
    }
    (pat == rest).then_some((block, expert))
}

/// The expert slices of one stacked GGUF tensor, gathered from a per-expert checkpoint.
pub(super) type ExpertSlices<'a> = Vec<Option<&'a CanonicalTensor>>;

/// How a converter class dequantizes a checkpoint's FP8 weights (float8 codes with a sibling scale per block): the
/// block's rows and columns, and the type the values are written in.
#[derive(Debug, Clone, Copy)]
pub(super) struct Fp8 {
    pub(super) block: [usize; 2],
    pub(super) target: DTypeId,
}

/// The FP8 setting of a converter class (`None`: FP8 weights are not dequantized here).
///
/// - DeepseekV4Model: an FP8 weight (float8_e4m3fn or e5m2) with a sibling `.scale`, one E8M0 byte per 128 x 128
///   block (2^(e - 127)), is multiplied out and written Q8_0 by the reference quantizer.
/// - DeepseekV41Model: e4m3 weights with UE8M0 scales per block of `quantization_config.weight_block_size`
///   (32 x 32 when absent) are multiplied out and written BF16 (F32 with `--outtype f32`).
/// - Glm5NextModel: e4m3 weights with a `weight_scale_inv` per 128 x 128 block are multiplied out by the generic
///   FP8 path, only when an output type is given explicitly.
///
/// DECISION: DeepSeek-V4.1's values are written BF16, which holds them exactly (e4m3 times a power of two); GLM's in
/// F32, the product of the code and its float32 scale exactly, where BF16 would round it (either is an outtype the
/// converter takes). DeepSeek-V4's as the converter writes them, Q8_0.
///
/// For DeepSeek-V4 the converter also keeps BF16 2-D weights BF16 and F32 ones F32 whatever the output type, repacks
/// the routed experts into GGUF MXFP4 without loss, drops the hash layers' `ffn.gate.bias` and writes their
/// `tid2eid` as I32: here, in [`fp4_expert`] and in the table's drops.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV4Model.dequant_model
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV4Model.tensor_force_quant
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model.dequant_model
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.dequant_model: the generic FP8 path (Glm5NextModel)
pub(super) fn fp8_setting(class: &str, dict: &Map<String, Value>) -> Option<Fp8> {
    let block = |default: usize| -> [usize; 2] {
        let given = not_none(dict.get("quantization_config"))
            .and_then(|q| q.get("weight_block_size"))
            .and_then(Value::as_array)
            .and_then(|a| Some([a.first()?.as_u64()? as usize, a.get(1)?.as_u64()? as usize]));
        given.filter(|b| b[0] > 0 && b[1] > 0).unwrap_or([default, default])
    };
    match class {
        "DeepseekV4Model" => Some(Fp8 { block: [128, 128], target: DTypeId::GgmlQ8_0 }),
        "DeepseekV41Model" => Some(Fp8 { block: block(32), target: DTypeId::Bfloat16 }),
        "Glm5NextModel" => Some(Fp8 { block: block(128), target: DTypeId::Float32 }),
        _ => None,
    }
}

/// An FP8 weight dequantized: each code times its block's scale (an E8M0 byte, 2^(e - 127), or a float), in float32,
/// then written as `fp8.target` (Q8_0 by the reference quantizer).
fn fp8_dequantize(root: &Path, tensor: &CanonicalTensor, scale: &CanonicalTensor, fp8: Fp8) -> Result<CanonicalTensor> {
    let [rows, cols] = tensor.shape[..] else {
        return Err(malformed(root, format!("{}: an FP8 weight of shape {:?}", tensor.name, tensor.shape)));
    };
    let (rows, cols) = (rows as usize, cols as usize);
    let [br, bc] = fp8.block;
    let (sr, sc) = (rows.div_ceil(br), cols.div_ceil(bc));
    let scale_values: Vec<f32> = match scale.dtype {
        // An E8M0 byte e is 2^(e - 127): the exponent bits set directly (0 is the subnormal 2^-127; 255 a NaN).
        DTypeId::Uint8 | DTypeId::Float8E8m0fnu => scale
            .data
            .bytes()?
            .iter()
            .map(|&e| match e {
                0 => f32::from_bits(1 << 22),
                255 => f32::NAN,
                e => f32::from_bits(u32::from(e) << 23),
            })
            .collect(),
        other => {
            let mut v = Vec::new();
            crate::dtype::to_f32(other, scale.data.bytes()?, &mut v)?;
            v
        }
    };
    if scale_values.len() != sr * sc || scale.shape.iter().product::<u64>() as usize != sr * sc {
        return Err(malformed(
            root,
            format!(
                "{}: {:?} FP8 weight with {:?} scales, not one per {br} x {bc} block",
                tensor.name, tensor.shape, scale.shape
            ),
        ));
    }
    let mut values = Vec::with_capacity(rows * cols);
    crate::dtype::to_f32(tensor.dtype, tensor.data.bytes()?, &mut values)?;
    for (i, row) in values.chunks_exact_mut(cols).enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v *= scale_values[(i / br) * sc + j / bc];
        }
    }
    let bytes: Vec<u8> = match fp8.target {
        DTypeId::Float32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DTypeId::Bfloat16 => values.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect(),
        target => {
            let mut out = Vec::new();
            crate::quant::quantize_into(target, &values, &mut out)?;
            out
        }
    };
    Ok(CanonicalTensor {
        name: tensor.name.clone(),
        dtype: fp8.target,
        shape: tensor.shape.clone(),
        data: owned_data(&bytes)?,
        attrs: tensor.attrs.clone(),
    })
}

/// The tensors of a checkpoint renamed by a hand-checked table of its own (Qwen 3.5, Gemma 4 and the other
/// classes of HF_HAND_TABLES) rather than by the generic name table.
///
/// The rows hold the names as stored in the files. As in the converter, a `language_model.` segment is deleted,
/// TextModel's drop test removes the vision and audio parts, and the MTP layers are moved: the loose `mtp.*`
/// tensors (fc, pre_fc_norm_*, norm) go to block L, the first block after the language blocks, and
/// `mtp.layers.{M}.*` uses the same rows as the language blocks, at block L+M. Each row's value changes are
/// applied by [`hand_transform`].
///
/// A row with `{E}` names one expert of a block: the checkpoint tensor is slice E of the GGUF tensor along its
/// outermost (torch) axis, and the GGUF tensor is built by stacking experts 0 .. n_experts - 1 on a new axis 0
/// once a block holds them all (n_experts from num_local_experts, else num_experts). Qwen 3.5 MoE's MTP layer
/// keeps its experts one tensor each and takes the same path, and the same rows serve the language blocks
/// (Qwen2MoeModel stacks any per-expert tensor, whatever its block). A block left incomplete fails the
/// conversion. The stack keeps the stored dtype, as every other tensor here does.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _QwenMtpMixin.filter_tensors: the MTP blocks
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2MoeModel.modify_tensors: the expert stacks
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2MoeModel.prepare_tensors: no expert left over
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2MoeModel.modify_tensors, Qwen2MoeModel.prepare_tensors
#[allow(clippy::too_many_arguments)]
pub(super) fn hand_tensors(
    root: &Path,
    weights: &[&CanonicalTensor],
    dict: &Map<String, Value>,
    table: &[HfHandRow],
    n_layer: usize,
    skip: &dyn Fn(&str) -> bool,
    choose: &dyn Fn(Option<usize>, &str) -> Result<bool>,
    fp8: Option<Fp8>,
) -> Result<Vec<CanonicalTensor>> {
    type Row<'t> = (String, String, &'t [&'t str], Vec<String>);
    let rows: Vec<Row> = table
        .iter()
        .filter(|(hf, ..)| !hf.ends_with(".*"))
        .map(|(hf, gguf, transforms, with, _)| {
            let (mut hf, mut gguf) = (hand_local(hf), (*gguf).to_string());
            if hf.contains("{E}") && hf.starts_with("mtp.layers.{M}.") {
                hf = hf.replace("mtp.layers.{M}.", "layers.{N}.");
                gguf = gguf.replace("{L+M}", "{N}");
            }
            (hf, gguf, *transforms, with.iter().map(|w| hand_local(w)).collect())
        })
        .fold(Vec::new(), |mut rows, row| {
            // The MTP expert rows, moved, equal the language-block ones the table also lists.
            if !rows.contains(&row) {
                rows.push(row);
            }
            rows
        });
    // The names TextModel reads the expert count under.
    let n_expert = find_hparam(dict, &["num_local_experts", "num_experts", "n_routed_experts"])
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut stacks: Vec<(String, ExpertSlices)> = Vec::new();
    // `engram_rows`: each Engram layer's table, joined in engram_layer_ids order once all are read.
    let mut engram: Vec<(usize, String, CanonicalTensor)> = Vec::new();
    let mut out: Vec<CanonicalTensor> = Vec::with_capacity(weights.len());
    let mut seen: HashMap<String, String> = HashMap::new();
    let hadamard = hadamard_manifest(root)?;
    // A row's companions (`with`, a quantised tensor's `scales`) are read with it, by their local names; a tensor that
    // is only some row's companion has no row of its own.
    let by_local: HashMap<String, &CanonicalTensor> =
        weights.iter().copied().map(|t| (hand_local(&t.name), t)).collect();
    let companion_patterns: Vec<&String> = rows.iter().flat_map(|(.., with)| with).collect();
    // FP8 weights dequantized first (`fp8_setting`), each with its sibling scale (`<module>.scale`, DeepSeek's;
    // `<name>_scale_inv`, the transformers form), which is then not a tensor of its own.
    let by_name: HashMap<&str, &CanonicalTensor> = weights.iter().copied().map(|t| (t.name.as_str(), t)).collect();
    let mut dequantized: HashMap<String, CanonicalTensor> = HashMap::new();
    let mut consumed: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(fp8) = fp8 {
        // The rows whose own value change reads the FP8 codes (DeepseekV41Model's Engram tables, `engram_rows`).
        let own_fp8 = |name: &str| {
            let local = hand_local(name);
            rows.iter().any(|(pattern, _, transforms, _)| {
                transforms.contains(&"engram_rows") && hand_match(pattern, &local, n_layer).is_some()
            })
        };
        for tensor in weights.iter().copied() {
            if !matches!(tensor.dtype, DTypeId::Float8E4m3fn | DTypeId::Float8E5m2)
                || skip(&tensor.name)
                || own_fp8(&tensor.name)
            {
                continue;
            }
            let base = tensor.name.strip_suffix(".weight").unwrap_or(&tensor.name);
            let names =
                [format!("{base}.scale"), format!("{}_scale_inv", tensor.name), format!("{}_scale", tensor.name)];
            let scale = names.iter().find_map(|n| by_name.get(n.as_str()).copied()).ok_or_else(|| {
                malformed(root, format!("{} is FP8 without its scale; the converter fails here", tensor.name))
            })?;
            consumed.insert(scale.name.clone());
            dequantized.insert(tensor.name.clone(), fp8_dequantize(root, tensor, scale, fp8)?);
        }
    }
    // An expert's own value change, made before its block's experts are stacked (the stacks then hold the changed
    // tensors): DeepseekV4Model's packed FP4 experts, each repacked into MXFP4 with its own scales.
    let mut repacked: HashMap<String, CanonicalTensor> = HashMap::new();
    for tensor in weights.iter().copied() {
        if skip(&tensor.name) {
            continue;
        }
        let local = hand_local(&tensor.name);
        for (pattern, _, transforms, with) in &rows {
            if transforms.is_empty() {
                continue;
            }
            let Some((block, Some(expert))) = hand_match(pattern, &local, n_layer) else { continue };
            if *transforms != ["mxfp4_repack"] {
                return Err(unsupported(
                    root,
                    format!("{}: the value change {transforms:?} on one expert", tensor.name),
                ));
            }
            let scales = with.first().map(|w| {
                let named = w.replace("{E}", &expert.to_string());
                block.map_or(named.clone(), |b| named.replace("{N}", &b.to_string()))
            });
            let scales = scales
                .and_then(|name| by_local.get(&name).copied())
                .ok_or_else(|| malformed(root, format!("{}: its scales are missing", tensor.name)))?;
            repacked.insert(tensor.name.clone(), fp4_expert(root, tensor, scales)?);
            break;
        }
    }
    for tensor in weights.iter().copied() {
        if skip(&tensor.name) || consumed.contains(&tensor.name) {
            continue;
        }
        let tensor = dequantized.get(&tensor.name).unwrap_or(tensor);
        let mut local = hand_local(&tensor.name);
        // TextModel's drop test, and the buffers the converter's tensor loop skips.
        if TEXT_MODEL_DROP_PREFIXES.iter().any(|p| local.starts_with(p))
            || TEXT_MODEL_DROP_FRAGMENTS.iter().any(|f| local.contains(f))
            || HF_DROP_SUFFIXES.iter().any(|suffix| local.ends_with(suffix))
        {
            continue;
        }
        // An MTP layer M takes the language blocks' rows, at block L+M.
        if let Some(rest) = local.strip_prefix("mtp.layers.")
            && let Some((m, suffix)) = rest.split_once('.')
            && let Ok(m) = m.parse::<usize>()
        {
            local = format!("layers.{}.{suffix}", n_layer + m);
        }
        // The first row that matches, and any later row with the same checkpoint name: qwen35moe lists
        // mlp.experts.gate_up_proj twice, once for each half.
        let Some(first) = rows.iter().position(|(pattern, ..)| hand_match(pattern, &local, n_layer).is_some()) else {
            if companion_patterns.iter().any(|pattern| hand_match(pattern, &local, n_layer).is_some()) {
                continue;
            }
            return Err(unsupported(
                root,
                format!("tensor {:?} has no row in tenslib's table of this converter's names", tensor.name),
            ));
        };
        let (block, expert) = hand_match(&rows[first].0, &local, n_layer).expect("matched above");
        for (_, gguf, transforms, with) in rows[first..].iter().filter(|(pattern, ..)| *pattern == rows[first].0) {
            // A row the block's kind rules out (bailingmoe3's g_proj, one row per kind of block).
            if !choose(block, gguf)? {
                continue;
            }
            let mut gguf_name = gguf.replace("{L}", &n_layer.to_string());
            if let Some(block) = block {
                // Inkling-2's attention-residual query i feeds block i + 1.
                // UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2Model.filter_tensors
                gguf_name = gguf_name.replace("{N+1}", &(block + 1).to_string()).replace("{N}", &block.to_string());
            }
            if let Some(expert) = expert {
                let tensor = if transforms.is_empty() {
                    tensor
                } else {
                    repacked.get(&tensor.name).expect("each expert with a value change was changed above")
                };
                if expert as u64 >= n_expert {
                    return Err(malformed(
                        root,
                        format!("{}: expert {expert}, but the config has {n_expert} experts", tensor.name),
                    ));
                }
                let index = match stacks.iter().position(|(name, _)| *name == gguf_name) {
                    Some(index) => index,
                    None => {
                        stacks.push((gguf_name.clone(), vec![None; n_expert as usize]));
                        stacks.len() - 1
                    }
                };
                if let Some(first) = stacks[index].1[expert].replace(tensor) {
                    return Err(malformed(
                        root,
                        format!(
                            "tensors {:?} and {:?} are both expert {expert} of {gguf_name:?}",
                            first.name, tensor.name
                        ),
                    ));
                }
                continue;
            }
            // Every Engram layer's table goes to the one per_layer_token_embd, joined below.
            if transforms.first() != Some(&"engram_rows")
                && let Some(first) = seen.insert(gguf_name.clone(), tensor.name.clone())
            {
                return Err(malformed(
                    root,
                    format!("tensors {first:?} and {:?} both become {gguf_name:?}", tensor.name),
                ));
            }
            // v_reorder, gate_half and up_half are listed first wherever they appear, so they run
            // on the stored bytes.
            // The companions of this tensor, by the block it is of (absent where the checkpoint has none: Inkling-2's
            // MXFP8 experts have no amax).
            let companions: Vec<Option<&CanonicalTensor>> = with
                .iter()
                .map(|pattern| {
                    let name = block.map_or_else(|| pattern.clone(), |b| pattern.replace("{N}", &b.to_string()));
                    by_local.get(&name).copied()
                })
                .collect();
            // Inkling-2's experts, their outer scales and the loop's message queries (`inkling.rs` beside this).
            match transforms.first() {
                Some(&"inkling2_experts") => {
                    out.push(super::inkling::experts(root, tensor, &companions, gguf_name)?);
                    continue;
                }
                Some(&"amax_over_denominator") => {
                    out.push(super::inkling::outer_scale(root, tensor, &companions, gguf_name)?);
                    continue;
                }
                Some(&"loop_msg_query") => {
                    out.extend(super::inkling::message_queries(root, tensor, &companions, dict, gguf)?);
                    continue;
                }
                _ => {}
            }
            // gpt-oss's experts: whole rows or values taken on the stored bytes, then the MXFP4 blocks repacked.
            if transforms.iter().any(|t| matches!(*t, "mxfp4_repack" | "last_even" | "last_odd")) {
                let companions: Vec<&CanonicalTensor> = companions
                    .iter()
                    .map(|c| c.ok_or_else(|| malformed(root, format!("{}: its scales are missing", tensor.name))))
                    .collect::<Result<_>>()?;
                out.push(gpt_oss_experts(root, tensor, &companions, gguf_name, transforms)?);
                continue;
            }
            match transforms.first() {
                // The tensor times its companion, both widened to float32, written F32 (`times_with`).
                Some(&"times_with") => {
                    let w = companions
                        .first()
                        .copied()
                        .flatten()
                        .ok_or_else(|| malformed(root, format!("{}: its with: tensor is missing", tensor.name)))?;
                    out.push(times_with(root, tensor, w, gguf_name)?);
                    continue;
                }
                Some(&"engram_rows") => {
                    let scale = companions
                        .first()
                        .copied()
                        .flatten()
                        .ok_or_else(|| malformed(root, format!("{}: its scales are missing", tensor.name)))?;
                    let order = dict
                        .get("engram_layer_ids")
                        .and_then(Value::as_array)
                        .and_then(|ids| ids.iter().position(|v| v.as_u64() == block.map(|b| b as u64)))
                        .ok_or_else(|| {
                            malformed(root, format!("{}: block {block:?} is no Engram layer", tensor.name))
                        })?;
                    engram.push((order, gguf_name, engram_table(root, tensor, scale)?));
                    continue;
                }
                _ => {}
            }
            let changed = match transforms.first() {
                Some(&"v_reorder") => v_head_reorder(root, tensor, dict, &hadamard)?,
                Some(&half @ ("gate_half" | "up_half")) => Some(expert_half(root, tensor, half == "up_half")?),
                Some(&part @ ("mla_k_b" | "mla_v_b")) => Some(mla_split(root, tensor, dict, part == "mla_k_b")?),
                Some(&part @ ("qkvz_qkv" | "qkvz_z")) => Some(qkvz_rows(root, tensor, dict, part == "qkvz_z")?),
                Some(&part @ ("rope_interleave_q" | "rope_interleave_k")) => {
                    Some(rope_interleave(root, tensor, dict, part == "rope_interleave_k")?)
                }
                Some(&"ssm_norm_groups") => Some(ssm_norm_groups(root, tensor, dict)?),
                _ => None,
            };
            out.push(hand_transform(root, changed.as_ref().unwrap_or(tensor), gguf_name, transforms)?);
        }
    }
    // DECISION: the stacks are copies of the checkpoint's expert tensors, as large as the experts (57 GB for
    // Qwen3-30B-A3B in BF16). Where they come to more than half the memory free, each is written to a file in the cache
    // directory instead, unlinked at once and mapped: the operating system then keeps as much of it in memory as fits
    // and reads the rest back from the disk, as it does for the checkpoint's own files, where copies in memory would
    // not fit at all. Smaller stacks stay in memory, which is faster to make.
    if !engram.is_empty() {
        engram.sort_by_key(|(order, ..)| *order);
        let name = engram[0].1.clone();
        let dim = engram[0].2.shape[1];
        let mut bytes = Vec::new();
        let mut rows_total = 0;
        for (_, _, t) in &engram {
            if t.shape[1] != dim {
                return Err(malformed(root, format!("Engram tables of {} and {dim} values a row", t.shape[1])));
            }
            rows_total += t.shape[0];
            bytes.extend_from_slice(t.data.bytes()?);
        }
        seen.insert(name.clone(), String::new());
        out.push(CanonicalTensor {
            name,
            dtype: DTypeId::Bfloat16,
            shape: vec![rows_total, dim],
            data: owned_data(&bytes)?,
            attrs: engram[0].2.attrs.clone(),
        });
    }
    let stacked: u64 =
        stacks.iter().map(|(_, slices)| slices.iter().flatten().map(|t| t.data.len() as u64).sum::<u64>()).sum();
    let free = tensmem::device::list_devices().first().and_then(|cpu| cpu.free_bytes).unwrap_or(u64::MAX);
    let spill = stacked > free / 2;
    if spill && !stacks.is_empty() {
        log::info!(
            "the experts' stacks ({} GiB) are written to a file and mapped: memory has {} GiB free",
            stacked >> 30,
            free >> 30
        );
    }
    for (gguf_name, slices) in stacks {
        if seen.insert(gguf_name.clone(), String::new()).is_some() {
            return Err(malformed(root, format!("{gguf_name:?} is both stored whole and stacked from experts")));
        }
        out.push(stack_experts(root, gguf_name, &slices, spill)?);
    }
    Ok(out)
}

/// Every other slice of `tensor` along axis `axis` (the even ones from 0, or the odd ones), on the stored bytes: an
/// interleaved axis split in two.
fn every_other(root: &Path, tensor: &CanonicalTensor, axis: usize, odd: bool) -> Result<(Vec<u64>, Vec<u8>)> {
    let shape = &tensor.shape;
    let size = |d: &[u64]| d.iter().product::<u64>() as usize;
    if axis >= shape.len() || !shape[axis].is_multiple_of(2) {
        return Err(malformed(root, format!("{}: axis {axis} of {shape:?} is not of an even length", tensor.name)));
    }
    let bytes = tensor.data.bytes()?;
    let (outer, inner) = (size(&shape[..axis]), size(&shape[axis + 1..]));
    let length = shape[axis] as usize;
    let element = bytes.len() / size(shape).max(1);
    let run = inner * element;
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for o in 0..outer {
        for i in (usize::from(odd)..length).step_by(2) {
            let at = (o * length + i) * run;
            out.extend_from_slice(&bytes[at..at + run]);
        }
    }
    let mut half = shape.clone();
    half[axis] /= 2;
    Ok((half, out))
}

/// `times_with`: the tensor times its row's companion, both widened to float32, written F32. DeepseekV41Model folds
/// the Engram gate this way: q_weight times k_weight (exact in float32 for two BF16 values).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model.modify_tensors
fn times_with(
    root: &Path,
    tensor: &CanonicalTensor,
    w: &CanonicalTensor,
    gguf_name: String,
) -> Result<CanonicalTensor> {
    if tensor.shape != w.shape {
        return Err(malformed(root, format!("{} {:?} times {} {:?}", tensor.name, tensor.shape, w.name, w.shape)));
    }
    let (mut x, mut y) = (Vec::new(), Vec::new());
    crate::dtype::to_f32(tensor.dtype, tensor.data.bytes()?, &mut x)?;
    crate::dtype::to_f32(w.dtype, w.data.bytes()?, &mut y)?;
    let bytes: Vec<u8> = x.iter().zip(&y).flat_map(|(a, b)| (a * b).to_le_bytes()).collect();
    Ok(CanonicalTensor {
        name: gguf_name,
        dtype: DTypeId::Float32,
        shape: tensor.shape.clone(),
        data: owned_data(&bytes)?,
        attrs: tensor.attrs.clone(),
    })
}

/// One Engram layer's table (`engram_rows`): the checkpoint's e4m3 codes times 2^(e - 127), e the companion E8M0
/// scale of each 32 values, which BF16 holds exactly; the converter writes them BF16 (F32 with `--outtype f32`) as
/// the rows of per_layer_token_embd. Written BF16 here.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek41.py DeepseekV41Model._write_engram_tables
fn engram_table(root: &Path, tensor: &CanonicalTensor, scale: &CanonicalTensor) -> Result<CanonicalTensor> {
    let [rows, dim] = tensor.shape[..] else {
        return Err(malformed(root, format!("{}: an Engram table of shape {:?}", tensor.name, tensor.shape)));
    };
    if !dim.is_multiple_of(32) || scale.shape != [rows, dim / 32] || scale.data.len() as u64 != rows * dim / 32 {
        return Err(malformed(root, format!("{}: {:?} with scales {:?}", tensor.name, tensor.shape, scale.shape)));
    }
    // The codes are e4m3 bytes, stored as F8_E4M3 or as U8 (the published checkpoint and the small one: U8).
    let codes = match tensor.dtype {
        DTypeId::Uint8 | DTypeId::Int8 | DTypeId::Float8E4m3fn => DTypeId::Float8E4m3fn,
        other => {
            return Err(malformed(root, format!("{}: Engram codes of type {other:?}, not e4m3 bytes", tensor.name)));
        }
    };
    let mut values = Vec::new();
    crate::dtype::to_f32(codes, tensor.data.bytes()?, &mut values)?;
    let scales = scale.data.bytes()?;
    let bytes: Vec<u8> = values
        .iter()
        .enumerate()
        .flat_map(|(i, &v)| {
            let s = match scales[i / 32] {
                0 => f32::from_bits(1 << 22),
                255 => f32::NAN,
                e => f32::from_bits(u32::from(e) << 23),
            };
            half::bf16::from_f32(v * s).to_le_bytes()
        })
        .collect();
    Ok(CanonicalTensor {
        name: tensor.name.clone(),
        dtype: DTypeId::Bfloat16,
        shape: tensor.shape.clone(),
        data: owned_data(&bytes)?,
        attrs: tensor.attrs.clone(),
    })
}

/// One of DeepseekV4Model's experts as the converter writes it: packed FP4 `[rows, cols / 2]` (value 2k in the low
/// nibble of byte k, 2k + 1 in the high one) with an E8M0 scale per 32 values, `[rows, cols / 32]`, repacked into GGUF
/// MXFP4 `[rows, cols]` as gpt-oss's blocks are ([`gpt_oss_experts`]).
///
/// Each one becomes expert E of the stacked MXFP4 tensor of its block.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV4Model._write_mxfp4_expert_tensor
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.repack_mxfp4_blocks
fn fp4_expert(root: &Path, tensor: &CanonicalTensor, scales: &CanonicalTensor) -> Result<CanonicalTensor> {
    let [rows, half] = tensor.shape[..] else {
        return Err(malformed(root, format!("{}: packed FP4 of shape {:?}", tensor.name, tensor.shape)));
    };
    if !half.is_multiple_of(16) || scales.shape != [rows, half / 16] {
        return Err(malformed(
            root,
            format!("{}: packed FP4 {:?} with scales {:?}", tensor.name, tensor.shape, scales.shape),
        ));
    }
    let blocks = CanonicalTensor { shape: vec![rows, half / 16, 16], ..tensor.clone() };
    gpt_oss_experts(root, &blocks, &[scales], tensor.name.clone(), &["mxfp4_repack"])
}

/// gpt-oss's experts as the converter writes them: the interleaved gate and up rows (or bias values) taken apart, and
/// the MXFP4 blocks and their scales repacked into GGUF MXFP4 blocks.
///
/// gate_up_proj interleaves gate and up along axis 1 of `[n_expert, 2 * n_ff, ...]`: the even rows are the gate, the
/// odd ones the up projection (`rows_even`, `rows_odd`); its bias interleaves them along the last axis (`last_even`,
/// `last_odd`). `mxfp4_repack` moves bytes, not values: the blocks `[..., n_blocks, 16]` and their E8M0 scales
/// `[..., n_blocks]` become GGUF MXFP4 blocks of the scale byte and 16 bytes `qs`. The checkpoint has value 2k in the
/// low nibble and 2k + 1 in the high nibble of byte k; GGUF has value j in the low and j + 16 in the high nibble of
/// `qs[j]`. So the bytes are exactly the checkpoint's, moved.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gpt_oss.py GptOssModel.generate_extra_tensors, GptOssModel.repack_mxfp4
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gpt_oss.py GptOssModel.transform_nibble_layout, GptOssModel.modify_tensors
pub(super) fn gpt_oss_experts(
    root: &Path,
    tensor: &CanonicalTensor,
    companions: &[&CanonicalTensor],
    gguf_name: String,
    transforms: &[&str],
) -> Result<CanonicalTensor> {
    let (mut shape, mut bytes) = (tensor.shape.clone(), tensor.data.bytes()?.to_vec());
    let mut scales: Option<(Vec<u64>, Vec<u8>)> =
        companions.first().map(|s| Ok::<_, Error>((s.shape.clone(), s.data.bytes()?.to_vec()))).transpose()?;
    let mut dtype = tensor.dtype;
    for &transform in transforms {
        match transform {
            "rows_even" | "rows_odd" => {
                let odd = transform == "rows_odd";
                let moved = CanonicalTensor { shape: shape.clone(), data: owned_data(&bytes)?, ..tensor.clone() };
                (shape, bytes) = every_other(root, &moved, 1, odd)?;
                if let Some((s_shape, s_bytes)) = scales.take() {
                    let moved = CanonicalTensor { shape: s_shape, data: owned_data(&s_bytes)?, ..tensor.clone() };
                    scales = Some(every_other(root, &moved, 1, odd)?);
                }
            }
            "last_even" | "last_odd" => {
                let last = shape.len().saturating_sub(1);
                (shape, bytes) = every_other(root, tensor, last, transform == "last_odd")?;
            }
            "mxfp4_repack" => {
                let Some((s_shape, s_bytes)) = scales.take() else {
                    return Err(malformed(root, format!("{}: MXFP4 blocks without their scales", tensor.name)));
                };
                let blocks = s_bytes.len();
                if tensor.dtype != DTypeId::Uint8 || shape.last() != Some(&16) || bytes.len() != 16 * blocks {
                    return Err(malformed(
                        root,
                        format!("{}: {shape:?} bytes are not MXFP4 blocks of 16 for scales {s_shape:?}", tensor.name),
                    ));
                }
                let mut packed = Vec::with_capacity(17 * blocks);
                for (block, &scale) in bytes.as_chunks::<16>().0.iter().zip(&s_bytes) {
                    // Value 2k and 2k + 1 of the block from byte k; GGUF's byte j holds value j and j + 16.
                    let value = |v: usize| if v.is_multiple_of(2) { block[v / 2] & 0xF } else { block[v / 2] >> 4 };
                    packed.push(scale);
                    packed.extend((0..16).map(|j| value(j) | (value(j + 16) << 4)));
                }
                // [..., n_blocks, 16] bytes become [..., n_blocks * 32] values.
                shape.pop();
                let last = shape.len() - 1;
                shape[last] *= 32;
                (bytes, dtype) = (packed, DTypeId::GgmlMxfp4);
            }
            other => {
                return Err(unsupported(root, format!("{}: the value change {other:?} is unknown", tensor.name)));
            }
        }
    }
    Ok(CanonicalTensor { name: gguf_name, dtype, shape, data: owned_data(&bytes)?, attrs: tensor.attrs.clone() })
}

/// Qwen3-Next's `in_proj_qkvz` regrouped: the rows of `attn_qkv` (all q, then all k, then all v) or, with `z`, those of
/// `attn_gate`.
///
/// The checkpoint groups the rows by key head: for each of the nk key heads (linear_num_key_heads) come q (dk =
/// linear_key_head_dim rows), k (dk), then v and z ((nv // nk) * dv rows each, nv = linear_num_value_heads, dv =
/// linear_value_head_dim). `attn_qkv` is all q rows, then all k, then all v, `[nk * dk * 2 + nv * dv, n_embd]`;
/// `attn_gate` is the z rows, `[nv * dv, n_embd]`. Only whole rows move, so the bytes are copied as stored.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3NextModel._split_qkvz
pub(super) fn qkvz_rows(
    root: &Path,
    tensor: &CanonicalTensor,
    dict: &Map<String, Value>,
    z: bool,
) -> Result<CanonicalTensor> {
    let count = |name: &str| -> Result<usize> {
        dict.get(name)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .filter(|&v| v > 0)
            .ok_or_else(|| malformed(root, format!("{name} is missing or not a count; the converter fails here")))
    };
    let (nk, nv) = (count("linear_num_key_heads")?, count("linear_num_value_heads")?);
    let (dk, dv) = (count("linear_key_head_dim")?, count("linear_value_head_dim")?);
    if nv % nk != 0 {
        return Err(malformed(root, format!("linear_num_value_heads {nv} is not a multiple of {nk} key heads")));
    }
    let r = nv / nk;
    let group = 2 * dk + 2 * r * dv;
    let rows = tensor.shape.first().copied().unwrap_or(0) as usize;
    if tensor.shape.len() != 2 || rows != nk * group {
        return Err(malformed(
            root,
            format!("{}: shape {:?} is not [{} rows, n_embd]", tensor.name, tensor.shape, nk * group),
        ));
    }
    let row_bytes = tensor.data.len() / rows;
    let bytes = tensor.data.bytes()?;
    // The row ranges of one key head's group: q, k, v, z.
    let part = |g: usize, from: usize, len: usize| {
        &bytes[(g * group + from) * row_bytes..(g * group + from + len) * row_bytes]
    };
    let mut out: Vec<u8> = Vec::new();
    if z {
        for g in 0..nk {
            out.extend_from_slice(part(g, 2 * dk + r * dv, r * dv));
        }
    } else {
        for (from, len) in [(0, dk), (dk, dk), (2 * dk, r * dv)] {
            for g in 0..nk {
                out.extend_from_slice(part(g, from, len));
            }
        }
    }
    let new_rows = out.len() / row_bytes;
    let mut shape = tensor.shape.clone();
    shape[0] = new_rows as u64;
    Ok(CanonicalTensor {
        name: tensor.name.clone(),
        dtype: tensor.dtype,
        shape,
        data: owned_data(&out)?,
        attrs: tensor.attrs.clone(),
    })
}

/// The router's bias of a flint block, as stored.
const FLINT_BIAS: &str = ".mlp.gate.expert_bias";

/// Whether FlintModel drops the checkpoint's router biases.
///
/// When router_expert_bias is true the converter keeps `mlp.gate.expert_bias`, renamed to a bias (exp_probs_b);
/// when it is false the bias is dropped, and when the config lacks the key and the checkpoint has the tensor the
/// converter fails. The flint name table has no row for the kept bias, so a checkpoint that keeps it is refused
/// rather than read without its row.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/flint.py FlintModel.modify_tensors
fn flint_dropped_bias(
    root: &Path,
    weights: &[&CanonicalTensor],
    dict: &Map<String, Value>,
    converter: &Converter,
) -> Result<bool> {
    if converter.class != "FlintModel" || !weights.iter().copied().any(|tensor| tensor.name.ends_with(FLINT_BIAS)) {
        return Ok(false);
    }
    match dict.get("router_expert_bias") {
        None => Err(malformed(
            root,
            "the checkpoint has router biases and config.json no router_expert_bias; the converter fails here".into(),
        )),
        Some(value) if value.as_bool() == Some(true) => Err(unsupported(
            root,
            "router_expert_bias is true: flint's router bias (exp_probs_b) is not supported".into(),
        )),
        Some(_) => Ok(true),
    }
}

thread_local! {
    /// Set while [`HfCheckpoint::load_shapes`](super::HfCheckpoint::load_shapes) runs on this thread.
    static SHAPES_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The zeros every tensor of the load whose bytes are not made shares ([`unfilled`]).
    static ZEROS: std::cell::RefCell<Option<Arc<tensmem::Buffer>>> = const { std::cell::RefCell::new(None) };
}

/// Marks this thread's loading as for shapes only until it is dropped: the expert steps then give their tensors zeros
/// ([`unfilled`]) without copying the experts.
pub(super) struct ShapesOnly;

impl ShapesOnly {
    pub(super) fn set() -> ShapesOnly {
        SHAPES_ONLY.with(|f| f.set(true));
        ShapesOnly
    }

    fn on() -> bool {
        SHAPES_ONLY.with(std::cell::Cell::get)
    }
}

impl Drop for ShapesOnly {
    fn drop(&mut self) {
        SHAPES_ONLY.with(|f| f.set(false));
        ZEROS.with(|z| z.borrow_mut().take());
    }
}

/// `len` zeros, for a tensor whose bytes a shapes-only load does not make. The tensors of one load share them, so that
/// they come to the largest tensor's size and not to all of theirs: a sparse file of the cache directory, mapped and
/// unlinked, which takes neither memory nor disk; in memory where that cannot be done (Windows removes no mapped file).
fn unfilled(len: usize) -> Result<TensorData> {
    let shared = ZEROS.with(|z| z.borrow().clone()).filter(|b| b.len() >= len);
    let zeros = match shared {
        Some(zeros) => zeros,
        None => {
            let sparse = (|| {
                static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let path = cache_dir()?.join(format!("shapes-{}-{n}.tmp", std::process::id()));
                map_unlinked(&path, |file| file.set_len(len as u64))
            })();
            let zeros = Arc::new(match sparse {
                Ok(buffer) => buffer,
                Err(_) => tensmem::MemoryBackend::allocate(&tensmem::backend::cpu::CpuBackend::new(), len)?,
            });
            ZEROS.with(|z| *z.borrow_mut() = Some(zeros.clone()));
            zeros
        }
    };
    TensorData::new(zeros, 0, len)
}

/// The new file `path`, written by `write`, mapped, and its name removed: the mapping keeps the bytes until it is dropped, and
/// no file is left. Nor is one where this fails, as it does where a mapped file cannot be removed.
fn map_unlinked(
    path: &Path,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<tensmem::Buffer> {
    let mapped = std::fs::File::create(path)
        .and_then(|mut file| write(&mut file))
        .and_then(|()| tensmem::mmap::map_file(path).map_err(std::io::Error::other));
    let removed = std::fs::remove_file(path);
    match (mapped, removed) {
        (Ok(buffer), Ok(())) => Ok(buffer),
        (mapped, removed) => {
            // Unmapped first: the file can then be removed.
            let error = mapped.err();
            if removed.is_err() {
                let _ = std::fs::remove_file(path);
            }
            Err(error.or(removed.err()).unwrap_or_else(|| std::io::Error::other("the file could not be mapped")))
        }
    }
}

/// The directory for tenslib's temporary files: `$XDG_CACHE_HOME/tenslib`, else `~/.cache/tenslib`, made if missing.
fn cache_dir() -> std::io::Result<std::path::PathBuf> {
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .filter(|d| !d.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| Path::new(&home).join(".cache")))
        .ok_or_else(|| std::io::Error::other("no cache directory (neither XDG_CACHE_HOME nor HOME is set)"))?;
    let dir = cache.join("tenslib");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// One GGUF expert tensor stacked from its per-expert slices, expert 0 first, on a new outermost axis.
///
/// No transpose. A missing expert is a failure, as in the converter, which never writes a block whose experts it
/// has not all seen and then fails.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2MoeModel.modify_tensors, LFM2MoeModel.prepare_tensors
pub(super) fn stack_experts(
    root: &Path,
    gguf_name: String,
    slices: &[Option<&CanonicalTensor>],
    spill: bool,
) -> Result<CanonicalTensor> {
    let missing = slices.iter().filter(|slice| slice.is_none()).count();
    let first = match slices.first() {
        Some(Some(first)) if missing == 0 => *first,
        _ => {
            return Err(malformed(
                root,
                format!("{gguf_name}: {missing} of {} experts are missing; the converter fails here", slices.len()),
            ));
        }
    };
    // Plain floats of different kinds are stacked as F32, which holds the others exactly: some experts' values
    // changed (convert::Change, F32) and the rest as the checkpoint has them.
    let plain = |t: &CanonicalTensor| matches!(t.dtype, DTypeId::Float32 | DTypeId::Float16 | DTypeId::Bfloat16);
    if slices.iter().flatten().any(|s| s.dtype != first.dtype) && slices.iter().flatten().all(|s| plain(s)) {
        let wide = slices
            .iter()
            .flatten()
            .map(|slice| {
                let mut values = Vec::new();
                crate::dtype::to_f32(slice.dtype, slice.data.bytes()?, &mut values)?;
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                Ok(CanonicalTensor { dtype: DTypeId::Float32, data: owned_data(&bytes)?, ..(*slice).clone() })
            })
            .collect::<Result<Vec<_>>>()?;
        return stack_experts(root, gguf_name, &wide.iter().map(Some).collect::<Vec<_>>(), spill);
    }
    let each = first.data.len();
    for slice in slices.iter().flatten() {
        if slice.dtype != first.dtype || slice.shape != first.shape {
            return Err(malformed(
                root,
                format!("{gguf_name}: {} differs in dtype or shape from {}", slice.name, first.name),
            ));
        }
    }
    let mut shape = vec![slices.len() as u64];
    shape.extend_from_slice(&first.shape);
    if ShapesOnly::on() {
        let data = unfilled(each * slices.len())?;
        return Ok(CanonicalTensor { name: gguf_name, dtype: first.dtype, shape, data, attrs: first.attrs.clone() });
    }
    let buffer = match spill.then(|| stack_to_file(slices)) {
        Some(Ok(buffer)) => buffer,
        other => {
            if let Some(Err(error)) = other {
                log::info!("{gguf_name}: stacked in memory, as the cache directory could not take it ({error})");
            }
            let backend = tensmem::backend::cpu::CpuBackend::new();
            let mut buffer = tensmem::MemoryBackend::allocate(&backend, each * slices.len())?;
            for (e, slice) in slices.iter().flatten().enumerate() {
                buffer.host_range_mut(e * each, each)?.copy_from_slice(slice.data.bytes()?);
            }
            buffer
        }
    };
    let data = TensorData::new(Arc::new(buffer), 0, each * slices.len())?;
    Ok(CanonicalTensor { name: gguf_name, dtype: first.dtype, shape, data, attrs: first.attrs.clone() })
}

/// The slices one after another in a new file of the cache directory (`$XDG_CACHE_HOME/tenslib`, else
/// `~/.cache/tenslib`), mapped and unlinked: the mapping keeps the bytes until it is dropped, and no file is left.
fn stack_to_file(slices: &[Option<&CanonicalTensor>]) -> std::io::Result<tensmem::Buffer> {
    use std::io::Write;
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = cache_dir()?;
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("experts-{}-{n}.tmp", std::process::id()));
    map_unlinked(&path, |file| {
        let mut file = std::io::BufWriter::with_capacity(1 << 22, file);
        for slice in slices.iter().flatten() {
            file.write_all(slice.data.bytes().map_err(std::io::Error::other)?)?;
        }
        file.into_inner().map_err(|e| e.into_error())?.sync_all()
    })
}

/// The gate or up half of a fused expert tensor, split on its second-to-last axis.
///
/// Qwen 3.5 MoE's `mlp.experts.gate_up_proj` is `[n_expert, 2 * n_ff_exp, n_embd]`, gate rows first. It is split
/// in two halves on its second-to-last axis, expert index outermost and no transpose; an odd axis or fewer than 3
/// axes is an error, as in the converter. The bytes are copied as stored, so the values are those of the
/// converter's float32 split.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen2MoeModel.modify_tensors
pub(super) fn expert_half(root: &Path, tensor: &CanonicalTensor, up: bool) -> Result<CanonicalTensor> {
    let n = tensor.shape.len();
    if n < 3 || !tensor.shape[n - 2].is_multiple_of(2) {
        return Err(malformed(
            root,
            format!("{}: shape {:?} cannot be split in two on its second-to-last axis", tensor.name, tensor.shape),
        ));
    }
    let rows = tensor.shape[n - 2] as usize;
    let outer: usize = tensor.shape[..n - 2].iter().map(|&d| d as usize).product();
    let bytes = tensor.data.bytes()?;
    let block = bytes.len() / outer.max(1);
    let half = block / 2;
    debug_assert_eq!(block % rows, 0);
    if ShapesOnly::on() {
        let mut shape = tensor.shape.clone();
        shape[n - 2] /= 2;
        let data = unfilled(half * outer)?;
        return Ok(CanonicalTensor {
            name: tensor.name.clone(),
            dtype: tensor.dtype,
            shape,
            data,
            attrs: tensor.attrs.clone(),
        });
    }
    let backend = tensmem::backend::cpu::CpuBackend::new();
    let mut buffer = tensmem::MemoryBackend::allocate(&backend, half * outer)?;
    for o in 0..outer {
        let start = o * block + if up { half } else { 0 };
        buffer.host_range_mut(o * half, half)?.copy_from_slice(&bytes[start..start + half]);
    }
    let mut shape = tensor.shape.clone();
    shape[n - 2] /= 2;
    let data = TensorData::new(Arc::new(buffer), 0, half * outer)?;
    Ok(CanonicalTensor { name: tensor.name.clone(), dtype: tensor.dtype, shape, data, attrs: tensor.attrs.clone() })
}

/// One part of a BailingMoeV3Model `kv_b_proj`, on the stored bytes (values unchanged, only moved).
///
/// Viewed as `[n_head, qk_nope_head_dim + v_head_dim, kv_lora_rank]` (n_head = num_attention_heads), each head's
/// first qk_nope_head_dim rows are the key part, transposed to `[kv_lora_rank, qk_nope_head_dim]` (`mla_k_b`), and
/// the rest the value part, `[v_head_dim, kv_lora_rank]` as stored (`mla_v_b`).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/bailingmoe3.py BailingMoeV3Model.modify_tensors
pub(super) fn mla_split(
    root: &Path,
    tensor: &CanonicalTensor,
    dict: &Map<String, Value>,
    key: bool,
) -> Result<CanonicalTensor> {
    let count = |name: &str| {
        dict.get(name)
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| malformed(root, format!("{name} is missing or not a count")))
    };
    let (heads, nope, v) = (count("num_attention_heads")?, count("qk_nope_head_dim")?, count("v_head_dim")?);
    let elements: usize = tensor.shape.iter().map(|&d| d as usize).product();
    let lora = elements / (heads * (nope + v)).max(1);
    if tensor.shape.len() != 2 || heads * (nope + v) * lora != elements || lora == 0 {
        return Err(malformed(
            root,
            format!("{}: shape {:?} is not [n_head * (qk_nope + v_head), kv_lora]", tensor.name, tensor.shape),
        ));
    }
    let bytes = tensor.data.bytes()?;
    let size = bytes.len() / elements;
    let at = |h: usize, row: usize, col: usize| ((h * (nope + v) + row) * lora + col) * size;
    let mut out = Vec::with_capacity(heads * if key { nope } else { v } * lora * size);
    for h in 0..heads {
        if key {
            // [n_head, kv_lora, qk_nope]: element (h, c, r) is stored element (h, r, c).
            for c in 0..lora {
                for r in 0..nope {
                    out.extend_from_slice(&bytes[at(h, r, c)..at(h, r, c) + size]);
                }
            }
        } else {
            // [n_head, v_head, kv_lora]: rows qk_nope .. of each head, as stored.
            out.extend_from_slice(&bytes[at(h, nope, 0)..at(h, nope + v, 0)]);
        }
    }
    let shape =
        if key { vec![heads as u64, lora as u64, nope as u64] } else { vec![heads as u64, v as u64, lora as u64] };
    Ok(CanonicalTensor {
        name: tensor.name.clone(),
        dtype: tensor.dtype,
        shape,
        data: owned_data(&out)?,
        attrs: tensor.attrs.clone(),
    })
}

/// The tensor names of `hadamard_packing.json` in the model directory, empty without one.
///
/// A Hadamard-folded `out_proj` is left out of Qwen 3.5's V-head reorder; the folded tensors are those this file
/// lists (`tensors[].name`).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.hadamard_folded_names
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _LinearAttentionVReorderBase._hadamard_folds_tensor
pub(super) fn hadamard_manifest(root: &Path) -> Result<Vec<String>> {
    let path = root.join("hadamard_packing.json");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(&path).map_err(|e| malformed(&path, format!("cannot read it: {e}")))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| malformed(&path, format!("not JSON: {e}")))?;
    Ok(json
        .get("tensors")
        .and_then(Value::as_array)
        .map(|list| list.iter().filter_map(|t| t.get("name")?.as_str().map(str::to_string)).collect())
        .unwrap_or_default())
}

/// The source index of each output position when V heads go from grouped order (by key head: k, v, d) to tiled
/// order (v, k, d).
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _LinearAttentionVReorderBase._reorder_v_heads
pub(super) fn v_head_perm(num_k_heads: usize, num_v_per_k: usize, head_dim: usize) -> Vec<usize> {
    let mut idx = Vec::with_capacity(num_k_heads * num_v_per_k * head_dim);
    for v in 0..num_v_per_k {
        for k in 0..num_k_heads {
            for d in 0..head_dim {
                idx.push(k * (num_v_per_k * head_dim) + v * head_dim + d);
            }
        }
    }
    idx
}

/// Qwen 3.5's linear-attention V-head reorder of one checkpoint tensor, on its stored bytes; `None` when
/// it does not apply.
///
/// It applies only when both linear-attention head counts are above 0 and differ, and only to names containing
/// `linear_attn.`. With num_v_per_k = linear_num_value_heads / linear_num_key_heads, the axis below is viewed as
/// (linear_num_key_heads, num_v_per_k, head_dim) and its first two axes are swapped, per tensor:
///
/// ```text
///   .in_proj_qkv.               axis 0, only the V rows after Q and K     head_dim linear_value_head_dim
///   .in_proj_z.                 axis 0                                    linear_value_head_dim
///   .in_proj_a. / .in_proj_b.   axis 0                                    1
///   .A_log / .dt_bias / .dt_proj  axis 0 when 1-D, else the last axis     1
///   .conv1d                     axis 0, only the channels after 2 * key_head_dim * num_key_heads
///   .out_proj.                  axis 1 (columns), unless hadamard-folded  linear_value_head_dim
/// ```
///
/// Moving whole elements leaves every value as stored, so the bytes are permuted in the stored dtype.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _LinearAttentionVReorderBase.modify_tensors
pub(super) fn v_head_reorder(
    root: &Path,
    tensor: &CanonicalTensor,
    dict: &Map<String, Value>,
    hadamard: &[String],
) -> Result<Option<CanonicalTensor>> {
    let get = |name: &str| dict.get(name).and_then(Value::as_u64).unwrap_or(0) as usize;
    let (nk, nv) = (get("linear_num_key_heads"), get("linear_num_value_heads"));
    let name = &tensor.name;
    if nk == 0 || nv == 0 || nk == nv || !name.contains("linear_attn.") {
        return Ok(None);
    }
    if !nv.is_multiple_of(nk) {
        return Err(malformed(
            root,
            format!("linear_num_value_heads {nv} is not a multiple of linear_num_key_heads {nk}"),
        ));
    }
    let (per_k, hv, kd) = (nv / nk, get("linear_value_head_dim"), get("linear_key_head_dim"));
    let rank = tensor.shape.len();
    // (axis, first index of the reordered run, head_dim)
    let (axis, start, head_dim) = if name.contains(".in_proj_qkv.") {
        (0, 2 * kd * nk, hv)
    } else if name.contains(".in_proj_z.") {
        (0, 0, hv)
    } else if name.contains(".in_proj_a.") || name.contains(".in_proj_b.") {
        (0, 0, 1)
    } else if name.contains(".A_log") || name.contains(".dt_bias") || name.contains(".dt_proj") {
        (rank.saturating_sub(1), 0, 1)
    } else if name.contains(".conv1d") {
        (0, 2 * kd * nk, hv)
    } else if name.contains(".out_proj.") {
        // A manifest name and this one may differ by leading wrapper prefixes, so either may end with the other.
        if hadamard.iter().any(|n| name.ends_with(n.as_str()) || n.ends_with(name.as_str())) {
            return Ok(None);
        }
        (1, 0, hv)
    } else {
        return Ok(None);
    };
    let idx = v_head_perm(nk, per_k, head_dim);
    let dims: Vec<usize> = tensor.shape.iter().map(|&d| d as usize).collect();
    if axis >= dims.len().max(1) || start + idx.len() > dims.get(axis).copied().unwrap_or(0) {
        return Err(malformed(
            root,
            format!("{name}: shape {:?} has no run of {} values at {start} on axis {axis}", tensor.shape, idx.len()),
        ));
    }
    let bytes = tensor.data.bytes()?;
    let count: usize = dims.iter().product();
    let element = bytes.len() / count.max(1);
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product::<usize>() * element;
    let along = dims[axis];
    let mut out = Vec::with_capacity(bytes.len());
    for o in 0..outer {
        for j in 0..along {
            let source = if j >= start && j < start + idx.len() { start + idx[j - start] } else { j };
            let at = (o * along + source) * inner;
            out.extend_from_slice(&bytes[at..at + inner]);
        }
    }
    Ok(Some(CanonicalTensor {
        name: tensor.name.clone(),
        dtype: tensor.dtype,
        shape: tensor.shape.clone(),
        data: owned_data(&out)?,
        attrs: tensor.attrs.clone(),
    }))
}

/// The rows of Q (`k` false, `num_attention_heads` heads) or K (`num_key_value_heads`) in the interleaved order of
/// RoPE pairs, as [`permute_rows`] puts LlamaModel's: MuseGlimmerModel's `_unpermute_for_rope`, and NemotronHModel's
/// inherited permutation (no block of it rotates, so its scores do not change).
// UPSTREAM llama.cpp a9d9b7e28652 conversion/muse_glimmer.py MuseGlimmerModel._unpermute_for_rope
// UPSTREAM llama.cpp a9d9b7e28652 conversion/llama.py LlamaModel.permute
fn rope_interleave(
    root: &Path,
    tensor: &CanonicalTensor,
    dict: &Map<String, Value>,
    k: bool,
) -> Result<CanonicalTensor> {
    let n_head = find_hparam(dict, &["num_attention_heads"]).and_then(Value::as_u64);
    let heads = if k { find_hparam(dict, &["num_key_value_heads"]).and_then(Value::as_u64).or(n_head) } else { n_head };
    let heads = heads.ok_or_else(|| malformed(root, format!("{}: config.json has no head count", tensor.name)))?;
    let rows = tensor.shape.first().copied().unwrap_or(0) as usize;
    let permuted = permute_rows(tensor.data.bytes()?, rows, heads as usize).ok_or_else(|| {
        malformed(
            root,
            format!("{}: shape {:?} cannot be split into {heads} heads of RoPE pairs", tensor.name, tensor.shape),
        )
    })?;
    Ok(CanonicalTensor { data: owned_data(&permuted)?, ..tensor.clone() })
}

/// The Q and K norm weights MuseGlimmerModel writes for every block, which no checkpoint tensor gives: Q's every value
/// `qk_scale_factor`, K's ones, `head_dim` values in float32 (the graph's norms have no weight of their own, and Q is
/// then scaled).
// UPSTREAM llama.cpp a9d9b7e28652 conversion/muse_glimmer.py MuseGlimmerModel.modify_tensors
fn muse_glimmer_qk_norms(root: &Path, dict: &Map<String, Value>, n_layer: usize) -> Result<Vec<CanonicalTensor>> {
    let head_dim = find_hparam(dict, &["head_dim"])
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(root, "config.json has no head_dim".into()))?;
    let scale = find_hparam(dict, &["qk_scale_factor"])
        .and_then(Value::as_f64)
        .ok_or_else(|| malformed(root, "config.json has no qk_scale_factor".into()))? as f32;
    let column = |value: f32| -> Result<TensorData> {
        owned_data(&(0..head_dim).flat_map(|_| value.to_le_bytes()).collect::<Vec<u8>>())
    };
    let mut out = Vec::with_capacity(2 * n_layer);
    for block in 0..n_layer {
        for (name, value) in [("attn_q_norm", scale), ("attn_k_norm", 1.0)] {
            out.push(CanonicalTensor {
                name: format!("blk.{block}.{name}.weight"),
                dtype: DTypeId::Float32,
                shape: vec![head_dim],
                data: column(value)?,
                attrs: Default::default(),
            });
        }
    }
    Ok(out)
}

/// The Mamba-2 mixer's norm weight as one row per group: `x.reshape(n_groups, -1)`, config.json's `n_groups`. Moves
/// no value.
// UPSTREAM llama.cpp a9d9b7e28652 conversion/granite.py Mamba2Model.modify_tensors
fn ssm_norm_groups(root: &Path, tensor: &CanonicalTensor, dict: &Map<String, Value>) -> Result<CanonicalTensor> {
    let groups = find_hparam(dict, &["n_groups"])
        .and_then(Value::as_u64)
        .ok_or_else(|| malformed(root, format!("{}: config.json has no n_groups", tensor.name)))?;
    let count: u64 = tensor.shape.iter().product();
    if groups == 0 || !count.is_multiple_of(groups) {
        return Err(malformed(root, format!("{}: {count} values are not {groups} groups", tensor.name)));
    }
    Ok(CanonicalTensor { shape: vec![groups, count / groups], ..tensor.clone() })
}

/// One checkpoint tensor under its GGUF name, with the value changes of its row applied in order.
///
/// The changes apply in the order listed. The converter makes each one as a torch float32 operation, after it
/// has widened a BF16 (or any other non-F16, non-F32) tensor to float32. A tensor no change touches keeps its
/// stored dtype and bytes here: widening BF16 to float32 is exact, so the values are the converter's.
pub(super) fn hand_transform(
    root: &Path,
    tensor: &CanonicalTensor,
    gguf_name: String,
    transforms: &[&str],
) -> Result<CanonicalTensor> {
    let mut shape = tensor.shape.clone();
    let mut values: Option<Vec<f32>> = None;
    let mut keep_f16 = tensor.dtype == DTypeId::Float16;
    let widen = |values: &mut Option<Vec<f32>>| -> Result<()> {
        if values.is_none() {
            let mut v = Vec::new();
            crate::dtype::to_f32(tensor.dtype, tensor.data.bytes()?, &mut v)?;
            *values = Some(v);
        }
        Ok(())
    };
    for &transform in transforms {
        match transform {
            // x + 1: a norm weight stored for an RMSNorm that multiplies by 1 + w. An F16 tensor stays F16 in the
            // converter, so the sum is rounded to F16, as for gemma3.
            "plus_one" => {
                widen(&mut values)?;
                for x in values.as_mut().expect("widened") {
                    *x = if keep_f16 { half::f16::from_f32(*x + 1.0).to_f32() } else { *x + 1.0 };
                }
            }
            // -exp(x): A_log stored as the decay coefficient itself.
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3NextModel.modify_tensors
            // DECISION: exp is computed in f64 and rounded once to f32: the correctly rounded value, but for a rare
            // argument (the f64 is tensmath's `math::exp64`, the same bits on every machine, within a few 2^-53 of
            // exact). torch's float32 exp is not specified to the last bit; the comparison with the converter's
            // file is in the README.
            "neg_exp" => {
                widen(&mut values)?;
                for x in values.as_mut().expect("widened") {
                    *x = -(crate::kernels::math::exp64(*x as f64) as f32);
                }
                keep_f16 = false;
            }
            // Drop the axes of size 1.
            "squeeze" => shape.retain(|&d| d != 1),
            // Drop axis 1 of a 3-axis tensor (Inkling2Model's convolution weight [C, 1, K]).
            "squeeze1_3d" => {
                if shape.len() == 3 && shape[1] == 1 {
                    shape.remove(1);
                }
            }
            // A transpose (Inkling2Model's rel_logits_proj.proj), or a static convolution weight [K, C] reversed in
            // time and transposed: the values move, so they are widened as the converter's float32 tensors are.
            "transpose" | "flip0_t" => {
                widen(&mut values)?;
                let [rows, cols] = shape[..] else {
                    return Err(malformed(
                        root,
                        format!("{}: {transform} of a tensor of shape {shape:?}", tensor.name),
                    ));
                };
                let (rows, cols) = (rows as usize, cols as usize);
                let v = values.as_mut().expect("widened");
                let flip = transform == "flip0_t";
                let moved: Vec<f32> = (0..cols * rows)
                    .map(|i| v[(if flip { rows - 1 - i % rows } else { i % rows }) * cols + i / rows])
                    .collect();
                *v = moved;
                shape = vec![cols as u64, rows as u64];
            }
            // The linear-attention V-head reorder, which changes nothing when the key and value head counts are equal.
            // DECISION: done on the stored bytes before this function, by `v_head_reorder`, rather than here on
            // float32 values: it only moves elements, and it is the first change of every row that has it.
            "v_reorder" => {}
            // gate_half and up_half: done on the stored bytes before this function, by `expert_half`, for the
            // same reason; mla_k_b and mla_v_b by `mla_split`, qkvz_qkv and qkvz_z by `qkvz_rows`.
            "gate_half" | "up_half" | "mla_k_b" | "mla_v_b" | "qkvz_qkv" | "qkvz_z" => {}
            // Moves of whole rows or shapes, done on the stored bytes before this function by `rope_interleave` and
            // `ssm_norm_groups`, which read config.json.
            "rope_interleave_q" | "rope_interleave_k" | "ssm_norm_groups" => {}
            // One value per head as a column, [n, 1] (Mamba-2's D); with -exp(x) first (its A_log), the DECISION of
            // neg_exp holding for the exp.
            // UPSTREAM llama.cpp a9d9b7e28652 conversion/nemotron.py NemotronHModel.modify_tensors
            "col" => shape = vec![shape.iter().product(), 1],
            "neg_exp_col" => {
                widen(&mut values)?;
                for x in values.as_mut().expect("widened") {
                    *x = -(crate::kernels::math::exp64(*x as f64) as f32);
                }
                keep_f16 = false;
                shape = vec![shape.iter().product(), 1];
            }
            // exp(x) reshaped to one row per head: A_log stored as exp(A_log). The converter uses torch's float32
            // exp, as for neg_exp, and the DECISION of neg_exp holds: exp in f64, rounded once to f32.
            "exp_col" => {
                widen(&mut values)?;
                for x in values.as_mut().expect("widened") {
                    *x = crate::kernels::math::exp64(*x as f64) as f32;
                }
                keep_f16 = false;
                shape = vec![shape.iter().product(), 1];
            }
            // [C, K] or [C, 1, K] reshaped to [1, C, 1, K]: no value changes.
            "conv_1c1k" => {
                let fits = matches!(shape[..], [_, _] | [_, 1, _]);
                if !fits {
                    return Err(malformed(
                        root,
                        format!("{}: shape {shape:?} is not [C, K] or [C, 1, K]", tensor.name),
                    ));
                }
                shape = vec![1, shape[0], 1, shape[shape.len() - 1]];
            }
            // Keep the first n rows, n the converter's token count ([`converter_token_count`]); every row when n
            // is larger, as a Python slice does.
            "trim_vocab" => {
                let n = converter_token_count(root)?;
                let rows = shape.first().copied().unwrap_or(0);
                if n < rows {
                    if values.is_some() {
                        return Err(unsupported(
                            root,
                            format!("{}: trim_vocab after another value change", tensor.name),
                        ));
                    }
                    let row_bytes = tensor.data.len() / rows as usize;
                    let kept = owned_data(&tensor.data.bytes()?[..row_bytes * n as usize])?;
                    shape[0] = n;
                    return Ok(CanonicalTensor {
                        name: gguf_name,
                        dtype: tensor.dtype,
                        shape,
                        data: kept,
                        attrs: tensor.attrs.clone(),
                    });
                }
            }
            other => {
                return Err(unsupported(root, format!("{}: the value change {other:?} is unknown", tensor.name)));
            }
        }
    }
    let (dtype, data) = match values {
        None => (tensor.dtype, tensor.data.clone()),
        Some(values) if keep_f16 => {
            let bytes: Vec<u8> = values.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect();
            (DTypeId::Float16, owned_data(&bytes)?)
        }
        Some(values) => {
            let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            (DTypeId::Float32, owned_data(&bytes)?)
        }
    };
    Ok(CanonicalTensor { name: gguf_name, dtype, shape, data, attrs: tensor.attrs.clone() })
}

/// The converter's token count for `trim_vocab`: the entries of tokenizer.json's model vocabulary plus
/// its added tokens, which is what Gemma3Model counts when there is no tokenizer.model.
///
/// DECISION: a directory with a tokenizer.model is refused here: the converter would count the pieces of the
/// SentencePiece model instead, which this function does not read.
// UPSTREAM llama.cpp f6d944f6d5d3 conversion/gemma.py Gemma3Model.modify_tensors
pub(super) fn converter_token_count(root: &Path) -> Result<u64> {
    if root.join("tokenizer.model").exists() {
        return Err(unsupported(root, "trim_vocab with a tokenizer.model is not supported".into()));
    }
    let path = root.join("tokenizer.json");
    let text = std::fs::read_to_string(&path).map_err(|e| malformed(&path, format!("cannot read it: {e}")))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| malformed(&path, format!("not JSON: {e}")))?;
    let vocab = json.get("model").and_then(|m| m.get("vocab"));
    let vocab = match vocab {
        Some(Value::Object(map)) => map.len(),
        Some(Value::Array(list)) => list.len(),
        _ => return Err(malformed(&path, "model.vocab is missing".into())),
    };
    let added = json.get("added_tokens").and_then(Value::as_array).map_or(0, Vec::len);
    Ok((vocab + added) as u64)
}

/// What [`convert_tensors`] works out from a directory whatever tensors it is given, kept from its first call to the
/// next: called for each tensor alone, it would spend its time on these.
#[derive(Default)]
pub(super) struct Kept {
    /// The architecture's name table, filled in for every block.
    names: std::cell::OnceCell<NameMap>,
    /// For a Qwen3 reranker, the ids of "yes" and "no".
    reranker: std::cell::OnceCell<Option<[usize; 2]>>,
}

/// Renames every tensor, drops what the converter drops, and reorders the llama Q and K rows. `kept` is new, or that of
/// an earlier call for the same directory.
pub(super) fn convert_tensors(
    root: &Path,
    weights: &[&CanonicalTensor],
    dict: &Map<String, Value>,
    converter: &Converter,
    kept: &Kept,
) -> Result<Vec<CanonicalTensor>> {
    let n_layer = find_hparam(dict, &["n_layers", "num_hidden_layers", "n_layer", "num_layers"])
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    if let Some((_, table)) = HF_HAND_TABLES.iter().find(|(arch, _)| *arch == converter.arch.name()) {
        let dropped = flint_dropped_bias(root, weights, dict, converter)?;
        // Qwen3NextModel and NemotronHModel read as with --no-mtp (`qwen35_mtp_blocks`, `nemotron_h_keys`): the MTP
        // head's tensors are left out.
        let no_mtp = matches!(converter.class, "Qwen3NextModel" | "NemotronHModel");
        // MuseGlimmerModel's vision tower and its adapter and projection belong to the projector file (--mmproj).
        // UPSTREAM llama.cpp a9d9b7e28652 conversion/muse_glimmer.py MuseGlimmerVisionModel.filter_tensors
        let muse_vision = |name: &str| {
            converter.class == "MuseGlimmerModel"
                && ["vision_tower.", "vision_adapter.", "vision_projection."].iter().any(|p| name.contains(p))
        };
        // DeepseekV2Model drops the blocks at or past num_hidden_layers (its MTP blocks); Glm4MoeLiteModel keeps
        // them, as blocks of the model with their nextn rows.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV2Model.modify_tensors
        let past_the_blocks = |name: &str| {
            converter.class == "DeepseekV2Model"
                && name
                    .strip_prefix("model.layers.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|block| block.parse::<usize>().ok())
                    .is_some_and(|block| block >= n_layer)
        };
        // Inkling2Model drops the vision tower, the MTP and Markov heads and the next-token predictors (the projector
        // and the DSpark draft are other files).
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/inkling2.py Inkling2Model.filter_tensors
        let inkling_drop = |name: &str| {
            converter.class == "Inkling2LoopModel"
                && ["visual.", "vision_tower.", "mtp.", "markov_head", "nextn_predict"].iter().any(|p| name.contains(p))
        };
        // DeepseekV4Model drops aligner.* and image_* (the projector), mtp.* (without --mtp) and the hash layers'
        // ffn.gate.bias.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/deepseek.py DeepseekV4Model.filter_tensors
        let hash_layers = dict.get("num_hash_layers").and_then(Value::as_u64).unwrap_or(0) as usize;
        // DeepseekV41Model likewise drops the DSpark stages (mtp.*) and the vision tower.
        let deepseek4_drop = |name: &str| {
            matches!(converter.class, "DeepseekV4Model" | "DeepseekV41Model")
                && (["aligner.", "image_", "mtp."].iter().any(|p| name.starts_with(p))
                    || name
                        .strip_prefix("layers.")
                        .and_then(|rest| rest.split_once(".ffn.gate.bias").filter(|(_, tail)| tail.is_empty()))
                        .and_then(|(block, _)| block.parse::<usize>().ok())
                        .is_some_and(|block| block < hash_layers))
        };
        let skip = |name: &str| {
            (dropped && name.ends_with(FLINT_BIAS))
                || (no_mtp && name.starts_with("mtp."))
                || past_the_blocks(name)
                || inkling_drop(name)
                || deepseek4_drop(name)
                || muse_vision(name)
        };
        if converter.class == "BailingMoeV3Model" {
            // attention.g_proj becomes attn_gate in a full-attention block and ssm_g_a in a KDA block; an
            // attention.f_proj in a full-attention block is an error, as in the converter.
            // UPSTREAM llama.cpp f6d944f6d5d3 conversion/bailingmoe3.py BailingMoeV3Model.modify_tensors
            let group = dict.get("layer_group_size").and_then(Value::as_u64).filter(|&g| g > 0).unwrap_or(1);
            let full = |block: Option<usize>| {
                block.is_some_and(|b| super::arch_keys::bailingmoe3_full_attention(b as u64, n_layer as u64, group))
            };
            let choose = |block: Option<usize>, gguf: &str| -> Result<bool> {
                if gguf.ends_with(".ssm_f_a.weight") && full(block) {
                    return Err(malformed(root, format!("block {block:?} is full attention but has f_proj")));
                }
                Ok(if gguf.ends_with(".ssm_g_a.weight") {
                    !full(block)
                } else if gguf.ends_with(".attn_gate.weight") {
                    full(block)
                } else {
                    true
                })
            };
            return hand_tensors(root, weights, dict, table, n_layer, &skip, &choose, None);
        }
        // Since llama.cpp f6d944f6d5d3 (qwen35moe since 9835ebd03ce7) the converter fuses in_proj_qkv with in_proj_z, and
        // in_proj_b with in_proj_a, into one attn_qkv_gate and one ssm_beta_alpha tensor, unless the checkpoint has a quantization_config,
        // keeps FP8, is Hadamard-folded or is a LoRA; the table lists both forms. The graph of either takes both with
        // the same values. DECISION: the separate rows are taken, one tensor per checkpoint tensor, rather than the
        // fused ones, which would need the two checkpoint tensors joined here for nothing.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py _LinearAttentionVReorderBase._merge_shared_input
        let separate = |_: Option<usize>, gguf: &str| -> Result<bool> {
            Ok(!(gguf.ends_with(".attn_qkv_gate.weight") || gguf.ends_with(".ssm_beta_alpha.weight")))
        };
        let mut out =
            hand_tensors(root, weights, dict, table, n_layer, &skip, &separate, fp8_setting(converter.class, dict))?;
        if converter.class == "MuseGlimmerModel" {
            out.extend(muse_glimmer_qk_norms(root, dict, n_layer)?);
        }
        return Ok(out);
    }
    let names = kept.names.get_or_init(|| NameMap::new(converter, n_layer));

    // Qwen3Model renames like Qwen2Model unless the checkpoint is a reranker or has a `linear.weight` tensor; then
    // it changes the head. Loading such a checkpoint as a plain language model would silently give the wrong model.
    //
    // DECISION: a reranker gets the converter's head (`cls.output.weight`, the "yes" and "no" rows of the output
    // head); a checkpoint with a `linear.weight` is an embedding model's output projection, which tenslib does not
    // read, and is refused.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/qwen.py Qwen3Model.modify_tensors
    //
    // Observed for Qwen3-0.6B, a chat model: the names and keys equal those convert_hf_to_gguf.py writes
    // at llama.cpp 6050b467c07a, and the logits are bit-identical to its
    // F32 output.
    let mut reranker_rows: Option<[usize; 2]> = None;
    if converter.class == "Qwen3Model" {
        reranker_rows = match kept.reranker.get() {
            Some(rows) => *rows,
            None => {
                let rows = if qwen3_is_reranker(root, dict, converter)? { Some(qwen3_yes_no(root)?) } else { None };
                *kept.reranker.get_or_init(|| rows)
            }
        };
        if weights.iter().any(|t| t.name == "linear.weight") {
            return Err(unsupported(
                root,
                "this Qwen3 checkpoint has a linear.weight tensor, the output projection of an embedding model; \
                 tenslib runs chat models only"
                    .into(),
            ));
        }
    }

    let mut out: Vec<CanonicalTensor> = Vec::with_capacity(weights.len());
    let mut seen: HashMap<String, String> = HashMap::new();
    let tied = dict.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false);
    for tensor in weights.iter().copied() {
        // For a reranker with a tied head, the tensor whose name contains `embed_tokens` also gives cls.output.weight
        // (its rows for yes and no, in that order) and is then renamed as usual. With an untied head, the tensor whose
        // name contains `lm_head` gives only cls.output.weight, and the head itself is not written.
        if let Some(ids) = reranker_rows {
            let is_tied_head = tied && tensor.name.contains("embed_tokens");
            let is_real_head = !tied && tensor.name.contains("lm_head");
            if is_tied_head || is_real_head {
                out.push(qwen3_cls_output(root, tensor, ids)?);
                if is_real_head {
                    continue;
                }
            }
        }
        // HunYuanModel skips lm_head.weight when the embeddings are tied (Hy-MT2-7B), so a tied model has no output
        // tensor.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/hunyuan.py HunYuanModel.modify_tensors
        if converter.class == "HunYuanModel" && tied && tensor.name == "lm_head.weight" {
            continue;
        }
        // Spark2_5Model renames self_attn.q_k_v_proj to attn_qkv and checks that g_proj has num_attention_heads
        // rows; no value changes.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/spark2_5.py Spark2_5Model.modify_tensors
        let spark_qkv = (converter.class == "Spark2_5Model")
            .then(|| tensor.name.strip_suffix(".self_attn.q_k_v_proj.weight"))
            .flatten()
            .and_then(|stem| stem.strip_prefix("model.layers."))
            .filter(|block| !block.is_empty() && block.bytes().all(|b| b.is_ascii_digit()));
        if converter.class == "Spark2_5Model" && tensor.name.ends_with(".self_attn.g_proj.weight") {
            let heads = dict.get("num_attention_heads").and_then(Value::as_u64);
            if tensor.shape.first().copied() != heads {
                return Err(malformed(
                    root,
                    format!(
                        "{}: {:?} rows, not num_attention_heads; the converter raises",
                        tensor.name,
                        tensor.shape.first()
                    ),
                ));
            }
        }
        let gguf_name = match spark_qkv {
            Some(block) => format!("blk.{block}.attn_qkv.weight"),
            None => match names.rename(&tensor.name, root)? {
                Renamed::Dropped => continue,
                Renamed::Gguf(name) => name,
            },
        };
        if let Some(first) = seen.insert(gguf_name.clone(), tensor.name.clone()) {
            return Err(malformed(root, format!("tensors {first:?} and {:?} both become {gguf_name:?}", tensor.name)));
        }
        let filtered = names.filtered(&tensor.name).unwrap_or_default();
        // LFM2Model and LFM3Model squeeze the short convolution's weight from [n_embd, 1, L] to [n_embd, L]. The
        // bytes do not change.
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm2.py LFM2Model.modify_tensors
        // UPSTREAM llama.cpp f6d944f6d5d3 conversion/lfm3.py LFM3Model.modify_tensors
        if matches!(converter.class, "LFM2Model" | "LFM3Model") && gguf_name.ends_with(".shortconv.conv.weight") {
            if tensor.shape.len() != 3 || tensor.shape[1] != 1 {
                return Err(malformed(root, format!("{}: shape {:?} is not [n, 1, l]", tensor.name, tensor.shape)));
            }
            out.push(CanonicalTensor {
                name: gguf_name,
                dtype: tensor.dtype,
                shape: vec![tensor.shape[0], tensor.shape[2]],
                data: tensor.data.clone(),
                attrs: tensor.attrs.clone(),
            });
            continue;
        }
        if converter.class == "Gemma3Model"
            && let Some(changed) = gemma3_tensor(root, &filtered, &gguf_name, tensor, dict)?
        {
            out.push(changed);
            continue;
        }
        let data = match names.permuted_heads(&filtered, dict) {
            None => tensor.data.clone(),
            // Reordering rows changes no shape (its check is made when the values are).
            Some(_) if ShapesOnly::on() => tensor.data.clone(),
            Some(heads) => {
                let rows = tensor.shape.first().copied().unwrap_or(0) as usize;
                let permuted = permute_rows(tensor.data.bytes()?, rows, heads as usize).ok_or_else(|| {
                    malformed(
                        root,
                        format!(
                            "{}: shape {:?} cannot be split into {heads} heads of RoPE pairs",
                            tensor.name, tensor.shape
                        ),
                    )
                })?;
                owned_data(&permuted)?
            }
        };
        out.push(CanonicalTensor {
            name: gguf_name,
            dtype: tensor.dtype,
            shape: tensor.shape.clone(),
            data,
            attrs: tensor.attrs.clone(),
        });
    }
    Ok(out)
}
