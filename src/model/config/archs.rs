//! The keys of the architectures whose hyperparameters need more than `ModelConfig::from_gguf_with_vocab` reads
//! for all: qwen35's linear attention, gemma4's per-block sizes, deepseek2's latent attention and experts, and
//! bailingmoe3's mix of the two.

use super::*;

/// The most n-gram sizes and hash heads qwen4exp's PLE and deepseek41's Engram may have: files are made within these
/// limits, and one beyond them is refused.
// UPSTREAM llama.cpp a9d9b7e28652 src/llama-hparams.h LLAMA_MAX_PLE_NGRAM, LLAMA_MAX_PLE_HEADS
const MAX_PLE_NGRAM: usize = 8;
const MAX_PLE_HEADS: usize = 64;

/// `{arch}.rope.dimension_sections`, the IMROPE sections (t, h, w, e) of qwen35 and qwen3vl.
///
/// The key is required. It holds up to four values, the missing ones taken as 0, or one value for all four
/// (qwen3vl's converter writes the checkpoint's three `mrope_section` values and a 0). The sections together, and
/// rope.dimension_count, may not exceed key_length.
///
/// # Errors
///
/// [`Error::RuleViolation`] ([`crate::rules::MODEL_HYPERPARAMETERS`]) for a missing key or sections too wide,
/// [`Error::Malformed`] for a mistyped one.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::load_arch_hparams
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3vl.cpp llama_model_qwen3vl::load_arch_hparams
pub(super) fn rope_sections(
    metadata: &Metadata,
    path: &Path,
    arch: Architecture,
    d: usize,
    n_rot: usize,
) -> Result<[usize; 4]> {
    let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
    let violation = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let prefix = arch.name();
    let mut sections = [0usize; 4];
    match metadata.get(&format!("{prefix}.rope.dimension_sections")) {
        Some(TypedValue::Array(values)) => {
            let values = values.to_u64_vec().filter(|v| v.len() <= 4).ok_or_else(|| {
                malformed(format!("{prefix}.rope.dimension_sections is not an array of up to 4 integers"))
            })?;
            for (slot, v) in sections.iter_mut().zip(values) {
                *slot = v as usize;
            }
        }
        Some(value) => {
            let v =
                value.as_u64().ok_or_else(|| malformed(format!("{prefix}.rope.dimension_sections is not a number")))?;
            sections = [v as usize; 4];
        }
        None => return Err(violation("rope.dimension_sections is required".into())),
    }
    if sections.iter().sum::<usize>() > d || n_rot > d {
        return Err(violation(format!(
            "rope.dimension_sections {sections:?} or rope.dimension_count {n_rot} exceeds key_length {d}"
        )));
    }
    Ok(sections)
}

/// The qwen35 keys beyond the common ones: the RoPE sections, which blocks are linear attention, and
/// the sizes of those. `n_layer` counts the language blocks, `n_layer_all` every block in the file.
///
/// # Errors
///
/// [`Error::RuleViolation`] for sections or linear-attention sizes that break the checks below,
/// [`Error::Malformed`] for a missing or mistyped key.
pub(super) fn qwen35(
    metadata: &Metadata,
    path: &Path,
    arch: Architecture,
    n_layer: usize,
    n_layer_all: usize,
    d: usize,
    n_rot: usize,
) -> Result<([usize; 4], Vec<bool>, Option<SsmConfig>)> {
    let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let prefix = arch.name();
    let get = |name: &str| metadata.get(&format!("{prefix}.{name}"));
    // qwen35moe, qwen3next and qwen4exp files are read by the same code, as their keys mean the same. qwen3next has
    // no rope.dimension_sections to require, and its key heads are repeated for the loader (below).
    let uint = |name: &str| -> Result<usize> {
        get(name)
            .and_then(TypedValue::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| malformed(format!("{prefix}.{name} is required but missing")))
    };

    // The RoPE sections (`rope_sections`).
    // qwen3next rotates rope.dimension_count values with plain NEOX RoPE and never reads rope.dimension_sections
    // (llama.cpp gives it the NEOX type, not IMROPE). For text the multi-section rotation is NEOX's, when every pair
    // takes its angle from a position channel that holds the token's position: three equal sections do that, as
    // many pairs as there are (`kernels::rope_table_multi` reads the first three channels, which text fills alike).
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen3next.cpp llama_model_qwen3next::load_arch_hparams
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_rope_type
    let plain_neox = arch == Architecture::Qwen3Next;
    let sections = if plain_neox {
        if n_rot > d {
            return Err(rule(format!("rope.dimension_count {n_rot} exceeds key_length {d}")));
        }
        let each = n_rot.div_ceil(2).div_ceil(3);
        [each, each, each, 0]
    } else {
        rope_sections(metadata, path, arch, d, n_rot)?
    };

    // Which blocks are linear attention: those whose attention.recurrent_layers entry is true, when the file has
    // the key (one bool stands for every block). Without it, every language block but each
    // full_attention_interval-th (default 4, counting from 1); an MTP block never is.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen35.cpp llama_model_qwen35::load_arch_hparams
    let recurrent: Vec<bool> = match get("attention.recurrent_layers") {
        Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() == n_layer_all => flags[..n_layer].to_vec(),
        Some(TypedValue::Bool(all)) => vec![*all; n_layer],
        Some(_) => {
            return Err(malformed(format!(
                "{prefix}.attention.recurrent_layers is not a bool or an array of {n_layer_all} bools"
            )));
        }
        None => {
            let interval = get("full_attention_interval").and_then(TypedValue::as_u64).unwrap_or(4) as usize;
            if interval == 0 {
                return Err(malformed(format!("{prefix}.full_attention_interval is 0")));
            }
            (0..n_layer).map(|il| !(il + 1).is_multiple_of(interval)).collect()
        }
    };

    // Keys and values share one head size: the value head size, inner_size / time_step_rank, must be state_size,
    // and the key heads (group_count) must divide the value heads (time_step_rank).
    let ssm = SsmConfig {
        d_conv: uint("ssm.conv_kernel")?,
        d_inner: uint("ssm.inner_size")?,
        d_state: uint("ssm.state_size")?,
        n_v_heads: uint("ssm.time_step_rank")?,
        n_k_heads: uint("ssm.group_count")?,
    };
    let heads_fit = ssm.n_v_heads > 0
        && ssm.n_k_heads > 0
        && ssm.n_v_heads.is_multiple_of(ssm.n_k_heads)
        && ssm.d_inner == ssm.n_v_heads * ssm.d_state;
    if !heads_fit || ssm.d_conv == 0 {
        return Err(rule(format!(
            "ssm.inner_size {} is not ssm.time_step_rank {} times ssm.state_size {}, ssm.group_count {} does \
                 not divide the value heads, or ssm.conv_kernel is 0",
            ssm.d_inner, ssm.n_v_heads, ssm.d_state, ssm.n_k_heads
        )));
    }
    // qwen3next: value head h reads key head h // r, where r is the value heads per key head, and the step reads
    // key head h % n_k_heads. Each key head is repeated r times in place when the
    // tensors are loaded (as llama.cpp does before the step, 'repeat interleave'), so that it has one key head per
    // value head and the step is unchanged (`Loader`, qwen3next's `attn_qkv` rows and `ssm_conv1d` rows).
    let ssm = if arch == Architecture::Qwen3Next { SsmConfig { n_k_heads: ssm.n_v_heads, ..ssm } } else { ssm };
    Ok((sections, recurrent, Some(ssm)))
}

/// qwen4exp's keys beyond qwen35moe's: hyper-connections, QSA's indexer and compress ratios, and PLE.
///
/// A file is refused unless hyper_connection.count is above 1 and hyper_connection.low_rank and the three indexer
/// keys are not 0 (the ssm keys and full_attention_interval are checked by [`qwen35`]). The non-zero
/// attention.compress_ratios entries share one value, above 1, that divides attention.indexer.top_k, and no
/// linear-attention block has one. With ple.layers: it names one block, a linear-attention block below
/// block_count; ple.ngram_size is 2 to 8 and the head count, (ngram_size - 1) * heads_per_ngram, 1 to 64;
/// layer_multipliers has at least ngram_size entries, head_offsets and head_vocab_sizes at least one per head; each
/// head's range is not empty and ends within int32; ple.conv_kernel and embedding_length_per_layer_input are not 0.
///
/// # Errors
///
/// [`Error::RuleViolation`] for a key that breaks those checks, [`Error::Malformed`] for a missing one.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/qwen4exp.cpp llama_model_qwen4exp::load_arch_hparams
pub(super) fn hyper(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    n_layer_all: usize,
    recurrent: &[bool],
) -> Result<HyperConfig> {
    let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let get = |name: &str| metadata.get(&format!("qwen4exp.{name}"));
    let uint = |name: &str| -> Result<usize> {
        get(name)
            .and_then(TypedValue::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| malformed(format!("qwen4exp.{name} is required but missing")))
    };
    let nonzero = |name: &str| -> Result<usize> {
        match uint(name)? {
            0 => Err(rule(format!("qwen4exp.{name} is 0"))),
            v => Ok(v),
        }
    };
    let array = |name: &str| -> Result<Vec<u64>> {
        match get(name) {
            Some(TypedValue::Array(values)) => {
                values.to_u64_vec().ok_or_else(|| malformed(format!("qwen4exp.{name} is not an array of integers")))
            }
            Some(_) => Err(malformed(format!("qwen4exp.{name} is not an array"))),
            None => Err(malformed(format!("qwen4exp.{name} is required but missing"))),
        }
    };
    let streams = uint("hyper_connection.count")?;
    if streams <= 1 {
        return Err(rule(format!("qwen4exp.hyper_connection.count is {streams}, not above 1")));
    }
    let low_rank = nonzero("hyper_connection.low_rank")?;
    let (indexer_heads, indexer_d, indexer_top_k) = (
        nonzero("attention.indexer.head_count")?,
        nonzero("attention.indexer.key_length")?,
        nonzero("attention.indexer.top_k")?,
    );
    // One entry for each block of the file (the MTP block's too): a language block's ratio is what is used.
    let all = match get("attention.compress_ratios") {
        Some(_) => array("attention.compress_ratios")?,
        None => vec![0; n_layer_all],
    };
    if all.len() != n_layer_all {
        return Err(malformed(format!(
            "qwen4exp.attention.compress_ratios has {} entries for {n_layer_all} blocks",
            all.len()
        )));
    }
    let compress: Vec<usize> = all[..n_layer].iter().map(|&r| r as usize).collect();
    let ratios: std::collections::BTreeSet<usize> = all.iter().map(|&r| r as usize).filter(|&r| r != 0).collect();
    if ratios.len() > 1 || ratios.iter().any(|&r| r <= 1 || !indexer_top_k.is_multiple_of(r)) {
        return Err(rule(format!(
            "attention.compress_ratios {ratios:?}: every non-zero entry must be the same, above 1 and a divisor of \
             attention.indexer.top_k {indexer_top_k}"
        )));
    }
    if let Some(il) = compress.iter().zip(recurrent).position(|(&r, &linear)| r != 0 && linear) {
        return Err(rule(format!("block {il} is linear attention and has a compress ratio")));
    }
    let ple = if get("ple.layers").is_some() {
        let layers = array("ple.layers")?;
        let layer = match layers.as_slice() {
            [layer] if (*layer as usize) < n_layer_all => *layer as usize,
            other => return Err(rule(format!("ple.layers {other:?}: exactly one block, below block_count"))),
        };
        if recurrent.get(layer) != Some(&true) {
            return Err(rule(format!("ple.layers names block {layer}, which is not a linear-attention block")));
        }
        let ngram = uint("ple.ngram_size")?;
        let per_gram = uint("ple.heads_per_ngram")?;
        if !(2..=MAX_PLE_NGRAM).contains(&ngram) || !(1..=MAX_PLE_HEADS).contains(&((ngram - 1) * per_gram)) {
            return Err(rule(format!("ple.ngram_size {ngram} with {per_gram} heads per n-gram")));
        }
        let heads = (ngram - 1) * per_gram;
        let (multipliers, offsets, vocab) =
            (array("ple.layer_multipliers")?, array("ple.head_offsets")?, array("ple.head_vocab_sizes")?);
        if multipliers.len() < ngram || offsets.len() < heads || vocab.len() < heads {
            return Err(rule("ple.layer_multipliers, head_offsets or head_vocab_sizes has too few entries".into()));
        }
        if (0..heads).any(|h| vocab[h] == 0 || offsets[h] + vocab[h] > i32::MAX as u64) {
            return Err(rule("a PLE head's range is empty or does not fit int32".into()));
        }
        let eos =
            u32::try_from(uint("ple.eos_token_id")?).map_err(|_| rule("ple.eos_token_id does not fit u32".into()))?;
        // Optional, and 0 is none: files written before the key hash a picture's place as the end token.
        // UPSTREAM llama.cpp b3c4781 src/models/qwen4exp.cpp llama_model_qwen4exp::load_arch_hparams
        let image = if get("ple.image_token_id").is_some() { uint("ple.image_token_id")? } else { 0 };
        let image = u32::try_from(image).map_err(|_| rule("ple.image_token_id does not fit u32".into()))?;
        Some(PleConfig {
            layer,
            ngram,
            per_gram,
            kernel: nonzero("ple.conv_kernel")?,
            eos,
            image: if image == 0 { eos } else { image },
            d: nonzero("embedding_length_per_layer_input")?,
            multipliers,
            offsets,
            vocab,
        })
    } else {
        None
    };
    Ok(HyperConfig { streams, low_rank, indexer_heads, indexer_d, indexer_top_k, compress, ple })
}

/// The key `model::assistant` adds to its view of a Gemma 4 assistant's file (no file holds it): the blocks store no K
/// and V and read another model's.
pub(crate) const ASSISTANT_KEY: &str = "tenslib.gemma4_assistant";

/// What [`gemma4`] reads.
pub(super) struct Gemma4Layout {
    pub(super) layers: Vec<LayerShape>,
    pub(super) n_layer_kv: usize,
    pub(super) n_embd_per_layer: usize,
    pub(super) n_swa: usize,
    pub(super) swa_layers: Vec<bool>,
    pub(super) rope_freq_base_swa: f32,
}

/// The gemma4 keys beyond the common ones: the window and which blocks use it, the two head sizes,
/// the shared K and V, and the per-layer embedding width; then every block's sizes. `d` and `n_rot`
/// are those of a block that attends to everything (key_length and rope.dimension_count, with their
/// defaults); `heads`, `kv_heads` and `widths` have one value per block.
///
/// # Errors
///
/// [`Error::RuleViolation`] for a missing required key, a pattern that is not an array of one bool per block, or
/// fewer than two blocks that store K and V; [`Error::Malformed`] for sizes no graph can use.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/gemma4.cpp llama_model_gemma4::load_arch_hparams
#[allow(clippy::too_many_arguments)]
pub(super) fn gemma4(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    d: usize,
    n_rot: usize,
    heads: &[usize],
    kv_heads: &[usize],
    widths: &[usize],
) -> Result<Gemma4Layout> {
    let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let get = |name: &str| metadata.get(&format!("gemma4.{name}"));
    let uint = |name: &str| get(name).and_then(TypedValue::as_u64).map(|v| v as usize);
    // The pattern must be an array, one bool per block, and the window, the window blocks' head sizes and the
    // per-layer embedding width are required: llama.cpp's loader reads them all as required keys.
    let required = |name: &str| uint(name).ok_or_else(|| rule(format!("gemma4.{name} is required but missing")));
    let n_swa = required("attention.sliding_window")?;
    let d_swa = required("attention.key_length_swa")?;
    let d_v_swa = required("attention.value_length_swa")?;
    let n_embd_per_layer = required("embedding_length_per_layer_input")?;
    // Each value head size must equal its key head size. The first pair is checked with the other
    // architectures' in `from_gguf_with_vocab`.
    if d_v_swa != d_swa {
        return Err(rule(format!("key_length_swa {d_swa} and value_length_swa {d_v_swa} differ")));
    }
    let swa_layers = match get("attention.sliding_window_pattern") {
        Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() == heads.len() => flags[..n_layer].to_vec(),
        _ => {
            return Err(rule(format!(
                "gemma4.attention.sliding_window_pattern is not an array of {} booleans",
                heads.len()
            )));
        }
    };
    // The window blocks rotate rope.dimension_count_swa values, by default as many as the other blocks.
    // UPSTREAM llama.cpp f6d944f6d5d3 src/llama-model.cpp llama_model_base::load_hparams
    let n_rot_swa = uint("rope.dimension_count_swa").unwrap_or(n_rot);
    for (what, rot, size) in [("rope.dimension_count", n_rot, d), ("rope.dimension_count_swa", n_rot_swa, d_swa)] {
        if size == 0 || rot > size || rot % 2 != 0 {
            return Err(malformed(format!(
                "gemma4.{what} is {rot} for heads of {size}; it must be even and no more than the head size"
            )));
        }
    }
    // The last attention.shared_kv_layers blocks store no K and V and read those of an earlier block, so at least
    // two blocks must still store theirs (the last window block and the last full block that do); llama.cpp
    // asserts it.
    let shared = uint("attention.shared_kv_layers").unwrap_or(0);
    // A Gemma 4 assistant (whose shared_kv_layers equals block_count) stores no K and V at all: its blocks read
    // its target's, which `model::assistant` checks when it pairs the two. Only that view of an assistant's file
    // (`ASSISTANT_KEY`) is read this way; a gemma4 file with no blocks of its own is refused as before.
    let assistant = metadata.get(ASSISTANT_KEY).and_then(TypedValue::as_bool) == Some(true);
    let n_layer_kv = if assistant && shared == n_layer {
        0
    } else {
        n_layer.checked_sub(shared).filter(|&n| n >= 2).ok_or_else(|| {
            rule(format!("block_count {n_layer} less attention.shared_kv_layers {shared} leaves fewer than 2"))
        })?
    };

    let mut layers = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let (n_head, n_head_kv, n_ff) = (heads[il], kv_heads[il], widths[il]);
        // Every query head reads one K/V head, so the counts must divide.
        if n_head == 0 || n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) || n_ff == 0 {
            return Err(malformed(format!(
                "block {il} has {n_head} query heads, {n_head_kv} key/value heads and a feed-forward of {n_ff}"
            )));
        }
        // A window block (pattern entry true) has heads of key_length_swa, the others of key_length.
        let (d, n_rot) = if swa_layers[il] { (d_swa, n_rot_swa) } else { (d, n_rot) };
        layers.push(LayerShape { n_head, n_head_kv, d, n_rot, n_ff });
    }
    // DECISION: a file in which a shared-KV block cannot use the K and V it reads is refused: the block it reads has
    // another head size, or K/V heads that do not divide its query heads. llama.cpp's loader does not check this;
    // running such a file would read K and V of the wrong shape, so refusing it with a message is the better of the
    // two.
    for il in (n_layer_kv..n_layer).filter(|_| n_layer_kv > 0) {
        let source = if swa_layers[il] { n_layer_kv - 2 } else { n_layer_kv - 1 };
        let (mine, theirs) = (layers[il], layers[source]);
        if mine.d != theirs.d || !mine.n_head.is_multiple_of(theirs.n_head_kv) {
            return Err(malformed(format!(
                "block {il} shares the K and V of block {source}, whose heads of {} values ({} of them) do not fit \
                 its {} query heads of {}",
                theirs.d, theirs.n_head_kv, mine.n_head, mine.d
            )));
        }
    }
    Ok(Gemma4Layout {
        layers,
        n_layer_kv,
        n_embd_per_layer,
        n_swa,
        swa_layers,
        rope_freq_base_swa: get("rope.freq_base_swa").and_then(TypedValue::as_f64).map_or(10000.0, |v| v as f32),
    })
}

/// What [`deepseek2`] reads.
pub(super) struct Deepseek2 {
    pub(super) mla: MlaConfig,
    pub(super) n_ff_exp: usize,
    pub(super) n_expert_shared: usize,
    pub(super) n_dense_lead: usize,
    pub(super) gating: MoeGating,
    pub(super) weights_norm: bool,
    pub(super) weights_scale: f32,
    pub(super) n_groups: usize,
    pub(super) n_group_used: usize,
    pub(super) rope_yarn_log_mul: f32,
}

/// deepseek2's own hyperparameters. key_length_mla and value_length_mla are both set (a file whose attention is
/// stored absorbed, an MLA file) or neither is; each head keeps at least one unrotated value (d_k - d_rope >= 1);
/// q_lora_rank is required unless the model is a lite variant; expert_shared_count and expert_feed_forward_length
/// are required. Two things tenslib does not run are refused: the attention temperature tuning and
/// multi-token-prediction blocks.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek2.cpp llama_model_deepseek2::load_arch_hparams
pub(super) fn deepseek2(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    n_vocab: usize,
    n_embd: usize,
    n_head: usize,
) -> Result<Deepseek2> {
    let key = |name: &str| format!("deepseek2.{name}");
    let get = |name: &str| metadata.get(&key(name));
    let uint = |name: &str| get(name).and_then(TypedValue::as_u64).map(|v| v as usize);
    let float = |name: &str| get(name).and_then(TypedValue::as_f64).map(|v| v as f32);
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let unsupported = |detail: String| Error::Unsupported { path: path.to_path_buf(), detail };
    let required = |name: &str| uint(name).ok_or_else(|| rule(format!("{} is required but missing", key(name))));

    let d_rope = uint("rope.dimension_count").unwrap_or(64);
    let key_length = uint("attention.key_length").unwrap_or(n_embd / n_head.max(1));
    let value_length = uint("attention.value_length").unwrap_or(key_length);
    let (k_mla, v_mla) =
        (uint("attention.key_length_mla").unwrap_or(0), uint("attention.value_length_mla").unwrap_or(0));
    if (k_mla == 0) != (v_mla == 0) {
        return Err(rule(format!("key_length_mla {k_mla} and value_length_mla {v_mla}: both or neither")));
    }
    let absorbed = k_mla != 0;
    let (d_k, d_v) = if absorbed { (k_mla, v_mla) } else { (key_length, value_length) };
    if d_k <= d_rope {
        return Err(rule(format!("the head size {d_k} leaves no unrotated part beside rope.dimension_count {d_rope}")));
    }
    let kv_lora_rank = required("attention.kv_lora_rank")?;
    // A lite variant (27 or 26 blocks, or 48 with 128256 tokens) has a plain attn_q and no query compression;
    // llama.cpp does not read q_lora_rank for it.
    let lite = matches!(n_layer, 26 | 27) || (n_layer == 48 && n_vocab == 128256);
    let q_lora_rank = if lite { 0 } else { required("attention.q_lora_rank")? };
    if absorbed && (value_length != kv_lora_rank || key_length != kv_lora_rank + d_rope) {
        return Err(rule(format!(
            "an MLA file caches rows of kv_lora_rank + d_rope = {} values, but key_length is {key_length} and \
             value_length {value_length}",
            kv_lora_rank + d_rope
        )));
    }
    let n_ff_exp = required("expert_feed_forward_length")?;
    let n_expert_shared = required("expert_shared_count")?;
    // 1 is softmax and 2 sigmoid. Absent (0) means softmax, except sigmoid for 47 or 48 blocks with 154880 tokens
    // (GLM 4.7 Lite): llama.cpp's default for files written before the key existed.
    let gating = match uint("expert_gating_func").unwrap_or(0) {
        0 if matches!(n_layer, 47 | 48) && n_vocab == 154880 => MoeGating::Sigmoid,
        0 | 1 => MoeGating::Softmax,
        2 => MoeGating::Sigmoid,
        other => {
            return Err(unsupported(format!(
                "{} is {other}; only 1 (softmax) and 2 (sigmoid) are supported",
                key("expert_gating_func")
            )));
        }
    };
    let weights_norm = get("expert_weights_norm").and_then(TypedValue::as_bool).unwrap_or(false);
    let weights_scale = float("expert_weights_scale").unwrap_or(0.0);
    // A scale of 0 (absent) means none, as 1 does.
    let weights_scale = if weights_scale == 0.0 { 1.0 } else { weights_scale };
    let (n_groups, n_group_used) =
        (uint("expert_group_count").unwrap_or(0), uint("expert_group_used_count").unwrap_or(0));
    if let Some(t) = float("attention.temperature_scale").filter(|&t| t != 0.0) {
        return Err(unsupported(format!(
            "{} is {t}: the attention temperature tuning is not supported",
            key("attention.temperature_scale")
        )));
    }
    if let Some(nextn) = uint("nextn_predict_layers").filter(|&v| v > 0) {
        return Err(unsupported(format!(
            "{} is {nextn}: multi-token-prediction blocks are not supported for this architecture",
            key("nextn_predict_layers")
        )));
    }
    Ok(Deepseek2 {
        mla: MlaConfig { d_nope: d_k - d_rope, d_rope, d_k, d_v, q_lora_rank, kv_lora_rank, absorbed },
        n_ff_exp,
        n_expert_shared,
        n_dense_lead: uint("leading_dense_block_count").unwrap_or(0),
        gating,
        weights_norm,
        weights_scale,
        n_groups,
        n_group_used,
        // The converter stores the multiplier times 0.1, and llama.cpp's loader divides it back.
        rope_yarn_log_mul: float("rope.scaling.yarn_log_multiplier").unwrap_or(0.0) / 0.1,
    })
}

/// bailingmoe3's own hyperparameters: the KDA blocks' sizes, the latent attention's, the experts', and which
/// blocks are which.
pub(super) struct BailingMoe3 {
    pub(super) mla: MlaConfig,
    /// The KDA blocks' sizes as qwen35's linear attention has them: as many key heads as value heads, both
    /// `kda.head_dim` wide, so that the convolution runs over [Q, K, V] side by side (`SsmConfig::conv_width`).
    pub(super) ssm: SsmConfig,
    /// Whether each language block is a KDA block.
    pub(super) recurrent: Vec<bool>,
    pub(super) gate_lower_bound: f32,
    pub(super) n_ff_exp: usize,
    pub(super) n_ff_shexp: usize,
    pub(super) n_dense_lead: usize,
    pub(super) gating: MoeGating,
    pub(super) weights_norm: bool,
    pub(super) weights_scale: f32,
    pub(super) n_groups: usize,
    pub(super) n_group_used: usize,
}

/// bailingmoe3's hyperparameters. A block is a KDA block when its attention.head_count_kv entry is 0, and an MLA
/// block otherwise; kda.safe_gate must be true and kda.gate_lower_bound below 0.
/// `kv_heads` is every block's `attention.head_count_kv` (the file's `n_layer_all` entries); `n_layer` counts the
/// language blocks.
///
/// # Errors
///
/// [`Error::RuleViolation`] for a missing required key or a value out of its range; [`Error::Unsupported`] for
/// an expert gating function other than softmax (1) and sigmoid (2).
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/bailingmoe3.cpp llama_model_bailingmoe3::load_arch_hparams
pub(super) fn bailingmoe3(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    n_head: usize,
    kv_heads: &[usize],
) -> Result<BailingMoe3> {
    let key = |name: &str| format!("bailingmoe3.{name}");
    let get = |name: &str| metadata.get(&key(name));
    let uint = |name: &str| get(name).and_then(TypedValue::as_u64).map(|v| v as usize);
    let float = |name: &str| get(name).and_then(TypedValue::as_f64).map(|v| v as f32);
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let required = |name: &str| uint(name).ok_or_else(|| rule(format!("{} is required but missing", key(name))));

    // The KDA blocks: kda.head_dim and ssm.conv_kernel are required, kda.gate_lower_bound must be below 0, and
    // kda.safe_gate (true when absent) must be true.
    let d_kda = required("kda.head_dim")?;
    let gate_lower_bound = float("kda.gate_lower_bound")
        .ok_or_else(|| rule(format!("{} is required but missing", key("kda.gate_lower_bound"))))?;
    if gate_lower_bound.is_nan() || gate_lower_bound >= 0.0 {
        return Err(rule(format!("{} is {gate_lower_bound}; it must be below 0", key("kda.gate_lower_bound"))));
    }
    if get("kda.safe_gate").and_then(TypedValue::as_bool) == Some(false) {
        return Err(rule(format!("{} is false; only the safe gate is described", key("kda.safe_gate"))));
    }
    let d_conv = required("ssm.conv_kernel")?;
    if d_conv < 2 {
        return Err(rule(format!("{} is {d_conv}; a convolution needs at least 2 taps", key("ssm.conv_kernel"))));
    }
    let recurrent: Vec<bool> = kv_heads[..n_layer].iter().map(|&h| h == 0).collect();

    // The latent attention: the key head (key_length_mla) is the unrotated part and the rotated part
    // (rope.dimension_count) together, and a q_lora_rank of 0 means a plain attn_q. The converter writes only the
    // keys of an MLA file.
    let (d_k, d_v) = (required("attention.key_length_mla")?, required("attention.value_length_mla")?);
    let (kv_lora_rank, d_rope) = (required("attention.kv_lora_rank")?, required("rope.dimension_count")?);
    if d_k <= d_rope || d_rope % 2 != 0 {
        return Err(rule(format!("key_length_mla {d_k} and rope.dimension_count {d_rope}")));
    }
    let q_lora_rank = uint("attention.q_lora_rank").unwrap_or(0);

    // The experts: as deepseek2's, with the keys llama.cpp reads as required.
    let n_ff_exp = required("expert_feed_forward_length")?;
    let n_expert_shared = required("expert_shared_count")?;
    let n_ff_shexp = uint("expert_shared_feed_forward_length").unwrap_or(n_ff_exp * n_expert_shared.max(1));
    let gating = match required("expert_gating_func")? {
        1 => MoeGating::Softmax,
        2 => MoeGating::Sigmoid,
        other => {
            return Err(Error::Unsupported {
                path: path.to_path_buf(),
                detail: format!(
                    "{} is {other}; only 1 (softmax) and 2 (sigmoid) are supported",
                    key("expert_gating_func")
                ),
            });
        }
    };
    // DECISION: the SwiGLU clamps (swiglu_clamp_exp, swiglu_clamp_shexp) are not run here. A clamp of 0 is none; a
    // file that sets one is refused, because running it without the clamp would give other numbers than llama.cpp,
    // which reads them, without saying so.
    for name in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
        let set = match get(name) {
            Some(TypedValue::Array(ArrayValue::F32(values))) => values.iter().any(|&v| v != 0.0),
            Some(value) => value.as_f64().is_some_and(|v| v != 0.0),
            None => false,
        };
        if set {
            return Err(Error::Unsupported {
                path: path.to_path_buf(),
                detail: format!("{} is set: the SwiGLU clamps are not supported", key(name)),
            });
        }
    }
    let weights_scale = float("expert_weights_scale").unwrap_or(0.0);
    Ok(BailingMoe3 {
        // The MLA blocks run as deepseek2's absorbed attention (the form of its MLA files).
        mla: MlaConfig { d_nope: d_k - d_rope, d_rope, d_k, d_v, q_lora_rank, kv_lora_rank, absorbed: true },
        ssm: SsmConfig { d_conv, d_inner: n_head * d_kda, d_state: d_kda, n_v_heads: n_head, n_k_heads: n_head },
        recurrent,
        gate_lower_bound,
        n_ff_exp,
        n_ff_shexp,
        n_dense_lead: required("leading_dense_block_count")?,
        gating,
        weights_norm: get("expert_weights_norm").and_then(TypedValue::as_bool).unwrap_or(false),
        // The routing weights are multiplied by expert_weights_scale unless it is 0 or 1: 1 then, as
        // `ModelConfig::moe_weights_scale` keeps it.
        weights_scale: if weights_scale == 0.0 { 1.0 } else { weights_scale },
        n_groups: uint("expert_group_count").unwrap_or(0),
        n_group_used: uint("expert_group_used_count").unwrap_or(0),
    })
}

/// inkling2_loop's own keys: the sliding window and its pattern, the head size of the window layers, and
/// [`InklingConfig`]. `heads` and `kv_heads` are the per-layer head counts.
///
/// A file is refused unless: the sliding-window pattern has one entry per block; relative_length, relative_extent,
/// sliding_window, attn_res.block_size and log_scale_floor are not 0; shortconv.l_cache is 2 to 64; vocab_size_unpadded
/// is above 0 and at most vocab_size, and the tokenizer has exactly that many tokens; the norm epsilon, qk_clip,
/// relative_clip, situ_beta and situ_linear_beta are finite and above 0, and log_scale_alpha finite and not
/// negative; in every layer the KV heads divide the query heads and key_length equals value_length. The loop core
/// starts after block 0 and ends no later than the last block, both ends multiples of attn_res.block_size; it runs at
/// least twice (once when loop.varying); loop.gate_rank is not 0; there are no nextn layers; and the cache slots,
/// block_count + (loop.count - 1) * (loop.end - loop.start), are at most 512.
///
/// # Errors
///
/// [`Error::RuleViolation`] for a key that breaks those checks or is missing.
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2.cpp llama_model_inkling2::load_arch_hparams
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/inkling2-loop.cpp llama_model_inkling2_loop::load_arch_hparams
#[allow(clippy::too_many_arguments)]
pub(super) fn inkling2(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    n_nextn: usize,
    n_vocab: usize,
    eps: f32,
    heads: &[usize],
    kv_heads: &[usize],
) -> Result<(usize, Vec<bool>, usize, InklingConfig)> {
    let key = |name: &str| format!("inkling2_loop.{name}");
    let get = |name: &str| metadata.get(&key(name));
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let uint = |name: &str| -> Result<usize> {
        get(name)
            .and_then(TypedValue::as_u64)
            .map(|v| v as usize)
            .ok_or_else(|| rule(format!("{} is required but missing", key(name))))
    };
    let nonzero = |name: &str| -> Result<usize> {
        uint(name).and_then(|v| if v == 0 { Err(rule(format!("{} is 0", key(name)))) } else { Ok(v) })
    };
    let float = |name: &str| -> Result<f32> {
        get(name)
            .and_then(TypedValue::as_f64)
            .map(|v| v as f32)
            .ok_or_else(|| rule(format!("{} is required but missing", key(name))))
    };
    let positive = |name: &str| -> Result<f32> {
        float(name).and_then(|v| {
            if v.is_finite() && v > 0.0 {
                Ok(v)
            } else {
                Err(rule(format!("{} is {v}, not finite and positive", key(name))))
            }
        })
    };
    let swa = match get("attention.sliding_window_pattern") {
        Some(TypedValue::Array(ArrayValue::Bool(flags))) if flags.len() == n_layer => flags.clone(),
        _ => {
            return Err(rule(format!(
                "{} is not an array of {n_layer} booleans",
                key("attention.sliding_window_pattern")
            )));
        }
    };
    let n_rel = nonzero("attention.relative_length")?;
    let rel_extent = nonzero("attention.relative_extent")?;
    let n_swa = nonzero("attention.sliding_window")?;
    let block = nonzero("attn_res.block_size")?;
    let log_floor = nonzero("attention.log_scale_floor")?;
    let n_conv = uint("shortconv.l_cache")?;
    if !(2..=64).contains(&n_conv) {
        return Err(rule(format!("{} is {n_conv}, not 2 to 64", key("shortconv.l_cache"))));
    }
    let padded = uint("vocab_size")?;
    let unpadded = uint("vocab_size_unpadded")?;
    if unpadded == 0 || unpadded > padded || n_vocab != unpadded {
        return Err(rule(format!(
            "vocab_size {padded}, vocab_size_unpadded {unpadded} and {n_vocab} tokens: the tokens must be exactly \
             vocab_size_unpadded, at most vocab_size"
        )));
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(rule(format!("{} is {eps}, not finite and positive", key("attention.layer_norm_rms_epsilon"))));
    }
    let qk_clip = positive("attention.qk_clip")?;
    let rel_clip = positive("attention.relative_clip")?;
    let situ_beta = positive("activation.situ_beta")?;
    let situ_lb = positive("activation.situ_linear_beta")?;
    let log_alpha = float("attention.log_scale_alpha")?;
    if !(log_alpha.is_finite() && log_alpha >= 0.0) {
        return Err(rule(format!("{} is {log_alpha}, not finite and >= 0", key("attention.log_scale_alpha"))));
    }
    // key_length is required and key_length_swa defaults to it; each must equal its value_length.
    let d = uint("attention.key_length")?;
    let d_swa = get("attention.key_length_swa").and_then(TypedValue::as_u64).map_or(d, |v| v as usize);
    for (k, v) in [("key_length", "value_length"), ("key_length_swa", "value_length_swa")] {
        let (kl, vl) = (get(&format!("attention.{k}")), get(&format!("attention.{v}")));
        if let (Some(kl), Some(vl)) = (kl.and_then(TypedValue::as_u64), vl.and_then(TypedValue::as_u64))
            && kl != vl
        {
            return Err(rule(format!("attention.{k} {kl} and attention.{v} {vl} differ")));
        }
    }
    for (il, (&h, &kv)) in heads.iter().zip(kv_heads).enumerate() {
        if h == 0 || kv == 0 || !h.is_multiple_of(kv) {
            return Err(rule(format!("layer {il} has {h} query heads and {kv} KV heads")));
        }
    }
    // DECISION: llama.cpp reads the head counts per layer; the graph (and this crate) use one count for every layer,
    // so a file whose counts differ between layers is refused rather than run with the wrong ones.
    if heads.iter().any(|&h| h != heads[0]) || kv_heads.iter().any(|&h| h != kv_heads[0]) {
        return Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: "inkling2_loop with head counts that differ between layers is not supported".into(),
        });
    }
    let varying = get("loop.varying").and_then(TypedValue::as_bool).unwrap_or(false);
    let (start, end, count) = (uint("loop.start")?, uint("loop.end")?, uint("loop.count")?);
    let gate_rank = uint("loop.gate_rank")?;
    let slots = n_layer + count.saturating_sub(1) * end.saturating_sub(start);
    if !(0 < start && start < end && end <= n_layer)
        || !start.is_multiple_of(block)
        || !end.is_multiple_of(block)
        || count < if varying { 1 } else { 2 }
        || gate_rank == 0
        || n_nextn > 0
        || slots > 512
    {
        return Err(rule(format!(
            "loop.start {start}, loop.end {end}, loop.count {count} (varying {varying}), gate_rank {gate_rank} with \
             {n_layer} layers, block size {block} and {n_nextn} nextn layers"
        )));
    }
    let config = InklingConfig {
        n_vocab_padded: padded,
        qk_clip,
        rel_clip,
        n_rel,
        rel_extent,
        log_floor: log_floor as f32,
        log_alpha,
        n_conv,
        block,
        situ_beta,
        situ_lb,
        loop_start: start,
        loop_end: end,
        loop_count: count,
        gate_rank,
        n_layer,
    };
    Ok((n_swa, swa, d_swa, config))
}

/// deepseek4's and deepseek41's own keys and what the loader refuses.
///
/// deepseek4 is refused unless hyper_connection.count is 4, every compress ratio is 0, 4 or 128 and there is one per
/// block, expert_gating_func is 4 (the square root of softplus), head_count is a multiple of output_group_count,
/// key_length equals value_length and attention.head_count_kv is 1. With a block of ratio 4,
/// attention.indexer.key_length must be a multiple of 64; and a model whose key_length equals indexer.key_length is
/// refused, because such a model divides by zero.
///
/// deepseek41 is refused unless every compress ratio is 0, 1 or 2; every compressed block has a kv source and an
/// index source at or before it, both of its own ratio, and the index source is not older than the kv source; no
/// source has ratio 0; indexer.top_k is not 0; a candidate source is its own index source, and later index sources
/// share its ratio; the Engram blocks increase and lie within the trunk, and the Engram arrays agree (ngram
/// multipliers and (ngram - 1) * heads offsets and sizes per block, ngram at least 2, each size at least 2 and each
/// offset plus size within int32, the pad token inside the token map). The arrays of every Engram block together hold
/// at most 8 multipliers and 64 sizes: a file with more is refused.
// UPSTREAM llama.cpp a9d9b7e28652 src/models/deepseek41.cpp llama_model_deepseek41::load_arch_hparams: the Engram checks
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_hparams
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek4.cpp llama_model_deepseek4::load_arch_tensors: ratios 0, 4, 128
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/deepseek41.cpp llama_model_deepseek41::load_arch_hparams
#[allow(clippy::too_many_arguments)]
pub(super) fn deepseek4(
    metadata: &Metadata,
    path: &Path,
    arch: Architecture,
    n_layer_all: usize,
    n_layer: usize,
    n_nextn: usize,
    n_head: usize,
    n_head_kv: usize,
    d: usize,
    d_v: usize,
) -> Result<Deepseek4Config> {
    let v41 = arch == Architecture::Deepseek41;
    let name = arch.name();
    let key = |k: &str| format!("{name}.{k}");
    let get = |k: &str| metadata.get(&key(k));
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let uint = |k: &str| get(k).and_then(TypedValue::as_u64).map(|v| v as usize);
    let float = |k: &str| get(k).and_then(TypedValue::as_f64).map(|v| v as f32);
    let missing = |k: &str| Error::Malformed {
        path: path.to_path_buf(),
        format: "gguf",
        detail: format!("{} is required but missing", key(k)),
    };
    let required = |k: &str| uint(k).ok_or_else(|| missing(k));
    let required_f = |k: &str| float(k).ok_or_else(|| missing(k));
    let ints = |k: &str| -> Result<Option<Vec<u64>>> {
        match get(k) {
            None => Ok(None),
            Some(TypedValue::Array(values)) => {
                values.to_u64_vec().map(Some).ok_or_else(|| rule(format!("{} is not an array of integers", key(k))))
            }
            Some(_) => Err(rule(format!("{} is not an array", key(k)))),
        }
    };
    let hc = required("hyper_connection.count")?;
    if hc != 4 {
        return Err(rule(format!("{} is {hc}, not 4", key("hyper_connection.count"))));
    }
    if !v41 {
        let gating = required("expert_gating_func")?;
        if gating != 4 {
            return Err(rule(format!("{} is {gating}, not 4 (sqrt of softplus)", key("expert_gating_func"))));
        }
    }
    let compress: Vec<usize> = match ints("attention.compress_ratios")? {
        Some(v) if v.len() >= n_layer_all => v.into_iter().map(|x| x as usize).collect(),
        Some(_) => {
            return Err(rule(format!(
                "{} is not an array of {n_layer_all} integers",
                key("attention.compress_ratios")
            )));
        }
        None => return Err(missing("attention.compress_ratios")),
    };
    let allowed: &[usize] = if v41 { &[0, 1, 2] } else { &[0, 4, 128] };
    if let Some(r) = compress.iter().find(|r| !allowed.contains(*r)) {
        return Err(rule(format!("{} holds {r}, not one of {allowed:?}", key("attention.compress_ratios"))));
    }
    let n_out_groups = required("attention.output_group_count")?;
    if n_out_groups == 0 || !n_head.is_multiple_of(n_out_groups) {
        return Err(rule(format!("{n_head} heads are not a multiple of {n_out_groups} output groups")));
    }
    if d != d_v {
        return Err(rule(format!("key_length {d} and value_length {d_v} differ")));
    }
    if n_head_kv != 1 {
        return Err(rule(format!("{} is {n_head_kv}, not 1", key("attention.head_count_kv"))));
    }
    let idx_d = required("attention.indexer.key_length")?;
    if !v41 && compress[..n_layer].contains(&4) && (idx_d == 0 || !idx_d.is_multiple_of(64)) {
        return Err(rule(format!("{} is {idx_d}, not a multiple of 64", key("attention.indexer.key_length"))));
    }
    if !v41 && idx_d == d {
        return Err(rule(format!(
            "key_length and {} are both {d}, which leaves the indexer no width",
            key("attention.indexer.key_length")
        )));
    }
    let idx_top_k = required("attention.indexer.top_k")?;
    if v41 && idx_top_k == 0 {
        return Err(rule(format!("{} is 0", key("attention.indexer.top_k"))));
    }
    // Each clamp key is one f32 for every block or an array with one per block.
    let per_block = |k: &str, default: Option<Vec<f32>>| -> Result<Vec<f32>> {
        match get(k) {
            Some(TypedValue::Array(ArrayValue::F32(values))) if values.len() >= n_layer_all => Ok(values.clone()),
            Some(TypedValue::Array(_)) => Err(rule(format!("{} is not an array of {n_layer_all} floats", key(k)))),
            Some(value) => value
                .as_f64()
                .map(|v| vec![v as f32; n_layer_all])
                .ok_or_else(|| rule(format!("{} is not a number", key(k)))),
            None => default.ok_or_else(|| missing(k)),
        }
    };
    let clamp_exp = per_block("swiglu_clamp_exp", None)?;
    let clamp_shexp = per_block("swiglu_clamp_shexp", Some(clamp_exp.clone()))?;
    let compress = compress[..n_layer].to_vec();
    let v41 = if v41 { Some(Box::new(deepseek41(metadata, &key, &rule, &compress, n_layer)?)) } else { None };
    Ok(Deepseek4Config {
        n_nextn,
        q_lora: required("attention.q_lora_rank")?,
        n_swa: required("attention.sliding_window")?,
        n_out_groups,
        o_lora: required("attention.output_lora_rank")?,
        compress,
        compress_base: required_f("attention.compress_rope_freq_base")?,
        idx_heads: required("attention.indexer.head_count")?,
        idx_d,
        idx_top_k,
        hc,
        sinkhorn_iters: sinkhorn_iterations(required("hyper_connection.sinkhorn_iterations")?, &rule)?,
        hc_eps: required_f("hyper_connection.epsilon")?,
        // deepseek41 has no hash routing.
        n_hash: if v41.is_some() { 0 } else { required("hash_layer_count")? },
        n_expert_shared: required("expert_shared_count")?,
        clamp_exp: clamp_exp[..n_layer].to_vec(),
        clamp_shexp: clamp_shexp[..n_layer].to_vec(),
        v41,
    })
}

/// deepseek41's sources, candidate blocks and Engram, with the checks `deepseek4` lists.
fn deepseek41(
    metadata: &Metadata,
    key: &dyn Fn(&str) -> String,
    rule: &dyn Fn(String) -> Error,
    compress: &[usize],
    n_layer: usize,
) -> Result<Deepseek41Config> {
    let get = |k: &str| metadata.get(&key(k));
    let uint = |k: &str| get(k).and_then(TypedValue::as_u64).map(|v| v as usize);
    let list = |k: &str| -> Result<Vec<u64>> {
        match get(k) {
            None => Ok(Vec::new()),
            Some(TypedValue::Array(values)) => {
                values.to_u64_vec().ok_or_else(|| rule(format!("{} is not an array of integers", key(k))))
            }
            Some(_) => Err(rule(format!("{} is not an array", key(k)))),
        }
    };
    let sources = |k: &str| -> Result<Vec<usize>> {
        let v: Vec<usize> = list(k)?.into_iter().map(|x| x as usize).collect();
        if v.is_empty() && get(k).is_none() {
            return Err(rule(format!("{} is required but missing", key(k))));
        }
        if let Some(&s) = v.iter().find(|&&s| s >= n_layer || compress[s] == 0) {
            return Err(rule(format!("{} names block {s}, which has no compress ratio", key(k))));
        }
        Ok(v)
    };
    let kv_sources = sources("attention.kv_source_layers")?;
    let idx_sources = sources("attention.indexer.source_layers")?;
    let cand_src = match get("attention.indexer.candidate_source_layer").and_then(TypedValue::as_i64) {
        None => None,
        Some(v) if v < 0 => None,
        Some(v) => Some(v as usize),
    };
    let cfg = Deepseek41Config {
        kv_sources,
        idx_sources,
        cand_src,
        cand_top_k: uint("attention.indexer.candidate_top_k_blocks").unwrap_or(0),
        cand_bs: uint("attention.indexer.candidate_block_size").unwrap_or(1),
        engram: None,
    };
    for (il, &ratio) in compress.iter().enumerate().filter(|(_, r)| **r > 0) {
        let (Some(ks), Some(is)) = (cfg.kv_source(il), cfg.idx_source(il)) else {
            return Err(rule(format!("block {il} is compressed but has no kv source or index source at or before it")));
        };
        if compress[ks] != ratio || compress[is] != ratio {
            return Err(rule(format!("block {il} has ratio {ratio}, its sources {ks} and {is} others")));
        }
        if is < ks {
            return Err(rule(format!("block {il}'s index source {is} is older than its kv source {ks}")));
        }
    }
    if let Some(c) = cfg.cand_src {
        if cfg.idx_source(c) != Some(c) {
            return Err(rule(format!("the candidate source {c} is not an index source")));
        }
        if cfg.cand_top_k == 0 || cfg.cand_bs == 0 {
            return Err(rule("a candidate source with 0 blocks kept or blocks of 0 rows".into()));
        }
        if let Some(&s) = cfg.idx_sources.iter().find(|&&s| s > c && compress[s] != compress[c]) {
            return Err(rule(format!("index source {s} has another ratio than the candidate source {c}")));
        }
    }
    let layers: Vec<usize> = list("ple.layers")?.into_iter().map(|x| x as usize).collect();
    if layers.is_empty() {
        return Ok(cfg);
    }
    if layers.windows(2).any(|w| w[0] >= w[1]) || layers.iter().any(|&l| l >= n_layer) {
        return Err(rule(format!("{} {layers:?} is not increasing within the blocks", key("ple.layers"))));
    }
    let (ngram, heads, dim) = (
        uint("ple.ngram_size").unwrap_or(0),
        uint("ple.heads_per_ngram").unwrap_or(0),
        uint("embedding_length_per_layer_input").unwrap_or(0),
    );
    let (mult, offsets, sizes) =
        (list("ple.layer_multipliers")?, list("ple.head_offsets")?, list("ple.head_vocab_sizes")?);
    let cols = ngram.saturating_sub(1) * heads;
    if ngram < 2
        || heads == 0
        || dim == 0
        || mult.len() != ngram * layers.len()
        || offsets.len() != cols * layers.len()
        || sizes.len() != cols * layers.len()
        || sizes.iter().any(|&s| s < 2)
        || mult.len() > MAX_PLE_NGRAM
        || sizes.len() > MAX_PLE_HEADS
        || offsets.iter().zip(&sizes).any(|(o, s)| o + s > i32::MAX as u64)
    {
        return Err(rule(format!(
            "Engram's arrays do not agree: ngram {ngram}, {heads} heads, rows of {dim}, {} multipliers, {} offsets, {} \
             sizes for {} blocks",
            mult.len(),
            offsets.len(),
            sizes.len(),
            layers.len()
        )));
    }
    let map = match get("engram.token_map") {
        Some(TypedValue::Array(ArrayValue::I32(v))) => v.clone(),
        _ => return Err(rule(format!("{} is not an array of int32", key("engram.token_map")))),
    };
    let pad_token = uint("engram.pad_token_id").unwrap_or(0);
    let pad = *map.get(pad_token).ok_or_else(|| rule(format!("the Engram pad token {pad_token} is not in the map")))?;
    Ok(Deepseek41Config {
        engram: Some(EngramConfig { layers, ngram, heads, dim, mult, offsets, sizes, pad: i64::from(pad), map }),
        ..cfg
    })
}

/// glm5-next's own keys, and the KDA sizes as an [`SsmConfig`].
///
/// hyper_connection.count must be 4, rope.dimension_count 0 (no block rotates anything), attention.indexer.kpool
/// above 1 and attention.indexer.top_k a multiple of it; an absent expert_gating_func is sigmoid. The layer-0 value
/// of attention.head_count serves every block, and each block's attention.head_count_kv chooses KDA (0) or latent
/// attention (1).
// UPSTREAM llama.cpp f6d944f6d5d3 src/models/glm5-next.cpp llama_model_glm5_next::load_arch_hparams
pub(super) fn glm5_next(
    metadata: &Metadata,
    path: &Path,
    n_layer_all: usize,
    n_layer: usize,
    n_head: usize,
    n_rot: usize,
    kv_heads: &[usize],
) -> Result<(Glm5Config, SsmConfig)> {
    let key = |k: &str| format!("glm5-next.{k}");
    let get = |k: &str| metadata.get(&key(k));
    let rule = |detail: String| Error::RuleViolation {
        path: path.to_path_buf(),
        rule: &crate::rules::MODEL_HYPERPARAMETERS,
        detail,
    };
    let uint = |k: &str| get(k).and_then(TypedValue::as_u64).map(|v| v as usize);
    let float = |k: &str| get(k).and_then(TypedValue::as_f64).map(|v| v as f32);
    let missing = |k: &str| Error::Malformed {
        path: path.to_path_buf(),
        format: "gguf",
        detail: format!("{} is required but missing", key(k)),
    };
    let required = |k: &str| uint(k).ok_or_else(|| missing(k));
    let hc = required("hyper_connection.count")?;
    if hc != 4 {
        return Err(rule(format!("{} is {hc}, not 4", key("hyper_connection.count"))));
    }
    if n_rot != 0 {
        return Err(rule(format!("{} is {n_rot}, not 0", key("rope.dimension_count"))));
    }
    let (kpool, idx_top_k) = (required("attention.indexer.kpool")?, required("attention.indexer.top_k")?);
    if kpool < 2 || !idx_top_k.is_multiple_of(kpool) {
        return Err(rule(format!("kpool {kpool} is not above 1, or top_k {idx_top_k} is not a multiple of it")));
    }
    // An absent gating function is sigmoid (2), as llama.cpp sets it. The graph here runs sigmoid scores only, so any
    // other is refused.

    if let Some(g) = uint("expert_gating_func").filter(|&g| g != 2) {
        return Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: format!(
                "{} is {g}; glm5-next is supported with sigmoid scores (2) only",
                key("expert_gating_func")
            ),
        });
    }
    if kv_heads[..n_layer].iter().any(|&h| h > 1) {
        return Err(rule(format!("{} holds values other than 0 and 1", key("attention.head_count_kv"))));
    }
    let idx_types = match get("attention.indexer.types") {
        None => vec![true; n_layer],
        Some(TypedValue::Array(ArrayValue::Bool(v))) if v.len() >= n_layer => v[..n_layer].to_vec(),
        Some(_) => {
            return Err(rule(format!("{} is not an array of {n_layer} booleans", key("attention.indexer.types"))));
        }
    };
    // The first latent block has no earlier selection to reuse.
    if let Some(first) = (0..n_layer).find(|&il| kv_heads[il] > 0)
        && !idx_types[first]
    {
        return Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: format!("block {first}, the first latent-attention block, reuses a selection none made before it"),
        });
    }
    let per_block = |k: &str, default: Vec<f32>| -> Result<Vec<f32>> {
        match get(k) {
            None => Ok(default),
            Some(TypedValue::Array(ArrayValue::F32(values))) if values.len() >= n_layer_all => Ok(values.clone()),
            Some(value) => value
                .as_f64()
                .map(|v| vec![v as f32; n_layer_all])
                .ok_or_else(|| rule(format!("{} is not an array of {n_layer_all} floats", key(k)))),
        }
    };
    let clamp_exp = per_block("swiglu_clamp_exp", vec![0.0; n_layer_all])?;
    let clamp_shexp = per_block("swiglu_clamp_shexp", clamp_exp.clone())?;
    let kda_hd = required("kda.head_dim")?;
    let ssm = SsmConfig {
        d_conv: required("ssm.conv_kernel")?,
        d_inner: n_head * kda_hd,
        d_state: kda_hd,
        n_v_heads: n_head,
        n_k_heads: n_head,
    };
    let g = Glm5Config {
        q_lora: required("attention.q_lora_rank")?,
        kv_lora: required("attention.kv_lora_rank")?,
        dk: required("attention.key_length_mla")?,
        dv: required("attention.value_length_mla")?,
        ln_eps: float("attention.layer_norm_epsilon").unwrap_or(0.0),
        kda_lb: float("kda.gate_lower_bound"),
        idx_heads: required("attention.indexer.head_count")?,
        idx_d: required("attention.indexer.key_length")?,
        idx_top_k,
        kpool,
        kpool_tail: get("attention.indexer.kpool_select_tail").and_then(TypedValue::as_bool).unwrap_or(true),
        idx_types,
        hc,
        sinkhorn_iters: sinkhorn_iterations(required("hyper_connection.sinkhorn_iterations")?, &rule)?,
        hc_eps: float("hyper_connection.epsilon").ok_or_else(|| missing("hyper_connection.epsilon"))?,
        clamp_exp: clamp_exp[..n_layer].to_vec(),
        clamp_shexp: clamp_shexp[..n_layer].to_vec(),
    };
    Ok((g, ssm))
}

/// The hyper-connections' Sinkhorn iterations, a count run for every token in every block: DeepSeek-V4's and
/// GLM-5's are 20. A count far beyond that (above 1,024) is refused, since a file could otherwise make each token
/// take as long as it liked.
fn sinkhorn_iterations(count: usize, rule: &dyn Fn(String) -> Error) -> Result<usize> {
    if count > 1024 {
        return Err(rule(format!("hyper_connection.sinkhorn_iterations is {count}, more than 1024")));
    }
    Ok(count)
}

/// nemotron_h_moe's own keys: the Mamba-2 sizes, required, and each block's kind.
///
/// A block is Mamba-2 when its attention.head_count_kv and feed_forward_length are both 0, attention when only its
/// feed_forward_length is 0, and a feed-forward block otherwise. The heads and the inner size must be multiples of
/// the groups, and the inner size of the heads. A file with the latent projections of the experts' input
/// (moe_latent_size above 0) is refused: that form is not run here yet.
// UPSTREAM llama.cpp a9d9b7e28652 src/models/nemotron-h.cpp llama_model_nemotron_h::load_arch_hparams
pub(super) fn nemotron_h(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    kv_heads: &[usize],
    widths: &[usize],
) -> Result<NemotronConfig> {
    let key = |k: &str| format!("nemotron_h_moe.{k}");
    let uint = |k: &str| metadata.get(&key(k)).and_then(TypedValue::as_u64).map(|v| v as usize);
    let required = |k: &str| {
        uint(k).ok_or_else(|| Error::Malformed {
            path: path.to_path_buf(),
            format: "gguf",
            detail: format!("{} is required but missing", key(k)),
        })
    };
    let (d_conv, d_inner, d_state) =
        (required("ssm.conv_kernel")?, required("ssm.inner_size")?, required("ssm.state_size")?);
    let (n_ssm_head, n_group) = (required("ssm.time_step_rank")?, required("ssm.group_count")?);
    if d_conv == 0
        || d_state == 0
        || n_group == 0
        || n_ssm_head == 0
        || !n_ssm_head.is_multiple_of(n_group)
        || !d_inner.is_multiple_of(n_ssm_head)
        || !d_inner.is_multiple_of(n_group)
        || d_inner == 0
    {
        return Err(Error::RuleViolation {
            path: path.to_path_buf(),
            rule: &crate::rules::MODEL_HYPERPARAMETERS,
            detail: format!(
                "ssm sizes: conv_kernel {d_conv}, inner_size {d_inner}, state_size {d_state}, time_step_rank \
                 {n_ssm_head}, group_count {n_group}"
            ),
        });
    }
    if uint("moe_latent_size").is_some_and(|v| v > 0) {
        return Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: format!("{} is above 0: latent expert inputs are not supported yet", key("moe_latent_size")),
        });
    }
    let blocks = (0..n_layer)
        .map(|il| match (kv_heads[il], widths[il]) {
            (0, 0) => NemotronBlock::Mamba,
            (_, 0) => NemotronBlock::Attention,
            _ => NemotronBlock::FeedForward,
        })
        .collect();
    Ok(NemotronConfig { d_conv, d_inner, d_state, n_ssm_head, n_group, blocks })
}

/// nemochonk's own keys: all required but `ssm.decay_min`. What the graph takes as fixed is checked: three streams, a
/// state of 128, heads of 64 values, a convolution of 4 taps, one shared expert, sigmoid gating.
///
/// A block has experts where its expert_feed_forward_length is above 0, a dense feed-forward where its
/// feed_forward_length is, and otherwise none.
// UPSTREAM llama.cpp b3c4781 src/models/nemochonk.cpp llama_model_nemochonk::load_arch_hparams
pub(super) fn nemochonk(
    metadata: &Metadata,
    path: &Path,
    n_layer: usize,
    widths: &[usize],
    experts: &[usize],
) -> Result<NemochonkConfig> {
    let key = |k: &str| format!("nemochonk.{k}");
    let missing = |k: &str| Error::Malformed {
        path: path.to_path_buf(),
        format: "gguf",
        detail: format!("{} is required but missing", key(k)),
    };
    let required =
        |k: &str| metadata.get(&key(k)).and_then(TypedValue::as_u64).map(|v| v as usize).ok_or_else(|| missing(k));
    let (heads, d, inner) = (required("ssm.group_count")?, required("ssm.state_size")?, required("ssm.inner_size")?);
    let (rank, d_conv) = (required("ssm.time_step_rank")?, required("ssm.conv_kernel")?);
    let (streams, latent) = (required("hyper_connection.count")?, required("moe_latent_size")?);
    let (shared, gating) = (required("expert_shared_count")?, required("expert_gating_func")?);
    let (idx_heads, idx_d, idx_top_k) = (
        required("attention.indexer.head_count")?,
        required("attention.indexer.key_length")?,
        required("attention.indexer.top_k")?,
    );
    if !(1..=256).contains(&heads)
        || (d, d_conv, streams, shared, gating) != (128, 4, 3, 1, 2)
        || rank != heads
        || inner != 64 * heads
        || latent == 0
        || idx_heads == 0
        || idx_d == 0
        || idx_top_k == 0
    {
        return Err(Error::Unsupported {
            path: path.to_path_buf(),
            detail: format!(
                "a nemochonk model of a form that is not known: {heads} recurrent heads (rank {rank}, state {d}, inner \
                 size {inner}, {d_conv} taps), {streams} residual streams, experts of width {latent} with {shared} shared \
                 and gating {gating}, an indexer of {idx_heads} heads of {idx_d} choosing {idx_top_k}"
            ),
        });
    }
    let bias_on_logits = match metadata.get(&key("router_bias_space")).and_then(TypedValue::as_str) {
        Some("score") => false,
        Some("logit") => true,
        Some(other) => {
            return Err(Error::Unsupported {
                path: path.to_path_buf(),
                detail: format!("{} is {other:?}: only \"score\" and \"logit\" are known", key("router_bias_space")),
            });
        }
        None => return Err(missing("router_bias_space")),
    };
    let float = |k: &str| metadata.get(&key(k)).and_then(TypedValue::as_f64).map(|v| v as f32);
    let ffn = (0..n_layer)
        .map(|il| match (experts[il], widths[il]) {
            (0, 0) => ChonkFfn::None,
            (0, _) => ChonkFfn::Dense,
            _ => ChonkFfn::Experts,
        })
        .collect();
    Ok(NemochonkConfig {
        streams,
        delta: crate::model::nemochonk::DeltaSizes { heads, d, v: 64, updates: 3 },
        d_conv,
        decay_min: float("ssm.decay_min").unwrap_or(0.0),
        latent,
        bias_on_logits,
        relu_clamp: 16.0,
        idx_heads,
        idx_d,
        idx_top_k,
        ln_eps: float("attention.layer_norm_epsilon").ok_or_else(|| missing("attention.layer_norm_epsilon"))?,
        ffn,
    })
}
