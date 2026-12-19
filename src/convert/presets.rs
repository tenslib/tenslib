//! # llama.cpp's quantisation presets
//!
//! llama.cpp's `llama-quantize` turns a model into one of its presets (Q4_K_M, Q3_K_M, IQ4_XS, ...) by choosing a
//! number format for each tensor: a preset names a default format, and rules by the tensor's kind, its place among
//! the blocks, the model's attention grouping and expert count, and whether an importance matrix is given, change it
//! for some tensors. This module states those rules, so that tensrun's converter can write a preset's file itself
//! (through a recipe, `Recipe`), and so that a preset can be compared with other mixes on equal terms.
//!
//! ```text
//!   tensors (name, dims, stored format) + architecture + model facts + preset
//!        |
//!        v  preset_formats
//!   [(name, format)] in llama-quantize's order (names outside blocks first, then by block number, then by name)
//! ```
//!
//! The presets and their names are llama.cpp's; tensrun's own mixes do not use them.
//!
//! ## Not covered
//!
//! - `--tensor-type` patterns, `--prune-layers`, `--keep-split`, and the presets that choose by measurement
//!   (`--target-bpw`, `--target-size`).
//! - Which models llama.cpp counts as "70B" (one rule depends on it) beyond llama with 80 blocks and grouped
//!   attention, which is what llama-quantize infers itself.

// UPSTREAM llama.cpp a9d9b7e28652 src/llama-quant.cpp: llama_tensor_get_type, llama_tensor_get_type_impl,
// tensor_allows_quantization, tensor_get_category, fallback_type_for, tensor_type_fallback,
// init_quantize_state_counters; tools/quantize/quantize.cpp QUANT_OPTIONS (the names); src/llama-model-loader.cpp
// weight_name_comparer (the order). The functions below follow them branch for branch.

use crate::dtype::DTypeId;
use crate::error::{Error, Result};

/// The llama.cpp commit whose `llama-quantize` these rules state.
pub const LLAMA_CPP_COMMIT: &str = "a9d9b7e28652";

/// The model facts the rules read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFacts {
    /// llama.cpp's layer count (`block_count`, more for the looped architectures).
    pub n_layer: u64,
    /// The number of experts (0 for a model without, or with one).
    pub n_expert: u64,
    /// Block 0's query heads over its key-value heads (0 where it has none).
    pub n_gqa: u64,
    /// The layers that share an earlier layer's KV cache (`attention.shared_kv_layers`; 0 for none).
    pub n_shared_kv: u64,
    /// Whether llama.cpp's loader gives the model its 70B type ([`is_70b`]).
    pub is_70b: bool,
}

/// llama-quantize's options the rules read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PresetOptions {
    /// `--pure`: every quantisable tensor the preset's default format, with no rules.
    pub pure: bool,
    /// `--imatrix` given.
    pub has_imatrix: bool,
    /// `--output-tensor-type`.
    pub output_type: Option<String>,
    /// `--token-embedding-type`.
    pub token_embd_type: Option<String>,
    /// `--leave-output-tensor`.
    pub leave_output: bool,
}

/// llama-quantize's preset names (matched ignoring case): the ftype written as `general.file_type` (by its name) and the
/// default format.
const PRESETS: [(&str, &str, &str); 38] = [
    ("Q1_0", "Q1_0", "Q1_0"),
    ("Q2_0", "Q2_0", "Q2_0"),
    ("Q4_0", "Q4_0", "Q4_0"),
    ("Q4_1", "Q4_1", "Q4_1"),
    ("MXFP4_MOE", "MXFP4_MOE", "MXFP4"),
    ("Q5_0", "Q5_0", "Q5_0"),
    ("Q5_1", "Q5_1", "Q5_1"),
    ("IQ2_XXS", "IQ2_XXS", "IQ2_XXS"),
    ("IQ2_XS", "IQ2_XS", "IQ2_XS"),
    ("IQ2_S", "IQ2_S", "IQ2_XS"),
    ("IQ2_M", "IQ2_M", "IQ2_S"),
    ("IQ1_S", "IQ1_S", "IQ1_S"),
    ("IQ1_M", "IQ1_M", "IQ1_M"),
    ("TQ1_0", "TQ1_0", "TQ1_0"),
    ("TQ2_0", "TQ2_0", "TQ2_0"),
    ("Q2_K", "Q2_K", "Q2_K"),
    ("Q2_K_S", "Q2_K_S", "Q2_K"),
    ("IQ3_XXS", "IQ3_XXS", "IQ3_XXS"),
    ("IQ3_S", "IQ3_S", "IQ3_S"),
    ("IQ3_M", "IQ3_M", "IQ3_S"),
    ("Q3_K", "Q3_K_M", "Q3_K"),
    ("IQ3_XS", "IQ3_XS", "IQ3_S"),
    ("Q3_K_S", "Q3_K_S", "Q3_K"),
    ("Q3_K_M", "Q3_K_M", "Q3_K"),
    ("Q3_K_L", "Q3_K_L", "Q3_K"),
    ("IQ4_NL", "IQ4_NL", "IQ4_NL"),
    ("IQ4_XS", "IQ4_XS", "IQ4_XS"),
    ("Q4_K", "Q4_K_M", "Q4_K"),
    ("Q4_K_S", "Q4_K_S", "Q4_K"),
    ("Q4_K_M", "Q4_K_M", "Q4_K"),
    ("Q5_K", "Q5_K_M", "Q5_K"),
    ("Q5_K_S", "Q5_K_S", "Q5_K"),
    ("Q5_K_M", "Q5_K_M", "Q5_K"),
    ("Q6_K", "Q6_K", "Q6_K"),
    ("Q8_0", "Q8_0", "Q8_0"),
    ("F16", "F16", "F16"),
    ("BF16", "BF16", "BF16"),
    ("F32", "ALL_F32", "F32"),
];

const NOT_QUANTIZED: [&str; 3] = ["F32", "F16", "BF16"];

/// Parts of a name that keep a tensor at its stored format.
const NAME_EXCLUDES: [&str; 23] = [
    "_norm.weight",
    "ffn_gate_inp.weight",
    "ffn_gate_tid2eid.weight",
    "engram_gate.weight",
    "altup",
    "laurel",
    "per_layer_model_proj",
    "ssm_conv1d",
    "shortconv.conv.weight",
    "conv2d_spatial.weight",
    "conv_dw",
    "indexer.k_proj.weight",
    "indexer.q_proj.weight",
    "attn_rel_b.weight",
    ".position_embd",
    "sam.pos_embd",
    "sam.neck.",
    "sam.net_",
    ".rel_pos",
    ".patch_embd",
    ".patch_merger",
    "a.rvq.codebook",
    "mm.a.code_embd",
];

const TIME_MIX: [&str; 15] =
    ["first", "w0", "w1", "w2", "v0", "v1", "v2", "a0", "a1", "a2", "g1", "g2", "decay_w1", "decay_w2", "lerp_fused"];

/// An architecture's own parts of names kept at their stored format.
fn arch_excludes(arch: &str) -> &'static [&'static str] {
    match arch {
        "hy_v4_flash" => &["engram_kv_b.weight", "engram_hc_scale.weight", "indexer_compressor_ape.weight"],
        "limite" => &["attn_gate.weight", "attn_ve_gate.weight", "mudd_"],
        "inkling2" | "inkling2_loop" => {
            &["_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight", ".loop_"]
        }
        "zaya1" => &["ffn_router_", "cca_conv_grp"],
        "metis16" => &["stream_embd", "attn_pass_lora", "ffn_exp_embd", "hc_"],
        "kimi-k31" => &["indexer.attn_q_b", "indexer.attn_k", "indexer.proj"],
        "glm5-next" => &[
            "hc_",
            "indexer.attn_q_b",
            "indexer.attn_k",
            "indexer.proj",
            "indexer_compressor_gate",
            "indexer_compressor_ape",
            "ssm_f_a.weight",
            "ssm_f_b.weight",
            "ssm_g_a.weight",
            "ssm_g_b.weight",
            "ssm_beta.weight",
            "attn_kv_a_mqa.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
        ],
        "xing4_0" => &["hc_"],
        "raon1" => &["hc_", "ssm_f_a.weight", "ssm_f_b.weight", "ssm_beta.weight", "ssm_rda.weight"],
        _ => &[],
    }
}

/// Name prefixes an architecture keeps at their stored format.
fn arch_prefix_excludes(arch: &str) -> &'static [&'static str] {
    match arch {
        "metis16" => &["depth_mem_", "cont_"],
        "vllm-decision2" => &["decision."],
        _ => &[],
    }
}

/// The number after `blk.` at the start of a name (C's `sscanf("blk.%d.")`: a sign allowed, the final dot not
/// required), or -1.
fn blk_layer(name: &str) -> i64 {
    number_after(name, "blk.").unwrap_or(-1)
}

fn number_after(name: &str, prefix: &str) -> Option<i64> {
    let rest = name.strip_prefix(prefix)?;
    let sign = rest.starts_with(['+', '-']) as usize;
    let digits = rest[sign..].bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    rest[..sign + digits].parse().ok()
}

/// A format's (values a block, bytes a block); a float format's block is one value.
fn block(format: &str) -> Result<(u64, u64)> {
    let dtype = crate::dtype::DTypeId::from_ggml_name(format)
        .ok_or_else(|| Error::Unsupported { path: Default::default(), detail: format!("the format {format}") })?
        .dtype;
    for n in [1usize, 32, 64, 128, 256] {
        if let Some(b) = dtype.bytes_for(n) {
            return Ok((n as u64, b as u64));
        }
    }
    Err(Error::Unsupported { path: Default::default(), detail: format!("the block of {format}") })
}

fn bpw(format: &str) -> Result<f64> {
    let (n, b) = block(format)?;
    Ok(8.0 * b as f64 / n as f64)
}

/// Whether llama-quantize may change a tensor's format: two or more dimensions, a name ending in "weight", and none of
/// the excluded names.
fn allows_quantization(name: &str, ne: &[u64; 4], arch: &str, opt: &PresetOptions) -> bool {
    if !ne[1..].iter().any(|&d| d > 1) {
        return false;
    }
    let mut q = name.ends_with("weight");
    q = q && (!opt.leave_output || name != "output.weight");
    q = q && !NAME_EXCLUDES.iter().chain(arch_excludes(arch)).any(|s| name.contains(s));
    q = q && !TIME_MIX.iter().any(|s| name.contains(&format!("time_mix_{s}.weight")));
    q = q && !arch_prefix_excludes(arch).iter().chain(&["a.conv1d.", "a.gen.wav.quant."]).any(|p| name.starts_with(p));
    q && name != "position_embd.weight" && name != "token_types.weight"
}

/// The format llama-quantize gives a tensor whatever it is asked for, if any: a tensor it never quantises keeps its
/// stored format (`stored`, as a GGUF format name), and the unused `attn_k` and `attn_v` of the layers that share an
/// earlier layer's KV cache are Q4_0 (or its row fallback). `None`: the format asked for stands. `ne` is the tensor's
/// dimensions innermost first. A recipe's or another plan's choices go through this, as llama-quantize's
/// `--tensor-type` choices do ([`plan_formats`] applies the same rules).
///
/// # Errors
///
/// [`Error::Unsupported`] for a fallback that cannot be found (a format unknown here).
pub fn forced_format(name: &str, ne: &[u64; 4], stored: &str, arch: &str, hp: &ModelFacts) -> Result<Option<String>> {
    if !allows_quantization(name, ne, arch, &PresetOptions::default()) {
        return Ok(Some(stored.to_string()));
    }
    let unused_from = (hp.n_shared_kv > 0 && hp.n_shared_kv <= hp.n_layer).then(|| hp.n_layer - hp.n_shared_kv);
    if let (Some(from), Some(l)) = (unused_from, number_after(name, "blk."))
        && l >= from as i64
        && (name == format!("blk.{l}.attn_k.weight") || name == format!("blk.{l}.attn_v.weight"))
    {
        return Ok(Some(fallback(ne, "Q4_0")?));
    }
    Ok(None)
}

/// A tensor's category: the first kind whose name part it contains.
fn category(name: &str) -> &'static str {
    if name == "output.weight" {
        return "OUTPUT";
    }
    if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        return "TOKEN_EMBD";
    }
    const KINDS: [(&str, &[&str]); 11] = [
        ("ATTENTION_QKV", &["attn_qkv.weight", "attn_qkv_gate.weight"]),
        ("ATTENTION_KV_B", &["attn_kv_b.weight"]),
        ("ATTENTION_V", &["attn_v.weight"]),
        ("ATTENTION_K", &["attn_k.weight"]),
        ("ATTENTION_Q", &["attn_q.weight"]),
        ("ATTENTION_OUTPUT", &["attn_output.weight"]),
        ("FFN_UP", &["ffn_up"]),
        ("FFN_GATE", &["ffn_gate"]),
        ("FFN_LATENT", &["ffn_latent"]),
        ("ATTENTION_GATE", &["attn_gate.weight"]),
        ("FFN_DOWN", &["ffn_down"]),
    ];
    KINDS.iter().find(|(_, subs)| subs.iter().any(|s| name.contains(s))).map_or("OTHER", |&(c, _)| c)
}

fn is_attn_v(cat: &str) -> bool {
    matches!(cat, "ATTENTION_V" | "ATTENTION_QKV" | "ATTENTION_KV_B")
}

/// The 32-value format a 256-value one falls back to where a row is not whole blocks.
fn fallback_format_for(t: &str) -> Result<Option<&'static str>> {
    Ok(match t {
        "IQ1_S" | "IQ1_M" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ3_XXS" | "IQ3_S" | "IQ4_XS" => Some("IQ4_NL"),
        "Q2_0" | "Q2_K" | "Q3_K" | "TQ1_0" | "TQ2_0" => Some("Q4_0"),
        "Q4_K" => Some("Q5_0"),
        "Q5_K" => Some("Q5_1"),
        "Q6_K" => Some("Q8_0"),
        _ if block(t)?.0 <= 32 => None,
        _ => {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("no format fallback is defined for {t}"),
            });
        }
    })
}

/// `t` where a row of `ne[0]` values is whole blocks of it; else its fallback, else F16.
fn fallback(ne: &[u64; 4], t: &str) -> Result<String> {
    if ne[0].is_multiple_of(block(t)?.0) {
        return Ok(t.to_string());
    }
    Ok(match fallback_format_for(t)? {
        Some(fb) if ne[0].is_multiple_of(block(fb)?.0) => fb.to_string(),
        _ => "F16".to_string(),
    })
}

fn use_more_bits(i: u64, n: u64) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i as i64 - (n / 8) as i64).rem_euclid(3) == 2
}

/// The counters llama-quantize keeps while it visits the tensors.
struct Counters {
    n_attention_wv: u64,
    i_attention_wv: u64,
    n_ffn: u64,
    i_ffn_down: u64,
    i_ffn_gate: u64,
    i_ffn_up: u64,
    tied: bool,
}

/// The rules: tensor `name` of dims `ne`, starting at the preset's default format `t`, for preset `ft`.
#[allow(clippy::too_many_arguments)]
fn format_rules(
    qs: &mut Counters,
    mut t: String,
    name: &str,
    ne: &[u64; 4],
    stored: &str,
    cat: &str,
    ft: &str,
    arch: &str,
    hp: &ModelFacts,
    opt: &PresetOptions,
) -> Result<String> {
    let n_expert = hp.n_expert.max(1);
    let (gqa, ne8, imx) = (hp.n_gqa, hp.n_expert, opt.has_imatrix);
    let layer_info = |i: u64, n: u64| -> Result<(u64, u64)> {
        if n_expert > 1 {
            let l = number_after(name, "blk.").or_else(|| number_after(name, "dec.blk.")).ok_or_else(|| {
                Error::Unsupported { path: Default::default(), detail: format!("failed to determine layer for {name}") }
            })?;
            if name.starts_with("blk.") && !(0..n as i64).contains(&l) {
                return Err(Error::Unsupported {
                    path: Default::default(),
                    detail: format!("bad layer {l} for {name}"),
                });
            }
            return Ok((l as u64, n));
        }
        Ok((i, n))
    };
    let set = |t: &mut String, v: &str| *t = v.to_string();
    let not_q = NOT_QUANTIZED.contains(&t.as_str());
    if arch == "glm5-next" && ["attn_q_a", "attn_q_b", "nextn.eh_proj"].iter().any(|s| name.contains(s)) && !not_q {
        return Ok("Q8_0".into());
    }
    if arch == "raon1"
        && matches!(ft, "Q6_K" | "Q8_0")
        && ["attn_kv_a_mqa.weight", "attn_k_b.weight", "attn_v_b.weight"].iter().any(|s| name.contains(s))
    {
        return Ok(stored.to_string());
    }
    if arch == "muse-spark" && matches!(cat, "FFN_LATENT" | "ATTENTION_GATE") && !not_q && bpw(&t)? < bpw("Q8_0")? {
        set(&mut t, "Q8_0");
    }
    const IQ_LOW: [&str; 6] = ["IQ2_XXS", "IQ2_XS", "IQ1_S", "IQ2_S", "IQ2_M", "IQ1_M"];
    if cat == "OUTPUT" || (qs.tied && cat == "TOKEN_EMBD") {
        if let Some(o) = &opt.output_type {
            set(&mut t, o);
        } else if ft == "MXFP4_MOE" || arch == "falcon" || !ne[0].is_multiple_of(block(&t)?.0) {
            set(&mut t, "Q8_0");
        } else if matches!(ft, "IQ2_XXS" | "IQ2_XS" | "IQ3_XXS" | "IQ1_S" | "IQ2_S" | "IQ2_M" | "IQ1_M") {
            set(&mut t, "Q5_K");
        } else if t != "Q8_0" {
            set(&mut t, "Q6_K");
        }
    } else if ft == "MXFP4_MOE" {
        set(&mut t, if name.contains("_exps.") || name.contains("_chexps.") { "MXFP4" } else { "Q8_0" });
    } else if cat == "TOKEN_EMBD" {
        if let Some(e) = &opt.token_embd_type {
            set(&mut t, e);
        } else if matches!(ft, "IQ2_XXS" | "IQ2_XS" | "IQ1_S" | "IQ1_M") {
            set(&mut t, "Q2_K");
        } else if matches!(ft, "IQ2_S" | "IQ2_M" | "IQ3_XXS") {
            set(&mut t, "IQ3_S");
        } else if matches!(ft, "TQ1_0" | "TQ2_0" | "Q2_0") {
            set(&mut t, "Q4_K");
        }
    } else if IQ_LOW.contains(&ft) {
        if is_attn_v(cat) {
            if gqa >= 4 || ne8 >= 4 {
                set(&mut t, "Q4_K");
            } else {
                set(&mut t, if matches!(ft, "IQ2_S" | "IQ2_M") { "IQ3_S" } else { "Q2_K" });
            }
            qs.i_attention_wv += 1;
        } else if ne8 == 8 && cat == "ATTENTION_K" {
            set(&mut t, "Q4_K");
        } else if cat == "FFN_DOWN" {
            if qs.i_ffn_down < qs.n_ffn / 8 {
                set(&mut t, if matches!(ft, "IQ2_S" | "IQ2_M") { "IQ3_S" } else { "Q2_K" });
            }
            qs.i_ffn_down += 1;
        } else if cat == "ATTENTION_OUTPUT" {
            if ne8 == 8 {
                set(&mut t, "Q5_K");
            } else if matches!(ft, "IQ1_S" | "IQ1_M") {
                set(&mut t, "IQ2_XXS");
            } else if matches!(ft, "IQ2_S" | "IQ2_M") {
                set(&mut t, "IQ3_S");
            }
        }
    } else if is_attn_v(cat) {
        let (i, n) = (qs.i_attention_wv, qs.n_attention_wv);
        match ft {
            "Q2_K" => set(&mut t, if gqa >= 4 { "Q4_K" } else { "Q3_K" }),
            "Q2_K_S" if gqa >= 4 => set(&mut t, "Q4_K"),
            "IQ3_XXS" => set(
                &mut t,
                if gqa >= 4 {
                    "Q4_K"
                } else if !imx {
                    "IQ3_S"
                } else {
                    "IQ3_XXS"
                },
            ),
            "IQ3_XS" | "IQ3_S" if gqa >= 4 => set(&mut t, "Q4_K"),
            "IQ3_M" => set(&mut t, "Q4_K"),
            "Q3_K_M" => set(&mut t, if i < 2 { "Q5_K" } else { "Q4_K" }),
            "Q3_K_L" => set(&mut t, "Q5_K"),
            "IQ4_NL" | "IQ4_XS" if gqa >= 4 => set(&mut t, "Q5_K"),
            "Q4_K_M" | "Q5_K_M" if use_more_bits(i, n) => set(&mut t, "Q6_K"),
            "Q4_K_S" if i < 4 => set(&mut t, "Q5_K"),
            _ => {}
        }
        if hp.is_70b && matches!(t.as_str(), "Q3_K" | "Q4_K") {
            set(&mut t, "Q5_K");
        }
        if ne8 == 8 {
            set(&mut t, "Q8_0");
        }
        qs.i_attention_wv += 1;
    } else if cat == "ATTENTION_K" {
        if ne8 == 8 {
            set(&mut t, "Q8_0");
        } else if ft == "IQ3_XS" {
            set(&mut t, "IQ3_XXS");
        } else if ft == "IQ3_XXS" {
            set(&mut t, "IQ2_S");
        }
    } else if cat == "ATTENTION_Q" {
        if ft == "IQ3_XS" {
            set(&mut t, "IQ3_XXS");
        } else if ft == "IQ3_XXS" {
            set(&mut t, "IQ2_S");
        }
    } else if cat == "FFN_DOWN" {
        let (i, n) = layer_info(qs.i_ffn_down, qs.n_ffn)?;
        if ft == "Q2_K" {
            set(&mut t, "Q3_K");
        } else if ft == "Q2_K_S" {
            if i < n / 8 {
                set(&mut t, "Q4_K");
            }
        } else if ft == "IQ3_XXS" && !imx {
            set(&mut t, if i < n / 8 { "Q4_K" } else { "Q3_K" });
        } else if ft == "Q3_K_M" {
            set(
                &mut t,
                if i < n / 16 {
                    "Q5_K"
                } else if arch != "falcon" || use_more_bits(i, n) {
                    "Q4_K"
                } else {
                    "Q3_K"
                },
            );
        } else if ft == "IQ3_M" && (i < n / 8 || (ne8 == 8 && use_more_bits(i, n))) {
            set(&mut t, "Q4_K");
        } else if ft == "Q3_K_L" {
            set(&mut t, if arch == "falcon" { "Q4_K" } else { "Q5_K" });
        } else if ft == "Q4_K_M" {
            if arch == "falcon" {
                set(
                    &mut t,
                    if i < n / 16 {
                        "Q6_K"
                    } else if use_more_bits(i, n) {
                        "Q5_K"
                    } else {
                        "Q4_K"
                    },
                );
            } else if use_more_bits(i, n) {
                set(&mut t, "Q6_K");
            }
        } else if i < n / 8 && matches!(ft, "IQ4_NL" | "IQ4_XS") && !imx {
            set(&mut t, "Q5_K");
        } else if ft == "Q5_K_M" && use_more_bits(i, n) {
            set(&mut t, "Q6_K");
        } else if ft == "Q4_K_S" && arch != "falcon" && i < n / 8 {
            set(&mut t, "Q5_K");
        } else if matches!(ft, "Q4_0" | "Q5_0") && imx && i < n / 8 {
            set(&mut t, if ft == "Q4_0" { "Q4_1" } else { "Q5_1" });
        }
        qs.i_ffn_down += 1;
    } else if cat == "ATTENTION_OUTPUT" {
        if arch != "falcon" {
            if ne8 == 8 {
                if matches!(
                    ft,
                    "Q2_K"
                        | "IQ3_XS"
                        | "IQ3_XXS"
                        | "Q3_K_S"
                        | "Q3_K_M"
                        | "IQ4_NL"
                        | "Q4_K_S"
                        | "Q4_K_M"
                        | "IQ3_S"
                        | "IQ3_M"
                        | "IQ4_XS"
                ) {
                    set(&mut t, "Q5_K");
                }
            } else {
                match ft {
                    "Q2_K" => set(&mut t, "Q3_K"),
                    "IQ3_XXS" => set(&mut t, "IQ3_S"),
                    "Q3_K_M" => set(&mut t, "Q4_K"),
                    "Q3_K_L" => set(&mut t, "Q5_K"),
                    "IQ3_M" => set(&mut t, "Q4_K"),
                    _ => {}
                }
            }
        } else if ft == "Q3_K_L" {
            set(&mut t, "Q4_K");
        }
    } else if cat == "ATTENTION_QKV" {
        match ft {
            "Q3_K_M" | "Q3_K_L" | "IQ3_M" => set(&mut t, "Q4_K"),
            "Q4_K_M" => set(&mut t, "Q5_K"),
            "Q5_K_M" => set(&mut t, "Q6_K"),
            _ => {}
        }
    } else if cat == "FFN_GATE" || cat == "FFN_UP" {
        let counter = if cat == "FFN_GATE" { qs.i_ffn_gate } else { qs.i_ffn_up };
        let (i, n) = layer_info(counter, qs.n_ffn)?;
        if ft == "IQ3_XS" && n / 8 <= i && i < 7 * n / 8 {
            set(&mut t, "IQ3_XXS");
        }
        if cat == "FFN_GATE" {
            qs.i_ffn_gate += 1;
        } else {
            qs.i_ffn_up += 1;
        }
    }
    if arch == "raon1" && !NOT_QUANTIZED.contains(&t.as_str()) {
        let k45 = matches!(ft, "Q4_K_S" | "Q4_K_M" | "Q5_K_S" | "Q5_K_M");
        let low = matches!(
            ft,
            "IQ4_XS"
                | "IQ4_NL"
                | "Q3_K_S"
                | "Q3_K_M"
                | "Q3_K_L"
                | "IQ3_XXS"
                | "IQ3_XS"
                | "IQ3_S"
                | "IQ3_M"
                | "Q2_K"
                | "Q2_K_S"
                | "IQ2_XXS"
                | "IQ2_XS"
                | "IQ2_S"
                | "IQ2_M"
                | "IQ1_S"
                | "IQ1_M"
        );
        let floor = if matches!(cat, "ATTENTION_OUTPUT" | "ATTENTION_GATE") {
            if k45 {
                Some("Q8_0")
            } else if low {
                Some("Q6_K")
            } else {
                None
            }
        } else if [
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_k_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_v_b.weight",
            "_shexp.weight",
        ]
        .iter()
        .any(|s| name.contains(s))
        {
            (k45 || low).then_some("Q6_K")
        } else if matches!(cat, "ATTENTION_Q" | "ATTENTION_K" | "ATTENTION_V") || name.contains("ssm_g.weight") {
            k45.then_some("Q6_K")
        } else {
            None
        };
        if let Some(f) = floor
            && bpw(&t)? < bpw(f)?
        {
            set(&mut t, f);
        }
    }
    Ok(t)
}

/// Whether llama.cpp's loader gives a model its 70B type, which one rule reads: `layers` is the loader's layer count,
/// `n_layer_all` (block_count, more for the looped architectures) less the next-token prediction layers
/// (`nextn_predict_layers`). llama with 80 layers, grouped attention (`heads != heads_kv`) and not 8 experts; qwen2,
/// apertus, deci and olmo with 80 layers; jais2 with 68.
// UPSTREAM llama.cpp a9d9b7e28652 src/models/llama.cpp, qwen2.cpp, apertus.cpp, deci.cpp, olmo.cpp, jais2.cpp
// (load_hparams: the cases that set LLM_TYPE_70B)
pub fn is_70b(arch: &str, layers: u64, experts: u64, heads: u64, heads_kv: u64) -> bool {
    match arch {
        "llama" => layers == 80 && heads != heads_kv && experts != 8,
        "qwen2" | "apertus" | "deci" | "olmo" => layers == 80,
        "jais2" => layers == 68,
        _ => false,
    }
}

/// Whether llama-quantize refuses to write tensor `name` in `format` without an importance matrix entry for it: the
/// formats that give poor results without one (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS), and Q2_K in a file of the
/// preset Q2_K_S (`file_type` 21); never the token embeddings or the output matrix.
// UPSTREAM llama.cpp a9d9b7e28652 src/llama-quant.cpp tensor_requires_imatrix
pub fn requires_imatrix(name: &str, format: &str, file_type: Option<u32>) -> bool {
    if matches!(name, "token_embd.weight" | "per_layer_token_embd.weight" | "output.weight") {
        return false;
    }
    match format {
        "IQ3_XXS" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" | "IQ1_M" | "IQ1_S" => true,
        "Q2_K" => file_type == Some(21),
        _ => false,
    }
}

/// The architecture (llama.cpp's name) and the facts the rules read, from a model file's metadata (its GGUF keys, as
/// a GGUF file or [`plan_file`](super::plan_file) gives them): the layer count llama.cpp's loader uses (more than
/// `block_count` for the looped architectures), the experts, block 0's attention grouping, the layers that share an
/// earlier layer's KV cache, and the 70B type ([`is_70b`]).
pub fn model_facts(metadata: &crate::canonical::Metadata) -> (String, ModelFacts) {
    use crate::canonical::{ArrayValue, TypedValue};
    // A key's number, or the first of an array of numbers (per-layer values: block 0's).
    let number = |v: Option<&TypedValue>| -> Option<u64> {
        let v = v?;
        v.as_u64().or_else(|| match v.as_array()? {
            ArrayValue::U32(a) => a.first().map(|&x| u64::from(x)),
            ArrayValue::I32(a) => a.first().map(|&x| x.max(0) as u64),
            ArrayValue::U64(a) => a.first().copied(),
            ArrayValue::I64(a) => a.first().map(|&x| x.max(0) as u64),
            _ => None,
        })
    };
    let arch = metadata.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let key = |k: &str| number(metadata.get(&format!("{arch}.{k}")));
    let blocks = key("block_count").unwrap_or(0);
    // UPSTREAM llama.cpp a9d9b7e28652 src/models/inkling2.cpp, nanbeige.cpp (n_layer_all)
    let n_layer = match arch.as_str() {
        "inkling2_loop" => {
            let (count, start, end) =
                (key("loop.count").unwrap_or(1), key("loop.start").unwrap_or(0), key("loop.end").unwrap_or(0));
            blocks + count.saturating_sub(1) * end.saturating_sub(start)
        }
        "nanbeige" => blocks * key("num_loops").unwrap_or(1),
        _ => blocks,
    };
    let (heads, kv) = (key("attention.head_count").unwrap_or(0), key("attention.head_count_kv").unwrap_or(0));
    let n_expert = key("expert_count").unwrap_or(0);
    let facts = ModelFacts {
        n_layer,
        n_expert: if n_expert > 1 { n_expert } else { 0 },
        n_gqa: heads.checked_div(kv).unwrap_or(0),
        n_shared_kv: key("attention.shared_kv_layers").unwrap_or(0),
        is_70b: is_70b(&arch, n_layer.saturating_sub(key("nextn_predict_layers").unwrap_or(0)), n_expert, heads, kv),
    };
    (arch, facts)
}

/// Each tensor as the rules see it, from a list of (GGUF name, dimensions outermost first, format), as
/// [`plan_file`](super::plan_file) gives them.
pub fn preset_tensors(tensors: &[(String, Vec<u64>, DTypeId)]) -> Vec<PresetTensor> {
    tensors
        .iter()
        .map(|(name, shape, dtype)| {
            let mut ne = [1u64; 4];
            for (i, &d) in shape.iter().rev().take(4).enumerate() {
                ne[i] = d;
            }
            (name.clone(), ne, dtype.ggml_type().map_or("?", |g| g.name).to_uppercase())
        })
        .collect()
}

/// The `general.file_type` number of a `llama_ftype` name, with or without `MOSTLY_` (`Q4_K_M` is 15, `ALL_F32` 0).
pub fn file_type_code(name: &str) -> Option<u32> {
    let name = name.to_uppercase();
    crate::generated::file_types::LLAMA_FTYPES
        .iter()
        .find(|(_, n)| *n == name || n.strip_prefix("MOSTLY_") == Some(name.as_str()))
        .map(|&(c, _)| c)
}

/// A recipe (`super::Recipe`'s text) for a preset's formats as [`preset_formats`] gives them: its file type, the most
/// common format as the default, and a rule `kind @ blocks = FORMAT` (or `name = FORMAT` outside the blocks) for each
/// other kind and format, F32 aside (the converter keeps F32 what it always keeps F32). The first lines say whose
/// preset it is, for which model (`source`, `arch`) and llama.cpp commit.
pub fn preset_recipe(
    formats: &[(String, String)],
    preset: &str,
    source: &str,
    arch: &str,
    has_imatrix: bool,
) -> String {
    use std::fmt::Write;
    let mut counts: Vec<(&str, usize)> = Vec::new();
    for (_, f) in formats.iter().filter(|(_, f)| f != "F32") {
        match counts.iter_mut().find(|(g, _)| g == f) {
            Some((_, c)) => *c += 1,
            None => counts.push((f, 1)),
        }
    }
    let default = counts.iter().max_by_key(|(_, c)| *c).map_or("Q8_0", |(f, _)| f);
    // (kind, format) -> blocks, and whether a tensor outside the blocks has it; in first-seen order.
    let mut rules: Vec<(String, String, Vec<u64>, bool)> = Vec::new();
    for (name, format) in formats.iter().filter(|(_, f)| f != "F32" && f != default) {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let (kind, block) = match base.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((b, k)) if b.parse::<u64>().is_ok() => (k.to_string(), b.parse().ok()),
            _ => (base.to_string(), None),
        };
        let at = rules.iter().position(|(k, f, _, _)| *k == kind && f == format);
        let at = at.unwrap_or_else(|| {
            rules.push((kind, format.clone(), Vec::new(), false));
            rules.len() - 1
        });
        match block {
            Some(b) => rules[at].2.push(b),
            None => rules[at].3 = true,
        }
    }
    let ranges = |blocks: &[u64]| {
        let mut b = blocks.to_vec();
        b.sort_unstable();
        let mut parts: Vec<String> = Vec::new();
        let mut i = 0;
        while i < b.len() {
            let mut j = i;
            while j + 1 < b.len() && b[j + 1] == b[j] + 1 {
                j += 1;
            }
            parts.push(if i == j { b[i].to_string() } else { format!("{}-{}", b[i], b[j]) });
            i = j + 1;
        }
        parts.join(",")
    };
    let file_type = preset_file_type(preset).unwrap_or("?");
    let with = if has_imatrix { " with an importance matrix" } else { "" };
    let mut out = String::new();
    let _ = writeln!(out, "# llama.cpp's preset {file_type} for {source} ({arch}){with}:");
    let _ = writeln!(
        out,
        "# the format llama-quantize gives each tensor (llama.cpp {}, src/llama-quant.cpp).",
        LLAMA_CPP_COMMIT
    );
    let _ = writeln!(out, "file_type = {file_type}");
    let _ = writeln!(out, "default = {default}");
    for (kind, format, blocks, outside) in &rules {
        if *outside {
            let _ = writeln!(out, "{kind} = {format}");
        }
        if !blocks.is_empty() {
            let _ = writeln!(out, "{kind} @ {} = {format}", ranges(blocks));
        }
    }
    out
}

/// One tensor as the rules see it: its name, its dims innermost first (`ne`, four of them), its stored format.
pub type PresetTensor = (String, [u64; 4], String);

/// The ftype name a preset writes as `general.file_type` (`Q4_K_M` for `Q4_K`), or `None` for a name llama-quantize
/// does not know.
pub fn preset_file_type(preset: &str) -> Option<&'static str> {
    PRESETS.iter().find(|(n, _, _)| n.eq_ignore_ascii_case(preset)).map(|&(_, ft, _)| ft)
}

/// The format llama-quantize gives each tensor for `preset`, in the order it writes them: tensors whose names do not
/// start with `blk.` and a number first, then by block number, then by name (bytes). `arch` is llama.cpp's
/// architecture name. A tensor the rules do not change keeps its stored format.
///
/// # Errors
///
/// [`Error::Unsupported`] for a preset llama-quantize does not know, a format with no fallback, or an expert tensor
/// whose name gives no block number.
pub fn preset_formats(
    tensors: &[PresetTensor],
    arch: &str,
    hp: &ModelFacts,
    preset: &str,
    opt: &PresetOptions,
) -> Result<Vec<(String, String)>> {
    plan_formats(tensors, arch, hp, preset, None, opt, &|_| None)
}

/// [`preset_formats`] with llama-quantize's `--tensor-type` overrides and, for `--pure` with a type no preset has as
/// its default (IQ2_S is the IQ2_M preset's), the default type replaced. `manual(name)` is a tensor's override, if
/// one names it (llama-quantize takes the first pattern whose regular expression finds a match in the name). An
/// overridden tensor takes its type without the rules (and does not advance their counters); the fallback for rows
/// that are not whole blocks still applies, and so does the Q4_0 of the layers that share an earlier layer's KV
/// cache.
///
/// # Errors
///
/// As [`preset_formats`].
pub fn plan_formats(
    tensors: &[PresetTensor],
    arch: &str,
    hp: &ModelFacts,
    preset: &str,
    default_type: Option<&str>,
    opt: &PresetOptions,
    manual: &dyn Fn(&str) -> Option<String>,
) -> Result<Vec<(String, String)>> {
    let &(_, ft, preset_default) = PRESETS
        .iter()
        .find(|(n, _, _)| n.eq_ignore_ascii_case(preset))
        .ok_or_else(|| Error::Unsupported { path: Default::default(), detail: format!("the preset {preset}") })?;
    let default = default_type.unwrap_or(preset_default);
    let mut order: Vec<&PresetTensor> = tensors.iter().collect();
    order.sort_by(|a, b| (blk_layer(&a.0), a.0.as_bytes()).cmp(&(blk_layer(&b.0), b.0.as_bytes())));
    let cats: Vec<&str> = order.iter().map(|t| category(&t.0)).collect();
    let mut qs = Counters {
        n_attention_wv: cats.iter().filter(|c| is_attn_v(c)).count() as u64,
        i_attention_wv: 0,
        n_ffn: hp.n_layer,
        i_ffn_down: 0,
        i_ffn_gate: 0,
        i_ffn_up: 0,
        tied: !cats.contains(&"OUTPUT"),
    };
    let unused_from = (hp.n_shared_kv > 0 && hp.n_shared_kv <= hp.n_layer).then(|| hp.n_layer - hp.n_shared_kv);
    let mut out = Vec::with_capacity(order.len());
    for ((name, ne, stored), &cat) in order.into_iter().map(|t| (&t.0, &t.1, &t.2)).zip(&cats) {
        if !allows_quantization(name, ne, arch, opt) {
            out.push((name.clone(), stored.clone()));
            continue;
        }
        let manual = manual(name);
        let mut t = if let (Some(e), "TOKEN_EMBD") = (&opt.token_embd_type, cat)
            && !(name == "per_layer_token_embd.weight" && manual.is_some())
        {
            e.clone()
        } else if let (Some(o), "OUTPUT") = (&opt.output_type, cat) {
            o.clone()
        } else {
            let mut t = default.to_string();
            if !NOT_QUANTIZED.contains(&default) {
                match &manual {
                    Some(m) => t = m.to_uppercase(),
                    None if !opt.pure => t = format_rules(&mut qs, t, name, ne, stored, cat, ft, arch, hp, opt)?,
                    None => {}
                }
                t = fallback(ne, &t)?;
            }
            t
        };
        // Layers that share an earlier layer's KV cache: their unused attn_k and attn_v at Q4_0.
        if let (Some(from), Some(l)) = (unused_from, number_after(name, "blk."))
            && l >= from as i64
            && (name == &format!("blk.{l}.attn_k.weight") || name == &format!("blk.{l}.attn_v.weight"))
        {
            t = fallback(ne, "Q4_0")?;
        }
        out.push((name.clone(), t));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_quantize_s_own_rules_override_a_plan() {
        let hp = ModelFacts { n_layer: 10, n_expert: 0, n_gqa: 4, n_shared_kv: 4, is_70b: false };
        let f = |name: &str, ne: [u64; 4]| forced_format(name, &ne, "BF16", "gemma4", &hp).unwrap();
        // A tensor llama-quantize never quantises keeps its stored format (a vector; gemma 4's per-layer projection).
        assert_eq!(f("blk.0.attn_norm.weight", [256, 1, 1, 1]).as_deref(), Some("BF16"));
        assert_eq!(f("per_layer_model_proj.weight", [1536, 8960, 1, 1]).as_deref(), Some("BF16"));
        // The layers that share an earlier layer's KV cache (6 to 9 of 10): their unused K and V at Q4_0.
        assert_eq!(f("blk.6.attn_k.weight", [1536, 256, 1, 1]).as_deref(), Some("Q4_0"));
        assert_eq!(f("blk.9.attn_v.weight", [1536, 256, 1, 1]).as_deref(), Some("Q4_0"));
        // Before them, and other tensors: the plan's format stands.
        assert_eq!(f("blk.5.attn_k.weight", [1536, 256, 1, 1]), None);
        assert_eq!(f("blk.6.attn_q.weight", [1536, 2048, 1, 1]), None);
    }

    fn t(name: &str, ne: [u64; 4]) -> PresetTensor {
        (name.to_string(), ne, if ne[1] > 1 { "BF16".into() } else { "F32".into() })
    }

    /// A small dense model of 16 blocks, GQA 4, with an output matrix.
    fn model() -> Vec<PresetTensor> {
        let mut v = vec![
            t("token_embd.weight", [512, 1000, 1, 1]),
            t("output.weight", [512, 1000, 1, 1]),
            t("output_norm.weight", [512, 1, 1, 1]),
        ];
        for b in 0..16 {
            for (k, ne) in [
                ("attn_q", [512, 512, 1, 1]),
                ("attn_k", [512, 128, 1, 1]),
                ("attn_v", [512, 128, 1, 1]),
                ("attn_output", [512, 512, 1, 1]),
                ("ffn_gate", [512, 1536, 1, 1]),
                ("ffn_up", [512, 1536, 1, 1]),
                ("ffn_down", [1536, 512, 1, 1]),
                ("attn_norm", [512, 1, 1, 1]),
            ] {
                v.push(t(&format!("blk.{b}.{k}.weight"), ne));
            }
        }
        v
    }

    #[test]
    fn the_70b_type_is_the_loaders() {
        assert!(is_70b("llama", 80, 0, 64, 8));
        assert!(!is_70b("llama", 80, 0, 64, 64), "65B");
        assert!(!is_70b("llama", 80, 8, 64, 8), "the 8-expert branch knows 8x7B and 8x22B only");
        assert!(is_70b("qwen2", 80, 0, 64, 64));
        assert!(is_70b("jais2", 68, 0, 64, 64));
        assert!(!is_70b("llama", 32, 0, 32, 8));
        assert!(!is_70b("mistral3", 80, 0, 64, 8));
    }

    #[test]
    fn the_low_bit_formats_need_a_matrix_but_not_for_the_embeddings_or_output() {
        assert!(requires_imatrix("blk.0.attn_q.weight", "IQ3_XXS", None));
        assert!(requires_imatrix("blk.0.ffn_down_exps.weight", "IQ2_S", Some(29)));
        assert!(!requires_imatrix("token_embd.weight", "IQ2_XXS", None));
        assert!(!requires_imatrix("output.weight", "IQ1_S", None));
        assert!(!requires_imatrix("blk.0.attn_q.weight", "IQ3_S", None));
        // Q2_K only in a Q2_K_S file.
        assert!(requires_imatrix("blk.0.ffn_up.weight", "Q2_K", Some(21)));
        assert!(!requires_imatrix("blk.0.ffn_up.weight", "Q2_K", Some(10)));
    }

    #[test]
    fn q4_k_m_gives_more_bits_where_llama_quantize_does() {
        let hp = ModelFacts { n_layer: 16, n_expert: 0, n_gqa: 4, n_shared_kv: 0, is_70b: false };
        let f = preset_formats(&model(), "llama", &hp, "Q4_K_M", &PresetOptions::default()).unwrap();
        let of = |n: &str| f.iter().find(|(m, _)| m == n).unwrap().1.as_str();
        // Names outside blocks first, then blocks by number: blk.2 before blk.10.
        assert_eq!(f[0].0, "output.weight");
        assert!(
            f.iter().position(|(n, _)| n == "blk.2.attn_q.weight")
                < f.iter().position(|(n, _)| n == "blk.10.attn_q.weight")
        );
        assert_eq!(of("output.weight"), "Q6_K");
        assert_eq!(of("token_embd.weight"), "Q4_K");
        assert_eq!(of("output_norm.weight"), "F32");
        // use_more_bits for 16: blocks 0, 1, 14, 15 and (i - 2) % 3 == 2: 4, 7, 10, 13.
        for b in 0..16 {
            let more = [0, 1, 4, 7, 10, 13, 14, 15].contains(&b);
            assert_eq!(of(&format!("blk.{b}.ffn_down.weight")), if more { "Q6_K" } else { "Q4_K" }, "ffn_down {b}");
        }
        assert_eq!(of("blk.5.attn_q.weight"), "Q4_K");
        // Tied embeddings (no output.weight): token_embd is the output, Q6_K.
        let tied: Vec<PresetTensor> = model().into_iter().filter(|(n, _, _)| n != "output.weight").collect();
        let f = preset_formats(&tied, "llama", &hp, "q4_k_m", &PresetOptions::default()).unwrap();
        assert_eq!(f.iter().find(|(n, _)| n == "token_embd.weight").unwrap().1, "Q6_K");
        // --pure: every quantisable tensor the default format.
        let pure = PresetOptions { pure: true, ..Default::default() };
        let f = preset_formats(&model(), "llama", &hp, "Q4_K_M", &pure).unwrap();
        assert!(f.iter().filter(|(n, _)| !n.ends_with("_norm.weight")).all(|(_, t)| t == "Q4_K"));
        assert!(preset_formats(&model(), "llama", &hp, "Q9_X", &pure).is_err());
    }
}
