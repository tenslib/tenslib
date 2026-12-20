//! # A Hugging Face directory converted to a GGUF file
//!
//! One pass from a model directory (config.json, safetensors weights, tokenizer files) to a GGUF file that GGUF
//! readers load, llama.cpp's included:
//!
//! ```text
//!   directory --HfCheckpoint::load--> tensors under GGUF names, {arch}.* keys
//!       |      --tokenizer_keys-----> tokenizer.* keys
//!       |      --generation_config--> general.sampling.* keys
//!       v
//!   a type for each tensor (TypePlan) --> Layout --> each tensor read, converted, written --> file.gguf
//! ```
//!
//! The names, keys and the tensors' values follow llama.cpp's converter (`convert_hf_to_gguf.py`), so that a
//! directory converted with [`TypePlan::Converter`] gives the tensors and keys that converter gives with the same
//! `--outtype`; the types of the tensors may instead be chosen tensor by tensor ([`TypePlan::Each`]), which is how
//! mixes of number formats are made. One tensor is converted at a time, its values spread over the thread pool, and
//! written at its place: memory holds the mapped weights and one tensor's output.
//!
//! ## Not done here
//!
//! - The descriptive keys the converter takes from a model card (`general.basename`, `size_label`, `license`,
//!   `tags`, `base_model.*`, `languages`, ...): only `general.name` is written, from the directory's name.
//! - The per-architecture rules some converter classes add for the type of a tensor (`tensor_force_quant`, mostly for
//!   vision and audio towers): not followed; their towers are not converted here.
//! - FP8 checkpoints: refused (the converter keeps their weights as F8_E4M3 under rules of its own).
//! - Splitting the output over several files.

// UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py ModelBase.prepare_tensors (each tensor's type),
// ModelBase.__init__ (--outtype auto), TextModel.set_gguf_parameters (general.file_type); gguf-py/gguf/metadata.py
// (general.sampling.* from generation_config.json).

use std::path::Path;

pub mod imatrix;
pub mod presets;

use serde_json::Value;

use crate::canonical::{ArrayValue, CanonicalTensor, Metadata, TypedValue};
use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::formats::gguf_write::{GgufWriter, Layout, TensorEntry};
use crate::formats::hf_dir::HfDirectory;
use crate::formats::policy::ReadOptions;
use crate::model::hf_checkpoint::{HfCheckpoint, tokenizer_keys};

/// The `--outtype` choices of llama.cpp's converter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OutType {
    /// Every tensor F32.
    F32,
    /// The weight matrices F16.
    F16,
    /// The weight matrices BF16.
    Bf16,
    /// The weight matrices Q8_0 (F16 where a row is not whole blocks of 32).
    Q8_0,
    /// The weight matrices in the type of the checkpoint's first BF16 or F16 matrix (F16 when it has none).
    Auto,
}

/// How each tensor's number format is chosen.
pub enum TypePlan<'a> {
    /// As llama.cpp's converter chooses it for an `--outtype`: the tensors it keeps F32 (vectors, norms, biases, router
    /// and convolution weights, ...) F32, the rest the outtype's.
    Converter(OutType),
    /// The converter's F32 tensors F32; every other tensor the format this function gives for its GGUF name, shape
    /// (outermost first) and the format of its values in the checkpoint. `file_type` is the `general.file_type` to
    /// write, if any.
    Each {
        /// The format for a tensor's GGUF name, shape (outermost first) and the format of its values in the checkpoint.
        choose: &'a (dyn Fn(&str, &[u64], DTypeId) -> DTypeId + Sync),
        /// The `general.file_type` to write, if any.
        file_type: Option<u32>,
    },
}

/// What a conversion did.
#[derive(Debug, Clone, PartialEq)]
pub struct Converted {
    /// The number of tensors written.
    pub tensors: usize,
    /// The file's size in bytes.
    pub bytes: u64,
    /// How many tensors went to each format, by GGUF name of the format, sorted by name.
    pub formats: Vec<(&'static str, usize)>,
}

/// Converts the Hugging Face directory `dir` into the GGUF file `out` (replacing a file there once the new one is
/// complete).
///
/// # Errors
///
/// - As [`HfDirectory::open`], [`HfCheckpoint::load`] and [`tokenizer_keys`]: a directory tenslib does not follow,
///   or files that cannot be read.
/// - [`Error::Unsupported`] for an FP8 checkpoint, a format the plan names that cannot be written (one that needs an
///   importance matrix), and as the GGUF writer refuses what GGUF cannot hold.
/// - [`Error::Io`] when the output cannot be written.
pub fn convert(dir: &Path, out: &Path, plan: &TypePlan<'_>) -> Result<Converted> {
    convert_with(dir, out, plan, None)
}

/// [`convert`] with an importance matrix: a tensor the matrix covers, written in a format that has a quantiser with
/// one (tensmath's `can_quantize_weighted`), is quantised with its weights, as `llama-quantize --imatrix` writes it; the
/// file gets llama-quantize's `quantize.imatrix.*` keys.
///
/// # Errors
///
/// As [`convert`]; and as [`imatrix::ImportanceMatrix::weights_for`] for an entry of the wrong size.
pub fn convert_with(
    dir: &Path,
    out: &Path,
    plan: &TypePlan<'_>,
    matrix: Option<(&imatrix::ImportanceMatrix, &Path)>,
) -> Result<Converted> {
    convert_with_keys(dir, out, plan, matrix, &[])
}

/// [`convert_with`], and descriptive keys of the caller's own written beside the converter's: the `general.*` keys
/// that describe a file to people and to the programs that list models (`general.name`, `general.license`,
/// `general.size_label`, `general.base_model.0.name`, ...), which the converter does not take from a model card. A
/// key given here replaces the converter's of the same name.
///
/// # Errors
///
/// As [`convert_with`]; and [`Error::Unsupported`] for a key outside `general.*`, or one of the keys that say how
/// the file is laid out or read (`general.architecture`, `general.alignment`, `general.file_type`,
/// `general.quantization_version`).
pub fn convert_with_keys(
    dir: &Path,
    out: &Path,
    plan: &TypePlan<'_>,
    matrix: Option<(&imatrix::ImportanceMatrix, &Path)>,
    keys: &[(String, TypedValue)],
) -> Result<Converted> {
    for (key, _) in keys {
        let structural =
            ["general.architecture", "general.alignment", "general.file_type", "general.quantization_version"];
        if !key.starts_with("general.") || structural.contains(&key.as_str()) {
            return Err(Error::Unsupported {
                path: out.to_path_buf(),
                detail: format!("the key {key}: only descriptive general.* keys may be given"),
            });
        }
    }
    let directory = HfDirectory::open(dir)?;
    let checkpoint = HfCheckpoint::load(&directory, &ReadOptions::default())?;
    let (tensors, targets, mut metadata) = prepare(dir, &directory, &checkpoint, plan)?;
    for (key, value) in keys {
        metadata.insert(key.clone(), value.clone());
    }
    let tensors = &tensors;
    // As llama-quantize: a tensor whose format needs an importance matrix (presets::requires_imatrix) and has no entry
    // in one refuses the conversion, before anything is written.
    let file_type = metadata.get("general.file_type").and_then(TypedValue::as_u64).map(|f| f as u32);
    for (t, &target) in tensors.iter().zip(&targets) {
        let format = target.ggml_type().map_or("", |g| g.name);
        // Also a format written only with a matrix (IQ2_XXS, IQ2_XS, IQ1_S), even for the token embeddings and the
        // output, which llama-quantize's own check exempts and its quantiser then aborts on.
        if presets::requires_imatrix(&t.name, format, file_type)
            || (!crate::quant::can_quantize(target) && crate::quant::can_quantize_weighted(target))
        {
            let entry = match matrix {
                Some((m, _)) => m.weights_for(&t.name, &t.shape)?.is_some(),
                None => false,
            };
            if !entry {
                return Err(Error::Unsupported {
                    path: dir.to_path_buf(),
                    detail: format!("{}: {format} needs an importance matrix entry for the tensor", t.name),
                });
            }
        }
    }
    // The keys llama-quantize writes with a matrix: its file and its first text without their folders, the number
    // of entries and of chunks.
    // UPSTREAM llama.cpp a9d9b7e28652 tools/quantize/quantize.cpp (LLM_KV_QUANTIZE_IMATRIX_*)
    if let Some((m, path)) = matrix {
        let base = |p: &str| Path::new(p).file_name().and_then(|n| n.to_str()).unwrap_or(p).to_string();
        metadata.insert("quantize.imatrix.file".into(), TypedValue::String(base(&path.to_string_lossy())));
        if let Some(first) = m.datasets.first() {
            metadata.insert("quantize.imatrix.dataset".into(), TypedValue::String(base(first)));
        }
        metadata.insert("quantize.imatrix.entries_count".into(), TypedValue::U32(m.len() as u32));
        if let Some(chunks) = m.chunks {
            metadata.insert("quantize.imatrix.chunks_count".into(), TypedValue::U32(chunks as u32));
        }
    }
    let entries: Vec<TensorEntry> = tensors
        .iter()
        .zip(&targets)
        .map(|(t, &dtype)| TensorEntry { name: t.name.clone(), dtype, shape: t.shape.clone() })
        .collect();
    let layout = Layout::new(&metadata, &entries)?;
    let bytes = layout.file_size();
    let writer = GgufWriter::create(out, layout)?;
    let mut encoded = Vec::new();
    for (i, (t, &target)) in tensors.iter().zip(&targets).enumerate() {
        // The next tensor's pages are read from the file in the background while this one is converted.
        // DECISION: the pages of a converted tensor are kept in the page cache (no NotNeeded hint): converting one
        // model to several types in a row read it from disk each time when they were dropped (Qwen3-0.6B F16 a
        // second time: 13.1 s against 7.4 s).
        if let Some(next) = tensors.get(i + 1) {
            next.data.advise(tensmem::mmap::AccessHint::WillNeed);
        }
        let source = t.data.bytes()?;
        if t.dtype == target {
            writer.write_tensor(i, source)?;
            continue;
        }
        encoded.clear();
        encoded.resize(writer.layout().tensor_bytes(i) as usize, 0);
        let weights = match matrix {
            Some((m, _)) if crate::quant::can_quantize_weighted(target) => m.weights_for(&t.name, &t.shape)?,
            _ => None,
        };
        convert_rows(t, source, target, weights, &mut encoded)?;
        writer.write_tensor(i, &encoded)?;
    }
    writer.finish()?;
    let mut formats: Vec<(&'static str, usize)> = Vec::new();
    for &target in &targets {
        let name = target.ggml_type().map_or("?", |g| g.name);
        match formats.iter_mut().find(|(n, _)| *n == name) {
            Some((_, count)) => *count += 1,
            None => formats.push((name, 1)),
        }
    }
    formats.sort();
    Ok(Converted { tensors: tensors.len(), bytes, formats })
}

/// What a conversion writes, worked out before anything is written: the tensors in the file's order, each one's
/// format, and the file's metadata (without an importance matrix's keys).
type Prepared<'c> = (Vec<&'c CanonicalTensor>, Vec<DTypeId>, Metadata);

fn prepare<'c>(
    dir: &Path,
    directory: &HfDirectory,
    checkpoint: &'c HfCheckpoint,
    plan: &TypePlan<'_>,
) -> Result<Prepared<'c>> {
    // The tensors the converter computes rather than reads (generate_extra_tensors) come first in its file, the
    // checkpoint's after them in their order; tenslib's loader appends them.
    let mut tensors: Vec<&CanonicalTensor> = checkpoint.file.tensors.iter().collect();
    tensors.sort_by_key(|t| !COMPUTED.contains(&t.name.as_str()));
    if let Some(t) =
        tensors.iter().find(|t| !matches!(t.dtype, DTypeId::Float32 | DTypeId::Float16 | DTypeId::Bfloat16))
    {
        return Err(Error::Unsupported {
            path: dir.to_path_buf(),
            detail: format!(
                "{} is stored as {}; only F32, F16 and BF16 checkpoints are converted",
                t.name,
                t.dtype.name()
            ),
        });
    }
    // Each tensor's format.
    let (targets, file_type): (Vec<DTypeId>, Option<u32>) = match plan {
        TypePlan::Converter(outtype) => {
            let (weights, file_type) = outtype_format(*outtype, &tensors);
            (tensors.iter().map(|t| converter_type(t, weights)).collect(), Some(file_type))
        }
        TypePlan::Each { choose, file_type } => {
            // llama-quantize's own rules stand over any plan (presets::forced_format): a tensor it never quantises
            // keeps its format, and the unused K and V of layers that share another's KV cache are Q4_0. A recipe
            // file is then byte for byte the one llama-quantize makes with the same choices.
            let (arch, facts) = presets::model_facts(&file_metadata(directory, checkpoint, *file_type)?);
            let mut targets = Vec::with_capacity(tensors.len());
            for t in &tensors {
                if keeps_f32(&t.name, t.shape.len()) {
                    targets.push(DTypeId::Float32);
                    continue;
                }
                let mut ne = [1u64; 4];
                for (i, &d) in t.shape.iter().rev().take(4).enumerate() {
                    ne[i] = d;
                }
                let stored = t.dtype.ggml_type().map_or("BF16", |g| g.name);
                let target = match presets::forced_format(&t.name, &ne, stored, &arch, &facts)? {
                    Some(f) => {
                        DTypeId::from_ggml_name(&f)
                            .ok_or_else(|| Error::Unsupported {
                                path: dir.to_path_buf(),
                                detail: format!("{}: the format {f}", t.name),
                            })?
                            .dtype
                    }
                    None => choose(&t.name, &t.shape, t.dtype),
                };
                targets.push(target);
            }
            (targets, *file_type)
        }
    };
    for (t, &target) in tensors.iter().zip(&targets) {
        if !matches!(target, DTypeId::Float32 | DTypeId::Float16 | DTypeId::Bfloat16)
            && !crate::quant::can_quantize(target)
            && !crate::quant::can_quantize_weighted(target)
        {
            return Err(Error::Unsupported {
                path: dir.to_path_buf(),
                detail: format!("{}: writing {} is not implemented", t.name, target.name()),
            });
        }
    }
    let metadata = file_metadata(directory, checkpoint, file_type)?;
    Ok((tensors, targets, metadata))
}

/// The file [`convert`] would write for this directory and plan, without writing it: its metadata, and each tensor's
/// GGUF name, dimensions (outermost first) and format, in the file's order. The experts' weights are not read
/// ([`HfCheckpoint::load_shapes`]), so a large mixture is planned in seconds.
///
/// # Errors
///
/// As [`convert`], but for writing.
pub fn plan_file(dir: &Path, plan: &TypePlan<'_>) -> Result<PlannedFile> {
    let directory = HfDirectory::open(dir)?;
    let checkpoint = HfCheckpoint::load_shapes(&directory, &ReadOptions::default())?;
    let (tensors, targets, metadata) = prepare(dir, &directory, &checkpoint, plan)?;
    let tensors = tensors.iter().zip(targets).map(|(t, d)| (t.name.clone(), t.shape.clone(), d)).collect();
    Ok(PlannedFile { metadata, tensors })
}

/// What [`plan_file`] returns.
#[derive(Debug, Clone)]
pub struct PlannedFile {
    /// The file's metadata keys.
    pub metadata: Metadata,
    /// Each tensor's GGUF name, dimensions (outermost first) and format, in the file's order.
    pub tensors: Vec<(String, Vec<u64>, DTypeId)>,
}

/// Converts the rows of `t` (its values `source`) to `target` into `out` (exactly the converted size), a few
/// thousand rows a task on the thread pool: each value is converted on its own (F16 and BF16 round to nearest, ties to
/// even) and each block of a block format is encoded from its own values, so splitting changes no byte.
///
/// With `weights` (an importance matrix's, `ne0` for each of the tensor's matrices), each row is quantised with its
/// matrix's weights (`quantize_weighted_into`): row `r` belongs to matrix `r / ne1`, so a task is cut at the matrices'
/// edges.
fn convert_rows(
    t: &CanonicalTensor,
    source: &[u8],
    target: DTypeId,
    weights: Option<&[f32]>,
    out: &mut [u8],
) -> Result<()> {
    let row = t.shape.last().copied().unwrap_or(1).max(1) as usize;
    let bytes_of = |dtype: DTypeId| {
        dtype.bytes_for(row).ok_or_else(|| Error::Unsupported {
            path: Default::default(),
            detail: format!("{}: a row of {row} values is not whole blocks of {}", t.name, dtype.name()),
        })
    };
    let (in_row, out_row) = (bytes_of(t.dtype)?, bytes_of(target)?);
    // About 64K values a task: enough tasks for every thread even on a small model's matrices (the pool runs the
    // encoders' own splitting inline inside a task, so a task is all one thread gets).
    let rows_per_task = ((1 << 16) / row).max(1);
    let failure = std::sync::Mutex::new(None);
    crate::kernels::pool::global().for_each_chunk_mut(out, rows_per_task * out_row, |c, chunk| {
        let rows = chunk.len() / out_row;
        let first = c * rows_per_task;
        let input = &source[first * in_row..(first + rows) * in_row];
        let mut values = Vec::with_capacity(rows * row);
        let mut encoded = Vec::with_capacity(chunk.len());
        let done = crate::dtype::to_f32(t.dtype, input, &mut values).and_then(|()| match weights {
            None => crate::dtype::from_f32(target, &values, &mut encoded),
            Some(w) => {
                // The rows of each matrix of the tensor with that matrix's weights.
                let per_matrix = t.shape.len().checked_sub(2).map_or(1, |i| t.shape[i].max(1) as usize);
                let mut r = first;
                while r < first + rows {
                    let m = r / per_matrix;
                    let end = ((m + 1) * per_matrix).min(first + rows);
                    let part = &values[(r - first) * row..(end - first) * row];
                    crate::quant::quantize_weighted_into(target, part, row, &w[m * row..(m + 1) * row], &mut encoded)?;
                    r = end;
                }
                Ok(())
            }
        });
        match done {
            Ok(()) => chunk.copy_from_slice(&encoded),
            Err(e) => *failure.lock().unwrap_or_else(|p| p.into_inner()) = Some(e),
        }
    });
    match failure.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e.into()),
        None => Ok(()),
    }
}

/// A mix of number formats as a recipe: which format each tensor gets, by rules of the form
/// `kind [@ blocks] = FORMAT`, the first matching rule winning, and a default for the rest.
///
/// ```text
///   # comments and blank lines are ignored
///   default = Q8_0
///   ffn_down @ 0-1 = Q4_K       a kind in blocks 0 and 1 (a list such as 0,3,5-7 may be given)
///   attn_v = Q6_K               a kind in every block
///   token_embd = IQ4_XS         a tensor outside the blocks, by its name without ".weight"
/// ```
///
/// A tensor's kind is its GGUF name without `blk.N.` and `.weight` (`blk.3.ffn_down.weight` is kind `ffn_down` of
/// block 3); a tensor outside the blocks has no block. Formats are GGUF's names (`Q4_K`, `IQ4_XS`, `F16`); where a row is
/// not whole blocks of the chosen format, [`fitting_type`]'s fallback applies. The converter keeps F32 what it always
/// keeps F32 (vectors, norms, ...), whatever a recipe says. `file_type = NAME` (llama.cpp's `llama_ftype` names
/// without `MOSTLY_`, such as `Q4_K_M`, or `ALL_F32`) gives the file's `general.file_type`; without it the file has none.
#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    rules: Vec<Rule>,
    default: DTypeId,
    file_type: Option<u32>,
}

/// One rule of a [`Recipe`]: a kind, the inclusive block ranges it is limited to (none: every block, and tensors
/// outside the blocks), and the format.
type Rule = (String, Option<Vec<(u64, u64)>>, DTypeId);

impl Recipe {
    /// Reads a recipe's text.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] naming the line for a line that is not a rule, `default = FORMAT`,
    /// `file_type = NAME` or a comment, or a format or file type GGUF does not name.
    pub fn parse(text: &str) -> Result<Recipe> {
        let mut rules = Vec::new();
        let mut default = DTypeId::GgmlQ8_0;
        let mut file_type = None;
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let bad = |why: &str| Error::Unsupported {
                path: Default::default(),
                detail: format!("recipe line {}: {why}: {line:?}", n + 1),
            };
            let (lhs, format) = line.rsplit_once('=').ok_or_else(|| bad("no '='"))?;
            let format = format.trim();
            if lhs.trim() == "file_type" {
                file_type = Some(presets::file_type_code(format).ok_or_else(|| bad("an unknown file type"))?);
                continue;
            }
            let dtype = DTypeId::from_ggml_name(&format.to_uppercase())
                .map(|g| g.dtype)
                .ok_or_else(|| bad("an unknown format"))?;
            let lhs = lhs.trim();
            if lhs == "default" {
                default = dtype;
                continue;
            }
            let (kind, blocks) = match lhs.split_once('@') {
                Some((kind, list)) => {
                    let mut ranges = Vec::new();
                    for part in list.split(',') {
                        let part = part.trim();
                        let (a, b) = part.split_once('-').unwrap_or((part, part));
                        let (a, b) = (a.trim().parse::<u64>(), b.trim().parse::<u64>());
                        match (a, b) {
                            (Ok(a), Ok(b)) if a <= b => ranges.push((a, b)),
                            _ => return Err(bad("blocks are numbers and ranges such as 0,3,5-7")),
                        }
                    }
                    (kind.trim(), Some(ranges))
                }
                None => (lhs, None),
            };
            if kind.is_empty() || !kind.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
                return Err(bad("a kind is a tensor name's part without blk.N. and .weight"));
            }
            rules.push((kind.to_string(), blocks, dtype));
        }
        Ok(Recipe { rules, default, file_type })
    }

    /// The `general.file_type` the recipe names, if it names one.
    pub fn file_type(&self) -> Option<u32> {
        self.file_type
    }

    /// The format a tensor of this GGUF name and shape (outermost first) gets: the first matching rule's, else the
    /// default, with [`fitting_type`]'s fallback.
    pub fn format_for(&self, name: &str, shape: &[u64]) -> DTypeId {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let (block, kind) = match stem.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
            Some((n, kind)) if n.bytes().all(|b| b.is_ascii_digit()) => (n.parse::<u64>().ok(), kind),
            _ => (None, stem),
        };
        let wanted = self
            .rules
            .iter()
            .find(|(k, blocks, _)| {
                k == kind
                    && match (blocks, block) {
                        (None, _) => true,
                        (Some(ranges), Some(b)) => ranges.iter().any(|&(lo, hi)| lo <= b && b <= hi),
                        (Some(_), None) => false,
                    }
            })
            .map_or(self.default, |&(_, _, d)| d);
        fitting_type(wanted, shape.last().copied().unwrap_or(1))
    }
}

/// The format a tensor with rows of `row` values is written in when `target` is asked for, as llama.cpp's quantiser
/// decides it: `target` where a row is whole blocks of it; else a 256-value format falls back to a 32-value one (the IQ
/// formats to IQ4_NL; Q2_K, Q3_K, Q2_0, TQ1_0 and TQ2_0 to Q4_0; Q4_K to Q5_0; Q5_K to Q5_1; Q6_K to Q8_0), and where
/// that does not fit either, F16.
// UPSTREAM llama.cpp a9d9b7e28652 src/llama-quant.cpp fallback_type_for, tensor_type_fallback
pub fn fitting_type(target: DTypeId, row: u64) -> DTypeId {
    let fits = |d: DTypeId| d.bytes_for(usize::try_from(row).unwrap_or(usize::MAX)).is_some();
    if fits(target) {
        return target;
    }
    let fallback = match target {
        DTypeId::GgmlIq1S
        | DTypeId::GgmlIq1M
        | DTypeId::GgmlIq2Xxs
        | DTypeId::GgmlIq2Xs
        | DTypeId::GgmlIq2S
        | DTypeId::GgmlIq3Xxs
        | DTypeId::GgmlIq3S
        | DTypeId::GgmlIq4Xs => Some(DTypeId::GgmlIq4Nl),
        DTypeId::GgmlQ2_0 | DTypeId::GgmlQ2K | DTypeId::GgmlQ3K | DTypeId::GgmlTq1_0 | DTypeId::GgmlTq2_0 => {
            Some(DTypeId::GgmlQ4_0)
        }
        DTypeId::GgmlQ4K => Some(DTypeId::GgmlQ5_0),
        DTypeId::GgmlQ5K => Some(DTypeId::GgmlQ5_1),
        DTypeId::GgmlQ6K => Some(DTypeId::GgmlQ8_0),
        _ => None,
    };
    fallback.filter(|&d| fits(d)).unwrap_or(DTypeId::Float16)
}

/// The tensors the converter computes from config.json: llama3 and partial-RoPE frequency factors, Phi-3's long and
/// short factors.
const COMPUTED: [&str; 3] = ["rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight"];

/// The format of the weight matrices for an outtype, and the `general.file_type` it writes: f32 0, f16 1, bf16 32,
/// q8_0 7. `auto` takes the type of the first BF16 or F16 tensor of two or more dimensions, skipping F32 ones, and F16
/// when there is none.
fn outtype_format(outtype: OutType, tensors: &[&CanonicalTensor]) -> (DTypeId, u32) {
    match outtype {
        OutType::F32 => (DTypeId::Float32, 0),
        OutType::F16 => (DTypeId::Float16, 1),
        OutType::Bf16 => (DTypeId::Bfloat16, 32),
        OutType::Q8_0 => (DTypeId::GgmlQ8_0, 7),
        OutType::Auto => {
            match tensors.iter().filter(|t| t.shape.len() >= 2).map(|t| t.dtype).find(|d| *d != DTypeId::Float32) {
                Some(DTypeId::Bfloat16) => (DTypeId::Bfloat16, 32),
                _ => (DTypeId::Float16, 1),
            }
        }
    }
}

/// The converter's type for a tensor: F32 where [`keeps_f32`] says; else the weights' type, with Q8_0 falling back to
/// F16 for a row that is not whole blocks (the converter's quantiser refuses it).
fn converter_type(t: &CanonicalTensor, weights: DTypeId) -> DTypeId {
    if keeps_f32(&t.name, t.shape.len()) {
        return DTypeId::Float32;
    }
    if weights == DTypeId::GgmlQ8_0 && !t.shape.last().is_some_and(|&n| n % 32 == 0) {
        return DTypeId::Float16;
    }
    weights
}

/// The roles whose `.weight` the converter keeps F32 whatever the outtype (router gates, position embeddings,
/// convolution kernels, ...), each with or without a `blk.N.` prefix.
const F32_ROLES: [&str; 23] = [
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
    "position_embd",
    "token_types",
    "ssm_conv1d",
    "shortconv.conv",
    "time_mix_first",
    "time_mix_w1",
    "time_mix_w2",
    "time_mix_decay_w1",
    "time_mix_decay_w2",
    "time_mix_lerp_fused",
    "posnet.norm1",
    "posnet.norm2",
    "v.position_embd",
    "a.position_embd",
    "altup_correct_coef",
    "altup_predict_coef",
    "ssm_conv1d_q",
    "ssm_conv1d_k",
    "ssm_conv1d_v",
    "indexer.proj",
    "ssm_conv1d",
];

/// Whether the converter writes a tensor F32 whatever the outtype: a vector or scalar, a norm weight (a name ending in
/// `_norm.weight`), anything that is not a `.weight`, `.lora_a` or `.lora_b` (biases, scales, rope_freqs), and the
/// weights of [`F32_ROLES`].
fn keeps_f32(name: &str, rank: usize) -> bool {
    if rank <= 1 || name.ends_with("_norm.weight") {
        return true;
    }
    let Some(stem) = name.strip_suffix(".weight") else {
        return !(name.ends_with(".lora_a") || name.ends_with(".lora_b"));
    };
    // blk.N.role, or a role without a block; posnet.N.norm1 is posnet.norm1 with its block in the middle.
    let role = match stem.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((n, role)) if n.bytes().all(|b| b.is_ascii_digit()) => role.to_string(),
        _ => match stem.strip_prefix("posnet.").and_then(|r| r.split_once('.')) {
            Some((n, rest)) if n.bytes().all(|b| b.is_ascii_digit()) => format!("posnet.{rest}"),
            _ => stem.to_string(),
        },
    };
    F32_ROLES.contains(&role.as_str())
}

/// The file's keys: general.architecture, type and name; the checkpoint's {arch}.* keys (with the ones the converter
/// adds that tenslib's loader does not read); general.file_type and quantization_version; the sampling defaults; and
/// the tokenizer keys.
fn file_metadata(dir: &HfDirectory, checkpoint: &HfCheckpoint, file_type: Option<u32>) -> Result<Metadata> {
    let source = &checkpoint.file.metadata;
    let mut m = Metadata::new();
    if let Some(arch) = source.get("general.architecture") {
        m.insert("general.architecture".into(), arch.clone());
    }
    m.insert("general.type".into(), TypedValue::String("model".into()));
    // The directory's name, without a store's "@revision".
    let name = dir.root.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let name = name.split_once('@').map_or(name, |(n, _)| n);
    m.insert("general.name".into(), TypedValue::String(name.to_string()));
    // The tokenizer keys come from the vocabulary below, but for the suppressed tokens, which gemma4_unified's
    // set_gguf_parameters writes beside its other keys (from generation_config.json).
    let kept = |k: &str| {
        (!k.starts_with("tokenizer.") || k == "tokenizer.ggml.suppress_tokens") && k != "general.architecture"
    };
    for (key, value) in source.iter().filter(|(k, _)| kept(k)) {
        m.insert(key.to_string(), value.clone());
    }
    // SmolLM3: the blocks with RoPE (config.json no_rope_layers, 1 = RoPE), which tenslib's loader computes itself.
    // UPSTREAM llama.cpp f6d944f6d5d3 conversion/base.py TextModel.set_gguf_parameters (no_rope_layers)
    if source.get("general.architecture").and_then(TypedValue::as_str) == Some("smollm3")
        && let Some(layers) = dir.config.get("no_rope_layers").and_then(Value::as_array)
    {
        let pattern: Vec<bool> = layers.iter().map(|v| v.as_i64().unwrap_or(1) != 0).collect();
        m.insert("smollm3.attention.rope_pattern".into(), TypedValue::Array(ArrayValue::Bool(pattern)));
    }
    if let Some(ft) = file_type {
        m.insert("general.file_type".into(), TypedValue::U32(ft));
    }
    m.insert("general.quantization_version".into(), TypedValue::U32(2));
    for (key, value) in sampling_keys(&dir.root)?.iter() {
        m.insert(key.to_string(), value.clone());
    }
    // The tokenizer keys; the checkpoint's own (a reranker's template) are among them.
    for (key, value) in tokenizer_keys(dir)?.iter() {
        m.insert(key.to_string(), value.clone());
    }
    Ok(m)
}

/// general.sampling.* from generation_config.json: each written when its field is present and not null; none when the
/// file is missing or not an object.
// UPSTREAM llama.cpp f6d944f6d5d3 gguf-py/gguf/metadata.py Metadata.load (generation_config.json)
fn sampling_keys(root: &Path) -> Result<Metadata> {
    let mut m = Metadata::new();
    let path = root.join("generation_config.json");
    if !path.is_file() {
        return Ok(m);
    }
    let Ok(config) = crate::formats::hf_dir::read_json(&path, 1 << 20) else { return Ok(m) };
    let Some(config) = config.as_object() else { return Ok(m) };
    enum Kind {
        Text,
        Int,
        Float,
    }
    let fields: [(&str, &[&str], Kind); 12] = [
        ("sequence", &["sequence"], Kind::Text),
        ("top_k", &["top_k"], Kind::Int),
        ("top_p", &["top_p"], Kind::Float),
        ("min_p", &["min_p"], Kind::Float),
        ("xtc_probability", &["xtc_probability"], Kind::Float),
        ("xtc_threshold", &["xtc_threshold"], Kind::Float),
        ("temp", &["temperature"], Kind::Float),
        ("penalty_last_n", &["penalty_last_n"], Kind::Int),
        ("penalty_repeat", &["penalty_repeat", "repetition_penalty"], Kind::Float),
        ("mirostat", &["mirostat"], Kind::Int),
        ("mirostat_tau", &["mirostat_tau"], Kind::Float),
        ("mirostat_eta", &["mirostat_eta"], Kind::Float),
    ];
    for (key, names, kind) in fields {
        let Some(value) = names.iter().find_map(|n| config.get(*n).filter(|v| !v.is_null())) else { continue };
        let typed = match kind {
            Kind::Text => value.as_str().map(|s| TypedValue::String(s.to_string())),
            Kind::Int => value.as_i64().and_then(|v| i32::try_from(v).ok()).map(TypedValue::I32),
            Kind::Float => value.as_f64().map(|v| TypedValue::F32(v as f32)),
        };
        if let Some(typed) = typed {
            m.insert(format!("general.sampling.{key}"), typed);
        }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_descriptive_keys_may_be_added() {
        // Refused before the directory is read, so no model is needed: a key that would change how the file is read.
        let plan = TypePlan::Converter(OutType::F16);
        for key in ["general.architecture", "general.file_type", "tokenizer.ggml.bos_token_id"] {
            let keys = [(key.to_string(), TypedValue::String("x".into()))];
            let err = convert_with_keys(Path::new("/nonexistent"), Path::new("/nonexistent.gguf"), &plan, None, &keys);
            assert!(matches!(err, Err(Error::Unsupported { .. })), "{key} was accepted");
        }
        // A descriptive key passes the check and fails only on the missing directory.
        let keys = [("general.license".to_string(), TypedValue::String("apache-2.0".into()))];
        let err = convert_with_keys(Path::new("/nonexistent"), Path::new("/nonexistent.gguf"), &plan, None, &keys);
        assert!(!matches!(err, Err(Error::Unsupported { ref detail, .. }) if detail.contains("descriptive")));
    }

    #[test]
    fn the_tensors_the_converter_keeps_f32() {
        for (name, rank, f32) in [
            ("token_embd.weight", 2, false),
            ("blk.0.attn_q.weight", 2, false),
            ("blk.0.attn_norm.weight", 1, true),
            ("blk.0.attn_q_norm.weight", 2, true),
            ("blk.0.attn_q.bias", 2, true),
            ("rope_freqs.weight", 1, true),
            ("blk.3.ffn_gate_inp.weight", 2, true),
            ("blk.3.ffn_gate_inp_shexp.weight", 2, true),
            ("blk.12.shortconv.conv.weight", 3, true),
            ("blk.1.ssm_conv1d.weight", 3, true),
            ("posnet.2.norm1.weight", 2, true),
            ("blk.0.attn_q.lora_a", 2, false),
            ("blk.0.ffn_down_exps.weight", 3, false),
            ("blkx.0.ffn_gate_inp.weight", 2, false),
        ] {
            assert_eq!(keeps_f32(name, rank), f32, "{name}");
        }
    }

    #[test]
    fn auto_takes_the_first_half_precision_matrix() {
        let tensor = |name: &str, dtype: DTypeId, shape: Vec<u64>| CanonicalTensor {
            name: name.into(),
            dtype,
            shape,
            data: crate::canonical::TensorData::from_bytes(&[]).unwrap(),
            attrs: Metadata::new(),
        };
        let f32_matrix = tensor("a", DTypeId::Float32, vec![2, 2]);
        let bf16_vector = tensor("b", DTypeId::Bfloat16, vec![4]);
        let bf16_matrix = tensor("c", DTypeId::Bfloat16, vec![2, 2]);
        let f16_matrix = tensor("d", DTypeId::Float16, vec![2, 2]);
        let pick = |ts: Vec<CanonicalTensor>| outtype_format(OutType::Auto, &ts.iter().collect::<Vec<_>>());
        assert_eq!(pick(vec![f32_matrix.clone(), bf16_vector.clone(), bf16_matrix.clone()]), (DTypeId::Bfloat16, 32));
        assert_eq!(pick(vec![f16_matrix, bf16_matrix]), (DTypeId::Float16, 1));
        assert_eq!(pick(vec![f32_matrix, bf16_vector]), (DTypeId::Float16, 1));
        // Q8_0 falls back to F16 for a row that is not whole blocks.
        assert_eq!(
            converter_type(&tensor("x.weight", DTypeId::Bfloat16, vec![4, 48]), DTypeId::GgmlQ8_0),
            DTypeId::Float16
        );
        assert_eq!(
            converter_type(&tensor("x.weight", DTypeId::Bfloat16, vec![4, 64]), DTypeId::GgmlQ8_0),
            DTypeId::GgmlQ8_0
        );
    }

    #[test]
    fn a_format_that_does_not_fit_a_row_falls_back() {
        assert_eq!(fitting_type(DTypeId::GgmlQ4K, 4096), DTypeId::GgmlQ4K);
        assert_eq!(fitting_type(DTypeId::GgmlQ4K, 576), DTypeId::GgmlQ5_0);
        assert_eq!(fitting_type(DTypeId::GgmlQ5K, 576), DTypeId::GgmlQ5_1);
        assert_eq!(fitting_type(DTypeId::GgmlQ6K, 640), DTypeId::GgmlQ8_0);
        assert_eq!(fitting_type(DTypeId::GgmlQ3K, 640), DTypeId::GgmlQ4_0);
        assert_eq!(fitting_type(DTypeId::GgmlIq4Xs, 576), DTypeId::GgmlIq4Nl);
        assert_eq!(fitting_type(DTypeId::GgmlQ4K, 100), DTypeId::Float16);
        assert_eq!(fitting_type(DTypeId::GgmlQ8_0, 100), DTypeId::Float16);
    }

    #[test]
    fn a_recipe_gives_each_tensor_its_format() {
        let r = Recipe::parse(
            "# a mix\ndefault = Q8_0\nffn_down @ 0-1, 4 = Q4_K\nffn_down = Q5_K\nattn_v = q6_k\ntoken_embd = IQ4_XS\n",
        )
        .unwrap();
        let m = [4096u64, 4096];
        assert_eq!(r.format_for("blk.0.ffn_down.weight", &m), DTypeId::GgmlQ4K);
        assert_eq!(r.format_for("blk.4.ffn_down.weight", &m), DTypeId::GgmlQ4K);
        assert_eq!(r.format_for("blk.2.ffn_down.weight", &m), DTypeId::GgmlQ5K);
        assert_eq!(r.format_for("blk.9.attn_v.weight", &m), DTypeId::GgmlQ6K);
        assert_eq!(r.format_for("token_embd.weight", &m), DTypeId::GgmlIq4Xs);
        assert_eq!(r.format_for("blk.0.attn_q.weight", &m), DTypeId::GgmlQ8_0);
        // A block rule does not match a tensor outside the blocks; a row that does not fit falls back.
        assert_eq!(r.format_for("ffn_down.weight", &m), DTypeId::GgmlQ5K);
        assert_eq!(r.format_for("blk.0.ffn_down.weight", &[2048, 576]), DTypeId::GgmlQ5_0);
        // The file type, by llama_ftype's name with or without MOSTLY_; none unless named.
        assert_eq!(r.file_type(), None);
        assert_eq!(Recipe::parse("file_type = Q4_K_M").unwrap().file_type(), Some(15));
        assert_eq!(Recipe::parse("file_type = mostly_q4_0").unwrap().file_type(), Some(2));
        assert_eq!(Recipe::parse("file_type = ALL_F32").unwrap().file_type(), Some(0));
        for bad in [
            "attn_q",
            "attn_q = Q9_K",
            "attn_q @ x = Q4_K",
            "attn_q @ 5-2 = Q4_K",
            "blk.0.attn_q* = Q4_K",
            "file_type = Q9_K_M",
        ] {
            assert!(Recipe::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn sampling_defaults_from_generation_config() {
        let dir = std::env::temp_dir().join(format!("tenslib-convert-sampling-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("generation_config.json"),
            r#"{"temperature": 0.6, "top_k": 20, "top_p": null, "repetition_penalty": 1.1, "do_sample": true}"#,
        )
        .unwrap();
        let m = sampling_keys(&dir).unwrap();
        assert_eq!(m.get("general.sampling.temp"), Some(&TypedValue::F32(0.6)));
        assert_eq!(m.get("general.sampling.top_k"), Some(&TypedValue::I32(20)));
        assert_eq!(m.get("general.sampling.penalty_repeat"), Some(&TypedValue::F32(1.1)));
        assert!(m.get("general.sampling.top_p").is_none());
        assert_eq!(m.len(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
