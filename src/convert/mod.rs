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
//! mixes of number formats are made.
//!
//! One tensor is read, renamed, converted and written at a time (a mixture's experts a block at a time, as they become
//! one tensor), its values spread over the thread pool: memory holds that tensor and its output, however large the
//! model. A [`Source`] may be given other values for its tensors, asked for as each is converted.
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

use std::collections::HashMap;
use std::path::Path;

pub mod imatrix;
pub mod presets;

use serde_json::Value;

use crate::canonical::{ArrayValue, CanonicalTensor, Metadata, TensorData, TypedValue};
use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::formats::gguf_write::{GgufWriter, Layout, TensorEntry};
use crate::formats::hf_dir::{HfDirectory, ShardedWeights};
use crate::formats::policy::ReadOptions;
use crate::model::hf_checkpoint::{HfCheckpoint, TensorRules, tokenizer_keys};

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
    /// How many tensors were written with each value corrected for the errors already made in its row, by the importance matrix's directions
    /// ([`imatrix::ImportanceMatrix::directions_for`]).
    pub corrected: usize,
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
    descriptive_only(out, keys)?;
    Source::open(dir)?.convert(out, plan, matrix, keys, None)
}

/// Refuses a key that is not a descriptive one ([`convert_with_keys`]).
fn descriptive_only(out: &Path, keys: &[(String, TypedValue)]) -> Result<()> {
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
    Ok(())
}

/// A Hugging Face directory opened for conversion, whose tensors' values may be changed as they are converted: a
/// merge of two models, or weights changed in some other way, written without saving a directory of its own in between.
///
/// [`convert`] and [`plan_file`] are this with nothing changed. The weights are mapped, not read, until they are
/// converted, a tensor at a time.
#[derive(Debug, Clone)]
pub struct Source {
    directory: HfDirectory,
    weights: ShardedWeights,
}

/// New values for a checkpoint's tensors, asked for as each is converted ([`Source::convert`]): given a tensor's
/// Hugging Face name, its values as float32, little-endian, in the tensor's own shape and order, or `None` to leave it as
/// it is.
pub type Change<'a> = dyn Fn(&str) -> Result<Option<TensorData>> + 'a;

/// A tensor whose format a plan chooses ([`Source::choices`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    /// Its GGUF name, as [`TypePlan::Each`]'s function is given it.
    pub name: String,
    /// The checkpoint's tensor it is made from; the first of them where several are joined (a mixture's experts, stacked
    /// into one tensor). `None` for a tensor made some other way.
    pub origin: Option<String>,
    /// Its dimensions, outermost first.
    pub shape: Vec<u64>,
    /// The format of its values as the checkpoint has them.
    pub stored: DTypeId,
}

/// The attribute a checkpoint's tensor carries its own name in, through the conversion to GGUF names.
const ORIGIN: &str = "tenslib.origin";

impl Source {
    /// Opens the directory `dir` and maps its weights.
    ///
    /// # Errors
    ///
    /// As [`HfDirectory::open`] and [`HfDirectory::read_weights`].
    pub fn open(dir: &Path) -> Result<Source> {
        let directory = HfDirectory::open(dir)?;
        let weights = directory.read_weights(&ReadOptions::default())?;
        Ok(Source { directory, weights })
    }

    /// Whether `values` can stand for those of `tensor` ([`Change`]).
    fn check_values(&self, tensor: &CanonicalTensor, values: &TensorData) -> Result<()> {
        let refused = |detail: String| Error::Unsupported { path: self.directory.root.clone(), detail };
        let name = &tensor.name;
        if values.len() as u64 != tensor.element_count() * 4 {
            return Err(refused(format!(
                "{name} holds {} values, and {} bytes of float32 were given",
                tensor.element_count(),
                values.len()
            )));
        }
        Ok(())
    }

    /// The tensors whose format a [`TypePlan::Each`] chooses, in the file's order, with the checkpoint's tensor each is
    /// made from: for a caller that chooses by the checkpoint's names. The others are written F32, or as the rules that
    /// stand over any plan say, whatever a plan would choose.
    ///
    /// # Errors
    ///
    /// As [`plan_file`].
    pub fn choices(&self) -> Result<Vec<Choice>> {
        let mut weights = self.weights.clone();
        for tensor in weights.files.iter_mut().flat_map(|f| &mut f.tensors) {
            tensor.attrs.insert(ORIGIN.into(), TypedValue::String(tensor.name.clone()));
        }
        let checkpoint = HfCheckpoint::load_weights_shapes(&self.directory, weights)?;
        let asked = std::sync::Mutex::new(std::collections::HashSet::new());
        let note = |name: &str, _: &[u64], stored: DTypeId| {
            asked.lock().unwrap_or_else(|p| p.into_inner()).insert(name.to_string());
            stored
        };
        let plan = TypePlan::Each { choose: &note, file_type: None };
        let (tensors, _, _) = prepare(&self.directory.root, &self.directory, &checkpoint, &plan)?;
        let asked = asked.into_inner().unwrap_or_else(|p| p.into_inner());
        let chosen = tensors.iter().filter(|t| asked.contains(&t.name));
        Ok(chosen
            .map(|t| Choice {
                name: t.name.clone(),
                origin: t.attrs.get(ORIGIN).and_then(TypedValue::as_str).map(str::to_string),
                shape: t.shape.clone(),
                stored: t.dtype,
            })
            .collect())
    }

    /// The file [`convert`](Self::convert) would write, as [`plan_file`].
    ///
    /// # Errors
    ///
    /// As [`plan_file`].
    pub fn plan(&self, plan: &TypePlan<'_>) -> Result<PlannedFile> {
        let checkpoint = HfCheckpoint::load_weights_shapes(&self.directory, self.weights.clone())?;
        let (tensors, targets, metadata) = prepare(&self.directory.root, &self.directory, &checkpoint, plan)?;
        let tensors = tensors.iter().zip(targets).map(|(t, d)| (t.name.clone(), t.shape.clone(), d)).collect();
        Ok(PlannedFile { metadata, tensors })
    }

    /// Writes the GGUF file `out`, as [`convert_with_keys`], with `change`'s values for the tensors it gives any for.
    ///
    /// `change` is called once for each of the checkpoint's tensors that goes into the file, just before that tensor
    /// (or the block's experts it is one of) is converted, and what it returns is dropped after: so a model whose every
    /// tensor changes needs no more memory than one of them. Tensors not stored as F32, F16 or BF16 are not asked about.
    ///
    /// # Errors
    ///
    /// As [`convert_with_keys`]; `change`'s own errors, and [`Error::Unsupported`] for a number of values that is not the
    /// tensor's.
    pub fn convert(
        &self,
        out: &Path,
        plan: &TypePlan<'_>,
        matrix: Option<(&imatrix::ImportanceMatrix, &Path)>,
        keys: &[(String, TypedValue)],
        change: Option<&Change<'_>>,
    ) -> Result<Converted> {
        descriptive_only(out, keys)?;
        write_file(self, out, plan, matrix, keys, change)
    }

    /// The tensors at `at` (file, index), with `change`'s values.
    fn some(&self, at: &[(usize, usize)], change: Option<&Change<'_>>) -> Result<Vec<CanonicalTensor>> {
        let mut tensors = Vec::with_capacity(at.len());
        for &(f, t) in at {
            let mut tensor = self.weights.files[f].tensors[t].clone();
            if let Some(change) = change
                && is_plain_float(tensor.dtype)
                && let Some(values) = change(&tensor.name)?
            {
                self.check_values(&tensor, &values)?;
                tensor.dtype = DTypeId::Float32;
                tensor.data = values;
            }
            tensors.push(tensor);
        }
        Ok(tensors)
    }

    /// The checkpoint cut into the smallest parts that can be converted on their own, for the tensors `planned` (in
    /// the file's order): a tensor by itself where its rules need no other, else the tensors of its block that do (a
    /// mixture's experts, which become one tensor), else the whole block. Worked out by applying the rules to the
    /// parts' shapes: the parts together give exactly the planned tensors, each once, or the whole checkpoint is one
    /// part.
    fn parts(&self, rules: &TensorRules, planned: &[&CanonicalTensor]) -> Result<Vec<Part>> {
        let index: HashMap<&str, usize> = planned.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();
        let mut claimed = vec![false; planned.len()];
        // What the rules give for some tensors, as places in `planned`: None where they fail or give another tensor
        // than the plan's. A tensor another part gives already is left to it (one computed from config.json, that the
        // rules add whatever they are given).
        let outputs = |at: &[(usize, usize)], claimed: &[bool]| -> Result<Option<Vec<usize>>> {
            let some: Vec<&CanonicalTensor> = at.iter().map(|&(f, t)| &self.weights.files[f].tensors[t]).collect();
            let Ok(given) = rules.apply_shapes(&some) else { return Ok(None) };
            let mut places = Vec::new();
            for t in &given {
                match index.get(t.name.as_str()) {
                    Some(&i) if planned[i].shape == t.shape && planned[i].dtype == t.dtype => {
                        if !claimed[i] {
                            places.push(i);
                        }
                    }
                    _ => return Ok(None),
                }
            }
            Ok(Some(places))
        };
        /// A block's tensors: all of them, those not converted alone, and whether any of those needs others.
        #[derive(Default)]
        struct Block {
            all: Vec<(usize, usize)>,
            left: Vec<(usize, usize)>,
            needs: bool,
        }
        let mut blocks: std::collections::BTreeMap<Option<u64>, Block> = Default::default();
        let mut parts = Vec::new();
        for (f, file) in self.weights.files.iter().enumerate() {
            for (t, tensor) in file.tensors.iter().enumerate() {
                let number = tensor.name.split('.').find_map(|p| p.parse::<u64>().ok());
                let block = blocks.entry(number).or_default();
                block.all.push((f, t));
                // An expert is not tried alone: it is one row of its block's, and Inkling-2's may go without a companion.
                let alone = if is_plain_float(tensor.dtype) && !tensor.name.contains("expert") {
                    outputs(&[(f, t)], &claimed)?
                } else {
                    None
                };
                match alone {
                    Some(places) if !places.is_empty() => {
                        places.iter().for_each(|&i| claimed[i] = true);
                        parts.push(Part { inputs: vec![(f, t)], outputs: places });
                    }
                    // Not in the file, but perhaps read with another tensor.
                    Some(_) => block.left.push((f, t)),
                    None => {
                        block.left.push((f, t));
                        block.needs = true;
                    }
                }
            }
        }
        let mut whole = false;
        for block in blocks.into_values().filter(|b| b.needs) {
            let found = match outputs(&block.left, &claimed)? {
                Some(places) => Some((block.left, places)),
                None => outputs(&block.all, &claimed)?.map(|places| (block.all, places)),
            };
            match found {
                Some((inputs, places)) => {
                    places.iter().for_each(|&i| claimed[i] = true);
                    parts.push(Part { inputs, outputs: places });
                }
                None => whole = true,
            }
        }
        let computed = |i: usize| COMPUTED.contains(&planned[i].name.as_str());
        if whole || (0..planned.len()).any(|i| !claimed[i] && !computed(i)) {
            log::info!("{}: converted whole, not by parts", self.directory.root.display());
            let inputs = self.weights.files.iter().enumerate();
            let inputs = inputs.flat_map(|(f, file)| (0..file.tensors.len()).map(move |t| (f, t))).collect();
            return Ok(vec![Part { inputs, outputs: (0..planned.len()).filter(|&i| !computed(i)).collect() }]);
        }
        parts.retain(|p| !p.outputs.is_empty());
        Ok(parts)
    }
}

/// Some of a checkpoint's tensors, and the places in the file's order of the tensors they give ([`Source::parts`]).
struct Part {
    inputs: Vec<(usize, usize)>,
    outputs: Vec<usize>,
}

/// Whether `dtype` is one of the number formats converted from: F32, F16 and BF16.
fn is_plain_float(dtype: DTypeId) -> bool {
    matches!(dtype, DTypeId::Float32 | DTypeId::Float16 | DTypeId::Bfloat16)
}

/// Works out the file for `checkpoint` and writes it ([`convert_with_keys`]).
fn write_file(
    source: &Source,
    out: &Path,
    plan: &TypePlan<'_>,
    matrix: Option<(&imatrix::ImportanceMatrix, &Path)>,
    keys: &[(String, TypedValue)],
    change: Option<&Change<'_>>,
) -> Result<Converted> {
    // The file is worked out from the tensors' shapes; the values are read part by part, as they are written.
    let directory = &source.directory;
    let dir = directory.root.as_path();
    let checkpoint = HfCheckpoint::load_weights_shapes(directory, source.weights.clone())?;
    let (tensors, targets, mut metadata) = prepare(dir, directory, &checkpoint, plan)?;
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
    let corrected = std::cell::Cell::new(0);
    let mut write = |i: usize, t: &CanonicalTensor| -> Result<()> {
        let target = targets[i];
        let source = t.data.bytes()?;
        if t.dtype == target {
            writer.write_tensor(i, source)?;
            return Ok(());
        }
        encoded.clear();
        encoded.resize(writer.layout().tensor_bytes(i) as usize, 0);
        let weights = match matrix {
            Some((m, _)) if crate::quant::can_quantize_weighted(target) => m.weights_for(&t.name, &t.shape)?,
            _ => None,
        };
        let directions = match matrix {
            Some((m, _)) if crate::quant::correct::can_quantize_corrected(target) => {
                m.directions_for(&t.name, &t.shape)?
            }
            _ => None,
        };
        corrected.set(corrected.get() + usize::from(directions.is_some()));
        convert_rows(t, source, target, weights, directions.as_ref(), &mut encoded)?;
        writer.write_tensor(i, &encoded)?;
        Ok(())
    };
    // The tensors computed from config.json, which no part gives.
    for (i, t) in tensors.iter().enumerate().filter(|(_, t)| COMPUTED.contains(&t.name.as_str())) {
        write(i, t)?;
    }
    let rules = TensorRules::new(directory)?;
    let parts = source.parts(&rules, tensors)?;
    for (p, part) in parts.iter().enumerate() {
        // The next part's pages are read from the file in the background while this one is converted.
        // DECISION: the pages of a converted tensor are kept in the page cache (no NotNeeded hint): converting one
        // model to several types in a row read it from disk each time when they were dropped (Qwen3-0.6B F16 a
        // second time: 13.1 s against 7.4 s).
        for &(f, t) in parts.get(p + 1).map_or(&[][..], |next| &next.inputs) {
            source.weights.files[f].tensors[t].data.advise(tensmem::mmap::AccessHint::WillNeed);
        }
        let some = source.some(&part.inputs, change)?;
        let given = rules.apply(&some.iter().collect::<Vec<_>>())?;
        for &i in &part.outputs {
            // The shapes were checked when the parts were made; changed values keep them.
            let t = given.iter().find(|t| t.name == tensors[i].name && t.shape == tensors[i].shape);
            let t = t.ok_or_else(|| Error::Unsupported {
                path: dir.to_path_buf(),
                detail: format!("{} was planned and not made", tensors[i].name),
            })?;
            write(i, t)?;
        }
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
    Ok(Converted { tensors: tensors.len(), bytes, formats, corrected: corrected.get() })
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
    if let Some(t) = tensors.iter().find(|t| !is_plain_float(t.dtype)) {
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
        if !is_plain_float(target)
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
    Source::open(dir)?.plan(plan)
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
/// edges. With `directions` (how the inputs of the tensor's one matrix move together) each value is corrected for the errors already made in its row
/// (`quantize_corrected_into`), rows being independent.
fn convert_rows(
    t: &CanonicalTensor,
    source: &[u8],
    target: DTypeId,
    weights: Option<&[f32]>,
    directions: Option<&crate::quant::correct::InputDirections>,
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
    // In eights, as rows are corrected (a matter of speed: their bytes do not depend on it).
    let rows_per_task = ((1 << 16) / row).next_multiple_of(8);
    let failure = std::sync::Mutex::new(None);
    crate::kernels::pool::global().for_each_chunk_mut(out, rows_per_task * out_row, |c, chunk| {
        let rows = chunk.len() / out_row;
        let first = c * rows_per_task;
        let input = &source[first * in_row..(first + rows) * in_row];
        let mut values = Vec::with_capacity(rows * row);
        let mut encoded = Vec::with_capacity(chunk.len());
        let done = crate::dtype::to_f32(t.dtype, input, &mut values).and_then(|()| match (directions, weights) {
            (Some(d), _) => crate::quant::correct::quantize_corrected_into(target, &values, d, &mut encoded),
            (None, None) => crate::dtype::from_f32(target, &values, &mut encoded),
            (None, Some(w)) => {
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

    /// A one-block Llama written into a new directory: BF16 weights of 64 values a row, a SentencePiece vocabulary of
    /// 32 pieces, no rotation of the rows by the converter but the one it always makes (Q and K).
    fn small_llama(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tenslib-convert-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
            "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "vocab_size": 32, "rms_norm_eps": 1e-5, "max_position_embeddings": 128, "rope_theta": 10000.0,
            "tie_word_embeddings": false}"#;
        std::fs::write(dir.join("config.json"), config).unwrap();
        // tokenizer.model: each piece is field 1 of the message, with its text (1), score (2) and type (3: 2 unknown,
        // 3 control, 1 normal).
        let mut model = Vec::new();
        for i in 0..32u8 {
            let text = match i {
                0 => "<unk>".to_string(),
                1 => "<s>".to_string(),
                2 => "</s>".to_string(),
                _ => char::from(b'a' + i - 3).to_string(),
            };
            let mut piece = vec![0x0a, text.len() as u8];
            piece.extend(text.as_bytes());
            piece.push(0x15);
            piece.extend((-f32::from(i)).to_le_bytes());
            piece.extend([0x18, [2, 3, 3].get(i as usize).copied().unwrap_or(1)]);
            model.extend([0x0a, piece.len() as u8]);
            model.extend(piece);
        }
        std::fs::write(dir.join("tokenizer.model"), model).unwrap();
        let block = "model.layers.0";
        let tensors: Vec<(String, Vec<usize>)> = [
            ("model.embed_tokens".to_string(), vec![32, 64]),
            ("lm_head".to_string(), vec![32, 64]),
            ("model.norm".to_string(), vec![64]),
            (format!("{block}.input_layernorm"), vec![64]),
            (format!("{block}.post_attention_layernorm"), vec![64]),
        ]
        .into_iter()
        .chain(
            ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
                .into_iter()
                .chain(["mlp.gate_proj", "mlp.down_proj", "mlp.up_proj"])
                .map(|n| (format!("{block}.{n}"), vec![64, 64])),
        )
        .collect();
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        let mut state = 1u32;
        for (name, shape) in tensors {
            let start = data.len();
            for _ in 0..shape.iter().product::<usize>() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let value = (state >> 8) as f32 / (1 << 24) as f32 - 0.5;
                data.extend(((value.to_bits() >> 16) as u16).to_le_bytes());
            }
            header.insert(
                format!("{name}.weight"),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        dir
    }

    /// A tensor's values as float32 bytes, each scaled.
    fn scaled(source: &Source, name: &str, by: f32) -> TensorData {
        let t = source.weights.tensor(name).unwrap();
        let mut values = Vec::new();
        crate::dtype::to_f32(t.dtype, t.data.bytes().unwrap(), &mut values).unwrap();
        let bytes: Vec<u8> = values.iter().flat_map(|v| (v * by).to_le_bytes()).collect();
        TensorData::from_bytes(&bytes).unwrap()
    }

    #[test]
    fn changed_values_are_converted_as_the_checkpoints_are() {
        let dir = small_llama("replace");
        let recipe = Recipe::parse("default = Q8_0\nattn_v = F16\ntoken_embd = Q4_0").unwrap();
        let choose = |name: &str, shape: &[u64], _: DTypeId| recipe.format_for(name, shape);
        let plan = TypePlan::Each { choose: &choose, file_type: None };
        let file = |change: Option<&Change<'_>>, name: &str| {
            let out = dir.join(name);
            let done = Source::open(&dir).unwrap().convert(&out, &plan, None, &[], change);
            done.map(|_| std::fs::read(&out).unwrap()).map_err(|e| (e.to_string(), out.exists()))
        };
        // Each tensor is converted alone.
        let source = Source::open(&dir).unwrap();
        let checkpoint = HfCheckpoint::load_weights_shapes(&source.directory, source.weights.clone()).unwrap();
        let planned: Vec<&CanonicalTensor> = checkpoint.file.tensors.iter().collect();
        let parts = source.parts(&TensorRules::new(&source.directory).unwrap(), &planned).unwrap();
        assert!(parts.len() == 12 && parts.iter().all(|p| p.inputs.len() == 1 && p.outputs.len() == 1));
        let as_it_is = file(None, "a.gguf").unwrap();
        // Every tensor given its own values, now F32: the same file, the rows of Q and K reordered included. Each is
        // asked for once.
        let asked = std::cell::RefCell::new(Vec::new());
        let same = |name: &str| {
            asked.borrow_mut().push(name.to_string());
            Ok(Some(scaled(&source, name, 1.0)))
        };
        assert!(file(Some(&same), "b.gguf").unwrap() == as_it_is, "the same values give the same file");
        let mut asked = asked.into_inner();
        let mut names: Vec<String> = source.weights.tensors().map(|t| t.name.clone()).collect();
        asked.sort();
        names.sort();
        assert_eq!(asked, names);
        // One tensor doubled: a file of the same size, with other bytes.
        let q = "model.layers.0.self_attn.q_proj.weight";
        let doubled = |name: &str| Ok((name == q).then(|| scaled(&source, q, 2.0)));
        let changed = file(Some(&doubled), "c.gguf").unwrap();
        assert!(changed.len() == as_it_is.len() && changed != as_it_is);
        // The wrong number of values, or the function's own error, ends the conversion and leaves no file.
        let short = |_: &str| Ok(Some(TensorData::from_bytes(&[0; 4]).unwrap()));
        let (error, left) = file(Some(&short), "d.gguf").unwrap_err();
        assert!(error.contains("4 bytes of float32") && !left, "{error}");
        let refuse = |_: &str| Err(Error::Unsupported { path: Default::default(), detail: "not this one".into() });
        let (error, left) = file(Some(&refuse), "e.gguf").unwrap_err();
        assert!(error.contains("not this one") && !left, "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A matrix with directions for the queries: the queries and the keys, whose inputs are the same, are written as tensmath's corrected rows, and a
    /// tensor of other inputs by the importance alone.
    #[test]
    fn directions_correct_the_tensors_of_their_inputs() {
        let dir = small_llama("directions");
        let weights: Vec<f32> = (0..64).map(|i| 0.5 + i as f32 / 16.0).collect();
        let column = |i: usize| [0.25f32, if i.is_multiple_of(2) { 0.75 } else { -0.5 }, 0.25];
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let halves: Vec<u8> =
            (0..64).flat_map(column).flat_map(|x| crate::dtype::f32_to_f16_bits(x).to_le_bytes()).collect();
        let doubled: Vec<f32> = weights.iter().map(|w| 2.0 * w).collect();
        let mut tensors: Vec<(String, DTypeId, Vec<u64>, Vec<u8>)> = Vec::new();
        for (name, sums) in [("attn_q", &weights), ("attn_k", &weights), ("ffn_up", &doubled)] {
            tensors.push((format!("blk.0.{name}.weight.in_sum2"), DTypeId::Float32, vec![1, 64], f32s(sums)));
            tensors.push((format!("blk.0.{name}.weight.counts"), DTypeId::Float32, vec![1, 1], f32s(&[1.0])));
        }
        tensors.push(("blk.0.attn_q.weight.in_directions".into(), DTypeId::Float16, vec![64, 3], halves));
        let mut keys = Metadata::new();
        keys.insert(
            "imatrix.datasets".into(),
            TypedValue::Array(crate::canonical::ArrayValue::String(vec!["t".into()])),
        );
        keys.insert("imatrix.chunk_count".into(), TypedValue::U32(1));
        keys.insert("imatrix.chunk_size".into(), TypedValue::U32(64));
        let entries: Vec<TensorEntry> = tensors
            .iter()
            .map(|(name, dtype, shape, _)| TensorEntry { name: name.clone(), dtype: *dtype, shape: shape.clone() })
            .collect();
        let path = dir.join("imatrix.gguf");
        let writer = GgufWriter::create(&path, Layout::new(&keys, &entries).unwrap()).unwrap();
        for (i, (.., bytes)) in tensors.iter().enumerate() {
            writer.write_tensor(i, bytes).unwrap();
        }
        writer.finish().unwrap();
        let matrix = imatrix::ImportanceMatrix::read(&path).unwrap();
        let recipe = Recipe::parse("default = IQ4_NL\nattn_k = Q2_0\nffn_up = Q2_0").unwrap();
        let choose = |name: &str, shape: &[u64], _: DTypeId| recipe.format_for(name, shape);
        let plan = TypePlan::Each { choose: &choose, file_type: None };
        let source = Source::open(&dir).unwrap();
        let out = dir.join("out.gguf");
        let done = source.convert(&out, &plan, Some((&matrix, &path)), &[], None).unwrap();
        assert_eq!(done.corrected, 2);
        // The values as the converter takes them (the rows of Q and K reordered), from a file of them all in F32.
        let whole = TypePlan::Each { choose: &|_, _, _| DTypeId::Float32, file_type: None };
        let plain = dir.join("plain.gguf");
        source.convert(&plain, &whole, None, &[], None).unwrap();
        let [got, values] =
            [&out, &plain].map(|p| crate::formats::gguf::read_file(p, &ReadOptions::default()).unwrap());
        let directions = matrix.directions_for("blk.0.attn_q.weight", &[64, 64]).unwrap().unwrap();
        for (name, dtype, corrected) in [
            ("blk.0.attn_q.weight", DTypeId::GgmlIq4Nl, true),
            ("blk.0.attn_k.weight", DTypeId::GgmlQ2_0, true),
            ("blk.0.ffn_up.weight", DTypeId::GgmlQ2_0, false),
        ] {
            let of = |file: &crate::canonical::CanonicalFile| {
                file.tensors.iter().find(|t| t.name == name).unwrap().data.bytes().unwrap().to_vec()
            };
            let x: Vec<f32> = of(&values).as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
            let mut want = Vec::new();
            if corrected {
                crate::quant::correct::quantize_corrected_into(dtype, &x, &directions, &mut want).unwrap();
            } else {
                crate::quant::quantize_weighted_into(dtype, &x, 64, &doubled, &mut want).unwrap();
            }
            assert_eq!(of(&got), want, "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_choices_name_the_checkpoints_tensors() {
        let dir = small_llama("choices");
        let choices = Source::open(&dir).unwrap().choices().unwrap();
        let of = |name: &str| choices.iter().find(|c| c.name == name);
        let v = of("blk.0.attn_v.weight").unwrap();
        assert_eq!(v.origin.as_deref(), Some("model.layers.0.self_attn.v_proj.weight"));
        assert_eq!((v.shape.as_slice(), v.stored), (&[64, 64][..], DTypeId::Bfloat16));
        assert_eq!(of("token_embd.weight").unwrap().origin.as_deref(), Some("model.embed_tokens.weight"));
        // The norms are written F32 whatever a plan says, so they are no choice.
        assert!(of("blk.0.attn_norm.weight").is_none());
        assert_eq!(choices.len(), 9);
        std::fs::remove_dir_all(&dir).unwrap();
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
