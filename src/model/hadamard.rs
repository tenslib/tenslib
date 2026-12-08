//! # Hadamard-folded files: the `prism.hadamard.*` keys
//!
//! A file with `prism.hadamard.version` stores the weights named in `weight_names` folded, and the `token_embd` of
//! `inverse_weight_names` latent (`kernels::hadamard` has the arithmetic). This module reads and checks the keys,
//! refusing the forms listed at [`Folding::read`], and gives each folded weight its input transform as the loader
//! reads it ([`Folding::attach`]). A folded model runs the CPU's pass, its matrix products on a GPU where they
//! fit (`Model::pass_on_cpu_only`, `session.rs`'s `place`).

// UPSTREAM llama.cpp a9d9b7e28652 src/llama-model.cpp llama_model_base::load_hparams_hadamard
// UPSTREAM llama.cpp a9d9b7e28652 src/llama-model.cpp llama_model_base::load_tensors_hadamard

use std::cell::RefCell;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use crate::canonical::{ArrayValue, Metadata, TypedValue};
use crate::error::{Error, Result};
use crate::kernels::Matrix;
use crate::kernels::hadamard::{Hadamard, InputTransform};

use super::config::{Architecture, ModelConfig};

/// The weight kinds a file may fold, besides `output.weight`.
const FOLDABLE: [&str; 19] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_qkv",
    "attn_gate",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_up_exps",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ssm_out",
    // lfm3's short convolutions (from llama.cpp a9d9b7e28652).
    "shortconv.in_proj",
    "shortconv.out_proj",
];

/// A folded file's transform, its folded weights, and which of them the loader has read.
#[derive(Debug)]
pub(super) struct Folding {
    hadamard: Arc<Hadamard>,
    weights: HashSet<String>,
    /// `token_embd` is latent (`inverse_weight_names`).
    latent_embd: bool,
    /// Version 2: no `output.weight`; the head is the latent `token_embd`, through the input transform.
    tied: bool,
    /// `gdn_v_grouped`: a GDN `ssm_out` reads its input in the grouped value-head order.
    gdn_grouped: bool,
    path: std::path::PathBuf,
    attached: RefCell<HashSet<String>>,
}

impl Folding {
    /// The folding of a file, or None when it has no `prism.hadamard.version` (no other `prism.hadamard` key is then
    /// read, apart from `tied_output`).
    ///
    /// # Errors
    ///
    /// Another version, transform, axis or sign mode; a block size that is not a power of two; malformed signs;
    /// weights outside its list; an inverse table other than `token_embd`; an architecture other than llama, qwen3,
    /// qwen3moe, qwen35, qwen35moe, qwen3next and lfm3; and a tied output that does not fit the version. tenslib also
    /// refuses folded experts, not yet run.
    pub(super) fn read(metadata: &Metadata, config: &ModelConfig, path: &Path) -> Result<Option<Folding>> {
        let get = |k: &str| metadata.get(&format!("prism.hadamard.{k}"));
        let malformed = |detail: String| Error::Malformed { path: path.to_path_buf(), format: "gguf", detail };
        let unsupported = |detail: String| Error::Unsupported { path: path.to_path_buf(), detail };
        let tied = get("tied_output").and_then(TypedValue::as_bool).unwrap_or(false);
        let Some(version) = get("version").map(|v| v.as_u64()) else {
            if tied {
                return Err(malformed("prism.hadamard.tied_output requires version 2".into()));
            }
            return Ok(None);
        };
        if !matches!(version, Some(1 | 2)) {
            return Err(unsupported(format!("unsupported prism.hadamard.version {:?}", get("version"))));
        }
        let version = version.expect("1 or 2");
        if (version == 2) != tied {
            return Err(malformed("prism.hadamard version 2 requires tied_output=true; version 1 forbids it".into()));
        }
        let string = |k: &str| get(k).and_then(TypedValue::as_str).unwrap_or("");
        let strings = |k: &str| -> Vec<String> {
            match get(k).and_then(TypedValue::as_array) {
                Some(ArrayValue::String(v)) => v.clone(),
                _ => Vec::new(),
            }
        };
        let ints = |k: &str| -> Option<Vec<i64>> {
            Some(match get(k).and_then(TypedValue::as_array)? {
                ArrayValue::I32(v) => v.iter().map(|&x| i64::from(x)).collect(),
                ArrayValue::I8(v) => v.iter().map(|&x| i64::from(x)).collect(),
                ArrayValue::I16(v) => v.iter().map(|&x| i64::from(x)).collect(),
                ArrayValue::I64(v) => v.clone(),
                ArrayValue::U32(v) => v.iter().map(|&x| i64::from(x)).collect(),
                _ => return None,
            })
        };
        let block = get("block_size").and_then(TypedValue::as_u64).unwrap_or(0) as usize;
        if !block.is_power_of_two() {
            return Err(malformed(format!("invalid prism.hadamard.block_size {block}")));
        }
        if string("transform") != "normalized-sylvester-walsh-hadamard" {
            return Err(unsupported(format!("unsupported prism.hadamard.transform {:?}", string("transform"))));
        }
        if string("axis") != "input-last-dimension" {
            return Err(unsupported(format!("unsupported prism.hadamard.axis {:?}", string("axis"))));
        }
        let signs = match string("sign_mode") {
            "identity" => None,
            "explicit" => {
                let widths = ints("sign_widths").unwrap_or_default();
                let values = ints("sign_values").unwrap_or_default();
                if widths.is_empty() {
                    return Err(malformed("prism.hadamard.sign_mode is explicit but sign_widths is empty".into()));
                }
                let mut table: Vec<(usize, Vec<f32>)> = Vec::new();
                let mut off = 0usize;
                for &width in &widths {
                    if width <= 0 || !(width as usize).is_multiple_of(block) || off + width as usize > values.len() {
                        return Err(malformed(format!("invalid prism.hadamard sign width {width}")));
                    }
                    let width = width as usize;
                    if table.iter().any(|(w, _)| *w == width) {
                        return Err(malformed(format!("duplicate prism.hadamard sign width {width}")));
                    }
                    let run = &values[off..off + width];
                    if run.iter().any(|&v| v != 1 && v != -1) {
                        return Err(malformed("prism.hadamard sign values must be +/-1".into()));
                    }
                    table.push((width, run.iter().map(|&v| v as f32).collect()));
                    off += width;
                }
                if off != values.len() {
                    return Err(malformed("prism.hadamard.sign_values length mismatch".into()));
                }
                Some(table)
            }
            other => return Err(unsupported(format!("unsupported prism.hadamard.sign_mode {other:?}"))),
        };
        let names = strings("weight_names");
        if names.is_empty() {
            return Err(malformed("prism.hadamard.weight_names is empty".into()));
        }
        // Only the architectures whose every folded weight goes through a matrix product that applies the transform
        // are accepted, as in llama.cpp; elsewhere a weight could be used without it.
        if !matches!(
            config.arch,
            Architecture::Llama
                | Architecture::Qwen3
                | Architecture::Qwen3Moe
                | Architecture::Qwen35
                | Architecture::Qwen35Moe
                | Architecture::Qwen3Next
                | Architecture::Lfm3
        ) {
            return Err(unsupported(format!(
                "prism.hadamard: arch '{}' is not verified to apply the activation transform to all folded weights",
                config.arch.name()
            )));
        }
        let mut weights = HashSet::new();
        for name in names {
            let kind = kind_of(&name);
            if name != "output.weight" && !kind.is_some_and(|k| FOLDABLE.contains(&k)) {
                return Err(unsupported(format!(
                    "prism.hadamard: weight '{name}' is not on a verified Hadamard-aware matmul path"
                )));
            }
            // DECISION: llama.cpp folds the experts too; no folded mixture has been run here (only dense models have
            // been checked), so they are refused until one is.
            if kind.is_some_and(|k| k.ends_with("_exps") || k.ends_with("_shexp")) {
                return Err(unsupported(format!(
                    "prism.hadamard: folded expert weights ('{name}') are not read by tenslib yet"
                )));
            }
            if !weights.insert(name.clone()) {
                return Err(malformed(format!("duplicate prism.hadamard weight {name}")));
            }
        }
        let mut latent_embd = false;
        for name in strings("inverse_weight_names") {
            if name != "token_embd.weight" {
                return Err(unsupported(format!(
                    "prism.hadamard: weight '{name}' is not a verified inverse-after-lookup table"
                )));
            }
            if weights.contains(&name) || latent_embd {
                return Err(malformed(format!("duplicate prism.hadamard inverse weight {name}")));
            }
            latent_embd = true;
        }
        if tied && !latent_embd {
            return Err(malformed("prism.hadamard.tied_output requires a latent token embedding".into()));
        }
        let gdn_grouped = get("gdn_v_grouped").and_then(TypedValue::as_bool).unwrap_or(false);
        Ok(Some(Folding {
            hadamard: Arc::new(Hadamard::new(block, signs)),
            weights,
            latent_embd,
            tied,
            gdn_grouped,
            path: path.to_path_buf(),
            attached: RefCell::default(),
        }))
    }

    /// `matrix`, read from tensor `name`, with its input transform when the file folds it, and with its rows
    /// latent when it is the latent `token_embd`.
    ///
    /// # Errors
    ///
    /// A block size that does not divide the weight's input width, no sign vector for that width,
    /// and a GDN `ssm_out` whose heads do not divide it.
    pub(super) fn attach(&self, name: &str, matrix: Matrix, config: &ModelConfig) -> Result<Matrix> {
        let mut matrix = matrix;
        if name == "token_embd.weight" && self.latent_embd {
            self.check_width(name, matrix.cols())?;
            matrix = matrix.with_latent_rows(Arc::clone(&self.hadamard));
        }
        if !self.weights.contains(name) {
            return Ok(matrix);
        }
        self.check_width(name, matrix.cols())?;
        let transform = match config.ssm {
            Some(ssm) if self.gdn_grouped && kind_of(name) == Some("ssm_out") => {
                InputTransform::grouped(Arc::clone(&self.hadamard), matrix.cols(), ssm.n_v_heads, ssm.n_k_heads)
                    .ok_or_else(|| Error::Malformed {
                        path: self.path.clone(),
                        format: "gguf",
                        detail: format!("prism.hadamard: bad GDN head geometry for {name}"),
                    })?
            }
            _ => InputTransform::new(Arc::clone(&self.hadamard)),
        };
        self.attached.borrow_mut().insert(name.to_string());
        Ok(matrix.with_input_transform(transform))
    }

    /// The head of a version 2 file: the latent `token_embd`, its products through the input transform. None for
    /// other files, whose tied head (if any) is `token_embd` as it is.
    pub(super) fn tied_head(&self, token_embd: &Matrix) -> Option<Matrix> {
        self.tied.then(|| token_embd.clone().with_input_transform(InputTransform::new(Arc::clone(&self.hadamard))))
    }

    /// Checks what the whole load decided: a version 1 file with a latent `token_embd` and no `output.weight` (a
    /// head that would be computed from latent rows), and every listed weight read ("prism.hadamard weight not
    /// found", for example the weights of an MTP block, which is not loaded).
    ///
    /// # Errors
    ///
    /// Those two.
    pub(super) fn check_complete(&self, has_output: bool) -> Result<()> {
        if self.latent_embd && !self.tied && !has_output {
            return Err(Error::Malformed {
                path: self.path.clone(),
                format: "gguf",
                detail: "a tied Hadamard output requires version 2 and tied_output=true".into(),
            });
        }
        if self.tied && has_output {
            return Err(Error::Malformed {
                path: self.path.clone(),
                format: "gguf",
                detail: "prism.hadamard.tied_output requires output.weight to be absent".into(),
            });
        }
        let attached = self.attached.borrow();
        let mut missing: Vec<&String> = self.weights.iter().filter(|w| !attached.contains(*w)).collect();
        missing.sort();
        if let Some(name) = missing.first() {
            return Err(Error::Unsupported {
                path: self.path.clone(),
                detail: format!("prism.hadamard weight not found: {name} (a folded weight this model does not read)"),
            });
        }
        Ok(())
    }

    fn check_width(&self, name: &str, width: usize) -> Result<()> {
        let detail = if !width.is_multiple_of(self.hadamard.block()) {
            format!(
                "prism.hadamard block size {} does not divide input dimension {width} for {name}",
                self.hadamard.block()
            )
        } else if !self.hadamard.has_signs_for(width) {
            format!("prism.hadamard has no sign vector for width {width} ({name})")
        } else {
            return Ok(());
        };
        Err(Error::Malformed { path: self.path.clone(), format: "gguf", detail })
    }
}

/// The kind of a layer's weight, `attn_q` for `blk.3.attn_q.weight`; None for other names.
fn kind_of(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("blk.")?;
    let (index, rest) = rest.split_once('.')?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.strip_suffix(".weight")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_are_read_as_llama_cpp_reads_them() {
        assert_eq!(kind_of("blk.12.ffn_down.weight"), Some("ffn_down"));
        assert_eq!(kind_of("blk.x.ffn_down.weight"), None);
        assert_eq!(kind_of("blk.1.ffn_down.bias"), None);
        assert_eq!(kind_of("output.weight"), None);
        assert_eq!(kind_of("blk.0.shortconv.in_proj.weight"), Some("shortconv.in_proj"));
    }
}
