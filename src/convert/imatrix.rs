//! # Importance matrices
//!
//! An importance matrix says, for each column of each weight matrix of a model, how large the values that column
//! multiplies were on some text: llama.cpp's `llama-imatrix` sums the squares of each matrix product's inputs. The
//! quantisers with an importance matrix (tensmath's `quantize_weighted_into`) weigh each value's rounding error by it.
//! This module reads the two file forms llama-imatrix writes and gives each tensor its weights, as llama-quantize does.
//!
//! ```text
//!   imatrix.gguf (general.type "imatrix"):  W.in_sum2 [ne0, n_mat], W.counts [1, n_mat], W.in_sum, W.stats
//!   imatrix.dat (the older form):           int32 entries; each: name, ncall, nval, nval floats; chunks, dataset
//!        |
//!        v  ImportanceMatrix::read
//!   W -> in_sum2 / count for each of its matrices (1 where a matrix was never counted), float32
//!        |
//!        v  weights_for(W's name, its shape)
//!   ne0 weights for each matrix (expert) of W, or none
//! ```
//!
//! ## Not done here
//!
//! - Computing a matrix from a model's own pass (llama-imatrix's work).
//! - llama-quantize's `--include-weights`, `--exclude-weights` and `--prune-layers`.

// UPSTREAM llama.cpp a9d9b7e28652 common/imatrix-loader.cpp (common_imatrix_load, common_imatrix_load_legacy),
// tools/quantize/quantize.cpp (load_imatrix, prepare_imatrix), src/llama-quant.cpp: the forms and how a tensor's
// weights are found, which the functions below follow.

use std::collections::BTreeMap;
use std::path::Path;

use crate::canonical::TypedValue;
use crate::dtype::DTypeId;
use crate::error::{Error, Result};
use crate::formats::policy::ReadOptions;

/// An importance matrix: for each weight tensor it covers, the weights of its columns, `ne0` for each of its matrices
/// (experts) in order.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportanceMatrix {
    values: BTreeMap<String, Vec<f32>>,
    /// The texts it was computed from (the GGUF form's `imatrix.datasets`; the `.dat` form's one name, if any).
    pub datasets: Vec<String>,
    /// The number of chunks of text it was computed from, where the file says.
    pub chunks: Option<u64>,
}

/// One tensor of an entry: its number format and values.
type Part = (DTypeId, Vec<f32>);

fn malformed(path: &Path, detail: String) -> Error {
    Error::Malformed { path: path.to_path_buf(), format: "imatrix", detail }
}

impl ImportanceMatrix {
    /// Reads an importance-matrix file: GGUF (it starts with "GGUF"), else the older `.dat` form.
    ///
    /// # Errors
    ///
    /// [`Error::Io`] if it cannot be read; [`Error::Malformed`] where llama-quantize refuses the file: a GGUF matrix
    /// without its `imatrix.datasets`, `imatrix.chunk_count` and `imatrix.chunk_size` keys, an entry without both sums
    /// and counts in F32, sums of another size than `in_sum2`'s, a `.dat` file that ends early or holds no entry, or a
    /// value that is not finite.
    pub fn read(path: &Path) -> Result<ImportanceMatrix> {
        let bytes = std::fs::read(path).map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        let m = if bytes.starts_with(b"GGUF") { Self::read_gguf(path)? } else { Self::read_dat(path, &bytes)? };
        if let Some((name, _)) = m.values.iter().find(|(_, v)| v.iter().any(|x| !x.is_finite())) {
            return Err(malformed(path, format!("the entry {name} holds a value that is not finite")));
        }
        Ok(m)
    }

    fn read_gguf(path: &Path) -> Result<ImportanceMatrix> {
        let file = crate::formats::gguf::read_file(path, &ReadOptions::default())?;
        for key in ["imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size"] {
            if file.metadata.get(key).is_none() {
                return Err(malformed(path, format!("missing imatrix metadata ({key})")));
            }
        }
        // name -> (in_sum, in_sum2, counts), each (type, values); a tensor name's suffix tested in the reader's order.
        let mut groups: BTreeMap<String, [Option<Part>; 3]> = BTreeMap::new();
        for t in &file.tensors {
            let slot = [".in_sum", ".in_sum2", ".counts", ".stats"]
                .iter()
                .position(|s| t.name.ends_with(s) && t.name.len() > s.len())
                .map(|k| (k, &t.name[..t.name.len() - [".in_sum", ".in_sum2", ".counts", ".stats"][k].len()]));
            let Some((k, base)) = slot else { continue };
            if k == 3 {
                continue;
            }
            let values = if t.dtype == DTypeId::Float32 {
                t.data.bytes()?.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
            } else {
                Vec::new()
            };
            groups.entry(base.to_string()).or_default()[k] = Some((t.dtype, values));
        }
        let mut values = BTreeMap::new();
        for (name, [s1, s2, c]) in groups {
            let (Some(s2), Some(c)) = (s2, c) else {
                return Err(malformed(path, format!("mismatched sums and counts for {name}")));
            };
            if s1.as_ref().is_some_and(|s1| s1.1.len() != s2.1.len()) {
                return Err(malformed(path, format!("mismatched sums and counts for {name}")));
            }
            if s2.0 != DTypeId::Float32 || c.0 != DTypeId::Float32 {
                return Err(malformed(path, format!("sums and counts for {name} must be F32")));
            }
            // Counts are whole numbers stored as floats, rounded as C's lround rounds.
            let counts: Vec<i64> = c.1.iter().map(|v| v.round() as i64).collect();
            if counts.is_empty() || s2.1.is_empty() {
                continue;
            }
            let ne0 = s2.1.len() / counts.len();
            let mut v = Vec::with_capacity(s2.1.len());
            for (j, &count) in counts.iter().enumerate() {
                let cf = count as f32;
                if cf > 0.0 {
                    v.extend(s2.1[j * ne0..(j + 1) * ne0].iter().map(|&s| s / cf));
                } else {
                    v.extend(std::iter::repeat_n(1.0f32, ne0));
                }
            }
            values.insert(name, v);
        }
        let datasets = match file.metadata.get("imatrix.datasets") {
            Some(TypedValue::Array(crate::canonical::ArrayValue::String(d))) => d.clone(),
            _ => Vec::new(),
        };
        let chunks = file.metadata.get("imatrix.chunk_count").and_then(TypedValue::as_u64);
        Ok(ImportanceMatrix { values, datasets, chunks })
    }

    fn read_dat(path: &Path, b: &[u8]) -> Result<ImportanceMatrix> {
        let short = || malformed(path, "the file ends early".into());
        let i32_at = |o: usize| -> Result<i32> {
            b.get(o..o + 4).map(|s| i32::from_le_bytes(s.try_into().expect("four bytes"))).ok_or_else(short)
        };
        let n = i32_at(0)?;
        if n < 1 {
            return Err(malformed(path, "no data".into()));
        }
        let mut o = 4;
        let mut values = BTreeMap::new();
        for _ in 0..n {
            let len = usize::try_from(i32_at(o)?).map_err(|_| short())?;
            let raw = b.get(o + 4..o + 4 + len).ok_or_else(short)?;
            let name = String::from_utf8_lossy(raw.split(|&c| c == 0).next().unwrap_or(raw)).into_owned();
            o += 4 + len;
            let ncall = i32_at(o)?;
            let nval = i32_at(o + 4)?;
            o += 8;
            if nval < 1 {
                return Err(malformed(path, format!("no values for {name}")));
            }
            let nval = nval as usize;
            let raw = b.get(o..o + 4 * nval).ok_or_else(short)?;
            o += 4 * nval;
            let sums = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c));
            // value / ncall, the value itself when ncall is 0.
            let v: Vec<f32> = if ncall > 0 { sums.map(|s| s / ncall as f32).collect() } else { sums.collect() };
            values.insert(name, v);
        }
        let (mut chunks, mut datasets) = (None, Vec::new());
        if o < b.len() {
            chunks = i32_at(o).ok().and_then(|c| u64::try_from(c).ok());
            o += 4;
            if let Ok(len) = i32_at(o)
                && len > 0
                && let Some(raw) = b.get(o + 4..o + 4 + len as usize)
            {
                datasets.push(String::from_utf8_lossy(raw).into_owned());
            }
        }
        Ok(ImportanceMatrix { values, datasets, chunks })
    }

    /// The number of tensors it covers.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether it covers no tensor.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The weights for the tensor `name` of `shape` (outermost first: rows last but one): its entry, which must hold
    /// one weight a column for each of its matrices (`ne0 * ne2 * ne3` values: an expert tensor's matrices are its
    /// experts), or `None` where it has none. Row `r` of the tensor, counted across its matrices, takes the `ne0`
    /// weights of matrix `r / ne1`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for an entry of another size (llama-quantize stops there), except for
    /// `token_embd.weight`, which then gets none.
    pub fn weights_for(&self, name: &str, shape: &[u64]) -> Result<Option<&[f32]>> {
        let Some(v) = self.values.get(name) else { return Ok(None) };
        let ne: Vec<u64> = shape.iter().rev().copied().collect();
        let dim = |i: usize| ne.get(i).copied().unwrap_or(1);
        let want = dim(0) * dim(2) * dim(3);
        if v.len() as u64 == want {
            return Ok(Some(v));
        }
        if name == "token_embd.weight" {
            return Ok(None);
        }
        Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("the importance matrix holds {} values for {name}, which needs {want}", v.len()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{ArrayValue, Metadata};
    use crate::formats::gguf_write::{GgufWriter, Layout, TensorEntry};

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("tenslib-imatrix-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("imatrix.gguf")
    }

    /// A GGUF matrix: blk.0.ffn_up.weight with one matrix of 4 columns counted 2 times, an expert tensor with two
    /// matrices of 2 columns (the second never counted), and stats that are not used.
    fn gguf(path: &std::path::Path, with_metadata: bool) {
        let mut m = Metadata::new();
        m.insert("general.type".into(), TypedValue::String("imatrix".into()));
        if with_metadata {
            m.insert("imatrix.datasets".into(), TypedValue::Array(ArrayValue::String(vec!["calibration.txt".into()])));
            m.insert("imatrix.chunk_count".into(), TypedValue::U32(7));
            m.insert("imatrix.chunk_size".into(), TypedValue::U32(512));
        }
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            ("blk.0.ffn_up.weight.in_sum2", vec![1, 4], vec![2.0, 4.0, 6.0, 8.0]),
            ("blk.0.ffn_up.weight.counts", vec![1, 1], vec![2.0]),
            ("blk.0.ffn_up.weight.stats", vec![12], vec![0.0; 12]),
            ("blk.0.ffn_up_exps.weight.in_sum2", vec![2, 2], vec![3.0, 6.0, 5.0, 5.0]),
            ("blk.0.ffn_up_exps.weight.counts", vec![2, 1], vec![3.0, 0.0]),
        ];
        let entries: Vec<TensorEntry> = tensors
            .iter()
            .map(|(n, s, _)| TensorEntry { name: n.to_string(), dtype: DTypeId::Float32, shape: s.clone() })
            .collect();
        let w = GgufWriter::create(path, Layout::new(&m, &entries).unwrap()).unwrap();
        for (i, (_, _, v)) in tensors.iter().enumerate() {
            w.write_tensor(i, &f32s(v)).unwrap();
        }
        w.finish().unwrap();
    }

    #[test]
    fn a_gguf_matrix_gives_each_tensor_its_weights() {
        let path = temp("gguf");
        gguf(&path, true);
        let m = ImportanceMatrix::read(&path).unwrap();
        assert_eq!((m.len(), m.chunks, m.datasets.as_slice()), (2, Some(7), &["calibration.txt".to_string()][..]));
        // Sums over counts; an expert never counted gets 1s.
        assert_eq!(m.weights_for("blk.0.ffn_up.weight", &[16, 4]).unwrap(), Some(&[1.0f32, 2.0, 3.0, 4.0][..]));
        assert_eq!(m.weights_for("blk.0.ffn_up_exps.weight", &[2, 8, 2]).unwrap(), Some(&[1.0f32, 2.0, 1.0, 1.0][..]));
        assert_eq!(m.weights_for("blk.0.ffn_down.weight", &[4, 16]).unwrap(), None);
        // Another size refuses, except for token_embd.
        assert!(m.weights_for("blk.0.ffn_up.weight", &[16, 8]).is_err());
        let path = temp("nokeys");
        gguf(&path, false);
        assert!(matches!(ImportanceMatrix::read(&path), Err(Error::Malformed { .. })));
    }

    #[test]
    fn the_older_form() {
        let mut b = Vec::new();
        b.extend(1i32.to_le_bytes());
        let name = b"output.weight";
        b.extend((name.len() as i32).to_le_bytes());
        b.extend(name);
        b.extend(4i32.to_le_bytes()); // ncall
        b.extend(2i32.to_le_bytes()); // nval
        b.extend(8.0f32.to_le_bytes());
        b.extend(2.0f32.to_le_bytes());
        b.extend(10i32.to_le_bytes()); // chunks
        b.extend(3i32.to_le_bytes());
        b.extend(b"txt");
        let path = temp("dat").with_extension("dat");
        std::fs::write(&path, &b).unwrap();
        let m = ImportanceMatrix::read(&path).unwrap();
        assert_eq!(m.weights_for("output.weight", &[5, 2]).unwrap(), Some(&[2.0f32, 0.5][..]));
        assert_eq!((m.chunks, m.datasets.as_slice()), (Some(10), &["txt".to_string()][..]));
        std::fs::write(&path, &b[..10]).unwrap();
        assert!(ImportanceMatrix::read(&path).is_err());
    }
}
