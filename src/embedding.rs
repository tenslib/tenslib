//! # Embeddings: pooling and normalisation
//!
//! An embedding is one vector for a whole input: the hidden states after the final norm of the input's tokens
//! ([`crate::model::Model::forward_hidden`]), pooled into one, then normalised. This is what
//! `/v1/embeddings` answers:
//!
//! ```text
//!   tokens --model--> hidden state of each token --pool--> one vector --normalise--> the answer
//! ```

// UPSTREAM llama.cpp f6d944f6d5d3 common/common.cpp common_embd_normalize: the normalisation modes.

use crate::error::{Error, Result};

/// How a sequence's hidden states become one vector: the GGUF key `{arch}.pooling_type` (values 0 to 4, in
/// this order).
// UPSTREAM llama.cpp f6d944f6d5d3 include/llama.h enum llama_pooling_type: the values 0 to 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pooling {
    /// No pooling: a vector for every token. The OpenAI-style route refuses it, since it answers one vector per input.
    #[default]
    None,
    /// The mean over the sequence's tokens, each weighted 1 / n.
    Mean,
    /// The row of the token with the lowest position.
    Cls,
    /// The row of the token with the highest position (a decoder's, which has read everything).
    Last,
    /// cls (or last for a causal model) and then a classification head, giving scores: reranking.
    Rank,
}

impl Pooling {
    /// The pooling a GGUF file's `pooling_type` value names; `None` for a value outside 0 to 4.
    pub fn from_gguf(value: u64) -> Option<Self> {
        Some(match value {
            0 => Pooling::None,
            1 => Pooling::Mean,
            2 => Pooling::Cls,
            3 => Pooling::Last,
            4 => Pooling::Rank,
            _ => return None,
        })
    }

    /// The pooling a name stands for (`none`, `mean`, `cls`, `last`, `rank`); `None` for any other name.
    pub fn from_name(name: &str) -> Option<Self> {
        [Pooling::None, Pooling::Mean, Pooling::Cls, Pooling::Last, Pooling::Rank]
            .into_iter()
            .find(|p| p.name() == name)
    }

    /// Its name, as [`Pooling::from_name`] reads it.
    pub fn name(self) -> &'static str {
        match self {
            Pooling::None => "none",
            Pooling::Mean => "mean",
            Pooling::Cls => "cls",
            Pooling::Last => "last",
            Pooling::Rank => "rank",
        }
    }
}

/// What makes embeddings: a model that pools its hidden states into one vector for an input ([`crate::session::Session`]
/// for a decoder such as Qwen3-Embedding, [`crate::encoder::Encoder`] for BERT), so that a server serves either.
pub trait Embedder {
    /// How the model pools an input; [`Pooling::None`] for a model that gives no single vector.
    fn pooling(&self) -> Pooling;

    /// The tokens of `text` as an embedding input: special tokens added as the vocabulary says, special-token text
    /// parsed.
    ///
    /// # Errors
    ///
    /// Tokenizer errors.
    fn embedding_tokens(&self, text: &str) -> Result<Vec<u32>>;

    /// The most tokens an input may have.
    fn n_ctx(&self) -> usize;

    /// Scores each of `documents` against `query`, for reranking.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a model that does not rerank (the default), or one whose scores would not be the
    /// published model's (a file without the classification head the publisher trained, for instance).
    // UPSTREAM llama.cpp f6d944f6d5d3 tools/server/server-common.cpp format_prompt_rerank, format_response_rerank
    fn rerank(&mut self, _query: &str, _documents: &[String]) -> Result<Reranked> {
        Err(Error::Unsupported { path: Default::default(), detail: "this model does not rerank".into() })
    }

    /// Pools as `pooling` says in place of the model's own: for a file that does not say how.
    fn set_pooling(&mut self, pooling: Pooling);

    /// The embedding of `tokens`, normalised in mode `normalize` (see [`normalize`] for the modes).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a model that does not pool, for no tokens or too many, and model errors.
    fn embed(&mut self, tokens: &[u32], normalize: i32) -> Result<Vec<f32>>;
}

/// The scores of a query against some documents, and the tokens evaluated.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Reranked {
    /// One relevance score for each document, in the order given, as the model computes it (no sigmoid).
    pub scores: Vec<f32>,
    /// The tokens evaluated for all the pairs, special tokens included.
    pub tokens: usize,
}

/// The default normalisation mode (the Euclidean norm).
pub const DEFAULT_NORMALIZE: i32 = 2;

/// Normalises `vector` in mode `mode`.
///
/// The modes: -1 leaves the vector as it is; 0 scales it so that its largest absolute value is 32760 (within the
/// range of a 16-bit integer); 1 divides by the sum of absolute values; 2 (the default) by the Euclidean norm; a
/// larger p by the p-norm. The sum is kept in double precision (for 2, the squares are float32 products added in
/// double, then the square root taken), the vector is multiplied by 1 / sum, and a vector whose sum is 0 comes back
/// as zeros: no epsilon is added.
///
/// # Errors
///
/// [`Error::Unsupported`] for a mode below -1.
pub fn normalize(vector: &mut [f32], mode: i32) -> Result<()> {
    let sum: f64 = match mode {
        -1 => 1.0,
        0 => vector.iter().fold(0.0f64, |m, &v| m.max(f64::from(v.abs()))) / 32760.0,
        1 => vector.iter().map(|&v| f64::from(v.abs())).sum(),
        2 => vector.iter().map(|&v| f64::from(v * v)).sum::<f64>().sqrt(),
        p if p > 2 => {
            // tensmath's power (`math::pow64`), the same bits on every machine: a whole power is multiplications.
            let p = f64::from(p);
            crate::kernels::math::pow64(
                vector.iter().map(|&v| crate::kernels::math::pow64(f64::from(v.abs()), p)).sum::<f64>(),
                1.0 / p,
            )
        }
        other => {
            return Err(Error::Unsupported {
                path: Default::default(),
                detail: format!("embd_normalize {other} is not one of -1, 0, 1, 2 and the larger norms"),
            });
        }
    };
    let inverse = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in vector {
        *v = (f64::from(*v) * inverse) as f32;
    }
    Ok(())
}

/// Takes the first `n` values of `vector` and normalises them with the Euclidean norm: a shortened embedding
/// (matryoshka representation), for a model whose publisher documents it. The cut is made on the pooled vector, and
/// the normalisation is [`normalize`]'s Euclidean mode.
///
/// # Errors
///
/// [`Error::Unsupported`] for `n` of 0 or more than the vector holds.
pub fn shorten(vector: &mut Vec<f32>, n: usize) -> Result<()> {
    if n == 0 || n > vector.len() {
        return Err(Error::Unsupported {
            path: Default::default(),
            detail: format!("dimensions {n} is not from 1 to the vector's {} values", vector.len()),
        });
    }
    vector.truncate(n);
    normalize(vector, DEFAULT_NORMALIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooling_follows_the_gguf_key() {
        assert_eq!(Pooling::from_gguf(3), Some(Pooling::Last));
        assert_eq!(Pooling::from_gguf(2).map(Pooling::name), Some("cls"));
        assert_eq!(Pooling::from_gguf(9), None);
        assert_eq!(Pooling::from_name("mean"), Some(Pooling::Mean));
        assert_eq!(Pooling::from_name("max"), None);
    }

    #[test]
    fn the_norms_of_llama_cpp() {
        let mut v = vec![3.0f32, -4.0];
        normalize(&mut v, 2).unwrap();
        assert_eq!(v, [0.6, -0.8]);
        let mut v = vec![3.0f32, -4.0];
        normalize(&mut v, 1).unwrap();
        assert_eq!(v, [(3.0f64 / 7.0) as f32, (-4.0f64 / 7.0) as f32]);
        // 0: the largest absolute value becomes 32760.
        let mut v = vec![1.0f32, -2.0];
        normalize(&mut v, 0).unwrap();
        assert_eq!(v, [16380.0, -32760.0]);
        // -1 leaves the vector, and a zero vector stays zero.
        let mut v = vec![1.0f32, 2.0];
        normalize(&mut v, -1).unwrap();
        assert_eq!(v, [1.0, 2.0]);
        let mut v = vec![0.0f32; 3];
        normalize(&mut v, 2).unwrap();
        assert_eq!(v, [0.0; 3]);
        assert!(normalize(&mut v, -2).is_err());
        let mut v = vec![3.0f32, 4.0];
        normalize(&mut v, 3).unwrap();
        assert!((v[0] - 3.0 / 4.497_941).abs() < 1e-6);
    }

    #[test]
    fn a_shortened_vector_is_cut_and_normalised() {
        let mut v = vec![3.0f32, 4.0, 12.0];
        shorten(&mut v, 2).unwrap();
        assert_eq!(v, [0.6, 0.8]);
        assert!(shorten(&mut v, 0).is_err());
        assert!(shorten(&mut v, 3).is_err());
    }
}
