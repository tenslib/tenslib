//! # tenslib: running language models in Rust
//!
//! tenslib will run language models: GGUF files and Hugging Face directories, on the CPU and on NVIDIA GPUs, with
//! their tokenizers, chat templates, sampling, grammars, embeddings and pictures. It is built from libraries of its
//! own, each published as a crate of its own; this early release gathers those published so far, under the names the
//! full library gives them, so that code written against them now keeps working when the rest arrives.
//!
//! | module | what it is | crate |
//! |---|---|---|
//! | [`formats`] | model files read into one description: GGUF, safetensors, Hugging Face directories, SentencePiece models | tensformats |
//! | [`canonical`], [`error`] | that description, and the error type every library shares | tensformats |
//! | [`tokenizer`] | a model's tokenizer from its own files: text to token ids and back, and replies as they stream | tenstok |
//! | [`chat`] | chat templates rendered for a model, and tool calls: the prompt, the grammar a reply follows, the reply read back | tenschat |
//! | [`grammar`] | GBNF grammars and JSON schemas that hold a model's output to a form | tensgrammar |
//! | [`dtype`], [`quant`] | the number formats of model weights, and the decoders of the block formats | tensmath |
//!
//! The inference engine (`session`, `model`, `sampling`) comes in a later version.

#![forbid(unsafe_code)]

// The README's example compiles and runs as a doc test, so that it cannot go stale.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeExample;

pub use tensformats::error::{Error, Result};
pub use tensformats::{canonical, error};
pub use tensmath::{dtype, quant};

pub use tenschat as chat;
pub use tensformats as formats;
pub use tensgrammar as grammar;
pub use tenstok as tokenizer;
