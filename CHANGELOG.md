# Changelog

## Unreleased

The full library, after the early releases: the models themselves (many families, dense and mixtures of experts,
from GGUF files and Hugging Face directories), on the CPU and NVIDIA GPUs, in a fast mode and an exact mode that gives
the same bits on every device; chat sessions with sampling, tool calls and constrained output; pictures, embeddings
and reranking; speculative decoding. The modules of the early releases keep their names.

Speed and memory, among the rest:

- Draft tables (`draft_table`): a model's most frequent next token after a few tokens, learnt from its own replies,
  proposed where prompt lookup has nothing and checked by the model, so the reply is its own. Read from the model
  file's metadata, a `.tdt` file beside it or a file named in `SessionOptions::draft_table`; a table for another
  vocabulary is passed over. About 1.2 times as fast on Llama 3 models, 1.1 on Gemma 4 E2B and Phi-4-mini. The fast
  mode only.
- Draft tables learnt from use (`SessionOptions::learn_drafts`, off by default): each reply added to a table kept in a
  file the caller names, written in the background and readable by the user alone.
- Grammar drafts: the text a grammar leaves no choice about (a tool call's keys, its punctuation) proposed for the
  model to check.
- A prompt cache (`SessionOptions::prompt_cache_bytes`, `prompt_cache_dir`): conversations a session moves on from
  kept in memory and, where a prompt's beginning comes back, on disk; a request that begins as one did starts from it.
- A KV cache of 8-bit values by default in the fast mode where the caller prefers it (`cache_types_preferred`), at
  half the memory; quantised caches read directly by the decoding kernels, and stored in one launch.

## 0.0.3

- `chat`: chat templates rendered for a model, and tool calls (tenschat 0.4).

## 0.0.2

- `tokenizer`: a model's tokenizer from a GGUF file or a Hugging Face directory (tenstok 0.3).

## 0.0.1

The first public release: an early one, which gathers the tenslib libraries published so far under the names the
full library gives them.

- `formats`, `canonical`, `error` (with `Error` and `Result`): model files read into one description (tensformats
  0.3).
- `grammar`: GBNF grammars and JSON schemas (tensgrammar 0.2).
- `dtype`, `quant`: the number formats of model weights and their decoders (tensmath 0.1).
