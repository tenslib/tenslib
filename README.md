# tenslib

Running language models in Rust: GGUF files and Hugging Face directories, on the CPU and on NVIDIA GPUs, with their
tokenizers, chat templates, sampling, grammars, embeddings and pictures.

**This is an early release.** tenslib is built from libraries of its own, each a crate of its own in the
[tenslib](https://github.com/tenslib) organisation. This crate gathers those published so far under the names the
full library gives them, so that code written against `tenslib::tokenizer` or `tenslib::grammar` now keeps working
when the rest arrives. Running a model is not in it yet.

| module | what it is | crate |
|---|---|---|
| `tenslib::formats` | model files read into one description: GGUF, safetensors, Hugging Face directories, SentencePiece models | [tensformats](https://github.com/tenslib/tensformats) |
| `tenslib::canonical`, `tenslib::error` | that description, and the error type every library shares | tensformats |
| `tenslib::tokenizer` | a model's tokenizer from its own files: text to token ids and back, and replies as they stream | [tenstok](https://github.com/tenslib/tenstok) |
| `tenslib::chat` | chat templates rendered for a model, and tool calls: the prompt, the grammar a reply follows, the reply read back | [tenschat](https://github.com/tenslib/tenschat) |
| `tenslib::grammar` | GBNF grammars and JSON schemas that hold a model's output to a form | [tensgrammar](https://github.com/tenslib/tensgrammar) |
| `tenslib::dtype`, `tenslib::quant` | the number formats of model weights, and the decoders of the block formats | [tensmath](https://github.com/tensmath/tensmath) |

Coming: the inference engine. For Python, the package [`tenslib`](https://github.com/tenslib/tenslib-python) has the
tokenizers.

```toml
[dependencies]
tenslib = "0.0.3"
serde_json = "1"         # for JSON schemas, as in the example
```

```rust
use std::sync::Arc;
use tenslib::grammar::Grammar;

// The JSON texts a schema allows, as a grammar a model's output can be held to.
let schema = serde_json::json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
let (grammar, _warnings) = Grammar::from_json_schema(&schema)?;
assert!(Arc::new(grammar).check(r#"{"n": 42}"#).is_ok());

// What a file is, from its first bytes.
let detected = tenslib::formats::detect_bytes(b"GGUF\x03\0\0\0", 1 << 20);
assert_eq!(detected, Some(tenslib::formats::Detected::Gguf));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Licence

Copyright (c) 2026 goldnode and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
