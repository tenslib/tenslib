//! # tenslib: run large language models on the CPU or an NVIDIA GPU
//!
//! tenslib reads model files (GGUF, safetensors and Hugging Face directories), tokenises text, renders chat
//! templates, runs the network, samples tokens and keeps a chat session. Most programs need only
//! [`session::Session`]:
//!
//! ```no_run
//! use std::path::Path;
//! use std::sync::atomic::AtomicBool;
//!
//! use tenslib::session::{Session, SessionOptions};
//!
//! # fn main() -> Result<(), tenslib::error::Error> {
//! let mut session = Session::open(Path::new("model.gguf"), SessionOptions::default())?;
//! let cancel = AtomicBool::new(false);
//! let (reply, stats) = session.reply("Why is the sky blue?", Some(256), &cancel, |text| print!("{text}"))?;
//! println!("\n{} tokens", stats.generated_tokens);
//! # let _ = reply;
//! # Ok(())
//! # }
//! ```
//!
//! [`session::SessionOptions`] chooses the mode ([`model::Precision`]: fast, the default, rounds the activations to
//! 8-bit blocks; exact gives the same bits on every device), the device, the context, sampling and a draft model for
//! speculative decoding. The repository's `docs/` describe the modes, the supported models, running on a GPU and
//! speculative decoding.
//!
//! ```text
//!   a program --> tenslib --> tensformats (the file readers) --> tensmem (memory on CPU / GPU)
//!                    |   \--> tenstok (tokenizers), tenschat (chat templates, tool calls), tensgrammar (grammars)
//!                    +--> tensmath (the CPU arithmetic: the formats' list, decoders, dot products, the thread
//!                         pool; it builds on none of the others), and tensmath-cuda for NVIDIA GPUs
//! ```
//!
//! ## Logging
//!
//! tenslib prints nothing itself. It reports through the [`log`](https://docs.rs/log) crate, so a program that
//! installs a logger chooses what to show (tensrun's `-v`, `-vv`, `-vvv`):
//!
//! | level | what |
//! |---|---|
//! | `warn` | an automatic recovery that changes how the model runs (slower, another device), one line each |
//! | `info` | what was decided: the device, where the weights went, the context, every recovery and retry |
//! | `debug` | why: the figures behind those decisions (free memory, sizes, the planner's predictions) |
//! | `trace` | step by step detail, for finding a problem |
//!
//! Problems found while opening a session that the caller should see are also in
//! [`session::Session::warnings`].
//!
//! ## Two modes
//!
//! The exact mode computes every product and sum in float32, in one defined order, so a reply is the same, bit for
//! bit, on every device and however the model is split between them. The fast mode rounds the activations to 8-bit
//! integers in blocks before each product with quantised weights and multiplies them as integers, which is faster,
//! especially for long prompts; each device then repeats its own results.
//!
//! Each architecture is checked against reference implementations on real model files. What a model file must hold
//! for tenslib to run it is stated in [`rules`].
//!
//! ## Modules
//!
//! | module | what it is for |
//! |---|---|
//! | [`canonical`] | the format-independent description of a model file (tensformats) |
//! | [`formats`] | GGUF (one file or a split set), safetensors and Hugging Face directory readers (tensformats) |
//! | [`dtype`], [`quant`] | float conversions; decoding GGUF's block formats (tensmath) |
//! | [`tokenizer`] | text to token ids and back (GGUF vocabularies, Hugging Face `tokenizer.json`; tenstok) |
//! | [`grammar`] | GBNF grammars, their matcher and the JSON-schema converter (tensgrammar) |
//! | [`chat`] | rendering chat templates, tool calling (tenschat) |
//! | [`sampling`] | choosing the next token |
//! | [`model`] | running each supported architecture on the CPU or an NVIDIA GPU, in the exact and fast modes |
//! | [`threads`] | how many CPU threads the arithmetic uses |
//! | [`rules`] | what a model file must hold for tenslib to run it |
//! | [`session`] | a chat: conversation, KV cache reuse, streaming, speculative decoding |
//!
//! A Hugging Face directory runs as a GGUF file does: tenslib reads its `config.json` and tensors and describes them
//! in GGUF terms in memory, with no conversion step and no file written.
//!
//! ## Unsafe code
//!
//! The crate denies `unsafe` code, except in the modules below, which allow it where they are declared. Each
//! `unsafe` block in them says why it is sound in a `// SAFETY:` comment, and the API they give the rest of the
//! crate is safe. A unit test keeps this list and the modules' permissions the same (only module paths are
//! quoted in it).
//!
//! - `kernels::cuda`: launching GPU kernels, whose memory accesses Rust cannot see (with the cuda feature)
//! - `kernels::metal::attention`, `kernels::metal::kv`, `kernels::metal::moe`, `kernels::metal::recurrent`: queueing tenslib's own kernels on an Apple GPU, whose
//!   accesses Rust cannot see either (with the metal feature)
//! - `kernels::metal::vision`: queueing a vision tower's kernels on an Apple GPU (with the metal feature)
//! - `kernels::metal::inkling`: queueing inkling2_loop's kernels on an Apple GPU (with the metal feature)
//! - `kernels::metal::nemochonk`: queueing nemochonk's kernels on an Apple GPU (with the metal feature)
//! - `host`: asking Windows how much memory there is
//! - `model::gpu::streaming`: letting the GPU copy model weights straight from CPU memory
//! - `model::gpu::expert_cache`: the same for the experts a store on the GPU takes in as a reply goes
//!
//! The AVX2 and NEON code and the thread pool are tensmath's, which keeps the same rule for its own modules.
//!
//! ## Comments
//!
//! The comments in this crate follow `COMMENTING.md` at the repository root.

#![deny(unsafe_code)]

// The README's examples compile as doc tests, so that they cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod convert;
pub mod draft_table;
pub mod embedding;
pub mod encoder;
// The computer's memory, for tensrun: not an interface.
#[doc(hidden)]
#[allow(unsafe_code)]
pub mod host;
#[cfg(feature = "hub")]
pub mod hub;
// The arithmetic and the GPU kernels the models run on: the library's machinery, not an interface. Thread settings
// are in `threads`.
#[doc(hidden)]
pub mod kernels;
pub mod model;
// How a model too large for the GPU is split: used by `session`, not an interface.
#[doc(hidden)]
pub mod plan;
pub mod rules;
// The conversion tables: data, not an interface (their sizes change with the sources they are made from).
#[doc(hidden)]
pub mod generated;
pub mod sampling;

pub mod threads {
    //! The CPU threads the library's arithmetic runs on.
    //!
    //! By default the arithmetic uses every core the machine has. A program sets other counts before it opens a
    //! session: [`set_threads`] for the threads that generate a reply token by token, [`set_wide_threads`] for those
    //! that read a prompt (many tokens at once, where more threads help). [`thread_counts`] gives the two counts in
    //! use.
    pub use crate::kernels::pool::{set_threads, set_wide_threads, thread_counts};
}
pub mod session;
pub mod vision;

pub use error::{Error, Result};
// The file readers, the canonical model and the error type are tensformats', under the names they had here.
// The CPU arithmetic below the level of a model: float conversions and the block formats' decoders. The rest of
// tensmath is re-exported in [`kernels`].
pub use tensmath::{dtype, quant};

pub use tensformats as formats;
pub use tensformats::{canonical, error};
// The grammars are tensgrammar's.
pub use tensgrammar as grammar;
// The tokenizers are tenstok's.
pub use tenstok as tokenizer;
// The chat layer is tenschat's.
pub use tenschat as chat;

#[cfg(test)]
mod hostile_tests;

/// The modules that allow `unsafe` code are exactly those the crate docs list under "Unsafe code": a module given
/// `#[allow(unsafe_code)]` without being listed, or listed without it, fails this test.
#[cfg(test)]
mod unsafe_modules {
    use std::collections::BTreeSet;
    use std::path::Path;

    /// The module path of `file` under `src`: `a/b.rs` and `a/b/mod.rs` are `a::b`, `lib.rs` the crate root.
    fn module_of(src: &Path, file: &Path) -> Vec<String> {
        let mut parts: Vec<String> = file
            .strip_prefix(src)
            .expect("a file under src")
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let last = parts.pop().expect("a file name");
        if !matches!(last.as_str(), "mod.rs" | "lib.rs" | "main.rs") {
            parts.push(last.trim_end_matches(".rs").to_string());
        }
        parts
    }

    /// The modules declared under `#[allow(unsafe_code)]` in the files of `dir`, as paths from the crate root.
    fn allowed(src: &Path, dir: &Path, found: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).expect("a source directory") {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                allowed(src, &path, found);
                continue;
            }
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a source file");
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            for (i, line) in lines.iter().enumerate() {
                if *line != "#[allow(unsafe_code)]" {
                    continue;
                }
                // The declaration follows, perhaps after other attributes (a `cfg`).
                let declaration = lines[i + 1..].iter().find(|l| !l.starts_with("#[")).expect("a declaration");
                let name = declaration
                    .split_whitespace()
                    .skip_while(|w| *w != "mod")
                    .nth(1)
                    .unwrap_or_else(|| {
                        panic!("{}: #[allow(unsafe_code)] on {declaration:?}, not a module", path.display())
                    })
                    .trim_end_matches(';');
                let mut module = module_of(src, &path);
                module.push(name.to_string());
                found.insert(module.join("::"));
            }
        }
    }

    #[test]
    fn the_modules_allowed_unsafe_code_are_those_the_docs_list() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut found = BTreeSet::new();
        allowed(&src, &src, &mut found);
        let docs = std::fs::read_to_string(src.join("lib.rs")).expect("lib.rs");
        let section = docs.split("//! ## Unsafe code").nth(1).expect("an \"Unsafe code\" section");
        let section = section.split("//! ## ").next().unwrap_or(section);
        let listed: BTreeSet<String> = section
            .lines()
            .filter(|l| l.starts_with("//! - "))
            .flat_map(|l| l.split('`').skip(1).step_by(2).map(str::to_string).collect::<Vec<_>>())
            .collect();
        assert_eq!(
            found, listed,
            "the modules with #[allow(unsafe_code)] (left) and those the crate docs list (right)"
        );
    }
}
