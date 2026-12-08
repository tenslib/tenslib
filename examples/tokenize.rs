//! Tokenises each line of standard input with a model's tokenizer and prints the ids, one line of
//! space-separated ids per input line. Escapes in the input: `\n` becomes a newline and `\\` a
//! backslash, so multi-line texts fit on one line.
//!
//! The model is a GGUF file, a Hugging Face `tokenizer.json` (any path ending in `.json`), or a
//! Hugging Face directory that has a SentencePiece `tokenizer.model` and no `tokenizer.json`.
//!
//! A debugging and conformance aid: its output can be compared with the Hugging Face `tokenizers`
//! library's or llama.cpp's for the same lines.
//!
//! ```text
//!   cargo run --release --example tokenize -- model.gguf [--special] < texts.txt
//!   cargo run --release --example tokenize -- model.gguf --decode < ids.txt     hex bytes per line (--decode-skip: without control tokens)
//!   cargo run --release --example tokenize -- model.gguf --eog                  the stop tokens
//!   cargo run --release --example tokenize -- model.gguf --attrs                "<id> <attribute bits>" if not just NORMAL
//!   cargo run --release --example tokenize -- tokenizer.json [--special] [--add-special] | --decode | --decode-skip
//! ```
//!
//! The last three modes print what llama.cpp's own calls give, in the same form, for comparison.
//!
//! A line that cannot be tokenised gives the line `error`, with the reason on standard error, and the
//! next line is read: one such line must not hide the others from a comparison.

use std::io::BufRead;

use tenslib::formats::hf_dir::HfDirectory;
use tenslib::formats::{self, policy::ReadOptions};
use tenslib::tokenizer::Tokenizer;
use tenslib::tokenizer::gguf::{GgufTokenizer, TokenAttrs};
use tenslib::tokenizer::hf::HfTokenizer;

fn unescape(line: &str) -> String {
    let mut out = String::new();
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: tokenize <model.gguf | tokenizer.json> [--special] [--add-special] [mode]")?;
    let flags: Vec<String> = args.collect();
    // --special parses special-token texts in the input; --add-special adds BOS/EOS as the tokenizer
    // is configured to. Any other flag is the mode.
    let parse_special = flags.iter().any(|f| f == "--special");
    let add_special = flags.iter().any(|f| f == "--add-special");
    let mode = flags.iter().find(|f| *f != "--special" && *f != "--add-special");
    let tokenizer = if path.ends_with(".json") {
        Tokenizer::Hf(Box::new(HfTokenizer::from_file(path.as_ref())?))
    } else if std::path::Path::new(&path).is_dir() {
        // A directory with a SentencePiece tokenizer.model and no tokenizer.json: the GGUF tokenizer
        // of the keys llama.cpp's converter would write (tenslib::tokenizer::hf_vocab).
        let keys = tenslib::model::hf_checkpoint::sentencepiece_keys(&HfDirectory::open(path.as_ref())?)?;
        Tokenizer::Gguf(Box::new(GgufTokenizer::from_metadata(&keys, path.as_ref())?))
    } else {
        let file = formats::read_file(path.as_ref(), &ReadOptions::default())?;
        Tokenizer::Gguf(Box::new(GgufTokenizer::from_metadata(&file.metadata, path.as_ref())?))
    };
    match mode.map(String::as_str) {
        Some("--eog") => {
            for id in tokenizer.end_of_generation() {
                println!("{id}");
            }
            return Ok(());
        }
        // The bits are llama.cpp's llama_token_attr, so the lines are those of the oracle's `attrs`.
        Some("--attrs") => {
            let Tokenizer::Gguf(gguf) = &tokenizer else {
                return Err("--attrs needs a GGUF file".into());
            };
            for id in 0..gguf.n_vocab() as u32 {
                if let Some(attrs) = gguf.token_attrs(id).filter(|attrs| *attrs != TokenAttrs::NORMAL) {
                    println!("{id} {}", attrs.bits());
                }
            }
            return Ok(());
        }
        // --decode prints special tokens; --decode-skip leaves them out.
        Some(decode @ ("--decode" | "--decode-skip")) => {
            let unparse = decode == "--decode";
            for line in std::io::stdin().lock().lines() {
                let ids: Vec<u32> = line?.split_whitespace().map(str::parse).collect::<Result<_, _>>()?;
                let hex: String = tokenizer.decode(&ids, false, unparse).iter().map(|b| format!("{b:02x}")).collect();
                println!("{hex}");
            }
            return Ok(());
        }
        _ => {}
    }
    for line in std::io::stdin().lock().lines() {
        match tokenizer.encode(&unescape(&line?), add_special, parse_special) {
            Ok(ids) => {
                let text: Vec<String> = ids.iter().map(u32::to_string).collect();
                println!("{}", text.join(" "));
            }
            Err(error) => {
                eprintln!("{error}");
                println!("error");
            }
        }
    }
    Ok(())
}
