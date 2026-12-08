//! Generates a reply to one prompt with a GGUF model, sampled with the model's own settings and a new random seed each
//! run, and prints it with timing and the seed. A quick end-to-end check of the whole pipeline. Given that seed, a
//! run gives the same reply again.
//!
//! ```text
//!   cargo run --release --example generate -- model.gguf "Your question" [max_tokens [seed]]
//! ```

use std::sync::atomic::AtomicBool;

use tenslib::sampling::SamplerParams;
use tenslib::session::{Session, SessionOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: generate <model.gguf> <prompt> [max_tokens [seed]]")?;
    let prompt = args.next().ok_or("missing prompt")?;
    let max_tokens = args.next().map(|n| n.parse()).transpose()?.unwrap_or(64);
    // A new seed each run (SamplerParams::default), unless one is given.
    let mut sampling = SamplerParams::default();
    if let Some(seed) = args.next() {
        sampling.seed = seed.parse()?;
    }
    let seed = sampling.seed;
    let options = SessionOptions { sampling, n_ctx: Some(2048), ..SessionOptions::default() };
    let mut session = Session::open(path.as_ref(), options)?;
    for warning in session.warnings() {
        eprintln!("warning: {warning}");
    }
    let cancel = AtomicBool::new(false);
    let (_, stats) = session.reply(&prompt, Some(max_tokens), &cancel, |piece| {
        use std::io::Write;
        print!("{piece}");
        let _ = std::io::stdout().flush();
    })?;
    eprintln!(
        "\n[{} prompt tokens in {:.2}s; {} generated in {:.2}s = {:.1} tok/s; seed {seed}]",
        stats.prompt_tokens,
        stats.prompt_seconds,
        stats.generated_tokens,
        stats.generate_seconds,
        stats.generated_tokens as f64 / stats.generate_seconds.max(1e-9)
    );
    Ok(())
}
