//! Runs a model (a GGUF file or a Hugging Face directory) on the given token ids, with no tokenizer,
//! template or sampler in the way.
//!
//! ```text
//!   cargo run --release --example logits -- model.gguf 9707 1879 11 > logits.bin
//!   cargo run --release --example logits -- model.gguf --greedy 32 9707 1879 11
//!   cargo run --release --example logits -- hf-directory/ 9707 1879 11 > logits.bin
//! ```
//!
//! - Without `--greedy`: writes the logits after the last id to standard output as little-endian f32.
//! - With `--greedy N`: prints the N ids that follow, each the highest logit of its step.
//!
//! `CHECK_MODE=fast` uses the fast mode's products (`tenslib::model::Precision`). `CHECK_KEEP=k` writes the
//! logits after each of the last k ids (see `main`).
//!
//! The context size is 2048 tokens, or the value of the environment variable `CHECK_N_CTX`. For most
//! models it changes nothing; a phi3 model picks its long or short RoPE factors by it.

use std::io::Write;

use tenslib::formats::hf_dir::HfDirectory;
use tenslib::formats::{self, policy::ReadOptions};
use tenslib::model::Model;
use tenslib::model::hf_checkpoint::HfCheckpoint;

/// The context to allocate when `CHECK_N_CTX` is not set: room for any prompt these checks use.
const DEFAULT_N_CTX: usize = 2048;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        return Err("usage: logits <model.gguf | hf-directory> [--greedy N] <token ids...>".into());
    }
    let path = args.remove(0);
    let greedy: Option<usize> = match args.first().map(String::as_str) {
        Some("--greedy") => {
            let n = args.get(1).ok_or("--greedy needs a count")?.parse()?;
            args.drain(..2);
            Some(n)
        }
        _ => None,
    };
    let tokens: Vec<u32> = args.iter().map(|t| t.parse()).collect::<Result<_, _>>()?;
    let options = ReadOptions::default();
    let n_ctx = match std::env::var("CHECK_N_CTX") {
        Ok(value) => value.parse()?,
        Err(_) => DEFAULT_N_CTX,
    };
    let model = if std::path::Path::new(&path).is_dir() {
        let checkpoint = HfCheckpoint::load(&HfDirectory::open(path.as_ref())?, &options)?;
        for warning in &checkpoint.file.provenance.warnings {
            eprintln!("warning: {warning}");
        }
        Model::from_canonical(&checkpoint.file, n_ctx, Some(checkpoint.n_vocab))?
    } else {
        Model::from_gguf(
            &formats::gguf::join_parts(formats::read_file(path.as_ref(), &options)?, path.as_ref(), &[], &options)?,
            n_ctx,
        )?
    };
    // CHECK_DEVICE=cuda:0 puts the weights on that GPU first (a build with the `cuda` feature). The
    // logits must then be the same bytes as without it. CHECK_DEVICE=cpu is the same as leaving it out.
    #[allow(unused_mut)]
    let mut model = model;
    // CHECK_MODE=fast: the fast mode's products (tenslib::model::Precision); exact otherwise.
    if let Ok(mode) = std::env::var("CHECK_MODE") {
        model.set_precision(mode.parse()?);
    }
    if let Ok(device) = std::env::var("CHECK_DEVICE")
        && device != "cpu"
    {
        #[cfg(feature = "cuda")]
        {
            let device: tensmem::DeviceId = device.parse()?;
            let gpu = tenslib::kernels::cuda::Gpu::open(device.ordinal())?;
            // CHECK_GPU_MAX_BYTES=b places at most b bytes of weights there (the experts last), so that
            // the experts of some blocks run on the CPU within the GPU pass, as for a model too large.
            let limit = std::env::var("CHECK_GPU_MAX_BYTES").ok().map(|b| b.parse::<u64>()).transpose()?;
            // CHECK_STREAM streams the matrices that did not fit: they stay
            // in CPU memory and are copied in for each use by the GPU's forward pass. The output layer is placed
            // first then, as a session places a model that streams.
            let stream = std::env::var_os("CHECK_STREAM").is_some();
            let placement =
                if stream { model.place_for_streaming(&gpu, limit)? } else { model.place_on_gpu(&gpu, limit)? };
            if stream {
                let (count, bytes, _) = model.stream_rest_to(&gpu);
                eprintln!("{count} matrices streamed ({bytes} bytes)");
            }
            // The whole forward pass on the GPU when everything is there, as a session does, unless
            // CHECK_GPU_PRODUCTS_ONLY asks for the matrix products alone.
            let whole = std::env::var_os("CHECK_GPU_PRODUCTS_ONLY").is_none() && model.enable_gpu_forward()?;
            eprintln!(
                "{} matrices on {}, {} on the CPU; {}",
                placement.on_gpu,
                placement.device,
                placement.on_cpu,
                if whole { "the whole forward pass on the GPU" } else { "only the products on the GPU" }
            );
        }
        // CHECK_DEVICE=metal: the Mac's GPU (a build with the `metal` feature and without `cuda`).
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            let gpu = std::sync::Arc::new(tenslib::kernels::metal::Gpu::open()?);
            let placement = model.place_on_gpu(&gpu, None)?;
            let whole = std::env::var_os("CHECK_GPU_PRODUCTS_ONLY").is_none() && model.enable_gpu_forward()?;
            eprintln!(
                "{} matrices on {}, {} on the CPU; {}",
                placement.on_gpu,
                placement.device,
                placement.on_cpu,
                if whole { "the whole forward pass on the GPU" } else { "only the products on the GPU" }
            );
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        return Err(format!("CHECK_DEVICE={device} needs a build with --features cuda or metal").into());
    }
    // CHECK_FP4=1: the 4-bit prompt mode (Model::set_fp4_prompts) on top of CHECK_MODE=fast, where the GPU has it.
    if std::env::var_os("CHECK_FP4").is_some() {
        let on = model.set_fp4_prompts(true);
        eprintln!("the 4-bit prompt mode: {}", if on { "on" } else { "not on this GPU" });
    }
    // CHECK_CACHE=k,v stores the KV cache as those types (`f16`, `q8_0`, `q4_0`, as llama.cpp's cache types), in GPU
    // memory with the whole forward pass there (CHECK_DEVICE) and the fast mode (CHECK_MODE=fast).
    if let Ok(types) = std::env::var("CHECK_CACHE") {
        let (k, v) = types.split_once(',').ok_or("CHECK_CACHE=k,v")?;
        use tenslib::model::kv_cache::CacheType;
        model.set_cache_types(CacheType::from_name(k)?, CacheType::from_name(v)?);
    }
    let mut cache = model.new_cache(n_ctx)?;
    // CHECK_PICTURE=b:r:c runs the first b ids, then a made-up picture of r rows and c columns on a grid of multi-section
    // positions, then the other ids, each in a call: for comparing a picture's pass with another program's.
    // CHECK_PICTURE=b:n gives n rows ordinary positions, one after the other. CHECK_SPLIT=k cuts the picture itself into
    // calls of k rows.
    if let Ok(picture) = std::env::var("CHECK_PICTURE") {
        let sizes: Vec<usize> = picture.split(':').map(str::parse).collect::<Result<_, _>>()?;
        let (before, rows, cols, line) = match sizes[..] {
            [before, rows, cols] => (before, rows, cols, false),
            [before, count] => (before, 1, count, true),
            _ => return Err("CHECK_PICTURE=b:r:c or b:n".into()),
        };
        model.forward(&tokens[..before], &mut cache)?;
        let (width, start) = (model.config().n_embd, cache.rope_next());
        let mut state = 1u64;
        let values: Vec<f32> = (0..rows * cols * width)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / 16_777_216.0 - 0.5) * 0.1
            })
            .collect();
        let place = |i: usize| match line {
            true => [start + i, start + i, start + i, 0],
            false => [start, start + i / cols, start + i % cols, 0],
        };
        let rope: Vec<[usize; 4]> = (0..rows * cols).map(place).collect();
        let size = std::env::var("CHECK_SPLIT").ok().map(|k| k.parse()).transpose()?.unwrap_or(rope.len());
        for (values, rope) in values.chunks(size * width).zip(rope.chunks(size)) {
            model.forward_embeddings(values, rope, &mut cache)?;
        }
        let logits = model.forward(&tokens[before..], &mut cache)?;
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::io::stdout().write_all(&bytes)?;
        return Ok(());
    }
    // CHECK_FEATURES=5,23,41,48 writes, in place of logits, the features a drafter reads of every id: the stream entering
    // those layer visits (the visit count itself: the final norm's output), from one call, or with CHECK_SPLIT=k from
    // two. The CPU's and the GPU's must be the same bytes in the exact mode.
    if let Ok(layers) = std::env::var("CHECK_FEATURES") {
        let layers: Vec<usize> = layers.split(',').map(str::parse).collect::<Result<_, _>>()?;
        let visits = model.feature_layers().ok_or("this model keeps no features")?;
        cache.keep_features(&layers, visits);
        match std::env::var("CHECK_SPLIT") {
            Ok(k) => {
                let k: usize = k.parse()?;
                model.forward(&tokens[..k], &mut cache)?;
                model.forward(&tokens[k..], &mut cache)?;
            }
            Err(_) => drop(model.forward(&tokens, &mut cache)?),
        }
        let bytes: Vec<u8> = cache.take_features().1.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::io::stdout().write_all(&bytes)?;
        return Ok(());
    }
    // CHECK_KEEP_ALL writes the logits after every id, one row each, from one call.
    if std::env::var_os("CHECK_KEEP_ALL").is_some() {
        let all = model.forward_logits_last(&tokens, &mut cache, tokens.len())?;
        let rows: Vec<Vec<f32>> = all.into_iter().map(|l| l.into_vec()).collect::<Result<_, _>>()?;
        let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::io::stdout().write_all(&bytes)?;
        return Ok(());
    }
    // CHECK_KEEP=k writes the logits after each of the last k ids, k rows: from one call that keeps them all
    // (`Model::forward_logits_last`, as speculative decoding checks proposed tokens), or with CHECK_KEEP_ONE from
    // a call per id. The ids before them are one call first. The two must be the same bytes in the exact mode.
    if let Ok(k) = std::env::var("CHECK_KEEP") {
        let k: usize = k.parse()?;
        let first = tokens.len().checked_sub(k).filter(|&f| f > 0).ok_or("CHECK_KEEP needs fewer than all the ids")?;
        model.forward(&tokens[..first], &mut cache)?;
        // CHECK_REPEAT=r: the call r times, the cache put back to the ids before them in between, and the median and
        // fastest times printed (the first call of a size also fills the GPU's buffer pools).
        let repeat: usize = std::env::var("CHECK_REPEAT").ok().and_then(|r| r.parse().ok()).unwrap_or(1).max(1);
        let before = (repeat > 1).then(|| cache.checkpoint()).transpose()?;
        let mut times = Vec::new();
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for round in 0..repeat {
            if round > 0 {
                cache.restore(before.as_ref().expect("a checkpoint for repeats"))?;
            }
            let started = std::time::Instant::now();
            rows = if std::env::var_os("CHECK_KEEP_ONE").is_some() {
                tokens[first..].iter().map(|&t| model.forward(&[t], &mut cache)).collect::<Result<_, _>>()?
            } else {
                let all = model.forward_logits_last(&tokens[first..], &mut cache, k)?;
                all.into_iter().map(|l| l.into_vec()).collect::<Result<_, _>>()?
            };
            times.push(started.elapsed().as_secs_f64() * 1e3);
        }
        if repeat > 1 {
            let mut sorted = times.clone();
            sorted.sort_by(f64::total_cmp);
            eprintln!(
                "the last {k} ids took {:.1} ms (median of {repeat}; fastest {:.1}, first {:.1})",
                sorted[repeat / 2],
                sorted[0],
                times[0]
            );
        } else {
            eprintln!("the last {k} ids took {:.1} ms", times[0]);
        }
        let bytes: Vec<u8> = rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        std::io::stdout().write_all(&bytes)?;
        return Ok(());
    }
    // CHECK_BATCH=b runs the ids in calls of b tokens, as a session feeds a long prompt (`Model::gpu_prompt_plan`
    // bounds a call's working memory, the attention's scores among it), each call reading the earlier ones' keys and
    // values from the cache; the logits after the last id.
    // CHECK_SPLIT=k runs the first k ids as one call and the rest as a second, which reads the first
    // call's keys and values from the cache, as a reply does.
    let batch = std::env::var("CHECK_BATCH").ok().map(|b| b.parse::<usize>()).transpose()?;
    let mut logits = match (batch, std::env::var("CHECK_SPLIT")) {
        (Some(b), _) => {
            let mut last = None;
            for part in tokens.chunks(b.max(1)) {
                last = Some(model.forward(part, &mut cache)?);
            }
            last.ok_or("CHECK_BATCH needs ids")?
        }
        (None, Ok(k)) => {
            let k: usize = k.parse()?;
            model.forward(&tokens[..k], &mut cache)?;
            let started = std::time::Instant::now();
            let last = model.forward(&tokens[k..], &mut cache)?;
            eprintln!("the ids after the first {k} took {:.1} ms", started.elapsed().as_secs_f64() * 1e3);
            last
        }
        (None, Err(_)) => model.forward(&tokens, &mut cache)?,
    };
    let Some(count) = greedy else {
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::io::stdout().write_all(&bytes)?;
        return Ok(());
    };
    let mut chosen = Vec::with_capacity(count);
    for _ in 0..count {
        // The first of the highest logits, as the oracle picks.
        let mut best = 0;
        for (t, &logit) in logits.iter().enumerate() {
            if logit > logits[best] {
                best = t;
            }
        }
        chosen.push(best.to_string());
        logits = model.forward(&[best as u32], &mut cache)?;
    }
    println!("{}", chosen.join(" "));
    Ok(())
}
