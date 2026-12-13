//! Inputs from a stranger, built in memory: model files whose sizes would ask for more memory than exists, files
//! with very many tensors, pictures that claim to be huge, and sampler settings that mean nothing. Each is refused
//! cleanly or handled in reasonable time; none panics or aborts the process. (The hyperparameter and config.json
//! sweeps are in `model::config::tests` and `model::hf_checkpoint::tests`.)

use std::path::PathBuf;

use crate::canonical::{ArrayValue, CanonicalFile, CanonicalTensor, Metadata, Provenance, TensorData, TypedValue};
use crate::dtype::DTypeId;
use crate::model::Model;

fn f32_tensor(name: &str, shape: &[u64]) -> CanonicalTensor {
    let n: u64 = shape.iter().product();
    let bytes = vec![0u8; n as usize * 4];
    CanonicalTensor {
        name: name.into(),
        dtype: DTypeId::Float32,
        shape: shape.to_vec(),
        data: TensorData::from_bytes(&bytes).unwrap(),
        attrs: Metadata::new(),
    }
}

fn file(metadata: Metadata, tensors: Vec<CanonicalTensor>) -> CanonicalFile {
    CanonicalFile {
        tensors,
        metadata,
        provenance: Provenance {
            format_id: "gguf",
            version: Some(3),
            source_path: PathBuf::from("hostile.gguf"),
            warnings: Vec::new(),
        },
    }
}

fn u32s(m: &mut Metadata, arch: &str, keys: &[(&str, u64)]) {
    for (k, v) in keys {
        m.insert(format!("{arch}.{k}"), TypedValue::U32(u32::try_from(*v).expect("a 32-bit size")));
    }
}

/// bailingmoe3 with block 0 a KDA block and the given convolution kernel.
fn bailing(conv_kernel: u64) -> CanonicalFile {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("bailingmoe3".into()));
    m.insert("tokenizer.ggml.tokens".into(), TypedValue::Array(ArrayValue::String(vec!["a".into(); 8])));
    u32s(
        &mut m,
        "bailingmoe3",
        &[
            ("embedding_length", 16),
            ("block_count", 1),
            ("context_length", 128),
            ("attention.head_count", 2),
            ("feed_forward_length", 32),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("kda.head_dim", 8),
            ("ssm.conv_kernel", conv_kernel),
            ("attention.key_length_mla", 12),
            ("attention.value_length_mla", 8),
            ("attention.kv_lora_rank", 8),
            ("rope.dimension_count", 4),
            ("expert_feed_forward_length", 8),
            ("expert_shared_count", 1),
            ("expert_gating_func", 2),
            ("leading_dense_block_count", 0),
        ],
    );
    m.insert("bailingmoe3.attention.head_count_kv".into(), TypedValue::Array(ArrayValue::U32(vec![0])));
    m.insert("bailingmoe3.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-6));
    m.insert("bailingmoe3.kda.gate_lower_bound".into(), TypedValue::F32(-5.0));
    file(m, vec![f32_tensor("token_embd.weight", &[8, 16]), f32_tensor("output_norm.weight", &[16])])
}

/// A kernel of 2^32 - 1 taps (a valid 32-bit size) once made the loader reserve terabytes before looking at a
/// tensor; it is now refused when the convolution tensors are not that shape.
#[test]
fn a_huge_convolution_kernel_is_refused_not_allocated() {
    assert!(Model::from_canonical(&bailing(4), 128, None).is_err());
    assert!(Model::from_canonical(&bailing(u64::from(u32::MAX)), 128, None).is_err());
}

/// A one-block llama of width 16 and 8 tokens, every weight 0.01, in memory.
fn tiny_llama() -> CanonicalFile {
    let mut m = Metadata::new();
    m.insert("general.architecture".into(), TypedValue::String("llama".into()));
    m.insert(
        "tokenizer.ggml.tokens".into(),
        TypedValue::Array(ArrayValue::String((0..8).map(|i| format!("t{i}")).collect())),
    );
    u32s(
        &mut m,
        "llama",
        &[
            ("embedding_length", 16),
            ("block_count", 1),
            ("context_length", 64),
            ("feed_forward_length", 32),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 2),
        ],
    );
    m.insert("llama.attention.layer_norm_rms_epsilon".into(), TypedValue::F32(1e-5));
    let mut tensors = vec![f32_tensor("token_embd.weight", &[8, 16]), f32_tensor("output_norm.weight", &[16])];
    for (name, shape) in [
        ("attn_norm.weight", vec![16]),
        ("attn_q.weight", vec![16, 16]),
        ("attn_k.weight", vec![16, 16]),
        ("attn_v.weight", vec![16, 16]),
        ("attn_output.weight", vec![16, 16]),
        ("ffn_norm.weight", vec![16]),
        ("ffn_gate.weight", vec![32, 16]),
        ("ffn_up.weight", vec![32, 16]),
        ("ffn_down.weight", vec![16, 32]),
    ] {
        tensors.push(f32_tensor(&format!("blk.0.{name}"), &shape));
    }
    file(m, tensors)
}

/// A feed-forward width of 0 (its matrices then of no rows) is refused when the model loads, not run.
#[test]
fn a_feed_forward_width_of_zero_is_refused() {
    let base = tiny_llama();
    let mut metadata = base.metadata.clone();
    metadata.insert("llama.feed_forward_length".into(), TypedValue::U32(0));
    let tensors: Vec<CanonicalTensor> = base
        .tensors
        .iter()
        .map(|t| match t.name.as_str() {
            "blk.0.ffn_gate.weight" | "blk.0.ffn_up.weight" => f32_tensor(&t.name, &[0, 16]),
            "blk.0.ffn_down.weight" => f32_tensor(&t.name, &[16, 0]),
            _ => t.clone(),
        })
        .collect();
    let Err(refused) = Model::from_canonical(&file(metadata, tensors), 64, None) else { panic!("a width of 0 loaded") };
    assert!(refused.to_string().contains("dimension of 0"), "{refused}");
}

/// Tokens outside the vocabulary and more tokens than the cache holds are errors.
#[test]
fn out_of_range_tokens_and_a_full_cache_are_errors() {
    let model = Model::from_canonical(&tiny_llama(), 64, None).expect("the tiny llama loads");
    let mut cache = model.new_cache(64).unwrap();
    assert!(model.forward(&[3], &mut cache).is_ok());
    let mut cache = model.new_cache(64).unwrap();
    assert!(model.forward(&[1000], &mut cache).is_err());
    let mut cache = model.new_cache(4).unwrap();
    assert!(model.forward(&[1; 10], &mut cache).is_err());
}

/// 512 blocks behind 100,000 tensors the model never reads: loading takes time linear in the tensors (it took
/// seconds when each lookup went through the list).
#[test]
fn many_unread_tensors_load_in_linear_time() {
    let base = tiny_llama();
    let one = f32_tensor("x", &[1]);
    let mut metadata = base.metadata.clone();
    metadata.insert("llama.block_count".into(), TypedValue::U32(512));
    let mut tensors: Vec<CanonicalTensor> =
        (0..100_000).map(|i| CanonicalTensor { name: format!("junk.{i}"), ..one.clone() }).collect();
    tensors.extend(base.tensors.iter().filter(|t| !t.name.starts_with("blk.")).cloned());
    for il in 0..512 {
        for t in base.tensors.iter().filter(|t| t.name.starts_with("blk.0.")) {
            tensors.push(CanonicalTensor { name: t.name.replacen("blk.0.", &format!("blk.{il}."), 1), ..t.clone() });
        }
    }
    let started = std::time::Instant::now();
    Model::from_canonical(&file(metadata, tensors), 64, None).expect("loads");
    assert!(started.elapsed() < std::time::Duration::from_secs(10), "{:?}", started.elapsed());
}

fn tiny_jpeg(w: u16, h: u16, scan_bytes: usize) -> Vec<u8> {
    let mut j = vec![0xff, 0xd8];
    j.extend([0xff, 0xdb, 0x00, 0x43, 0x00]);
    j.extend([1u8; 64]);
    j.extend([0xff, 0xc0, 0x00, 0x0b, 0x08]);
    j.extend(h.to_be_bytes());
    j.extend(w.to_be_bytes());
    j.extend([0x01, 0x01, 0x11, 0x00]);
    for class in [0x00u8, 0x10] {
        j.extend([0xff, 0xc4, 0x00, 0x14, class, 0x01]);
        j.extend([0u8; 15]);
        j.push(0x00);
    }
    j.extend([0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00]);
    j.extend(vec![0x00; scan_bytes]);
    j.extend([0xff, 0xd9]);
    j
}

/// A JPEG of a few bytes whose header says 16384 x 16384 pixels (768 MiB decoded) is refused before it is decoded;
/// a small one is read.
#[test]
fn a_jpeg_claiming_a_huge_size_is_refused() {
    use crate::vision::image::Image;
    let small = Image::decode(&tiny_jpeg(8, 8, 1)).expect("an 8 x 8 picture");
    assert_eq!((small.width, small.height), (8, 8));
    let error = Image::decode(&tiny_jpeg(16384, 16384, 16)).expect_err("refused");
    assert!(error.to_string().contains("16384 x 16384"), "{error}");
}

/// Every float sampler setting set to NaN, infinities, 0, negatives and out-of-range values, and top_k to its
/// extremes, one at a time, on every sampler of the chain and mirostat 1 and 2: no panic, and no draw slow.
#[test]
fn hostile_sampler_settings_never_panic() {
    use crate::sampling::{Sampler, SamplerKind, SamplerParams};
    let n_vocab = 1_000;
    let logits: Vec<f32> = (0..n_vocab).map(|i| ((i * 7919) % 1000) as f32 / 100.0).collect();
    let floats = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0, 1.0, 2.0, 1e30, f32::MIN_POSITIVE];
    type Set = fn(&mut SamplerParams, f32);
    let float_fields: [(&str, Set); 17] = [
        ("top_p", |p, v| p.top_p = v),
        ("min_p", |p, v| p.min_p = v),
        ("xtc_probability", |p, v| p.xtc_probability = v),
        ("xtc_threshold", |p, v| p.xtc_threshold = v),
        ("temperature", |p, v| p.temperature = v),
        ("penalty_repeat", |p, v| p.penalty_repeat = v),
        ("penalty_frequency", |p, v| p.penalty_frequency = v),
        ("penalty_presence", |p, v| p.penalty_presence = v),
        ("mirostat_tau", |p, v| p.mirostat_tau = v),
        ("mirostat_eta", |p, v| p.mirostat_eta = v),
        ("top_n_sigma", |p, v| p.top_n_sigma = v),
        ("typ_p", |p, v| p.typ_p = v),
        ("dynatemp_range", |p, v| p.dynatemp_range = v),
        ("dynatemp_exponent", |p, v| p.dynatemp_exponent = v),
        ("adaptive_target", |p, v| p.adaptive_target = v),
        ("adaptive_decay", |p, v| p.adaptive_decay = v),
        ("logit NaN", |_, _| {}),
    ];
    let mut problems = Vec::new();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let all = vec![
        SamplerKind::Penalties,
        SamplerKind::TopNSigma,
        SamplerKind::TopK,
        SamplerKind::Typical,
        SamplerKind::TopP,
        SamplerKind::MinP,
        SamplerKind::Xtc,
        SamplerKind::Temperature,
    ];
    for mirostat in [0, 1, 2] {
        for (name, set) in float_fields {
            for &v in &floats {
                for top_k in [40, 0, i32::MAX] {
                    let mut p =
                        SamplerParams { seed: 7, mirostat, top_k, sequence: all.clone(), ..SamplerParams::default() };
                    p.penalty_last_n = 64;
                    set(&mut p, v);
                    let mut l = logits.clone();
                    if name == "logit NaN" {
                        l[5] = f32::NAN;
                        l[6] = f32::INFINITY;
                    }
                    let t = std::time::Instant::now();
                    let r = std::panic::catch_unwind(|| {
                        let mut s = Sampler::new(p);
                        for i in 0..3 {
                            s.accept(i);
                            let id = s.sample(&l);
                            assert!((id as usize) < l.len(), "token {id} outside the vocabulary");
                        }
                    });
                    if let Err(e) = r {
                        let msg = e
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_default();
                        problems.push(format!("mirostat {mirostat} top_k {top_k} {name} = {v}: panic {msg}"));
                    } else if t.elapsed() > std::time::Duration::from_secs(2) {
                        problems.push(format!("mirostat {mirostat} top_k {top_k} {name} = {v}: {:?}", t.elapsed()));
                    }
                }
            }
        }
    }
    std::panic::set_hook(hook);
    problems.sort();
    problems.dedup();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
