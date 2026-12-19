//! Defines the cfg `gpu`: the build drives a GPU, NVIDIA's (the `cuda` feature) or Apple's (`metal`). The code that
//! runs a model on whichever GPU it is (`kernels::gpu` and what goes through it) is compiled under `gpu`; what exists
//! on NVIDIA's alone stays under `feature = "cuda"`.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(gpu)");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() || std::env::var_os("CARGO_FEATURE_METAL").is_some() {
        println!("cargo::rustc-cfg=gpu");
    }
}
