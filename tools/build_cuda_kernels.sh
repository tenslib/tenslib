#!/bin/sh
# Compiles this library's GPU kernels (src/kernels/cuda/graph/*.cu) to PTX, the text form tenslib loads at run
# time. (The products and the operations on rows are tensmath-cuda's, compiled there.)
#
# Usage: tools/build_cuda_kernels.sh [toolkits dir]        (default: ../toolkits)
#
# Run it after changing a .cu file, and commit the .ptx with the source. It needs NVIDIA's runtime
# compiler, which tools/setup_cuda_compiler.sh installs without root (and says why CUDA 12.0), and
# python3. Nothing else needs it: building and running tenslib uses the .ptx files as they are in the
# repository.
#
# The first line of each .ptx records the sha256 of the source it was made from. A unit test
# (kernels::cuda) compares that with the .cu file, on every machine, so a source change without a
# rebuild fails `make check`.
#
# Options that decide results, and must not change:
#
#   --fmad=false                  never merge a multiply and an add into one fused operation: the
#                                 kernels must give the bits of the CPU code, which rounds each
#                                 operation unless it calls fma itself
#   --gpu-architecture=compute_75 PTX for Turing (RTX 20 series) and later; the driver compiles it for
#                                 whichever GPU it finds
set -eu

HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/../../toolkits}
NVRTC=$DIR/cuda-12.0/lib/libnvrtc.so.12
if [ ! -f "$NVRTC" ]; then
    echo "no CUDA runtime compiler at $NVRTC; run tools/setup_cuda_compiler.sh first" >&2
    exit 1
fi

# Every kernel file is compiled for compute_75 (RTX 20 series on), except mma.cu, flash.cu, bf16.cu, delta.cu and vision_fast.cu, whose tensor-core
# instructions need compute_80, and exact.cu, whose asynchronous copies (cp.async) do; tenslib loads
# those modules only where the driver accepts them.
arch_of() {
    case "$(basename "$1")" in
        flash.cu | delta.cu | vision_fast.cu) echo compute_80 ;;
        *) echo compute_75 ;;
    esac
}

# The sources are this library's own kernels (src/kernels/cuda/graph/*.cu: a model's steps). The headers they
# include by name are tensmath-cuda's (its kernels/*.cuh): the checkout beside this one, or the one TENSMATH_CUDA
# names. They must be those of the tensmath-cuda that Cargo.toml names, whose text the test compares the hash with.
HEADERS=${TENSMATH_CUDA:-$HERE/../../tensmath-cuda}/kernels
if [ ! -f "$HEADERS/defined.cuh" ]; then
    echo "no tensmath-cuda headers at $HEADERS; set TENSMATH_CUDA to its checkout" >&2
    exit 1
fi
GRAPH=$HERE/../src/kernels/cuda/graph
for source in "$GRAPH"/*.cu; do
    ptx=${source%.cu}.ptx
    # NVRTC loads its builtins library (libnvrtc-builtins.so.12.0) from the library path.
    LD_LIBRARY_PATH="$(dirname "$NVRTC")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PTX_HEADERS="$HEADERS" \
        python3 -I "$HERE/compile_ptx.py" "$NVRTC" "$source" "$ptx.body" \
        --gpu-architecture="$(arch_of "$source")" --fmad=false -default-device
    {
        # The hash covers the headers too (in name order), which every source may include.
        echo "// source sha256: $(cat "$source" "$HEADERS"/*.cuh | sha256sum | cut -d' ' -f1)"
        echo "// Made by tools/build_cuda_kernels.sh from $(basename "$source"). Do not edit; edit the source and run the script."
        cat "$ptx.body"
    } > "$ptx"
    rm -f "$ptx.body"
    echo "wrote $ptx ($(wc -c < "$ptx") bytes, $(grep -c '^.visible .entry' "$ptx") kernels)"
done
