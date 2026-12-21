#!/bin/bash
# run.sh [TOKENS] [REPS] [FILTER]: builds and runs the CUDA INT4 x int8 product bench (gemm_bench.cu) on this machine's GPU 0:
# TensorSharp's kernels against ggml-cuda's own products of a decoder layer, milliseconds a layer (see gemm_bench.cu).
#   GGML_BUILD: the native build whose static ggml libraries it links (default TensorSharp.GGML.Native/build).
#   ARCH (default 86), NVCC (default nvcc on PATH or /usr/local/cuda/bin/nvcc), OUT (default artifacts/cudaw4a8/bench).
#   SHAPES=1 adds a line a product shape; NO_GGML=1 skips ggml's.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
OUT="${OUT:-$ROOT/artifacts/cudaw4a8/bench}"
B="${GGML_BUILD:-$ROOT/TensorSharp.GGML.Native/build}"
G="$ROOT/ExternalProjects/ggml"
mkdir -p "$OUT"
"$NVCC" -O3 -std=c++17 --use_fast_math -arch="sm_${ARCH:-86}" -I"$ROOT/TensorSharp.GGML.Native" -I"$G/include" -I"$G/src" "$HERE/gemm_bench.cu" \
    "$ROOT/TensorSharp.GGML.Native/tsg_cuda_int4_groups.cu" \
    "$B/libggml.a" "$B/libggml-cuda.a" "$B/libggml-cpu.a" "$B/libggml-base.a" -lcublas -lcublasLt -lcudart_static -lcuda -lgomp -ldl -lpthread -lrt -o "$OUT/gemm_bench"
[ -n "${BUILD_ONLY:-}" ] || "$OUT/gemm_bench" "${1:-1,4,8,16,32,64,128,512,2048}" "${2:-9}" "${3:-}" | tee "$OUT/gemm.txt"
