#!/bin/bash
# run.sh [TOKENS] [REPS]: builds and runs the CUDA int8 product bench (gemm_bench.cu) on this machine's GPU 0 at
# MiniMax-H3-Image's DiT shapes: cuBLAS BF16, cuBLASLt int8 (+ the scale pass), and tsg_cuda_int8_mma.cuh's kernel at a
# few tiles, each kernel's F32 product checked bit for bit against cuBLASLt's sums and the scale pass.
#   TOKENS: comma-separated token counts (default 4123,7354,10458,16540); REPS: timed runs a kernel (default 15).
#   ARCH (default 86), NVCC (default nvcc on PATH or /usr/local/cuda/bin/nvcc), OUT (default artifacts/cudaint8/bench).
#   ONLY_MINE=1 skips the cuBLAS rows.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
OUT="${OUT:-$ROOT/artifacts/cudaint8/bench}"
mkdir -p "$OUT"
"$NVCC" -O3 -std=c++17 -arch="sm_${ARCH:-86}" -I"$ROOT/TensorSharp.GGML.Native" "$HERE/gemm_bench.cu" -lcublas -lcublasLt \
    -o "$OUT/gemm_bench"
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv,noheader | tee "$OUT/gpu.txt"
"$OUT/gemm_bench" "${1:-4123,7354,10458,16540}" "${2:-15}" | tee "$OUT/gemm.txt"
