#!/bin/bash
# run.sh [NATIVE_BUILD_DIR]: builds and runs the Metal int8 product benches on this Mac (an M5-class GPU).
#   1. the tensor unit's peak (peak.metal)
#   2. the tuning variants and the production tile (gemm_variants.metal), exact against a CPU reference
#   3. ggml-metal's MUL_MAT at the same shapes, linked against a TensorSharp.GGML.Native build's unchanged ggml
# Output in $OUT (default: artifacts/w8a8/bench under the repository root).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
B="${1:-$ROOT/TensorSharp.GGML.Native/build}"
G="$ROOT/ExternalProjects/ggml"
OUT="${OUT:-$ROOT/artifacts/w8a8/bench}"
mkdir -p "$OUT"
clang++ -std=c++17 -O2 -fobjc-arc -framework Metal -framework Foundation "$HERE/peak.mm" -o "$OUT/peak"
clang++ -std=c++17 -O2 -ffp-contract=off -fobjc-arc -framework Metal -framework Foundation "$HERE/gemm_bench.mm" -o "$OUT/gemm_bench"
clang++ -std=c++17 -O2 -I"$G/include" "$HERE/ggml_mulmat_bench.cpp" "$B/libggml.a" "$B/libggml-metal.a" "$B/libggml-cpu.a" \
    "$B/libggml-base.a" -framework Metal -framework Foundation -framework Accelerate -framework MetalKit -o "$OUT/ggml_mulmat_bench"
"$OUT/peak" "$HERE/peak.metal" | tee "$OUT/peak.txt"
"$OUT/gemm_bench" "$HERE/gemm_variants.metal" gc_64_32_128_2x2,gc_32_64_128_4x2,gb_64_128_256_4,gb_64_128_128_4 \
    "${MS:-4160,7820}" 0,1,2,3 8,16 | tee "$OUT/gemm.txt"
"$OUT/ggml_mulmat_bench" 2>/dev/null | grep "^ggml M=" | tee "$OUT/ggml.txt"
