#!/bin/bash
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#
# Builds a committed CUDA PTX (TensorSharp.Backends.Cuda/native/ptx) the way the committed baseline is built, wherever it runs:
# nvcc 13.0.88 (no CUDA 13.0 toolkit needed: the pip wheels nvidia-cuda-nvcc==13.0.88 nvidia-cuda-runtime==13.0.96
# nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-cccl==13.0.85 in a venv; nvcc is then
# .../site-packages/nvidia/cu13/bin/nvcc), -ptx -arch=compute_75 -O3 --extra-device-vectorization (the project's
# CudaCommittedPtxArch and CudaNvccOptimizationFlags).
#
# nvcc names a file's internal-linkage symbols (CCCL's, e.g. _INTERNAL_9fa70c92_28_tensorsharp_graph_kernels_cu_...) after the
# CRC32 of the source's absolute path, so the same source built in another directory differs in those names only. The output
# keeps the reference PTX's hash (read from it), as if built where the reference was.
#
# Usage: eng/cuda-committed-ptx.sh NVCC KERNEL_DIR NAME REFERENCE_PTX OUT_PTX
#   KERNEL_DIR: the directory holding NAME.cu and the headers it includes (native/kernels, or a revision's copy of it).
#   REFERENCE_PTX: the committed PTX whose path hash the output keeps (the file being replaced, or the parent revision's).
# To prove the toolchain, build the parent revision's kernels against the parent's committed PTX and compare: they must be
# equal byte for byte (cmp); then build the new source against the same reference.
set -euo pipefail
if [ $# -ne 5 ]; then sed -n '9,25p' "$0" | sed 's/^# \{0,1\}//'; exit 2; fi
nvcc=$1; dir=$2; name=$3; ref=$4; out=$5
"$nvcc" --version | grep -q "V13.0.88" || { echo "$nvcc is not nvcc 13.0.88" >&2; exit 2; }
want=$(grep -o "_INTERNAL_[0-9a-f]\{8\}_[0-9]*_${name}_cu_" "$ref" | head -1 | cut -d_ -f3)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$dir" && "$nvcc" -ptx -arch=compute_75 -O3 --extra-device-vectorization -o "$tmp/out.ptx" "$name.cu")
got=$(grep -o "_INTERNAL_[0-9a-f]\{8\}_[0-9]*_${name}_cu_" "$tmp/out.ptx" | head -1 | cut -d_ -f3 || true)
if [ -n "$want" ] && [ -n "$got" ] && [ "$want" != "$got" ]; then
  sed "s/_${got}_\([0-9]*_${name}_cu_\)/_${want}_\1/g" "$tmp/out.ptx" > "$out"
  echo "$name: built; path hash $got kept as the reference's $want"
else
  cp "$tmp/out.ptx" "$out"
  echo "$name: built (no path hash to keep)"
fi
