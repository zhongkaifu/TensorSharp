#!/bin/bash
# Alternating (A B B A) clip comparison of two TensorSharp trees with WanAbProbe, each tree's probe built beforehand
# (dotnet build eng/validation/WanAbProbe -c Release in each), an idle gap between runs and the GPU's memory sampled.
#
#   abba.sh <tree-a> <tree-b> <out-dir> <group> <dit.gguf> <backend> <cases.json> <vae> <text-encoder> [gap-seconds]
#
# Writes <out-dir>/<group>-<backend>/{a-1,b-1,b-2,a-2}.{json,log,mem} and the frames' F32 dumps, and prints one line per
# run: its exit code, peak GPU memory (MiB) and wall times. Compare frames with
#   dotnet <tree>/eng/validation/WanAbProbe/bin/Release/net11.0/WanAbProbe.dll compare --a <x.f32> --b <y.f32>
# LoRA plug-ins: set TS_LORAS (a JSON array of {"path", "scale", "config"}) in the environment.
set -u
if [ $# -lt 9 ]; then sed -n 2,11p "$0"; exit 2; fi
A=$1 B=$2 OUT=$3 GROUP=$4 MODEL=$5 BACKEND=$6 CASES=$7 VAE=$8 TE=$9 GAP=${10:-20}
DIR=$OUT/$GROUP-$BACKEND
mkdir -p "$DIR"
run() { # tree label
  local tree=$1 label=$2 smi=
  if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$DIR/$label.mem" &
    smi=$!
  fi
  TS_VIDEO_TEXT_ENCODER=$TE TS_VIDEO_VAE=$VAE TS_WAN_HEARTBEAT_S=0 \
    dotnet "$tree/eng/validation/WanAbProbe/bin/Release/net11.0/WanAbProbe.dll" run --model "$MODEL" --backend "$BACKEND" \
    --cases "$CASES" --output "$DIR" --label "$label" --dump 1 > "$DIR/$label.log" 2>&1
  local rc=$?
  if [ -n "$smi" ]; then kill $smi; wait $smi 2> /dev/null; fi
  local peak=$( [ -s "$DIR/$label.mem" ] && sort -n "$DIR/$label.mem" | tail -1 || echo n/a)
  echo "$GROUP $BACKEND $label rc=$rc peak_mib=$peak $(grep -h '"wall_s"\|"denoise_s"' "$DIR/$label.json" | tr -d ' \n')"
  sleep "$GAP"
}
run "$A" a-1; run "$B" b-1; run "$B" b-2; run "$A" a-2
