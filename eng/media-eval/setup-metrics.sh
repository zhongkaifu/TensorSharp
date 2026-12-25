#!/bin/bash
# setup-metrics.sh <venv dir>: creates the venv the media-eval metrics run in (CLIP, LPIPS, OCR, SSIM, video decode).
# Needs uv (https://docs.astral.sh/uv/) on PATH or at ~/.local/bin/uv, and network access for the wheels. The metric
# checkpoints themselves are fetched on first use by score.py (--fetch) into <venv>/checkpoints; see README.md.
set -euo pipefail
VENV=${1:?usage: setup-metrics.sh <venv dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
[ -x "$UV" ] || { echo "uv not found (install it, or put it on PATH)" >&2; exit 2; }
"$UV" venv --python 3.12 "$VENV"
EXTRA=()
# Linux: CPU-only torch wheels (the default Linux wheels bundle a CUDA runtime of several GB the metrics do not use).
[ "$(uname -s)" = Linux ] && EXTRA=(--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)
"$UV" pip install --python "$VENV/bin/python" ${EXTRA[@]+"${EXTRA[@]}"} -r "$HERE/requirements-metrics.txt"
"$UV" pip freeze --python "$VENV/bin/python" > "$VENV/media-eval-freeze.txt"
echo "metrics venv ready: $VENV ($(wc -l < "$VENV/media-eval-freeze.txt") packages; versions in $VENV/media-eval-freeze.txt)"
