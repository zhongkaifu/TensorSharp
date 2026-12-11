#!/usr/bin/env bash
# Installs this example into an existing ComfyUI checkout, then starts ComfyUI.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/ComfyUI" >&2
  exit 2
fi
COMFY="$(cd "$1" && pwd -P)"
DEMO_REPO="$(cd "$HERE/../../../.." && pwd -P)"
ENGINE="$(cd "${TENSORSHARP_REPO:-$DEMO_REPO}" && pwd -P)"
SERVER="${TENSORSHARP_SERVER_DLL:-$ENGINE/TensorSharp.Server.Host/bin/TensorSharp.Server.Host.dll}"
PYTHON="$COMFY/.venv/bin/python"

if [[ ! -x "$PYTHON" || ! -f "$COMFY/main.py" ]]; then
  echo "Prepare ComfyUI v0.40.0 and its .venv first (see README.md)." >&2
  exit 1
fi
if [[ ! -f "$SERVER" || ! -f "$ENGINE/examples/comfyui/__init__.py" ]]; then
  echo "Build TensorSharp.Server.Host first and set TENSORSHARP_REPO to the engine checkout." >&2
  exit 1
fi
mkdir -p "$COMFY/custom_nodes" "$COMFY/input"

link_node() {
  local source="$1" dest="$2"
  if [[ -L "$dest" && "$(readlink "$dest")" == "$source" ]]; then
    return
  fi
  if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Already exists: $dest. Use a clean ComfyUI checkout or move the conflicting node aside." >&2
    exit 1
  fi
  ln -s "$source" "$dest"
}
link_node "$ENGINE/examples/comfyui" "$COMFY/custom_nodes/comfyui_tensorsharp"
link_node "$HERE/custom_nodes/ts_source_refs" "$COMFY/custom_nodes/ts_source_refs"
link_node "$HERE/custom_nodes/ts_advanced_nodes" "$COMFY/custom_nodes/ts_advanced_nodes"

for file in "$HERE"/inputs/*.png; do
  dest="$COMFY/input/${file##*/}"
  if [[ -e "$dest" || -L "$dest" ]]; then
    cmp "$file" "$dest" || { echo "Existing input differs: $dest" >&2; exit 1; }
  else
    cp "$file" "$dest"
  fi
done

export TENSORSHARP_MODELS="${TENSORSHARP_MODELS:-$DEMO_REPO/models}"
mkdir -p "$TENSORSHARP_MODELS"
TENSORSHARP_MODELS="$(cd "$TENSORSHARP_MODELS" && pwd -P)"
export TENSORSHARP_SERVER_DLL="$SERVER"
export TENSORSHARP_COMFYUI_PROFILES="$HERE/profiles"
cd "$COMFY"
exec "$PYTHON" main.py --listen 127.0.0.1 --port "${COMFYUI_PORT:-8187}" \
  --cpu --disable-auto-launch --preview-method none
