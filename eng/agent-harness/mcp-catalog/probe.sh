#!/usr/bin/env bash
# Start every server of the built-in MCP catalog as the Web UI's switch does and run one real call on each
# (smoke.json), without a model: eng/McpCatalogProbe. Catches a server that no longer starts or answers --
# a moved package, a dependency that broke it -- in a minute, where run.sh needs a model and much longer.
#
#   probe.sh <out-dir> [id,id,...]
#
# HOME stays the real one, so npx and uvx reuse their caches; pass a fresh HOME to see a first start.
# Needs node (npx), uv (uvx), git, Google Chrome, ffmpeg and the network. Result: <out-dir>/probe.json.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
mkdir -p "$1"; out=$(cd "$1" && pwd)
only=${2:-}
ws=$out/workspace
rm -rf "$ws" "$out/state"; mkdir -p "$ws"

# The workspace: a note, a Git repository with an untracked file, a CSV, an image and a short video.
printf 'Project notes\nAccess code: ORCHID-4471\n' > "$ws/notes.txt"
git -C "$ws" init -q
git -C "$ws" add notes.txt
git -C "$ws" -c user.name=E2E -c user.email=e2e@example.invalid commit -q -m "Record the heron budget"
printf 'draft\n' > "$ws/draft-plan.md"
printf 'region,quarter,revenue\nNorth,Q1,120\nNorth,Q2,150\nSouth,Q1,90\nSouth,Q2,130\n' > "$ws/sales.csv"
ffmpeg -loglevel error -y -f lavfi -i testsrc=size=640x480:rate=1 -frames:v 1 "$ws/photo.png"
ffmpeg -loglevel error -y -f lavfi -i testsrc=size=320x240:rate=25 -f lavfi -i sine=frequency=440:sample_rate=44100 \
  -t 5 -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$ws/clip.mp4"

dotnet build "$root/eng/McpCatalogProbe/McpCatalogProbe.csproj" -c Release -o "$out/bin" -v q -nologo > "$out/build.log"
# Run from the workspace: a server writes beside it (Playwright's .playwright-mcp), not in the repository.
cd "$ws"
dotnet "$out/bin/McpCatalogProbe.dll" --smoke "$here/smoke.json" --workspace "$ws" --state "$out/state" \
  --out "$out/probe.json" --parallel 6 ${only:+--only "$only"}
