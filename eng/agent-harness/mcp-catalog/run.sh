#!/usr/bin/env bash
# Check every server of the built-in MCP catalog (TensorSharp.AgentHost/Mcp/mcp-catalog.json) end to end:
# a TensorSharp server started with --mcp <ids> -- the catalog's own entries, not a hand-written config --
# answers cases.json, each request naming its one server in "mcp_servers", with a real model. "time" is
# left off at start and turned on through POST /api/mcp/time, the Web UI's switch.
#
#   run.sh <TensorSharp.Server.Host.dll> <model.gguf> <backend> <out-dir> [tag] [case-regex]
#
# The server runs with HOME pointed at an empty directory: the memory server's file lands there rather
# than in the real ~/.tensorsharp, and npx and uvx start with empty caches, as on a new machine. Needs
# node (npx), uv (uvx), git, Google Chrome (playwright, chrome-devtools), ffmpeg, python3 and the network. Results:
# <out-dir>/<tag>/result.json and server.log.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
server=$1 model=$2 backend=$3
mkdir -p "$4"; out=$(cd "$4" && pwd)
tag=${5:-run} filter=${6:-}
run=$out/$tag
rm -rf "$run"; mkdir -p "$run/workspace" "$run/home"
sandbox=$run/workspace

# The workspace: a file to read, a Git repository with one commit and one untracked file.
printf 'Project notes\nAccess code: ORCHID-4471\n' > "$sandbox/notes.txt"
git -C "$sandbox" init -q
git -C "$sandbox" add notes.txt
git -C "$sandbox" -c user.name=E2E -c user.email=e2e@example.invalid commit -q -m "Record the heron budget"
printf 'draft\n' > "$sandbox/draft-plan.md"
# For the data, image and video servers: a CSV, an image and a five-second clip (ffmpeg).
printf 'region,quarter,revenue\nNorth,Q1,120\nNorth,Q2,150\nSouth,Q1,90\nSouth,Q2,130\n' > "$sandbox/sales.csv"
ffmpeg -loglevel error -y -f lavfi -i testsrc=size=640x480:rate=1 -frames:v 1 "$sandbox/photo.png"
ffmpeg -loglevel error -y -f lavfi -i testsrc=size=320x240:rate=25 -f lavfi -i sine=frequency=440:sample_rate=44100 \
  -t 5 -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$sandbox/clip.mp4"

# The page the browser case opens, served on loopback only.
python3 -m http.server 8765 --bind 127.0.0.1 --directory "$here/../mcp-real/site" > "$run/http.log" 2>&1 &
site=$!
trap 'kill $site 2>/dev/null || true' EXIT

# Every catalog server whose runtime is on PATH (a machine without Node skips the npx ones, and their
# cases); the cases of the servers left go to <run>/cases.json. The built-in computer server would work on
# the desktop of whoever runs this: ../computer checks it on a desktop of its own.
ids=$(python3 - "$here/../../../TensorSharp.AgentHost/Mcp/mcp-catalog.json" "$here/cases.json" "$run/cases.json" <<'PY'
import json, shutil, sys
text = "".join(line for line in open(sys.argv[1], encoding="utf-8") if not line.lstrip().startswith("//"))
runner = {"node": "npx", "uv": "uvx"}
listed = [s for s in json.loads(text)["servers"] if s.get("runtime") != "builtin"]
servers = [s for s in listed if s.get("runtime", "none") not in runner or shutil.which(runner[s["runtime"]])]
skipped = sorted({s["id"] for s in listed} - {s["id"] for s in servers})
if skipped:
    print("skipped (runtime not on PATH): " + ", ".join(skipped), file=sys.stderr)
ready = {s["id"] for s in servers}
cases = [c for c in json.load(open(sys.argv[2], encoding="utf-8")) if set(c.get("mcp_servers", [])) <= ready]
json.dump(cases, open(sys.argv[3], "w", encoding="utf-8"), indent=1)
print(",".join(s["id"] for s in servers if s["id"] != "time"))
PY
)
echo "catalog servers started with --mcp: $ids"

python3 "$here/../agent_harness_e2e.py" mcp --server "$server" --model "$model" --backend "$backend" \
  --port 5931 --max-context 32768 --max-tokens 600 --mcp "$ids" --mcp-cases "$run/cases.json" \
  ${filter:+--case-filter "$filter"} --server-cwd "$sandbox" \
  --server-env "TS_E2E_MCP_SANDBOX=$sandbox" --server-env "HOME=$run/home" \
  --out "$run/result.json" --log "$run/server.log"
