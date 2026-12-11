#!/bin/bash
# Real MCP servers (the reference "everything" server over stdio and Streamable HTTP, the filesystem server,
# Playwright MCP) behind --mcp-config, driven by a real model:
#   run.sh <server.dll> <model.gguf> <backend> <out-dir> [tag]
# Needs node/npm; installs the pinned servers into <out-dir>/servers and Playwright's Chromium on first use.
# The browser only reaches the page this script serves on 127.0.0.1:8765 (--allowed-origins).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SERVER=$1 MODEL=$2 BACKEND=$3 OUT=$(mkdir -p "$4" && cd "$4" && pwd) TAG=${5:-model}
BIN=$OUT/servers/node_modules/.bin
if [ ! -x "$BIN/playwright-mcp" ]; then
  mkdir -p "$OUT/servers" && (cd "$OUT/servers" && echo '{"private":true}' > package.json &&
    npm install --no-fund --no-audit --ignore-scripts @modelcontextprotocol/server-everything@2.4.1 \
      @modelcontextprotocol/server-filesystem@2.4.2 @playwright/mcp@0.0.86 && ./node_modules/.bin/playwright install chromium) || exit 1
fi
rm -rf "$OUT/sandbox" && mkdir -p "$OUT/sandbox/docs" "$OUT/pw-out"
printf 'Project notes\nThe access code is ORCHID-4471.\nKeep this file.\n' > "$OUT/sandbox/notes.txt"
printf 'alpha\nbeta\n' > "$OUT/sandbox/docs/list.txt"
python3 -m http.server 8765 --bind 127.0.0.1 --directory "$HERE/site" > "$OUT/http-$TAG.log" 2>&1 &
HTTP=$!
# The same reference server over Streamable HTTP (one /mcp endpoint, sessions, SSE replies).
PORT=3011 "$BIN/mcp-server-everything" streamableHttp > "$OUT/everything-http-$TAG.log" 2>&1 &
MCP_HTTP=$!
trap 'kill $HTTP $MCP_HTTP' EXIT
for s in everything everything-http fs browser; do
  python3 -I "$HERE/../agent_harness_e2e.py" mcp --server "$SERVER" --model "$MODEL" --backend "$BACKEND" \
    --max-context 32768 --max-tokens 500 --mcp-config "$HERE/$s.mcp.json" --mcp-cases "$HERE/$s.cases.json" \
    --server-env TS_E2E_MCP_BIN="$BIN" --server-env TS_E2E_MCP_SANDBOX="$OUT/sandbox" --server-env TS_E2E_MCP_OUT="$OUT/pw-out" \
    --server-env TS_E2E_FAKE_SECRET=should-not-leak \
    --out "$OUT/$TAG-$s.json" --log "$OUT/$TAG-$s.log"
  echo "mcp-real $TAG $s exit=$?"
done
