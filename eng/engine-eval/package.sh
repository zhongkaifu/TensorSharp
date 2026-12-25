#!/usr/bin/env bash
# Assembles a self-contained copy of the harness for a machine without the repository checkout:
#   eng/engine-eval/package.sh <dest-dir>
# <dest-dir> gets the harness (run.py, summarize.py, evalcore/, suites/, specs/, tests/), the generated media set if
# there is one (media/: made once by gen_media.py, the same bytes on every machine) and, under _repo/, the few
# repository files the suites reuse (run.py looks there when it is not inside a checkout). Copy <dest-dir> anywhere
# (rsync -a --delete <dest-dir>/ host:/path/), then:  python3 /path/run.py --machine ... --engine ... --model ...
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
DEST=${1:?usage: package.sh <dest-dir>}
mkdir -p "$DEST/_repo"
rsync -a --delete --exclude '__pycache__' --exclude '_repo' --exclude '*.pyc' "$HERE/" "$DEST/"
for f in eng/openai-engine-perf.py eng/validation/openai-task-eval.py eng/validation/qwen4/data/gsm8k_test_first50.jsonl; do
  mkdir -p "$DEST/_repo/$(dirname "$f")"
  cp "$REPO/$f" "$DEST/_repo/$f"
done
( cd "$REPO" && { git rev-parse HEAD 2>/dev/null || echo unknown; } ) > "$DEST/_repo/REVISION"
echo "packaged $(find "$DEST" -type f | wc -l | tr -d ' ') files into $DEST (harness revision $(cat "$DEST/_repo/REVISION"))"
