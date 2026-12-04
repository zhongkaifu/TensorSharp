#!/usr/bin/env python3
"""nonce_prompts.py IN.txt OUT.jsonl N TAG: N copies of a whole-file prompt, each starting with a
unique first line, so no request can reuse another's prefix cache (fair TTFT across engines)."""
import json, sys
src, out, n, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
text = open(src, encoding="utf-8").read()
with open(out, "w", encoding="utf-8") as f:
    for i in range(n):
        f.write(json.dumps({"prompt": f"[request {tag}-{i}]\n" + text}, ensure_ascii=False) + "\n")
