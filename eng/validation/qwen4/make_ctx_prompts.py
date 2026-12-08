#!/usr/bin/env python3
"""Write long-context prompt files (one prompt per file, for oai_bench.py --whole-file).

usage: make_ctx_prompts.py WIKITEXT_RAW TOKENIZER_JSON OUTDIR [512 4096 16384 ...]
Each prompt is an instruction plus a WikiText-2 excerpt sized so that the user message
is the target token count (counted with the model's tokenizer.json; the chat template
adds roughly a dozen tokens).
"""
import sys, os
from tokenizers import Tokenizer
raw, tokjson, out = sys.argv[1:4]
targets = [int(x) for x in sys.argv[4:]] or [512, 4096, 16384]
tok = Tokenizer.from_file(tokjson)
head = ("Read the following encyclopedia excerpt carefully, then write a detailed, "
        "well-organized summary of it.\n\n")
text = open(raw, encoding="utf-8").read()
text = "\n".join(l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith("="))
ids = tok.encode(text).ids
hn = len(tok.encode(head).ids)
os.makedirs(out, exist_ok=True)
for t in targets:
    body = tok.decode(ids[: t - hn])
    p = head + body
    n = len(tok.encode(p).ids)
    name = f"ctx{t // 1024}k.txt" if t >= 1024 else f"ctx{t}.txt"
    with open(os.path.join(out, name), "w", encoding="utf-8") as f:
        f.write(p)
    print(name, "tokens", n, "chars", len(p))
