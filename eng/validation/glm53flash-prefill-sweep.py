#!/usr/bin/env python3
"""Prefill and short-prompt TTFT probe against a running GLM-5.3 Flash server (stage S6 of docs/design/glm53flash-unified.md).

Starts nothing: point it at a server the caller launched (a legacy or a runtime tree, any placement, any diagnostic environment)
and it measures, with glm53flash-serving-bench.py's own helpers (the same corpus bodies, the same greedy requests):
  * short: the bench's 8 greedy prompts, 8 tokens each, PASSES times: the client TTFT and the server's prompt time;
  * prefill: corpus bodies of each SIZE tokens (a different body per repeat, the same bodies as the bench's prefill phase for the
    sizes it has), DECODE tokens each: prompt tok/s, TTFT and the decode tok/s after it.
One JSON line per request and a median line per measurement go to stdout; --json writes them all.

--gap-ms G waits G ms after each request before sending the next (default 0: back to back). A server that ends a reply's
stream a step before the step that forwards its last token finishes (main dbaad48c) starts a request sent the moment the
previous one ended a step later: a gap past one decode step measures TTFT without that hand-over. Each request's start-to-end
time (wall_s, the request's send to its stream's end) is reported beside TTFT.

Usage: glm53flash-prefill-sweep.py BENCH.py URL CORPUS LABEL [--sizes 512,1024,2048,4096,16384] [--repeats 3]
       [--decode 32] [--passes 2] [--gap-ms 0] [--json OUT.json]
"""
import argparse
import importlib.util
import json
import statistics
import sys
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("url")
    ap.add_argument("corpus")
    ap.add_argument("label")
    ap.add_argument("--sizes", default="512,1024,2048,4096,16384")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--gap-ms", type=float, default=0.0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("bench", a.bench)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    class S:
        pass

    srv = S()
    srv.base = a.url
    srv.model_name = json.load(urllib.request.urlopen(a.url + "/api/tags"))["models"][0]["name"]
    corpus = bench.Corpus(a.corpus)
    records, summary = [], {}
    bench.chat(srv, [{"role": "user", "content": "Say hello."}], 8)

    def keep(kind, r, **extra):
        if a.gap_ms > 0:
            time.sleep(a.gap_ms / 1000.0)
        r = {k: v for k, v in r.items() if k not in ("thinking", "content")}
        r.update(kind=kind, label=a.label, **extra)
        records.append(r)
        print(json.dumps(r), flush=True)
        return r

    ttft, prompt_ms, wall_ms = [], [], []
    for p in range(a.passes):
        for i, text in enumerate(bench.GREEDY_PROMPTS):
            r = keep("short", bench.chat(srv, [{"role": "user", "content": text}], 8), prompt=i, passno=p, gap_ms=a.gap_ms)
            ttft.append(r["ttft_s"] * 1000)
            prompt_ms.append(r["prompt_s"] * 1000)
            wall_ms.append(r["wall_s"] * 1000)
    summary["short"] = {"ttft_ms": statistics.median(ttft), "prompt_ms": statistics.median(prompt_ms),
                        "wall_ms": statistics.median(wall_ms), "n": len(ttft), "gap_ms": a.gap_ms}
    print(f"{a.label} short: TTFT {summary['short']['ttft_ms']:.1f} ms, server prompt {summary['short']['prompt_ms']:.1f} ms, "
          f"start to end {summary['short']['wall_ms']:.1f} ms (median of {len(ttft)}, gap {a.gap_ms:g} ms)", flush=True)

    for size in (int(s) for s in a.sizes.split(",") if s):
        tps, tt, dec = [], [], []
        for rep in range(a.repeats):
            q = "\n\nIn two sentences, what is the text above about?"
            body = corpus.body(srv, size, f"prefill-{size}-{rep}", q)
            r = keep("prefill", bench.chat(srv, [{"role": "user", "content": body + q}], a.decode), size=size, repeat=rep,
                     gap_ms=a.gap_ms)
            tps.append(r["prefill_tps"])
            tt.append(r["ttft_s"] * 1000)
            if r.get("decode_tps"):
                dec.append(r["decode_tps"])
        summary[str(size)] = {"prefill_tps": statistics.median(tps), "ttft_ms": statistics.median(tt),
                              "decode_tps": statistics.median(dec) if dec else None, "each_tps": tps}
        print(f"{a.label} ~{size}: prefill {statistics.median(tps):.1f} tok/s {[round(x, 1) for x in tps]}, "
              f"TTFT {statistics.median(tt):.0f} ms, decode {summary[str(size)]['decode_tps']}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"label": a.label, "summary": summary, "records": records}, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
