#!/usr/bin/env python3
"""Summarize an ABBA of the engine-comparison harness (benchmarks/engine_comparison/run_matrix.py results).

A run directory holds one results folder per pass (e.g. p1-base, p2-branch, p3-branch, p4-base, mag1, mag2), each with
the harness's per-cell JSON files. Cells are grouped by (model, scenario, concurrency, mtp) and every pass's value is
printed side by side, the passes of each arm (the folder name after its 'pN-' prefix) averaged, for:

  ttft      time to first token (ms)
  stream    (completion_tokens - 1) / (t_last - t_first): the client's window over the streamed tokens
  server    the engine's own decode timer (timings.predicted_per_second), 0 when the engine reports none
  same      (completion_tokens - 1) / (total_wall_ms - ttft_ms): one yardstick for every engine, whatever it reports
            (single-turn, one-request cells; a multi-turn cell's wall time covers every turn)
  agg       aggregate decode tok/s (concurrency > 1)
  wall      the cell's total wall time (ms)

Then each single-request cell's output text across passes (greedy runs: the TensorSharp passes should agree).

Usage: engine-comparison-abba.py RUN_DIR [--metrics ttft,stream,server,same,agg] [--json OUT]
"""
import argparse, glob, json, os, re, statistics, sys
from collections import defaultdict

METRICS = {
    "ttft": lambda d: d.get("ttft_ms") or 0.0,
    "stream": lambda d: d.get("stream_decode_tps", d.get("decode_tps")) or 0.0,
    "server": lambda d: d.get("server_decode_tps") or 0.0,
    "same": lambda d: same_yardstick(d),
    "agg": lambda d: d.get("aggregate_decode_tps") or 0.0,
    "wall": lambda d: d.get("total_wall_ms") or 0.0,
}


def same_yardstick(d):
    # A multi-turn cell's wall time covers every turn, its TTFT the last one's: no window to take.
    if (d.get("turns") or 1) > 1:
        return 0.0
    n = d.get("completion_tokens") or 0
    window = (d.get("total_wall_ms") or 0.0) - (d.get("ttft_ms") or 0.0)
    return (n - 1) / (window / 1000.0) if n > 1 and window > 0 else 0.0


def arm_of(folder):
    m = re.match(r"p\d+-(.*)", folder)
    if m:
        return m.group(1)
    return re.sub(r"\d+$", "", folder) or folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--metrics", default="ttft,stream,server,same,agg")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    metrics = [m for m in a.metrics.split(",") if m]
    passes = sorted(p for p in os.listdir(a.run_dir) if os.path.isdir(os.path.join(a.run_dir, p)))
    cells = defaultdict(dict)   # key -> pass -> record
    for p in passes:
        for f in glob.glob(os.path.join(a.run_dir, p, "*.json")):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            key = (d.get("model"), d.get("scenario"), d.get("concurrency", 1), bool(d.get("mtp")))
            cells[key][p] = d
    arms = []
    for p in passes:
        if arm_of(p) not in arms:
            arms.append(arm_of(p))
    out = {}
    order = ["text_short", "text_long", "multi_turn", "function_call", "json_mode", "prefill_8k", "prefill_32k"]
    for key in sorted(cells, key=lambda k: (k[0] or "", k[3], k[2], order.index(k[1]) if k[1] in order else 99, k[1] or "")):
        model, scenario, conc, mtp = key
        by = cells[key]
        print(f"\n{model} {scenario} c={conc}{' mtp' if mtp else ''}  " +
              "  ".join(f"{p}:{by[p].get('status','?')}{'' if by[p].get('requests_ok', conc) == conc else ' ' + str(by[p].get('requests_ok')) + '/' + str(conc)}"
                        for p in passes if p in by))
        for m in metrics:
            if (m == "agg" and conc <= 1) or (m == "same" and conc > 1):
                continue
            vals = {p: METRICS[m](by[p]) for p in passes if p in by and by[p].get("status") == "ok"}
            if not vals or all(v == 0 for v in vals.values()):
                continue
            means = {}
            for arm in arms:
                xs = [v for p, v in vals.items() if arm_of(p) == arm]
                if xs:
                    means[arm] = statistics.mean(xs)
            row = "  ".join(f"{p}={vals[p]:.1f}" for p in passes if p in vals)
            mean = "  ".join(f"{arm}={means[arm]:.1f}" for arm in arms if arm in means)
            print(f"  {m:7s} {row}   | mean {mean}")
            out.setdefault(f"{model}|{scenario}|c{conc}|{'mtp' if mtp else 'plain'}", {})[m] = {"passes": vals, "means": means}
    # Greedy outputs: each single-request cell's text in every pass, grouped by identical text.
    print("\noutputs (C=1 cells; passes with the same text share a letter)")
    same = differ = 0
    for key in sorted(cells, key=lambda k: (k[0] or "", k[3], order.index(k[1]) if k[1] in order else 99)):
        model, scenario, conc, mtp = key
        if conc != 1:
            continue
        by = cells[key]
        texts = {p: by[p].get("output_text") or "" for p in passes if p in by and by[p].get("status") == "ok"}
        letters, groups = {}, []
        for p, t in texts.items():
            if t not in groups:
                groups.append(t)
            letters[p] = "ABCDEFGHIJ"[groups.index(t)]
        ts_passes = [p for p in texts if not p.startswith("mag")]
        agree = len({texts[p] for p in ts_passes}) <= 1
        same += agree
        differ += not agree
        print(f"  {model} {scenario}{' mtp' if mtp else ''}: " + " ".join(f"{p}={letters[p]}" for p in texts)
              + ("" if agree else "   <- TensorSharp passes differ"))
    print(f"  TensorSharp passes identical in {same} of {same + differ} cells")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
