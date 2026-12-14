#!/usr/bin/env python3
"""Summarize an ABBA run of the engine-comparison harness (benchmarks' run_matrix.py results), drafter cells included.

Layout: ROOT/<pass>/<engine>__<backend>__<model>__<scenario>[__mtp][__c4].json, one directory per pass (p1-<tree>, p2-<tree>,
..., mag1, mag2). For every scenario x drafter x concurrency cell it prints each arm's mean over its passes:
  decode   the harness's decode tok/s (each engine's own report);
  same     the same yardstick for every engine: (completion_tokens - 1) / (total_wall_ms - ttft_ms), C=1 only;
  agg      aggregate decode tok/s (C>1);
  ttft     time to first token, ms;
and, from the TensorSharp server logs (ROOT/<pass>/logs/tensorsharp__*__mtp.log), each tree's speculative totals: drafts
accepted / drafted, accepted per verify, verify and draft ms per verify step.

  specab_summary.py ROOT [--arms p1-base,p4-base:base p2-branch,p3-branch:branch mag1,mag2:mag]
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--arms", nargs="*", default=None,
                help="PASS[,PASS...]:NAME groups; default: every pass directory by its suffix after the first '-'")
a = ap.parse_args()

passes = sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d)))
arms = {}
if a.arms:
    for spec in a.arms:
        ps, name = spec.split(":")
        arms[name] = [p for p in ps.split(",") if p in passes]
else:
    for p in passes:
        name = p.split("-", 1)[1] if "-" in p else re.sub(r"\d+$", "", p)
        arms.setdefault(name, []).append(p)

cells = defaultdict(lambda: defaultdict(list))   # (model, scenario, mtp, c) -> arm -> [result]
for name, ps in arms.items():
    for p in ps:
        for f in glob.glob(os.path.join(a.root, p, "*.json")):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            key = (d.get("model"), d.get("scenario"), bool(d.get("mtp")), d.get("concurrency", 1))
            cells[key][name].append(d)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(v, w=7, p=1):
    return f"{v:{w}.{p}f}" if v is not None else " " * (w - 1) + "-"


names = list(arms)
print("cell".ljust(44) + "".join(f"| {n:^34s}" for n in names))
print(" " * 44 + "".join("|   decode    same     agg    ttft " for _ in names))
for key in sorted(cells, key=lambda k: (k[0] or "", k[3], k[2], k[1] or "")):
    model, sc, mtp, c = key
    line = f"{model} {sc} {'draft' if mtp else 'plain'} C={c}".ljust(44)
    for n in names:
        rs = [r for r in cells[key].get(n, []) if r.get("status") == "ok"]
        bad = len(cells[key].get(n, [])) - len(rs)
        dec = mean([r.get("decode_tps") for r in rs])
        same = mean([(r["completion_tokens"] - 1) / ((r["total_wall_ms"] - r["ttft_ms"]) / 1000)
                     for r in rs if c == 1 and (r.get("completion_tokens") or 0) > 1
                     and (r.get("total_wall_ms") or 0) > (r.get("ttft_ms") or 0)])
        agg = mean([r.get("aggregate_decode_tps") for r in rs]) if c > 1 else None
        ttft = mean([r.get("ttft_ms") for r in rs])
        line += f"| {fmt(dec)} {fmt(same)} {fmt(agg)} {fmt(ttft, 7, 0)}" + ("!" if bad else " ")
    print(line)

stat = re.compile(r"drafted=(\d+) accepted=(\d+) .*?verifySteps=(\d+) plainSteps=(\d+) .*?phaseMs draft=(\d+) verify=(\d+) "
                  r"commit=(\d+) .*?catchUp=(\d+) plain=(\d+)")
print("\nTensorSharp speculative totals (server logs, every drafted request of the pass):")
for n, ps in arms.items():
    for p in ps:
        for log in sorted(glob.glob(os.path.join(a.root, p, "logs", "tensorsharp__*__mtp*.log"))):
            tot = [0] * 9
            for line in open(log, errors="replace"):
                m = stat.search(line)
                if m:
                    tot = [x + int(y) for x, y in zip(tot, m.groups())]
            drafted, acc, vs, ps_, dr, ve, co, cu, pl = tot
            if vs == 0 and ps_ == 0:
                continue
            print(f"  {n:8s} {p:12s} {os.path.basename(log)[:60]:60s} accepted {acc}/{drafted} "
                  f"({100.0 * acc / max(1, drafted):.0f}%), {acc / max(1, vs):.2f}/verify, verify steps {vs}, plain {ps_}, "
                  f"per verify: draft {dr / max(1, vs):.1f} verify {ve / max(1, vs):.1f} commit {co / max(1, vs):.1f} ms, "
                  f"plain {pl / max(1, ps_):.1f} ms/step")
