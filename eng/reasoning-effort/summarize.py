#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Summarize effort_e2e.py reports: perf arms (perf-<i>-<arm>.json) and level runs (levels/<name>.json).

usage: summarize.py <dir with perf/ and/or levels/>
"""

import glob
import json
import os
import statistics
import sys


def perf(directory):
    arms = {}
    answers = {}
    for path in sorted(glob.glob(os.path.join(directory, "perf", "perf-*.json"))):
        arm = os.path.basename(path).rsplit("-", 1)[1].split(".")[0]
        rows = json.load(open(path))["rows"]
        arms.setdefault(arm, []).extend(rows)
        for r in rows:
            answers.setdefault((r["prompt"]), set()).add(r["answer_sha"])
    if not arms:
        return
    print("perf (no level, think on): median over all arms' requests")
    for arm, rows in arms.items():
        print(f"  {arm:6s} n={len(rows):3d} ttft_ms={statistics.median(r['ttft_ms'] for r in rows):7.1f} "
              f"decode_tok_s={statistics.median(r['tok_per_sec'] for r in rows):6.2f} "
              f"tokens={sum(r['tokens'] for r in rows)}")
    same = all(len(v) == 1 for v in answers.values())
    print(f"  answers identical across every arm and repeat: {same} "
          f"({', '.join(f'p{k}:{len(v)} distinct' for k, v in sorted(answers.items()))})")


def levels(directory):
    for path in sorted(glob.glob(os.path.join(directory, "levels", "*.json"))):
        report = json.load(open(path))
        name = os.path.basename(path)[:-5]
        print(f"\n{name}: {json.dumps(report.get('capability'))}  load {report.get('load_seconds')} s, "
              f"peak wired {report.get('peak_wired_gb')} GB")
        print(f"  {'level':6s} {'acc':>7s} {'reason.mean':>11s} {'reason.max':>10s} {'tokens':>7s} {'sec':>7s} "
              f"{'budget':>6s} {'no-ans':>6s}")
        shas = {}
        for level, block in report["levels"].items():
            s = block["summary"]
            shas[level] = [r["answer_sha"] for r in block["rows"]]
            print(f"  {level:6s} {s['correct']:>3d}/{s['n']:<3d} {s['mean_reasoning_tokens']:11.0f} "
                  f"{s['max_reasoning_tokens']:10d} {s['mean_tokens']:7.0f} {s['total_seconds']:7.0f} "
                  f"{s['budget_closes']:6d} {s['empty_answers']:6d}")
        default = (report.get("capability") or {}).get("default")
        if "none" in shas and default in shas:
            print(f"  no level == '{default}' (the default) answer for answer: {shas['none'] == shas[default]}")


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "artifacts/effort"
    perf(d)
    levels(d)
