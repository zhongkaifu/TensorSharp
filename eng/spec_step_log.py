#!/usr/bin/env python3
"""Per-window phase times of a TensorSharp server's speculative steps (TS_BATCHED_SPEC_LOG=1, optionally TS_DFLASH_TIMING=1).

Reads the server log's lines
  [batched-spec] n=1 window=8 kept=[3] draft=3.1 verify=9.8 commit=0.6 drafter=0.4 ms ...
  [dflash] per draft over 64: inject 0.00 ms, block (8 rows) 2.91 ms
and prints, by sequences and verify window, the steps' count, mean kept rows and the mean of each phase; then the drafter's
block timings. Usage: spec_step_log.py SERVER_LOG [SERVER_LOG ...]
"""
import re
import sys
from collections import defaultdict

step = re.compile(r"\[batched-spec\] n=(\d+) window=(\d+) kept=\[([\d,]*)\] draft=([\d.]+) verify=([\d.]+) commit=([\d.]+) "
                  r"drafter=([\d.]+) ms")
block = re.compile(r"\[dflash\] per draft over (\d+): inject ([\d.]+) ms, block \((\d+) rows\) ([\d.]+) ms")
for path in sys.argv[1:]:
    rows = defaultdict(list)
    blocks = defaultdict(list)
    for line in open(path, errors="replace"):
        m = step.search(line)
        if m:
            n, w = int(m.group(1)), int(m.group(2))
            kept = [int(x) for x in m.group(3).split(",") if x]
            rows[(n, w)].append((sum(kept) / max(1, len(kept)),) + tuple(float(m.group(i)) for i in range(4, 8)))
            continue
        m = block.search(line)
        if m:
            blocks[int(m.group(3))].append((float(m.group(2)), float(m.group(4))))
    print(f"== {path}")
    print(f"{'seqs':>4} {'window':>6} {'steps':>6} {'kept':>5} {'draft':>7} {'verify':>7} {'commit':>7} {'drafter':>8} {'sum':>7}  ms")
    total = [0, 0.0, 0.0]
    for (n, w), v in sorted(rows.items()):
        k = len(v)
        means = [sum(x[i] for x in v) / k for i in range(5)]
        s = sum(means[1:])
        total[0] += k
        total[1] += sum(x[0] for x in v)
        total[2] += sum(sum(x[1:]) for x in v)
        print(f"{n:4d} {w:6d} {k:6d} {means[0]:5.2f} {means[1]:7.2f} {means[2]:7.2f} {means[3]:7.2f} {means[4]:8.2f} {s:7.2f}")
    if total[0]:
        print(f"all steps {total[0]}: {total[1] / total[0]:.2f} kept rows a step, {total[2] / total[0]:.2f} ms a step, "
              f"{total[2] / max(1e-9, total[1]):.2f} ms a kept row (tokens: kept rows, the bonus included)")
    for rws, v in sorted(blocks.items()):
        print(f"drafter block {rws} rows: {len(v)} reports, inject {sum(x[0] for x in v) / len(v):.2f} ms, "
              f"block {sum(x[1] for x in v) / len(v):.2f} ms a draft")
