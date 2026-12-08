#!/usr/bin/env python3
"""Summarize matrix.sh's output: per model, traffic and configuration, the median over every timed run of both rounds
(each RESULT line is one process's median of its runs; the run lines are read from the logs), the spread (max - min over
median, %), the round medians, bytes a decode step, and whether every configuration of a model and traffic gave the same
tokens (digest).

    eng/GreedyRowsBench/summarize.py OUT_DIR
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RUN = re.compile(r"^RUN \d+ tok/s (\S+) decode_tok/s (\S+) itl_ms p50 (\S+) p95 (\S+) max (\S+) bytes/step (\S+) steps (\d+) digest (\S+)")


def main(out: Path) -> int:
    rows = defaultdict(lambda: defaultdict(list))  # (model, traffic, config) -> metric -> values
    rounds = defaultdict(lambda: defaultdict(list))
    digests = defaultdict(set)  # (model, traffic) -> digests
    order = []
    for log in sorted(out.glob("*.log")):
        parts = log.name[:-4].split(".")
        model, traffic, config, rnd = ".".join(parts[:-3]), parts[-3], parts[-2], parts[-1]
        key = (model, traffic, config)
        if key not in order:
            order.append(key)
        for line in log.read_text(errors="replace").splitlines():
            m = RUN.match(line)
            if not m:
                continue
            tok, dec, p50, p95, mx, bps, steps, dig = m.groups()
            for name, v in (("tok/s", tok), ("decode tok/s", dec), ("p50 ms", p50), ("p95 ms", p95), ("bytes/step", bps)):
                rows[key][name].append(float(v))
            rounds[key][rnd].append(float(dec))
            digests[(model, traffic)].add(dig)
    metrics = ["tok/s", "decode tok/s", "p95 ms", "p50 ms", "bytes/step"]
    print("| model | traffic | config | runs | " + " | ".join(metrics) + " | decode tok/s by round | same tokens |")
    print("|" + "---|" * (len(metrics) + 6))
    for key in sorted(order, key=lambda k: (k[0], ["all-greedy", "all-random", "seven-plus-one"].index(k[1]), k[2])):
        model, traffic, config = key
        cells = []
        for name in metrics:
            v = rows[key][name]
            if not v:
                cells.append("-")
                continue
            med = statistics.median(v)
            spread = (max(v) - min(v)) / med * 100 if med else 0
            cells.append(f"{med:,.0f}" if name == "bytes/step" else f"{med:.1f} ({spread:.0f}%)" if "tok" in name else f"{med:.2f} ({spread:.0f}%)")
        by_round = ", ".join(f"{r}: {statistics.median(v):.1f}" for r, v in sorted(rounds[key].items()))
        same = "yes" if len(digests[(model, traffic)]) == 1 else f"NO ({len(digests[(model, traffic)])} digests)"
        print(f"| {model} | {traffic} | {config} | {len(rows[key]['tok/s'])} | " + " | ".join(cells) + f" | {by_round} | {same} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
