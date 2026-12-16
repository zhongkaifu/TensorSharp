#!/usr/bin/env python3
"""Paired comparison of two TeacherForcedNll runs over the same windows (a reference A and a candidate B).

Per scored position: the NLL difference B - A, its mean with a bootstrap 95% interval over positions (paired: the same
tokens), each run's perplexity and top-1 accuracy, and how often the two runs' argmax agree. The runs must have scored the
same targets (targets.i32 equal over the common prefix); a mismatch is refused.

usage: compare.py RUN_A RUN_B [--boot N] [--seed S]
"""
import argparse
import json
import math
import os
import random
import struct
import sys


def load(run):
    with open(os.path.join(run, "summary.json")) as f:
        summary = json.load(f)
    nll_bytes = open(os.path.join(run, "nll.f64"), "rb").read()
    n = len(nll_bytes) // 8
    nll = struct.unpack(f"<{n}d", nll_bytes)
    targets = struct.unpack(f"<{n}i", open(os.path.join(run, "targets.i32"), "rb").read()[: 4 * n])
    ids = open(os.path.join(run, "topk_ids.i32"), "rb").read()
    k = len(ids) // 4 // n if n else 0
    top1 = [struct.unpack_from("<i", ids, 4 * k * i)[0] for i in range(n)] if k else []
    return summary, nll, targets, top1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    sa, na, ta, pa = load(args.run_a)
    sb, nb, tb, pb = load(args.run_b)
    n = min(len(na), len(nb))
    if n == 0:
        sys.exit("no scored positions in common")
    if ta[:n] != tb[:n]:
        sys.exit("the runs scored different targets: not the same windows")
    d = [nb[i] - na[i] for i in range(n)]
    mean = sum(d) / n
    rng = random.Random(args.seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(args.boot))
    lo, hi = boots[int(0.025 * args.boot)], boots[int(0.975 * args.boot) - 1]
    mean_a, mean_b = sum(na[:n]) / n, sum(nb[:n]) / n
    out = {
        "positions": n,
        "nll_a": mean_a,
        "nll_b": mean_b,
        "ppl_a": math.exp(mean_a),
        "ppl_b": math.exp(mean_b),
        "delta_nll_b_minus_a": mean,
        "delta_ci95": [lo, hi],
        "identical_positions": sum(1 for x in d if x == 0.0) / n,
        "top1_acc_a": sum(1 for i in range(n) if pa and pa[i] == ta[i]) / n,
        "top1_acc_b": sum(1 for i in range(n) if pb and pb[i] == tb[i]) / n,
        "argmax_agreement": sum(1 for i in range(n) if pa and pb and pa[i] == pb[i]) / n,
        "complete_a": sa.get("complete"),
        "complete_b": sb.get("complete"),
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
