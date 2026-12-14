#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Two runs of Glm5NextRuntimeRealWeightLayerProbeTests (the same forced stream on two lanes, or two builds) compared layer by
layer: at every probed position the relative L2 distance between the runs' rows after each layer (the streams' mean), the forced
token's log-probability in each, and, for the position named by --at, how much each layer adds to the distance against the other
positions' median (the layer where the position's rows move apart beyond the usual is the first one far above it).

Usage: glm53flash-layer-probe-compare.py RUN_A_DIR RUN_B_DIR [--at 81] [--top 8]"""
import argparse
import json
import math
import os
import statistics
import struct


def load(d):
    meta = json.load(open(os.path.join(d, "probe.json")))
    L, H = meta["layers"], meta["hidden"]
    raw = open(os.path.join(d, "layers.f32"), "rb").read()
    n = len(raw) // 4
    vals = struct.unpack(f"<{n}f", raw)
    rows = {}
    for i, r in enumerate(meta["rows"]):
        base = i * L * H
        rows[r["pos"]] = [vals[base + l * H: base + (l + 1) * H] for l in range(L)]
    return meta, rows


def rel(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / den) if den > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--at", type=int, default=81)
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()
    ma, ra = load(args.a)
    mb, rb = load(args.b)
    assert ma["layers"] == mb["layers"] and ma["hidden"] == mb["hidden"], "the runs' geometries differ"
    L = ma["layers"]
    pos = sorted(set(ra) & set(rb))
    lpa = {r["pos"]: r for r in ma["rows"]}
    lpb = {r["pos"]: r for r in mb["rows"]}
    print(f"A: {ma['backend']} x{ma['stages']} ({args.a}); B: {mb['backend']} x{mb['stages']} ({args.b}); case {ma['case']}, "
          f"positions {pos[0]}..{pos[-1]}, {L} layers")
    dist = {p: [rel(ra[p][l], rb[p][l]) for l in range(L)] for p in pos}
    print(f"{'pos':>4s} {'forced lp A':>11s} {'lp B':>9s} {'|dlp|':>7s}  relL2 after layers 0, 10, 20, 30, 40, last")
    for p in pos:
        d = dist[p]
        print(f"{p:4d} {lpa[p]['lp']:11.4f} {lpb[p]['lp']:9.4f} {abs(lpa[p]['lp'] - lpb[p]['lp']):7.4f}  "
              + " ".join(f"{d[l]:.2e}" for l in (0, 10, 20, 30, 40, L - 1) if l < L))
    if args.at not in dist:
        return
    others = [p for p in pos if p != args.at]
    print(f"\nposition {args.at}: each layer's distance and its growth over the layer before, against the other positions' medians")
    print(f"{'layer':>5s} {'relL2':>9s} {'others med':>10s} {'ratio':>7s} {'growth':>9s} {'others med':>10s} {'ratio':>7s}")
    rows = []
    for l in range(L):
        d = dist[args.at][l]
        med = statistics.median(dist[p][l] for p in others) if others else float("nan")
        g = d - (dist[args.at][l - 1] if l else 0.0)
        gmed = statistics.median(dist[p][l] - (dist[p][l - 1] if l else 0.0) for p in others) if others else float("nan")
        rows.append((l, d, med, g, gmed))
        print(f"{l:5d} {d:9.2e} {med:10.2e} {d / med if med else float('nan'):7.2f} {g:9.2e} {gmed:10.2e} "
              f"{g / gmed if gmed else float('nan'):7.2f}")
    print(f"\nlargest growth at {args.at} beyond the other positions' (layer, growth, their median):")
    for l, d, med, g, gmed in sorted(rows, key=lambda r: -(r[3] - r[4]))[:args.top]:
        print(f"  layer {l}: {g:.2e} against {gmed:.2e}")


if __name__ == "__main__":
    main()
