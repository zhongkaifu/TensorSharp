#!/usr/bin/env python3
"""Freezes the legacy's second arithmetic on a GLM-5.3 Flash lane (decision D33 of docs/design/glm53flash-unified.md) into the test
project's fixture InferenceWeb.Tests/Fixtures/Glm5Next/LegacyRealWeights/second-arithmetic.json, which Glm5NextSecondArithmetic
reads: on a lane where the legacy has two arithmetics (its native ggml_cuda executor and its direct-CUDA engine), real-weight
greedy streams are held to how far the legacy's other arithmetic parts from the lane's own greedy streams.

Input: a tfnll-cases-compare.py --json report whose reference (A) is the lane's legacy greedy streams (eng/TeacherForcedNll
--cases on glm53flash-greedy-cases.py's recordings) and one of whose runs is the legacy's other arithmetic teacher-forced on them.
The lane's entry keeps the counts (positions, argmax = forced, near-tie and hard partings), each stream's first parting (position,
gap in nats by the reference's own top-10 margins, the reference's rank of the other token) and every parting's position, so a
candidate on the same cases can be compared position by position (tfnll-cases-compare.py --second).

Usage: glm53flash-freeze-second-arithmetic.py COMPARE.json RUN LANE FIXTURE.json --reference TEXT --second TEXT --recorded TEXT
       RUN: the run's key in COMPARE.json (a path), or a unique substring of it.
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("compare")
    ap.add_argument("run")
    ap.add_argument("lane")
    ap.add_argument("fixture")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--recorded", required=True)
    a = ap.parse_args()
    report = json.load(open(a.compare))
    keys = [k for k in report["runs"] if a.run == k or a.run in k]
    if len(keys) != 1:
        raise SystemExit(f"run '{a.run}' matches {len(keys)} of {list(report['runs'])}")
    run = report["runs"][keys[0]]
    tie = report["tie_nats"]
    cases, firsts = [], {f["name"]: f["first"] for f in run["first_partings"]}
    for c in run["cases"]:
        f = firsts.get(c["name"])
        cases.append({
            "name": c["name"], "tokens": c["tokens"], "argmax_forced": c["argmax_forced"],
            "first": None if f is None else {"pos": f["pos"], "gap": f["gap_by_ref"], "rank": f["ref_rank_of_ours"],
                                              "near_tie": f["near_tie"]},
            "near_tie": [p["pos"] for p in c["near_tie"]],
            "hard": [{"pos": p["pos"], "gap": p["gap_by_ref"]} for p in c["hard"]],
        })
    gaps = [f["gap"] for f in (c["first"] for c in cases) if f is not None]
    if any(g is None for g in gaps):
        # A first parting outside the reference's top 4 has no gap by its margins: the record would have no widest to hold.
        raise SystemExit("a first parting lies outside the reference's top 4: no finite gap to freeze")
    lane = {
        "reference": a.reference, "second": a.second, "recorded": a.recorded, "tie_nats": tie,
        "positions": run["positions"], "argmax_forced": run["argmax_forced"], "near_tie": run["near_tie"], "hard": run["hard"],
        "streams": len(cases), "streams_identical": sum(1 for c in cases if c["first"] is None),
        "first_near_tie": sum(1 for g in gaps if g <= tie), "first_hard": sum(1 for g in gaps if g > tie),
        "widest_first_nats": max(gaps) if gaps else 0.0,
        "cases": cases,
    }
    fixture = json.load(open(a.fixture)) if os.path.exists(a.fixture) else {"rule": "D33", "lanes": {}}
    fixture["lanes"][a.lane] = lane
    with open(a.fixture, "w") as f:
        json.dump(fixture, f, indent=1)
        f.write("\n")
    print(f"{a.lane}: {lane['streams']} streams, {lane['streams_identical']} identical, first partings {lane['first_near_tie']} near-tie / "
          f"{lane['first_hard']} hard (widest {lane['widest_first_nats']:.4f} nat); {lane['hard']} hard of {lane['positions']} positions")


if __name__ == "__main__":
    main()
