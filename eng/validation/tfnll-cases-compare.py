#!/usr/bin/env python3
"""Compares eng/TeacherForcedNll --cases runs over the same recorded continuations (a reference A, whose own greedy streams the
cases usually are, and candidates B...): per case and position, whether each run's argmax is the forced token, and where it is
not, whether the parting is a near-tie by the reference (docs/design/glm53flash-unified.md section 6.1: the candidate's token is in
A's top 4 at that step and less than TIE nats below A's token there); the first parting of each case (where a free-running greedy
stream of the candidate would leave A's), the mean |dlogprob| over A's top-10 ids both runs list, and the mean |d log p| of the
forced token. With a NOISE run (another arithmetic of the reference's own implementation on the same cases), the candidate's
distances are also put beside the noise's (the legacy's own spread).

With --second FIXTURE --lane LANE (InferenceWeb.Tests/Fixtures/Glm5Next/LegacyRealWeights/second-arithmetic.json, frozen by
glm53flash-freeze-second-arithmetic.py from such a report), every candidate also gets decision D33's verdict against the legacy's
second arithmetic on that lane (the same cases): hard first partings no more a stream than the record's (rounded down), the
widest first parting no wider than its widest, and hard partings by position not more frequent at p < 0.01 (an exact one-sided
sign test on the positions where one of the two parts hard and the other does not).

Usage: tfnll-cases-compare.py A/cases.json B/cases.json [C/cases.json ...] [--tie 0.05] [--json out.json]
       [--second FIXTURE --lane LANE]
"""
import argparse
import json
import math


def load(path):
    d = json.load(open(path))
    return {c["name"]: c for c in d["cases"]}, d


def compare(ref, cand, tie):
    out = {"cases": [], "positions": 0, "argmax_forced": 0, "near_tie": 0, "hard": 0, "first_partings": []}
    dl, dl_n, dt = 0.0, 0, 0.0
    for name, a in ref.items():
        b = cand.get(name)
        if b is None:
            out["cases"].append({"name": name, "missing": True})
            continue
        assert a["continuation_tokens"] == b["continuation_tokens"], f"{name}: different forced tokens"
        first, hard, near = None, [], []
        for ra, rb in zip(a["rows"], b["rows"]):
            out["positions"] += 1
            dt += abs(ra["lp"] - rb["lp"])
            mb = dict(zip(rb["top"], rb["top_lp"]))
            for t, lp in zip(ra["top"], ra["top_lp"]):
                if t in mb:
                    dl += abs(mb[t] - lp)
                    dl_n += 1
            if rb["rank"] == 1:
                out["argmax_forced"] += 1
                continue
            ours = rb["top"][0]
            lp_a = dict(zip(ra["top"], ra["top_lp"]))
            gap = ra["lp"] - lp_a[ours] if ours in ra["top"][:4] else None
            is_near = gap is not None and gap < tie
            rec = {"pos": ra["pos"], "forced": ra["t"], "ours": ours, "gap_by_ref": None if gap is None else round(gap, 5),
                   "ref_rank_of_ours": ra["top"].index(ours) + 1 if ours in ra["top"] else None, "near_tie": is_near}
            (near if is_near else hard).append(rec)
            if first is None:
                first = rec
        out["near_tie"] += len(near)
        out["hard"] += len(hard)
        out["first_partings"].append({"name": name, "tokens": len(a["rows"]), "first": first})
        out["cases"].append({"name": name, "tokens": len(a["rows"]), "argmax_forced": sum(1 for r in b["rows"] if r["rank"] == 1),
                             "near_tie": near, "hard": hard})
    out["top10_mean_abs_dlogprob"] = dl / dl_n if dl_n else None
    out["forced_mean_abs_dlogprob"] = dt / out["positions"] if out["positions"] else None
    out["argmax_forced_rate"] = out["argmax_forced"] / out["positions"] if out["positions"] else None
    out["streams_identical"] = sum(1 for f in out["first_partings"] if f["first"] is None)
    out["streams_parting_at_near_tie"] = sum(1 for f in out["first_partings"] if f["first"] is not None and f["first"]["near_tie"])
    out["streams_parting_hard"] = sum(1 for f in out["first_partings"] if f["first"] is not None and not f["first"]["near_tie"])
    return out


def d33(run, record):
    """Decision D33's verdict for a candidate run against a lane's second-arithmetic record (same cases)."""
    streams = len(run["first_partings"])
    firsts = [f["first"] for f in run["first_partings"] if f["first"] is not None]
    gaps = [float("inf") if f["gap_by_ref"] is None else f["gap_by_ref"] for f in firsts]
    tie = record["tie_nats"]
    hard_first = sum(1 for g in gaps if g > tie)
    allowed = record["first_hard"] * streams // record["streams"]
    widest = max(gaps) if gaps else 0.0
    mine = {(c["name"], h["pos"]) for c in run["cases"] for h in c["hard"]}
    theirs = {(c["name"], h["pos"]) for c in record["cases"] for h in c["hard"]}
    b, c = len(mine - theirs), len(theirs - mine)
    n = b + c
    # One-sided exact sign test: P(X >= b) for X ~ Binomial(n, 1/2).
    p = sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0
    ok = hard_first <= allowed and widest <= record["widest_first_nats"] and not (b > c and p < 0.01)
    return {"streams": streams, "hard_first": hard_first, "hard_first_allowed": allowed, "widest_first": widest,
            "widest_allowed": record["widest_first_nats"], "hard_positions": len(mine), "second_hard_positions": len(theirs),
            "only_candidate": b, "only_second": c, "sign_test_p": p, "pass": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--tie", type=float, default=0.05)
    ap.add_argument("--json")
    ap.add_argument("--second", help="the D33 second-arithmetic fixture")
    ap.add_argument("--lane", help="its lane (ggml_cuda, cuda, ggml_vulkan)")
    a = ap.parse_args()
    record = json.load(open(a.second))["lanes"][a.lane] if a.second else None
    ref, _ = load(a.ref)
    report = {"ref": a.ref, "tie_nats": a.tie, "runs": {}}
    for c in a.cands:
        cand, _ = load(c)
        r = compare(ref, cand, a.tie)
        report["runs"][c] = r
        print(f"{c}: {r['positions']} positions, argmax = forced {r['argmax_forced']} ({100 * r['argmax_forced_rate']:.2f}%), "
              f"partings near-tie {r['near_tie']}, hard {r['hard']}; streams identical {r['streams_identical']}, first parting at a "
              f"near-tie {r['streams_parting_at_near_tie']}, hard {r['streams_parting_hard']}; top-10 |dlp| {r['top10_mean_abs_dlogprob']:.4f}, "
              f"forced |dlp| {r['forced_mean_abs_dlogprob']:.4f}")
        for f in r["first_partings"]:
            print(f"   {f['name']}: " + ("identical" if f["first"] is None else
                  f"first parting at {f['first']['pos']} of {f['tokens']} (ref gap {f['first']['gap_by_ref']}, rank {f['first']['ref_rank_of_ours']}, "
                  f"{'near-tie' if f['first']['near_tie'] else 'HARD'})"))
        if record is not None:
            v = r["d33"] = d33(r, record)
            print(f"   D33 on {a.lane}: hard first partings {v['hard_first']} (at most {v['hard_first_allowed']}), widest "
                  f"{v['widest_first']:.4f} nat (at most {v['widest_allowed']:.4f}); hard positions {v['hard_positions']} vs the "
                  f"second arithmetic's {v['second_hard_positions']} (only ours {v['only_candidate']}, only theirs {v['only_second']}, "
                  f"one-sided sign test p {v['sign_test_p']:.3f}) -> {'PASS' if v['pass'] else 'FAIL'}")
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
