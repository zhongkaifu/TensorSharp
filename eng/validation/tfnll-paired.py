#!/usr/bin/env python3
"""Pairs two eng/TeacherForcedNll corpus runs over the same tokens (a reference A and a candidate B): per chunk NLL, the paired
difference of the chunk NLLs (mean, standard error, t over chunks), the perplexity ratio, and per scored position the
argmax agreement, McNemar's test on argmax correctness, the mean |dNLL| of the target token, and the top-10 overlap. These
are the quantities of the real-weight quality gates in docs/design/glm53flash-unified.md section 6.1; between two legacy
placements they are the legacy's own spread.

Usage: tfnll-paired.py RUN_A RUN_B [--json out.json]
Each RUN is a TeacherForcedNll output directory (summary.json, targets.i32, nll.f64, topk_ids.i32, topk_lp.f32).
"""
import argparse
import array
import json
import math
import os


def load(run):
    s = json.load(open(os.path.join(run, "summary.json")))

    def arr(name, code):
        a = array.array(code)
        with open(os.path.join(run, name), "rb") as f:
            a.frombytes(f.read())
        return a

    k = s["topk"]
    return s, arr("targets.i32", "i"), arr("nll.f64", "d"), arr("topk_ids.i32", "i"), arr("topk_lp.f32", "f"), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json")
    a = ap.parse_args()
    sa, ta, na, ia, la, k = load(a.a)
    sb, tb, nb, ib, lb, kb = load(a.b)
    assert k == kb
    ca = {r["chunk"]: r for r in sa["chunk_rows"]}
    cb = {r["chunk"]: r for r in sb["chunk_rows"]}
    common = sorted(set(ca) & set(cb))
    for c in common:
        assert ca[c]["tokens_sha256"] == cb[c]["tokens_sha256"], f"chunk {c} scored different tokens"
    per = sa["scored_per_chunk"]
    assert per == sb["scored_per_chunk"]
    n = len(common) * per
    # Rows are stored in chunk order from first_chunk; both runs start at the same chunk here.
    assert sa["first_chunk"] == sb["first_chunk"]
    rows = range(n)
    assert all(ta[i] == tb[i] for i in rows), "the runs scored different target tokens"
    d = [(cb[c]["nll_sum"] - ca[c]["nll_sum"]) / per for c in common]
    mean_d = sum(d) / len(d)
    se = math.sqrt(sum((x - mean_d) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else float("nan")
    nll_a, nll_b = sum(na[i] for i in rows) / n, sum(nb[i] for i in rows) / n
    agree = sum(1 for i in rows if ia[i * k] == ib[i * k])
    a_right = [ia[i * k] == ta[i] for i in rows]
    b_right = [ib[i * k] == tb[i] for i in rows]
    b01 = sum(1 for x, y in zip(a_right, b_right) if x and not y)
    c10 = sum(1 for x, y in zip(a_right, b_right) if y and not x)
    mcnemar = (abs(b01 - c10) - 1) ** 2 / (b01 + c10) if b01 + c10 > 0 else 0.0
    p_mcnemar = math.erfc(math.sqrt(mcnemar / 2)) if mcnemar > 0 else 1.0
    abs_d = [abs(nb[i] - na[i]) for i in rows]
    overlap = sum(len(set(ia[i * k:(i + 1) * k]) & set(ib[i * k:(i + 1) * k])) for i in rows) / (n * k)
    # Top-k |dlogprob| on the reference's top-k ids that the candidate also lists.
    dl, cnt = 0.0, 0
    for i in rows:
        mb = {ib[i * k + j]: lb[i * k + j] for j in range(k)}
        for j in range(k):
            t = ia[i * k + j]
            if t in mb:
                dl += abs(mb[t] - la[i * k + j])
                cnt += 1
    out = {
        "a": a.a, "b": a.b, "chunks": len(common), "scored": n, "ctx": sa["ctx"],
        "ppl_a": math.exp(nll_a), "ppl_b": math.exp(nll_b), "ppl_ratio": math.exp(nll_b - nll_a),
        "chunk_mean_dnll": mean_d, "chunk_se": se, "t": mean_d / se if se and se == se and se > 0 else None,
        "argmax_agreement": agree / n, "top1_a": sum(a_right) / n, "top1_b": sum(b_right) / n,
        "mcnemar_a_only": b01, "mcnemar_b_only": c10, "mcnemar_p": p_mcnemar,
        "mean_abs_dnll_target": sum(abs_d) / n, "se_abs_dnll_target": math.sqrt(sum((x - sum(abs_d) / n) ** 2 for x in abs_d) / (n - 1) / n),
        "topk_overlap": overlap, "topk_mean_abs_dlogprob": dl / cnt if cnt else None,
        "bit_identical_nll": all(na[i] == nb[i] for i in rows),
    }
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
