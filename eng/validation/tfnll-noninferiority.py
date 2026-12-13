#!/usr/bin/env python3
"""The top-10 non-inferiority gate of docs/design/glm53flash-unified.md section 6.1 on eng/TeacherForcedNll corpus runs: a
candidate C (the runtime) is held to a reference R (the legacy on the same lane and placement) no further than a NOISE run N (the
legacy's own second arithmetic on that lane: the same placement at another micro-batch, say) is from R, plus a 10% margin.

Per scored position i of the chunks all three runs share: x_i = the mean |dlogprob| over R's top-10 ids that the other run also
lists, for C (xc_i) and for N (xn_i); d_i = xc_i - xn_i. The gate fails if mean(d) - 2.33 SE > 0.10 x mean(xn) (the legacy's lane
mean), SE from the per-chunk means of d (positions within a window are correlated; the per-position SE is printed too). The same
for the forced token's |dNLL|. McNemar on argmax correctness (argmax == the corpus token), C against N: fail if p < 0.01.

Usage: tfnll-noninferiority.py REF CAND NOISE [--json out.json]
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

    return s, arr("targets.i32", "i"), arr("nll.f64", "d"), arr("topk_ids.i32", "i"), arr("topk_lp.f32", "f"), s["topk"]


def topk_dist(ir, lr, ix, lx, i, k):
    m = {ix[i * k + j]: lx[i * k + j] for j in range(k)}
    s, n = 0.0, 0
    for j in range(k):
        t = ir[i * k + j]
        if t in m:
            s += abs(m[t] - lr[i * k + j])
            n += 1
    return s / n if n else 0.0


def stats(d, per):
    n = len(d)
    mean = sum(d) / n
    se_pos = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    chunks = [sum(d[c * per:(c + 1) * per]) / per for c in range(n // per)]
    cm = sum(chunks) / len(chunks)
    se_chunk = math.sqrt(sum((x - cm) ** 2 for x in chunks) / (len(chunks) - 1) / len(chunks)) if len(chunks) > 1 else float("nan")
    return mean, se_pos, se_chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("noise")
    ap.add_argument("--json")
    a = ap.parse_args()
    sr, tr, nr, ir, lr, k = load(a.ref)
    sc, tc, nc, ic, lc, _ = load(a.cand)
    sn, tn, nn, i_n, ln, _ = load(a.noise)
    per = sr["scored_per_chunk"]
    assert per == sc["scored_per_chunk"] == sn["scored_per_chunk"]
    assert sr["first_chunk"] == sc["first_chunk"] == sn["first_chunk"]
    chunks = min(len(sr["chunk_rows"]), len(sc["chunk_rows"]), len(sn["chunk_rows"]))
    for c in range(chunks):
        assert sr["chunk_rows"][c]["tokens_sha256"] == sc["chunk_rows"][c]["tokens_sha256"] == sn["chunk_rows"][c]["tokens_sha256"]
    n = chunks * per
    xc = [topk_dist(ir, lr, ic, lc, i, k) for i in range(n)]
    xn = [topk_dist(ir, lr, i_n, ln, i, k) for i in range(n)]
    d = [p - q for p, q in zip(xc, xn)]
    fc = [abs(nc[i] - nr[i]) for i in range(n)]
    fn = [abs(nn[i] - nr[i]) for i in range(n)]
    fd = [p - q for p, q in zip(fc, fn)]
    lane = sum(xn) / n
    flane = sum(fn) / n
    m, sep, sec = stats(d, per)
    fm, fsep, fsec = stats(fd, per)
    c_right = [ic[i * k] == tr[i] for i in range(n)]
    n_right = [i_n[i * k] == tr[i] for i in range(n)]
    b01 = sum(1 for x, y in zip(n_right, c_right) if x and not y)
    c10 = sum(1 for x, y in zip(n_right, c_right) if y and not x)
    chi = (abs(b01 - c10) - 1) ** 2 / (b01 + c10) if b01 + c10 > 0 else 0.0
    p = math.erfc(math.sqrt(chi / 2)) if chi > 0 else 1.0
    se = sec if sec == sec else sep
    fse = fsec if fsec == fsec else fsep
    out = {
        "ref": a.ref, "cand": a.cand, "noise": a.noise, "chunks": chunks, "positions": n,
        "top10_cand_mean": sum(xc) / n, "top10_noise_mean (lane mean)": lane, "top10_d_mean": m, "top10_d_se_chunks": sec,
        "top10_d_se_positions": sep, "top10_margin": 0.10 * lane, "top10_fail": m - 2.33 * se > 0.10 * lane,
        "forced_cand_mean": sum(fc) / n, "forced_noise_mean": flane, "forced_d_mean": fm, "forced_d_se_chunks": fsec,
        "forced_d_se_positions": fsep, "forced_margin": 0.10 * flane, "forced_fail": fm - 2.33 * fse > 0.10 * flane,
        "top1_cand": sum(c_right) / n, "top1_noise": sum(n_right) / n, "mcnemar_noise_only": b01, "mcnemar_cand_only": c10,
        "mcnemar_p": p, "mcnemar_fail": p < 0.01 and b01 > c10,
    }
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
