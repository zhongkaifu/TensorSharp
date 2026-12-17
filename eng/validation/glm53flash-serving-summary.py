#!/usr/bin/env python3
"""Summarizes glm53flash-serving-bench.py runs: per arm (label + placement), the median over rounds of each round's median
over its repeats, with the spread over rounds ((max - min) / median, and min..max), as a markdown table and a JSON file.

Usage: glm53flash-serving-summary.py OUT_DIR [--json summary.json] [--md summary.md]
OUT_DIR holds <label>.<placement>.r<round>/result.json (the bench's layout).
"""
import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict

LOADED_RE = re.compile(r"(?:loaded in|in) ([\d.]+)\s*s\b")


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def loader_seconds(lines):
    for l in lines:
        if "[glm]" in l and " loaded " in l:
            m = re.search(r" in ([\d.]+)s", l)
            if m:
                return float(m.group(1))
        if "[glm-cuda]" in l and "loaded in" in l:
            m = re.search(r"loaded in ([\d.]+)s", l)
            if m:
                return float(m.group(1))
    for l in lines:
        m = re.search(r"model ready in ([\d.]+)s", l)
        if m:
            return float(m.group(1))
    return None


def round_metrics(run):
    m = {}
    plain, spec, reuse = (run["sessions"].get(k, {}) for k in ("plain", "spec", "reuse"))
    m["errors"] = [s.get("error") for s in (plain, spec, reuse) if s.get("error")]
    if plain.get("evict"):
        m["load_cold_ready_s"] = plain.get("ready_s")
        m["load_cold_loader_s"] = loader_seconds(plain.get("loader_lines", []))
    else:
        m["load_plain_ready_s"] = plain.get("ready_s")
    m["load_warm_ready_s"] = spec.get("ready_s")
    m["load_warm_loader_s"] = loader_seconds(spec.get("loader_lines", []))
    m["load_warm2_ready_s"] = reuse.get("ready_s")
    m["load_warm2_loader_s"] = loader_seconds(reuse.get("loader_lines", []))
    g = plain.get("greedy", [])
    m["decode_short_tps"] = med(r["decode_tps"] for r in g)
    m["decode_short_client_tps"] = med(r["client_decode_tps"] for r in g)
    m["ttft_short_s"] = med(r["ttft_s"] for r in g)
    m["greedy_eval_tokens"] = [r["eval_tokens"] for r in g]
    by = defaultdict(list)
    for r in plain.get("prefill", []):
        by[r["size"]].append(r)
    for size, rs in sorted(by.items()):
        m[f"prefill_{size}_tps"] = med(r["prefill_tps"] for r in rs)
        m[f"prefill_{size}_prompt_tokens"] = med(r["prompt_tokens"] for r in rs)
        m[f"ttft_{size}_s"] = med(r["ttft_s"] for r in rs)
        m[f"decode_after_{size}_tps"] = med(r["decode_tps"] for r in rs)
    c = plain.get("concurrency", [])
    m["conc4_aggregate_tps"] = med(x["aggregate_tps"] for x in c)
    m["conc4_aggregate_decode_tps"] = med(x["aggregate_decode_tps"] for x in c)
    m["conc4_ttft_s"] = med(r["ttft_s"] for x in c for r in x["requests"])
    # --concurrency levels other than 4 (the bench's concurrency_by_c).
    for level, cc in (plain.get("concurrency_by_c") or {}).items():
        if level == "4":
            continue
        m[f"conc{level}_aggregate_tps"] = med(x["aggregate_tps"] for x in cc)
        m[f"conc{level}_aggregate_decode_tps"] = med(x["aggregate_decode_tps"] for x in cc)
    # --conc8 runs (S8/S9) file the C = 8 wave as concurrency8 only.
    if "conc8_aggregate_tps" not in m and plain.get("concurrency8"):
        c8 = plain["concurrency8"]
        m["conc8_aggregate_tps"] = med(x["aggregate_tps"] for x in c8)
        m["conc8_aggregate_decode_tps"] = med(x["aggregate_decode_tps"] for x in c8)
    np_, ns = plain.get("ngram_plain", []), spec.get("ngram", [])
    m["ngram_plain_tps"] = med(r["decode_tps"] for r in np_)
    m["ngram_spec_tps"] = med(r["decode_tps"] for r in ns)
    st = spec.get("ngram_stats_lines", [])
    drafted, accepted = sum(s["drafted"] for s in st), sum(s["accepted"] for s in st)
    m["ngram_drafted"], m["ngram_accepted"] = drafted, accepted
    m["ngram_acceptance"] = accepted / drafted if drafted else None
    m["ngram_stats_lines"] = len(st)
    m["ngram_lossless"] = (len(np_) == len(ns) and len(ns) > 0
                           and all(a["thinking"] == b["thinking"] and a["content"] == b["content"] for a, b in zip(np_, ns)))
    # The speculative sessions' free-text greedy prompts (spec: n-gram; nextn: the NextN head, the runtime family only) against
    # the plain session's streams of the same prompts: decode tok/s, acceptance, lossless.
    nextn = run["sessions"].get("nextn", {})
    for key, sess in (("ngram", spec), ("nextn", nextn)):
        if not sess:
            continue
        if sess.get("error"):
            m["errors"].append(sess["error"])
        sg = sess.get("greedy", [])
        if sg:
            m[f"{key}_greedy_tps"] = med(r["decode_tps"] for r in sg)
            st = sess.get("greedy_stats_lines", [])
            d_, a_ = sum(x["drafted"] for x in st), sum(x["accepted"] for x in st)
            m[f"{key}_greedy_acceptance"] = a_ / d_ if d_ else None
            m[f"{key}_greedy_lossless"] = (len(sg) == len(g) and all(a["thinking"] == b["thinking"] and a["content"] == b["content"]
                                                                       for a, b in zip(g, sg)))
            m[f"{key}_greedy_first_diff"] = [next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None if len(x) == len(y) else min(len(x), len(y)))
                                             for x, y in ((a["thinking"] + "\u241f" + a["content"], b["thinking"] + "\u241f" + b["content"]) for a, b in zip(g, sg))]
        if key == "nextn":
            nn = sess.get("ngram", [])
            m["nextn_ngramprompts_tps"] = med(r["decode_tps"] for r in nn)
            st = sess.get("ngram_stats_lines", [])
            d_, a_ = sum(x["drafted"] for x in st), sum(x["accepted"] for x in st)
            m["nextn_ngramprompts_acceptance"] = a_ / d_ if d_ else None
            m["nextn_ngramprompts_lossless"] = (len(np_) == len(nn) and len(nn) > 0
                                                and all(a["thinking"] == b["thinking"] and a["content"] == b["content"] for a, b in zip(np_, nn)))
            m["load_nextn_loader_s"] = loader_seconds(sess.get("loader_lines", []))
            m["load_nextn_ready_s"] = sess.get("ready_s")
    for key, sess in (("plain", plain), ("reuse", reuse)):
        for conv in sess.get("multiturn" if key == "reuse" else "multiturn_plain", []):
            for t in conv["turns"]:
                tag = f"mt_{key}_{conv['style']}_t{t['turn']}"
                m[tag + "_prompt_tokens"] = t["prompt_tokens"]
                m[tag + "_hit_tokens"] = t["cache_hit_tokens"]
                m[tag + "_ttft_s"] = t["ttft_s"]
                m[tag + "_done"] = t["done_reason"]
    for key, sess in (("plain", plain), ("spec", spec), ("reuse", reuse), ("nextn", nextn)):
        peaks = defaultdict(int)
        for s in sess.get("memory_samples", []):
            for gpu, mib in s.get("gpu_mib", {}).items():
                peaks[str(gpu)] = max(peaks[str(gpu)], mib)
        m[f"vram_peak_mib_{key}"] = dict(peaks)
        m[f"rss_peak_kib_{key}"] = max((s["proc"].get("VmHWM_kib", 0) for s in sess.get("memory_samples", [])), default=None)
        m[f"rss_anon_kib_{key}"] = max((s["proc"].get("RssAnon_kib", 0) for s in sess.get("memory_samples", [])), default=None)
        loaded = next((s for s in sess.get("memory_samples", []) if s["phase"] == "loaded"), None)
        m[f"vram_loaded_mib_{key}"] = loaded.get("gpu_mib") if loaded else None
    vision = run["sessions"].get("vision", {})
    if vision.get("images"):
        m["vision_correct"] = sum(1 for r in vision["images"] if r["correct"])
        m["vision_ttft_s"] = med(r["ttft_s"] for r in vision["images"])
        m["vision_prompt_tokens"] = med(r["prompt_tokens"] for r in vision["images"])
        m["vision_answers"] = [(r["name"], r["content"].strip()[:60], r["correct"]) for r in vision["images"]]
        m["load_vision_loader_s"] = loader_seconds(vision.get("loader_lines", []))
    m["placement_lines"] = plain.get("placement_lines", [])[:12]
    m["loader_lines"] = plain.get("loader_lines", [])
    m["warnings"] = sorted({w for w in plain.get("warnings", []) + spec.get("warnings", []) + reuse.get("warnings", [])
                            if not re.search(r"userInput=|assistantOutput=|fullInput=", w)})[:10]
    m["greedy_texts"] = [r["thinking"] + "␟" + r["content"] for r in g]
    return m


def spread(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    md = statistics.median(vals)
    return {"median": md, "min": min(vals), "max": max(vals), "n": len(vals),
            "rel_spread": (max(vals) - min(vals)) / md if md else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args()
    arms = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(a.out, "*", "result.json"))):
        with open(path) as f:
            run = json.load(f)
        arms[(run["label"], run["placement"])].append((run["round"], round_metrics(run)))
    summary = {}
    lines = []
    scalar_keys = None
    for (label, placement), rounds in sorted(arms.items()):
        rounds.sort()
        ms = [m for _, m in rounds]
        keys = sorted({k for m in ms for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        arm = {"rounds": [r for r, _ in rounds], "errors": [e for m in ms for e in m["errors"]]}
        for k in keys:
            arm[k] = spread(m.get(k) for m in ms)
        for key in ("plain", "spec", "reuse", "nextn"):
            gpus = sorted({g for m in ms for g in m[f"vram_peak_mib_{key}"]})
            arm[f"vram_peak_mib_{key}"] = {g: spread(m[f"vram_peak_mib_{key}"].get(g) for m in ms) for g in gpus}
        texts = [m["greedy_texts"] for m in ms]
        arm["greedy_identical_across_rounds"] = all(t == texts[0] for t in texts)
        arm["ngram_lossless_every_round"] = all(m["ngram_lossless"] for m in ms)
        for k in ("ngram_greedy_lossless", "nextn_greedy_lossless", "nextn_ngramprompts_lossless"):
            if any(k in m for m in ms):
                arm[k + "_every_round"] = all(m.get(k) for m in ms)
        for k in ("ngram_greedy_first_diff", "nextn_greedy_first_diff"):
            if any(k in m for m in ms):
                arm[k] = [m.get(k) for m in ms]
        arm["greedy_eval_tokens"] = [m["greedy_eval_tokens"] for m in ms]
        arm["vision_answers"] = [m.get("vision_answers") for m in ms if m.get("vision_answers")]
        arm["placement_lines"] = ms[0]["placement_lines"]
        arm["loader_lines"] = ms[0]["loader_lines"]
        arm["warnings"] = sorted({w for m in ms for w in m["warnings"]})[:10]
        arm["multiturn_done"] = {k: [m.get(k) for m in ms] for k in sorted(ms[0]) if k.endswith("_done")}
        summary[f"{label}|{placement}"] = arm
    # Greedy agreement between arms (first differing character per prompt, round 1 of each).
    keys = sorted(summary)
    firsts = {k: arms[tuple(k.split("|"))][0][1]["greedy_texts"] for k in keys}
    agreement = {}
    for i, a_ in enumerate(keys):
        for b_ in keys[i + 1:]:
            diffs = []
            for x, y in zip(firsts[a_], firsts[b_]):
                n = next((j for j in range(min(len(x), len(y))) if x[j] != y[j]), None)
                diffs.append(None if n is None and len(x) == len(y) else (n if n is not None else min(len(x), len(y))))
            agreement[f"{a_} ~ {b_}"] = diffs
    summary["_greedy_first_difference_chars"] = agreement

    def fmt(s, scale=1.0, digits=1):
        if not s:
            return "not measured"
        sp = s["rel_spread"]
        return f"{s['median'] * scale:.{digits}f} ({s['min'] * scale:.{digits}f}-{s['max'] * scale:.{digits}f}, {100 * sp:.1f}%)" if sp is not None else f"{s['median'] * scale:.{digits}f}"

    rows = [("load cold, ready (s)", "load_cold_ready_s", 1, 1), ("load cold, loader (s)", "load_cold_loader_s", 1, 1),
            ("load warm, ready (s)", "load_warm_ready_s", 1, 1), ("load warm, loader (s)", "load_warm_loader_s", 1, 1),
            ("load warm (2nd), loader (s)", "load_warm2_loader_s", 1, 1),
            ("decode, short prompt (tok/s)", "decode_short_tps", 1, 2), ("TTFT, short prompt (ms)", "ttft_short_s", 1000, 0)]
    sizes = sorted({int(k.split("_")[1]) for arm in summary.values() if isinstance(arm, dict) for k in arm
                    if k.startswith("prefill_") and k.endswith("_tps")} | {512, 2048, 4096, 16384})
    for size in sizes:
        rows += [(f"prefill ~{size} (tok/s)", f"prefill_{size}_tps", 1, 1), (f"TTFT ~{size} (ms)", f"ttft_{size}_s", 1000, 0),
                 (f"decode after ~{size} (tok/s)", f"decode_after_{size}_tps", 1, 2)]
    levels = sorted({int(k[4:].split("_")[0]) for arm in summary.values() if isinstance(arm, dict) for k in arm
                     if k.startswith("conc") and k.endswith("_aggregate_tps")} | {4})
    for level in (l for l in levels if l != 4):
        rows += [(f"C={level} aggregate (tok/s)", f"conc{level}_aggregate_tps", 1, 2),
                 (f"C={level} aggregate decode (tok/s)", f"conc{level}_aggregate_decode_tps", 1, 2)]
    rows += [("C=4 aggregate (tok/s)", "conc4_aggregate_tps", 1, 2), ("C=4 aggregate decode (tok/s)", "conc4_aggregate_decode_tps", 1, 2),
             ("C=8 aggregate (tok/s)", "conc8_aggregate_tps", 1, 2), ("C=8 aggregate decode (tok/s)", "conc8_aggregate_decode_tps", 1, 2),
             ("n-gram prompts, plain (tok/s)", "ngram_plain_tps", 1, 2), ("n-gram prompts, spec (tok/s)", "ngram_spec_tps", 1, 2),
             ("n-gram acceptance", "ngram_acceptance", 100, 1),
             ("free-text greedy, n-gram (tok/s)", "ngram_greedy_tps", 1, 2), ("free-text n-gram acceptance", "ngram_greedy_acceptance", 100, 1),
             ("free-text greedy, NextN (tok/s)", "nextn_greedy_tps", 1, 2), ("free-text NextN acceptance", "nextn_greedy_acceptance", 100, 1),
             ("n-gram prompts, NextN (tok/s)", "nextn_ngramprompts_tps", 1, 2), ("n-gram prompts, NextN acceptance", "nextn_ngramprompts_acceptance", 100, 1),
             ("load with NextN, ready (s)", "load_nextn_ready_s", 1, 1),
             ("images answered correctly", "vision_correct", 1, 0), ("image TTFT (ms)", "vision_ttft_s", 1000, 0),
             ("host RSS peak, plain (GiB)", "rss_peak_kib_plain", 1 / 1048576, 1), ("host RSS peak, spec (GiB)", "rss_peak_kib_spec", 1 / 1048576, 1),
             ("host RSS peak, reuse (GiB)", "rss_peak_kib_reuse", 1 / 1048576, 1)]
    lines.append("| metric | " + " | ".join(keys) + " |")
    lines.append("|---|" + "---|" * len(keys))
    for title, k, scale, digits in rows:
        lines.append(f"| {title} | " + " | ".join(fmt(summary[a_].get(k), scale, digits) for a_ in keys) + " |")
    for key in ("plain", "spec", "reuse", "nextn"):
        lines.append(f"| VRAM peak per GPU, {key} (MiB) | " + " | ".join(
            ", ".join(f"{g}: {summary[a_][f'vram_peak_mib_{key}'][g]['max']}" for g in sorted(summary[a_][f"vram_peak_mib_{key}"])) or "not measured"
            for a_ in keys) + " |")
    lines.append("| greedy identical across rounds | " + " | ".join(str(summary[a_]["greedy_identical_across_rounds"]) for a_ in keys) + " |")
    lines.append("| n-gram lossless every round | " + " | ".join(str(summary[a_]["ngram_lossless_every_round"]) for a_ in keys) + " |")
    for k, title in (("ngram_greedy_lossless_every_round", "free-text n-gram lossless every round"),
                     ("nextn_greedy_lossless_every_round", "free-text NextN lossless every round"),
                     ("nextn_ngramprompts_lossless_every_round", "n-gram prompts NextN lossless every round")):
        lines.append(f"| {title} | " + " | ".join(str(summary[a_].get(k, "not measured")) for a_ in keys) + " |")
    md = "\n".join(lines) + "\n\nCells: median over rounds of each round's median (min-max over rounds, (max-min)/median).\n"
    mt = ["", "Multi-turn (round medians): prompt tokens / served from cache / TTFT ms", ""]
    for a_ in keys:
        arm = summary[a_]
        for key in ("plain", "reuse"):
            for style in ("reply-echoed",):
                cells = []
                for t in range(3):
                    p = arm.get(f"mt_{key}_{style}_t{t}_prompt_tokens")
                    h = arm.get(f"mt_{key}_{style}_t{t}_hit_tokens")
                    tt = arm.get(f"mt_{key}_{style}_t{t}_ttft_s")
                    cells.append(f"t{t}: {p['median'] if p else '-'} / {h['median'] if h else '-'} / {tt['median'] * 1000 if tt else float('nan'):.0f}")
                mt.append(f"- {a_} {key} {style}: " + "; ".join(cells))
    md += "\n".join(mt) + "\n"
    print(md)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)


if __name__ == "__main__":
    main()
