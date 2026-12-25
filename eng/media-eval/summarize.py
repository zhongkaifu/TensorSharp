#!/usr/bin/env python3
"""summarize.py: markdown tables from media_eval.py's run records and score.py's scores.

    summarize.py --runs <out>/runs/*.jsonl [--scores <out>/scores/*.jsonl] [--reference ts-metal] --out <out>/media.md

Every number is the median of the measured (non-warm-up) requests of its cell, with min-max and n; a cell with one
request shows that one value and n=1. Nothing is extrapolated: an arm that did not run a cell has no row, and requests
that were refused, unsupported, failed or not measured are listed with the engine's own reason.
Standard library only.
"""
import argparse
import json
import os
import statistics
import sys
from collections import OrderedDict, defaultdict


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def med(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def cell(values, digits=2, unit=""):
    """'median (min-max)' of the values, or '-' when there are none; one value prints alone."""
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    m = statistics.median(values)
    if len(values) == 1 or min(values) == max(values):
        return f"{m:.{digits}f}{unit}"
    return f"{m:.{digits}f}{unit} ({min(values):.{digits}f}-{max(values):.{digits}f})"


def gib(value):
    return None if value is None else value / (1 << 30)


def table(header, rows, align=None):
    if not rows:
        return ["(no rows)", ""]
    align = align or ["l"] + ["r"] * (len(header) - 1)
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" if a == "l" else "---:" for a in align) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out + [""]


def stage(record, key):
    return (record.get("stages") or {}).get(key)


def memory_cells(records):
    def peak(record, key):
        return ((record.get("memory") or {}).get("peaks") or {}).get(key)

    def baseline(record, key):
        return ((record.get("memory") or {}).get("baseline") or {}).get(key)

    footprint = [gib(peak(r, "lifetime_max_footprint_bytes")) for r in records]
    rss = [gib(peak(r, "tree_rss_bytes")) for r in records]
    wired = [gib(peak(r, "system_wired_bytes") - baseline(r, "system_wired_bytes"))
             if peak(r, "system_wired_bytes") is not None and baseline(r, "system_wired_bytes") is not None else None for r in records]
    wired_abs = [gib(peak(r, "system_wired_bytes")) for r in records]
    vram = [peak(r, "tree_gpu_mib") / 1024.0 if peak(r, "tree_gpu_mib") else None for r in records]
    return cell(footprint, 1), cell(rss, 1), cell(wired, 1), cell(wired_abs, 1), cell(vram, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--scores", nargs="*", default=[])
    parser.add_argument("--reference", help="arm the ratio columns compare against (default: the first TensorSharp arm seen)")
    parser.add_argument("--out", help="markdown file to write (default: stdout)")
    parser.add_argument("--title", default="Media evaluation")
    parser.add_argument("--preface", help="a markdown file placed under the title (method notes, limits; never numbers)")
    parser.add_argument("--appendix", action="append", default=[], help="markdown files appended as they are (probe results, notes)")
    args = parser.parse_args()

    runs = [r for path in args.runs for r in read_jsonl(path)]
    scores = [s for path in args.scores for s in read_jsonl(path)]
    lines = [f"# {args.title}", ""]
    if args.preface:
        with open(args.preface, encoding="utf-8") as f:
            lines += f.read().rstrip().splitlines() + [""]
    if not runs:
        lines.append("No run records.")
    machines = sorted({r["machine"] for r in runs})
    for machine in machines:
        mine = [r for r in runs if r["machine"] == machine]
        host = mine[-1].get("host", {})
        lines += [f"## Machine `{machine}`", "",
                  f"{host.get('cpu', host.get('platform', ''))}, {host.get('platform', '')}"
                  + (f", memory {int(host['memory_bytes']) / (1 << 30):.0f} GiB" if host.get("memory_bytes") else "")
                  + (f", GPUs {host['gpus']}" if host.get("gpus") else "")
                  + (f", cgroup memory.max {host['cgroup_memory_max']}, cpu.max {host['cgroup_cpu_max']}" if host.get("cgroup_memory_max") else ""),
                  "", f"Records: {len(mine)} ({min(r['date'] for r in mine)} to {max(r['date'] for r in mine)}).", ""]
        for family in sorted({r["family"] for r in mine}):
            records = [r for r in mine if r["family"] == family]
            lines += family_section(machine, family, records, [s for s in scores if s.get("machine") == machine and s.get("family") == family],
                                    args.reference)
        lines += provenance(mine)
    metas = [s for s in scores if s.get("type") == "meta"]
    if metas:
        lines += ["## Metric checkpoints", ""]
        meta = metas[-1]
        for name, info in (meta.get("checkpoints") or {}).items():
            if not info:
                continue
            described = ", ".join(f"{k} {v}" for k, v in info.items() if k != "files")
            lines.append(f"- **{name}**: {described}")
            for f in info.get("files", []):
                lines.append(f"  - `{f['file']}` {f['bytes']:,} bytes, sha256 `{f['sha256']}`")
        lines += [f"- score.py version {meta.get('score_version')}, device {meta.get('device')}, Python {meta.get('python')}", ""]
    for path in args.appendix:
        with open(path, encoding="utf-8") as f:
            lines += f.read().rstrip().splitlines() + [""]
    text = "\n".join(lines) + "\n"
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.out} ({len(lines)} lines)")
    else:
        sys.stdout.write(text)
    return 0


def family_section(machine, family, records, scores, reference):
    lines = [f"### {family}", ""]
    cli = [r for r in records if r.get("mode") == "cli" and r.get("purpose", "measure") == "measure"]
    ok = [r for r in cli if r.get("status") == "ok"]
    arms = list(OrderedDict.fromkeys(r["arm"] for r in cli))
    if reference is None:
        reference = next((a for a in arms if any(r["arm"] == a and r["engine"].get("engine") == "TensorSharp" for r in cli)), None)

    # ---- timing: one row per (cell, arm) --------------------------------------------------------------------
    groups = OrderedDict()
    for r in ok:
        groups.setdefault((r["cell"], r["arm"]), []).append(r)
    rows, timing_rows = [], {}
    for (cell_id, arm), group in groups.items():
        measured = [r for r in group if not r.get("warmup")]
        warm = len(group) - len(measured)
        if not measured:
            continue
        timing_rows[(cell_id, arm)] = measured
    for (cell_id, arm), measured in timing_rows.items():
        ref = timing_rows.get((cell_id, reference))
        wall = [r["wall_seconds"] for r in measured]
        step = [stage(r, "step_steady_median") for r in measured]
        ratio = "-"
        if ref and arm != reference:
            ref_wall, ref_step = med([r["wall_seconds"] for r in ref]), med([stage(r, "step_steady_median") for r in ref])
            parts = [f"wall x{med(wall) / ref_wall:.2f}"]
            if med(step) and ref_step:
                parts.append(f"step x{med(step) / ref_step:.2f}")
            ratio = ", ".join(parts)
        footprint, rss, wired, wired_abs, vram = memory_cells(measured)
        memory = f"{footprint} / +{wired} wired" if wired != "-" else (f"{rss} RSS / {vram} VRAM" if vram != "-" else f"{rss} RSS")
        rows.append([f"`{cell_id}`", f"`{arm}`", len(measured), cell(wall, 1), cell([stage(r, "load") for r in measured]),
                     cell([stage(r, "text") for r in measured]),
                     cell([(stage(r, "vision") or 0) + (stage(r, "vae_encode") or 0) if (stage(r, "vision") is not None or stage(r, "vae_encode") is not None) else None for r in measured]),
                     cell([stage(r, "step_first") for r in measured]), cell(step, 2), cell([stage(r, "denoise") for r in measured], 1),
                     cell([stage(r, "decode") for r in measured]), cell([stage(r, "audio_decode") for r in measured]), memory, ratio])
    if rows:
        lines += ["**Fresh process per request (CLI): seconds, median (min-max) of n measured requests after the warm-up.** "
                  "`load` is what the engine reports for reading weights; `first` is step 1 (it also compiles, uploads and stores "
                  "caches); `step` is the median of the later steps; memory is the process's peak footprint and the system's peak "
                  f"wired growth on macOS, peak RSS and the process's own VRAM on Linux. Ratios are against `{reference}` (above 1 = slower than it).", ""]
        lines += table(["cell", "arm", "n", "wall", "load", "text", "vision+VAE enc", "first", "step", "denoise", "decode", "audio", "peak memory (GiB)", f"vs {reference}"], rows,
                       ["l", "l"] + ["r"] * 12)

    # ---- where the reference arm is behind another engine, stage by stage ------------------------------------
    behind = []
    for (cell_id, arm), measured in timing_rows.items():
        ref = timing_rows.get((cell_id, reference))
        if not ref or arm == reference or measured[0]["engine"].get("engine") == ref[0]["engine"].get("engine"):
            continue
        for key, label in (("wall", "wall"), ("load", "load"), ("text", "text encode"), ("vae_encode", "VAE encode"), ("vision", "vision"),
                           ("step_first", "first step"), ("step_steady_median", "step (2..N)"), ("denoise", "denoise"),
                           ("decode", "VAE decode"), ("audio_decode", "audio decode")):
            get = (lambda r: r.get("wall_seconds")) if key == "wall" else (lambda r, k=key: stage(r, k))
            mine, theirs = med([get(r) for r in ref]), med([get(r) for r in measured])
            if mine is None or theirs is None or theirs <= 0:
                continue
            # A stage counts as behind when it is 5% and 0.2 s slower: smaller differences are inside the run-to-run spread.
            if mine > theirs * 1.05 and mine - theirs > 0.2:
                behind.append([f"`{cell_id}`", label, f"{mine:.2f}", f"`{arm}` {theirs:.2f}", f"x{mine / theirs:.2f}", f"+{mine - theirs:.2f} s"])
    if behind:
        lines += [f"**Where `{reference}` is behind another engine** (its median against the other arm's, stages at least 5% and 0.2 s slower; "
                  "the request's wall time first). A stage that is faster is not listed.", ""]
        lines += table(["cell", "stage", f"`{reference}` s", "other arm s", "ratio", "difference"], behind, ["l", "l", "r", "r", "r", "r"])

    # ---- sessions -----------------------------------------------------------------------------------------
    server = [r for r in records if r.get("mode") == "server"]
    if server:
        lines += ["**One loaded process, several requests (server session): seconds per request, median (min-max) over the rounds.** "
                  "Request 0 includes whatever the server loads lazily; `ready` is the time from process start to the server answering.", ""]
        groups = OrderedDict()
        for r in server:
            groups.setdefault((r["session"], r["arm"], r["request_index"], r["cell"]), []).append(r)
        rows = []
        for (session, arm, index, cell_id), group in groups.items():
            good = [r for r in group if r.get("status") == "ok"]
            rows.append([f"`{session}`", f"`{arm}`", index, f"`{cell_id}`", f"{len(good)}/{len(group)}", cell([r.get("wall_seconds") for r in good], 1),
                         cell([stage(r, "text") for r in good]), cell([stage(r, "step_steady_median") for r in good]),
                         cell([stage(r, "denoise") for r in good], 1), cell([stage(r, "decode") for r in good]),
                         cell([r.get("server_ready_seconds") for r in good], 1)])
        lines += table(["session", "arm", "request", "cell", "ok", "request wall", "text", "step", "denoise", "decode", "ready"], rows,
                       ["l", "l", "r", "l"] + ["r"] * 7)

    # ---- quality ------------------------------------------------------------------------------------------
    outputs = [s for s in scores if s.get("type") == "output"]
    pairs = [s for s in scores if s.get("type") == "pair"]
    if outputs:
        lines += quality_tables(outputs, pairs)

    # ---- everything that did not produce a measurement ----------------------------------------------------
    other = [r for r in records if r.get("status") != "ok"]
    if other:
        seen, rows = set(), []
        for r in other:
            key = (r["cell"], r["arm"], r.get("status"))
            if key in seen:
                continue
            seen.add(key)
            rows.append([f"`{r['cell']}`", f"`{r['arm']}`", r.get("status"), str(r.get("reason", ""))[:300].replace("|", "/")])
        lines += ["**Not measured** (the engine's own reason; none of these is counted anywhere above).", ""]
        lines += table(["cell", "arm", "status", "reason"], rows, ["l", "l", "l", "l"])
    return lines


def quality_tables(outputs, pairs):
    lines = []

    def metric(s, key):
        return (s.get("metrics") or {}).get(key)

    # Per arm over text-to-image cells: CLIP and OCR.
    t2i = [s for s in outputs if s.get("kind") == "t2i"]
    if t2i:
        by_group = OrderedDict()
        for s in t2i:
            by_group.setdefault((s["variant"], s["size"], s["arm"]), []).append(s)
        rows = []
        for (variant, size, arm), group in by_group.items():
            text = [s for s in group if metric(s, "ocr_exact") is not None]
            zh = [s for s in text if "zh" in s.get("tags", [])]
            en = [s for s in text if "zh" not in s.get("tags", [])]
            rows.append([f"{variant} @ {size}", f"`{arm}`", len(group), mean_text([metric(s, "clip") for s in group]),
                         mean_text([metric(s, "ocr_exact") for s in text], 3), mean_text([metric(s, "ocr_similarity") for s in text], 3),
                         mean_text([metric(s, "ocr_similarity") for s in en], 3), mean_text([metric(s, "ocr_similarity") for s in zh], 3),
                         f"{sum(1 for s in group if s.get('same_bytes_every_run'))}/{len(group)}"])
        lines += ["**Text-to-image quality by program.** CLIP = 100 x cosine (ViT-L/14) of picture and prompt description, mean over the "
                  "pictures (n); OCR over the prompts that ask for lettering: `exact` = share of the asked strings found exactly, "
                  "`sim` = mean 1 - normalized edit distance to the best-matching recognized text (EN / ZH = prompts without / with Chinese "
                  "lettering); `same bytes` = cells whose every finished run wrote an identical file.", ""]
        lines += table(["set", "arm", "pictures", "CLIP mean (min-max)", "OCR exact", "OCR sim", "OCR sim EN", "OCR sim ZH", "same bytes"], rows,
                       ["l", "l"] + ["r"] * 7)
        # Per-prompt table (first seed columns merged): CLIP and OCR sim per arm.
        arms = list(OrderedDict.fromkeys(s["arm"] for s in t2i))
        per_case = OrderedDict()
        for s in t2i:
            per_case.setdefault((s["variant"], s["size"], s["case"]), {}).setdefault(s["arm"], []).append(s)
        rows = []
        for (variant, size, case), by_arm in per_case.items():
            row = [f"`{case}` ({variant}, {size})"]
            for arm in arms:
                group = by_arm.get(arm, [])
                clip = mean_text([metric(s, "clip") for s in group], 1, spread=False)
                ocr = mean_text([metric(s, "ocr_similarity") for s in group], 2, spread=False)
                row.append(f"{clip}" + (f" / {ocr}" if ocr != "-" else "") + (f" (n={len(group)})" if group else ""))
            rows.append(row)
        lines += ["Per prompt: CLIP (and OCR similarity where the prompt asks for lettering), mean over the seeds.", ""]
        lines += table(["case"] + [f"`{a}`" for a in arms], rows, ["l"] + ["r"] * len(arms))

    edits = [s for s in outputs if s.get("kind") in ("edit", "masked_edit", "multi_ref")]
    if edits:
        rows = []
        for s in edits:
            m = s.get("metrics") or {}
            preserved = "-"
            if m.get("preserved_exact") is not None:
                preserved = "exact" if m["preserved_exact"] else f"{m.get('outside_differing_pixels')} px differ (max {m.get('outside_max_abs_difference')})"
            rows.append([f"`{s['cell']}`", f"`{s['arm']}`", fmt(m.get("clip"), 1), fmt(m.get("clip_directional"), 3),
                         "identical" if (m.get("source_psnr_outside") is None and "outside_max_abs_difference" in m) else fmt(m.get("source_psnr_outside"), 1),
                         preserved, fmt(m.get("inside_mean_abs_difference"), 1)])
        lines += ["**Edits.** `CLIP dir` = cosine between the picture's change (result - source, CLIP image space) and the instruction's "
                  "(target text - source text); `outside PSNR` = result against source outside the case's box (the mask for masked edits); "
                  "`kept pixels` = whether every pixel outside a mask is the source's; `inside change` = mean absolute difference inside the box (0-255).", ""]
        lines += table(["cell", "arm", "CLIP", "CLIP dir", "outside PSNR (dB)", "kept pixels", "inside change"], rows, ["l", "l"] + ["r"] * 5)

    videos = [s for s in outputs if (s.get("metrics") or {}).get("frames") is not None]
    if videos:
        rows = []
        for s in videos:
            m = s["metrics"]
            audio = "none" if not m.get("audio_present") else (f"{m.get('audio_seconds', 0):.2f}s {m.get('audio_rate')} Hz x{m.get('audio_channels')}, "
                                                              f"peak {m.get('audio_peak', 0):.3f}, rms {m.get('audio_rms', 0):.3f} ({m.get('audio_source')})")
            rows.append([f"`{s['cell']}`", f"`{s['arm']}`", f"{m.get('frames')} @ {fmt(m.get('fps'), 0)} fps, {m.get('width')}x{m.get('height')}",
                         fmt(m.get("clip"), 1), fmt(m.get("clip_min_frame"), 1), fmt(m.get("temporal_lpips"), 4), fmt(m.get("warp_error"), 2), audio])
        lines += ["**Video.** CLIP over up to 8 evenly spaced frames (mean, lowest frame); `temporal LPIPS` = mean LPIPS between consecutive "
                  "frames (lower = steadier; a still clip also scores low); `warp error` = mean |frame - next frame warped back along Farneback "
                  "flow| (0-255; lower = motion that flow explains); audio as decoded from the file.", ""]
        lines += table(["cell", "arm", "frames", "CLIP mean", "CLIP min", "temporal LPIPS", "warp error", "audio"], rows, ["l", "l", "l"] + ["r"] * 4 + ["l"])

    if pairs:
        by_pair = OrderedDict()
        for p in pairs:
            by_pair.setdefault((p["arm_a"], p["arm_b"], p["variant"], p["size"], p.get("kind"), p["same_noise"]), []).append(p)
        rows = []
        for (a, b, variant, size, kind, same), group in by_pair.items():
            comparable = [p for p in group if (p.get("metrics") or {}).get("comparable")]
            identical = sum(1 for p in comparable if p["metrics"].get("identical"))
            rows.append([f"`{a}` vs `{b}`", f"{kind}, {variant} @ {size}", "yes" if same else "no", len(comparable), identical,
                         cell([p["metrics"].get("psnr") for p in comparable], 1), cell([p["metrics"].get("ssim") for p in comparable], 3),
                         cell([p["metrics"].get("lpips") for p in comparable], 3)])
        lines += ["**Engine against engine on the same cell: median (min-max) over the cells.** With `same noise` = yes the two engines "
                  "started from the same initial latent, so the figures measure the implementations (kernels, precision, encoders); with "
                  "no they drew different pictures and the figures are not a parity measure. `identical` counts cells with the same pixels.", ""]
        lines += table(["pair", "cells", "same noise", "n", "identical", "PSNR (dB)", "SSIM", "LPIPS"], rows, ["l", "l", "l"] + ["r"] * 5)
    return lines


def fmt(value, digits):
    return "-" if value is None else f"{value:.{digits}f}"


def mean_text(values, digits=1, spread=True):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    mean = sum(values) / len(values)
    if not spread or len(values) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ({min(values):.{digits}f}-{max(values):.{digits}f})"


def provenance(records):
    lines = ["### Engines and files", ""]
    arms = OrderedDict()
    for r in records:
        arms.setdefault(r["arm"], r)
    rows = []
    for arm, r in arms.items():
        engine = r.get("engine", {})
        source, ggml = engine.get("source") or {}, engine.get("ggml") or {}
        rows.append([f"`{arm}`", engine.get("engine", ""), engine.get("backend", ""),
                     f"`{(source.get('commit') or '')[:12]}` {source.get('describe') or ''}" + (f" ({source.get('dirty_files')} uncommitted)" if source.get("dirty_files") else ""),
                     f"`{(ggml.get('commit') or '')[:12]}`", " ".join(engine.get("extra_args") or []) or "-", engine.get("build") or "-"])
    lines += table(["arm", "engine", "backend", "source", "ggml", "extra arguments", "build"], rows, ["l"] * 7)
    files = OrderedDict()
    for r in records:
        for f in r.get("models") or []:
            files.setdefault((r.get("model_set"), f["role"]), f)
    rows = [[f"`{model_set}`", role, f"`{os.path.basename(f['path'])}`", f"{f['bytes']:,}", f"`{f.get('sha256') or 'not hashed'}`",
             {True: "yes", False: "NO", None: "no pin"}[f.get("matches_pin")]] for (model_set, role), f in files.items()]
    lines += table(["model set", "role", "file", "bytes", "sha256", "matches TensorSharp's config pin"], rows, ["l", "l", "l", "r", "l", "l"])
    return lines


if __name__ == "__main__":
    sys.exit(main())
