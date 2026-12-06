#!/usr/bin/env python3
"""Plot a declared hardware/engine matrix from long_context.py receipts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from oai_bench import pct


def receipt_rows(matrix, directory):
    prompts = {}
    for platform, engines in matrix["platforms"].items():
        for engine, config in engines.items():
            indexed = {}
            for pattern in config.get("receipts", []):
                for path in sorted(directory.glob(pattern)):
                    receipt = json.loads(path.read_text())
                    protocol = receipt["protocol"]
                    for case in receipt["cases"]:
                        prompt = (protocol, case["target_tokens"], case["repeat"])
                        if prompts.setdefault(prompt, case["sha256"]) != case["sha256"]:
                            raise ValueError(f"Different prompts for {prompt} in {path}")
                    for target in {case["target_tokens"] for case in receipt["cases"]}:
                        key = (protocol, receipt["concurrency"], target)
                        if key in indexed:
                            raise ValueError(f"Select one receipt for {platform}/{engine}/{key}: {path}")
                        indexed[key] = (path, receipt)
            for protocol in ("throughput", "retrieval"):
                for concurrency in matrix["concurrency"]:
                    for target in matrix["sizes"]:
                        row = {"platform": platform, "engine": engine, "speculation": config["speculation"],
                               "protocol": protocol, "concurrency": concurrency, "target_tokens": target,
                               "weights": None, "kv_dtype": None, "revision": None, "context_limit": None,
                               "notes": None, "receipt": None,
                               "status": "not_run", "reason": None, "passed": 0, "requests": concurrency,
                               "ttft_p50_s": None, "ttft_p90_s": None, "decode_p50_tok_s": None,
                               "e2e_output_tok_s": None, "overlap_s": None,
                               "retrieval_recovered": None, "retrieval_graded": None, "retrieval_expected": None}
                        entry = indexed.get((protocol, concurrency, target))
                        if entry:
                            path, receipt = entry
                            summarize_receipt(row, path, receipt, directory)
                        else:
                            reason = config.get("blocked") or config.get("blocked_concurrency", {}).get(str(concurrency))
                            if reason:
                                row.update(status="unavailable", reason=reason)
                        yield row


def summarize_receipt(row, path, receipt, directory):
    cases = [case for case in receipt["cases"] if case["target_tokens"] == row["target_tokens"]]
    passed = [case for case in cases if case["status"] == "ok"]
    complete = len(cases) >= row["concurrency"] and len(passed) == len(cases)
    status = ("ok" if complete else "partial" if passed else "failed") if receipt.get("ended_utc") else "unfinished"
    reasons = sorted({case.get("reason") or case["status"] for case in cases if case["status"] != "ok"})
    row.update(status=status, reason=" | ".join(reasons) or receipt.get("error"),
               passed=len(passed), requests=max(len(cases), row["concurrency"]), receipt=str(path.relative_to(directory)),
               weights=receipt["weights"], kv_dtype=receipt["kv_dtype"], revision=receipt["revision"],
               context_limit=receipt["context_limit"], notes=receipt.get("notes"))
    if row["protocol"] == "retrieval":
        row.update(retrieval_recovered=sum(case["retrieval_recovered"] for case in passed) if passed else None,
                   retrieval_graded=sum(len(case["needles"]) for case in passed),
                   retrieval_expected=sum(len(case["needles"]) for case in cases))
    elif status == "ok":
        ttft = [case["ttft_s"] for case in passed]
        row.update(ttft_p50_s=median(ttft), ttft_p90_s=pct(ttft, 0.9),
                   decode_p50_tok_s=median(case["decode_tok_s"] for case in passed))
        waves = {}
        for case in passed:
            waves.setdefault(case.get("wave", case["repeat"]), []).append(case["request"])
        durations = []
        overlaps = []
        for requests in waves.values():
            durations.append(max(r["t_end"] for r in requests) - min(r["t_start"] for r in requests))
            if len(requests) > 1:
                overlaps.append(max(0, min(r["t_last"] for r in requests) - max(r["t_first"] for r in requests)))
        row["e2e_output_tok_s"] = sum(case["completion_tokens"] for case in passed) / sum(durations)
        row["overlap_s"] = median(overlaps) if overlaps else None


def save_plot(figure, output, name):
    for extension in ("png", "svg"):
        figure.savefig(output / f"{name}.{extension}", dpi=170, facecolor=figure.get_facecolor())


def plot_performance(matrix, rows, output, plt, colors):
    sizes = matrix["sizes"]
    widths = matrix["concurrency"]
    platforms = list(matrix["platforms"])
    for field, title in (("ttft_p50_s", "Time to first token (seconds)"),
                         ("decode_p50_tok_s", "Decode per stream (tokens/s)")):
        figure, axes = plt.subplots(len(platforms), len(widths), figsize=(4.25 * len(widths), 3.05 * len(platforms) + 1),
                                   sharex=True, sharey="row", squeeze=False, layout="constrained")
        figure.suptitle(title, x=0.02, ha="left", fontsize=17, fontweight="bold")
        for platform, panels in zip(platforms, axes):
            for concurrency, axis in zip(widths, panels):
                axis.set_title(f"{platform}   |   C{concurrency}", loc="left", fontsize=10, fontweight="bold")
                axis.set_xticks(range(len(sizes)), [f"{size//1024}K" for size in sizes])
                axis.set_xlim(-0.35, len(sizes) - 0.65)
                axis.grid(axis="y", color="#dce2eb", linewidth=0.75)
                axis.spines[["top", "right"]].set_visible(False)
                if field == "ttft_p50_s":
                    axis.set_yscale("log")
                plotted = False
                for engine in matrix["platforms"][platform]:
                    points = {r["target_tokens"]: r[field] for r in rows if r["platform"] == platform
                              and r["concurrency"] == concurrency and r["engine"] == engine and r[field] is not None}
                    if not points:
                        continue
                    plotted = True
                    axis.plot(range(len(sizes)), [points.get(size, float("nan")) for size in sizes],
                              color=colors[engine], marker="o", linewidth=1.8, markersize=5)
                if not plotted:
                    axis.text(0.5, 0.5, "No completed lane", ha="center", va="center", transform=axis.transAxes, color="#596677")
        from matplotlib.lines import Line2D

        figure.legend(handles=[Line2D([], [], color=color, marker="o", label=engine) for engine, color in colors.items()],
                      loc="outside lower center", ncol=len(colors), frameon=False)
        save_plot(figure, output, "ttft" if field == "ttft_p50_s" else "decode")
        plt.close(figure)


def plot_coverage(matrix, rows, output, plt):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    sizes = matrix["sizes"]
    columns = [(width, size) for width in matrix["concurrency"] for size in sizes]
    states = {"not_run": 0, "unavailable": 1, "failed": 2, "unfinished": 3, "partial": 3, "ok": 4}
    palette = ["#f3f5f8", "#dce2eb", "#f7beae", "#f6dd9d", "#b5dec5"]
    for protocol in ("throughput", "retrieval"):
        figure, axes = plt.subplots(len(matrix["platforms"]), 1, figsize=(11, 2.45 * len(matrix["platforms"]) + 1),
                                   squeeze=False, layout="constrained")
        heading = "Benchmark coverage" if protocol == "throughput" else "Retrieval quality at 10%, 50%, and 90% depth"
        figure.suptitle(heading, x=0.02, ha="left", fontsize=16, fontweight="bold")
        for (platform, engines), (axis,) in zip(matrix["platforms"].items(), axes):
            indexed = {(r["engine"], r["concurrency"], r["target_tokens"]): r for r in rows
                       if r["platform"] == platform and r["protocol"] == protocol}
            grid = [[indexed[e, c, t] for c, t in columns] for e in engines]
            axis.imshow([[states[r["status"]] for r in lane] for lane in grid], aspect="auto",
                        cmap=ListedColormap(palette), vmin=-0.5, vmax=4.5)
            axis.set_title(platform, loc="left", fontsize=11, fontweight="bold")
            axis.set_yticks(range(len(engines)), [f"{e} · {v['speculation']}" for e, v in engines.items()])
            axis.set_xticks(range(len(columns)), [f"C{c}\n{t//1024}K" for c, t in columns], fontsize=8)
            axis.tick_params(length=0)
            for split in range(len(sizes), len(columns), len(sizes)):
                axis.axvline(split - 0.5, linewidth=1.5, color="white")
            for i, lane in enumerate(grid):
                for j, row in enumerate(lane):
                    if row["status"] not in {"ok", "partial"}:
                        continue
                    value = (f"{row['passed']}/{row['requests']}" if protocol == "throughput"
                             else f"{row['retrieval_recovered']}/{row['retrieval_expected']}")
                    axis.text(j, i, value, ha="center", va="center", fontsize=9)
            axis.spines[:].set_visible(False)
        figure.legend(handles=[Patch(color=color, label=label) for color, label in zip(
            palette, ("Not run", "Unavailable", "Failed", "Partial or unfinished", "Completed"))],
            loc="outside lower center", ncol=len(palette), frameon=False)
        save_plot(figure, output, "coverage" if protocol == "throughput" else "retrieval")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    matrix = json.loads(args.matrix.read_text())
    rows = list(receipt_rows(matrix, args.matrix.parent))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from matplotlib import pyplot as plt

    engines = dict.fromkeys(engine for platform in matrix["platforms"].values() for engine in platform)
    colors = dict(zip(engines, plt.get_cmap("tab10").colors))
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#172539", "axes.labelcolor": "#172539",
                         "xtick.color": "#405166", "ytick.color": "#405166"})
    plot_performance(matrix, rows, args.output, plt, colors)
    plot_coverage(matrix, rows, args.output, plt)


if __name__ == "__main__":
    main()
