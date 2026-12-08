#!/usr/bin/env python3
"""Plot benchmark JSON receipts with a run manifest. Requires matplotlib."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import runpy
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


OFF_COLOR = "#94a3b8"
ON_COLOR = "#0f766e"
FALLBACK_COLOR = "#f59e0b"
DEFAULT_SERIES = {"off": {"label": "Off", "color": OFF_COLOR}, "on": {"label": "On", "color": ON_COLOR}}
COVERAGE = {"measured": ("#dcfce7", "Measured"), "fallback": ("#fef3c7", "Fallback"),
            "blocked": ("#fee2e2", "Blocked"), "unavailable": ("#f1f5f9", "Unavailable"),
            "partial": ("#fef3c7", "Partial"), "unverified": ("#fef3c7", "Unverified")}
score_tagged_answer = runpy.run_path(str(Path(__file__).with_name("spec-engine-evaluation.py")))["score_tagged_answer"]


def median(values):
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def p95(values):
    present = sorted(value for value in values if value is not None)
    return present[math.ceil(0.95 * len(present)) - 1] if present else None


def scenario_key(key):
    context, concurrency = key
    return (int(context) if context != "short" else 0, concurrency)


def scenario_label(key, actual_tokens):
    context, concurrency = key
    prompt_size = median(actual_tokens)
    if context == "short":
        size = "Short" if prompt_size is None else f"Short (~{prompt_size:.0f} tokens)"
    else:
        size = f"Nominal {context}" if prompt_size is None else f"~{prompt_size / 1000:.0f}k tokens"
    return f"{size}  /  C={concurrency}"


def load_results(dataset, directory):
    matrix = defaultdict(dict)
    request_settings = {}
    for run in dataset["runs"]:
        primary = run.get("results", [])
        overrides = run.get("scenario_result_overrides", {})
        matched_overrides = set()
        for filename in dict.fromkeys([*primary, *overrides.values()]):
            file = directory / filename
            result = json.loads(file.read_text())
            if result.get("schema_version") != 1 or result.get("workload_version") != 1 or result["run"].get("replay"):
                raise ValueError(f"Unrecognized benchmark schema/workload in {file}")
            arm = result["run"]
            expected_engine = run.get("receipt_engine", run["engine"])
            if (arm["platform"], arm["engine"], arm["spec"]) != (run["platform"], expected_engine, run["spec"]):
                raise ValueError(f"Platform, engine, or speculative mode disagrees with manifest for {file}")
            if not result.get("finished_at_utc"):
                raise ValueError(f"Benchmark receipt is incomplete: {file}")
            pair_key = (run["platform"], run["engine"])
            settings = (arm["model"], run["target"], arm["max_tokens"], arm["extra_body"])
            if request_settings.setdefault(pair_key, settings) != settings:
                raise ValueError(f"Paired runs must use the same request settings: {file}")
            grouped = defaultdict(list)
            for wave in result["waves"]:
                grouped[str(wave["context"]), wave["concurrency"]].append(wave)
            for scenario, waves in grouped.items():
                name = f"{scenario[0]}/c{scenario[1]}"
                if name in overrides:
                    if filename != overrides[name]:
                        continue
                    matched_overrides.add(name)
                elif filename not in primary:
                    continue
                series = run.get("series", run["spec"])
                key = (run["platform"], run["engine"], series)
                if key in matrix[scenario]:
                    raise ValueError(f"Duplicate result for {scenario}, {key} from {file}")
                requests = [request for wave in waves for request in wave["requests"]]
                valid = [request for request in requests if request["error"] is None]
                quality = [request["answer_correct"] for request in valid if request["answer_correct"] is not None]
                timings = [request["timings"] for request in valid if isinstance(request["timings"], dict)]
                drafts = [(entry.get("draft_n", entry.get("drafts_offered")),
                           entry.get("draft_n_accepted", entry.get("drafts_accepted"))) for entry in timings]
                drafts = [(offered, accepted) for offered, accepted in drafts if offered is not None and accepted is not None]
                row = {
                    "platform": run["platform"], "engine": run["engine"], "spec": run["spec"], "series": series,
                    "context": scenario[0], "concurrency": scenario[1], "target": run["target"],
                    "method": run["method"], "receipt": filename, "n_requests": len(requests),
                    "n_valid": len(valid), "n_quality": len(quality), "n_correct": sum(quality),
                    "n_strict_correct": sum(request["strict_answer_correct"] is True for request in valid),
                    "n_tagged_correct": sum(score_tagged_answer(request["content"], request["expected"])[1]
                                            for request in valid),
                    "n_ttft": sum(request["ttft_s"] is not None for request in valid),
                    "n_decode": sum(request["decode_tok_s"] is not None for request in valid),
                    "n_aggregate_waves": sum(wave["aggregate_output_tok_s"] is not None for wave in waves),
                    "n_request_draft_counters": len(drafts),
                    "draft_tokens_reported": sum(offered for offered, _ in drafts) if drafts else None,
                    "accepted_draft_tokens_reported": sum(accepted for _, accepted in drafts) if drafts else None,
                    "prompt_tokens_median": median([request["prompt_tokens"] for request in valid]),
                    "completion_tokens_median": median([request["completion_tokens"] for request in valid]),
                    "ttft_ms_p50": median([value * 1000 if (value := request["ttft_s"]) is not None else None
                                          for request in valid]),
                    "ttft_ms_p95": p95([value * 1000 if (value := request["ttft_s"]) is not None else None
                                       for request in valid]),
                    "tpot_ms_p50": median([value * 1000 if (value := request["tpot_s"]) is not None else None
                                          for request in valid]),
                    "decode_tok_s_p50": median([request["decode_tok_s"] for request in valid]),
                    "aggregate_tok_s_p50": median([wave["aggregate_output_tok_s"] for wave in waves]),
                    "accuracy": (sum(quality) / len(quality)) if quality else None,
                }
                matrix[scenario][key] = (row, valid)
        if matched_overrides != set(overrides):
            missing = sorted(set(overrides) - matched_overrides)
            raise ValueError(f"Override receipt missing scenarios {missing} for {run['engine']} {run['platform']}")
    return matrix


def pair_results(matrix):
    rows = []
    for values in matrix.values():
        for (platform, engine, series), (on_row, speculative) in values.items():
            baselines = ("off", "mtp") if series == "dflash2" else ("off",)
            for reference in baselines:
                if series == reference or (platform, engine, reference) not in values:
                    continue
                off_row, baseline = values[platform, engine, reference]
                matching = {(request["id"], request["prompt_sha256"]): request for request in baseline}
                pairs = [(matching[key], request) for request in speculative
                         if (key := (request["id"], request["prompt_sha256"])) in matching]

                def shift(name):
                    return median([(after[name] / before[name] - 1) * 100 for before, after in pairs
                                   if before[name] and after[name] is not None])

                rows.append({
                    "platform": platform, "engine": engine, "baseline_series": reference, "series": series,
                    "context": off_row["context"], "concurrency": off_row["concurrency"], "n_paired": len(pairs),
                    "same_visible_text": sum(before["content_sha256"] == after["content_sha256"]
                                             for before, after in pairs),
                    "same_answer_grade": sum(before["answer_correct"] == after["answer_correct"]
                                             for before, after in pairs),
                    "wrong_to_right": sum(before["answer_correct"] is False and after["answer_correct"] is True
                                          for before, after in pairs),
                    "right_to_wrong": sum(before["answer_correct"] is True and after["answer_correct"] is False
                                          for before, after in pairs),
                    "ttft_paired_change_pct": shift("ttft_s"),
                    "decode_paired_change_pct": shift("decode_tok_s"),
                    "aggregate_median_change_pct": (
                        (on_row["aggregate_tok_s_p50"] / off_row["aggregate_tok_s_p50"] - 1) * 100
                        if off_row["aggregate_tok_s_p50"] and on_row["aggregate_tok_s_p50"] is not None else None),
                })
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_coverage(manifest, path):
    datasets = [dataset for dataset in manifest["datasets"] if not dataset.get("series")]
    columns = [(dataset["id"], platform, spec) for dataset in datasets
               for platform in manifest["platforms"] for spec in ("off", "on")]
    runs = {(dataset["id"], run["platform"], run["spec"], run["engine"]): run
            for dataset in datasets for run in dataset["runs"]}
    engines = manifest["engines"]
    fig, axis = plt.subplots(figsize=(3.0 + 1.35 * len(columns), 2.2 + len(engines) * 0.52))
    fig.subplots_adjust(left=0.13, right=0.995, top=0.73, bottom=0.13)
    fig.text(0.035, 0.94, "Serving benchmark coverage", fontsize=18, weight="bold")
    fig.text(0.035, 0.87, "Each column applies to the hardware and checkpoint family shown.", fontsize=9, color="#475569")
    for row, engine in enumerate(engines):
        for col, (dataset, platform, spec) in enumerate(columns):
            run = runs.get((dataset, platform, spec, engine))
            if run is None:
                color, label = "#f8fafc", "—"
            else:
                color, label = COVERAGE[run["status"]]
                label = run.get("coverage_label", label)
            axis.add_patch(plt.Rectangle((col, row), 1, 1, facecolor=color, edgecolor="white", linewidth=2))
            axis.text(col + 0.5, row + 0.5, label, ha="center", va="center", fontsize=8)
    axis.set_xticks([index + 0.5 for index in range(len(columns))],
                    [f"{dataset} · {platform.upper()}\n{spec.upper()}" for dataset, platform, spec in columns],
                    fontsize=8)
    axis.set_yticks([index + 0.5 for index in range(len(engines))], engines, fontsize=10)
    axis.tick_params(axis="both", length=0)
    axis.xaxis.tick_top()
    axis.set(xlim=(0, len(columns)), ylim=(len(engines), 0), frame_on=False)
    fig.text(0.035, 0.055, "Settings, actual draft activity and coverage limits are listed in the report.",
             fontsize=8, color="#475569")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def draw_grid(dataset, platform, matrix, labels, metrics, path):
    runs = [run for run in dataset["runs"] if run["platform"] == platform]
    available = {engine for values in matrix.values() for location, engine, _ in values if location == platform}
    engines = list(dict.fromkeys(run["engine"] for run in runs if run["engine"] in available))
    if not engines:
        return
    series = dataset.get("series", DEFAULT_SERIES)
    height = 0.78 / len(series)
    statuses = {(run["engine"], run.get("series", run["spec"])): run.get("scenario_status", {}) for run in runs}
    scenarios = [key for key in sorted(matrix, key=scenario_key) if any(location == platform for location, _, _ in matrix[key])]
    fig, axes = plt.subplots(len(scenarios), len(metrics), squeeze=False,
                             figsize=(3.65 * len(metrics) + 1.2, 1.25 + len(scenarios) * (1.01 + len(engines) * 0.26)))
    fig.subplots_adjust(left=0.145, right=0.975, top=0.82 if len(scenarios) <= 2 else 0.85,
                        bottom=0.10 if len(scenarios) <= 2 else 0.075, hspace=1.18, wspace=0.42)
    fig.text(0.035, 0.955, f"{dataset['title']}   /   {labels[platform]}", fontsize=17, weight="bold")
    subtitle = dataset.get("platform_subtitles", {}).get(platform, dataset["subtitle"])
    fig.text(0.035, 0.909, subtitle, fontsize=9, color="#475569")
    for row_index, scenario in enumerate(scenarios):
        values = matrix[scenario]
        actual = [row["prompt_tokens_median"] for (location, _, _), (row, _) in values.items() if location == platform]
        for column, (metric, title, display) in enumerate(metrics):
            axis = axes[row_index, column]
            axis.set_title(f"{scenario_label(scenario, actual)}\n{title}", loc="left", fontsize=9, pad=6)
            axis.set_yticks(range(len(engines)), engines if column == 0 else [])
            axis.set_ylim(len(engines) - 0.55, -0.55)
            axis.tick_params(axis="y", length=0, labelsize=8)
            axis.tick_params(axis="x", labelsize=7, colors="#475569")
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#cbd5e1")
            axis.grid(axis="x", color="#e2e8f0", zorder=0)
            axis.xaxis.set_major_locator(MaxNLocator(4))
            for index, engine in enumerate(engines):
                for position, (spec, appearance) in enumerate(series.items()):
                    offset = (position - (len(series) - 1) / 2) * height
                    item = values.get((platform, engine, spec))
                    if item is None or item[0][metric] is None:
                        axis.text(0.01, index + offset, "—", transform=axis.get_yaxis_transform(),
                                  color="#64748b", va="center", fontsize=7)
                        continue
                    row, _ = item
                    status = statuses[(engine, spec)].get(f"{scenario[0]}/c{scenario[1]}")
                    value = row[metric]
                    partial = row["n_valid"] != row["n_requests"] or status in {"fallback", "unverified", "partial"}
                    bar_style = {"hatch": "///", "edgecolor": FALLBACK_COLOR} if partial else {}
                    axis.barh(index + offset, value, height=height * 0.88, color=appearance["color"], zorder=2, **bar_style)
                    label = display(row)
                    axis.annotate(label, (value, index + offset), xytext=(2, 0), textcoords="offset points",
                                  va="center", fontsize=7, color="#1e293b")
            axis.set_xlim(0, 1.37 if metric == "accuracy" else axis.get_xlim()[1] * 1.23)
            if metric == "accuracy":
                axis.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
                axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend = [plt.Rectangle((0, 0), 1, 1, color=entry["color"], label=entry["label"]) for entry in series.values()]
    legend.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=FALLBACK_COLOR, hatch="///",
                                label="Fallback, unverified or partial"))
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.034, 0.01), frameon=False, ncols=len(legend), fontsize=9)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    directory = args.manifest.parent
    manifest = json.loads(args.manifest.read_text())
    destination = directory / "charts"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#0f172a", "axes.labelcolor": "#0f172a"})
    metrics = [
        ("ttft_ms_p50", "TTFT p50 (ms)", lambda row: f"{row['ttft_ms_p50']:,.0f}"),
        ("decode_tok_s_p50", "Decode p50 (tokens/s/request)", lambda row: f"{row['decode_tok_s_p50']:.1f}"),
        ("aggregate_tok_s_p50", "Wave throughput p50 (tokens/s)", lambda row: f"{row['aggregate_tok_s_p50']:.1f}"),
        ("accuracy", "First-line answer accuracy", lambda row: f"{row['n_correct']}/{row['n_quality']}"),
    ]
    for dataset in manifest["datasets"]:
        matrix = load_results(dataset, directory)
        rows = [row for scenario in sorted(matrix, key=scenario_key) for row, _ in matrix[scenario].values()]
        write_csv(directory / f"{dataset['id']}-metrics.csv", rows)
        write_csv(directory / f"{dataset['id']}-pairs.csv", pair_results(matrix))
        for platform in manifest["platforms"]:
            draw_grid(dataset, platform, matrix, manifest["platforms"], metrics,
                      destination / f"{dataset['id']}-{platform}.png")
    draw_coverage(manifest, destination / "coverage.png")


if __name__ == "__main__":
    main()
