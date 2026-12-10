#!/usr/bin/env python3
"""Render one platform's long-context, concurrency and quality receipts.

The manifest names each engine's long throughput/retrieval status files and
short benchmark directory. Failed measurements remain explicit in the report.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median

from summarize_comparison import METRICS, matched_protocol, quality, read_lane


def read(path):
    return json.loads(path.read_text())


def collect(manifest, directory):
    engines = []
    fingerprints = {}
    prompt_tokens = {}
    for spec in manifest["engines"]:
        engine = dict(spec, short_directory=spec.get("short"), quality_directory=spec.get("quality"),
                      long={}, short={}, quality=None, issues=[])
        for protocol in ("throughput", "retrieval"):
            observations = {}
            for filename in spec.get(protocol, []):
                path = directory / filename
                lane = read(path)
                if not lane.get("ended_utc"):
                    raise ValueError(f"Unfinished lane {path}")
                if lane.get("protocol") != protocol:
                    raise ValueError(f"Wrong protocol at {path}")
                if lane.get("error"):
                    engine["issues"].append(f'{protocol} run error ({lane["error"]})')
                for case in lane["cases"]:
                    key = (protocol, case["target_tokens"], case["repeat"])
                    identity = (case["sha256"], lane.get("manifest_tokenizer_sha256"),
                                lane.get("manifest_corpus_sha256"), lane["concurrency"], lane["output_tokens"])
                    if fingerprints.setdefault(key, identity) != identity:
                        raise ValueError(f"Workload differs at {path}, {key}")
                    if case["status"] == "ok":
                        actual = case["request"]["prompt_tokens"]
                        if prompt_tokens.setdefault(key, actual) != actual:
                            raise ValueError(f"Actual input token count differs at {path}, {key}")
                    observations.setdefault(case["target_tokens"], []).append(case)
                if not lane["ready"]:
                    engine["issues"].append(f"{protocol} server unavailable ({filename})")
            for target in manifest["sizes"]:
                if target not in observations:
                    engine["issues"].append(f"{protocol} {target}: no measurement")
            engine["long"][protocol] = observations
        folder = spec.get("short")
        if folder:
            for concurrency in manifest.get("concurrency", [1, 4, 8, 16]):
                lane = read_lane(spec["name"], directory / folder, f"c{concurrency}",
                                 include_quality=not spec.get("quality"))
                engine["short"][str(concurrency)] = lane
                engine["issues"].extend(f"C{concurrency} {issue}" for issue in lane["issues"])
        quality_folder = spec.get("quality")
        if quality_folder:
            try:
                path = directory / quality_folder
                status = read(path / "status.json")
                if not status.get("ready"):
                    raise ValueError("quality server unavailable")
                engine["quality"] = quality(path, status)
                for key, label in (("not_fully_run", "Incomplete quality cases"),
                                   ("request_errors_in", "Quality request errors")):
                    if engine["quality"][key]:
                        engine["issues"].append(label + " in " + ", ".join(engine["quality"][key]))
                if status.get("error"):
                    engine["issues"].append(f'Quality server run error ({status["error"]})')
            except (KeyError, TypeError, OSError, ValueError) as error:
                engine["issues"].append(f"Quality unavailable ({error})")
        else:
            engine["quality"] = next((r["quality"] for r in engine["short"].values() if r["quality"]), None)
        engines.append(engine)
    for concurrency in manifest.get("concurrency", [1, 4, 8, 16]):
        lanes = [e["short"][str(concurrency)] for e in engines if str(concurrency) in e["short"]]
        matched_protocol(lanes, "throughput")
        matched_protocol(lanes, "quality")
    matched_protocol([dict(engine=e["name"], quality=e["quality"]) for e in engines], "quality")
    return engines


def metric(engine, protocol, target, name):
    cases = engine["long"][protocol].get(target, [])
    valid = [case[name] for case in cases if case["status"] == "ok" and case.get(name) is not None]
    return median(valid) if valid else None


def number(value, decimals=2):
    return "—" if value is None else f"{value:,.{decimals}f}"


def generate(manifest, engines, source, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    sizes = manifest["sizes"]
    labels = [f"{s / 1024:g}K" for s in sizes]
    colors = ["#1645a1", "#d55e00", "#a05397", "#007e92", "#0d7055"]

    def save(fig, name):
        if manifest.get("figure_note"):
            fig.supxlabel(manifest["figure_note"], fontsize=8)
        for extension in ("png", "svg"):
            fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    def format_axis(ax, title, ylabel, xs, ticks):
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs, ticks)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), layout="constrained")
    for ax, name, title, unit in zip(axes,
            ("ttft_s", "effective_prefill_tok_s", "decode_tok_s"),
            ("Time to first token", "Effective prefill", "Streamed decode"),
            ("Seconds", "Prompt tokens/s", "Output tokens/s")):
        for e, color in zip(engines, colors):
            values = [metric(e, "throughput", s, name) for s in sizes]
            samples = [[case[name] for case in e["long"]["throughput"].get(s, [])
                        if case["status"] == "ok" and case.get(name) is not None] for s in sizes]
            errors = [[v - min(r) if r else 0 for v, r in zip(values, samples)],
                      [max(r) - v if r else 0 for v, r in zip(values, samples)]]
            ax.errorbar(range(len(sizes)), [math.nan if x is None else x for x in values], yerr=errors,
                        fmt="o-", capsize=3, label=e["name"], color=color)
        format_axis(ax, title, unit, range(len(sizes)), labels)
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    fig.suptitle(manifest["title"] + " · Long context")
    save(fig, "long-context")

    concurrency = manifest.get("concurrency", [1, 4, 8, 16])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), layout="constrained")
    for ax, field, title, unit in zip(axes, ("output_tok_s", "ttft_ms"),
            ("Concurrent output throughput", "Median time to first token"), ("Tokens/s", "Milliseconds")):
        for e, color in zip(engines, colors):
            values = [(e["short"].get(str(c), {}).get("throughput") or {}).get(field, math.nan) for c in concurrency]
            if field == "output_tok_s":
                ranges = [(e["short"].get(str(c), {}).get("throughput") or {}).get("round_output_tok_s", []) for c in concurrency]
                errors = [[v - min(r) if r else 0 for v, r in zip(values, ranges)],
                          [max(r) - v if r else 0 for v, r in zip(values, ranges)]]
                ax.errorbar(range(len(concurrency)), values, yerr=errors, fmt="o-", capsize=3, label=e["name"], color=color)
            else:
                ax.plot(range(len(concurrency)), values, "o-", label=e["name"], color=color)
        format_axis(ax, title, unit, range(len(concurrency)), [str(c) for c in concurrency])
        ax.set_xlabel("Concurrent requests")
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    fig.suptitle(manifest["title"])
    save(fig, "concurrency")

    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    labels_quality = [x[0] for x in METRICS]
    width = .82 / len(engines)
    for i, (e, color) in enumerate(zip(engines, colors)):
        scores = (e["quality"] or {}).get("scores", {})
        values = [scores[label][0] / scores[label][1] if label in scores else math.nan for label in labels_quality]
        bars = ax.bar([x + (i - (len(engines)-1)/2) * width for x in range(len(labels_quality))],
                      values, width=width, label=e["name"], color=color)
        counts = ["/".join(map(str, scores[label])) if label in scores else "" for label in labels_quality]
        ax.bar_label(bars, labels=counts, rotation=90, fontsize=7, padding=3)
    format_axis(ax, "Quality suite", "Share of cases passed", range(len(labels_quality)), labels_quality)
    ax.set_ylim(0, 1.22)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=3, fontsize=8)
    save(fig, "quality")

    notes = [line for note in manifest.get("notes", []) for line in (note, "")]
    lines = [f'# {manifest["title"]}', "", *notes,
             "长上下文数值取有效请求的中位数。有效 prefill = 实际输入 token 数 / TTFT，包含服务和流式传输开销。"
             "长上下文误差棒表示保留的所有有效请求的最小至最大值，包含首条请求。"
             "decode 为首个至最后一个文本片段之间的输出速率。并发吞吐取各轮测量的中位数，"
             "并发 TTFT 为各轮 p50 的中位数。并发吞吐误差棒表示实际轮次的最小至最大值；两种误差棒均不是置信区间。"
             "“—”表示没有可用测量；失败和跳过不计为通过。有效/计划包含启动失败后未发送的计划请求，"
             "不能把未运行项算成实际请求失败。检索与格式分母仅含实际完成的请求，覆盖数单独列出。", "",
             "| 引擎 | 输入目标 | TTFT 秒 | 有效 prefill tok/s | decode tok/s | 性能有效/计划 | 检索命中 | 严格格式 | 检索有效/计划 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in engines:
        for target, label in zip(sizes, labels):
            cases = e["long"]["retrieval"].get(target, [])
            valid = [c for c in cases if c["status"] == "ok"]
            hits = sum(c["retrieval_recovered"] for c in valid)
            total = sum(len(c["needles"]) for c in valid)
            strict = sum(c["request"]["content"].strip().splitlines() == [n["code"] for n in c["needles"]] for c in valid)
            perf_cases = e["long"]["throughput"].get(target, [])
            perf_valid = sum(c["status"] == "ok" for c in perf_cases)
            scores = [number(metric(e, "throughput", target, f)) for f in
                      ("ttft_s", "effective_prefill_tok_s", "decode_tok_s")]
            lines.append(f'| {e["name"]} | {label} | {" | ".join(scores)} | '
                         f'{perf_valid}/{len(perf_cases)} | {f"{hits}/{total}" if total else "—"} | '
                         f'{f"{strict}/{len(valid)}" if valid else "—"} | {len(valid)}/{len(cases)} |')
    lines += ["", "[长上下文图](long-context.png) · [并发图](concurrency.png) · [质量图](quality.png)", "",
              "| 引擎 | 并发 | 输出 tok/s | 轮间范围 tok/s | TTFT p50 毫秒 | 有效轮数 |", "|---|---:|---:|---:|---:|---:|"]
    for e in engines:
        for c in concurrency:
            result = (e["short"].get(str(c), {}).get("throughput") or {})
            rates = result.get("round_output_tok_s", [])
            spread = f"{number(min(rates))}–{number(max(rates))}" if rates else "—"
            lines.append(f'| {e["name"]} | {c} | {number(result.get("output_tok_s"))} | '
                         f'{spread} | {number(result.get("ttft_ms"))} | {len(rates)} |')
    lines += ["", "| 引擎 | " + " | ".join(labels_quality) + " |",
              "|---|" + "---:|" * len(labels_quality)]
    for e in engines:
        scores = (e["quality"] or {}).get("scores", {})
        counts = ["/".join(map(str, scores[label])) if label in scores else "—" for label in labels_quality]
        lines.append(f'| {e["name"]} | {" | ".join(counts)} |')
    lines += ["", "## 测量记录", ""]
    for e in engines:
        paths = [p for key in ("throughput", "retrieval") for p in e.get(key, [])]
        if e.get("short_directory"):
            paths.append(e["short_directory"] + "/status.json")
        if e.get("quality_directory"):
            paths.append(e["quality_directory"] + "/status.json")
        links = [f'[{Path(p).parent.name}]({os.path.relpath(source.parent / p, output)})' for p in paths]
        lines.append(f'- {e["name"]} · ' + " · ".join(links))
        for issue in e["issues"]:
            lines.append(f'  - {issue}')
        for protocol, targets in e["long"].items():
            for target, cases in targets.items():
                for case in cases:
                    if case["status"] != "ok":
                        lines.append(f'  - {protocol} {target} · {case["status"]} · {case.get("reason", "")}')
    (output / "report.md").write_text("\n".join(lines) + "\n")
    (output / "results.json").write_text(json.dumps({"manifest": manifest, "engines": engines}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.manifest)
    engines = collect(manifest, args.manifest.parent)
    generate(manifest, engines, args.manifest, args.output)


if __name__ == "__main__":
    main()
