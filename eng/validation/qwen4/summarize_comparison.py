#!/usr/bin/env python3
"""Compare matched run_lane.py receipts and optionally render standalone charts."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


METRICS = (
    ("Sanity", "sanity", "passed"),
    ("GSM8K", "gsm8k", "correct"),
    ("JSON schema", "json", "schema_valid"),
    ("Tool arguments", "tools", "args_ok"),
    ("Multi-turn recall", "multiturn", "passed"),
    ("Retrieval", "niah", "passed"),
)
THROUGHPUT_FIELDS = ("num_requests", "max_tokens", "concurrency", "temperature", "top_p", "seed", "ignore_eos", "repeat")
QUALITY_FIELDS = ("suites", "sampling", "reasoning", "gsm8k_reasoning", "seed", "parallel", "gsm8k_n",
                  "gsm8k_max_tokens_off", "json_max_tokens", "tools_max_tokens", "multiturn_max_tokens",
                  "niah_lengths", "niah_max_tokens", "max_context")


def read_json(path):
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def throughput(lane, status, case):
    if status["cases"].get(case) != 0:
        raise ValueError(f"{case} did not finish")
    document = read_json(lane / f"{case}.json")
    args = document["args"]
    workload = {field: args[field] for field in THROUGHPUT_FIELDS}
    prompts = (lane / f"{case}.jsonl").read_bytes()
    if len(prompts.splitlines()) != args["num_requests"]:
        raise ValueError("prompt receipt does not match the number of requests")
    workload["prompt_sha256"] = sha256(prompts).hexdigest()
    rounds = document["rounds"]
    if not rounds or len(rounds) != args["repeat"]:
        raise ValueError("unexpected number of throughput rounds")
    expected_requests, expected_tokens = args["num_requests"], args["max_tokens"]
    rates, ttft, decode = [], [], []
    for round_entry in rounds:
        summary = round_entry["summary"]
        requests = round_entry["requests"]
        if (len(requests) != expected_requests or summary["errors"] or
                summary["completion_tokens"] != expected_requests * expected_tokens):
            raise ValueError("incomplete throughput round")
        for request in requests:
            cached = (request.get("usage") or {}).get("prompt_tokens_details") or {}
            if (request["error"] or request["completion_tokens"] != expected_tokens or
                    request["tokens_from"] != "usage" or cached.get("cached_tokens", 0)):
                raise ValueError("throughput request failed, reused prompt tokens, or lacks complete usage")
        rates.append(summary["aggregate_output_tok_s"])
        ttft.append(1000 * summary["ttft_p50_s"])
        decode.append(summary["decode_tok_s_mean"])
    if any(not math.isfinite(value) or value <= 0 for value in rates + ttft + decode):
        raise ValueError("invalid throughput timing")
    return {"protocol": workload, "output_tok_s": median(rates), "ttft_ms": median(ttft),
            "stream_decode_tok_s": median(decode), "round_output_tok_s": rates}


def quality(lane, status):
    if status["cases"].get("quality") != 0:
        raise ValueError("quality suite did not finish")
    document = read_json(lane / "quality.json")
    args = document["args"]
    protocol = {field: args[field] for field in QUALITY_FIELDS}
    lengths = [int(value) for value in args["niah_lengths"].split(",")]
    totals = (2, args["gsm8k_n"], 10, 10, 2, 3 * len(lengths))
    scores, skipped, errors = {}, [], []
    for (label, suite, key), total in zip(METRICS, totals):
        result = document["results"][suite]
        if suite == "gsm8k":
            result = result["off"]
        if result["total"] != total or len(result["items"]) != total or result.get("skipped_lengths"):
            skipped.append(label)
            continue
        def failed(record):
            return bool(record.get("error") or any(turn.get("error") for turn in record.get("turns", [])))
        if any(failed(record) for record in result["items"]):
            errors.append(label)
        passed = result[key]
        item_key = {"gsm8k": "correct", "json": "schema_ok", "tools": "args_ok"}.get(suite, "pass")
        observed = sum(record.get(item_key) is True and not failed(record) for record in result["items"])
        if not 0 <= passed <= total or passed != observed:
            raise ValueError(f"invalid {label} score")
        scores[label] = [passed, total]
    return {"protocol": protocol, "scores": scores, "not_fully_run": skipped, "request_errors_in": errors}


def read_lane(name, folder, case, *, include_quality=True):
    row = {"engine": name, "evidence": str(folder), "throughput": None, "quality": None, "issues": []}
    try:
        status = read_json(folder / "status.json")
        if not status["ready"]:
            raise ValueError("server did not become ready")
        row["model"] = status["model"]
        if status.get("error"):
            row["issues"].append(f'Server run error ({status["error"]})')
    except (KeyError, TypeError, OSError, ValueError) as error:
        row["issues"].append(str(error))
        return row
    readers = [("throughput", lambda: throughput(folder, status, case))]
    if include_quality:
        readers.append(("quality", lambda: quality(folder, status)))
    for label, read in readers:
        try:
            row[label] = read()
        except (KeyError, TypeError, OSError, ValueError) as error:
            row["issues"].append(f"{label.capitalize()} unavailable ({error})")
    if row["quality"]:
        for key, issue in (("not_fully_run", "Incomplete quality cases"), ("request_errors_in", "Quality request errors")):
            if row["quality"][key]:
                row["issues"].append(f"{issue} in " + ", ".join(row["quality"][key]))
    return row


def matched_protocol(rows, field):
    measured = [row for row in rows if row[field] is not None]
    if not measured:
        return None
    protocol = measured[0][field]["protocol"]
    for row in measured[1:]:
        if row[field]["protocol"] != protocol:
            different = [key for key, value in protocol.items() if row[field]["protocol"][key] != value]
            raise ValueError(f"{field} protocol differs for {row['engine']} on {', '.join(different)}")
    return protocol


def write_report(rows, output, notes, concurrency):
    labels = [item[0] for item in METRICS]
    lines = [f"# Qwen4 comparison at {concurrency} concurrent requests", ""]
    for note in notes:
        lines.extend([note, ""])
    lines.extend([
        "Throughput is the median total output rate across valid fixed-length rounds.",
        "TTFT and single-stream decode are medians of the reported round statistics.",
        "Quality uses the raw suite counts. An em dash marks an unavailable measurement.",
        "",
        "| Engine | Output token/s | TTFT p50 (ms) | Stream decode token/s | Rounds | " + " | ".join(labels) + " |",
        "| --- | ---: | ---: | ---: | ---: |" + " ---: |" * len(labels),
    ])
    for row in rows:
        speed = row["throughput"]
        timing = [f"{speed[key]:.2f}" for key in ("output_tok_s", "ttft_ms", "stream_decode_tok_s")] if speed else ["—"] * 3
        scores = row["quality"]["scores"] if row["quality"] else {}
        counts = [f"{scores[label][0]}/{scores[label][1]}" if label in scores else "—" for label in labels]
        runs = str(len(speed["round_output_tok_s"])) if speed else "—"
        lines.append("| " + " | ".join([row["engine"], *timing, runs, *counts]) + " |")
    lines.extend(["", "## Lane evidence", ""])
    for row in rows:
        info = f"**{row['engine']}**  {row['evidence']}"
        if row["issues"]:
            info += "  " + ". ".join(row["issues"])
        lines.append(f"- {info}")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(rows, output, concurrency):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = ("#0072B2", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#E69F00")
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(rows)), 4.5), layout="constrained")
    names = [row["engine"] for row in rows]
    for index, row in enumerate(rows):
        if row["throughput"]:
            rate = row["throughput"]["output_tok_s"]
            ax.bar_label(ax.bar(index, rate, color=colors[index % len(colors)]), labels=[f"{rate:.1f}"], padding=3)
    ax.set_xticks(range(len(rows)), names, rotation=12, ha="right")
    ax.set_title(f"Qwen4 throughput at {concurrency} concurrency")
    ax.set_ylabel("Aggregate output tokens/s")
    ax.margins(y=0.16)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.savefig(output / "concurrent-throughput.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    width = 0.8 / len(rows)
    labels = [item[0] for item in METRICS]
    for index, row in enumerate(rows):
        scores = row["quality"]["scores"] if row["quality"] else {}
        x, y, counts = [], [], []
        for position, label in enumerate(labels):
            if label not in scores:
                continue
            passed, total = scores[label]
            x.append(position + (index - (len(rows) - 1) / 2) * width)
            y.append(passed / total)
            counts.append(f"{passed}/{total}")
        bars = ax.bar(x, y, width=width, color=colors[index % len(colors)], label=row["engine"])
        ax.bar_label(bars, labels=counts, padding=3, fontsize=8, rotation=90)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_title("Qwen4 quality suite results")
    ax.set_ylabel("Share of cases passed")
    ax.legend(ncol=min(4, len(rows)), loc="upper center", frameon=False)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.savefig(output / "quality.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", nargs=2, metavar=("LABEL", "DIRECTORY"), action="append", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--note", action="append", default=[])
    parser.add_argument("--plot", action="store_true", help="Generate PNG charts using matplotlib")
    args = parser.parse_args()
    if args.concurrency < 1 or len({name for name, _ in args.lane}) != len(args.lane):
        parser.error("concurrency must be positive and lane labels must be distinct")
    rows = [read_lane(name, Path(folder), f"c{args.concurrency}") for name, folder in args.lane]
    try:
        protocols = {key: matched_protocol(rows, key) for key in ("throughput", "quality")}
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    document = {"protocols": protocols, "lanes": rows, "notes": args.note}
    (args.output / "comparison.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    write_report(rows, args.output, args.note, args.concurrency)
    if args.plot:
        plot(rows, args.output, args.concurrency)
    return int(any(row["issues"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
