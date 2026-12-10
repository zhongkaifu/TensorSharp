#!/usr/bin/env python3
"""Audit device NVFP4 prefill routing in a completed Nsight Systems capture.

Observed routing kernels prove the path executed. Inclusive kernel/API durations
are diagnostics, not unprofiled TTFT or isolated savings from removing host waits.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def audit(database, capture, expected):
    report = {"status": "unavailable", "expected_device_route": expected == "on",
              "capture_complete": bool(capture.get("complete") and capture.get("request_complete")),
              "limitations": ["Names prove execution only where individual kernel records exist.",
                  "Durations are inclusive and can overlap. Host wait time includes preceding GPU work.",
                  "Profiler timings are not unprofiled TTFT or model throughput."]}
    if not report["capture_complete"]:
        report["reason"] = "The request/capture did not complete."
        return report
    database.row_factory = sqlite3.Row
    tables = {row[0] for row in database.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    names = dict(database.execute("SELECT id,value FROM StringIds")) if "StringIds" in tables else {}
    table = next((name for name in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL") if name in tables), None)
    if table is None:
        report["reason"] = "No individual GPU kernel table; device-route attribution is unavailable."
        return report
    kernels = defaultdict(lambda: {"calls": 0, "inclusive_ms": 0.0})
    total = nodes = 0
    for row in database.execute(f'SELECT * FROM "{table}"'):
        if row["end"] <= row["start"]:
            continue
        total += 1
        if "graphNodeId" in row.keys() and isinstance(row["graphNodeId"], int) and row["graphNodeId"] > 0:
            nodes += 1
        name = next((names.get(row[key], str(row[key])) for key in ("demangledName", "shortName", "mangledName", "nameId")
                     if key in row.keys() and row[key] is not None), "unknown")
        if "ts_fp4_prefill_" in name:
            kernels[name]["calls"] += 1
            kernels[name]["inclusive_ms"] += (row["end"] - row["start"]) / 1e6
    graph_events = database.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchone()[0] if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables else 0
    graph_launches = 0
    for api in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if api in tables:
            for row in database.execute(f'SELECT * FROM "{api}"'):
                name = next((names.get(row[key], str(row[key])) for key in ("nameId", "name") if key in row.keys()), "unknown")
                graph_launches += "GraphLaunch" in name
    copies = {"calls": 0, "bytes": 0, "inclusive_ms": 0.0}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        for row in database.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2"):
            if row["end"] > row["start"]:
                copies["calls"] += 1
                copies["bytes"] += row["bytes"]
                copies["inclusive_ms"] += (row["end"] - row["start"]) / 1e6
    required = ("ts_fp4_prefill_count", "ts_fp4_prefill_offsets", "ts_fp4_prefill_scatter")
    seen = {name: sum(value["calls"] for kernel, value in kernels.items() if name in kernel) for name in required}
    observed = all(seen.values())
    report.update(kernel_records=total, graph_node_kernel_records=nodes, graph_aggregate_records=graph_events, graph_launch_api_records=graph_launches,
                  device_route_observed=observed, route_stage_calls=seen, route_kernels=dict(kernels), device_to_host=copies)
    if expected == "on":
        report["status"] = "pass" if observed else "failed"
        if not observed:
            report["reason"] = "Required device route stages were not individually observed; cannot claim path engagement."
    elif kernels:
        report.update(status="failed", reason="Device route kernels appeared in the expected-off capture.")
    elif total == 0 or ((graph_events or graph_launches) and nodes == 0):
        report["reason"] = "Insufficient individual kernel coverage to assess the expected-off capture."
    else:
        report["status"] = "pass"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--expect", choices=("off", "on"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as database:
        result = audit(database, json.loads(args.capture.read_text()), args.expect)
    result.update(sqlite=str(args.sqlite), capture=str(args.capture))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result.get(key) for key in ("status", "device_route_observed", "route_stage_calls", "reason")}))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
