#!/usr/bin/env python3
"""Measure repeated steady-state CUDA decode cycles in a Nsight Systems SQLite export."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import runpy
import sqlite3
from statistics import median
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[3]
_summary = runpy.run_path(str(Path(__file__).resolve().parents[1] / "qwen-nsys-summary.py"))
union_ns = _summary["union_ns"]
base_category = _summary["category"]


class Kernel(NamedTuple):
    start: int
    end: int
    name: str
    scope: tuple
    graph: int | None
    node: int
    correlation: int | None
    grid: tuple
    block: tuple


def table_rows(db, table, columns, start, end, scope):
    fields = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
    if not fields:
        return []
    if not {"start", "end"} <= fields:
        raise ValueError(f"Unsupported interval schema in {table}")
    terms = {key: value for key, value in scope.items() if key in fields and value is not None}
    selection = ", ".join(f'"{name}"' if name in fields else f'NULL AS "{name}"' for name in columns)
    filters = ''.join(f' AND "{key}" = ?' for key in terms)
    return db.execute(f'SELECT {selection} FROM "{table}" WHERE start < ? AND end > ? AND end > start'
                      f'{filters} ORDER BY start, end', (end, start, *terms.values()))


def category(name):
    if re.search(r"dsv4_hc|hc_combine_kernel|hc_mix_persistent_kernel|hc_down_split|hc_up_gate_mean|hc_reduce_and_activate|hc_norm_and_inject", name, re.IGNORECASE):
        return "hyperconnection_mix_scatter"
    if "batched_qsa_store_pool" in name:
        return "qsa_cache_update"
    if "batched_decode_kv_store" in name:
        return "kv_cache_update"
    if "ple_decode_conv" in name:
        return "ple_short_convolution"
    if "ple_uva_lookup" in name:
        return "ple_embedding_lookup"
    if "greedy_head_tiles" in name or "greedy_head_merge" in name:
        return "greedy_reduction"
    if re.search(r"lightning_indexer|top_k_mask|qsa_index", name, re.IGNORECASE):
        return "qsa_selection"
    if re.search(r"mul_mat_.*?<\s*(?:\(ggml_type\)\s*)?40\s*[,>]", name):
        return "nvfp4_matrix_multiply"
    if "mul_mat_f<__nv_bfloat162" in name or re.search(r"cutlass::Kernel2<[^>]*gemm_bf16_", name):
        return "bf16_matrix_multiply"
    if "shared_expert_bf16_gate_up" in name:
        return "bf16_matrix_multiply"
    if "cutlass::device_kernel" in name and "BlockScaled" in name and "float_e2m1_t" in name:
        return "fp4_blockscaled_matrix_multiply"
    if name.startswith("kernel_mha("):
        return "attention"
    return base_category(name)


def measure_steps(db, start=0, end=2**63 - 1, marker=r"gdn_decode_scan", markers_per_step=30,
                  node_id=None, device=None, discard_first=2, discard_last=2, min_steps=8):
    symbols = dict(db.execute("SELECT id, value FROM StringIds")) if db.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'StringIds'").fetchone() else {}
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    kernel_table = next((name for name in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL")
                         if name in tables), None)
    if kernel_table is None:
        raise ValueError("Nsight export has no CUDA kernel table")

    scope_fields = ("deviceId", "contextId", "globalPid")
    name_fields = ("demangledName", "shortName", "mangledName", "nameId")
    launch_fields = ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")
    raw_kernels = table_rows(db, kernel_table, ("start", "end", *scope_fields, "graphId", "graphNodeId",
                                               "correlationId", *launch_fields, *name_fields),
                             start, end, {"deviceId": device})
    find_marker = re.compile(marker).search
    kernels = []
    marker_runs = defaultdict(list)
    graph_starts = {}
    for a, b, dev, context, pid, graph, node, corr, gx, gy, gz, bx, by, bz, *names in raw_kernels:
        name = next((str(symbols.get(value, value)) for value in names if value is not None), "unknown")
        scope = (dev, context, pid)
        event = Kernel(a, b, name, scope, graph, node or 0, corr, (gx, gy, gz), (bx, by, bz))
        kernels.append(event)
        if event.node > 0 and corr:
            graph_starts.setdefault((scope, graph, corr), a)
        if a >= start and b <= end and find_marker(name) and (node_id is None or node == node_id):
            marker_runs[scope, graph, node or 0].append(event)
    if not marker_runs:
        raise ValueError(f"No kernel inside the requested interval matches {marker!r}")

    # A captured graph repeats the same node ID once per replay, even though many layers run the same kernel.
    # Without graph nodes, an uncaptured cycle repeats the configured number of marker launches.
    (scope, graph, node), markers = max(marker_runs.items(),
                                       key=lambda pair: (pair[0][2] > 0, len(pair[1]), -pair[1][0].start))
    correlations = {event.correlation for event in markers if event.correlation}
    align_graphs = bool(node and len(correlations) == len(markers))
    anchor_correlations = {}
    if align_graphs:
        anchor_correlations = {graph_starts[scope, graph, event.correlation]: event.correlation for event in markers}
        anchors = sorted(anchor_correlations)
    else:
        anchors = [event.start for event in (markers if node else markers[::markers_per_step])]
    anchors = [timestamp for timestamp in anchors if timestamp >= start]
    kernels = [event for event in kernels if event.scope == scope]
    kernel_starts = [event.start for event in kernels]
    offsets = [bisect_left(kernel_starts, timestamp) for timestamp in anchors]

    # Select consecutive cycles with an identical named kernel multiset and graph node IDs. Comparing counts
    # by name/ID tolerates independent kernels changing launch order without letting partial cycles through.
    runs = []
    previous = None
    for i, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        cycle = kernels[lo:hi]
        if sum(bool(find_marker(event.name)) for event in cycle) != markers_per_step:
            previous = None
            continue
        signature = Counter((event.name, event.graph, event.node, event.grid, event.block) for event in cycle)
        if previous == signature:
            runs[-1].append(i)
        else:
            runs.append([i])
        previous = signature
    required = min_steps + discard_first + discard_last
    stable = max(runs, key=len, default=[])
    if len(stable) < required:
        raise ValueError(f"Longest stable run has {len(stable)} cycles; need {required} before trimming "
                         f"({len(anchors)} anchors, {markers_per_step} marker launches expected per cycle)")
    chosen = stable[discard_first:len(stable) - discard_last]
    first, last = chosen[0], chosen[-1] + 1
    window_start, window_end = anchors[first], anchors[last]
    selected = kernels[offsets[first]:offsets[last]]
    observed = [event for event in kernels if event.start < window_end and event.end > window_start]
    selectors = dict(zip(scope_fields, scope))
    def intervals(events):
        return [(max(a, window_start), min(b, window_end)) for a, b, *_ in events]

    transfers = [row for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
                 for row in table_rows(db, table, ("start", "end"), window_start, window_end, selectors)]
    graphs = list(table_rows(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE", ("start", "end", "graphId"),
                            window_start, window_end, selectors))
    graph_kernels = defaultdict(list)
    for event in observed:
        if event.node > 0:
            graph_kernels[event.graph].append(event.start)
            if event.graph is not None:
                graph_kernels[None].append(event.start)
    for a, b, graph_id in graphs:
        starts = graph_kernels[graph_id]
        offset = bisect_left(starts, a)
        if offset == len(starts) or starts[offset] >= b:
            raise ValueError("An overlapping CUDA graph execution has no captured kernel node records")
    if not graph_kernels:
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            launches = table_rows(db, table, ("start", "end", "nameId"), window_start, window_end, selectors)
            if any("GraphLaunch" in str(symbols.get(symbol, symbol)) for _, _, symbol in launches):
                raise ValueError("CUDA graph launches have no captured kernel node records")

    def summarize(group):
        counts = Counter()
        times = Counter()
        for event in selected:
            key = group(event)
            counts[key] += 1
            times[key] += event.end - event.start
        total = sum(times.values())
        return [{**(dict(zip(("name", "grid", "block"), key)) if isinstance(key, tuple) else {"name": key}),
                 "calls": counts[key], "calls_per_cycle": counts[key] / len(chosen),
                 "sum_ms": times[key] / 1e6, "ms_per_cycle": times[key] / len(chosen) / 1e6,
                 "percent_of_summed_kernel_time": 100 * times[key] / total}
                for key, _ in times.most_common()]

    detailed = intervals(observed) + intervals(transfers)
    activity = union_ns(detailed + intervals(graphs))
    window_ns = window_end - window_start
    cycles = []
    for i in chosen:
        a, b = anchors[i:i + 2]
        events = kernels[offsets[i]:offsets[i + 1]]
        cycle = {"start_ns": a, "end_ns": b, "wall_ms": (b - a) / 1e6, "kernel_calls": len(events),
                 "graph_node_calls": sum(event.node > 0 for event in events)}
        if align_graphs:
            correlation = anchor_correlations[a]
            body = [(event.start, event.end) for event in events if event.node > 0 and event.graph == graph
                    and event.correlation == correlation]
            if not body:
                raise ValueError("The selected graph cycle is missing its graph kernels")
            graph_end = max(end for _, end in body)
            cycle.update(graph_kernel_span_ms=(graph_end - a) / 1e6,
                         graph_kernel_span_uncovered_ms=(graph_end - a - union_ns(body)) / 1e6,
                         between_graph_kernel_spans_ms=(b - graph_end) / 1e6)
        cycles.append(cycle)
    return {"window_start_ns": window_start, "window_end_ns": window_end, "requested_start_ns": start,
            "requested_end_ns": end, "scope": selectors, "marker_pattern": marker, "markers_per_cycle": markers_per_step,
            "anchor_graph_id": graph, "anchor_graph_node_id": node or None, "anchor_count": len(anchors),
            "boundary_mode": "first_kernel_of_graph_correlation" if align_graphs else "marker_kernel_start",
            "stable_cycles_before_trimming": len(stable), "cycles": cycles,
            "median_cycle_wall_ms": median(cycle["wall_ms"] for cycle in cycles),
            "window_ms": window_ns / 1e6, "kernel_calls": len(selected), "copy_memset_calls": len(transfers),
            "graph_execution_records": len(graphs), "kernel_graph_node_calls": sum(event[5] > 0 for event in selected),
            "gpu_activity_union_ms": activity / 1e6, "gpu_detailed_activity_union_ms": union_ns(detailed) / 1e6,
            "gpu_observed_gap_ms": (window_ns - activity) / 1e6,
            "gpu_observed_gap_ms_per_cycle": (window_ns - activity) / len(chosen) / 1e6,
            "groups": summarize(lambda event: category(event.name)), "kernels": summarize(lambda event: event.name),
            "launch_shapes": summarize(lambda event: (event.name, event.grid, event.block)),
            "notes": ["Cycle boundaries use the first kernel of each graph correlation when available, otherwise the marker kernel.",
                      "Kernel sums include full execution durations by start time. GPU activity unions clip intervals at window edges.",
                      "Graph kernel gaps and between-body spans track graph kernels alone. The activity unions account for transfers and other recorded CUDA work.",
                      "CUDA graph spans can include time between nodes. Gaps are unobserved GPU activity, not CPU idle or device utilization.",
                      "Stable captured graph nodes and expected marker counts test repeatability; they cannot certify capture completeness.",
                      "Use unprofiled runs for latency and throughput comparisons."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, default=0)
    parser.add_argument("--end-ns", type=int, default=2**63 - 1)
    parser.add_argument("--marker", default=r"gdn_decode_scan", help="Regex matching the demangled marker kernel name")
    parser.add_argument("--markers-per-cycle", type=int, default=30)
    parser.add_argument("--graph-node-id", type=int, help="Choose this exact marker node in the captured graph")
    parser.add_argument("--device", type=int, help="Restrict analysis to this CUDA device ID")
    parser.add_argument("--discard-first", type=int, default=2)
    parser.add_argument("--discard-last", type=int, default=2)
    parser.add_argument("--min-cycles", type=int, default=8)
    args = parser.parse_args()
    if not (0 <= args.start_ns < args.end_ns <= 2**63 - 1 and args.markers_per_cycle > 0
            and args.discard_first >= 0 and args.discard_last >= 0 and args.min_cycles > 0):
        parser.error("Invalid interval or cycle counts")
    output = args.output.resolve()
    if not any(output.is_relative_to(ROOT / p) for p in ("docs/validation", "artifacts")):
        parser.error("Output must be in ignored docs/validation/ or artifacts/")
    try:
        with sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            report = measure_steps(connection, args.start_ns, args.end_ns, args.marker, args.markers_per_cycle,
                                   args.graph_node_id, args.device, args.discard_first, args.discard_last, args.min_cycles)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError, re.error, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps({"summary": str(output), "cycles": len(report["cycles"]),
                      "median_cycle_wall_ms": report["median_cycle_wall_ms"],
                      "kernel_calls": report["kernel_calls"]}))


if __name__ == "__main__":
    main()
