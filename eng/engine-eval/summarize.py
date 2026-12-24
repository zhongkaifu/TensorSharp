#!/usr/bin/env python3
"""Turns engine-eval results (JSONL files written by run.py and nll_parity.py) into markdown tables.

  python3 eng/engine-eval/summarize.py RESULTS.jsonl [MORE.jsonl ...] [--out report.md] [--detail]
          [--machine mac] [--model gemma-4-e4b] [--profile full] [--reference tensorsharp/plain]

One section per machine, model and profile; one column per arm (engine / variant / backend); one row per cell and
metric. A number is the median of the cell's measured requests with its range and n:

    47.3 [46.8-47.7] n=3      median [min-max] and the number of measured requests
    19/31 (61%)               an accuracy: passed / scored items
    +                         fewer than 3 measured requests behind a median (a smoke number, not a result)
    !k                        k requests of the cell failed and are not in the number
    n/m: reason               not measured, and why (never filled in by extrapolation)
    FAILED: reason            the cell was attempted and failed

The last row written for a cell wins (a rerun replaces an earlier attempt). "ratio" columns divide so that a value
above 1 means the reference arm (the first TensorSharp arm, or --reference) is ahead: reference / other for
higher-is-better metrics, other / reference for lower-is-better ones.

Beyond the tables: the run conditions of every arm (version, command, files and hashes, placement lines, warnings),
whether every arm received the same requests (digests), greedy output identity between arms with the first divergence
and the log-probability gap there, each engine's variants against its plain variant (speed-up and identical text), and
the constrained / free decode ratio of the structured suite, and for the parallel suite the scaling curve, the mix
with each kind's slow-down, what happened under overload and the quality-under-load checks.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from evalcore.records import read_rows  # noqa: E402

SUITES = ["speed", "longctx", "agent", "multimodal", "structured", "quality", "parallel", "memory", "run"]
PER_CASE_DETAIL = {("agent", "tasks"), ("multimodal", None), ("quality", "greedy")}   # shown only with --detail
# parallel scenarios with a table of their own (render_parallel); their plain cell tables only with --detail
OWN_TABLE = {("parallel", s) for s in ("scaling", "mix", "invariance", "crosstalk", "integrity", "accuracy")}
REQUEST_KEYS = ("repeat", "question", "lane", "prompt", "turn", "req", "window", "arm")
SAME_REQUEST_SCENARIOS = {("speed", "prefill"), ("speed", "decode"), ("speed", "concurrency"), ("longctx", "depth"),
                          ("longctx", "decode"), ("structured", "constrained"), ("structured", "free"),
                          ("quality", "greedy"), ("quality", "determinism")}


def fmt(value) -> str:
    if value is None:
        return "n/a"
    a = abs(value)
    if a >= 100:
        return f"{value:.0f}"
    if a >= 10:
        return f"{value:.1f}"
    if a >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def cell_text(metric: dict | None, cell: dict | None) -> str:
    if metric is None:
        if cell is None:
            return "—"
        if cell.get("status") == "skipped":
            return f"n/m: {str(cell.get('reason'))[:70]}"
        if cell.get("status") == "failed":
            return f"FAILED: {str(cell.get('reason'))[:70]}"
        return "—"
    flags = ""
    if metric.get("failed"):
        flags += f" !{metric['failed']}"
    if metric.get("passed") is not None and metric.get("unit") == "fraction":
        n = metric.get("n") or 0
        share = f" ({metric['value']:.0%})" if metric.get("value") is not None and n else ""
        return f"{metric['passed']}/{n}{share}{flags}"
    if metric.get("value") is None:
        return "n/a" + flags
    n = metric.get("n") or 0
    timing = metric.get("unit") in ("s", "ms", "tok/s")
    show = fmt if timing or metric["value"] != int(metric["value"]) else (lambda v: str(int(v)) if v == int(v) else fmt(v))
    text = show(metric["value"])
    if n > 1 and metric.get("min") is not None and metric["min"] != metric["max"]:
        text += f" [{show(metric['min'])}-{show(metric['max'])}]"
    if timing or n > 1:
        text += f" n={n}"
    if timing and n < 3:
        flags = " +" + flags
    if metric.get("p5") is not None:
        text += f" p5 {fmt(metric['p5'])}"
    if metric.get("p95") is not None:
        text += f" p95 {fmt(metric['p95'])}"
    return text + flags


def ratio(reference: dict | None, other: dict | None) -> str:
    if not reference or not other or reference.get("value") in (None, 0) or other.get("value") in (None, 0):
        return ""
    better = reference.get("better")
    if better == "higher":
        return f"{reference['value'] / other['value']:.2f}"
    if better == "lower":
        return f"{other['value'] / reference['value']:.2f}"
    return ""


class Section:
    """All rows of one (machine, model, profile)."""

    def __init__(self):
        self.arms = OrderedDict()             # arm key -> latest run row
        self.metrics = {}                     # (arm, suite, scenario, case, metric) -> row
        self.cells = {}                       # (arm, suite, scenario, case) -> row
        self.samples = defaultdict(list)      # (arm, suite, scenario, case) -> rows
        self.notes = defaultdict(list)        # arm -> note rows
        self.order = OrderedDict()            # (suite, scenario) -> OrderedDict(case -> OrderedDict(metric -> True))
        self.run_ids = {}                     # (arm, suite, scenario, case) -> run_id of the last attempt

    def add(self, row: dict):
        arm = (row.get("engine"), row.get("variant"), row.get("backend"))
        kind = row.get("kind")
        if kind == "run":
            self.arms[arm] = row
        else:
            self.arms.setdefault(arm, {})
        key = (arm, row.get("suite"), row.get("scenario"), row.get("case"))
        if kind == "metric":
            self.metrics[key + (row.get("metric"),)] = row
            cases = self.order.setdefault((row["suite"], row["scenario"]), OrderedDict())
            cases.setdefault(row["case"], OrderedDict())[row["metric"]] = True
        elif kind == "cell":
            self.cells[key] = row
            self.order.setdefault((row["suite"], row["scenario"]), OrderedDict()).setdefault(row["case"], OrderedDict())
        elif kind == "sample":
            if self.run_ids.get(key) != row.get("run_id"):     # a rerun replaces the earlier attempt's samples
                self.run_ids[key] = row.get("run_id")
                self.samples[key] = []
            self.samples[key].append(row)
        elif kind == "note":
            self.notes[arm].append(row)

    def arm_list(self, reference: str | None) -> list:
        def rank(arm):
            name = "/".join(str(x) for x in arm[:2])
            first = 0 if (reference and name == reference) else 1
            return (first, 0 if str(arm[0]).startswith("tensorsharp") else 1, str(arm[0]), 0 if arm[1] == "plain" else 1,
                    str(arm[1]), str(arm[2]))
        return sorted(self.arms, key=rank)


def arm_name(arm) -> str:
    return f"{arm[0]} / {arm[1]} / {arm[2]}"


def table(header: list, rows: list) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in row) + " |" for row in rows]
    return out + [""]


def sample_key(row: dict) -> tuple:
    return tuple((k, row.get(k)) for k in REQUEST_KEYS if row.get(k) is not None)


def logprob_gap(sample: dict, at_char: int):
    """Top-1 minus top-2 log-probability of the token that covers character `at_char` of the sample's text."""
    position = 0
    for item in sample.get("logprobs") or []:
        token = item.get("token") or ""
        if position + len(token) > at_char:
            top = sorted((lp for _, lp in item.get("top") or [] if lp is not None), reverse=True)
            return top[0] - top[1] if len(top) > 1 else None
        position += len(token)
    return None


def first_difference(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def compare_texts(section: Section, a, b, suite: str, scenario: str) -> dict:
    """Pairs the samples of two arms request by request: {"pairs", "identical", "diverged": [(case, char, gap)]}."""
    out = {"pairs": 0, "identical": 0, "diverged": [], "different_requests": 0}
    for (arm, s, sc, case), rows in section.samples.items():
        if arm != a or s != suite or sc != scenario:
            continue
        others = {sample_key(r): r for r in section.samples.get((b, s, sc, case), [])}
        for row in rows:
            other = others.get(sample_key(row))
            if other is None or row.get("error") or other.get("error") or "text" not in row or "text" not in other:
                continue
            if row.get("request_sha256") != other.get("request_sha256"):
                out["different_requests"] += 1
                continue
            out["pairs"] += 1
            if row["text"] == other["text"]:
                out["identical"] += 1
            else:
                at = first_difference(row["text"], other["text"])
                gaps = [g for g in (logprob_gap(row, at), logprob_gap(other, at)) if g is not None]
                out["diverged"].append((case, at, min(gaps) if gaps else None))
    return out


def identity_line(result: dict) -> str:
    if not result["pairs"]:
        return "no paired outputs"
    text = f"{result['identical']}/{result['pairs']} identical"
    if result["diverged"]:
        parts = []
        for case, at, gap in result["diverged"][:8]:
            parts.append(f"{case} at char {at}" + (f" (top-2 gap {gap:.3f} nats)" if gap is not None else ""))
        text += "; first divergence: " + ", ".join(parts) + (" ..." if len(result["diverged"]) > 8 else "")
    if result["different_requests"]:
        text += f"; {result['different_requests']} pairs skipped (different request bytes)"
    return text


def request_identity(section: Section, arms: list) -> list:
    """Cells where the arms did not all send the same request digest."""
    problems, checked = [], 0
    by_request = defaultdict(dict)
    for (arm, suite, scenario, case), rows in section.samples.items():
        if (suite, scenario) not in SAME_REQUEST_SCENARIOS and suite not in ("multimodal", "parallel"):
            continue
        for row in rows:
            if row.get("request_sha256"):
                by_request[(suite, scenario, case, sample_key(row))][arm] = row["request_sha256"]
    for key, digests in by_request.items():
        if len(digests) > 1:
            checked += 1
            if len(set(digests.values())) > 1:
                problems.append(key)
    return [checked, problems]


# -- the parallel suite's own tables ------------------------------------------------------------------------------------
def _num(metric, key="value") -> str:
    return "—" if not metric or metric.get(key) is None else fmt(metric[key])


def _count(metric, key="value") -> str:
    return "—" if not metric or metric.get(key) is None else str(int(metric[key]))


def _frac(metric) -> str:
    if not metric or metric.get("passed") is None:
        return "—"
    return f"{metric['passed']}/{metric.get('n') or 0}" + (f" !{metric['failed']}" if metric.get("failed") else "")


def _level(case: str) -> int:
    digits = "".join(ch for ch in str(case).split("x")[0].split("-")[-1] if ch.isdigit())
    return int(digits) if digits else 0


def render_parallel(section: Section, arms: list, ref) -> list:
    """Scaling curve, the mix by kind, overload behavior, quality under load, variants under concurrency."""
    def get(arm, scenario, case, metric):
        return section.metrics.get((arm, "parallel", scenario, case, metric))

    def cases(scenario):
        return list(section.order.get(("parallel", scenario), {}))

    def cell(arm, scenario, case):
        return section.cells.get((arm, "parallel", scenario, case)) or {}

    def state(arm, scenario, case, text):
        c = cell(arm, scenario, case)
        if c.get("status") == "skipped":
            return f"n/m: {str(c.get('reason'))[:60]}"
        return text + (" (FAILED cell)" if c.get("status") == "failed" else "")

    out = []
    # -- serving conditions
    rows = []
    for arm in arms:
        serving = next((r.get("serving") for (a, s, _, _), rs in section.samples.items() if a == arm and s == "parallel"
                        for r in rs[:1] if r.get("serving")), None)
        if serving:
            flags = " ".join(f"{k} {v}" if v is not True else k for k, v in (serving.get("args") or {}).items())
            env = " ".join(f"{k}={v}" for k, v in (serving.get("env") or {}).items())
            rows.append([arm_name(arm), serving.get("slots"), serving.get("ctx"), serving.get("kv_tokens") or "engine default",
                         (flags + " " + env).strip()])
    if rows:
        out += ["### parallel: how each engine was launched for concurrent requests", ""]
        out += table(["arm", "slots", "context per request", "KV pool, tokens", "the engine's own flags"], rows)

    # -- the scaling curve
    levels = sorted(cases("scaling"), key=_level)
    if levels:
        out += ["### parallel: scaling curve (closed loop of short chats)", "",
                "aggregate tok/s = all completion tokens / wall time of a window; speed-up against the arm's own 1x; "
                "efficiency = speed-up / level; Jain = fairness of the requests' own rates (1 = equal).", ""]
        header = ["level"] + [arm_name(a) + ": aggregate tok/s" for a in arms] + [f"ratio vs {a[0]}/{a[1]}" for a in arms[1:] if ref]
        rows = []
        for case in levels:
            found = [get(a, "scaling", case, "aggregate_tok_s") for a in arms]
            row = [case] + [cell_text(m, section.cells.get((a, "parallel", "scaling", case))) for a, m in zip(arms, found)]
            rows.append(row + ([ratio(found[0], m) for m in found[1:]] if ref else []))
        out += table(header, rows)
        for arm in arms:
            rows = []
            for case in levels:
                if not any(k[0] == arm and k[1:4] == ("parallel", "scaling", case) for k in section.metrics):
                    continue
                g = lambda name, key="value": _num(get(arm, "scaling", case, name), key)    # noqa: E731
                errors = get(arm, "scaling", case, "errors") or {}
                kinds = ", ".join(f"{k}: {v}" for k, v in (errors.get("kinds") or {}).items())
                memory = next((f"{_num(get(arm, 'scaling', case, 'peak_' + f))} ({f[:-4]})" for f in
                               ("vram_process_mib", "footprint_mib", "rss_mib") if get(arm, "scaling", case, "peak_" + f)), "—")
                rows.append([case, g("speedup_vs_1x"), g("scaling_efficiency"), g("request_tok_s"), g("request_tok_s", "p5"),
                             g("ttft_s", "p50"), g("ttft_s", "p95"), g("ttft_s", "max"), g("total_s", "p50"), g("total_s", "p95"),
                             g("jain_fairness"), (str(int(errors.get("value") or 0)) + (f" ({kinds})" if kinds else "")), memory])
            if rows:
                out += [f"{arm_name(arm)}:", ""] + table(
                    ["level", "speed-up", "efficiency", "request tok/s p50", "p5", "TTFT p50 s", "p95", "max",
                     "total p50 s", "p95", "Jain", "errors", "peak memory MiB"], rows)

    # -- the mix, by kind
    mixes = [c for c in cases("mix") if c != "solo"]
    if cases("mix"):
        out += ["### parallel: a realistic mix, one request at a time and together", "",
                "pass = requests whose checked answer is right; total = send to last token (median); slow-down = total "
                "in the mix / total alone.", ""]
        kinds = []
        for (arm, suite, scenario, case, metric) in section.metrics:
            if (suite, scenario) == ("parallel", "mix") and metric.startswith("pass.") and metric[5:] not in kinds:
                kinds.append(metric[5:])
        for arm in arms:
            rows = []
            for case in ["solo"] + mixes:
                if not get(arm, "mix", case, "wall_s"):
                    continue
                rows.append([case, "all", _frac(get(arm, "mix", case, "pass")), _num(get(arm, "mix", case, "ttft_s"), "p50"),
                             _num(get(arm, "mix", case, "total_s"), "p50"), _num(get(arm, "mix", case, "total_s"), "p95"), "",
                             _num(get(arm, "mix", case, "wall_s")), _num(get(arm, "mix", case, "wall_speedup_vs_solo"))])
                for kind in kinds:
                    rows.append([case, kind, _frac(get(arm, "mix", case, "pass." + kind)),
                                 _num(get(arm, "mix", case, "ttft_s." + kind)), _num(get(arm, "mix", case, "total_s." + kind)),
                                 _num(get(arm, "mix", case, "total_s." + kind), "p95"),
                                 _num(get(arm, "mix", case, "slowdown." + kind)), "", ""])
            if rows:
                out += [f"{arm_name(arm)}:", ""] + table(
                    ["cell", "kind", "pass", "TTFT p50 s", "total p50 s", "total p95 s", "slow-down", "wall s",
                     "wall speed-up vs solo"], rows)

    # -- overload: what happened
    lines = []
    for case in cases("overload"):
        for arm in arms:
            c = cell(arm, "overload", case)
            if c.get("behavior"):
                extra = "" if c.get("exceeds_kv_pool") is not False else " (the requests fit the KV pool of this launch)"
                warned = f"; engine log: {'; '.join(str(w)[:120] for w in c['engine_warnings'][:2])}" if c.get("engine_warnings") else ""
                lines.append(f"- {case}, {arm_name(arm)} ({c.get('slots')} slots, KV pool {c.get('kv_tokens') or 'default'}): "
                             f"{c['behavior']}{extra}{warned}")
    if lines:
        out += ["### parallel: overload (what happened, not a score)", ""] + lines + [""]

    # -- quality under load
    rows = []

    def add(label, scenario, case, text_of):
        if any(k[1:4] == ("parallel", scenario, case) for k in section.metrics) or any(
                k[1:4] == ("parallel", scenario, case) for k in section.cells):
            rows.append([label] + [state(a, scenario, case, text_of(a)) for a in arms])

    for case in cases("invariance"):
        what = "K identical requests at once" if case.startswith("identical") else "one request among K-1 others"
        add(f"batch invariance, {what} ({case}): texts identical to the request alone", "invariance", case,
            lambda a, c=case: _frac(get(a, "invariance", c, "identical_to_solo"))
            + (f"; first divergence at char {_count(get(a, 'invariance', c, 'first_divergence_char'), 'min')} "
               f"(about token {_count(get(a, 'invariance', c, 'first_divergence_token'), 'min')})"
               if get(a, "invariance", c, "first_divergence_char") else "")
            + (f"; distinct texts among K: up to {_count(get(a, 'invariance', c, 'distinct_among_k'), 'max')}"
               if get(a, "invariance", c, "distinct_among_k") else "")
            + f"; alone twice identical {_frac(get(a, 'invariance', c, 'solo_repeat_identical'))}")
    for case in cases("crosstalk"):
        add(f"cross-talk ({case}): contamination events / requests; own answer right", "crosstalk", case,
            lambda a, c=case: f"{_count(get(a, 'crosstalk', c, 'contamination_events'))} / "
                              f"{(get(a, 'crosstalk', c, 'contamination_events') or {}).get('requests', '—')}; "
                              f"{_frac(get(a, 'crosstalk', c, 'own_answer_correct'))}")
    for case in cases("integrity"):
        for name, label in (("finish_reason_present", "a finish reason"), ("done_marker_present", "the [DONE] terminator"),
                            ("usage_present", "a usage block"), ("length_consistent", "usage consistent with max_tokens"),
                            ("usage_monotonic", "usage counts never decrease"), ("text_intact", "text intact"),
                            ("usage_matches_text", "usage = tokens of the streamed text (engine's tokenizer)")):
            if any(get(a, "integrity", case, name) for a in arms):
                add(f"streams under load ({case}): {label}", "integrity", case,
                    lambda a, c=case, n=name: _frac(get(a, "integrity", c, n)))
    for case in cases("accuracy"):
        def accuracy_text(a, c=case):
            changed = get(a, "accuracy", c, "verdicts_changed") or {}
            text = (f"{_frac(get(a, 'accuracy', c, 'sequential_accuracy'))} -> {_frac(get(a, 'accuracy', c, 'concurrent_accuracy'))}; "
                    f"wall {_num(get(a, 'accuracy', c, 'sequential_wall_s'))} -> {_num(get(a, 'accuracy', c, 'concurrent_wall_s'))} s "
                    f"({_num(get(a, 'accuracy', c, 'wall_speedup'))}x)")
            if changed.get("value"):
                text += f"; verdicts changed: {len(changed.get('flipped_to_fail') or [])} to fail " \
                        f"({', '.join((changed.get('flipped_to_fail') or [])[:4])}), {len(changed.get('flipped_to_pass') or [])} to pass"
            if get(a, "accuracy", c, "texts_identical"):
                text += f"; same text {_frac(get(a, 'accuracy', c, 'texts_identical'))}"
            return text
        concurrency = next((cell(a, "accuracy", case).get("concurrency") for a in arms if cell(a, "accuracy", case).get("concurrency")), "N")
        add(f"accuracy, {case}: one at a time -> {concurrency} at a time", "accuracy", case, accuracy_text)
    if rows:
        out += ["### parallel: quality under load", "",
                "Batch invariance is a fact about an engine (greedy outputs may differ at numerical near-ties when the "
                "batch changes), not a failure; a contamination event or a broken stream is a defect.", ""]
        out += table(["check"] + [arm_name(a) for a in arms], rows)

    # -- each engine's variants under concurrency (speculative decoding)
    lines = []
    for arm in arms:
        plain = (arm[0], "plain", arm[2])
        if arm[1] == "plain" or plain not in section.arms:
            continue
        for case in levels:
            a, b = get(arm, "scaling", case, "aggregate_tok_s"), get(plain, "scaling", case, "aggregate_tok_s")
            if a and b and a.get("value") and b.get("value"):
                mine = {(r.get("window"), r.get("req")): r.get("text_sha256") for r in section.samples.get((arm, "parallel", "scaling", case), []) if not r.get("error")}
                theirs = {(r.get("window"), r.get("req")): r.get("text_sha256") for r in section.samples.get((plain, "parallel", "scaling", case), []) if not r.get("error")}
                both = [k for k in mine if k in theirs]
                same = sum(1 for k in both if mine[k] == theirs[k])
                lines.append(f"- {arm_name(arm)} vs plain, scaling {case}: {a['value'] / b['value']:.2f}x aggregate "
                             f"({fmt(a['value'])} vs {fmt(b['value'])} tok/s); same text {same}/{len(both)} requests")
    if lines:
        out += ["### parallel: variants under concurrency (against the engine's plain variant)", ""] + lines + [""]
    return out


def render(section: Section, title: str, detail: bool, reference: str | None) -> list:
    arms = section.arm_list(reference)
    ref = arms[0] if arms and (str(arms[0][0]).startswith("tensorsharp") or reference) else None
    out = [f"## {title}", ""]

    # -- run conditions
    out += ["### Arms", ""]
    rows = []
    for arm in arms:
        run = section.arms.get(arm) or {}
        files = "; ".join(f"{os.path.basename(f['path'])} {str(f.get('sha256'))[:12]} ({f.get('sha256_source')})"
                          for f in run.get("files") or [])
        ready = run.get("ready") or {}
        info = run.get("machine_info") or {}
        rows.append([arm_name(arm), run.get("engine_version"), run.get("time"), files,
                     fmt(ready.get("first_reply_s")) if ready.get("first_reply_s") else "",
                     run.get("ctx_tokens"), info.get("load_average")])
    out += table(["arm (engine / variant / backend)", "version", "run started (UTC)", "files (sha256, source)",
                  "first launch to first reply, s", "ctx", "load average"], rows)
    for arm in arms:
        run = section.arms.get(arm) or {}
        out.append(f"<details><summary>{arm_name(arm)}: command, placement lines, warnings</summary>")
        out.append("")
        if run.get("command"):
            out.append("`" + " ".join(str(c) for c in run["command"]) + "`")
            out.append("")
        if run.get("env"):
            out.append("env: `" + json.dumps(run["env"], ensure_ascii=False) + "`")
            out.append("")
        for line in (run.get("engine_lines") or [])[:40]:
            out.append(f"- `{line[:300]}`")
        for note in section.notes.get(arm, [])[:20]:
            out.append(f"- NOTE: {str(note.get('text'))[:300]}")
        out += ["", "</details>", ""]

    # -- same requests for every arm
    checked, problems = request_identity(section, arms)
    if checked:
        out.append(f"Request digests: {checked - len(problems)} of {checked} requests sent by more than one arm were "
                   f"identical across arms" + ("." if not problems else
                   f"; DIFFERENT: {', '.join('/'.join(str(p) for p in k[:3]) for k in problems[:10])}."))
        out.append("")

    # -- one table per suite and scenario
    for suite in SUITES:
        for (s, scenario), cases in section.order.items():
            if s != suite:
                continue
            per_case = (suite, scenario) in PER_CASE_DETAIL or ((suite, None) in PER_CASE_DETAIL and scenario != "summary")
            if (per_case or (suite, scenario) in OWN_TABLE) and not detail:
                continue
            header = ["case", "metric"] + [arm_name(a) for a in arms] + [f"ratio vs {a[0]}/{a[1]}" for a in arms[1:] if ref]
            rows = []
            for case, metrics in cases.items():
                states = {(section.cells.get((a, suite, scenario, case)) or {}).get("status") for a in arms}
                if not metrics and not states & {"skipped", "failed"}:
                    continue      # a cell that only holds samples (e.g. the initial launch): nothing to tabulate
                names = list(metrics) or [""]
                if scenario == "summary" and not detail and case not in ("all", "constrained", "free"):
                    # per-category rows of a summary: the accuracy only (everything with --detail)
                    names = [n for n in names if any((section.metrics.get((a, suite, scenario, case, n)) or {}).get("unit")
                                                     == "fraction" for a in arms)] or names[:1]
                for name in names:
                    row = [case, name]
                    found = [section.metrics.get((a, suite, scenario, case, name)) for a in arms]
                    for a, metric in zip(arms, found):
                        row.append(cell_text(metric, section.cells.get((a, suite, scenario, case))))
                    if ref:
                        row += [ratio(found[0], m) for m in found[1:]]
                    rows.append(row)
            if rows:
                out += [f"### {suite}: {scenario}", ""] + table(header, rows)
        if suite == "parallel":
            out += render_parallel(section, arms, ref)

    # -- outputs compared between arms
    if ref and len(arms) > 1:
        lines = []
        for other in arms[1:]:
            # not structured/constrained: each engine's own grammar decides the whitespace of a constrained reply
            for suite, scenario in (("quality", "greedy"), ("speed", "decode")):
                result = compare_texts(section, ref, other, suite, scenario)
                if result["pairs"] or result["different_requests"]:
                    lines.append(f"- {arm_name(ref)} vs {arm_name(other)}, {suite}/{scenario}: {identity_line(result)}")
        if lines:
            out += ["### Greedy output identity between arms", "",
                    "Same weights, greedy decoding: outputs should agree up to numerical near-ties. A gap near zero at "
                    "the first divergence is a near-tie; a large gap is a real difference to explain.", ""] + lines + [""]

    # -- variants of one engine against its plain variant
    lines = []
    for arm in arms:
        if arm[1] == "plain":
            continue
        plain = (arm[0], "plain", arm[2])
        if plain not in section.arms:
            continue
        for (s, scenario), cases in section.order.items():
            if (s, scenario) != ("speed", "decode"):
                continue
            for case in cases:
                a = section.metrics.get((arm, s, scenario, case, "decode_tok_s"))
                b = section.metrics.get((plain, s, scenario, case, "decode_tok_s"))
                if a and b and a.get("value") and b.get("value"):
                    lines.append(f"- {arm_name(arm)} vs plain, decode/{case}: {a['value'] / b['value']:.2f}x "
                                 f"({fmt(a['value'])} vs {fmt(b['value'])} tok/s)")
        for suite, scenario in (("speed", "decode"), ("quality", "greedy")):
            result = compare_texts(section, plain, arm, suite, scenario)
            if result["pairs"]:
                lines.append(f"- {arm_name(arm)} vs plain, {suite}/{scenario} text: {identity_line(result)}")
    if lines:
        out += ["### Variants against the engine's plain variant (speculative decoding: speed and identity)", ""] + lines + [""]

    # -- perplexity parity: per-window NLL paired between arms
    lines = []
    if ref:
        for key, row in section.metrics.items():
            arm, suite, scenario, case, metric = key
            if (suite, scenario, metric) != ("quality", "nll", "ppl") or arm == ref or not row.get("chunk_nll"):
                continue
            base = section.metrics.get((ref, suite, scenario, case, metric)) or {}
            a, b = base.get("chunk_nll") or [], row["chunk_nll"]
            n = min(len(a), len(b))
            if n < 2:
                continue
            diffs = [a[i] - b[i] for i in range(n)]
            mean = sum(diffs) / n
            se = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5 / n ** 0.5
            verdict = "within" if abs(mean) <= 2 * se else "OUTSIDE"
            same_tokens = (base.get("scored_per_chunk") == row.get("scored_per_chunk"))
            lines.append(f"- {case}: {arm_name(ref)} PPL {fmt(base.get('value'))} vs {arm_name(arm)} PPL {fmt(row.get('value'))}; "
                         f"mean NLL difference per window {mean:+.4f} nats (SE {se:.4f}, {n} windows): {verdict} two "
                         f"standard errors" + ("" if same_tokens else "; the tools scored different numbers of tokens per window"))
    if lines:
        out += ["### Perplexity parity (each engine's own offline scorer, same text and windows)", ""] + lines + [""]

    # -- structured: constrained against free
    lines = []
    for arm in arms:
        c = section.metrics.get((arm, "structured", "summary", "constrained", "reply_tok_s"))
        f = section.metrics.get((arm, "structured", "summary", "free", "reply_tok_s"))
        if c and f and c.get("value") and f.get("value"):
            lines.append(f"- {arm_name(arm)}: constrained / free reply rate (completion tokens / request time) "
                         f"{c['value'] / f['value']:.2f} ({fmt(c['value'])} vs {fmt(f['value'])} tok/s)")
    if lines:
        out += ["### Structured output: cost of the schema constraint", ""] + lines + [""]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--detail", action="store_true", help="also the per-task / per-case tables of agent, multimodal, greedy")
    ap.add_argument("--machine")
    ap.add_argument("--model")
    ap.add_argument("--profile")
    ap.add_argument("--reference", help="engine/variant of the arm the ratios refer to (default: the first TensorSharp arm)")
    args = ap.parse_args()
    sections = OrderedDict()
    count = 0
    for path in args.files:
        for row in read_rows(path):
            if args.machine and row.get("machine") != args.machine:
                continue
            if args.model and row.get("model") != args.model:
                continue
            if args.profile and row.get("profile") != args.profile:
                continue
            key = (row.get("machine"), row.get("model"), row.get("profile"))
            sections.setdefault(key, Section()).add(row)
            count += 1
    lines = ["# Engine evaluation results", "",
             f"{count} rows from {len(args.files)} file(s). Legend: `median [min-max] n`; `+` fewer than 3 measured "
             "requests; `!k` k failed requests; `n/m` not measured (with the reason); ratio > 1 = the reference arm is "
             "ahead.", ""]
    for (machine_name, model, profile), section in sections.items():
        lines += render(section, f"{machine_name}: {model} ({profile} profile)", args.detail, args.reference)
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {args.out} ({len(sections)} section(s), {count} rows)")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
