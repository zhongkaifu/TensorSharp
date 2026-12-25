"""JSONL results: one row per event, appended and flushed at once, so a killed run keeps what it measured.

Row kinds (every row carries the run identity: machine, engine, engine_version, variant, backend, model, model_sha256,
profile, run_id, time):

  run      one per server launch: command line, environment, versions, files and hashes, machine, load average,
           the engine's own placement / memory lines, time to ready
  sample   one measured request or one scored item, with its raw timings and text
  metric   one aggregated number of a cell: value (median of `values`, or passed / n for an accuracy), n, min, max,
           values, failed (requests that errored and are not in `values`), unit, better ("higher" / "lower")
  cell     the end of a cell (suite / scenario / case): status ok | failed | skipped, with the reason
  note     free text worth keeping beside the numbers (warnings found in the engine log, ...)

A cell is the unit of resumption: a rerun with the same identity skips cells whose last `cell` row says ok or skipped
(--retry-failed reruns failed ones, --force everything). A skipped cell is "not measured", with its reason; it is never
counted as a result.
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time

SCHEMA = 1
IDENTITY = ("machine", "engine", "variant", "backend", "model", "profile")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_rows(path: str):
    """Rows of a results file; a torn last line (killed run) is ignored."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


class Recorder:
    def __init__(self, path: str, identity: dict, force: bool = False, retry_failed: bool = False,
                 echo=lambda *a: print(*a, flush=True)):
        self.path = path
        self.identity = dict(identity)
        self.echo = echo
        self.lock = threading.Lock()
        self.cells = {}
        self.counts = {"ok": 0, "failed": 0, "skipped": 0, "resumed": 0}
        key = tuple(self.identity.get(k) for k in IDENTITY)
        if not force:
            for row in read_rows(path):
                if row.get("kind") == "cell" and tuple(row.get(k) for k in IDENTITY) == key:
                    self.cells[(row.get("suite"), row.get("scenario"), row.get("case"))] = row.get("status")
            if retry_failed:
                self.cells = {k: v for k, v in self.cells.items() if v != "failed"}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")

    def close(self):
        self.file.close()

    def write(self, kind: str, **fields) -> dict:
        clash = set(fields) & {"schema", "time"} | set(fields) & set(self.identity)
        if clash:
            raise ValueError(f"row fields {sorted(clash)} would overwrite the row's identity")
        row = {"schema": SCHEMA, "kind": kind, "time": now_iso(), **self.identity, **fields}
        with self.lock:
            self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.file.flush()
        return row

    # -- cells ------------------------------------------------------------------------------------------------------
    def done(self, suite: str, scenario: str, case: str) -> bool:
        """True when an earlier run already finished this cell (the cell is then skipped silently)."""
        if self.cells.get((suite, scenario, str(case))) is not None:
            self.counts["resumed"] += 1
            return True
        return False

    def end(self, suite: str, scenario: str, case: str, status: str = "ok", reason: str | None = None, **fields):
        self.cells[(suite, scenario, str(case))] = status
        self.counts[status] = self.counts.get(status, 0) + 1
        self.write("cell", suite=suite, scenario=scenario, case=str(case), status=status, reason=reason, **fields)
        if status != "ok":
            self.echo(f"  [{status}] {suite}/{scenario}/{case}: {reason}")

    def skip(self, suite: str, scenario: str, case: str, reason: str):
        """Not measured, and why. Never a result."""
        self.end(suite, scenario, case, "skipped", reason)

    def fail(self, suite: str, scenario: str, case: str, reason: str, **fields):
        self.end(suite, scenario, case, "failed", reason, **fields)

    # -- rows -------------------------------------------------------------------------------------------------------
    def sample(self, suite: str, scenario: str, case: str, **fields) -> dict:
        return self.write("sample", suite=suite, scenario=scenario, case=str(case), **fields)

    def metric(self, suite: str, scenario: str, case: str, metric: str, values, unit: str = "", failed: int = 0,
               better: str | None = None, **fields) -> dict:
        """The median of `values` (numbers; None entries count as failed requests)."""
        numbers = [float(v) for v in values if v is not None]
        failed += sum(1 for v in values if v is None)
        value = statistics.median(numbers) if numbers else None
        row = self.write("metric", suite=suite, scenario=scenario, case=str(case), metric=metric, value=value,
                         unit=unit, n=len(numbers), min=min(numbers) if numbers else None,
                         max=max(numbers) if numbers else None, values=numbers, failed=failed, better=better, **fields)
        shown = "n/a" if value is None else f"{value:.4g}"
        spread = f" [{min(numbers):.4g}-{max(numbers):.4g}]" if len(numbers) > 1 else ""
        self.echo(f"  {suite}/{scenario}/{case} {metric} = {shown}{spread} {unit} n={len(numbers)}"
                  + (f" failed={failed}" if failed else ""))
        return row

    def score(self, suite: str, scenario: str, case: str, metric: str, passed: int, total: int, failed: int = 0,
              **fields) -> dict:
        """An accuracy: passed of total scored items (`failed` = requests that errored; they count as not passed)."""
        value = passed / total if total else None
        row = self.write("metric", suite=suite, scenario=scenario, case=str(case), metric=metric, value=value,
                         unit="fraction", n=total, passed=passed, failed=failed, better="higher", **fields)
        self.echo(f"  {suite}/{scenario}/{case} {metric} = {passed}/{total}" + (f" failed={failed}" if failed else ""))
        return row

    def note(self, text: str, **fields):
        self.write("note", text=text, **fields)
        self.echo(f"  note: {text}")
