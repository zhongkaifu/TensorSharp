#!/usr/bin/env python3
"""Runs a tree's FULL InferenceWeb.Tests suite in class chunks (a crash or hang costs one chunk, not the run), then lists
every failure, every chunk that aborted and the outcome totals. The pin and any gates come from the caller's environment
(TS_TEST_GGML_BACKEND=cuda, ...); nothing is filtered by category. A final chunk runs whatever the class chunks did not name
(tests whose listed name is a custom display name), so the chunks cover the suite.

Usage: run-full-suite-chunked.py TREE OUT [--classes-per-chunk 40] [--chunk-timeout 5400] [--only-chunks 3,7]
       run-full-suite-chunked.py --summarize OUT
The tree must be built (Release). Failed classes can be re-run alone with --classes 'A,B'.
"""
import argparse
import glob
import json
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

NS = "{http://microsoft.com/schemas/VisualStudio/TeamTest/2010}"
PREFIX = "InferenceWeb.Tests."


def project(tree):
    return os.path.join(tree, "InferenceWeb.Tests", "InferenceWeb.Tests.csproj")


def list_classes(tree, out):
    p = subprocess.run(["dotnet", "test", project(tree), "-c", "Release", "--no-build", "--list-tests"],
                       capture_output=True, text=True)
    with open(os.path.join(out, "list-tests.log"), "w") as f:
        f.write(p.stdout + p.stderr)
    names, classes = [], set()
    on = False
    for line in p.stdout.splitlines():
        if "The following Tests are available" in line:
            on = True
            continue
        if on and line.startswith("    "):
            name = line.strip()
            names.append(name)
            head = name.split("(", 1)[0]
            if head.startswith(PREFIX) and head.count(".") >= 3:
                classes.add(head.rsplit(".", 1)[0])
    return names, sorted(classes)


def below(pid):
    """The processes started below PID, by distance: [{pid: command} of its children, of their children, ...]."""
    children = {}
    table = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,ppid=,args="], capture_output=True, text=True, errors="replace").stdout
    for line in table.splitlines():
        child, parent, command = (line.split(None, 2) + [""])[:3]
        children.setdefault(int(parent), {})[int(child)] = command
    levels = [{pid: ""}]
    while levels[-1]:
        levels.append({c: command for p in levels[-1] for c, command in children.get(p, {}).items()})
    return levels[1:-1]


def stop_run(process, grace=60):
    """Ends a `dotnet test` and everything below it. Ending only `dotnet test` leaves the test host running, which keeps its
    cores, its memory and its device beside every chunk that follows. The processes are ended one by one and get no group of
    their own: the run stays in its caller's group, so a queue wrapper or Ctrl-C still reaches it."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        process.wait()
        return

    def end(pids):
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    # The test host (and what tests started) first, the deepest before their parents. The console above it then reports the
    # aborted run and writes the results of the finished tests; the data collector beside it names the test that was running.
    hosts = below(process.pid)[1:]
    end(pid for level in reversed(hosts) for pid, command in level.items() if "datacollector" not in command)
    try:
        process.wait(grace)
    except subprocess.TimeoutExpired:
        end([pid for level in reversed(below(process.pid)) for pid in level] + [process.pid])
        process.wait()


def run_chunk(tree, out, idx, flt, timeout):
    trx = f"chunk-{idx:03d}.trx"
    log = os.path.join(out, f"chunk-{idx:03d}.log")
    cmd = ["dotnet", "test", project(tree), "-c", "Release", "--no-build", "--filter", flt,
           "--logger", f"trx;LogFileName={trx}", "--logger", "console;verbosity=normal", "--results-directory", out,
           "--blame-hang-timeout", "45m"]
    t0 = time.time()
    with open(log, "w") as f:
        process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = process.wait(timeout)
        except subprocess.TimeoutExpired:
            rc = "timeout"
        finally:
            if process.poll() is None:      # out of time, or this script is being interrupted
                stop_run(process)
    return {"chunk": idx, "rc": rc, "seconds": round(time.time() - t0, 1), "trx": trx, "log": os.path.basename(log)}


def parse_trx(path):
    res = {"passed": 0, "failed": 0, "skipped": 0, "other": 0, "failures": []}
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return None
    for r in root.iter(NS + "UnitTestResult"):
        o = r.get("outcome")
        if o == "Passed":
            res["passed"] += 1
        elif o == "Failed":
            res["failed"] += 1
            msg = r.find(f"{NS}Output/{NS}ErrorInfo/{NS}Message")
            res["failures"].append({"test": r.get("testName"),
                                    "message": (msg.text or "").strip().splitlines()[0][:300] if msg is not None and msg.text else ""})
        elif o == "NotExecuted":
            res["skipped"] += 1
        else:
            res["other"] += 1
    return res


def summarize(out):
    with open(os.path.join(out, "chunks.json")) as f:
        plan = json.load(f)
    tot = {"passed": 0, "failed": 0, "skipped": 0, "other": 0}
    failures, aborted = [], []
    for c in plan["runs"]:
        r = parse_trx(os.path.join(out, c["trx"]))
        log = open(os.path.join(out, c["log"]), errors="replace").read() if os.path.exists(os.path.join(out, c["log"])) else ""
        if r is None or c["rc"] == "timeout" or "Test Run Aborted" in log or "The active test run was aborted" in log:
            aborted.append({"chunk": c["chunk"], "rc": c["rc"], "classes": plan["chunks"][c["chunk"]][:5],
                            "hint": next((l.strip() for l in log.splitlines() if "aborted" in l.lower() or "crash" in l.lower()), "")})
        if r:
            for k in tot:
                tot[k] += r[k]
            failures += [dict(f, chunk=c["chunk"]) for f in r["failures"]]
    s = {"totals": tot, "failures": failures, "aborted_chunks": aborted, "chunks": len(plan["runs"]),
         "listed_tests": plan.get("listed_tests"), "env": plan.get("env")}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(tot), f"{len(failures)} failures, {len(aborted)} aborted chunks")
    for fl in failures:
        print(f"FAIL [{fl['chunk']}] {fl['test']}: {fl['message']}")
    for a in aborted:
        print(f"ABORTED chunk {a['chunk']} rc={a['rc']} {a['classes']} {a['hint']}")
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="TREE OUT, or OUT with --summarize")
    ap.add_argument("--classes-per-chunk", type=int, default=40)
    ap.add_argument("--chunk-timeout", type=int, default=5400)
    ap.add_argument("--only-chunks", default="")
    ap.add_argument("--classes", default="", help="run only these classes (comma list), one chunk")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.paths[-1])
        return
    if len(a.paths) != 2:
        ap.error("TREE OUT")
    a.tree, a.out = a.paths
    os.makedirs(a.out, exist_ok=True)
    if a.classes:
        classes = [c if c.startswith(PREFIX) else PREFIX + c for c in a.classes.split(",")]
        chunks = [classes]
        names = []
        rest = None
    else:
        names, classes = list_classes(a.tree, a.out)
        chunks = [classes[i:i + a.classes_per_chunk] for i in range(0, len(classes), a.classes_per_chunk)]
        rest = "&".join(f"FullyQualifiedName!~{c}." for c in classes)
    filters = ["|".join(f"FullyQualifiedName~{c}." for c in ch) for ch in chunks]
    if rest:
        chunks.append(["(remainder)"])
        filters.append(rest)
    only = {int(x) for x in a.only_chunks.split(",") if x}
    plan = {"tree": os.path.abspath(a.tree), "listed_tests": len(names), "classes": len(classes), "chunks": chunks,
            "env": {k: v for k, v in os.environ.items() if k.startswith(("TS_TEST", "TS_", "TENSORSHARP", "GGML", "CUDA"))},
            "runs": []}
    for i, flt in enumerate(filters):
        if only and i not in only:
            continue
        print(f"== {time.strftime('%H:%M:%S')} chunk {i}/{len(filters) - 1}: {len(chunks[i])} classes", flush=True)
        r = run_chunk(a.tree, a.out, i, flt, a.chunk_timeout)
        plan["runs"].append(r)
        t = parse_trx(os.path.join(a.out, r["trx"]))
        print(f"   rc={r['rc']} {r['seconds']}s " + (json.dumps({k: t[k] for k in ('passed', 'failed', 'skipped')}) if t else "no trx"), flush=True)
        with open(os.path.join(a.out, "chunks.json"), "w") as f:
            json.dump(plan, f, indent=1)
    summarize(a.out)


if __name__ == "__main__":
    main()
