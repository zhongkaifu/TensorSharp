#!/usr/bin/env python3
"""Repeat already-built shared-runtime tests and keep every run's evidence.

Example (from the repository root, after building the test project):
  python3 eng/validation/shared-runtime-concurrency-stress.py --repeat 160 \
    --dotnet dotnet --output artifacts/shared-runtime-concurrency

The default filter selects nine managed CPU / simulated TP=2 cases per iteration.
An A40 host or TS_TEST_GGML_BACKEND=cuda does not turn these cases into GPU tests.
Use --filter to select an explicitly gated hardware suite when that is intended.
This tool never restores, builds, changes environment variables, or probes devices.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


DEFAULT_FILTER = (
    "FullyQualifiedName~SharedRuntimeConcurrencyDiagnosticsTests."
    "ControlledAdmissionsMatchSingleDeviceGreedy"
)
ENVIRONMENT_KEYS = (
    "TS_TEST_GGML_BACKEND",
    "TS_UNIFIED_MIXED_FORWARD",
    "TS_UNIFIED_PROMPTS_APART",
    "GGML_CUDA_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GGML_CUDA_ALLREDUCE",
    "NCCL_P2P_DISABLE",
    "TS_GGML_TP_F32_NCCL",
    "TS_GGML_TP_P2P_ALLREDUCE",
)
TRX_NAMESPACE = {"t": "http://microsoft.com/schemas/VisualStudio/TeamTest/2010"}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def metadata_command(arguments: list[str], cwd: Path) -> dict:
    try:
        result = subprocess.run(
            arguments,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        return {"exit_code": result.returncode, "output": result.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"exit_code": None, "error": str(error)}


def stop_process(process: subprocess.Popen) -> None:
    """Stop the test host's process group on POSIX, retaining its log and TRX."""
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
        process.wait(timeout=5)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()


def parse_trx(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "error": "TRX was not produced", "case_outcomes": {}}
    try:
        root = ET.parse(path).getroot()
        results = root.findall(".//t:UnitTestResult", TRX_NAMESPACE)
        outcomes: dict[str, int] = {}
        cases = []
        for result in results:
            outcome = result.get("outcome", "Unknown")
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            case = {"name": result.get("testName"), "outcome": outcome}
            if outcome not in ("Passed", "NotExecuted"):
                message = result.find("t:Output/t:ErrorInfo/t:Message", TRX_NAMESPACE)
                if message is not None:
                    case["message"] = message.text
            cases.append(case)
        counters = root.find(".//t:ResultSummary/t:Counters", TRX_NAMESPACE)
        summary = root.find(".//t:ResultSummary", TRX_NAMESPACE)
        return {
            "path": str(path),
            "case_count": len(cases),
            "case_outcomes": outcomes,
            "counters": dict(counters.attrib) if counters is not None else {},
            "outcome": summary.get("outcome") if summary is not None else None,
            "cases": cases,
        }
    except (OSError, ET.ParseError) as error:
        return {"path": str(path), "error": str(error), "case_outcomes": {}}


def run_iteration(arguments: list[str], cwd: Path, folder: Path, timeout: int) -> dict:
    folder.mkdir(parents=True, exist_ok=False)
    log_path = folder / "console.log"
    started = time.monotonic()
    result = {"command": arguments, "console": str(log_path), "started_at": utc_now()}
    with log_path.open("w", encoding="utf-8") as log:
        log.write("Command (argument array): " + json.dumps(arguments) + "\n")
        log.flush()
        try:
            process = subprocess.Popen(
                arguments,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=os.name == "posix",
            )
            try:
                result["exit_code"] = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                result["timed_out"] = True
                stop_process(process)
                result["exit_code"] = process.returncode
            except KeyboardInterrupt:
                stop_process(process)
                result["interrupted"] = True
                result["exit_code"] = process.returncode
        except OSError as error:
            result["launch_error"] = str(error)
            result["exit_code"] = None
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        result["finished_at"] = utc_now()
    trx = parse_trx(folder / "results.trx")
    result["trx"] = trx
    outcomes = trx["case_outcomes"]
    reasons = []
    if result.get("timed_out"):
        reasons.append("subprocess timeout")
    if result.get("interrupted"):
        reasons.append("interrupted")
    if result.get("launch_error"):
        reasons.append("test process could not start")
    if result["exit_code"] != 0:
        reasons.append("nonzero or unavailable dotnet exit code")
    if "error" in trx:
        reasons.append(trx["error"])
    if not trx.get("case_count"):
        reasons.append("no test cases were reported")
    if not outcomes.get("Passed", 0) and not any(
        count for outcome, count in outcomes.items() if outcome not in ("Passed", "NotExecuted")
    ):
        reasons.append("no tests actually executed (all skipped or none discovered)")
    if any(count for outcome, count in outcomes.items() if outcome not in ("Passed", "NotExecuted")):
        reasons.append("one or more test cases failed or had an unexpected outcome")
    if any(int(trx.get("counters", {}).get(key, "0")) for key in ("failed", "error", "timeout", "aborted", "notRunnable", "disconnected")):
        reasons.append("TRX counters reported test or host errors")
    if trx.get("outcome") not in ("Passed", "Completed"):
        reasons.append("TRX run did not complete successfully")
    result["successful"] = not reasons
    result["failure_reasons"] = reasons
    return result


def write_summary(path: Path, summary: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    repository = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=positive_int, default=160, help="iterations, not test cases (default: 160)")
    parser.add_argument("--filter", default=DEFAULT_FILTER, help="dotnet test filter; passed as one argument")
    parser.add_argument("--dotnet", default="dotnet", help="dotnet executable path or command name")
    parser.add_argument("--project", type=Path, default=repository / "InferenceWeb.Tests/InferenceWeb.Tests.csproj")
    parser.add_argument("--configuration", default="Release", help="configuration that was already built (default: Release)")
    parser.add_argument("--output", type=Path, default=repository / "artifacts/shared-runtime-concurrency")
    parser.add_argument("--timeout", type=positive_int, default=300, help="seconds allowed for each iteration (default: 300)")
    args = parser.parse_args()
    project = args.project.resolve()
    if not project.is_file():
        parser.error(f"test project does not exist: {project}")
    # A caller may select another checkout, such as the unpatched baseline. Identify
    # the project being tested, not whichever checkout happened to supply this script.
    project_root = metadata_command(["git", "rev-parse", "--show-toplevel"], project.parent)
    repository = Path(project_root["output"]).resolve() if project_root.get("exit_code") == 0 else project.parent

    run_name = dt.datetime.now(dt.timezone.utc).strftime("run-%Y%m%dT%H%M%S.%fZ") + f"-{os.getpid()}"
    directory = args.output.resolve() / run_name
    directory.mkdir(parents=True, exist_ok=False)
    summary_path = directory / "summary.json"
    head = metadata_command(["git", "rev-parse", "HEAD"], repository)
    status = metadata_command(["git", "status", "--porcelain=v1"], repository)
    sdk = metadata_command([args.dotnet, "--version"], repository)
    summary = {
        "started_at": utc_now(),
        "repository": str(repository),
        "head": head.get("output") if head.get("exit_code") == 0 else None,
        "worktree_dirty": bool(status.get("output")) if status.get("exit_code") == 0 else None,
        "git_metadata": {"head": head, "status": status},
        "sdk": sdk,
        "environment": {key: os.environ.get(key) for key in ENVIRONMENT_KEYS},
        "project": str(project),
        "configuration": args.configuration,
        "filter": args.filter,
        "requested_iterations": args.repeat,
        "timeout_seconds": args.timeout,
        "default_case_note": "The default selection is managed CPU with simulated TP=2, not hardware validation.",
        "iterations": [],
        "completed_iterations": 0,
        "successful_iterations": 0,
        "failed_iterations": 0,
        "case_outcomes": {"Passed": 0, "Failed": 0, "NotExecuted": 0},
        "total_reported_test_cases": 0,
    }
    write_summary(summary_path, summary)
    for number in range(1, args.repeat + 1):
        folder = directory / f"iteration-{number:04d}"
        command = [
            args.dotnet, "test", str(project), "--no-build", "--no-restore",
            "--configuration", args.configuration, "--filter", args.filter,
            "--results-directory", str(folder), "--logger", "trx;LogFileName=results.trx",
        ]
        result = run_iteration(command, repository, folder, args.timeout)
        result["iteration"] = number
        summary["iterations"].append(result)
        summary["completed_iterations"] += 1
        summary["successful_iterations" if result["successful"] else "failed_iterations"] += 1
        for outcome, count in result["trx"]["case_outcomes"].items():
            summary["case_outcomes"][outcome] = summary["case_outcomes"].get(outcome, 0) + count
            summary["total_reported_test_cases"] += count
        summary["updated_at"] = utc_now()
        write_summary(summary_path, summary)
        print(
            f"iteration {number}/{args.repeat}: {'PASS' if result['successful'] else 'FAIL'}; "
            f"cases={result['trx'].get('case_count', 0)}; "
            f"outcomes={json.dumps(result['trx']['case_outcomes'], sort_keys=True)}; "
            f"seconds={result['elapsed_seconds']}",
            flush=True,
        )
        if result.get("interrupted"):
            break
    summary["finished_at"] = utc_now()
    summary["successful"] = summary["failed_iterations"] == 0 and summary["completed_iterations"] == args.repeat
    write_summary(summary_path, summary)
    print(f"Summary: {summary_path}", flush=True)
    return 0 if summary["successful"] else 1


if __name__ == "__main__":
    sys.exit(main())
