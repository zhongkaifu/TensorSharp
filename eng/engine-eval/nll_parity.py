#!/usr/bin/env python3
"""Perplexity parity: scores the same text with each engine's own offline scorer and writes the results as engine-eval
rows (suite `quality`, scenario `nll`), so summarize.py shows them beside the served measurements.

  python3 eng/engine-eval/nll_parity.py --machine mac --model gemma-4-e4b --out artifacts/engine-eval/mac-gemma4.jsonl
          [--engines tensorsharp,llamacpp] [--ctx 1024] [--chunks 8] [--text FILE] [--wrapper "<queue command>"]

No server is involved: an engine takes part when its spec has a "perplexity" block (llama.cpp: llama-perplexity;
TensorSharp: eng/TeacherForcedNll built against the measured tree without rebuilding it). Both follow one protocol:
the text is cut into windows of --ctx tokens and the second half of every window is scored. Each engine is its own
process, one after the other (--wrapper puts each under the machine's job queue). An engine without such a tool is
recorded as not measured ("no offline scorer"): log-probabilities over HTTP are not comparable across engines here.

The text is the harness corpus (English, generated, the same bytes everywhere) unless --text names a file. Rows:
`ppl` and `nll_per_token` (nats) with the per-window NLL sums in `chunk_nll` (summarize.py pairs them between arms:
mean difference per window and its standard error), `scored_tokens`, and the tool's own token hash where it has one.
A difference within two standard errors is the two engines' arithmetic; a larger one is a real difference to explain.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run as driver  # noqa: E402
from evalcore import corpus, engines, machine, profiles, records  # noqa: E402

SUITE, SCENARIO = "quality", "nll"


def parse_llama_perplexity(text: str) -> dict:
    """Running perplexities `[k]value` -> per-window NLL sums; the final estimate."""
    running = [(int(k), float(v)) for k, v in re.findall(r"\[(\d+)\]\s*([0-9]+\.[0-9]+)", text)]
    final = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", text)
    tokens = re.search(r"n_ctx=(\d+)", text)
    if not running or not final:
        raise ValueError("no perplexity in the tool's output")
    half = (int(tokens.group(1)) // 2) if tokens else None
    chunk_mean, previous = [], 0.0
    for k, ppl in running:
        total = k * math.log(ppl)
        chunk_mean.append(total - previous)     # this window's mean NLL per scored token
        previous = total
    return {"ppl": float(final.group(1)), "ppl_error": float(final.group(2)), "chunk_mean_nll": chunk_mean,
            "scored_per_chunk": half}


def parse_teacher_forced(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    if not summary.get("complete"):
        raise ValueError("TeacherForcedNll did not finish (summary.json complete=false)")
    rows = summary["chunk_rows"]
    return {"ppl": summary["ppl"], "chunk_mean_nll": [r["nll_sum"] / r["scored"] for r in rows],
            "scored_per_chunk": summary.get("scored_per_chunk"), "all_finite": summary.get("all_finite"),
            "token_ids_sha256": summary.get("text_token_ids_sha256"), "top1_accuracy": summary.get("top1_accuracy")}


PARSERS = {"llama-perplexity": lambda text, out_dir: parse_llama_perplexity(text),
           "teacher-forced-nll": lambda text, out_dir: parse_teacher_forced(out_dir)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engines", default="tensorsharp,llamacpp")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--text", help="a UTF-8 text file (default: the harness corpus, generated)")
    ap.add_argument("--profile", default="full", help="the profile name the rows are filed under")
    ap.add_argument("--backend")
    ap.add_argument("--var", action="append", default=[])
    ap.add_argument("--wrapper", default="", help="a command prefix for each model run (the machine's job queue)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    work = os.path.join(os.path.splitext(os.path.abspath(args.out))[0] + ".runs", f"{stamp}-nll")
    os.makedirs(work, exist_ok=True)
    if args.text:
        text_file = os.path.abspath(args.text)
    else:
        text_file = os.path.join(work, "nll-text.txt")
        with open(text_file, "w", encoding="utf-8") as f:
            f.write(corpus.prose("nll", int(args.ctx * (args.chunks + 1) * 5.2), "en"))
    case = f"ctx{args.ctx}x{args.chunks}"
    failed = False
    for name in [e for e in args.engines.split(",") if e]:
        try:
            arm = driver.resolve_arm(args.machine, name, args.model, "plain", args.backend, profiles.build("full"),
                                     args.var, out_dir, True)
        except (engines.SpecError, KeyError, OSError) as e:
            print(f"error: {name}: {e}", file=sys.stderr)
            failed = True
            continue
        engine, variables = arm["engine"], arm["variables"]
        version = engines.version(engine, variables)
        main_file = next((f for f in arm["files"] if f["name"] == "model_file"), arm["files"][0] if arm["files"] else {})
        identity = {"machine": arm["mach"]["machine"], "engine": arm["engine_name"], "engine_version": version["version"],
                    "variant": "plain", "backend": arm["backend"], "model": arm["model"]["model"],
                    "model_sha256": main_file.get("sha256"), "profile": args.profile, "run_id": f"{stamp}-{os.getpid()}"}
        rec = records.Recorder(args.out, identity, force=args.force)
        try:
            if rec.done(SUITE, SCENARIO, case):
                continue
            tool = engine.get("perplexity")
            if arm["not_local"]:
                rec.fail(SUITE, SCENARIO, case, arm["not_local"])
                failed = True
                continue
            if not tool:
                rec.skip(SUITE, SCENARIO, case, "no offline scorer for this engine (no \"perplexity\" block in its spec)")
                continue
            tool_dir = os.path.join(work, f"{arm['engine_name']}-tool")
            run_out = os.path.join(work, f"{arm['engine_name']}-out")
            v = {**variables, "text_file": text_file, "ppl_ctx": args.ctx, "ppl_chunks": args.chunks, "tool_dir": tool_dir,
                 "out_dir": run_out, "work_dir": work}
            log_path = os.path.join(work, f"{arm['engine_name']}.log")
            with open(log_path, "w") as log:
                for step in tool.get("prepare", []):
                    if step.get("copy"):
                        source, target = engines.expand(step["copy"], v)
                        shutil.copytree(source, target, dirs_exist_ok=True,
                                        ignore=shutil.ignore_patterns("bin", "obj"))
                        continue
                    command = engines.expand(step["cmd"], v)
                    log.write("$ " + " ".join(command) + "\n")
                    log.flush()
                    done = subprocess.run(command, cwd=engines.expand(step["cwd"], v) if step.get("cwd") else None,
                                          stdout=log, stderr=subprocess.STDOUT)
                    if done.returncode != 0:
                        raise RuntimeError(f"preparing the scorer failed (exit {done.returncode}): see {log_path}")
                command = shlex.split(args.wrapper) + engines.expand(tool["cmd"], v)
                env = {**os.environ, **engines.expand(tool.get("env", {}), v)}
                log.write("$ " + " ".join(command) + "\n")
                log.flush()
                started = time.time()
                done = subprocess.run(command, cwd=engines.expand(tool["cwd"], v) if tool.get("cwd") else None, env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
            with open(log_path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            if done.returncode != 0:
                raise RuntimeError(f"the scorer exited {done.returncode}: {' | '.join(text.splitlines()[-6:])[-600:]}")
            result = PARSERS[tool["parse"]](text, run_out)
            chunks = result["chunk_mean_nll"]
            rec.write("run", command=command, files=arm["files"], version_detail=version["detail"],
                      machine_info=machine.info(), tool=tool["parse"], text_file=text_file,
                      text_sha256=machine.sha256_file(text_file), seconds=round(time.time() - started, 1))
            extra = {k: result.get(k) for k in ("ppl_error", "scored_per_chunk", "all_finite", "token_ids_sha256",
                                                "top1_accuracy") if result.get(k) is not None}
            rec.write("metric", suite=SUITE, scenario=SCENARIO, case=case, metric="ppl", value=result["ppl"], unit="ppl",
                      n=len(chunks), min=None, max=None, values=[], failed=0, better="lower", chunk_nll=chunks, **extra)
            mean = sum(chunks) / len(chunks)
            rec.metric(SUITE, SCENARIO, case, "nll_per_token", chunks, unit="nats", better="lower", mean=mean)
            rec.end(SUITE, SCENARIO, case)
            print(f"  {arm['engine_name']}: PPL {result['ppl']:.4f} over {len(chunks)} windows of {args.ctx} tokens")
        except (RuntimeError, ValueError, OSError, KeyError, engines.SpecError) as e:
            rec.fail(SUITE, SCENARIO, case, f"{type(e).__name__}: {e}")
            failed = True
        finally:
            rec.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
