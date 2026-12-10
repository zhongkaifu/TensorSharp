#!/usr/bin/env python3
"""Prepare, run and summarize long-context benchmarks."""

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
from threading import Barrier
import time
from urllib.request import urlopen

from oai_bench import one_request


WARMUP_PROMPT = "Write a short poem about the change of seasons."
TAIL = "\n\nBased on the text above, write a detailed, numbered and well-organized summary."
RETRIEVAL_RECORDS = (("Orchid Archive", 10), ("Quartz Archive", 50), ("Cedar Archive", 90))
RETRIEVAL_TAIL = (
    "\n\nFind the access codes listed in the archive records above for Orchid Archive, "
    "Quartz Archive, and Cedar Archive. Copy the three codes exactly, one per line, in that order."
)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def stop_server(server):
    with suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def process_snapshot(pid):
    """Optional Linux counters for this PID, not its children; reads are not atomic."""
    result = {"pid": pid, "utc": now(), "monotonic_s": time.monotonic(), "available": False}
    process = Path("/proc") / str(pid)
    try:
        # comm can contain spaces and parentheses; the remaining fields start at state (field 3).
        fields = (process / "stat").read_text().rsplit(") ", 1)[1].split()
        result.update(available=True, start_time_ticks=int(fields[19]),
                      minor_faults=int(fields[7]), major_faults=int(fields[9]),
                      user_cpu_ticks=int(fields[11]), system_cpu_ticks=int(fields[12]),
                      clock_ticks_per_second=os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError) as error:
        result["error"] = str(error)
        return result
    selections = (
        (process / "io", "io_bytes_and_calls", {"rchar", "wchar", "syscr", "syscw", "read_bytes", "write_bytes"}),
        (process / "status", "memory_kib", {"VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem", "VmSwap"}),
        (Path("/proc/meminfo"), "system_memory_kib", {"MemAvailable", "Cached", "SwapCached", "Dirty", "Writeback"}),
    )
    for path, name, keys in selections:
        try:
            values = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
            result[name] = {key: int(values[key].split()[0]) for key in keys if key in values}
        except (OSError, ValueError, IndexError) as error:
            result.setdefault("partial_errors", {})[name] = str(error)
    return result


def retrieval_source(document, offsets, target, repeat, corpus_hash):
    inserts = []
    needles = []
    for record, percent in RETRIEVAL_RECORDS:
        code = "ACCESS-" + digest(f"{corpus_hash}:{target}:{repeat}:{record}")[:10].upper()
        offset = offsets[target * percent // 100][0]
        line_end = document.rfind("\n", max(0, offset - 220), offset)
        if line_end != -1:
            offset = line_end
        inserts.append((offset, f"\n\nArchive record for {record}. Access code: {code}.\n\n"))
        needles.append({"record": record, "code": code})
    for offset, insertion in reversed(inserts):
        document = document[:offset] + insertion + document[offset:]
    return document, needles


def prepare(args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    source = args.corpus.read_text(encoding="utf-8").strip()
    if not source:
        raise ValueError("The source corpus is empty.")
    corpus_hash = digest(source)
    args.output.mkdir(parents=True, exist_ok=True)
    source_tokens = count(source)
    if source_tokens == 0:
        raise ValueError("The tokenizer produced no source tokens.")
    max_tokens = max(args.sizes)
    copies = max(2, (max_tokens // source_tokens) + 2)
    body = "\n\n".join(f"Part {part}\n{source}" for part in range(1, copies + 1))
    while count(body) < max_tokens:
        body += f"\n\nNext part\n{source}"

    cases = []
    tail = RETRIEVAL_TAIL if args.retrieval else TAIL
    tail_tokens = count(tail)
    for repeat in range(1, args.repeats + 1):
        prefix = f"Benchmark document {repeat:03d}. Read the complete text carefully.\n\n"
        full = prefix + body
        full_tokens = tokenizer.encode(full, add_special_tokens=False)
        for target in sorted(set(args.sizes)):
            document = full
            offsets = full_tokens.offsets
            needles = None
            if args.retrieval:
                # Distinct material at the start for every target and repeat.
                heading = f"Archive file {target:06d}-{repeat:03d}.\n\n"
                document, needles = retrieval_source(full, offsets, target, repeat, corpus_hash)
                document = heading + document
                offsets = tokenizer.encode(document, add_special_tokens=False).offsets
            # Use tokenizer offsets to cut at a token boundary. Encoding across
            # the cut and instruction again accounts for a possible BPE merge.
            cut_index = max(0, target - tail_tokens - 1)
            for _ in range(8):
                cut = offsets[cut_index][1]
                prompt = document[:cut] + tail
                encoded = tokenizer.encode(prompt, add_special_tokens=False)
                actual = len(encoded.ids)
                if abs(actual - target) <= 2:
                    break
                cut_index += target - actual
            if abs(actual - target) > 2:
                raise ValueError(f"Cannot construct the {target}-token prompt (last estimate {actual}).")
            filename = f"ctx{target}-r{repeat}.txt"
            case = {"target_tokens": target, "payload_tokens": actual, "repeat": repeat,
                    "file": filename, "sha256": digest(prompt)}
            if needles is not None:
                starts = [start for start, _ in encoded.offsets]
                for needle, (_, percent) in zip(needles, RETRIEVAL_RECORDS):
                    code = needle["code"]
                    if prompt.count(code) != 1:
                        raise ValueError(f"Expected one occurrence of {code} in the finished prompt.")
                    position = bisect_right(starts, prompt.index(code)) - 1
                    fraction = position / actual
                    if abs(fraction - percent / 100) > 0.025:
                        raise ValueError(f"Access code {code} is outside its expected position in {filename}.")
                    needle.update(position_tokens=position, position_fraction=fraction)
                case["needles"] = needles
            (args.output / filename).write_text(prompt, encoding="utf-8")
            cases.append(case)
    manifest = {"tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                "corpus_sha256": corpus_hash, "corpus_tokens": source_tokens,
                "protocol": "retrieval" if args.retrieval else "throughput", "cases": cases}
    save_json(args.output / "manifest.json", manifest)
    print(f"Prepared {len(cases)} prompts in {args.output}", flush=True)
    return 0


def request_args(port, model, reasoning, timeout, output_tokens, ignore_eos):
    reasoning_values = {"reasoning_effort": "none"} if reasoning == "top" else {
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    return argparse.Namespace(base_url=f"http://127.0.0.1:{port}", model=model, timeout=timeout,
                              max_tokens=output_tokens, temperature=0.0, top_p=1.0,
                              top_k=None, seed=0, ignore_eos=ignore_eos, include_usage=True,
                              raw_completions=False, system=None, extra_body=json.dumps(reasoning_values),
                              api_key=None, _n_prompts=1)


def completion_status(raw, payload, target, output, tolerance, retrieval):
    if raw.get("error"):
        return "request_failed", raw["error"]
    prompt = raw.get("prompt_tokens")
    observed = raw.get("completion_tokens")
    details = (raw.get("usage") or {}).get("prompt_tokens_details") or {}
    if not isinstance(prompt, int) or raw.get("tokens_from") != "usage":
        return "usage_missing", "Engine did not return both authoritative prompt and completion usage."
    if details.get("cached_tokens", 0):
        return "cached_prompt", f"Engine reported {details['cached_tokens']} cached prompt tokens."
    if abs(prompt - target) > tolerance or prompt + 2 < payload:
        return "input_mismatch", f"Expected approximately {target} prompt tokens, engine reported {prompt}."
    if retrieval:
        if not isinstance(observed, int) or not 0 <= observed <= output or raw.get("finish_reason") not in {"stop", "length"}:
            return "output_mismatch", f"Expected a finished response of up to {output} tokens, got {observed} and {raw.get('finish_reason')}."
        return "ok", None
    if observed != output or raw.get("finish_reason") != "length":
        return "output_mismatch", f"Expected {output} output tokens and length finish, got {observed} and {raw.get('finish_reason')}."
    if not raw.get("ttft_s") or not raw.get("decode_tok_s"):
        return "timing_missing", "No measurable first-token/decode interval was present in the stream."
    return "ok", None


def grade_retrieval(content, needles):
    scores = []
    for needle in needles:
        code = re.escape(needle["code"])
        recovered = re.search(rf"(?<![\w-]){code}(?![\w-])", content) is not None
        scores.append({**needle, "recovered": recovered})
    return scores


def run(args, shared_server=None):
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        raise ValueError("Supply the server command after --.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    protocol = manifest.get("protocol", "throughput")
    if protocol not in {"throughput", "retrieval"}:
        raise ValueError(f"Unknown prompt manifest protocol: {protocol}.")
    retrieval = protocol == "retrieval"
    sizes = set(args.sizes) if args.sizes else None
    cases = sorted((c for c in manifest["cases"] if sizes is None or c["target_tokens"] in sizes),
                   key=lambda c: (c["target_tokens"], c["repeat"]))
    if not cases:
        raise ValueError("The manifest contains none of the requested context lengths.")
    waves = []
    for target in sorted({case["target_tokens"] for case in cases}):
        selected = [case for case in cases if case["target_tokens"] == target]
        if args.batches is not None:
            count = args.batches * args.concurrency
            if len(selected) < count:
                raise ValueError(f"Need {count} distinct prompts at context {target}; found {len(selected)}.")
            selected = selected[:count]
        if len(selected) % args.concurrency:
            raise ValueError(f"Context {target} has an incomplete concurrency wave; use --batches.")
        if len({case['sha256'] for case in selected}) != len(selected):
            raise ValueError(f"Context {target} has duplicate prompts.")
        waves.extend(selected[i:i + args.concurrency] for i in range(0, len(selected), args.concurrency))
    cases = [case for wave in waves for case in wave]
    followup = getattr(args, "retrieval_manifest", None)
    if followup:
        document = json.loads(followup.read_text(encoding="utf-8"))
        if retrieval or document.get("protocol") != "retrieval":
            raise ValueError("--retrieval-manifest requires throughput followed by retrieval.")
        for field in ("tokenizer_sha256", "corpus_sha256"):
            if document.get(field) != manifest.get(field):
                raise ValueError(f"Retrieval manifest differs in {field}.")
        targets = {case["target_tokens"] for case in cases}
        available = {case["target_tokens"] for case in document["cases"]}
        if not targets <= available:
            raise ValueError("Retrieval manifest does not cover all throughput lengths.")
        if (args.results / (args.lane + "-retrieval")).exists():
            raise ValueError("The follow-up retrieval lane already exists.")
    out = args.results / args.lane
    out.mkdir(parents=True, exist_ok=False)
    status = {"engine": args.engine, "lane": args.lane, "weights": args.weights,
              "kv_dtype": args.kv_dtype, "revision": args.revision, "notes": args.notes,
              "concurrency": args.concurrency, "context_limit": args.context_limit, "output_tokens": args.tokens,
              "protocol": protocol,
              "manifest_tokenizer_sha256": manifest.get("tokenizer_sha256"),
              "manifest_corpus_sha256": manifest.get("corpus_sha256"),
              "command": command, "started_utc": now(), "ready": False, "cases": []}
    if followup:
        status.update(followup_retrieval_lane=args.lane + "-retrieval", followup_started=False)
    if shared_server is not None:
        status.update(shared_server_lane=shared_server[2].name,
                      shared_server_log=os.path.relpath(shared_server[2] / "server.log", out),
                      shared_warmup=os.path.relpath(shared_server[2] / "warmup.json", out),
                      shared_device_log=os.path.relpath(shared_server[2] / "device.csv", out) if shared_server[3] else None)
    status_path = out / "status.json"
    save_json(status_path, status)
    manifest_directory = args.manifest.parent
    server = None
    monitor = None
    device_log = None
    stop = False
    try:
        if shared_server is None:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                    raise RuntimeError(f"Port {args.port} already has a server.")
        if args.sample_gpu:
            device_log = (out / "device.csv").open("w", encoding="utf-8")
            try:
                monitor = subprocess.Popen(
                    ["nvidia-smi", "--query-gpu=timestamp,memory.total,memory.used,utilization.gpu,temperature.gpu,clocks.sm",
                     "--format=csv,nounits", "-l", "1"], stdout=device_log, stderr=subprocess.STDOUT)
            except OSError as exc:
                status["device_sampling_error"] = str(exc)
        log_context = (out / "server.log").open("w", encoding="utf-8") if shared_server is None else nullcontext()
        with log_context as log:
            if shared_server is not None:
                server, model = shared_server[:2]
                if server.poll() is not None:
                    raise RuntimeError(f"Shared server exited with code {server.poll()}; see shared_server_log.")
            else:
                startup = time.monotonic()
                server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while server.poll() is None and time.monotonic() - startup < args.startup_timeout:
                    try:
                        with urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=3) as response:
                            model = json.load(response)["data"][0]["id"]
                        break
                    except (OSError, ValueError, KeyError, IndexError):
                        time.sleep(2)
                else:
                    raise RuntimeError(f"Server did not start (exit code {server.poll()}); see server.log.")
                status["startup_s"] = time.monotonic() - startup
            status.update(ready=True, model=model)
            if args.sample_process:
                status.update(server_pid=server.pid, process_sampling="Linux /proc, server PID only; no descendants")
            save_json(status_path, status)
            client = request_args(args.port, model, args.reasoning, args.timeout, args.tokens, ignore_eos=not retrieval)
            if shared_server is None:
                warmup = one_request(client, {"prompt": WARMUP_PROMPT, "max_tokens": 12}, -1)
                save_json(out / "warmup.json", warmup)
                if warmup.get("error"):
                    raise RuntimeError(f"Short warmup failed: {warmup['error']}")
            for wave_index, wave in enumerate(waves):
                target = wave[0]["target_tokens"]
                reason = None
                if server.poll() is not None:
                    log_name = "shared_server_log" if shared_server is not None else "server.log"
                    kind, reason = "server_exited", f"Server exited with code {server.poll()}; see {log_name}."
                elif any(case["payload_tokens"] + args.tokens > args.context_limit for case in wave):
                    kind, reason = "context_not_configured", "Payload and requested output exceed this lane's configured context."
                if reason:
                    results = [{**case, "status": kind, "reason": reason, "wave": wave_index} for case in wave]
                else:
                    prompts = []
                    for case in wave:
                        prompt = (manifest_directory / case["file"]).read_text(encoding="utf-8")
                        if digest(prompt) != case["sha256"]:
                            raise ValueError(f"Prompt hash mismatch: {case['file']}")
                        prompts.append(prompt)
                    print(f"{args.lane}: {target} input tokens, {len(wave)} simultaneous requests", flush=True)
                    before = process_snapshot(server.pid) if args.sample_process else None
                    started = now()
                    barrier = Barrier(len(wave))

                    def request(position):
                        barrier.wait()
                        return one_request(client, {"prompt": prompts[position]}, wave_index * args.concurrency + position)

                    if len(wave) == 1:
                        responses = [request(0)]
                    else:
                        with ThreadPoolExecutor(max_workers=len(wave)) as workers:
                            try:
                                responses = list(workers.map(request, range(len(wave))))
                            except (Exception, KeyboardInterrupt):
                                # Release workers still waiting for peers and close live connections before joining them.
                                barrier.abort()
                                stop_server(server)
                                raise
                    ended = now()
                    after = process_snapshot(server.pid) if args.sample_process else None
                    results = []
                    for case, raw in zip(wave, responses):
                        kind, reason = completion_status(raw, case["payload_tokens"], target, args.tokens, args.tolerance, retrieval)
                        result = {**case, "wave": wave_index, "wall_s": raw.get("e2e_s"), "request": raw,
                                  "request_started_utc": started, "request_ended_utc": ended,
                                  "status": kind, "reason": reason}
                        if args.sample_process:
                            result.update(process_before=before, process_after=after)
                        if kind == "ok":
                            result.update(prompt_tokens=raw["prompt_tokens"], completion_tokens=raw["completion_tokens"],
                                          ttft_s=raw["ttft_s"], decode_tok_s=raw["decode_tok_s"], e2e_s=raw["e2e_s"])
                            if raw["ttft_s"]:
                                result["effective_prefill_tok_s"] = raw["prompt_tokens"] / raw["ttft_s"]
                            if retrieval:
                                scores = grade_retrieval(raw["content"], case["needles"])
                                result.update(retrieval_scores=scores, retrieval_recovered=sum(s["recovered"] for s in scores))
                        results.append(result)
                for result in results:
                    print(f"{args.lane}: {target} repeat {result['repeat']} {result['status']}", flush=True)
                status["cases"].extend(results)
                save_json(status_path, status)
            if followup:
                child = argparse.Namespace(**vars(args))
                child.manifest, child.lane = followup, args.lane + "-retrieval"
                child.retrieval_manifest, child.sample_gpu = None, False
                child.sizes = sorted({case["target_tokens"] for case in cases})
                status["followup_started"] = True
                status["throughput_ended_utc"] = now()
                save_json(status_path, status)
                status["followup_exit_code"] = run(child, shared_server=(server, model, out, device_log is not None))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        status["error"] = str(exc)
        print(status["error"], file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        status["error"] = "Lane interrupted."
        stop = True
    finally:
        if server is not None and shared_server is None:
            status["server_exit_code_before_cleanup"] = server.poll()
            stop_server(server)
        if monitor is not None and monitor.poll() is None:
            monitor.terminate()
            try:
                monitor.wait(timeout=3)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        if device_log is not None:
            device_log.close()
        recorded = {(c["target_tokens"], c["repeat"]) for c in status["cases"]}
        for case in cases:
            if (case["target_tokens"], case["repeat"]) not in recorded:
                status["cases"].append({**case, "status": "not_run", "reason": status.get("error", "Lane ended before request.")})
        status["ended_utc"] = now()
        save_json(status_path, status)
    if stop or status.get("followup_exit_code") == 130:
        return 130
    return int(bool(status.get("error") or status.get("followup_exit_code"))
               or any(c["status"] != "ok" for c in status["cases"]))


SUMMARY_FIELDS = ("prompt_tokens", "completion_tokens", "ttft_s", "effective_prefill_tok_s", "decode_tok_s", "e2e_s")


def summarize(args):
    rows = []
    prompts = {}
    protocol = None
    tokenizer = None
    for filename in args.status:
        lane = json.loads(filename.read_text(encoding="utf-8"))
        current_protocol = (lane.get("protocol", "throughput"), lane["concurrency"], lane["output_tokens"])
        if protocol is None:
            protocol = current_protocol
        if current_protocol != protocol:
            raise ValueError(f"Different protocol, concurrency or output budget: {filename}.")
        current_tokenizer = lane.get("manifest_tokenizer_sha256")
        if current_tokenizer is not None:
            if tokenizer is not None and current_tokenizer != tokenizer:
                raise ValueError(f"Different prompt tokenizer: {filename}.")
            tokenizer = current_tokenizer
        for case in lane["cases"]:
            key = (case["target_tokens"], case["repeat"])
            if prompts.setdefault(key, case["sha256"]) != case["sha256"]:
                raise ValueError(f"Different prompt bytes for context {key[0]}, repeat {key[1]}: {filename}.")
        for target in sorted({c["target_tokens"] for c in lane["cases"]}):
            cases = [c for c in lane["cases"] if c["target_tokens"] == target]
            ok = [c for c in cases if c["status"] == "ok"]
            row = {k: lane[k] for k in ("engine", "lane", "revision", "weights", "kv_dtype", "context_limit")}
            row.update(target_tokens=target, passed=len(ok), attempts=len(cases),
                       result="ok" if len(ok) == len(cases) else "partial" if ok else "unavailable",
                       failures=sorted({f"{c['status']}: {c['reason']}" for c in cases if c["status"] != "ok"}))
            retrieval = protocol[0] == "retrieval"
            for key in SUMMARY_FIELDS[:2] if retrieval else SUMMARY_FIELDS:
                all_metrics = [c[key] for c in ok if c.get(key) is not None]
                row[key] = statistics.median(all_metrics) if all_metrics else None
            if retrieval:
                recovered = sum(c["retrieval_recovered"] for c in ok)
                graded = sum(len(c["needles"]) for c in ok)
                row.update(retrieval_recovered=recovered if graded else None, retrieval_graded=graded,
                           retrieval_expected=sum(len(c["needles"]) for c in cases),
                           retrieval_accuracy=recovered / graded if graded else None)
            rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    save_json(args.output / "summary.json", rows)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**r, "failures": " | ".join(r["failures"])} for r in rows)
    if args.plot:
        plot_summary(rows, args.output, protocol[0] == "retrieval")
    return 0


def plot_summary(rows, output, retrieval):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    sizes = sorted({row["target_tokens"] for row in rows})
    if retrieval:
        metrics = [("retrieval_accuracy", "Exact access codes recovered")]
        filename = "long-context-retrieval"
        headline = "Single-request retrieval · missing points did not complete"
    else:
        metrics = [("ttft_s", "Time to first token (s)"),
                   ("effective_prefill_tok_s", "Effective prefill (tokens/s)"),
                   ("decode_tok_s", "Streamed decode (tokens/s)")]
        filename = "long-context"
        headline = "Single-request long-context benchmark · missing points did not complete"
    plot, axes = plt.subplots(1, len(metrics), figsize=(max(6, 4.4 * len(metrics)), 4.7),
                             layout="constrained", squeeze=False)
    lanes = list(dict.fromkeys(row["lane"] for row in rows))
    for ax, (field, title) in zip(axes[0], metrics):
        for lane_index, lane in enumerate(lanes):
            chosen = {r["target_tokens"]: r[field] for r in rows if r["lane"] == lane}
            if retrieval:
                width = 0.8 / len(lanes)
                offset = (lane_index - (len(lanes) - 1) / 2) * width
                completed = [(i + offset, chosen[size]) for i, size in enumerate(sizes)
                             if chosen.get(size) is not None]
                ax.bar([x for x, _ in completed], [y for _, y in completed], width=width, label=lane)
            else:
                ax.plot(sizes, [chosen.get(size) for size in sizes], marker="o", label=lane)
        ax.set_title(title)
        ax.set_xticks(range(len(sizes)) if retrieval else sizes, [f"{s // 1024}K" for s in sizes])
        ax.set_xlabel("Requested input tokens")
        ax.grid(axis="y", alpha=0.25)
    if retrieval:
        axes[0][0].set_yticks([0, 1 / 3, 2 / 3, 1])
        axes[0][0].set_ylim(-0.05, 1.05)
        axes[0][0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0][0].legend(fontsize="small")
    plot.suptitle(headline)
    plot.savefig(output / f"{filename}.png", dpi=180)
    plot.savefig(output / f"{filename}.svg")
    plt.close(plot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer.json for common prompt sizing.")
    prep.add_argument("--corpus", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--sizes", type=int, nargs="+", default=[65536, 131072, 262144])
    prep.add_argument("--repeats", type=int, help="Defaults to one for retrieval and two for throughput.")
    prep.add_argument("--retrieval", action="store_true", help="Measure retrieval of three access codes instead of summarization throughput.")
    prep.set_defaults(invoke=prepare)
    bench = sub.add_parser("run")
    for key in ("engine", "lane", "weights", "kv-dtype", "revision"):
        bench.add_argument(f"--{key}", required=True)
    bench.add_argument("--notes", default="")
    bench.add_argument("--port", type=int, default=23728)
    bench.add_argument("--context-limit", type=int, required=True)
    bench.add_argument("--manifest", type=Path, required=True)
    bench.add_argument("--retrieval-manifest", type=Path,
                       help="After throughput, run retrieval on the same server into a separate <lane>-retrieval receipt.")
    bench.add_argument("--results", type=Path, required=True)
    bench.add_argument("--sizes", type=int, nargs="+")
    bench.add_argument("--tokens", type=int, default=128)
    bench.add_argument("--concurrency", type=int, default=1, help="Clients launched together at each context length.")
    bench.add_argument("--batches", type=int, help="Waves per context length, using distinct manifest prompts.")
    bench.add_argument("--reasoning", choices=["top", "kwargs"], default="kwargs")
    bench.add_argument("--timeout", type=float, default=1800)
    bench.add_argument("--startup-timeout", type=float, default=900)
    bench.add_argument("--sample-gpu", action="store_true")
    bench.add_argument("--sample-process", action="store_true",
                       help="Record Linux /proc server-PID counters before/after each request, outside measured wall time.")
    bench.add_argument("--tolerance", type=int, default=64, help="Allowed prompt template overhead relative to target.")
    bench.add_argument("command", nargs=argparse.REMAINDER)
    bench.set_defaults(invoke=run)
    summary = sub.add_parser("summarize")
    summary.add_argument("--status", type=Path, nargs="+", required=True)
    summary.add_argument("--output", type=Path, required=True)
    summary.add_argument("--plot", action="store_true")
    summary.set_defaults(invoke=summarize)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.repeats is None:
            args.repeats = 1 if args.retrieval else 2
        minimum = 4096 if args.retrieval else 256
        if args.repeats < 1 or min(args.sizes) < minimum:
            parser.error(f"Use positive repeats and input lengths of at least {minimum} tokens.")
    if args.mode == "run":
        if args.tokens < 2 or args.context_limit < 1 or args.tolerance < 0:
            parser.error("Use at least two generated tokens, positive context and nonnegative tolerance.")
        if args.concurrency < 1 or (args.batches is not None and args.batches < 1):
            parser.error("Concurrency and batch count must be positive.")

        def interrupt_lane(_signo, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt_lane)
    return args.invoke(args)


if __name__ == "__main__":
    sys.exit(main())
