#!/usr/bin/env python3
"""Compare DiffusionGemma Server builds on one idle NVIDIA GPU, rejecting thermally throttled samples."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request

# Warm and time the same cases on each server to avoid counting cold graph creation as inference.
PROMPTS = (
    "What is 17 times 23? Give just the number.",
    "Complete this sentence in English: The capital of France is",
    "Reply with a single JSON object with the keys name and age for a person named Alex who is 31.",
    "In one brief sentence, explain why a solar eclipse occurs.",
)
THERMAL_QUERY = ",".join((
    "temperature.gpu", "clocks.sm",
    "clocks_event_reasons_counters.sw_thermal_slowdown",
    "clocks_event_reasons_counters.hw_thermal_slowdown",
))


def sample_gpu(gpu):
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, f"--query-gpu={THERMAL_QUERY}", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip()
    try:
        temp, clock, sw, hw = (int(field.strip()) for field in raw.split(","))
    except ValueError as exc:
        raise RuntimeError("NVIDIA thermal counters are unavailable; cannot certify this comparison.") from exc
    return dict(temp_c=temp, clock_mhz=clock, sw_us=sw, hw_us=hw)


def wait_cool(gpu, max_temp, timeout):
    deadline = time.monotonic() + timeout
    while True:
        state = sample_gpu(gpu)
        if state["temp_c"] <= max_temp:
            return state
        if time.monotonic() >= deadline:
            raise TimeoutError(f"GPU did not cool to {max_temp}°C; last sample {state}.")
        time.sleep(1)


def thermal_delta(before, after):
    deltas = [after[key] - before[key] for key in ("sw_us", "hw_us")]
    if min(deltas) < 0:
        raise RuntimeError("A thermal counter reset during a request; rerun the comparison.")
    return sum(deltas)


def request(url, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        # Do not send the local benchmark through a configured HTTP proxy.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{exc.code} {exc.read().decode(errors='replace')}") from exc


def measure(opts, url, model, prompt):
    before = wait_cool(opts.gpu, opts.max_start_temp, opts.cool_timeout)
    started = time.perf_counter()
    result = request(url + "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": 48, "seed": 123,
        "multi_agent": False, "tool_choice": "none",
    })
    elapsed = (time.perf_counter() - started) * 1000
    after = sample_gpu(opts.gpu)
    delta = thermal_delta(before, after)
    choice = result["choices"][0]
    msg = choice["message"]
    return dict(ms=elapsed, before=before, after=after, thermal_delta_us=delta,
                text=msg["content"], reasoning=msg.get("reasoning_content", msg.get("reasoning")),
                finish=choice["finish_reason"], usage=result["usage"])


def visit(opts, lane, index):
    name, dotnet, dll = lane
    url = f"http://127.0.0.1:{opts.port}"
    env = dict(os.environ, DOTNET_ROOT=str(dotnet.parent), CUDA_VISIBLE_DEVICES=opts.gpu,
               MAX_CONTEXT="4096", DIFFUSION_STEPS=str(opts.steps), DIFFUSION_MAX_BATCH="1")
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check.bind(("127.0.0.1", opts.port))
    with (opts.out / f"{index:02}-{name}.log").open("w") as log:
        process = subprocess.Popen([
            str(dotnet), str(dll), "--model", str(opts.model), "--backend", "ggml_cuda",
            "--host", "127.0.0.1", "--port", str(opts.port), "--no-webui",
            "--no-skills", "--no-multi-agent", "--no-prefix-cache",
        ], cwd=dll.parent, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 300
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} server exited; see {log.name}")
                try:
                    mid = request(url + "/v1/models", timeout=2)["data"][0]["id"]
                    break
                except (OSError, RuntimeError, ValueError, KeyError, IndexError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{name} server did not become ready; see {log.name}")
                    time.sleep(1)
            for prompt in PROMPTS:
                measure(opts, url, mid, prompt)
            for round_no in range(opts.rounds):
                for i in (range(len(PROMPTS)) if round_no % 2 == 0 else reversed(range(len(PROMPTS)))):
                    yield dict(lane=name, visit=index, round=round_no, prompt=i,
                               **measure(opts, url, mid, PROMPTS[i]))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def summarize(rows, lane_names, prompt_count=len(PROMPTS)):
    bad = sum(r["thermal_delta_us"] > 0 for r in rows)
    parity = []
    for i in range(prompt_count):
        variants = {
            json.dumps([r["text"], r["reasoning"], r["finish"], r["usage"]], sort_keys=True)
            for r in rows if r["prompt"] == i
        }
        parity.append(len(variants) == 1)
    # Report no performance comparison if it would compare different work or temperatures.
    passed = not bad and all(parity)
    medians = None if not passed else {
        name: statistics.median(r["ms"] for r in rows if r["lane"] == name) for name in lane_names
    }
    return dict(thermal_throttled_requests=bad, exact_output_parity_by_prompt=parity, median_ms=medians)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", metavar=("NAME", "DOTNET", "SERVER_DLL"), nargs=3, action="append", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New results directory; never overwrites a previous run")
    parser.add_argument("--gpu", default="0", help="Physical NVIDIA ordinal or GPU UUID, not a container-remapped alias")
    parser.add_argument("--port", type=int, default=18173)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=1, help="Measured passes per visit; each lane is visited twice")
    parser.add_argument("--max-start-temp", type=int, default=70)
    parser.add_argument("--cool-timeout", type=int, default=120)
    opts = parser.parse_args()
    if (min(opts.steps, opts.rounds, opts.cool_timeout) < 1
            or not 1 <= opts.port <= 65535 or not 1 <= opts.max_start_temp <= 100):
        parser.error("steps, rounds and cool-timeout must be positive; check port and temperature limits")
    names = [lane[0] for lane in opts.lane]
    if len(set(names)) != len(names) or len(names) < 2 or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names):
        parser.error("pass at least two lanes with unique alphanumeric, dash or underscore names")
    lanes = [(n, Path(dotnet).resolve(), Path(dll).resolve()) for n, dotnet, dll in opts.lane]
    opts.model = opts.model.resolve()
    if not opts.model.is_file() or any(not dotnet.is_file() or not dll.is_file() for _, dotnet, dll in lanes):
        parser.error("pass an existing GGUF and existing dotnet and Server DLL paths for all lanes")
    opts.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (opts.out / "requests.jsonl").open("w") as evidence:
        for i, lane in enumerate(lanes + list(reversed(lanes))):
            for row in visit(opts, lane, i):
                rows.append(row)
                print(json.dumps(row), file=evidence, flush=True)
    summary = summarize(rows, names)
    payload = json.dumps(summary, indent=2) + "\n"
    (opts.out / "summary.json").write_text(payload)
    print(payload, end="")
    return 0 if summary["median_ms"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
