#!/usr/bin/env python3
"""Run the Qwen4 latency, throughput and quality suites against one local server.

Supply the server command after --. Linux and macOS process groups ensure the
server and its workers are shut down when the lane exits. Run only one lane per
accelerator and disable the server's prefix cache for cold TTFT.
"""

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--harness", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--port", type=int, default=23724)
    parser.add_argument("--contexts", default="512,4k,16k")
    parser.add_argument("--concurrency", default="1,4,8,16")
    parser.add_argument("--reasoning", choices=["top", "kwargs"], default="kwargs")
    parser.add_argument("--quality", default="sanity,gsm8k,json,tools,multiturn,niah")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--parallel-quality", type=int, default=4)
    parser.add_argument("--startup-timeout", type=int, default=750)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("supply the server command after --")
    base = f"http://127.0.0.1:{args.port}"
    out = args.results / args.engine
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    status = {"engine": args.engine, "command": command, "ready": False, "cases": {}}
    print(f"Starting {args.engine}", flush=True)
    with (out / "server.log").open("w") as server_log:
        server = None
        try:
            server = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
            while server.poll() is None and time.monotonic() - start < args.startup_timeout:
                try:
                    with urlopen(f"{base}/v1/models", timeout=2) as response:
                        model = json.load(response)["data"][0]["id"]
                    status.update(ready=True, startup_s=time.monotonic() - start, model=model)
                    break
                except (OSError, ValueError, KeyError, IndexError):
                    time.sleep(2)
            if not status["ready"]:
                status["exit_code"] = server.poll()
                raise RuntimeError(f"{args.engine} did not become ready")
            print(f"{args.engine} ready in {status['startup_s']:.1f} s", flush=True)

            def run(name, script, *flags):
                path = out / f"{name}.json"
                with (out / f"{name}.log").open("w") as log:
                    result = subprocess.run([sys.executable, str(args.harness / script), "--base-url", base,
                                             "--model", model, "--out", str(path), *map(str, flags)],
                                            stdout=log, stderr=subprocess.STDOUT, timeout=1800, check=False)
                status["cases"][name] = result.returncode
                print(f"{args.engine} {name} exit {result.returncode}", flush=True)

            fields = {"reasoning_effort": "none"} if args.reasoning == "top" else {
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
            common = ("--temperature", 0, "--top-p", 1, "--seed", 0, "--extra-body", json.dumps(fields),
                      "--timeout", 120, "--quiet")
            benchmark = "oai_bench.py"
            run("warmup", benchmark, *common, "--max-tokens", 24,
                "--prompt", "Write a brief poem about the change of seasons.")
            short = (args.harness / "prompts" / "short8.txt").read_text().splitlines()
            cases = [(f"ctx{n}", 1, 3, [(args.prompts / f"ctx{n}.txt").read_text()]) for n in args.contexts.split(",") if n]
            for n in map(int, filter(None, args.concurrency.split(","))):
                cases.append((f"c{n}", n, max(4, 2 * n), short))
            for name, concurrency, count, prompts in cases:
                prompt_file = out / f"{name}.jsonl"
                prompt_file.write_text("".join(json.dumps({"prompt": f"Sample {name}-{i:03d}.\n" + prompts[i % len(prompts)]}) + "\n"
                                               for i in range(count)))
                run(name, benchmark, *common, "--num-requests", count, "--concurrency", concurrency,
                    "--max-tokens", args.tokens, "--repeat", args.repeat, "--ignore-eos", "--prompt-file", prompt_file)
            if args.quality:
                run("quality", "quality_eval.py", "--suites", args.quality, "--parallel", args.parallel_quality,
                    "--gsm8k-reasoning", "off", "--max-context", 32768, "--niah-lengths", "4096,16384",
                    "--timeout", 120, "--retries", 0, "--reasoning-control", args.reasoning)
        finally:
            if server is not None and server.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    return int(any(status["cases"].values()))


if __name__ == "__main__":
    sys.exit(main())
