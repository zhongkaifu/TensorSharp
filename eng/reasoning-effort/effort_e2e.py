#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""End-to-end check of reasoning-effort levels against a real model on TensorSharp.Server.Host.

levels  Start a server, read what GET /api/models says the model offers, then answer the GSM8K mini set
        (InferenceWeb.Tests/Fixtures/Qwen38/gsm8k-mini.json) once per level with greedy decoding, through
        /v1/chat/completions with thinking on. Per answer: correct or not, reasoning tokens and what closed the
        reasoning (from the server's chat.complete log line), tokens, seconds, decode speed.

perf    Start a server and send the same prompts with thinking on and NO level, several times, recording time to
        first token, decode speed and a hash of every answer. Run it once per arm against two builds (base and
        branch, in an ABBA order) to show that a request naming no level is unchanged in output and speed.

Everything written (JSON report, server log) goes where --out and --log say; keep those under the ignored
artifacts/ directory.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GSM8K = os.path.join(ROOT, "InferenceWeb.Tests", "Fixtures", "Qwen38", "gsm8k-mini.json")
INSTRUCTION = "Solve the problem. End your reply with a line of the form '#### <number>'."
PERF_PROMPTS = [
    "Explain in three short paragraphs why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "A train leaves at 9:40 and arrives at 13:05. How long is the trip? Answer briefly.",
]


def http_json(url, body=None, timeout=3600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wired_gb():
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page = int(m.group(1))
    m = re.search(r"Pages wired down:\s+(\d+)", out)
    return int(m.group(1)) * page / 1e9 if m else None


class Server:
    """One server process in its own process group, killed if wired memory passes the guard (macOS panics)."""

    def __init__(self, args):
        self.args = args
        self.base = f"http://127.0.0.1:{args.port}"
        self.aborted = None
        self.peak_wired = 0.0
        command = ["dotnet", args.server] if args.server.endswith(".dll") else [args.server]
        command += ["--model", args.model, "--backend", args.backend, "--port", str(args.port),
                    "--host", "127.0.0.1", "--no-webui", "--no-multi-agent", "--no-skills"]
        command += args.server_arg or []
        env = dict(os.environ)
        if args.max_context:
            env["MAX_CONTEXT"] = str(args.max_context)  # the server's context size (no flag)
        os.makedirs(os.path.dirname(os.path.abspath(args.log)), exist_ok=True)
        self.log = open(args.log, "w", encoding="utf-8")
        self.log.write("$ MAX_CONTEXT=" + env.get("MAX_CONTEXT", "") + " " + " ".join(command) + "\n")
        self.log.flush()
        self.proc = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while not self._stop.wait(2.0):
            gb = wired_gb()
            if gb is None:
                continue
            self.peak_wired = max(self.peak_wired, gb)
            if gb > self.args.guard_wired_gb:
                self.aborted = f"wired memory {gb:.1f} GB > {self.args.guard_wired_gb} GB"
                self.kill()
                return

    def wait_ready(self, timeout=1200):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}; see {self.args.log}")
            if self.aborted:
                raise RuntimeError(self.aborted)
            try:
                ids = [m.get("id") for m in http_json(self.base + "/v1/models", timeout=5).get("data", [])]
                if ids:
                    return ids[0]
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(2)
        raise RuntimeError("server not ready in time")

    def kill(self):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def close(self):
        self._stop.set()
        self.kill()
        self.log.close()


def completions(path, start):
    """chat.complete log lines written after byte offset start, as dicts of their key=value fields."""
    with open(path, encoding="utf-8", errors="replace") as f:
        f.seek(start)
        text = f.read()
    rows = []
    for line in text.splitlines():
        if "chat.complete tokens=" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=([^\s\"]+)", line.split("chat.complete", 1)[1]))
        rows.append(fields)
    return rows


def chat(server, model, prompt, level, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "think": True, "stream": False}
    if level != "none":
        body["reasoning_effort"] = level
    server.log.flush()
    offset = os.path.getsize(server.args.log)
    t0 = time.time()
    reply = http_json(server.base + "/v1/chat/completions", body)
    elapsed = time.time() - t0
    time.sleep(0.3)  # the log line is written as the request ends
    message = reply["choices"][0]["message"]
    logged = completions(server.args.log, offset)
    row = logged[-1] if logged else {}
    return {
        "content": message.get("content") or "",
        "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
        "finish": reply["choices"][0].get("finish_reason"),
        "usage": reply.get("usage", {}),
        "elapsed": round(elapsed, 3),
        "tokens": int(row.get("tokens", -1)),
        "reasoning_tokens": int(row.get("reasoningTokens", -1)) if row.get("reasoningTokens", "").lstrip("-").isdigit() else None,
        "closed_by": row.get("reasoningClosedBy"),
        "ttft_ms": float(row["ttftMs"]) if "ttftMs" in row else None,
        "tok_per_sec": float(row["tokensPerSec"]) if "tokensPerSec" in row else None,
        "prompt_tokens": int(row.get("promptTokens", -1)),
    }


def final_number(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not m:
        return None
    value = m[-1].replace(",", "").rstrip(".")
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if number == int(number) else number


def run_levels(args, server, model):
    with open(GSM8K, encoding="utf-8") as f:
        problems = json.load(f)["examples"][: args.problems]
    capability = http_json(server.base + "/api/models").get("reasoningEffort")
    print("reasoningEffort:", json.dumps(capability), flush=True)
    report = {"model": args.model, "server": args.server, "capability": capability, "levels": {}}
    for level in args.levels.split(","):
        rows = []
        for p in problems:
            r = chat(server, model, p["question"] + "\n\n" + INSTRUCTION, level, args.max_tokens)
            got = final_number(r["content"])
            r.update({"id": p["id"], "expected": p["answer"], "got": got,
                      "correct": got is not None and str(got) == str(p["answer"]),
                      "answer_sha": hashlib.sha256(r["content"].encode()).hexdigest()[:16]})
            r["content_tail"] = r.pop("content")[-200:]
            rows.append(r)
            print(f"{level:6s} {p['id']:16s} correct={r['correct']!s:5s} reasoning={r['reasoning_tokens']} "
                  f"closedBy={r['closed_by']} tokens={r['tokens']} {r['elapsed']:.1f}s {r['tok_per_sec']} tok/s",
                  flush=True)
        n = len(rows)
        summary = {
            "accuracy": sum(r["correct"] for r in rows) / n,
            "correct": sum(r["correct"] for r in rows),
            "n": n,
            "mean_reasoning_tokens": sum((r["reasoning_tokens"] or 0) for r in rows) / n,
            "max_reasoning_tokens": max((r["reasoning_tokens"] or 0) for r in rows),
            "mean_tokens": sum(r["tokens"] for r in rows) / n,
            "total_seconds": sum(r["elapsed"] for r in rows),
            "budget_closes": sum(1 for r in rows if (r["closed_by"] or "").startswith("budget")),
            "empty_answers": sum(1 for r in rows if r["got"] is None),
        }
        report["levels"][level] = {"summary": summary, "rows": rows}
        print(f"== {level}: {json.dumps(summary)}", flush=True)
    return report


def run_perf(args, server, model):
    # One warm-up so the first measured request does not pay the JIT and the first graph build.
    chat(server, model, "Say hi.", "none", 8)
    rows = []
    for repeat in range(args.repeats):
        for i, prompt in enumerate(PERF_PROMPTS):
            r = chat(server, model, prompt, "none", args.max_tokens)
            rows.append({"repeat": repeat, "prompt": i, "ttft_ms": r["ttft_ms"], "tok_per_sec": r["tok_per_sec"],
                         "tokens": r["tokens"], "reasoning_tokens": r["reasoning_tokens"],
                         "answer_sha": hashlib.sha256(r["content"].encode()).hexdigest()[:16]})
            print(json.dumps(rows[-1]), flush=True)
    return {"model": args.model, "server": args.server, "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["levels", "perf"])
    p.add_argument("--server", required=True, help="TensorSharp.Server.Host.dll (or an executable)")
    p.add_argument("--model", required=True)
    p.add_argument("--backend", default="ggml_metal")
    p.add_argument("--port", type=int, default=5941)
    p.add_argument("--max-context", type=int, default=16384)
    p.add_argument("--server-arg", action="append", help="extra server argument (repeatable)")
    p.add_argument("--levels", default="none,low,medium,high")
    p.add_argument("--problems", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--guard-wired-gb", type=float, default=40.0)
    p.add_argument("--out", required=True)
    p.add_argument("--log", required=True)
    args = p.parse_args()

    server = Server(args)
    try:
        t0 = time.time()
        model = server.wait_ready()
        load_seconds = time.time() - t0
        report = run_levels(args, server, model) if args.mode == "levels" else run_perf(args, server, model)
        report["load_seconds"] = round(load_seconds, 1)
        report["peak_wired_gb"] = round(server.peak_wired, 1)
    finally:
        server.close()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    if server.aborted:
        print("ABORTED:", server.aborted, file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
