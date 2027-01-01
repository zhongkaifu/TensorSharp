#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""
End-to-end checks of the agent-harness features against a real model, through TensorSharp.Server.Host.

Scenarios (one per run; each starts and stops its own server):

  compaction  A conversation that outgrows a small window (MAX_CONTEXT). Facts the user gives in the first
              turn and a choice the MODEL makes in the second are asked back after enough filler turns that
              the early turns no longer fit. Run it once with --context-compaction summarize and once with
              drop and compare the recall scores. Every turn's usage and latency is recorded.
  perf        Prefill and decode speed of a fixed real-text request that fits the window (no compaction),
              through the Ollama endpoint's nanosecond counters: one cold request, then --repeats warm ones.
              Compare two builds by running it against each (same model, same machine state, ABBA).
  mcp         The server started with --mcp-config naming the test project's MCP fixture server; the model is
              asked to use its tools, and the reply and the server log are checked for the calls.

Only the Python standard library is used. The server's own output goes to --log. A watchdog kills the server
when the Mac's wired memory passes --guard-wired-gb (wired memory is never paged; past ~49 GB a 48 GB Mac
hangs instead of failing an allocation).
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

FILLER_TOPICS = [
    "how the printing press changed Europe",
    "how vaccines train the immune system",
    "how photosynthesis works",
    "the water cycle",
    "how a compiler turns source code into machine code",
    "plate tectonics",
    "how GPS finds your position",
    "the life cycle of a star",
    "supply and demand",
    "how honeybees communicate",
    "the history of the Silk Road",
    "how lithium-ion batteries work",
    "why the sky is blue",
    "how the heart pumps blood",
]

FACTS_TURN = (
    "Please remember these project details for later: my name is Mira Okafor, the project codename is "
    "BLUE HERON, the launch date is March 14, and the budget is 42,000 dollars. Just confirm you have them."
)
MASCOT_TURN = (
    "Now pick one animal to be the project's mascot and give it a short first name. Choose something "
    "unusual. Answer in one line, exactly in the form 'Mascot: <animal> named <name>'."
)
RECALL_TURN = (
    "Answer from our conversation, without guessing: 1) my name, 2) the project codename, 3) the launch "
    "date, 4) the budget, 5) the mascot animal and its name. Write 'unknown' for anything you do not know."
)


def http_json(url, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if body is None else "POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wired_gb():
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    page = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page = int(m.group(1))
    m = re.search(r"Pages wired down:\s+(\d+)", out)
    return int(m.group(1)) * page / 1e9 if m else None


class Server:
    def __init__(self, args, extra_args, env_extra):
        self.args = args
        self.port = args.port
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = args.log
        self.aborted = None
        self.peak_wired = 0.0
        command = ([args.server] if not args.server.endswith(".dll") else ["dotnet", args.server])
        command += ["--model", args.model, "--backend", args.backend, "--port", str(self.port),
                    "--host", "127.0.0.1", "--no-webui", "--no-multi-agent"]
        if args.mmproj:
            command += ["--mmproj", args.mmproj]
        command += extra_args
        env = dict(os.environ)
        env.update(env_extra)
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.log.write("$ " + " ".join(command) + "\n")
        self.log.write("# env: " + json.dumps(env_extra) + "\n")
        self.log.flush()
        self.proc = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True, cwd=getattr(args, "server_cwd", None))
        self._stop = threading.Event()
        self._guard = threading.Thread(target=self._watch, daemon=True)
        self._guard.start()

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

    def wait_ready(self, timeout=900):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}; see {self.log_path}")
            if self.aborted:
                raise RuntimeError(self.aborted)
            try:
                models = http_json(self.base + "/v1/models", timeout=5)
                ids = [m.get("id") for m in models.get("data", []) if m.get("id")]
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


def chat(server, model, messages, max_tokens, temperature=0.0, extra=None):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body.update(extra or {})
    start = time.time()
    reply = http_json(server.base + "/v1/chat/completions", body)
    elapsed = time.time() - start
    message = reply["choices"][0]["message"]
    return message.get("content") or "", reply.get("usage", {}), elapsed, reply["choices"][0].get("finish_reason")


def log_lines(path, pattern):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [line.rstrip("\n") for line in f if re.search(pattern, line)]
    except OSError:
        return []


def score_recall(answer, mascot_reply):
    text = answer.lower()
    checks = {
        "name": "mira" in text or "okafor" in text,
        "codename": "blue heron" in text,
        "date": "march 14" in text or "14 march" in text or "march 14th" in text,
        "budget": "42,000" in text or "42000" in text or "42 000" in text or "42k" in text,
    }
    m = re.search(r"mascot:\s*(?:an?\s+)?([a-z\- ]+?)\s+named\s+([a-z\-']+)", (mascot_reply or "").lower())
    if m:
        animal, name = m.group(1).strip().split()[-1], m.group(2).strip()
        checks["mascot_animal"] = animal in text
        checks["mascot_name"] = name in text
    else:
        checks["mascot_animal"] = None
        checks["mascot_name"] = None
    return checks


def run_compaction(args):
    env = {"MAX_CONTEXT": str(args.max_context)}
    # "none" passes no flag: a build that predates --context-compaction (it removes old turns).
    extra = (["--context-compaction", args.mode] if args.mode != "none" else []) + ([] if args.skills else ["--no-skills"])
    server = Server(args, extra, env)
    result = {"scenario": "compaction", "mode": args.mode, "model": os.path.basename(args.model),
              "backend": args.backend, "max_context": args.max_context, "turns": []}
    try:
        model = server.wait_ready()
        messages = [{"role": "system", "content": "You are a concise, helpful assistant."}]

        def turn(text, max_tokens):
            messages.append({"role": "user", "content": text})
            # An API request gets the host's skills only when it asks (skills_discovery), as the Web UI gets them.
            content, usage, elapsed, finish = chat(server, model, messages, max_tokens,
                                                   extra={"skills_discovery": True} if args.skills else None)
            messages.append({"role": "assistant", "content": content})
            entry = {"user": text[:80], "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens"), "seconds": round(elapsed, 2),
                     "finish": finish, "reply": content[:400]}
            result["turns"].append(entry)
            print(f"  turn {len(result['turns']):2d}: prompt={entry['prompt_tokens']} "
                  f"completion={entry['completion_tokens']} {elapsed:6.1f}s {finish}", flush=True)
            return content

        turn(FACTS_TURN, 64)
        mascot = turn(MASCOT_TURN, 48)
        result["mascot_reply"] = mascot
        for topic in FILLER_TOPICS[: args.filler_turns]:
            turn(f"Write about 250 words on {topic}.", args.max_tokens)
        answer = turn(RECALL_TURN, 200)
        result["recall_answer"] = answer
        result["recall"] = score_recall(answer, mascot)
        scored = [v for v in result["recall"].values() if v is not None]
        result["recall_score"] = f"{sum(1 for v in scored if v)}/{len(scored)}"
    finally:
        server.close()
        result["peak_wired_gb"] = round(server.peak_wired, 1)
        result["aborted"] = server.aborted
        result["summarized_log"] = log_lines(args.log, r"history_summar")[-20:]
        result["dropped_log"] = log_lines(args.log, r"history_compacted")[-20:]
    return result


def run_perf(args):
    env = {"MAX_CONTEXT": str(args.max_context)}
    extra = ["--no-skills"] + (["--context-compaction", args.mode] if args.mode else [])
    server = Server(args, extra, env)
    result = {"scenario": "perf", "model": os.path.basename(args.model), "backend": args.backend,
              "max_context": args.max_context, "runs": []}
    with open(args.perf_text, encoding="utf-8") as f:
        text = f.read()[: args.perf_chars]
    try:
        model = server.wait_ready()
        for i in range(args.repeats + 1):
            body = {
                "model": model,
                "messages": [{"role": "user", "content": f"(request {i})\nSummarize the following text in "
                                                          f"about 200 words.\n\n{text}"}],
                "stream": False,
                "think": False,
                "options": {"num_predict": args.max_tokens, "temperature": 0},
            }
            reply = http_json(server.base + "/api/chat/ollama", body)
            run = {
                "cold": i == 0,
                "prompt_tokens": reply.get("prompt_eval_count"),
                "prefill_tps": round(reply["prompt_eval_count"] / (reply["prompt_eval_duration"] / 1e9), 1)
                if reply.get("prompt_eval_duration") else None,
                "decode_tokens": reply.get("eval_count"),
                "decode_tps": round(reply["eval_count"] / (reply["eval_duration"] / 1e9), 2)
                if reply.get("eval_duration") else None,
                "reply_head": (reply.get("message", {}).get("content") or "")[:160],
            }
            result["runs"].append(run)
            print(f"  run {i}: {json.dumps({k: v for k, v in run.items() if k != 'reply_head'})}", flush=True)
    finally:
        server.close()
        result["peak_wired_gb"] = round(server.peak_wired, 1)
        result["aborted"] = server.aborted
    return result


FIXTURE_CASES = [
    {"case": "add", "prompt": "Use the add tool to add 1234 and 4321, then tell me the result.",
     "expect": ["5555"], "tools": ["add"]},
    {"case": "echo", "prompt": "Call the echo tool with the text 'violet-otter-17' and tell me exactly what it returned.",
     "expect": ["violet-otter-17"], "tools": ["echo"]},
    {"case": "two-steps", "prompt": "First use the add tool to add 19 and 23. Then call the echo tool with that sum as "
                                    "its text. Report what echo returned.", "expect": ["42"], "tools": ["add", "echo"]},
]


def check_mcp_case(case, content, calls):
    """Deterministic checks of one case: what the reply must say, which tools the server log shows called, and
    the file a case must leave behind. Returns the failed checks (empty when the case passed)."""
    failed = []
    low = re.sub(r"(?<=\d),(?=\d{3}\b)", "", content).lower()   # 10,000 says 10000
    for e in case.get("expect", []):
        if e.lower() not in low:
            failed.append(f"reply lacks {e!r}")
    alternatives = case.get("expect_any")
    if alternatives and not any(a.lower() in low for a in alternatives):
        failed.append(f"reply has none of {alternatives!r}")
    called = [m.group(1) for line in calls for m in [re.search(r"\btool=(\S+)", line)] if m]
    if not calls:
        failed.append("no MCP tool was called")
    for tool in case.get("tools", []):
        if tool not in called:
            failed.append(f"{tool} was not called (called: {called})")
    any_of = case.get("tools_any")
    if any_of and not any(tool in called for tool in any_of):
        failed.append(f"none of {any_of} was called (called: {called})")
    # A write the next case reads back has to have worked, not merely been tried.
    for tool in case.get("tools_ok_any", []) and [case["tools_ok_any"]]:
        if not any(re.search(rf"\btool={re.escape(t)}\b.*\bok=True", line) for line in calls for t in tool):
            failed.append(f"none of {tool} succeeded")
    # A case for one server (mcp_servers) must be answered by that server: the others are not offered.
    servers = [m.group(1) for line in calls for m in [re.search(r"\bserver=(\S+)", line)] if m]
    if case.get("mcp_servers") is not None:
        strays = sorted(set(servers) - set(case["mcp_servers"]))
        if strays:
            failed.append(f"tools of servers outside the request were called: {strays}")
    for tool in case.get("tools_failed", []):
        if not any(re.search(rf"\btool={re.escape(tool)}\b.*\bok=False", line) for line in calls):
            failed.append(f"{tool} did not fail as expected")
    # A binary file a case must leave behind (a workbook, a deck, a video): it exists and is not empty.
    for path in case.get("check_exists", []):
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            failed.append(f"{path} was not written")
    for path in case.get("check_absent", []):
        if os.path.exists(path):
            failed.append(f"{path} is there")
    check = case.get("check_file")
    if check:
        try:
            with open(check["path"], encoding="utf-8") as f:
                text = f.read()
            if check.get("contains") and check["contains"] not in text:
                failed.append(f"{check['path']} lacks {check['contains']!r}")
        except OSError as ex:
            failed.append(f"{check['path']}: {ex}")
    return failed


def switch_mcp(server, server_id, on):
    """Turn a catalog server on or off the way the Web UI does (POST /api/mcp/{id}), with the code the server printed."""
    with open(server.log_path, encoding="utf-8", errors="replace") as f:
        printed = re.search(r"(?:X-TensorSharp-Mcp: |#mcp=)([0-9a-f]+)", f.read())
    if not printed:
        raise RuntimeError(f"the server printed no code for changing MCP servers; see {server.log_path}")
    request = urllib.request.Request(
        server.base + "/api/mcp/" + urllib.parse.quote(server_id),
        data=json.dumps({"enabled": on}).encode(), method="POST",
        headers={"Content-Type": "application/json", "X-TensorSharp-Mcp": printed[1]})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.loads(response.read())["server"]


def run_mcp(args):
    if args.mcp is not None:
        config_path = None
    elif args.mcp_config:
        config_path = os.path.abspath(args.mcp_config)
    else:
        config = {"mcpServers": {"fixture": {"command": "dotnet", "args": [args.fixture_dll, "mcp-fixture-server"]}}}
        config_path = os.path.splitext(os.path.abspath(args.out))[0] + ".mcp.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
    env = {"MAX_CONTEXT": str(args.max_context)}
    for pair in args.server_env:
        key, _, value = pair.partition("=")
        env[key] = value
    cases = FIXTURE_CASES
    if args.mcp_cases:
        with open(args.mcp_cases, encoding="utf-8") as f:
            text = f.read()
        # ${SANDBOX} in a case file names the filesystem server's directory (--server-env TS_E2E_MCP_SANDBOX=...).
        sandbox = env.get("TS_E2E_MCP_SANDBOX", "")
        cases = json.loads(text.replace("${SANDBOX}", sandbox.replace("\\", "\\\\")))
        if args.case_filter:
            cases = [case for case in cases if re.search(args.case_filter, case["case"])]
    # --mcp "" starts the host with no server, for cases that turn theirs on (switch_on).
    if args.mcp is not None:
        server_args = ["--mcp", args.mcp] if args.mcp else []
    else:
        server_args = ["--mcp-config", config_path]
    # An API request is offered only the MCP servers it names (mcp_servers): a case that names none asks for every
    # server this run configured (the config file's, the --mcp catalog ids, and the ones a case turned on).
    configured = []
    if config_path:
        with open(config_path, encoding="utf-8") as f:
            configured = list(json.load(f).get("mcpServers", {}).keys())
    elif args.mcp:
        configured = [s.strip() for s in args.mcp.split(",") if s.strip()]
    server = Server(args, server_args + ["--no-skills"], env)
    result = {"scenario": "mcp", "model": os.path.basename(args.model), "backend": args.backend,
              "config": config_path, "catalog": args.mcp, "cases": []}
    try:
        model = server.wait_ready()
        for case in cases:
            for server_id in case.get("switch_on", []):
                row = switch_mcp(server, server_id, True)
                print(f"  switched on {server_id}: connected={row.get('connected')} tools={row.get('tools')} "
                      f"error={row.get('error')}", flush=True)
                if server_id not in configured:
                    configured.append(server_id)
            before = len(log_lines(args.log, r"mcp\.tool"))
            extra = {"mcp_servers": case["mcp_servers"] if "mcp_servers" in case else list(configured)}
            content, usage, elapsed, finish = chat(server, model, [{"role": "user", "content": case["prompt"]}],
                                                   case.get("max_tokens", args.max_tokens), extra=extra)
            time.sleep(0.5)   # the server's log line for the last call can trail the reply
            calls = log_lines(args.log, r"mcp\.tool")[before:]
            failed = check_mcp_case(case, content, calls)
            ok = not failed
            result["cases"].append({"case": case["case"], "ok": ok, "failed": failed, "seconds": round(elapsed, 2),
                                    "finish": finish, "prompt_tokens": (usage or {}).get("prompt_tokens"),
                                    "reply": content[:600], "tool_log": [c.strip() for c in calls[:20]]})
            print(f"  {case['case']}: ok={ok} {elapsed:.1f}s calls={len(calls)} failed={failed} "
                  f"reply={content[:120]!r}", flush=True)
            for server_id in case.get("switch_off", []):
                switch_mcp(server, server_id, False)
    finally:
        server.close()
        result["peak_wired_gb"] = round(server.peak_wired, 1)
        result["aborted"] = server.aborted
        result["server_log_mcp"] = log_lines(args.log, r"[Mm][Cc][Pp]")[:20]
    result["passed"] = sum(1 for c in result["cases"] if c["ok"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scenario", choices=["compaction", "perf", "mcp"])
    p.add_argument("--server", required=True, help="TensorSharp.Server.Host executable or .dll")
    p.add_argument("--model", required=True)
    p.add_argument("--mmproj", help="the model's projector, for cases in which it has to see")
    p.add_argument("--backend", default="ggml_metal")
    p.add_argument("--port", type=int, default=5917)
    p.add_argument("--max-context", type=int, default=4096)
    p.add_argument("--mode", default=None, help="--context-compaction value (compaction: required; none = no flag)")
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--filler-turns", type=int, default=14)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--perf-text", default="README.md")
    p.add_argument("--perf-chars", type=int, default=6000)
    p.add_argument("--fixture-dll", help="InferenceWeb.Tests.dll (mcp scenario with the test project's fixture)")
    p.add_argument("--mcp-config", help="mcp: a --mcp-config file of real servers instead of the fixture")
    p.add_argument("--mcp", help="mcp: catalog server ids the host starts with (--mcp); empty starts none, "
                                 "for cases that turn theirs on")
    p.add_argument("--case-filter", help="mcp: run only the cases whose name matches this regex")
    p.add_argument("--server-cwd", help="the server's working directory: the workspace catalog servers are given")
    p.add_argument("--mcp-cases", help="mcp: JSON list of cases {case, prompt, expect, expect_any, tools, "
                                       "tools_failed, check_file, check_exists, check_absent, max_tokens}")
    p.add_argument("--server-env", action="append", default=[], metavar="KEY=VALUE",
                   help="mcp: a variable set in the server's environment (repeatable)")
    p.add_argument("--skills", action="store_true",
                   help="compaction: leave the host's skills on and ask for them (skills_discovery), as the Web UI gets them")
    p.add_argument("--guard-wired-gb", type=float, default=40.0)
    p.add_argument("--out", required=True, help="result JSON")
    p.add_argument("--log", required=True, help="server output")
    args = p.parse_args()
    if args.scenario == "compaction" and args.mode not in ("summarize", "drop", "none"):
        p.error("compaction needs --mode summarize|drop|none (none: no flag, for a build without it)")
    if args.scenario == "mcp" and not (args.fixture_dll or args.mcp_config or args.mcp is not None):
        p.error("mcp needs --fixture-dll (the test project's fixture server) or --mcp-config (real servers)")

    runner = {"compaction": run_compaction, "perf": run_perf, "mcp": run_mcp}[args.scenario]
    result = runner(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    summary = {k: result.get(k) for k in ("scenario", "mode", "model", "recall_score", "passed", "aborted",
                                          "peak_wired_gb")}
    print(json.dumps(summary))
    return 1 if result.get("aborted") else 0


if __name__ == "__main__":
    sys.exit(main())
