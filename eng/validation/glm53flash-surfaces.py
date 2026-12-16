#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""GLM-5.3 Flash through the real hosts of one tree on one placement (stage S10 of docs/design/glm53flash-unified.md): every
serving surface, with the model the glm5next descriptor built there read from the load's own line (the runtime family prints
"Model: glm5next (...)", the legacy "Model: glm5next, Layers=..." beside the hold's note), against --expect.

Sessions, each its own server process (MAX_CONTEXT = --max-context; greedy pinned on the server and in every request;
thinking off):
  plain   the prefix cache on (its default): one prompt through OpenAI Chat Completions (non-streamed and streamed), the
          Responses API, Ollama /api/generate and /api/chat/ollama, Anthropic /v1/messages and the Web UI's /api/chat, the
          replies compared with each other; with --image (and --mmproj), the image through OpenAI and Ollama; multi-turn reuse
          (eng/validation/multiturn-reuse.py on openai, ollama and webui); --concurrency requests at once against each alone
          (eng/concurrent-parity.py)
  ngram   --spec --spec-type ngram --no-prefix-cache: the plain session's prompts and a prompt that quotes its input, replies
          against the same prompts in this session's plain twin (no speculation is not run again: the plain session's replies)
  nextn   --spec (the checkpoint's NextN head, --spec-type draft-head) --no-prefix-cache: the same
  cli     TensorSharp.Cli with --input (and --image with --mmproj): its reply and the load's family line
Writes OUT/report.json and prints a summary. Nothing here names a host; the tree, model, placement and port are arguments.

  glm53flash-surfaces.py --tree TREE --model SHARD1.gguf [--mmproj MMPROJ.gguf --image IMG.png] --placement "--backend ggml_cuda
      --layer-split 4" --out DIR [--expect runtime|legacy] [--sessions plain,ngram,nextn,cli] [--port 5190] [--max-tokens 64]
      [--max-context 20480] [--concurrency 4] [--dotnet dotnet] [--env K=V ...]
"""
import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = "Explain in three sentences how a hash table finds a key."
QUOTING = ("Repeat the following list exactly, then add one more item in the same style:\n"
           "- apples are red or green\n- bananas are yellow\n- cherries are dark red\n- dates are brown and sweet\n")
SAMPLING = {"temperature": 0, "top_k": 1, "top_p": 1, "repeat_penalty": 1, "seed": 0}
EXTRA = {}   # {"ignore_eos": True} with --ignore-eos (synthetic weights end their turn after a few tokens)
SHORT_TURNS = ["Name three colors.", "Now name three animals.", "And three cities.", "Which of those did you list first?"]
BURST = ["Write a short poem about the sea.", "Explain why the sky is blue.", "List five prime numbers.",
         "Describe a binary search.", "Give two tips for clean code.", "What is a thread?", "Name the planets.",
         "Describe the water cycle."]
RUNTIME_LINE = re.compile(r"Model: glm5(?:-)?next \(")
LEGACY_LINE = re.compile(r"Model: glm5(?:-)?next, Layers=")
HOLD_NOTE = "runs on its previous engine"


def http(url, body=None, timeout=1800, raw=False):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=timeout)
    return r if raw else json.load(r)


def sse(resp):
    for line in resp:
        line = line.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                yield json.loads(payload)


class Server:
    def __init__(self, args, name, extra):
        self.base = f"http://127.0.0.1:{args.port}"
        self.log_path = os.path.join(args.out, f"server-{name}.log")
        dll = os.path.join(args.tree, "TensorSharp.Server.Host", "bin", "TensorSharp.Server.Host.dll")
        if not os.path.exists(dll):
            sys.exit(f"no server build at {dll}")
        scratch = os.path.join(args.out, f"scratch-{name}")
        for d in ("prefix-cache", "studio", "home", "logs"):
            os.makedirs(os.path.join(scratch, d), exist_ok=True)
        cmd = [args.dotnet, dll, "--model", args.model, "--mmproj", args.mmproj or "none", "--host", "127.0.0.1",
               "--port", str(args.port), "--no-multi-agent", "--no-skills", "--sampling-precedence", "request",
               "--temperature", "0", "--top-k", "1", "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1", "--seed", "0"]
        cmd += args.placement.split() + extra
        env = os.environ.copy()
        env.update(args.env_extra)
        if args.max_context > 0:
            env["MAX_CONTEXT"] = str(args.max_context)
        env["TS_SCHED_MAX_RUNNING_SEQS"] = str(max(4, args.concurrency))
        env["TENSORSHARP_PREFIX_CACHE_DIR"] = os.path.join(scratch, "prefix-cache")
        env["TS_STUDIO_DIRECTORY"] = os.path.join(scratch, "studio")
        env["TENSORSHARP_LOG_DIR"] = os.path.join(scratch, "logs")
        env["HOME"] = os.path.join(scratch, "home")   # no saved MCP servers or user settings
        self.cmd, self.t0 = cmd, time.time()
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                     start_new_session=True, cwd=scratch)
        self.model = None

    def wait_ready(self, timeout=3600):
        while time.time() - self.t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode} while loading; see {self.log_path}")
            try:
                tags = http(self.base + "/api/tags", timeout=5)
                if tags.get("models"):
                    self.model = tags["models"][0].get("name") or tags["models"][0].get("model")
                    return time.time() - self.t0
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(0.5)
        raise RuntimeError("server not ready in time")

    def text(self):
        if not self.log.closed:
            self.log.flush()
        with open(self.log_path, encoding="utf-8", errors="replace") as f:
            return f.read()

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


def family(text):
    runtime, legacy = bool(RUNTIME_LINE.search(text)), bool(LEGACY_LINE.search(text))
    return {"family": "runtime" if runtime and not legacy else "legacy" if legacy and not runtime else "unknown",
            "hold_note": next((l.strip() for l in text.splitlines() if HOLD_NOTE in l), None),
            "model_line": next((l.strip() for l in text.splitlines() if RUNTIME_LINE.search(l) or LEGACY_LINE.search(l)), None)}


def image_part(path):
    mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        return mime, base64.b64encode(f.read()).decode()


def openai(srv, prompt, n, image=None, stream=False):
    content = prompt
    if image:
        mime, b64 = image_part(image)
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]
    body = {"model": srv.model, "messages": [{"role": "user", "content": content}], "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": False}, **SAMPLING, **EXTRA}
    t = time.time()
    if not stream:
        r = http(srv.base + "/v1/chat/completions", body)
        m = r["choices"][0]["message"]
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "", "usage": r.get("usage"),
                "wall_s": time.time() - t}
    body.update(stream=True, stream_options={"include_usage": True})
    parts, reasoning, usage = [], [], None
    for d in sse(http(srv.base + "/v1/chat/completions", body, raw=True)):
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            parts.append(c.get("delta", {}).get("content") or "")
            reasoning.append(c.get("delta", {}).get("reasoning_content") or "")
    return {"content": "".join(parts), "reasoning": "".join(reasoning), "usage": usage, "wall_s": time.time() - t}


def responses(srv, prompt, n):
    body = {"model": srv.model, "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            "max_output_tokens": n, "temperature": 0, "top_p": 1, "store": False, **EXTRA}
    r = http(srv.base + "/v1/responses", body)
    text = [c.get("text", "") for item in r.get("output", []) if item.get("type") == "message"
            for c in item.get("content", []) if c.get("type") == "output_text"]
    reasoning = [c.get("text", "") for item in r.get("output", []) if item.get("type") == "reasoning"
                 for c in (item.get("content") or [])]
    return {"content": "".join(text), "reasoning": "".join(reasoning), "usage": r.get("usage")}


def ollama_chat(srv, prompt, n, image=None):
    msg = {"role": "user", "content": prompt}
    if image:
        msg["images"] = [image_part(image)[1]]
    r = http(srv.base + "/api/chat/ollama", {"model": srv.model, "messages": [msg], "stream": False, "think": False,
                                             "options": {"num_predict": n, **SAMPLING, **EXTRA}, **EXTRA})
    m = r.get("message", {})
    return {"content": m.get("content", ""), "reasoning": m.get("thinking", ""), "prompt_tokens": r.get("prompt_eval_count"),
            "eval_tokens": r.get("eval_count"), "decode_tps": r["eval_count"] / (r["eval_duration"] / 1e9)
            if r.get("eval_duration") else None}


def ollama_generate(srv, prompt, n):
    r = http(srv.base + "/api/generate", {"model": srv.model, "prompt": prompt, "stream": False, "think": False,
                                          "options": {"num_predict": n, **SAMPLING, **EXTRA}, **EXTRA})
    return {"content": r.get("response", ""), "reasoning": r.get("thinking", ""), "prompt_tokens": r.get("prompt_eval_count")}


def anthropic(srv, prompt, n):
    # TensorSharp reads the sampling fields beyond the Anthropic spec too (min_p, repeat_penalty, seed, ignore_eos).
    r = http(srv.base + "/v1/messages", {"model": srv.model, "max_tokens": n, "messages": [{"role": "user", "content": prompt}],
                                         "thinking": {"type": "disabled"}, **SAMPLING, **EXTRA})
    return {"content": "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text"),
            "reasoning": "".join(b.get("thinking", "") for b in r.get("content", []) if b.get("type") == "thinking"),
            "usage": r.get("usage")}


def webui(srv, prompt, n):
    session = http(srv.base + "/api/sessions", {}).get("sessionId")
    payload = {"messages": [{"role": "user", "content": prompt}], "maxTokens": n, "think": False, "sessionId": session,
               "newChat": True, "skills": [], "skills_discovery": False, "multi_agent": False,
               "temperature": 0, "topK": 1, "topP": 1, "minP": 0, "repeatPenalty": 1, **EXTRA}
    text, thinking, done = [], [], {}
    for d in sse(http(srv.base + "/api/chat", payload, raw=True)):
        if d.get("error"):
            raise RuntimeError(d["error"])
        if d.get("thinking"):
            thinking.append(d["thinking"])
        if d.get("token"):
            text.append(d["token"])
        if d.get("replace") is not None:
            text = [d["replace"]]
        if d.get("done"):
            done = d
    return {"content": "".join(text), "reasoning": "".join(thinking), "prompt_tokens": done.get("promptTokens"),
            "eval_tokens": done.get("tokenCount")}


def short_reuse(srv, surface, n):
    """A short conversation (four turns, the client sending back every reply and its reasoning): per turn the prompt tokens
    and the tokens the server reused from the prefix cache."""
    history, rows, session = [], [], None
    if surface == "webui":
        session = http(srv.base + "/api/sessions", {}).get("sessionId")
    for k, text in enumerate(SHORT_TURNS):
        history.append({"role": "user", "content": f"(s10 {surface}) {text}" if k == 0 else text})
        if surface == "openai":
            r = http(srv.base + "/v1/chat/completions", {"model": srv.model, "messages": history, "max_tokens": n,
                     "chat_template_kwargs": {"enable_thinking": False}, **SAMPLING, **EXTRA})
            m, u = r["choices"][0]["message"], r.get("usage", {})
            reply = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                reply["reasoning_content"] = m["reasoning_content"]
            prompt, reused = u.get("prompt_tokens"), (u.get("prompt_tokens_details") or {}).get("cached_tokens")
        elif surface == "ollama":
            r = http(srv.base + "/api/chat/ollama", {"model": srv.model, "messages": history, "stream": False, "think": False,
                     "options": {"num_predict": n, **SAMPLING, **EXTRA}})
            m = r.get("message", {})
            reply = {"role": "assistant", "content": m.get("content", "")}
            if m.get("thinking"):
                reply["thinking"] = m["thinking"]
            prompt, reused = r.get("prompt_eval_count"), r.get("prompt_cache_hit_tokens")
        else:
            payload = {"messages": history, "maxTokens": n, "think": False, "sessionId": session, "newChat": k == 0,
                       "skills": [], "skills_discovery": False, "multi_agent": False,
                       "temperature": 0, "topK": 1, "topP": 1, "minP": 0, "repeatPenalty": 1, **EXTRA}
            text_parts, thinking, done = [], [], {}
            for d in sse(http(srv.base + "/api/chat", payload, raw=True)):
                if d.get("error"):
                    raise RuntimeError(d["error"])
                if d.get("thinking"):
                    thinking.append(d["thinking"])
                if d.get("token"):
                    text_parts.append(d["token"])
                if d.get("replace") is not None:
                    text_parts = [d["replace"]]
                if d.get("done"):
                    done = d
            reply = {"role": "assistant", "content": "".join(text_parts)}
            if thinking:
                reply["thinking"] = "".join(thinking)
            prompt, reused = done.get("promptTokens"), done.get("kvReusedTokens")
        history.append(reply)
        rows.append({"turn": k + 1, "prompt": prompt, "reused": reused})
    return rows


def burst(srv, n, count):
    """count requests alone, then all at once (OpenAI, greedy): how many concurrent replies equal their lone ones, and the
    aggregate rate."""
    import threading
    prompts = BURST[:count] if count <= len(BURST) else [f"{BURST[i % len(BURST)]} ({i})" for i in range(count)]
    lone = [openai(srv, p, n) for p in prompts]
    together = [None] * count
    def one(i):
        try:
            together[i] = openai(srv, prompts[i], n)
        except Exception as e:
            together[i] = {"error": str(e)}
    t = time.time()
    threads = [threading.Thread(target=one, args=(i,)) for i in range(count)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.time() - t
    toks = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in together if "error" not in r)
    same = sum(1 for a, b in zip(lone, together) if "error" not in b and (a["content"], a["reasoning"]) == (b["content"], b["reasoning"]))
    return {"n": count, "identical_to_lone": f"{same}/{count}", "aggregate_tok_s": round(toks / wall, 1) if wall > 0 else None,
            "errors": [r["error"] for r in together if "error" in r]}


def guarded(name, fn, results):
    try:
        results[name] = fn()
    except Exception as e:   # a surface that fails is recorded, the others still run
        results[name] = {"error": f"{type(e).__name__}: {e}"}
    return results[name]


def tool(args, script, extra, name):
    out = os.path.join(args.out, f"{name}.json")
    cmd = [sys.executable, os.path.join(HERE, script) if os.path.exists(os.path.join(HERE, script))
           else os.path.join(HERE, "..", script)] + extra + ["--out", out]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    with open(os.path.join(args.out, f"{name}.log"), "w") as f:
        f.write(p.stdout + "\n" + p.stderr)
    try:
        with open(out) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"error": f"exit {p.returncode}", "tail": (p.stdout + p.stderr)[-2000:]}


def reuse_rows(report):
    rows = report.get("turns") or report.get("rows") or []
    return [{k: r.get(k) for k in ("turn", "prompt", "reused", "prefill", "waste") if k in r} for r in rows]


def run_plain(args, srv, res):
    n = args.max_tokens
    s = res["surfaces"] = {}
    guarded("openai", lambda: openai(srv, PROMPT, n), s)
    guarded("openai_stream", lambda: openai(srv, PROMPT, n, stream=True), s)
    guarded("responses", lambda: responses(srv, PROMPT, n), s)
    guarded("ollama_chat", lambda: ollama_chat(srv, PROMPT, n), s)
    guarded("ollama_generate", lambda: ollama_generate(srv, PROMPT, n), s)
    guarded("anthropic", lambda: anthropic(srv, PROMPT, n), s)
    guarded("webui", lambda: webui(srv, PROMPT, n), s)
    guarded("openai_quoting", lambda: openai(srv, QUOTING, n), s)
    # The same greedy stream on every surface: equal to OpenAI's, or (a surface that stopped at an end of turn, or that does not
    # return its reasoning: the Responses API) a prefix of it, reported as such.
    def same(v, ref):
        mine = (v.get("reasoning") or "") + (v.get("content") or "")
        return "equal" if mine == ref else "prefix" if ref.startswith(mine) or mine.startswith(ref) else "DIFFERENT"
    ref = (s["openai"].get("reasoning") or "") + (s["openai"].get("content") or "")
    res["surfaces_equal_openai"] = {k: same(v, ref) if "error" not in v else None
                                    for k, v in s.items() if k not in ("openai", "openai_quoting", "ollama_generate")
                                    and not k.startswith("image")}
    if args.image:
        guarded("image_openai", lambda: openai(srv, args.image_question, n, image=args.image), s)
        guarded("image_ollama", lambda: ollama_chat(srv, args.image_question, n, image=args.image), s)
        if args.image_expect:
            res["image_expect"] = {k: bool(re.search(args.image_expect, s[k].get("content") or "", re.I)) if "error" not in s[k] else None
                                   for k in ("image_openai", "image_ollama")}
    url = srv.base
    res["short_reuse"] = {}
    for surface in ("openai", "ollama", "webui"):
        try:
            res["short_reuse"][surface] = short_reuse(srv, surface, n)
        except Exception as e:
            res["short_reuse"][surface] = {"error": f"{type(e).__name__}: {e}"}
    res["burst"] = guarded("burst", lambda: burst(srv, n, args.concurrency), {})
    if args.ignore_eos:
        return   # the long multi-turn tool's turns outgrow a synthetic fixture's context, and its requests stop at EOS
    res["reuse"] = {}
    for surface in ("openai", "ollama", "webui"):
        extra = ["--url", url, "--surface", surface, "--think", "off", "--turns", str(args.turns), "--max-tokens", str(n),
                 "--model", srv.model, "--nonce", "s10"]
        if surface == "webui":
            extra.append("--plain")
        rep = tool(args, "multiturn-reuse.py", extra, f"reuse-{surface}")
        res["reuse"][surface] = {"rows": reuse_rows(rep), "error": rep.get("error")}
    res["concurrency"] = tool(args, "concurrent-parity.py", ["--url", url, "--n", str(args.concurrency), "--max-tokens", str(n)],
                              f"concurrency-{args.concurrency}")


def run_spec(args, srv, res, plain):
    n = args.max_tokens
    s = res["surfaces"] = {}
    guarded("openai", lambda: openai(srv, PROMPT, n), s)
    guarded("openai_quoting", lambda: openai(srv, QUOTING, n), s)
    guarded("ollama_chat", lambda: ollama_chat(srv, QUOTING, n), s)
    ps = (plain or {}).get("surfaces", {})
    res["equal_to_plain"] = {k: ((s[k].get("content"), s[k].get("reasoning")) ==
                                 (ps[k].get("content"), ps[k].get("reasoning"))) if k in ps and "error" not in s[k] else None
                             for k in ("openai", "openai_quoting")}
    stats = [re.sub(r".*stats for [^:]*: ", "", l).strip()[:120] for l in srv.text().splitlines() if "Speculative decoding stats" in l]
    res["spec_log"] = stats


def run_cli(args, res):
    cli = os.path.join(args.tree, "TensorSharp.Cli", "bin")
    dll = next((os.path.join(r, "TensorSharp.Cli.dll") for r, _, fs in os.walk(cli) if "TensorSharp.Cli.dll" in fs), None)
    if not dll:
        res["error"] = f"no CLI build under {cli}"
        return
    prompt = os.path.join(args.out, "cli-prompt.txt")
    with open(prompt, "w") as f:
        f.write(PROMPT)
    env = os.environ.copy()
    env.update(args.env_extra)
    if args.max_context > 0:
        env["MAX_CONTEXT"] = str(args.max_context)
    home = os.path.join(args.out, "scratch-cli", "home")
    os.makedirs(home, exist_ok=True)
    env["HOME"] = home
    runs = {"text": ["--input", prompt]}
    if args.image and args.mmproj:
        iprompt = os.path.join(args.out, "cli-image-prompt.txt")
        with open(iprompt, "w") as f:
            f.write(args.image_question)
        runs["image"] = ["--input", iprompt, "--image", args.image, "--mmproj", args.mmproj]
    for name, extra in runs.items():
        cmd = [args.dotnet, dll, "--model", args.model, "--max-tokens", str(args.max_tokens), "--temperature", "0", "--top-k", "1",
               "--no-skills"] + args.placement.split() + extra
        t = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=env, cwd=os.path.join(args.out, "scratch-cli"))
        text = p.stdout + "\n" + p.stderr
        with open(os.path.join(args.out, f"cli-{name}.log"), "w") as f:
            f.write(" ".join(cmd) + "\n" + text)
        res[name] = {"exit": p.returncode, "wall_s": time.time() - t, **family(text), "tail": p.stdout[-1500:]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--image-question", default="Describe this image in one sentence.")
    ap.add_argument("--image-expect", default="", help="a regex the image answer must match (a labeled image)")
    ap.add_argument("--placement", required=True, help='server/CLI placement arguments, e.g. "--backend ggml_cuda --layer-split 4"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", choices=["runtime", "legacy", "any"], default="runtime")
    ap.add_argument("--sessions", default="plain,ngram,nextn,cli")
    ap.add_argument("--port", type=int, default=5190)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-context", type=int, default=20480)
    ap.add_argument("--dotnet", default="dotnet")
    ap.add_argument("--env", action="append", default=[], help="K=V for the hosts' environment (repeatable)")
    ap.add_argument("--ignore-eos", action="store_true", help="every request generates its full length (synthetic weights)")
    ap.add_argument("--spec-pmin", default="", help="the speculative sessions' --spec-pmin (0: draft whatever the head's confidence, "
                    "so a synthetic head's verify path runs); default the product's")
    args = ap.parse_args()
    args.tree, args.out, args.model = os.path.abspath(args.tree), os.path.abspath(args.out), os.path.abspath(args.model)
    args.mmproj = os.path.abspath(args.mmproj) if args.mmproj else ""
    args.image = os.path.abspath(args.image) if args.image else ""
    args.env_extra = dict(kv.split("=", 1) for kv in args.env)
    if args.ignore_eos:
        EXTRA["ignore_eos"] = True
    os.makedirs(args.out, exist_ok=True)
    report = {"tree": args.tree, "model": args.model, "mmproj": args.mmproj, "placement": args.placement, "expect": args.expect,
              "sessions": {}}
    sessions = [s for s in args.sessions.split(",") if s]
    pmin = ["--spec-pmin", args.spec_pmin] if args.spec_pmin else []
    extras = {"plain": [], "ngram": ["--no-prefix-cache", "--spec", "--spec-type", "ngram"] + pmin,
              "nextn": ["--no-prefix-cache", "--spec", "--spec-type", "draft-head"] + pmin}
    for name in sessions:
        res = report["sessions"][name] = {}
        print(f"== {time.strftime('%H:%M:%S')} session {name}", flush=True)
        if name == "cli":
            run_cli(args, res)
            continue
        srv = Server(args, name, extras[name])
        try:
            res["ready_s"] = srv.wait_ready()
            if name == "plain":
                run_plain(args, srv, res)
            else:
                run_spec(args, srv, res, report["sessions"].get("plain"))
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
        finally:
            srv.stop()
            res.update(family(srv.text()))
    # Verdicts: the family each host built, every surface answered, the APIs agree, reuse and concurrency, speculation.
    verdict = []
    for name, res in report["sessions"].items():
        for part in ([res] if name != "cli" else [v for v in res.values() if isinstance(v, dict)]):
            fam = part.get("family")
            ok = fam == args.expect or args.expect == "any"
            verdict.append(f"{name}: family {fam} ({'OK' if ok else 'UNEXPECTED'}){'; hold: ' + part['hold_note'] if part.get('hold_note') else ''}")
        if res.get("error"):
            verdict.append(f"{name}: ERROR {res['error']}")
        for k, v in (res.get("surfaces") or {}).items():
            if "error" in v:
                verdict.append(f"{name}/{k}: ERROR {v['error']}")
        if res.get("image_expect"):
            verdict.append(f"{name}: image answer matches --image-expect: {res['image_expect']}")
        if res.get("surfaces_equal_openai"):
            verdict.append(f"{name}: replies equal OpenAI's: {res['surfaces_equal_openai']}")
        for surface, r in (res.get("reuse") or {}).items():
            verdict.append(f"{name}/reuse-{surface}: " + (f"ERROR {r['error']}" if r.get("error") else
                           " ".join(f"{x.get('reused')}/{x.get('prompt')}" for x in r["rows"])))
        for surface, rows in (res.get("short_reuse") or {}).items():
            verdict.append(f"{name}/short-reuse-{surface}: " + (f"ERROR {rows['error']}" if isinstance(rows, dict) else
                           " ".join(f"{x.get('reused')}/{x.get('prompt')}" for x in rows)))
        if "burst" in res:
            verdict.append(f"{name}/burst: {json.dumps(res['burst'])}")
        if "concurrency" in res:
            c = res["concurrency"]
            c = c.get("summary", c)
            verdict.append(f"{name}/concurrency: " + json.dumps({k: c.get(k) for k in c if k in (
                "n", "identical_to_lone", "errors", "aggregate_tok_s", "lone_tok_s", "error")}))
        if "equal_to_plain" in res:
            verdict.append(f"{name}: equal to plain greedy {res['equal_to_plain']}")
            verdict += [f"{name}:   {l}" for l in res.get("spec_log", [])]
    report["verdict"] = verdict
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("\n".join(verdict))


if __name__ == "__main__":
    main()
