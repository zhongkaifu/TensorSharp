#!/usr/bin/env python3
"""Multi-turn KV reuse and agentic tool-loop scenarios against any OpenAI-compatible server (stdlib only).

Each scenario replays a conversation turn by turn the way a stateless OpenAI client does (the whole history every
request, the assistant's previous answers sent back as plain content), and records per turn the prompt tokens and the
cached (reused) tokens the server reports in usage.prompt_tokens_details.cached_tokens (llama-server, vLLM, SGLang and
TensorSharp all fill it when they reuse a prefix).

Scenarios:
  chat_off     5-turn chat, thinking off; turn N must reuse at least turn N-1's prompt.
  chat_on      3-turn chat, reasoning low; the reasoning is not sent back (what most clients do).
  tool_loop    agent loop: user -> tool_calls -> tool results -> answer -> follow-up question -> tool_calls -> answer;
               checks the calls parse, the final answers use the tool results, and each round reuses the previous one.

  scenarios.py --base-url http://127.0.0.1:8100 --model NAME [--scenarios chat_off,chat_on,tool_loop] [--out x.json]
"""
import argparse
import json
import sys
import time
import urllib.request

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
TIME = {"type": "function", "function": {
    "name": "get_time", "description": "Current local time in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
FAKE = {"get_weather": {"Paris": "18 C, light rain", "Tokyo": "24 C, clear", "Oslo": "-3 C, snow"},
        "get_time": {"Paris": "09:15", "Tokyo": "16:15", "Oslo": "09:15"}}


def post(base, body, timeout):
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d, time.time() - t


def usage_of(d):
    u = d.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return u.get("prompt_tokens"), cached


def run_chat(args, reasoning):
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if reasoning == "off" else {"reasoning_effort": reasoning}
    turns = ["My name is Lena and I keep bees on a rooftop in Lyon. Reply with one short sentence.",
             "How many hives do you think fit on a 40 square metre roof? One sentence.",
             "What should I plant nearby for them? Two items only.",
             "Remind me: what is my name and where are my bees?",
             "Thanks. Summarise our conversation in one sentence."][: 5 if reasoning == "off" else 3]
    msgs, rows, prev_prompt = [], [], 0
    for i, t in enumerate(turns):
        msgs.append({"role": "user", "content": t})
        body = {"model": args.model, "messages": msgs, "temperature": 0, "max_tokens": 600, **extra}
        d, dt = post(args.base_url, body, args.timeout)
        m = d["choices"][0]["message"]
        prompt, cached = usage_of(d)
        rows.append({"turn": i + 1, "prompt_tokens": prompt, "cached_tokens": cached, "prev_prompt_tokens": prev_prompt,
                     "latency_s": round(dt, 3), "content": (m.get("content") or "")[:200]})
        msgs.append({"role": "assistant", "content": m.get("content") or ""})
        prev_prompt = prompt or 0
    recall = "lena" in rows[-2 if reasoning == "off" else -1]["content"].lower() if reasoning == "off" else None
    ok_reuse = all((r["cached_tokens"] or 0) >= r["prev_prompt_tokens"] * 0.9 for r in rows[1:])
    return {"rows": rows, "reuse_ok": ok_reuse, "recall_ok": recall}


def call_tools(msg):
    out = []
    for c in msg.get("tool_calls") or []:
        fn = c["function"]["name"]
        try:
            a = json.loads(c["function"]["arguments"] or "{}")
        except Exception:
            a = {}
        city = a.get("city", "")
        out.append({"role": "tool", "tool_call_id": c.get("id"), "content": FAKE.get(fn, {}).get(city, "unknown")})
    return out


def run_tool_loop(args):
    tools = [WEATHER, TIME]
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    msgs = [{"role": "system", "content": "You are a travel assistant. Use the tools for live data; never guess it."},
            {"role": "user", "content": "What is the weather in Paris and in Tokyo right now?"}]
    rows, prev_prompt, calls_total, answers = [], 0, 0, []
    for step in range(8):
        body = {"model": args.model, "messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 400, **extra}
        d, dt = post(args.base_url, body, args.timeout)
        m = d["choices"][0]["message"]
        prompt, cached = usage_of(d)
        tc = m.get("tool_calls") or []
        calls_total += len(tc)
        rows.append({"step": step + 1, "prompt_tokens": prompt, "cached_tokens": cached, "prev_prompt_tokens": prev_prompt,
                     "latency_s": round(dt, 3), "tool_calls": [(c["function"]["name"], c["function"]["arguments"]) for c in tc],
                     "content": (m.get("content") or "")[:240]})
        prev_prompt = prompt or 0
        msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": tc} if tc else {})})
        if tc:
            msgs.extend(call_tools(m))
            continue
        answers.append(m.get("content") or "")
        if len(answers) == 1:
            msgs.append({"role": "user", "content": "And what time is it in Oslo, and how cold is it there?"})
            continue
        break
    a1 = answers[0].lower() if answers else ""
    a2 = answers[1].lower() if len(answers) > 1 else ""
    used = ("18" in a1 and "24" in a1) and ("9:15" in a2 or "09:15" in a2) and ("-3" in a2 or "−3" in a2 or "minus 3" in a2)
    reuse = [((r["cached_tokens"] or 0) >= r["prev_prompt_tokens"] * 0.9) for r in rows[1:]]
    return {"rows": rows, "tool_calls": calls_total, "answers_use_results": used, "reuse_ok": all(reuse),
            "reuse_per_step": reuse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenarios", default="chat_off,chat_on,tool_loop")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out")
    args = ap.parse_args()
    res = {}
    for s in args.scenarios.split(","):
        if s == "chat_off":
            res[s] = run_chat(args, "off")
        elif s == "chat_on":
            res[s] = run_chat(args, "low")
        elif s == "tool_loop":
            res[s] = run_tool_loop(args)
        r = res[s]
        print(f"== {s}: reuse_ok={r.get('reuse_ok')} recall_ok={r.get('recall_ok')} "
              f"answers_use_results={r.get('answers_use_results')} tool_calls={r.get('tool_calls')}")
        for row in r["rows"]:
            print("   ", {k: row[k] for k in row if k != "content"}, "|", row["content"][:120].replace("\n", " "))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
