#!/usr/bin/env python3
"""Small, engine-neutral quality set for Qwen4 behind any OpenAI-compatible server.

Runs the same requests against llama-server, TensorSharp.Server.Host, vLLM or SGLang
(POST {base}/v1/chat/completions, non-streaming) and scores them locally.
Standard library only, Python 3.8+.

Suites (--suites, comma separated; default: all but sanity):
  sanity     greedy "What is 1+1?" and a fixed ~200-token continuation; outputs saved
  gsm8k      first N GSM8K test questions (default 50), exact match on the final
             number, once per --gsm8k-reasoning level (default: off,low)
  json       10 prompts with response_format json_schema; JSON parse, schema validity
             (built-in validator) and content checks
  tools      10 prompts with 1-3 tools; checks the tool name, that the arguments parse
             as JSON and the expected argument values
  multiturn  two 3-turn conversations that recall facts from turn 1
  niah       needle in a haystack at --niah-lengths tokens (default 16000,32000) and
             three depths; the haystack is calibrated with the server's own token counts

Reasoning control (--reasoning-control):
  kwargs (default) chat_template_kwargs: off -> {"enable_thinking": false,
                   "reasoning_effort": "off"}; low/high/xhigh -> {"reasoning_effort": L}
  top              top-level "reasoning_effort" (off is sent as "none")
  both             both of the above
  none             send nothing (server default)
Every suite except "gsm8k" runs with --reasoning (default off). Thinking text is taken
from message.reasoning_content / message.reasoning, or split at the last </think> in
the content when the server has no reasoning parser.

Sampling defaults to greedy (temperature 0, top_p 1, seed 0); --sampling recommended
uses the model card's settings for the reasoning level instead.

Examples:
  quality_eval.py --base-url http://127.0.0.1:8000 --model qwen4 --out vllm_quality.json
  quality_eval.py --base-url http://127.0.0.1:8080 --model qwen4 --suites gsm8k \\
      --gsm8k-reasoning off --parallel 8 --out llama_gsm8k.json
  quality_eval.py --base-url http://127.0.0.1:30000 --model qwen4 --suites niah \\
      --niah-lengths 16000,32000 --max-context 40960
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GSM8K_CACHE = os.path.join(HERE, "data", "gsm8k_test_first50.jsonl")
GSM8K_ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k"
                  "&config=main&split=test&offset={off}&length={n}")
GSM8K_RAW_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
                 "grade_school_math/data/test.jsonl")


# ----------------------------------------------------------------------------- client

class Client:
    def __init__(self, args):
        base = args.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self.url = base + "/chat/completions"
        self.args = args

    def reasoning_fields(self, level):
        a = self.args
        out = {}
        if level is None or a.reasoning_control == "none":
            return out
        if a.reasoning_control in ("kwargs", "both"):
            if level == "off":
                out["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
            else:
                out["chat_template_kwargs"] = {"reasoning_effort": level}
        if a.reasoning_control in ("top", "both"):
            out["reasoning_effort"] = "none" if level == "off" else level
        return out

    def sampling(self, level):
        a = self.args
        if a.sampling == "greedy":
            s = {"temperature": 0.0, "top_p": 1.0}
            if a.seed is not None:
                s["seed"] = a.seed
            return s
        if level in (None, "off"):
            return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 20}

    def chat(self, messages, max_tokens, level, extra=None):
        body = {"model": self.args.model, "messages": messages, "max_tokens": max_tokens,
                "stream": False}
        body.update(self.sampling(level))
        body.update(self.reasoning_fields(level))
        if self.args.extra_body:
            body.update(json.loads(self.args.extra_body))
        if extra:
            body.update(extra)
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.args.api_key:
            headers["Authorization"] = "Bearer " + self.args.api_key
        t0 = time.perf_counter()
        resp, last_err = None, None
        for _ in range(self.args.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.args.timeout) as r:
                    resp = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}: {e.read()[:800].decode('utf-8', 'replace')}"
                if e.code < 500:
                    break
            except Exception as e:  # noqa: BLE001 - surfaced in the record
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(2)
        if resp is None:
            return {"error": last_err, "latency_s": time.perf_counter() - t0, "content": "",
                    "request": {k: v for k, v in body.items() if k != "messages"}}
        return parse_response(resp, time.perf_counter() - t0)


def parse_response(resp, latency):
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if "</think>" in content:
        head, _, content = content.rpartition("</think>")
        reasoning = (reasoning + "\n" + head.replace("<think>", "")).strip()
    return {
        "content": content.strip(),
        "reasoning": reasoning,
        "tool_calls": msg.get("tool_calls") or [],
        "finish_reason": ch.get("finish_reason"),
        "usage": resp.get("usage"),
        "latency_s": latency,
    }


def run_parallel(fn, items, parallel):
    if parallel <= 1:
        return [fn(x) for x in items]
    with cf.ThreadPoolExecutor(parallel) as ex:
        return list(ex.map(fn, items))


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- sanity

CONTINUATION_PROMPT = (
    "Continue the following passage in the same style for about 200 tokens. "
    "Output only the continuation.\n\n"
    "The lighthouse keeper climbed the spiral stairs for the last time that winter. "
    "Below him the harbor lay silent, its fishing boats tied up and dusted with frost, "
    "and the lamp above waited for its evening oil.")


def suite_sanity(cli, args):
    out = []
    r = cli.chat([{"role": "user", "content": "What is 1+1? Answer briefly."}], 64, args.reasoning)
    r["id"] = "one_plus_one"
    r["pass"] = (not r.get("error")) and bool(re.search(r"\b2\b|two", r.get("content", ""), re.I))
    out.append(r)
    r = cli.chat([{"role": "user", "content": CONTINUATION_PROMPT}], 200, args.reasoning)
    r["id"] = "continuation_200"
    r["pass"] = (not r.get("error")) and len(r.get("content", "")) > 200
    out.append(r)
    for x in out:
        log(f"  sanity {x['id']}: {'PASS' if x['pass'] else 'FAIL'} {x.get('error') or repr(x['content'][:160])}")
    return {"items": out, "passed": sum(x["pass"] for x in out), "total": len(out)}


# ----------------------------------------------------------------------------- gsm8k

def load_gsm8k(n, refresh=False):
    if os.path.exists(GSM8K_CACHE) and not refresh:
        rows = [json.loads(l) for l in open(GSM8K_CACHE, encoding="utf-8") if l.strip()]
        if len(rows) >= n:
            return rows[:n]
    rows = fetch_gsm8k(max(n, 50))
    os.makedirs(os.path.dirname(GSM8K_CACHE), exist_ok=True)
    with open(GSM8K_CACHE, "w", encoding="utf-8") as f:
        for r in rows[:50]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows[:n]


def fetch_gsm8k(n):
    """First n rows of the GSM8K test split: HF datasets-server JSON, else the GitHub JSONL."""
    try:
        rows = []
        while len(rows) < n:
            url = GSM8K_ROWS_URL.format(off=len(rows), n=min(100, n - len(rows)))
            d = json.load(urllib.request.urlopen(url, timeout=60))
            batch = [r["row"] for r in d["rows"]]
            if not batch:
                break
            rows.extend(batch)
    except Exception as e:  # noqa: BLE001
        log(f"  HF datasets-server failed ({e}); using the GitHub JSONL")
        txt = urllib.request.urlopen(GSM8K_RAW_URL, timeout=60).read().decode("utf-8")
        rows = [json.loads(l) for l in txt.splitlines() if l.strip()]
    return [{"idx": i, "question": r["question"], "answer": r["answer"]} for i, r in enumerate(rows[:n])]


NUM_RE = r"-?\d[\d,]*(?:\.\d+)?"


def norm_num(s):
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_final_number(text):
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed:
        nums = re.findall(NUM_RE, boxed[-1].replace("\\!", "").replace("{,}", ","))
        if nums:
            return nums[-1], "boxed"
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)?\s*\**\s*\$?\s*(" + NUM_RE + ")", text, re.I)
    if m:
        return m[-1], "answer"
    nums = re.findall(NUM_RE, text)
    if nums:
        return nums[-1], "last_number"
    return None, "none"


GSM8K_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def suite_gsm8k(cli, args):
    rows = load_gsm8k(args.gsm8k_n, args.refresh_gsm8k)
    res = {}
    for level in args.gsm8k_reasoning.split(","):
        level = level.strip()
        max_tok = args.gsm8k_max_tokens_off if level == "off" else args.gsm8k_max_tokens_think
        t0 = time.perf_counter()

        def one(row):
            r = cli.chat([{"role": "user", "content": row["question"] + GSM8K_SUFFIX}], max_tok, level)
            gold = norm_num(row["answer"].split("####")[-1])
            pred_s, how = extract_final_number(r.get("content", "")) if not r.get("error") else (None, "error")
            pred = norm_num(pred_s)
            r.update({"idx": row["idx"], "gold": gold, "pred": pred, "extracted_by": how,
                      "correct": pred is not None and gold is not None and abs(pred - gold) < 1e-6})
            return r

        items = run_parallel(one, rows, args.parallel)
        n_ok = sum(x["correct"] for x in items)
        toks = [((x.get("usage") or {}).get("completion_tokens") or 0) for x in items]
        res[level] = {
            "accuracy": n_ok / len(items), "correct": n_ok, "total": len(items),
            "errors": sum(1 for x in items if x.get("error")),
            "truncated": sum(1 for x in items if x.get("finish_reason") == "length"),
            "mean_completion_tokens": sum(toks) / len(toks) if toks else None,
            "wall_s": time.perf_counter() - t0, "max_tokens": max_tok, "items": items,
        }
        log(f"  gsm8k reasoning={level}: {n_ok}/{len(items)} correct, "
            f"{res[level]['truncated']} truncated, {res[level]['errors']} errors, "
            f"mean {res[level]['mean_completion_tokens']:.0f} completion tokens, {res[level]['wall_s']:.0f} s")
    return res


# ----------------------------------------------------------------------------- json schema

def validate(inst, sch, path="$"):
    """Small JSON-schema subset: type, properties, required, additionalProperties,
    items, minItems, maxItems, enum, minimum, maximum, pattern. Returns error list."""
    errs = []
    t = sch.get("type")
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}
    if t == "integer":
        ok = isinstance(inst, int) and not isinstance(inst, bool)
    elif t == "number":
        ok = isinstance(inst, (int, float)) and not isinstance(inst, bool)
    elif t in types:
        ok = isinstance(inst, types[t])
    else:
        ok = True
    if not ok:
        return [f"{path}: expected {t}, got {type(inst).__name__}"]
    if "enum" in sch and inst not in sch["enum"]:
        errs.append(f"{path}: {inst!r} not in enum")
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in sch and inst < sch["minimum"]:
            errs.append(f"{path}: {inst} < minimum")
        if "maximum" in sch and inst > sch["maximum"]:
            errs.append(f"{path}: {inst} > maximum")
    if isinstance(inst, str) and "pattern" in sch and not re.search(sch["pattern"], inst):
        errs.append(f"{path}: {inst!r} does not match {sch['pattern']}")
    if isinstance(inst, dict):
        props = sch.get("properties", {})
        for k in sch.get("required", []):
            if k not in inst:
                errs.append(f"{path}: missing {k}")
        if sch.get("additionalProperties") is False:
            for k in inst:
                if k not in props:
                    errs.append(f"{path}: unexpected {k}")
        for k, v in inst.items():
            if k in props:
                errs.extend(validate(v, props[k], f"{path}.{k}"))
    if isinstance(inst, list):
        if "minItems" in sch and len(inst) < sch["minItems"]:
            errs.append(f"{path}: fewer than {sch['minItems']} items")
        if "maxItems" in sch and len(inst) > sch["maxItems"]:
            errs.append(f"{path}: more than {sch['maxItems']} items")
        if "items" in sch:
            for i, v in enumerate(inst):
                errs.extend(validate(v, sch["items"], f"{path}[{i}]"))
    return errs


def obj(props, required=None):
    return {"type": "object", "properties": props, "required": required or list(props),
            "additionalProperties": False}


S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}


def _has(s, sub):
    return isinstance(s, str) and sub.lower() in s.lower()


JSON_CASES = [
    ("person", "Extract the person's details from this sentence: \"Dr. Maria Okafor, 42, is a marine "
     "biologist who lives in Lisbon.\"",
     obj({"name": S, "age": I, "occupation": S, "city": S}),
     lambda o: o["age"] == 42 and _has(o["city"], "lisbon") and _has(o["name"], "okafor")),
    ("sentiment", "Classify the sentiment of this review: \"The battery died after two hours and "
     "support never answered my emails.\" Give a confidence between 0 and 1.",
     obj({"sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
          "confidence": {"type": "number", "minimum": 0, "maximum": 1}}),
     lambda o: o["sentiment"] == "negative"),
    ("rgb", "List the three additive primary colors of light, lowercase.",
     obj({"colors": {"type": "array", "items": S, "minItems": 3, "maxItems": 3}}),
     lambda o: {c.strip().lower() for c in o["colors"]} == {"red", "green", "blue"}),
    ("arith", "Compute 17 multiplied by 23, and 144 divided by 12.",
     obj({"product": I, "quotient": I}),
     lambda o: o["product"] == 391 and o["quotient"] == 12),
    ("event", "Extract the event: \"Design review with the logo team on 2026-03-14 at 15:30 in Room B.\" "
     "Use YYYY-MM-DD for the date and 24-hour HH:MM for the time.",
     obj({"title": S, "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
          "time": {"type": "string", "pattern": r"^\d{2}:\d{2}$"}, "location": S}),
     lambda o: o["date"] == "2026-03-14" and o["time"] == "15:30" and _has(o["location"], "b")),
    ("order", "Create an order: 2 apples at $0.50 each and 1 loaf of bread at $2.25. Include the total.",
     obj({"items": {"type": "array", "minItems": 1,
                    "items": obj({"name": S, "quantity": I, "unit_price": N})}, "total": N}),
     lambda o: abs(o["total"] - 3.25) < 0.01 and len(o["items"]) == 2),
    ("primes", "Is 97 a prime number? Is 91 a prime number?",
     obj({"is_97_prime": B, "is_91_prime": B}),
     lambda o: o["is_97_prime"] is True and o["is_91_prime"] is False),
    ("language", "Which programming language is this code written in? fn main() { println!(\"hi\"); }",
     obj({"language": {"type": "string", "enum": ["python", "rust", "go", "c", "javascript"]}}),
     lambda o: o["language"] == "rust"),
    ("translate", "Translate the greeting \"good morning\" into French and into Spanish.",
     obj({"french": S, "spanish": S}),
     lambda o: _has(o["french"], "bonjour") and _has(o["spanish"], "buenos")),
    ("capitals", "Give the capital city and the continent of Japan and of Kenya.",
     obj({"countries": {"type": "array", "minItems": 2, "maxItems": 2, "items": obj({
         "country": S, "capital": S,
         "continent": {"type": "string", "enum": ["Africa", "Asia", "Europe", "North America",
                                                  "South America", "Oceania", "Antarctica"]}})}}),
     lambda o: {c["capital"].strip().lower() for c in o["countries"]} == {"tokyo", "nairobi"}),
]


def suite_json(cli, args):
    def one(case):
        cid, prompt, schema, check = case
        rf = {"type": "json_schema", "json_schema": {"name": cid, "schema": schema, "strict": True}}
        r = cli.chat([{"role": "user", "content": prompt + " Respond in JSON."}], args.json_max_tokens,
                     args.reasoning, {"response_format": rf})
        r["id"] = cid
        parsed, errs, content_ok = None, None, False
        if not r.get("error"):
            try:
                parsed = json.loads(r["content"])
            except Exception as e:  # noqa: BLE001
                errs = [f"parse: {e}"]
        if parsed is not None:
            errs = validate(parsed, schema)
            if not errs:
                try:
                    content_ok = bool(check(parsed))
                except Exception:  # noqa: BLE001
                    content_ok = False
        r.update({"parsed_ok": parsed is not None, "schema_ok": parsed is not None and not errs,
                  "content_ok": content_ok, "schema_errors": errs})
        return r

    items = run_parallel(one, JSON_CASES, args.parallel)
    for x in items:
        log(f"  json {x['id']}: parse={x['parsed_ok']} schema={x['schema_ok']} content={x['content_ok']}"
            f"{' ' + str(x.get('error') or x.get('schema_errors')) if not x['content_ok'] else ''}")
    return {"items": items, "parsed": sum(x["parsed_ok"] for x in items),
            "schema_valid": sum(x["schema_ok"] for x in items),
            "content_ok": sum(x["content_ok"] for x in items), "total": len(items)}


# ----------------------------------------------------------------------------- tools

def tool(name, desc, props, required=None):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required or list(props)}}}


T = {
    "get_weather": tool("get_weather", "Get the current weather for a city.", {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    "get_stock_price": tool("get_stock_price", "Get the latest price of a stock.", {
        "ticker": {"type": "string", "description": "Ticker symbol, e.g. AAPL"}}),
    "send_email": tool("send_email", "Send an email.", {
        "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}),
    "search_flights": tool("search_flights", "Search flights between two airports.", {
        "origin": {"type": "string", "description": "IATA code"},
        "destination": {"type": "string", "description": "IATA code"},
        "date": {"type": "string", "description": "YYYY-MM-DD"}}),
    "convert_currency": tool("convert_currency", "Convert an amount between currencies.", {
        "amount": {"type": "number"}, "from_currency": {"type": "string", "description": "ISO code"},
        "to_currency": {"type": "string", "description": "ISO code"}}),
    "calculate": tool("calculate", "Evaluate an arithmetic expression.", {
        "expression": {"type": "string"}}),
    "create_calendar_event": tool("create_calendar_event", "Create a calendar event.", {
        "title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"},
        "time": {"type": "string", "description": "HH:MM, 24-hour"},
        "duration_minutes": {"type": "integer"}}),
    "get_time": tool("get_time", "Get the current local time in a time zone.", {
        "timezone": {"type": "string", "description": "IANA time zone, e.g. Europe/Paris"}}),
    "translate": tool("translate", "Translate text.", {
        "text": {"type": "string"}, "target_language": {"type": "string"}}),
    "set_reminder": tool("set_reminder", "Set a reminder after a number of minutes.", {
        "text": {"type": "string"}, "minutes": {"type": "integer"}}),
}


def _safe_eval(expr):
    if not re.fullmatch(r"[\d\s+\-*/().]+", expr or ""):
        return None
    try:
        return eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - digits and operators only
    except Exception:  # noqa: BLE001
        return None


def _eq(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return False


TOOL_CASES = [
    ("weather", "What's the weather like in Paris right now? Use celsius.", ["get_weather"],
     "get_weather", lambda a: _has(a.get("city"), "paris") and a.get("unit", "celsius") == "celsius"),
    ("stock", "What is NVDA trading at right now?", ["get_weather", "get_stock_price"],
     "get_stock_price", lambda a: str(a.get("ticker", "")).upper() == "NVDA"),
    ("email", "Send an email to alice@example.com with the subject 'Lunch' saying 'See you at noon.'",
     ["send_email", "set_reminder"], "send_email",
     lambda a: a.get("to") == "alice@example.com" and _has(a.get("subject"), "lunch")),
    ("flights", "Find flights from SFO to JFK on 2026-12-20.",
     ["search_flights", "get_weather", "convert_currency"], "search_flights",
     lambda a: _has(a.get("origin"), "sfo") and _has(a.get("destination"), "jfk")
     and a.get("date") == "2026-12-20"),
    ("currency", "How much is 250 US dollars in euros?", ["convert_currency", "calculate"],
     "convert_currency", lambda a: _eq(a.get("amount"), 250) and _has(a.get("from_currency"), "usd")
     and _has(a.get("to_currency"), "eur")),
    ("reminder", "Remind me in 45 minutes to take the laundry out.",
     ["set_reminder", "create_calendar_event", "send_email"], "set_reminder",
     lambda a: _eq(a.get("minutes"), 45) and _has(a.get("text"), "laundry")),
    ("calendar", "Schedule a meeting called 'Quarterly review' on 2027-01-15 at 10:00 for 90 minutes.",
     ["create_calendar_event", "set_reminder"], "create_calendar_event",
     lambda a: a.get("date") == "2027-01-15" and _has(a.get("time"), "10:00")
     and _eq(a.get("duration_minutes"), 90) and _has(a.get("title"), "quarterly")),
    ("time", "What time is it in Tokyo right now?", ["get_time", "get_weather"], "get_time",
     lambda a: _has(a.get("timezone"), "tokyo")),
    ("translate", "Translate 'Where is the train station?' into German.", ["translate", "get_time"],
     "translate", lambda a: _has(a.get("text"), "train station")
     and (_has(a.get("target_language"), "german") or str(a.get("target_language", "")).lower() == "de")),
    ("calculate", "Use the calculator to compute (17 + 25) * 3.",
     ["calculate", "convert_currency", "get_stock_price"], "calculate",
     lambda a: _eq(_safe_eval(a.get("expression")), 126)),
]


def suite_tools(cli, args):
    def one(case):
        cid, prompt, names, want, check = case
        r = cli.chat([{"role": "user", "content": prompt}], args.tools_max_tokens, args.reasoning,
                     {"tools": [T[n] for n in names], "tool_choice": "auto"})
        r["id"] = cid
        calls = r.get("tool_calls") or []
        name_ok = args_parse_ok = args_ok = False
        got_name, got_args = None, None
        if calls:
            fn = calls[0].get("function") or {}
            got_name = fn.get("name")
            name_ok = got_name == want
            raw = fn.get("arguments")
            try:
                got_args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
                args_parse_ok = isinstance(got_args, dict)
            except Exception:  # noqa: BLE001
                args_parse_ok = False
            if name_ok and args_parse_ok:
                try:
                    args_ok = bool(check(got_args))
                except Exception:  # noqa: BLE001
                    args_ok = False
        r.update({"called": bool(calls), "n_calls": len(calls), "tool_name": got_name,
                  "arguments": got_args, "name_ok": name_ok, "args_parse_ok": args_parse_ok,
                  "args_ok": args_ok})
        return r

    items = run_parallel(one, TOOL_CASES, args.parallel)
    for x in items:
        log(f"  tools {x['id']}: called={x['called']} name={x['tool_name']} name_ok={x['name_ok']} "
            f"parse={x['args_parse_ok']} args_ok={x['args_ok']}"
            f"{'' if x['args_ok'] else ' ' + str(x.get('error') or x.get('arguments') or x.get('content', '')[:200])}")
    return {"items": items, "called": sum(x["called"] for x in items),
            "name_ok": sum(x["name_ok"] for x in items),
            "args_parse_ok": sum(x["args_parse_ok"] for x in items),
            "args_ok": sum(x["args_ok"] for x in items), "total": len(items)}


# ----------------------------------------------------------------------------- multi-turn

CONVERSATIONS = [
    ("locker", [
        "Hi! For this chat please remember two facts: my dog's name is Biscuit and my locker code "
        "is 4817. Just reply 'Noted.'",
        "Unrelated question: what is the capital of Australia? Answer in one word.",
        "What is my locker code, and what is my dog's name?"],
     [None, ["canberra"], ["4817", "biscuit"]]),
    ("trip", [
        "I'm planning a trip. I fly out on the 9th of May and my hotel is called the Juniper Lodge. "
        "Acknowledge briefly.",
        "Give me one tip for packing light, in one sentence.",
        "Remind me: what day do I fly out, and what is the name of my hotel?"],
     [None, None, ["9", "may", "juniper"]]),
]


def suite_multiturn(cli, args):
    out = []
    for cid, turns, checks in CONVERSATIONS:
        msgs, rec = [], {"id": cid, "turns": [], "pass": True}
        for t, (user, chk) in enumerate(zip(turns, checks)):
            msgs.append({"role": "user", "content": user})
            r = cli.chat(msgs, args.multiturn_max_tokens, args.reasoning)
            ok = not r.get("error")
            if ok and chk:
                ok = all(c in r["content"].lower() for c in chk)
            r["check"] = chk
            r["pass"] = ok
            rec["turns"].append(r)
            if r.get("error"):
                rec["pass"] = False
                break
            if chk and not ok:
                rec["pass"] = False
            msgs.append({"role": "assistant", "content": r["content"]})
        out.append(rec)
        log(f"  multiturn {cid}: {'PASS' if rec['pass'] else 'FAIL'} "
            f"{[t.get('content', t.get('error', ''))[:120] for t in rec['turns']]}")
    return {"items": out, "passed": sum(x["pass"] for x in out), "total": len(out)}


# ----------------------------------------------------------------------------- niah

WORDS = dict(
    adj="quiet amber distant crowded narrow ancient restless pale bright hollow steady curious "
        "patient wooden silver humid frozen gentle busy modest".split(),
    noun="river market engineer orchard bridge library sailor village garden lantern merchant "
         "harbor teacher mountain workshop painter meadow factory courier valley".split(),
    verb="visited repaired described measured followed painted crossed noticed carried studied "
         "guarded opened collected watched delivered planned".split(),
    place="the old mill|the north road|the train depot|the riverbank|the town square|the hill "
          "farm|the east gate|the fish market|the bell tower|the stone quarry".split("|"),
)
NEEDLE = "The secret code for the blue vault is 7319-ALPHA."
NIAH_Q = "What is the secret code for the blue vault? Reply with the code only."


def filler_sentences(seed):
    rnd = random.Random(seed)
    while True:
        w = {k: rnd.choice(v) for k, v in WORDS.items()}
        yield (f"The {w['adj']} {w['noun']} {w['verb']} {rnd.choice(WORDS['place'])} "
               f"before the {rnd.choice(WORDS['adj'])} {rnd.choice(WORDS['noun'])} arrived.")


def make_haystack(n_chars, depth, seed=1234):
    gen = filler_sentences(seed)
    sents, total = [], 0
    while total < n_chars:
        s = next(gen)
        sents.append(s)
        total += len(s) + 1
    sents.insert(int(len(sents) * depth), NEEDLE)
    return " ".join(sents)


def niah_prompt(hay):
    return ("Below is a long document. Read it and answer the question at the end.\n\n<document>\n"
            + hay + "\n</document>\n\n" + NIAH_Q)


def suite_niah(cli, args):
    # Calibrate characters per token with the server's own prompt_tokens.
    small = cli.chat([{"role": "user", "content": niah_prompt("")}], 1, args.reasoning)
    probe = make_haystack(8000, 0.5)
    big = cli.chat([{"role": "user", "content": niah_prompt(probe)}], 1, args.reasoning)
    if small.get("error") or big.get("error"):
        return {"error": small.get("error") or big.get("error")}
    base_tok = small["usage"]["prompt_tokens"]
    tok_per_char = (big["usage"]["prompt_tokens"] - base_tok) / len(probe)
    out = []
    for L in [int(x) for x in args.niah_lengths.split(",") if x.strip()]:
        if args.max_context and L + args.niah_max_tokens > args.max_context:
            log(f"  niah {L}: skipped (max context {args.max_context})")
            out.append({"length": L, "skipped": True})
            continue
        for depth in (0.1, 0.5, 0.9):
            hay = make_haystack(int((L - base_tok) / tok_per_char), depth)
            r = cli.chat([{"role": "user", "content": niah_prompt(hay)}], args.niah_max_tokens, args.reasoning)
            r.update({"length": L, "depth": depth,
                      "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                      "pass": (not r.get("error")) and "7319-ALPHA" in r.get("content", "").upper()})
            out.append(r)
            log(f"  niah {L} depth {depth}: {'PASS' if r['pass'] else 'FAIL'} prompt_tokens="
                f"{r['prompt_tokens']} {r.get('error') or repr(r.get('content', '')[:80])} {r['latency_s']:.1f}s")
    run = [x for x in out if not x.get("skipped")]
    return {"items": out, "passed": sum(x["pass"] for x in run), "total": len(run),
            "skipped_lengths": [x["length"] for x in out if x.get("skipped")],
            "tok_per_char": tok_per_char}


# ----------------------------------------------------------------------------- main

SUITES = {"sanity": suite_sanity, "gsm8k": suite_gsm8k, "json": suite_json, "tools": suite_tools,
          "multiturn": suite_multiturn, "niah": suite_niah}


def summary_line(name, r):
    if "error" in r and len(r) == 1:
        return f"{name}: ERROR {r['error']}"
    if name == "gsm8k":
        return "gsm8k: " + ", ".join(f"{k} {v['correct']}/{v['total']}" for k, v in r.items())
    if name == "json":
        return f"json: parse {r['parsed']}/{r['total']}, schema {r['schema_valid']}/{r['total']}, content {r['content_ok']}/{r['total']}"
    if name == "tools":
        return (f"tools: called {r['called']}/{r['total']}, name {r['name_ok']}/{r['total']}, "
                f"args parse {r['args_parse_ok']}/{r['total']}, args correct {r['args_ok']}/{r['total']}")
    return f"{name}: {r.get('passed')}/{r.get('total')}" + (
        f" (skipped {r['skipped_lengths']})" if r.get("skipped_lengths") else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000 (/v1 is appended if missing)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key")
    ap.add_argument("--suites", default="gsm8k,json,tools,multiturn,niah")
    ap.add_argument("--reasoning", default="off", help="reasoning level for every suite but gsm8k")
    ap.add_argument("--reasoning-control", default="kwargs", choices=["kwargs", "top", "both", "none"])
    ap.add_argument("--sampling", default="greedy", choices=["greedy", "recommended"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra-body", help="JSON merged into every request body")
    ap.add_argument("--parallel", type=int, default=4, help="concurrent requests inside a suite")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--retries", type=int, default=1, help="retries on 5xx / connection errors")
    ap.add_argument("--gsm8k-n", type=int, default=50)
    ap.add_argument("--refresh-gsm8k", action="store_true",
                    help="re-download the GSM8K rows (HF datasets-server, GitHub JSONL fallback) "
                         "into data/gsm8k_test_first50.jsonl")
    ap.add_argument("--gsm8k-reasoning", default="off,low")
    ap.add_argument("--gsm8k-max-tokens-off", type=int, default=2048)
    ap.add_argument("--gsm8k-max-tokens-think", type=int, default=8192)
    ap.add_argument("--json-max-tokens", type=int, default=512)
    ap.add_argument("--tools-max-tokens", type=int, default=512)
    ap.add_argument("--multiturn-max-tokens", type=int, default=256)
    ap.add_argument("--niah-lengths", default="16000,32000")
    ap.add_argument("--niah-max-tokens", type=int, default=64)
    ap.add_argument("--max-context", type=int, default=0, help="skip needle lengths above this")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", help="full JSON with every request and response")
    args = ap.parse_args()

    cli = Client(args)
    results, t0 = {}, time.time()
    for name in [s.strip() for s in args.suites.split(",") if s.strip()]:
        if name not in SUITES:
            sys.exit(f"unknown suite {name}; known: {', '.join(SUITES)}")
        log(f"== {name}")
        ts = time.perf_counter()
        results[name] = SUITES[name](cli, args)
        log(f"   {summary_line(name, results[name])}  ({time.perf_counter() - ts:.0f} s)")
    print("SUMMARY " + (args.label or args.model))
    for name, r in results.items():
        print("  " + summary_line(name, r))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"label": args.label, "base_url": args.base_url, "model": args.model,
                       "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                       "args": {k: v for k, v in vars(args).items() if k != "api_key"},
                       "summary": {n: summary_line(n, r) for n, r in results.items()},
                       "results": results}, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
