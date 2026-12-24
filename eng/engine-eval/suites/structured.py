"""Suite `structured`: answers constrained by a JSON schema, against the same requests without the constraint.

Each case is a small extraction or generation task with a JSON schema and a known answer. It runs in two arms:

  constrained   response_format = {"type": "json_schema", "json_schema": {"name", "strict": true, "schema"}}
  free          no response_format; the same prompt (which states the schema and asks for JSON only)

Scenarios are the arms, cases the case ids; per case and arm (structured.repeats requests, a unique first line each):
  valid_json    the reply parses as JSON (free arm: after removing one surrounding code fence)
  schema_ok     the parsed value conforms to the schema (the validator below: type, properties, required,
                additionalProperties false, enum, const, items, minItems / maxItems, minimum / maximum)
  correct       the values are the expected ones (each case's own check)
  reply_tok_s   completion tokens / whole request time (the rate to compare between arms and engines: an engine may
                validate a constrained reply before sending it, which leaves no streaming window to time)
  decode_tok_s, ttft_s, completion_tokens
Scenario `summary`, cases `constrained` and `free`: the three counts over all cases, and the median decode rate; the
report gives the constrained / free speed ratio.

The schemas use only keywords that grammar-based engines support; the validator is the harness's own, so both arms and
all engines are judged by one implementation.
"""
from __future__ import annotations

import json
import re

from evalcore.util import nonce

NAME = "structured"
MAX_TOKENS = 640


# -- a small JSON Schema validator --------------------------------------------------------------------------------------
def validate(value, schema, path="$") -> list:
    """Errors of `value` against the supported subset of JSON Schema (an empty list = conforms)."""
    errors = []
    kind = schema.get("type")
    kinds = kind if isinstance(kind, list) else [kind] if kind else []
    checks = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
              "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
              "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
              "null": lambda v: v is None}
    if kinds and not any(checks[k](value) for k in kinds):
        return [f"{path}: expected {kind}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: {value!r} is not {schema['const']!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: missing required property {name!r}")
        for name, item in value.items():
            if name in properties:
                errors += validate(item, properties[name], f"{path}.{name}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property {name!r}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: {len(value)} items < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: {len(value)} items > maxItems {schema['maxItems']}")
        if isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                errors += validate(item, schema["items"], f"{path}[{index}]")
    return errors


def parse_json(text: str):
    """(value, error): the reply as JSON; one surrounding code fence is removed first."""
    body = re.sub(r"^```[A-Za-z0-9_-]*\s*\n?|\n?```$", "", (text or "").strip()).strip()
    try:
        return json.loads(body), None
    except ValueError as e:
        return None, str(e)[:120]


# -- cases --------------------------------------------------------------------------------------------------------------
def obj(properties: dict, required=None) -> dict:
    return {"type": "object", "properties": properties, "required": required or list(properties),
            "additionalProperties": False}


def arr(items: dict, **more) -> dict:
    return {"type": "array", "items": items, **more}


S, I, N, B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}


def same(a, b) -> bool:
    return str(a).strip().casefold() == str(b).strip().casefold()


CASES = [
    {"id": "order", "prompt": "Extract the order from this message.\n\nMessage: \"Hi, order K-2291 just went out: two espresso "
     "cups, one kettle and 12 paper filters. The total came to 86.40 euros.\"",
     "schema": obj({"id": S, "items": arr(obj({"name": S, "qty": I})), "total": N,
                    "currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY"]}}),
     "check": lambda v: "K-2291" in v["id"] and [i["qty"] for i in v["items"]] == [2, 1, 12]
     and abs(v["total"] - 86.4) < 1e-9 and v["currency"] == "EUR"},
    {"id": "people", "prompt": "List the people mentioned, in the order they appear.\n\nText: \"Maria Oliveira, 34, moved to "
     "Porto last spring. Her brother Tom is 7 years younger and still lives in Braga. Their neighbour Yusuf Demir "
     "turned fifty in Lisbon last week.\"",
     "schema": obj({"people": arr(obj({"name": S, "age": I, "city": S}), minItems=3, maxItems=3)}),
     "check": lambda v: [p["age"] for p in v["people"]] == [34, 27, 50]
     and [p["city"].strip().casefold() for p in v["people"]] == ["porto", "braga", "lisbon"]},
    {"id": "event", "prompt": "Turn this note into a calendar event.\n\nNote: \"Design review with ana@example.com and "
     "raj@example.com on 12 January 2027 at 2:30 pm for 45 minutes, in person in room B4.\"",
     "schema": obj({"title": S, "date": S, "start": S, "duration_minutes": I, "attendees": arr(S), "online": B}),
     "check": lambda v: v["date"] == "2027-01-12" and v["start"] in ("14:30", "14:30:00") and v["duration_minutes"] == 45
     and sorted(a.casefold() for a in v["attendees"]) == ["ana@example.com", "raj@example.com"] and v["online"] is False,
     "hint": "Use the date format YYYY-MM-DD and the 24-hour time format HH:MM."},
    {"id": "ticket", "prompt": "Classify this support ticket.\n\nTicket: \"I was charged twice for my March subscription and "
     "the second charge has still not been refunded. This is the third time I am writing. Please have a person call me.\"",
     "schema": obj({"category": {"type": "string", "enum": ["billing", "technical", "shipping", "other"]},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]}, "needs_human": B, "summary": S}),
     "check": lambda v: v["category"] == "billing" and v["needs_human"] is True and v["priority"] in ("medium", "high")
     and len(v["summary"].strip()) > 0},
    {"id": "config", "prompt": "Convert this configuration to JSON.\n\n[server]\nhost = api.internal.example\nport = 8443\n"
     "tls = yes\n\n[limits]\nmax_connections = 250\ntimeout_s = 2.5\n\n[meta]\ntags = blue, canary, eu-west",
     "schema": obj({"server": obj({"host": S, "port": I, "tls": B}), "limits": obj({"max_connections": I, "timeout_s": N}),
                    "tags": arr(S)}),
     "check": lambda v: v["server"] == {"host": "api.internal.example", "port": 8443, "tls": True}
     and v["limits"]["max_connections"] == 250 and abs(v["limits"]["timeout_s"] - 2.5) < 1e-9
     and [t.strip() for t in v["tags"]] == ["blue", "canary", "eu-west"]},
    {"id": "primes", "prompt": "Which of these numbers are prime: 4, 7, 9, 11, 15, 2, 21, 13? Keep the order in which they "
     "were given.",
     "schema": obj({"primes": arr(I), "count": I}),
     "check": lambda v: v["primes"] == [7, 11, 2, 13] and v["count"] == 4},
    {"id": "zh-invoice", "prompt": "从下面这段话中提取发票信息。\n\n“贵公司于十二月三日开具的发票（编号 FP-20261203-0457）已经收到，"
     "购买方为青石镇图书馆，内容是铜壶三只、马灯十二盏，合计金额 1860.50 元。”",
     "schema": obj({"invoice_no": S, "buyer": S, "amount": N, "items": arr(obj({"name": S, "quantity": I}))}),
     "check": lambda v: v["invoice_no"] == "FP-20261203-0457" and "青石镇图书馆" in v["buyer"]
     and abs(v["amount"] - 1860.5) < 1e-9 and [i["quantity"] for i in v["items"]] == [3, 12]
     and "铜壶" in v["items"][0]["name"] and "马灯" in v["items"][1]["name"]},
    {"id": "table", "prompt": "Convert this table to JSON rows and add the grand total of the amount column.\n\n"
     "| region | units | amount |\n|---|---|---|\n| North | 12 | 340.50 |\n| South | 7 | 199.00 |\n| East | 20 | 512.25 |\n"
     "| West | 3 | 88.75 |",
     "schema": obj({"rows": arr(obj({"region": S, "units": I, "amount": N}), minItems=4, maxItems=4), "total": N}),
     "check": lambda v: [(r["region"].strip().casefold(), r["units"]) for r in v["rows"]]
     == [("north", 12), ("south", 7), ("east", 20), ("west", 3)]
     and all(abs(r["amount"] - a) < 1e-9 for r, a in zip(v["rows"], (340.5, 199.0, 512.25, 88.75)))
     and abs(v["total"] - 1140.5) < 1e-6},
    {"id": "steps", "prompt": "A crate holds 12 bottles. A shop receives 7 crates, finds 15 bottles broken and sells the "
     "rest in packs of 3. How many packs can it sell? Show your steps briefly.",
     "schema": obj({"steps": arr(S, minItems=1, maxItems=6), "answer": I}),
     "check": lambda v: v["answer"] == 23},
    {"id": "squares", "prompt": "List every whole number from 1 to 24 with its square and whether the square is even.",
     "schema": obj({"squares": arr(obj({"n": I, "square": I, "even": B}), minItems=24, maxItems=24)}),
     "check": lambda v: [(e["n"], e["square"], e["even"]) for e in v["squares"]]
     == [(n, n * n, n % 2 == 0) for n in range(1, 25)]},
]


def prompt_for(case: dict, tag: str) -> str:
    hint = (" " + case["hint"]) if case.get("hint") else ""
    return (f"[{tag}]\n{case['prompt']}\n\nReply with JSON only, with no text before or after it, that conforms to this "
            f"JSON schema:{hint}\n{json.dumps(case['schema'], ensure_ascii=False)}")


def judge(case: dict, text: str) -> dict:
    value, error = parse_json(text)
    out = {"valid_json": error is None, "schema_ok": False, "correct": False, "why": error}
    if error is None:
        problems = validate(value, case["schema"])
        out["schema_ok"] = not problems
        try:
            out["correct"] = bool(case["check"](value))
            out["why"] = "; ".join(problems[:2]) or ("values as expected" if out["correct"] else "wrong values")
        except (KeyError, TypeError, IndexError, AttributeError, ValueError) as e:
            out["why"] = "; ".join(problems[:2]) or f"{type(e).__name__}: {e}"
    return out


def reply_rate(reply):
    """completion tokens / whole request time: comparable whether or not the engine streams a constrained reply token
    by token (one that validates first and sends the reply at once has no first-to-last-delta window)."""
    if reply.completion_tokens and reply.total_s:
        return reply.completion_tokens / reply.total_s
    return None


def run(ctx):
    rec = ctx.rec
    limit = int(ctx.p("structured.cases", 0))
    cases = CASES[:limit] if limit else CASES
    repeats = int(ctx.p("structured.repeats", 3))
    results = {"constrained": [], "free": []}
    for arm in ("constrained", "free"):
        if not ctx.want(arm):
            continue
        for case in cases:
            if rec.done(NAME, arm, case["id"]):
                continue
            if arm == "constrained" and not ctx.capable("json_schema"):
                rec.skip(NAME, arm, case["id"], "the engine spec does not declare json_schema response formats")
                continue
            response_format = {"type": "json_schema", "json_schema": {"name": case["id"].replace("-", "_"), "strict": True,
                                                                      "schema": case["schema"]}} if arm == "constrained" else None
            replies, verdicts = [], []
            for repeat in range(repeats):
                tag = nonce("structured", case["id"], repeat)   # the same prompt in both arms
                reply = ctx.client.chat([{"role": "user", "content": prompt_for(case, tag)}], max_tokens=MAX_TOKENS,
                                        response_format=response_format, cache=False)
                verdict = judge(case, reply.text) if reply.ok else {"valid_json": False, "schema_ok": False,
                                                                    "correct": False, "why": "request failed"}
                replies.append(reply)
                verdicts.append(verdict)
                rec.sample(NAME, arm, case["id"], repeat=repeat, **verdict, **reply.row())
            good = [r for r in replies if r.ok]
            failed = len(replies) - len(good)
            for key in ("valid_json", "schema_ok", "correct"):
                rec.score(NAME, arm, case["id"], key, sum(v[key] for v in verdicts), len(verdicts), failed=failed)
            rec.metric(NAME, arm, case["id"], "reply_tok_s", [reply_rate(r) for r in good if reply_rate(r)], unit="tok/s",
                       better="higher", failed=failed)
            rec.metric(NAME, arm, case["id"], "decode_tok_s", [r.decode_tok_s for r in good if r.decode_tok_s], unit="tok/s",
                       better="higher", failed=failed)
            rec.metric(NAME, arm, case["id"], "ttft_s", [r.ttft_s for r in good], unit="s", better="lower", failed=failed)
            rec.metric(NAME, arm, case["id"], "completion_tokens", [r.completion_tokens for r in good], unit="tokens")
            results[arm].append((verdicts, good))
            if failed:
                rec.fail(NAME, arm, case["id"], next(r.error for r in replies if not r.ok))
            else:
                rec.end(NAME, arm, case["id"])
    if ctx.want("summary"):
        for arm, rows in results.items():
            if not rows:
                continue
            verdicts = [v for vs, _ in rows for v in vs]
            for key in ("valid_json", "schema_ok", "correct"):
                rec.score(NAME, "summary", arm, key, sum(v[key] for v in verdicts), len(verdicts))
            rec.metric(NAME, "summary", arm, "reply_tok_s", [reply_rate(r) for _, good in rows for r in good if reply_rate(r)],
                       unit="tok/s", better="higher")
            rates = [r.decode_tok_s for _, good in rows for r in good if r.decode_tok_s]
            rec.metric(NAME, "summary", arm, "decode_tok_s", rates, unit="tok/s", better="higher")
            rec.end(NAME, "summary", arm)
