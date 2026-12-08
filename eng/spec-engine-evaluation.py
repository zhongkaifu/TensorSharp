#!/usr/bin/env python3
"""Paired speculative decoding benchmark for OpenAI-compatible chat servers.

Run a separate server for each mode and use identical context, concurrency, wave,
and output limits. The speculative mode flag labels the results; server logs or
counters must verify that the requested engine configuration actually drafted.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import http.client
import json
import random
import re
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit


WORKLOAD_VERSION = 1
TASKS = ("field_lookup", "two_record_sum", "approved_revision")
SITES = ("Cedar", "Willow", "Maple", "Juniper", "Alder", "Oak", "Ash", "Elm")
COLORS = ("amber", "violet", "green", "ivory", "indigo", "silver", "orange", "blue")
ITEMS = ("gauges", "filters", "gaskets", "valves", "hoses", "cables", "fasteners", "adapters")
NOTES = (
    "The seal was intact when the afternoon team signed off.",
    "The night crew moved the surplus into the upstairs cabinet.",
    "Measurements were repeated after the floor had dried.",
    "The package remains in storage until a replacement arrives.",
    "An inspector copied the order into a separate paper ledger.",
    "The return was booked without comment on the following morning.",
    "The receiving team will count the sealed packages next month.",
    "No corrosion was visible around the handle or the hinge.",
)
ANSWER_LINE = re.compile(r"^ANSWER:\s*(\S+)\s*$")
TAGGED_ANSWER_LINE = re.compile(r"^answer\s*:\s*(\S+)\s*$", re.IGNORECASE)
CASE_FIELDS = ("id", "task", "expected", "prompt", "prompt_sha256", "evidence_row_fraction")


def prompt_case(context, concurrency, wave, slot):
    """Return the same synthetic case on every engine for the given coordinates."""
    case_id = f"v{WORKLOAD_VERSION}-{context}-c{concurrency}-w{wave}-r{slot}"
    rng = random.Random(case_id)
    nonce = rng.randrange(10**10, 10**11)
    task = TASKS[(wave + slot) % len(TASKS)]
    # Keep the workload IDs stable across tokenizers. The Qwen4 tokenizer uses
    # about 43 tokens per row, and the endpoint reports the actual prompt count.
    num_rows = 8 if context == "short" else max(8, (int(context) - 115) // 35)
    ids = rng.sample(range(100000, 999999), num_rows + 2)
    labels = [f"MV-{ids[-1]}", f"MV-{ids[-2]}"]
    quantities = [rng.randrange(13, 180), rng.randrange(13, 180)]
    codes = [f"{rng.choice(COLORS)}-{rng.randrange(10000, 99999)}" for _ in range(2)]
    depth = (0.15, 0.50, 0.85)[(slot + wave // len(TASKS)) % 3]
    first = int(num_rows * depth)
    second = int(num_rows * (0.72 if depth < 0.5 else 0.23))
    if task == "field_lookup":
        question = f"What is the tracking code on shipment {labels[0]}?"
        expected = codes[0]
        planted = {first: (labels[0], quantities[0], codes[0], "approved")}
    elif task == "two_record_sum":
        question = f"What is the sum of the item quantities on shipments {labels[0]} and {labels[1]}?"
        expected = str(sum(quantities))
        planted = {first: (labels[0], quantities[0], codes[0], "approved"),
                   second: (labels[1], quantities[1], codes[1], "approved")}
    else:
        question = f"What is the tracking code on the approved version of shipment {labels[0]}? Ignore drafts."
        expected = codes[0]
        planted = {first: (labels[0], quantities[0], codes[0], "approved"),
                   second: (labels[0], quantities[1], codes[1], "draft")}
    rows = []
    for index, ident in enumerate(ids[:-2]):
        site, item, note = rng.choice(SITES), rng.choice(ITEMS), rng.choice(NOTES)
        label, quantity, code, status = planted.get(index) or (
            f"MV-{ident}", rng.randrange(10, 350), f"{rng.choice(COLORS)}-{rng.randrange(10000, 99999)}",
            rng.choice(("draft", "approved", "archived", "received")),
        )
        rows.append(f"{label}: {site} depot, {quantity} {item}, tracking code {code}, status {status}. {note}")
    # A nonce precedes the table so cached prefixes cannot include its records.
    prompt = (
        f"{nonce} is the audit reference. Read this fictional shipment ledger and answer the question after it.\n\n"
        + "\n".join(rows)
        + f"\n\n{question}\n"
        "On the first line write ANSWER: followed by the exact code or integer. "
        "Starting on the second line, write a detailed audit note of at least 150 words. Explain which rows "
        "you used, how the answer was derived, and how another person could verify the result from the ledger."
    )
    return {
        "id": case_id, "task": task, "expected": expected, "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "evidence_row_fraction": [index / num_rows for index in planted],
    }


def score_answer(content, expected):
    lines = content.lstrip().splitlines()
    if not lines:
        return None, False, False
    first = lines[0].strip()
    match = ANSWER_LINE.fullmatch(first)
    # Keep strict format adherence separate from the answer score. Accept a
    # Markdown-formatted first line or a bare answer for the latter.
    normalized = first.replace("**", "").replace("`", "")
    actual = re.sub(r"^answer:\s*", "", normalized, flags=re.IGNORECASE).strip().rstrip(".")
    return actual, actual.casefold() == expected.casefold(), bool(match and match.group(1) == expected)


def score_tagged_answer(content, expected):
    """Score a single explicit ANSWER line anywhere in the response."""
    matches = []
    for line in content.splitlines():
        normalized = line.strip().replace("**", "").replace("`", "")
        match = TAGGED_ANSWER_LINE.fullmatch(normalized)
        if match:
            matches.append(match.group(1).rstrip("."))
    actual = matches[0] if len(matches) == 1 else None
    return actual, actual is not None and actual.casefold() == expected.casefold()


def endpoint(base_url, suffix, timeout):
    url = urlsplit(base_url.rstrip("/"))
    connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    prefix = url.path.rstrip("/")
    if not prefix.endswith("/v1"):
        prefix += "/v1"
    return connection_type(url.hostname, url.port, timeout=timeout), prefix + suffix


def model_id(args):
    if args.model:
        return args.model
    connection, path = endpoint(args.base_url, "/models", args.timeout)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"GET {path}: HTTP {response.status}: {response.read(512)!r}")
        return json.load(response)["data"][0]["id"]
    finally:
        connection.close()


def do_request(args, case, max_tokens, start_gate):
    payload = {
        "model": args.model, "stream": True, "stream_options": {"include_usage": True},
        "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "seed": 7,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": case["prompt"]}],
    }
    payload.update(args.extra_body)
    body = json.dumps(payload).encode()
    connection, path = endpoint(args.base_url, "/chat/completions", args.timeout)
    content, reasoning = [], []
    first_content = first_generated = last_generated = None
    usage = timings = finish_reason = error = None
    done = False
    start_gate.wait()
    started = time.perf_counter()
    try:
        connection.request("POST", path, body, {"Content-Type": "application/json", "Accept": "text/event-stream"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(1024).decode(errors='replace')}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            received = time.perf_counter()
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content") or ""
                thoughts = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if text:
                    first_content = received if first_content is None else first_content
                    content.append(text)
                if thoughts:
                    reasoning.append(thoughts)
                if text or thoughts:
                    first_generated = received if first_generated is None else first_generated
                    last_generated = received
                finish_reason = choice.get("finish_reason") or finish_reason
        if not (done or finish_reason):
            raise RuntimeError("stream closed without a completion marker or finish reason")
        if first_generated is None:
            raise RuntimeError("stream produced no text or reasoning")
    except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ended = time.perf_counter()
        connection.close()

    text = "".join(content)
    actual, answer_correct, strict_answer_correct = score_answer(text, case["expected"])
    tagged_actual, tagged_answer_correct = score_tagged_answer(text, case["expected"])
    completion_tokens = (usage or {}).get("completion_tokens")
    tokens_from = "usage" if completion_tokens is not None else None
    if completion_tokens is None and (timings or {}).get("predicted_n") is not None:
        completion_tokens = timings["predicted_n"]
        tokens_from = "server_timings"
    decode_s = last_generated - first_generated if first_generated is not None else None
    tpot_s = decode_s / (completion_tokens - 1) if decode_s and completion_tokens and completion_tokens > 1 else None
    return {
        **case, "content": text, "reasoning": "".join(reasoning),
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "first_content_delta": content[0] if content else None,
        "actual": actual, "answer_correct": answer_correct if error is None else None,
        "strict_answer_correct": strict_answer_correct if error is None else None,
        "tagged_actual": tagged_actual, "tagged_answer_correct": tagged_answer_correct if error is None else None,
        "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": completion_tokens,
        "tokens_from": tokens_from, "usage": usage, "timings": timings,
        "finish_reason": finish_reason, "error": error, "content_chunks": len(content),
        "reasoning_chunks": len(reasoning), "started_s": started, "ended_s": ended,
        "first_generated_s": first_generated, "last_generated_s": last_generated,
        "ttft_s": first_content - started if first_content is not None else None,
        "generation_ttft_s": first_generated - started if first_generated is not None else None,
        "tpot_s": tpot_s, "decode_tok_s": 1 / tpot_s if tpot_s else None,
        "e2e_s": ended - started,
    }


def run_wave(args, context, wave, cases):
    concurrency = len(cases)
    gate = threading.Barrier(concurrency)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(do_request, args, case, args.max_tokens, gate) for case in cases]
        requests = [future.result() for future in futures]
    wall_s = max(row["ended_s"] for row in requests) - min(row["started_s"] for row in requests)
    all_complete = all(row["error"] is None and row["completion_tokens"] is not None for row in requests)
    aggregate = sum(row["completion_tokens"] for row in requests) / wall_s if all_complete else None
    return {
        "context": context, "concurrency": concurrency, "wave": wave, "wall_s": wall_s,
        "aggregate_output_tok_s": aggregate, "requests": requests,
    }


def replay_plan(args):
    """Recover long C4 prompts and generation settings from a benchmark receipt."""
    receipt = json.loads(args.replay.read_text(encoding="utf-8"))
    original = receipt["run"]
    for key in ("engine", "platform", "spec"):
        if getattr(args, key) != original[key]:
            raise ValueError(f"Replay requires the original {key} ({original[key]})")
    if args.model and args.model != original["model"]:
        raise ValueError(f"Replay requires the original model ID ({original['model']})")
    args.model = original["model"]
    args.max_tokens = original["max_tokens"]
    args.extra_body = original["extra_body"]
    args.variant = original.get("variant")
    selected = set(args.replay_id)
    plan = []
    for wave in receipt["waves"]:
        if wave["context"] == "short" or wave["concurrency"] != 4:
            continue
        for request in wave["requests"]:
            if selected and request["id"] not in selected:
                continue
            case = {key: request[key] for key in CASE_FIELDS}
            if hashlib.sha256(case["prompt"].encode()).hexdigest() != case["prompt_sha256"]:
                raise ValueError(f"Prompt digest changed for {case['id']}")
            plan.append((wave["context"], wave["wave"], [case]))
    found = {cases[0]["id"] for _, _, cases in plan}
    if not plan or (selected - found):
        missing = ", ".join(sorted(selected - found))
        raise ValueError(f"No long C4 prompts found for selection{': ' + missing if missing else ''}")
    return plan


def save(out, result):
    temp = out.with_suffix(out.suffix + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", help="API model ID; defaults to first entry from /v1/models")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--spec", required=True, choices=("on", "off"))
    parser.add_argument("--variant", help="Engine configuration label, e.g. checkpoint format or draft algorithm")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", default="short,8192",
                        help="Comma-separated workload IDs or short; compare server-reported prompt tokens")
    parser.add_argument("--concurrency", default="1,4")
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--extra-body", type=json.loads, default={}, help="Engine-specific JSON payload overrides")
    parser.add_argument("--replay", type=Path, help="Replay the long C4 prompts from this receipt serially")
    parser.add_argument("--replay-id", action="append", default=[], help="Select a case ID from the receipt; repeatable")
    args = parser.parse_args()
    try:
        contexts = ["short" if value == "short" else int(value) for value in args.context.split(",")]
        concurrencies = [int(value) for value in args.concurrency.split(",")]
    except ValueError as exc:
        parser.error(str(exc))
    if (any(value != "short" and value < 512 for value in contexts)
            or min(args.waves, args.max_tokens, *concurrencies) < 1 or args.warmup < 0 or args.timeout <= 0):
        parser.error("Invalid context, concurrency, wave count, output limit, warmup or timeout")
    if not isinstance(args.extra_body, dict):
        parser.error("--extra-body must be a JSON object")
    forbidden = {"model", "messages", "stream", "max_tokens"} & args.extra_body.keys()
    if forbidden:
        parser.error(f"--extra-body cannot override {', '.join(sorted(forbidden))}")
    if args.replay_id and not args.replay:
        parser.error("--replay-id requires --replay")
    if args.replay:
        if args.replay.resolve() == args.output.resolve():
            parser.error("Replay output must be different from the input receipt")
        try:
            plan = replay_plan(args)
        except (OSError, KeyError, ValueError) as exc:
            parser.error(str(exc))
        contexts = list(dict.fromkeys(context for context, _, _ in plan))
        concurrencies = [1]
        args.waves = len(plan)
    else:
        args.model = model_id(args)
        plan = (
            (context, wave, [prompt_case(context, concurrency, wave, slot) for slot in range(concurrency)])
            for context in contexts
            for concurrency in concurrencies
            for wave in range(args.waves)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "schema_version": 1, "workload_version": WORKLOAD_VERSION, "run": vars(args).copy(), "waves": [],
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "warmup_errors": [],
    }
    result["run"]["output"] = str(args.output)
    result["run"]["replay"] = str(args.replay) if args.replay else None
    result["run"].update(context=contexts, concurrency=concurrencies)
    save(args.output, result)
    for wave in range(args.warmup):
        warmup = do_request(args, prompt_case("short", 1, -1 - wave, 0), min(16, args.max_tokens), threading.Barrier(1))
        if warmup["error"]:
            result["warmup_errors"].append(warmup["error"])
            save(args.output, result)
            raise SystemExit(f"Warmup failed: {warmup['error']}")
    for context, wave, cases in plan:
        record = run_wave(args, context, wave, cases)
        if args.replay:
            record["source_concurrency"] = 4
        result["waves"].append(record)
        save(args.output, result)
        print(f"{args.engine} {args.spec} ctx={context} c={record['concurrency']} wave={wave}: "
              f"{record['wall_s']:.2f}s, output/s={record['aggregate_output_tok_s']}, "
              f"prompt={[r['prompt_tokens'] for r in record['requests']]}, "
              f"correct={[r['answer_correct'] for r in record['requests']]}, "
              f"errors={[r['error'] for r in record['requests'] if r['error']]}", flush=True)
    result["finished_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(args.output, result)
    return int(any(r["error"] for row in result["waves"] for r in row["requests"]))


if __name__ == "__main__":
    raise SystemExit(main())
