#!/usr/bin/env python3
"""Speed of one OpenAI-compatible server, measured from the client with the same bytes for every engine.

usage: openai-engine-perf.py --url http://127.0.0.1:8080 --engine llamacpp --label NAME --out results.jsonl
       [--text PROSE.txt] [--prompt-chars 2000,8000,32000] [--decode-tokens 384] [--decode code,prose,zh,edit]
       [--concurrency 4] [--repeats 2] [--nonce-seed 1] [--extra-body JSON]

Three measurements, each written as one JSON line per request (kind "prefill", "decode" or "parallel"):

  prefill    a prompt cut from --text at a fixed number of characters behind a unique first line, 8 output tokens:
             prompt tokens / time to the first token
  decode     four tasks (write code, write prose, write Chinese, copy code with one edit), --decode-tokens tokens:
             (completion tokens - 1) / (last delta - first delta)
  parallel   N of those tasks at once: completion tokens of all / wall time, and every request's own rate

Requests are greedy, streamed and ask for no thinking. A unique first line (from --nonce-seed, the case and the repeat)
keeps a server from reusing an earlier prompt, and gives every engine the same text when the seed is the same. Token counts
come from the server's usage, never from the number of stream events, since one event can carry several drafted tokens.
The first event may hold more than one token under speculative decoding; the rate then overstates decode by at most that
many tokens of --decode-tokens. Server-side timings are kept beside the client's where the server sends them.
"""
import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

CODE = '''from collections import defaultdict


class Inventory:
    """Tracks stock by warehouse and reports shortages."""

    def __init__(self):
        self.stock = defaultdict(lambda: defaultdict(int))
        self.reorder_level = {}

    def add(self, warehouse, sku, quantity):
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        self.stock[warehouse][sku] += quantity

    def remove(self, warehouse, sku, quantity):
        if self.stock[warehouse][sku] < quantity:
            raise ValueError(f"only {self.stock[warehouse][sku]} of {sku} in {warehouse}")
        self.stock[warehouse][sku] -= quantity

    def set_reorder_level(self, sku, level):
        self.reorder_level[sku] = level

    def total(self, sku):
        return sum(items.get(sku, 0) for items in self.stock.values())

    def shortages(self):
        return sorted(sku for sku, level in self.reorder_level.items() if self.total(sku) < level)

    def transfer(self, source, target, sku, quantity):
        self.remove(source, sku, quantity)
        self.add(target, sku, quantity)
'''

DECODE = {
    "code": "Write a complete Python module that implements an LRU cache with a time-to-live per entry, thread safety, "
            "hit and miss statistics, and a decorator that caches function results. Include docstrings and unit tests.",
    "prose": "Write a detailed essay on how the invention of the marine chronometer changed navigation, trade and "
             "cartography in the eighteenth and nineteenth centuries.",
    "zh": "请写一篇详细的文章，介绍中国高铁的发展历程、关键技术、经济影响，以及未来十年的挑战。",
    "edit": "Return the whole file below unchanged except for one edit: `transfer` must raise ValueError when source and "
            "target are the same warehouse. Answer with one Python code block.\n\n```python\n" + CODE + "```",
}

ENGINE_BODY = {
    "tensorsharp": {"think": False, "skills": [], "skills_discovery": False, "multi_agent": False, "repeat_penalty": 1.0},
    "llamacpp": {"chat_template_kwargs": {"enable_thinking": False}, "repeat_penalty": 1.0},
    "ninfer": {"chat_template_kwargs": {"enable_thinking": False}},
    "magnitude": {"chat_template_kwargs": {"enable_thinking": False}, "repeat_penalty": 1.0},
}


def stream(url, body, timeout):
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = last = usage = timings = finish = error = None
    text, events = [], []
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                event = json.loads(data)
                usage = event.get("usage") or usage
                timings = event.get("timings") or timings
                if event.get("error"):
                    error = json.dumps(event["error"])[:500]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                    finish = choice.get("finish_reason") or finish
                    if piece:
                        last = time.perf_counter()
                        first = first or last
                        events.append(last)
                        text.append(piece)
    except urllib.error.HTTPError as e:
        error = f"HTTP {e.code}: {e.read()[:500].decode('utf-8', 'replace')}"
    except Exception as e:  # noqa: BLE001 - a broken stream is a result to record
        error = f"{type(e).__name__}: {e}"
    return start, first, last, time.perf_counter(), usage or {}, timings, finish, error, "".join(text), events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--engine", required=True, help="tensorsharp, llamacpp (and forks), ninfer, magnitude, ...")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", help="UTF-8 prose for the prefill prompts (required unless --prompt-chars is empty)")
    ap.add_argument("--prompt-chars", default="2000,8000,32000")
    ap.add_argument("--decode-tokens", type=int, default=384)
    ap.add_argument("--decode", default="code,prose,zh,edit")
    ap.add_argument("--concurrency", default="", help="comma list, e.g. 2,4")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--nonce-seed", default="1")
    ap.add_argument("--extra-body", default="{}")
    ap.add_argument("--model")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    model = args.model or json.load(urllib.request.urlopen(url + "/v1/models", timeout=60))["data"][0]["id"]
    prose = open(args.text, encoding="utf-8").read() if args.text else ""
    extra = {**ENGINE_BODY.get(args.engine, {"chat_template_kwargs": {"enable_thinking": False}}), **json.loads(args.extra_body)}
    out = open(args.out, "a", encoding="utf-8")
    lock = threading.Lock()

    def ask(kind, case, repeat, prompt, tokens, lane=0, record=True):
        nonce = hashlib.sha256(f"{args.nonce_seed}/{kind}/{case}/{repeat}/{lane}".encode()).hexdigest()[:16]
        body = {"model": model, "messages": [{"role": "user", "content": f"[{nonce}]\n{prompt}"}], "max_tokens": tokens,
                "temperature": 0, "top_p": 1, "seed": 1, "presence_penalty": 0, "frequency_penalty": 0, "stream": True,
                "stream_options": {"include_usage": True}, **extra}
        start, first, last, end, usage, timings, finish, error, text, events = stream(url, body, args.timeout)
        prompt_n, output_n = usage.get("prompt_tokens"), usage.get("completion_tokens")
        gaps = sorted(b - a for a, b in zip(events, events[1:]))
        row = {"kind": kind, "label": args.label, "engine": args.engine, "case": case, "repeat": repeat, "lane": lane,
               "prompt_tokens": prompt_n, "completion_tokens": output_n,
               "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "ttft_s": first and first - start, "total_s": end - start, "finish": finish, "error": error,
               "prefill_tok_s": prompt_n / (first - start) if prompt_n and first else None,
               "decode_tok_s": (output_n - 1) / (last - first) if output_n and output_n > 8 and last > first else None,
               "events": len(events), "gap_p50_ms": 1e3 * gaps[len(gaps) // 2] if gaps else None,
               "gap_p95_ms": 1e3 * gaps[int(len(gaps) * .95)] if gaps else None,
               "server_timings": timings, "start": start, "end": end, "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
               "text": text, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if record:
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{args.label:28} {kind:8} {case:10} r{repeat} l{lane} prompt={prompt_n} out={output_n} "
                      f"ttft={row['ttft_s'] or 0:.2f}s prefill={row['prefill_tok_s'] or 0:.1f} "
                      f"decode={row['decode_tok_s'] or 0:.2f} {finish} {error or ''}", flush=True)
        return row

    failed = 0
    if not args.no_warmup:
        for i in range(2):
            ask("warmup", str(i), 0, "Name three rivers in Europe and one fact about each.", 48, record=False)
    for repeat in range(args.repeats):
        for chars in [int(c) for c in args.prompt_chars.split(",") if c]:
            at = (repeat * 7919 * 97) % max(1, len(prose) - chars)
            row = ask("prefill", str(chars), repeat,
                      prose[at:at + chars] + "\n\nIn one sentence, what is the text above about?", 8)
            failed += bool(row["error"])
        for name in [n for n in args.decode.split(",") if n]:
            failed += bool(ask("decode", name, repeat, DECODE[name], args.decode_tokens)["error"])
        for lanes in [int(c) for c in args.concurrency.split(",") if c]:
            rows = [None] * lanes
            names = list(DECODE)

            def lane(i):
                rows[i] = ask("lane", f"{lanes}x-{names[i % len(names)]}", repeat, DECODE[names[i % len(names)]],
                              args.decode_tokens, lane=i)

            threads = [threading.Thread(target=lane, args=(i,)) for i in range(lanes)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
            tokens = sum(r["completion_tokens"] or 0 for r in rows)
            total = {"kind": "parallel", "label": args.label, "engine": args.engine, "case": f"{lanes}x", "repeat": repeat,
                     "completion_tokens": tokens, "total_s": wall, "aggregate_tok_s": tokens / wall,
                     "lane_decode_tok_s": statistics.mean([r["decode_tok_s"] or 0 for r in rows]),
                     "ttft_max_s": max(r["ttft_s"] or 0 for r in rows), "error": next((r["error"] for r in rows if r["error"]), None)}
            failed += bool(total["error"])
            out.write(json.dumps(total) + "\n")
            out.flush()
            print(f"{args.label:28} parallel {lanes}x r{repeat} aggregate={tokens / wall:.2f} tok/s "
                  f"per-lane={total['lane_decode_tok_s']:.2f}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
