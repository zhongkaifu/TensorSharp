#!/usr/bin/env python3
"""Concurrency / latency benchmark for any OpenAI-compatible server.

Works against llama-server, TensorSharp.Server.Host, vLLM and SGLang: it only uses
POST /v1/chat/completions (or /v1/completions with --raw-completions) with
"stream": true, so TTFT is measured on the client from the first streamed token.
Standard library only (http.client), Python 3.8+.

Each of --concurrency workers sends requests back to back until --num-requests
(default: one per worker) have completed; request i uses prompt i % len(prompts).
Per request it records TTFT, completion tokens, decode tok/s after the first token,
the finish reason, the full text (content and reasoning separately) and any
server-side "timings" object (llama-server: prompt/predicted ms, draft acceptance).

Prompt file formats (--prompt-file):
  *.jsonl : one JSON object per line: {"prompt": "..."} or {"messages": [...]};
            optional per-line "max_tokens"
  other   : one prompt per non-empty line; with --whole-file the entire file is a
            single prompt (long-context TTFT runs)
  --prompt "text" may be given instead of a file (repeatable).

Token counts come from the server's usage (requested with
stream_options.include_usage); if a server sends no usage the tool counts streamed
chunks that carried text, and marks the request "tokens_from": "chunks".

Examples:
  oai_bench.py --base-url http://127.0.0.1:8080 --model qwen4 --concurrency 4 \
      --max-tokens 300 --prompt-file prompts.txt --temperature 0 --ignore-eos --out c4.json
  oai_bench.py --base-url http://127.0.0.1:8080 --model qwen4 --prompt-file long16k.txt \
      --whole-file --max-tokens 128 --extra-body '{"reasoning_effort": "off"}'
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit


def load_prompts(args):
    prompts = []
    for p in args.prompt or []:
        prompts.append({"prompt": p})
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as f:
            text = f.read()
        if args.prompt_file.endswith(".jsonl"):
            for line in text.splitlines():
                if line.strip():
                    prompts.append(json.loads(line))
        elif args.whole_file:
            prompts.append({"prompt": text})
        else:
            prompts.extend({"prompt": line} for line in text.splitlines() if line.strip())
    if not prompts:
        sys.exit("no prompts: give --prompt-file or --prompt")
    return prompts


def build_body(args, item):
    body = {
        "model": args.model,
        "stream": True,
        "max_tokens": int(item.get("max_tokens", args.max_tokens)),
        "temperature": args.temperature,
    }
    if args.include_usage:
        body["stream_options"] = {"include_usage": True}
    if args.top_p is not None:
        body["top_p"] = args.top_p
    if args.top_k is not None:
        body["top_k"] = args.top_k
    if args.seed is not None:
        body["seed"] = args.seed
    if args.ignore_eos:
        body["ignore_eos"] = True
    if args.raw_completions:
        body["prompt"] = item["prompt"] if "prompt" in item else "\n".join(m["content"] for m in item["messages"])
    else:
        msgs = item.get("messages")
        if msgs is None:
            msgs = []
            if args.system:
                msgs.append({"role": "system", "content": args.system})
            msgs.append({"role": "user", "content": item["prompt"]})
        body["messages"] = msgs
    if args.extra_body:
        body.update(json.loads(args.extra_body))
    return body


def one_request(args, item, idx):
    u = urlsplit(args.base_url.rstrip("/"))
    path_prefix = u.path.rstrip("/")
    if not path_prefix.endswith("/v1"):
        path_prefix += "/v1"
    path = path_prefix + ("/completions" if args.raw_completions else "/chat/completions")
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=args.timeout)
    body = build_body(args, item)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    rec = {"index": idx, "prompt_index": idx % args._n_prompts, "error": None}
    t0 = time.perf_counter()
    rec["t_start"] = t0
    t_first = None
    t_last = None
    content, reasoning = [], []
    chunk_tokens = 0
    usage = None
    timings = None
    finish = None
    try:
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        rec["http_status"] = resp.status
        if resp.status != 200:
            rec["error"] = f"HTTP {resp.status}: {resp.read()[:500].decode('utf-8', 'replace')}"
            return rec
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                ev = json.loads(data)
            except json.JSONDecodeError:
                continue
            if ev.get("error"):
                error = ev["error"]
                rec["error"] = str(error.get("message", error) if isinstance(error, dict) else error)[:500]
                break
            now = time.perf_counter()
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                if args.raw_completions:
                    piece_c, piece_r = ch.get("text") or "", ""
                else:
                    d = ch.get("delta") or {}
                    piece_c = d.get("content") or ""
                    piece_r = d.get("reasoning_content") or d.get("reasoning") or ""
                if piece_c or piece_r:
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunk_tokens += 1
                    if piece_c:
                        content.append(piece_c)
                    if piece_r:
                        reasoning.append(piece_r)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001 - report every failure in the record
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        conn.close()
    t_end = time.perf_counter()
    rec["t_end"] = t_end
    rec["finish_reason"] = finish
    rec["content"] = "".join(content)
    rec["reasoning"] = "".join(reasoning)
    if usage and usage.get("completion_tokens") is not None:
        rec["completion_tokens"] = int(usage["completion_tokens"])
        rec["tokens_from"] = "usage"
    else:
        rec["completion_tokens"] = chunk_tokens
        rec["tokens_from"] = "chunks"
    rec["prompt_tokens"] = (usage or {}).get("prompt_tokens")
    rec["usage"] = usage
    rec["timings"] = timings
    rec["ttft_s"] = (t_first - t0) if t_first is not None else None
    rec["e2e_s"] = t_end - t0
    n = rec["completion_tokens"]
    if t_first is not None and t_last is not None and n > 1 and t_last > t_first:
        rec["decode_tok_s"] = (n - 1) / (t_last - t_first)
    else:
        rec["decode_tok_s"] = None
    rec["t_first"] = t_first
    rec["t_last"] = t_last
    return rec


def pct(vals, q):
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def run_batch(args, prompts, n_requests, start_index=0):
    lock = threading.Lock()
    next_i = [start_index]
    end_i = start_index + n_requests
    results = []

    def worker():
        while True:
            with lock:
                if next_i[0] >= end_i:
                    return
                i = next_i[0]
                next_i[0] += 1
            r = one_request(args, prompts[i % len(prompts)], i)
            with lock:
                results.append(r)
            if not args.quiet:
                ttft = f"{r['ttft_s']:.3f}" if r.get("ttft_s") is not None else "-"
                dec = f"{r['decode_tok_s']:.1f}" if r.get("decode_tok_s") else "-"
                print(f"  req {i}: ttft {ttft} s, {r.get('completion_tokens')} tok, decode {dec} tok/s, "
                      f"finish {r.get('finish_reason')}{', ERROR ' + r['error'] if r.get('error') else ''}",
                      file=sys.stderr, flush=True)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.concurrency)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: r["index"])
    return results, wall, t0


def summarize(args, results, wall, t0):
    ok = [r for r in results if not r.get("error")]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    decs = [r["decode_tok_s"] for r in ok if r.get("decode_tok_s")]
    toks = sum(r["completion_tokens"] for r in ok)
    # Window in which every stream was decoding: from the last first-token to the first last-token.
    firsts = [r["t_first"] for r in ok if r.get("t_first")]
    lasts = [r["t_last"] for r in ok if r.get("t_last")]
    s = {
        "requests": len(results),
        "errors": len(results) - len(ok),
        "concurrency": args.concurrency,
        "wall_s": wall,
        "completion_tokens": toks,
        "aggregate_output_tok_s": toks / wall if wall > 0 else None,
        "sum_stream_decode_tok_s": sum(decs) if decs else None,
        "ttft_mean_s": statistics.mean(ttfts) if ttfts else None,
        "ttft_p50_s": pct(ttfts, 0.5),
        "ttft_p90_s": pct(ttfts, 0.9),
        "ttft_max_s": max(ttfts) if ttfts else None,
        "decode_tok_s_mean": statistics.mean(decs) if decs else None,
        "decode_tok_s_min": min(decs) if decs else None,
        "decode_tok_s_max": max(decs) if decs else None,
        "tokens_from": sorted({r["tokens_from"] for r in ok}),
        "finish_reasons": sorted({str(r.get("finish_reason")) for r in ok}),
    }
    if firsts and lasts and len(ok) > 1:
        lo, hi = max(firsts), min(lasts)
        if hi > lo:
            # Tokens emitted inside the overlap window, estimated per stream from its own decode rate.
            in_win = sum((min(r["t_last"], hi) - max(r["t_first"], lo)) * r["decode_tok_s"]
                         for r in ok if r.get("decode_tok_s"))
            s["overlap_window_s"] = hi - lo
            s["overlap_aggregate_decode_tok_s"] = in_win / (hi - lo)
    # llama-server speculative stats, when present.
    dn = sum((r.get("timings") or {}).get("draft_n", 0) or 0 for r in ok)
    da = sum((r.get("timings") or {}).get("draft_n_accepted", 0) or 0 for r in ok)
    if dn:
        s["draft_n"] = dn
        s["draft_n_accepted"] = da
        s["draft_acceptance"] = da / dn
    pts = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens") is not None]
    if pts:
        s["prompt_tokens_mean"] = statistics.mean(pts)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8080 (\"/v1\" is appended if missing)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--num-requests", type=int, default=None, help="default: one per worker")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--prompt-file")
    ap.add_argument("--prompt", action="append", help="literal prompt (repeatable)")
    ap.add_argument("--whole-file", action="store_true", help="treat the whole prompt file as one prompt")
    ap.add_argument("--system", help="optional system message")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--ignore-eos", action="store_true", help="send ignore_eos=true (llama-server, vLLM, SGLang)")
    ap.add_argument("--no-usage", dest="include_usage", action="store_false",
                    help="do not send stream_options.include_usage")
    ap.add_argument("--extra-body", help="JSON merged into every request body, e.g. "
                    "'{\"chat_template_kwargs\": {\"enable_thinking\": false}}'")
    ap.add_argument("--raw-completions", action="store_true", help="use /v1/completions with a raw prompt")
    ap.add_argument("--warmup", type=int, default=0, help="requests sent (concurrently) before measuring")
    ap.add_argument("--repeat", type=int, default=1, help="measured rounds; summary per round")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--api-key")
    ap.add_argument("--label", default="", help="free-form label stored in the output")
    ap.add_argument("--out", help="write full JSON (summary + per-request records incl. text)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    prompts = load_prompts(args)
    args._n_prompts = len(prompts)
    n_req = args.num_requests or args.concurrency

    if args.warmup:
        print(f"warmup: {args.warmup} request(s)", file=sys.stderr, flush=True)
        run_batch(args, prompts, args.warmup)

    rounds = []
    for rep in range(args.repeat):
        print(f"round {rep + 1}/{args.repeat}: {n_req} request(s), concurrency {args.concurrency}",
              file=sys.stderr, flush=True)
        results, wall, t0 = run_batch(args, prompts, n_req)
        summ = summarize(args, results, wall, t0)
        for r in results:  # make times relative to the round start
            for k in ("t_start", "t_end", "t_first", "t_last"):
                if r.get(k) is not None:
                    r[k] = r[k] - t0
        rounds.append({"summary": summ, "requests": results})
        print(json.dumps(summ, indent=None, sort_keys=False))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({
                "label": args.label,
                "base_url": args.base_url,
                "model": args.model,
                "args": {k: v for k, v in vars(args).items() if not k.startswith("_") and k != "api_key"},
                "rounds": rounds,
            }, f, indent=1, ensure_ascii=False)
    if any(r["summary"]["errors"] for r in rounds):
        sys.exit(1)


if __name__ == "__main__":
    main()
