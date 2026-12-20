#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""Speed benchmark in the shape of the PC Watch engine comparison (2026-12-14) on any OpenAI-compatible server.

Method (as the article describes it): one streamed /v1/chat/completions request per run, temperature 0, a prompt of
about 1,900 tokens whose opening differs on every run so no server can reuse a cached prefix, 512 generated tokens,
median of three runs. Prefill tok/s = prompt tokens / time to first token; decode tok/s = (generated - 1) /
(last token time - first token time).

The prompt-token figure is reported both ways: the server's own usage.prompt_tokens (what TensorSharp reports includes
anything the host adds in front of the request) and, when given, --prompt-tokens (the client prompt's own count). The
"processed" count subtracts usage.prompt_tokens_details.cached_tokens when the server reports it.

Stdlib only. Example:
  python3 eng/qwen4/article-speed-bench.py --url http://127.0.0.1:5000 --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002 \
      --runs 3 --warmup 1 --out result.json
"""
import argparse
import json
import random
import statistics
import string
import sys
import time
import urllib.request

# Plain English prose, about 95 tokens a paragraph on Qwen tokenizers; repeated to reach the target size.
PARAGRAPHS = [
    "The history of mechanical computation begins long before electricity. Astronomers in the ancient world built "
    "geared devices that predicted eclipses, and merchants across Asia and Europe kept accounts on counting boards "
    "whose beads encoded place value. These tools did not think, but they turned arithmetic into a procedure that a "
    "trained person could carry out quickly and check reliably.",
    "In the seventeenth century, calculating machines that added and multiplied with stepped drums appeared in "
    "France and Germany. They were expensive and fragile, and few were sold, yet they demonstrated that carrying a "
    "digit from one column to the next could be done by a mechanism rather than by a clerk's attention.",
    "The nineteenth century brought the idea of a programmable engine. Punched cards, borrowed from the looms that "
    "wove patterned silk, could describe a sequence of operations, and a store of numbered columns could keep "
    "intermediate results. The engine was never finished, but its notes describe loops and conditional steps.",
    "Telephone exchanges in the early twentieth century used relays to route calls, and engineers noticed that the "
    "same switching circuits could implement logical operations. A relay that closes only when two others are closed "
    "is an AND gate; a network of them can add binary numbers, compare values, and remember a bit.",
    "Vacuum tubes replaced relays because they switched thousands of times faster, but they burned out, drew large "
    "amounts of power, and filled entire rooms. Keeping a tube machine running meant finding and replacing failed "
    "tubes every day, and much of the early programming effort went into checking results twice.",
    "The transistor changed the economics completely. It was small, cool, and reliable, and once many transistors "
    "could be printed on a single chip of silicon the cost of a logic gate fell by orders of magnitude every decade. "
    "Memory followed the same curve, which made larger programs and richer data structures practical.",
    "Software grew alongside the hardware. Assemblers gave names to machine instructions, compilers translated "
    "formulas into code, and operating systems let several programs share one processor without interfering with "
    "each other. Each layer hid details of the one below and let more people write useful programs.",
    "Networks then connected the machines. Packet switching let many conversations share one line, and a small set "
    "of agreed protocols let computers built by different companies exchange messages. The result was a system that "
    "no single organization designed, yet one that grew to link billions of devices across the world.",
]

QUESTION = ("\n\nUsing the text above as background, write a detailed essay of at least 1,500 words on how each "
            "generation of computing technology made the next one possible. Use clear section headings.")


def build_prompt(target_paragraphs, nonce):
    body = []
    i = 0
    while len(body) < target_paragraphs:
        body.append(PARAGRAPHS[i % len(PARAGRAPHS)])
        i += 1
    return f"Request {nonce}.\n\n" + "\n\n".join(body) + QUESTION


def post_stream(url, payload, timeout):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    t0 = time.perf_counter()
    first = None
    last = None
    chunks = 0
    usage = None
    text = []
    reasoning = []
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
                if piece or rpiece:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    chunks += 1
                    text.append(piece)
                    reasoning.append(rpiece)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    t_end = time.perf_counter()
    return dict(ttft=(first - t0) if first else None, decode_span=(last - first) if first and last else None,
                total=t_end - t0, chunks=chunks, usage=usage, finish=finish,
                text="".join(text), reasoning="".join(reasoning))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--paragraphs", type=int, default=28, help="prose paragraphs; 28 is about 1,900 tokens on Qwen4")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--think", choices=["omit", "on", "off"], default="off",
                    help="chat_template_kwargs.enable_thinking: off (default), on, or omit the field")
    ap.add_argument("--ignore-eos", action="store_true", help="send ignore_eos (llama.cpp) so every run reaches max tokens")
    ap.add_argument("--extra", default=None, help="JSON object merged into every request")
    ap.add_argument("--prompt-tokens", type=int, default=None, help="the client prompt's own token count, for the report")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    results = []
    for i in range(args.warmup + args.runs):
        nonce = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(10)) + f"-{i}"
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": build_prompt(args.paragraphs, nonce)}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if args.think != "omit":
            payload["chat_template_kwargs"] = {"enable_thinking": args.think == "on"}
        if args.ignore_eos:
            payload["ignore_eos"] = True
        if args.extra:
            payload.update(json.loads(args.extra))
        r = post_stream(args.url, payload, args.timeout)
        u = r["usage"] or {}
        prompt = u.get("prompt_tokens")
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        completion = u.get("completion_tokens")
        processed = prompt - cached if prompt is not None else None
        row = dict(run=i, warmup=i < args.warmup, nonce=nonce, prompt_tokens=prompt, cached_tokens=cached,
                   processed_tokens=processed, completion_tokens=completion, finish=r["finish"],
                   ttft_s=r["ttft"], decode_span_s=r["decode_span"], total_s=r["total"],
                   prefill_tps_reported=(prompt / r["ttft"]) if prompt and r["ttft"] else None,
                   prefill_tps_processed=(processed / r["ttft"]) if processed and r["ttft"] else None,
                   prefill_tps_client=(args.prompt_tokens / r["ttft"]) if args.prompt_tokens and r["ttft"] else None,
                   decode_tps=((completion - 1) / r["decode_span"]) if completion and r["decode_span"] else None,
                   text_head=r["text"][:120], reasoning_chars=len(r["reasoning"]))
        results.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "text_head"}),
              flush=True)

    timed = [r for r in results if not r["warmup"]]

    def med(key):
        vals = [r[key] for r in timed if r[key] is not None]
        return dict(median=statistics.median(vals), min=min(vals), max=max(vals)) if vals else None

    summary = dict(label=args.label, url=args.url, model=args.model, runs=len(timed),
                   prompt_tokens=med("prompt_tokens"), cached_tokens=med("cached_tokens"),
                   processed_tokens=med("processed_tokens"), completion_tokens=med("completion_tokens"),
                   ttft_s=med("ttft_s"), prefill_tps_reported=med("prefill_tps_reported"),
                   prefill_tps_processed=med("prefill_tps_processed"), prefill_tps_client=med("prefill_tps_client"),
                   decode_tps=med("decode_tps"))
    print("SUMMARY " + json.dumps(summary), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(summary=summary, runs=results), f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
