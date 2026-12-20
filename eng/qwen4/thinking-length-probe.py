#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""How long a model thinks on an OpenAI-compatible server, in the shape of the PC Watch accuracy runs (2026-12-14):
thinking on, temperature 1.0, top_p 0.95, top_k 20, no output limit (the engine's default), each question several
times. Records per answer: reasoning characters, completion tokens (and reasoning tokens where the server reports them),
finish reason, wall time and the answer's head, so two engines (or two configurations of one) can be compared on the
same questions. Stdlib only.

  python3 eng/qwen4/thinking-length-probe.py --url http://127.0.0.1:5100 --model M --runs 2 --concurrency 4 --out x.json
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request

QUESTIONS = {
    "code": "Write a Python function `longest_palindromic_subsequence(s: str) -> str` that returns one longest "
            "palindromic subsequence of s (not just its length) in O(n^2) time, and explain why it is correct. "
            "Include three test cases with expected outputs.",
    "debug": "This function should return the k most frequent words in a text, ties broken alphabetically, but it "
             "gives wrong results. Find every bug and give the corrected code.\n\n```python\n"
             "def top_k_words(text, k):\n    counts = {}\n    for w in text.lower().split(' '):\n"
             "        w = w.strip('.,!?')\n        counts[w] = counts.get(w, 0) + 1\n"
             "    ranked = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)\n"
             "    return [w for w, c in ranked[:k+1]]\n```",
    "japanese": "日本の伝統的な年中行事を三つ選び、それぞれの由来、現代での過ごし方、地域による違いを、"
                "見出しを付けて合計800字程度の自然な日本語で説明してください。",
    "logic": "A, B, C, D and E each make one statement. A: 'Exactly one of us is lying.' B: 'Exactly two of us are "
             "lying.' C: 'Exactly three of us are lying.' D: 'Exactly four of us are lying.' E: 'All five of us are "
             "lying.' Liars always lie and truth-tellers always tell the truth. How many of them are lying? Then: how "
             "many positive integers below 10,000 have digits that sum to 20? Give both answers with reasoning.",
    "instruction": "Write a product description for a solar-powered bicycle light in exactly four sentences. The "
                   "second sentence must contain exactly 12 words, the word 'battery' must appear exactly twice in "
                   "the whole text, and the last sentence must end with a question mark.",
}


def ask(url, model, prompt, extra, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0, "top_p": 0.95, "top_k": 20,
        "stream": True, "stream_options": {"include_usage": True},
    }
    payload.update(extra)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    t0 = time.perf_counter()
    reasoning, content, usage, finish = [], [], None, None
    first = None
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
                r = d.get("reasoning_content") or d.get("reasoning") or ""
                c = d.get("content") or ""
                if (r or c) and first is None:
                    first = time.perf_counter()
                reasoning.append(r)
                content.append(c)
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    total = time.perf_counter() - t0
    u = usage or {}
    return dict(reasoning_chars=len("".join(reasoning)), content_chars=len("".join(content)),
                prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
                reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                finish=finish, seconds=round(total, 1), ttft=round(first - t0, 2) if first else None,
                content_head="".join(content)[:300], reasoning_tail="".join(reasoning)[-300:],
                content="".join(content), reasoning="".join(reasoning))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--questions", default=",".join(QUESTIONS))
    ap.add_argument("--extra", default='{"chat_template_kwargs": {"enable_thinking": true}}',
                    help="JSON merged into every request (how thinking is turned on, penalties, ...)")
    ap.add_argument("--timeout", type=float, default=1500)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    extra = json.loads(args.extra)
    jobs = [(q, r) for r in range(args.runs) for q in args.questions.split(",")]
    results = []
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                if not jobs:
                    return
                q, r = jobs.pop(0)
            try:
                row = ask(args.url, args.model, QUESTIONS[q], extra, args.timeout)
            except Exception as e:  # a timeout counts as the article's "did not finish"
                row = dict(error=str(e))
            row.update(question=q, run=r)
            with lock:
                results.append(row)
                print(json.dumps({k: v for k, v in row.items()
                                  if k not in ("content_head", "reasoning_tail", "content", "reasoning")}), flush=True)

    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    by_q = {}
    for row in results:
        by_q.setdefault(row["question"], []).append(row)
    summary = {}
    for q, rows in by_q.items():
        rc = [r["reasoning_chars"] for r in rows if "reasoning_chars" in r]
        ct = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
        summary[q] = dict(reasoning_chars=rc, completion_tokens=ct,
                          median_reasoning_chars=statistics.median(rc) if rc else None,
                          finishes=[r.get("finish") or r.get("error") for r in rows])
    allrc = [r["reasoning_chars"] for r in results if "reasoning_chars" in r]
    print("SUMMARY " + json.dumps(dict(label=args.label, extra=extra, total_reasoning_chars=sum(allrc),
                                       median_reasoning_chars=statistics.median(allrc) if allrc else None,
                                       per_question=summary)), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(label=args.label, extra=extra, results=results, summary=summary), f, indent=1,
                      ensure_ascii=False)


if __name__ == "__main__":
    sys.exit(main())
