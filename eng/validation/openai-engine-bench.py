#!/usr/bin/env python3
"""One client for every engine behind an OpenAI /v1/chat/completions endpoint: the same requests, timed the same way.

    openai-engine-bench.py --url http://127.0.0.1:8000 --label llamacpp --out r.json [--suite prefill,decode,parallel]

  prefill   one prompt of about N tokens (a nonce first, so no prefix cache answers it), one output token:
            prompt tok/s = prompt_tokens / time to first token
  decode    greedy replies of --max-tokens to --prompts kinds of request (code, math, prose, extraction, chat, translation):
            tok/s = (completion_tokens - 1) / (last - first streamed token)
  depth     a greedy reply behind a prompt of about N tokens: the same decode rate with a filled cache
  parallel  C of the decode prompts at once: total completion tokens / wall time

Every value is the median of --runs. Standard library only."""
import argparse, json, os, random, statistics, sys, threading, time, urllib.request

PROMPTS = {
    "code": "Write a complete, well-commented Python module implementing an LRU cache with TTL expiry, thread safety, and a small unittest suite. Explain the design first.",
    "math": "A tank is filled by pipe A in 6 hours, pipe B in 8 hours and emptied by pipe C in 12 hours. All three open at noon, and C is closed at 14:00. When is the tank full? Then generalize to fill times a, b and drain time c with C closed after t hours, and check your formula on the numbers.",
    "prose": "Write a detailed essay on how the invention of the printing press changed the spread of scientific ideas in Europe between 1450 and 1650.",
    "extract": "Return every order below as a JSON array of objects with keys id, customer, item, quantity, unit_price, currency and shipped, then a Markdown table of the same rows.\n" + "\n".join(
        f"Order #{1000 + i}: {c} bought {q} x {n} at {p:.2f} {u} each; status: {'shipped' if i % 3 else 'pending'}."
        for i, (c, q, n, p, u) in enumerate([("Ana Ruiz", 3, "steel bracket", 4.5, "EUR"), ("Li Wei", 12, "M6 bolt", 0.18, "USD"), ("Omar Haddad", 1, "torque wrench", 89.0, "USD"),
            ("Priya Nair", 7, "sanding disc", 1.25, "GBP"), ("Jon Berg", 2, "work light", 34.9, "EUR"), ("Mia Tanaka", 5, "drill bit set", 22.4, "USD"), ("Sam Okoro", 9, "cable tie pack", 3.1, "USD"),
            ("Eva Novak", 4, "clamp", 11.75, "EUR"), ("Raj Patel", 6, "hex key", 2.6, "GBP"), ("Lena Fischer", 8, "masking tape", 2.05, "EUR")])),
    "chat": "I have three days in Lisbon in May with two kids aged 6 and 9. Plan each day with morning, afternoon and evening, and say how to get around.",
    "translate": "Translate this paragraph into Spanish, then French, then German, keeping the numbers: \"The new line opened on 14 March after four years of work. It carries 320,000 passengers a day across 23 stations, and it has cut the trip from the airport to the old town from 55 to 19 minutes. The city expects ridership to reach 450,000 by 2030, when the second phase adds nine stations.\"",
}


def corpus():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "..", "USAGE.md")
    path = os.environ.get("BENCH_CORPUS", path)
    with open(path, encoding="utf-8") as f:
        return f.read()


class Client:
    def __init__(self, a):
        self.a = a

    def ask(self, content, max_tokens, effort=None):
        body = {"model": self.a.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": effort or self.a.effort}
        body.update(json.loads(self.a.extra))
        req = urllib.request.Request(self.a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer none"})
        start = time.perf_counter()
        first = last = None
        usage, timings, text, finish = {}, {}, [], None
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                d = json.loads(data)
                if d.get("error"):
                    raise RuntimeError(d["error"])
                usage = d.get("usage") or usage
                timings = d.get("timings") or timings
                for c in d.get("choices") or []:
                    finish = c.get("finish_reason") or finish
                    delta = c.get("delta") or {}
                    piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                    if piece or delta.get("tool_calls"):
                        last = time.perf_counter()
                        first = first or last
                        text.append(piece)
        end = time.perf_counter()
        n = usage.get("completion_tokens", 0)
        return {"prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": n, "ttft": (first or end) - start, "wall": end - start,
                "tps": (n - 1) / (last - first) if first and last > first and n > 1 else 0.0, "text": "".join(text), "finish": finish,
                "timings": timings, "start": start, "end": end}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="glimmer_1_5")
    ap.add_argument("--suite", default="prefill,decode,depth,parallel")
    ap.add_argument("--lengths", default="512,4096,16384")
    ap.add_argument("--depths", default="4096,16384")
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    a = ap.parse_args()
    c, text, rng = Client(a), corpus(), random.Random(20261220)
    out = {"label": a.label, "args": vars(a), "results": {}}
    med = statistics.median

    def long_prompt(tokens, tail):
        # About 4.6 characters a token on this corpus; the exact count is the engine's usage.
        size = int(tokens * 4.6)
        at = rng.randrange(0, max(1, len(text) - size))
        return f"[{rng.getrandbits(64):016x}] " + text[at:at + size] + "\n\n" + tail

    def show(key, r):
        out["results"][key] = r
        print(f"{a.label:16s} {key:16s} " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items() if k not in ("texts", "samples")), flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)

    c.ask("Say hi.", 16)
    suites = a.suite.split(",")
    if "prefill" in suites:
        for n in map(int, a.lengths.split(",")):
            rs = [c.ask(long_prompt(n, "Reply with one word."), 1) for _ in range(a.runs + 1)][1:]
            show(f"prefill-{n}", {"tps": med(r["prompt_tokens"] / r["ttft"] for r in rs), "ttft_ms": med(r["ttft"] * 1e3 for r in rs),
                                  "prompt_tokens": med(r["prompt_tokens"] for r in rs), "samples": [r["prompt_tokens"] / r["ttft"] for r in rs]})
    if "decode" in suites:
        rates = []
        for name in a.prompts.split(","):
            rs = [c.ask(PROMPTS[name], a.max_tokens) for _ in range(a.runs)]
            r = {"tps": med(r["tps"] for r in rs), "ttft_ms": med(r["ttft"] * 1e3 for r in rs), "completion_tokens": rs[0]["completion_tokens"],
                 "same_text": len({r["text"] for r in rs}) == 1, "samples": [r["tps"] for r in rs], "texts": [rs[0]["text"]]}
            rates.append(r["tps"])
            show("decode-" + name, r)
        # Tokens over time, equal tokens a prompt.
        show("decode-all", {"tps": len(rates) / sum(1 / r for r in rates)})
    if "depth" in suites:
        for n in map(int, a.depths.split(",")):
            rs = [c.ask(long_prompt(n, "Summarize the text above in detail."), 256) for _ in range(a.runs)]
            show(f"depth-{n}", {"tps": med(r["tps"] for r in rs), "completion_tokens": rs[0]["completion_tokens"], "samples": [r["tps"] for r in rs]})
    if "parallel" in suites:
        names, totals = a.prompts.split(","), []
        for _ in range(a.runs):
            rs = [None] * a.concurrency
            ts = [threading.Thread(target=lambda i=i: rs.__setitem__(i, c.ask(PROMPTS[names[i % len(names)]], a.max_tokens))) for i in range(a.concurrency)]
            [t.start() for t in ts]
            [t.join() for t in ts]
            totals.append(sum(r["completion_tokens"] for r in rs) / (max(r["end"] for r in rs) - min(r["start"] for r in rs)))
        show(f"parallel-{a.concurrency}", {"total_tps": med(totals), "samples": totals})


if __name__ == "__main__":
    main()
