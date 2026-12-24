"""Suite `speed`: time to ready, prompt processing, decoding and concurrent serving, measured from the client.

Scenarios and cells (metric definitions in README.md):

  ready        cold / warm   launch -> first reply of a tiny request (first_reply_s) and launch -> the readiness probe
                             answers (ready_s). cold = the model files' page cache dropped first; warm = restarted right
                             after a load. The launch that started the run is kept as the sample `initial`.
  prefill      0.5k .. Nk    a corpus prompt of that nominal size behind a unique first line, 8 output tokens:
                             ttft_s and prefill_tok_s = prompt_tokens / ttft_s
  decode       code prose zh edit   the four generation tasks of eng/openai-engine-perf.py at N tokens:
                             decode_tok_s = (completion_tokens - 1) / (last delta - first delta)
  concurrency  1x 4x ...     N of those tasks at once: aggregate_tok_s = all completion tokens / wall time, each
                             request's own decode rate, TTFT p50 / p95, failed requests

Speculative decoding is the same suite run with another --variant (e.g. `spec`): summarize.py pairs the decode cells of
an engine's variants (speed-up and whether the text is identical), since both get the same prompts.
"""
from __future__ import annotations

import threading

from evalcore import corpus
from evalcore.util import fmt_k, load_module, nonce, percentile

NAME = "speed"
WARMUP_PROMPT = "Name three rivers in Europe and one fact about each."
PREFILL_QUESTION = "\n\nIn one sentence, what is the text above about?"


def decode_prompts(ctx) -> dict:
    path = ctx.repo_file("eng/openai-engine-perf.py")
    if path is None:
        raise RuntimeError("eng/openai-engine-perf.py not found (repo checkout or _repo/ copy): its decode tasks are reused")
    return load_module(path).DECODE


def user(text: str) -> list:
    return [{"role": "user", "content": text}]


def run(ctx):
    if ctx.want("ready"):
        ready(ctx)
    for i in range(2):
        ctx.client.chat(user(f"[{nonce('warmup', i)}]\n{WARMUP_PROMPT}"), max_tokens=48, cache=False)
    if ctx.want("prefill"):
        prefill(ctx)
    if ctx.want("decode"):
        decode(ctx)
    if ctx.want("concurrency"):
        concurrency(ctx)


# -- time to ready ----------------------------------------------------------------------------------------------------
def ready(ctx):
    rec = ctx.rec
    if ctx.server is None:
        for case in ("cold", "warm"):
            if not rec.done(NAME, "ready", case):
                rec.skip(NAME, "ready", case, "the server is external (--url): the harness did not launch it")
        return
    initial = getattr(ctx, "initial_ready", None)
    if initial and not rec.done(NAME, "ready", "initial"):
        rec.sample(NAME, "ready", "initial", ready_s=initial.get("ready_s"), first_reply_s=initial.get("first_reply_s"),
                   note="the launch that started this run; page cache as found")
        rec.end(NAME, "ready", "initial")
    for case, count in (("cold", int(ctx.p("speed.ready.cold", 0))), ("warm", int(ctx.p("speed.ready.warm", 0)))):
        if rec.done(NAME, "ready", case):
            continue
        if count <= 0:
            rec.skip(NAME, "ready", case, "not in this profile")
            continue
        firsts, probes, errors = [], [], []
        if case == "warm":
            ctx.restart(cold=False)   # unmeasured: makes sure the files are in the page cache
        for repeat in range(count):
            got = ctx.restart(cold=(case == "cold"))
            rec.sample(NAME, "ready", case, repeat=repeat, ready_s=got.get("ready_s"),
                       first_reply_s=got.get("first_reply_s"), evicted=got.get("evicted"),
                       error=got.get("error") or got.get("first_reply_error"))
            if not got["ok"]:
                errors.append(got.get("error"))
                break
            firsts.append(got.get("first_reply_s"))
            probes.append(got.get("ready_s"))
        rec.metric(NAME, "ready", case, "first_reply_s", firsts, unit="s", better="lower", failed=len(errors))
        rec.metric(NAME, "ready", case, "ready_s", probes, unit="s", better="lower", failed=len(errors))
        if errors:
            rec.fail(NAME, "ready", case, str(errors[0]))
            raise RuntimeError(f"the engine did not come back after a restart: {errors[0]}")
        rec.end(NAME, "ready", case)


# -- prompt processing ------------------------------------------------------------------------------------------------
def prefill(ctx):
    rec = ctx.rec
    repeats = int(ctx.p("repeats", 3))
    broken = None
    for tokens in ctx.p("speed.prefill.tokens", []):
        case = fmt_k(tokens)
        if rec.done(NAME, "prefill", case):
            continue
        if not ctx.fits(tokens, 8):
            rec.skip(NAME, "prefill", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
            continue
        if broken:
            rec.skip(NAME, "prefill", case, f"not run: the {broken} prompt failed")
            continue
        chars = ctx.chars_for(tokens, "en")

        def ask(repeat):
            text = corpus.prose(f"prefill/{case}/{repeat}", chars, "en")
            return ctx.client.chat(user(f"[{nonce('prefill', case, repeat)}]\n{text}{PREFILL_QUESTION}"),
                                   max_tokens=8, cache=False)

        if tokens <= int(ctx.p("speed.prefill.warmup_max_tokens", 8000)):
            ask("warmup")
        replies = []
        for repeat in range(repeats):
            reply = ask(repeat)
            replies.append(reply)
            rec.sample(NAME, "prefill", case, repeat=repeat, nominal_tokens=tokens, chars=chars, **reply.row())
            if not reply.ok:
                break
        good = [r for r in replies if r.ok]
        failed = len(replies) - len(good)
        rec.metric(NAME, "prefill", case, "ttft_s", [r.ttft_s for r in good], unit="s", better="lower", failed=failed)
        rec.metric(NAME, "prefill", case, "prefill_tok_s", [r.prefill_tok_s for r in good], unit="tok/s",
                   better="higher", failed=failed)
        rec.metric(NAME, "prefill", case, "prompt_tokens", [r.prompt_tokens for r in good], unit="tokens")
        if failed:
            broken = case
            rec.fail(NAME, "prefill", case, next(r.error for r in replies if not r.ok))
        else:
            rec.end(NAME, "prefill", case)


# -- decoding ---------------------------------------------------------------------------------------------------------
def decode(ctx):
    rec = ctx.rec
    prompts = decode_prompts(ctx)
    tokens = int(ctx.p("speed.decode.tokens", 384))
    repeats = int(ctx.p("repeats", 3))
    for task in ctx.p("speed.decode.tasks", list(prompts)):
        if rec.done(NAME, "decode", task):
            continue

        def ask(repeat, limit=tokens):
            return ctx.client.chat(user(f"[{nonce('decode', task, repeat)}]\n{prompts[task]}"), max_tokens=limit,
                                   cache=False)

        ask("warmup", min(32, tokens))
        replies = []
        for repeat in range(repeats):
            reply = ask(repeat)
            replies.append(reply)
            rec.sample(NAME, "decode", task, repeat=repeat, max_tokens=tokens, **reply.row())
        good = [r for r in replies if r.ok]
        failed = len(replies) - len(good)
        rec.metric(NAME, "decode", task, "decode_tok_s", [r.decode_tok_s for r in good], unit="tok/s", better="higher",
                   failed=failed)
        rec.metric(NAME, "decode", task, "ttft_s", [r.ttft_s for r in good], unit="s", better="lower", failed=failed)
        rec.metric(NAME, "decode", task, "completion_tokens", [r.completion_tokens for r in good], unit="tokens")
        if failed:
            rec.fail(NAME, "decode", task, next(r.error for r in replies if not r.ok))
        else:
            rec.end(NAME, "decode", task)


# -- concurrent requests ----------------------------------------------------------------------------------------------
def together(ctx, jobs) -> list:
    """Runs the given zero-argument callables at once; returns their results in order."""
    results = [None] * len(jobs)

    def work(i):
        results[i] = jobs[i]()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(jobs))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def concurrency(ctx):
    rec = ctx.rec
    prompts = decode_prompts(ctx)
    names = list(prompts)
    tokens = int(ctx.p("speed.concurrency.tokens", 384))
    repeats = int(ctx.p("speed.concurrency.repeats", 3))
    for level in ctx.p("speed.concurrency.levels", []):
        case = f"{level}x"
        if rec.done(NAME, "concurrency", case):
            continue
        if level > int(ctx.p("parallel", 1)):
            rec.skip(NAME, "concurrency", case, f"the server was launched for {ctx.p('parallel')} parallel requests")
            continue

        def lane(repeat, i, limit=tokens):
            task = names[i % len(names)]
            return lambda: ctx.client.chat(user(f"[{nonce('concurrency', case, repeat, i)}]\n{prompts[task]}"),
                                           max_tokens=limit, cache=False)

        together(ctx, [lane("warmup", i, 16) for i in range(level)])
        aggregate, rates, ttfts, failed = [], [], [], 0
        for repeat in range(repeats):
            replies = together(ctx, [lane(repeat, i) for i in range(level)])
            good = [r for r in replies if r.ok]
            failed += len(replies) - len(good)
            for i, reply in enumerate(replies):
                rec.sample(NAME, "concurrency", case, repeat=repeat, lane=i, task=names[i % len(names)],
                           max_tokens=tokens, **reply.row(keep_text=False))
            if good:
                wall = max(r.t_end for r in good) - min(r.t_start for r in good)
                aggregate.append(sum(r.completion_tokens or 0 for r in good) / wall if len(good) == level else None)
                rates.extend(r.decode_tok_s for r in good)
                ttfts.extend(r.ttft_s for r in good)
        rec.metric(NAME, "concurrency", case, "aggregate_tok_s", [a for a in aggregate if a is not None], unit="tok/s",
                   better="higher", failed=failed)
        rec.metric(NAME, "concurrency", case, "request_decode_tok_s", [r for r in rates if r is not None], unit="tok/s",
                   better="higher", failed=failed)
        rec.metric(NAME, "concurrency", case, "ttft_s", ttfts, unit="s", better="lower", failed=failed,
                   p50=percentile(ttfts, 0.5), p95=percentile(ttfts, 0.95))
        if failed:
            rec.fail(NAME, "concurrency", case, f"{failed} of {level * repeats} requests failed")
        else:
            rec.end(NAME, "concurrency", case)
