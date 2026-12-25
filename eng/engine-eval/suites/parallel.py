"""Suite `parallel`: many requests at once. How much work the engine gets done, how long each request waits, and
whether the answers are still the answers it gives one request at a time.

The suite needs its own launch (more slots and a KV pool for several long prompts): run it by itself
(`--suites parallel`), and the profile's parallel.slots / parallel.ctx_cap / parallel.kv_tokens size the server (LAUNCH
below; a model spec's "profile" block or --set changes them). Every row carries `serving`: the slots, the context per
request, the KV pool and the engine's own flags that give them. Beside other suites it runs with their launch and skips,
with the reason, what that launch cannot hold.

Requests are fixed bytes: built from seeds, sent to every engine alike, each behind a unique first line unless the
scenario is about reuse. A failed request is a result (its kind is counted: http_503, timeout, dropped_stream, ...);
nothing is retried. Scenarios and cells (metric definitions in README.md):

 efficiency
  scaling     <N>x          closed loop of short chats (N clients, each sends its next request when one ends):
                            aggregate_tok_s, speedup_vs_1x, scaling_efficiency, request_tok_s (median, p5), ttft_s
                            (p50 / p95 / max), total_s (p50 / p95), jain_fairness, errors by kind, peak memory.
                            The same cells under another --variant (e.g. `spec`) give speculation under concurrency.
  open_loop   <R>rps        seeded Poisson arrivals at R requests a second: latency at an offered load
  mix         solo, <N>x    a realistic set (chat, 2K retrieval answer, 8K document question, tool call, JSON schema,
                            image question), one at a time and N at once: wall time, pass and latency per kind, and
                            how much each kind slows down in the mix
  longctx     <N>x-<size>   N long prompts with different documents at once, against one alone: are prompts
                            processed together or one after the other, and what does that give
  prefix      <N>x-<size>   N questions that share one long system prompt, at once, and N more after a pause:
                            prompt tokens computed and reused, TTFT of each wave
  overload    short-<N>, long-<N>x<size>   far more requests than slots, and more long prompts than the KV pool
                            holds: what happened (completed, errors by kind, truncated), never a score

 quality under load
  invariance  identical-<K>x, mixed-<K>x   one greedy request among K identical ones / among K-1 different ones,
                            against that request alone: share of byte-identical texts, first divergence. A fact
                            about the engine, never a failure.
  crosstalk   <N>x          every request has its own marker and passphrase: a reply that holds another request's
                            is a contamination event (zero expected)
  integrity   stream-<N>x   every stream under load ends with a finish reason and its terminator, carries usage,
                            and the usage agrees with the limit and, where the engine has a tokenizer endpoint,
                            with the streamed text
  accuracy    tasks, agent, multimodal, structured   the same items one at a time and at concurrency N (the engine
                            is restarted in between, so no prompt is reused): passes, changed verdicts, wall time of
                            the whole set
"""
from __future__ import annotations

import json
import os
import random
import threading
import time

from evalcore import agent_tasks, corpus, loadgen, mm_scoring, records
from evalcore.loadgen import error_kind
from evalcore.util import fmt_k, load_module, nonce, percentile
from suites import agent, longctx, multimodal, structured

NAME = "parallel"
# The launch knobs this suite replaces when it is the only suite of a run: profile knob -> this suite's key.
LAUNCH = {"parallel": "parallel.slots", "ctx_cap": "parallel.ctx_cap", "kv_tokens": "parallel.kv_tokens"}
ANSWER_TOKENS = 48

SHORT_CHAT = [
    "Explain how a refrigerator keeps food cold, for a curious ten-year-old.",
    "Describe a typical day in the life of a lighthouse keeper.",
    "Give practical advice for someone starting a vegetable garden on a balcony.",
    "Explain the difference between weather and climate, with two examples.",
    "Write a product description for a waterproof hiking backpack.",
    "Explain what a binary search does and when it is the right tool.",
    "Describe how bread is made, from flour to loaf.",
    "Summarize the rules of chess for a beginner.",
    "请介绍一下怎样泡好一壶茶，包括水温和时间。",
    "Explain why the sky is blue and why sunsets are red.",
    "Write a friendly reminder email about a team meeting that moved to Thursday.",
    "Describe how a bill becomes a law in a parliamentary system.",
    "Explain how vaccines train the immune system.",
    "请用通俗的语言解释什么是通货膨胀。",
    "Give a step-by-step plan for learning to swim as an adult.",
    "Explain what an API is to someone who has never programmed.",
]

INVARIANCE = [
    ("prose", "Describe how a mechanical clock keeps time, in about one hundred and fifty words."),
    ("code", "Write a Python class `Stack` with push, pop, peek and __len__, with docstrings. Reply with one code block."),
    ("zh", "请用大约一百五十个字介绍一下长城的历史。"),
    ("reason", "A train leaves at 9:40, travels 150 km at 60 km/h, waits 20 minutes, then travels 90 km at 45 km/h. "
               "When does it arrive? Explain step by step."),
]

MIX_ORDER = ["chat", "rag2k", "tool", "json", "chat", "doc8k", "image", "rag2k"]
MIX_TOOLS = [
    {"type": "function", "function": {"name": "lookup_order", "description": "Look up the status of an order by its id.",
                                      "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                                                     "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                     "required": ["city"]}}},
]

_SYLLABLES = ["bar", "den", "fol", "gim", "hax", "jun", "kel", "lom", "mir", "nox", "pev", "qua", "rin", "sul", "tov",
              "vek", "wyn", "zor"]
REGISTRY_SYSTEM = ("[{tag}]\nYou answer questions about the registry below. Be exact and brief.\n\n"
                   "<registry>\n{doc}\n</registry>")


# -- the launch this run has ----------------------------------------------------------------------------------------------
def serving(ctx) -> dict:
    return getattr(ctx, "serving", None) or {}


def slots(ctx) -> int:
    return int(serving(ctx).get("slots") or ctx.p("parallel", 1))


def kv_pool(ctx):
    """Tokens of KV the launch was sized for, or None when the engine's own default applies."""
    value = serving(ctx).get("kv_tokens")
    return int(value) if value else None


def timeout(ctx) -> float:
    return float(ctx.p("parallel.timeout_s", 600))


def reserve(ctx) -> int:
    return int(ctx.p("context_reserve_tokens", 1024))


# -- rows -----------------------------------------------------------------------------------------------------------------
class Book:
    """The suite's view of the recorder. It remembers the metric values of this identity (this run's, and an earlier
    run's from the results file) so that a cell can relate itself to another one (speed-up against 1x, against solo)."""

    def __init__(self, ctx):
        self.ctx, self.rec = ctx, ctx.rec
        self._values = None

    def _load(self):
        if self._values is None:
            self._values = {}
            wanted = tuple(self.rec.identity.get(k) for k in records.IDENTITY)
            for row in records.read_rows(self.rec.path):
                if row.get("kind") == "metric" and row.get("suite") == NAME and \
                        tuple(row.get(k) for k in records.IDENTITY) == wanted:
                    self._values[(row.get("scenario"), row.get("case"), row.get("metric"))] = row.get("value")
        return self._values

    def value(self, scenario: str, case: str, metric: str):
        return self._load().get((scenario, str(case), metric))

    def metric(self, scenario, case, metric, values, **fields):
        row = self.rec.metric(NAME, scenario, case, metric, values, **fields)
        self._load()[(scenario, str(case), metric)] = row["value"]
        return row

    def score(self, scenario, case, metric, passed, total, **fields):
        row = self.rec.score(NAME, scenario, case, metric, passed, total, **fields)
        self._load()[(scenario, str(case), metric)] = row["value"]
        return row

    def done(self, scenario, case):
        return self.rec.done(NAME, scenario, case)

    def skip(self, scenario, case, reason):
        self.rec.skip(NAME, scenario, case, reason)

    def finish(self, scenario, case, kinds: dict, requests: int, **fields):
        """Ends a cell: ok, or failed with the kinds when requests did not complete."""
        if kinds:
            self.rec.fail(NAME, scenario, case, f"{sum(kinds.values())} of {requests} requests did not complete "
                          f"({loadgen.describe_errors(kinds)})", requests=requests, **fields)
        else:
            self.rec.end(NAME, scenario, case, requests=requests, **fields)

    def samples(self, scenario, case, load, keep_text=False, **common):
        """One sample row per request of a load window; a job's "row" dict and its verdict go into the row."""
        for o in load.outcomes:
            verdict = o.job.get("verdict") or {}
            self.rec.sample(NAME, scenario, case, req=o.job["req"], client=o.client, t_send_s=round(o.t_send, 4),
                            lag_s=None if o.lag_s is None else round(o.lag_s, 4), error_kind=error_kind(o.reply),
                            max_tokens=o.job["max_tokens"], **common, **o.job.get("row", {}), **verdict,
                            **o.reply.row(keep_text=keep_text))

    def latency(self, scenario, case, replies, failed=0, suffix=""):
        ttfts = [r.ttft_s for r in replies if r.ttft_s is not None]
        totals = [r.total_s for r in replies if r.total_s is not None]
        self.metric(scenario, case, "ttft_s" + suffix, ttfts, unit="s", better="lower", failed=failed,
                    p50=percentile(ttfts, 0.5), p95=percentile(ttfts, 0.95))
        self.metric(scenario, case, "total_s" + suffix, totals, unit="s", better="lower", failed=failed,
                    p50=percentile(totals, 0.5), p95=percentile(totals, 0.95))

    def errors(self, scenario, case, replies) -> dict:
        kinds = loadgen.error_kinds(replies)
        self.metric(scenario, case, "errors", [sum(kinds.values())], unit="requests", better="lower", kinds=kinds,
                    requests=len(replies))
        return kinds


class Memory:
    """Tags the memory sampler with the cell while it runs and writes the cell's peaks (peak_<field>, MiB)."""

    def __init__(self, ctx, book, scenario, case):
        self.sampler, self.book, self.scenario, self.case = getattr(ctx, "sampler", None), book, scenario, case

    def __enter__(self):
        if self.sampler is not None:
            self.previous, self.sampler.tag = self.sampler.tag, f"{NAME}/{self.scenario}/{self.case}"
        return self

    def __exit__(self, kind, value, trace):
        if self.sampler is None:
            return False
        tag = self.sampler.tag
        try:
            self.sampler.sample()
        except Exception:  # noqa: BLE001 - a failed probe must not lose the cell
            pass
        self.sampler.tag = self.previous
        if kind is None:
            peaks = self.sampler.peaks(tag)
            for field in self.sampler.FIELDS:
                if peaks.get(field) is not None:
                    self.book.metric(self.scenario, self.case, "peak_" + field, [peaks[field]], unit="MiB",
                                     better="lower", samples=peaks["samples"])
        return False


# -- requests -------------------------------------------------------------------------------------------------------------
def chat_job(req: str, text: str, max_tokens: int, **more) -> dict:
    return {"req": req, "messages": [{"role": "user", "content": text}], "max_tokens": int(max_tokens),
            "kwargs": {"cache": False}, **more}


def short_chat(*coordinates) -> str:
    """A short chat request with a long answer (decode-bound), behind a unique first line."""
    index = coordinates[-1] if isinstance(coordinates[-1], int) else corpus.stable_seed(*coordinates)
    return f"[{nonce(NAME, *coordinates)}]\n{SHORT_CHAT[index % len(SHORT_CHAT)]}\nWrite about 200 words."


def registry(seed, count: int) -> list:
    """`count` planted facts with invented names: [{"name", "code", "line", "question"}], the same for a seed."""
    rng = random.Random(corpus.stable_seed(NAME, "registry", seed, count))
    names, codes = [], []
    while len(names) < count:
        name = ((rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES)).capitalize() + " "
                + (rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES)).capitalize())
        if name not in names:
            names.append(name)
    while len(codes) < count:
        code = str(rng.randint(100000, 999999))
        if code not in codes:
            codes.append(code)
    return [{"name": n, "code": c, "line": f"Registry entry: the badge code of agent {n} is {c}.",
             "question": f"What is the badge code of agent {n}? Answer with only the code."}
            for n, c in zip(names, codes)]


def registry_document(seed, chars: int, count: int) -> tuple:
    """(a document of about `chars` characters with `count` registry entries planted at spread depths, the facts)."""
    facts = registry(seed, count)
    rng = random.Random(corpus.stable_seed(NAME, "depths", seed, count))
    inserts = [(min(0.97, max(0.03, (i + 0.5) / count + rng.uniform(-0.3, 0.3) / count)), f["line"])
               for i, f in enumerate(facts)]
    text, _ = corpus.document(f"{NAME}/{seed}", chars, "en", inserts)
    return text, facts


def check_code(fact: dict, others) -> callable:
    """The reply must name this fact's code and no other code of the set."""
    options = [fact["code"]] + [c for c in others if c != fact["code"]]

    def check(reply):
        return mm_scoring.score_choice(reply.text, fact["code"], options)
    return check


def registry_job(req: str, tag: str, document: str, fact: dict, codes, cache=False, **more) -> dict:
    """A question about one registry entry; the document is the system prompt, the question the user's line."""
    job = {"req": req, "max_tokens": ANSWER_TOKENS, "check": check_code(fact, codes), "expected": fact["code"],
           "messages": [{"role": "system", "content": REGISTRY_SYSTEM.format(tag=tag, doc=document)},
                        {"role": "user", "content": fact["question"]}],
           "kwargs": {"cache": False} if cache is False else {}, **more}
    return job


def judge(window) -> tuple:
    """Runs every job's check on its reply (after the window, so scoring never shares time with requests).
    Stores job["verdict"] = {"ok", "why", ...}; returns (passed, kinds of the requests that did not complete)."""
    passed = 0
    for o in window.outcomes:
        kind = error_kind(o.reply)
        if kind:
            verdict = {"ok": False, "why": f"request did not complete: {kind}"}
        elif "check" not in o.job:
            verdict = {}
        else:
            try:
                result = o.job["check"](o.reply)
            except Exception as e:  # noqa: BLE001 - a checker that trips over a reply is a failed item, not a crash
                result = (False, f"checker error {type(e).__name__}: {e}")
            verdict = {"ok": bool(result[0]), "why": str(result[1])[:300], **(result[2] if len(result) > 2 else {})}
        o.job["verdict"] = verdict
        passed += bool(verdict.get("ok"))
    return passed, loadgen.error_kinds(o.reply for o in window.outcomes)


def warm_up(ctx, count: int = 2):
    for i in range(count):
        ctx.client.chat([{"role": "user", "content": f"[{nonce(NAME, 'warmup', i)}]\nName three rivers in Europe and "
                          f"one fact about each."}], max_tokens=48, cache=False)


def merge_kinds(*many) -> dict:
    out = {}
    for kinds in many:
        for kind, count in kinds.items():
            out[kind] = out.get(kind, 0) + count
    return dict(sorted(out.items()))


def queue_wait_s(reply):
    """The queue time an engine reports in its timings object (seconds), or None: few engines report one."""
    timings = reply.timings if isinstance(reply.timings, dict) else {}
    for key in ("queue_ms", "queue_wait_ms", "queued_ms"):
        if timings.get(key) is not None:
            return timings[key] / 1e3
    return None


def image_cases(ctx, limit: int) -> tuple:
    """(directory, the first `limit` picture cases of the media set, None) or (None, [], the reason there are none)."""
    if not ctx.capable("vision"):
        return None, [], "the model spec or the engine spec does not declare `vision`"
    directory = multimodal.media_dir(ctx)
    if directory is None:
        return None, [], multimodal.NO_MEDIA
    with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    cases = {c["id"]: c for c in manifest["cases"]}
    chosen = [cases[i] for i in manifest["order"] if i in cases and cases[i].get("modality", "image") == "image"]
    return directory, chosen[:limit] if limit > 0 else chosen, None


def image_job(req: str, tag: str, directory: str, case: dict, variant: int = 0) -> dict:
    entries = case["variants"][variant % len(case["variants"])]["files"]
    parts = [multimodal.media_part(e, multimodal.read_media(directory, e)) for e in entries]
    messages, _ = multimodal.build_messages(case, parts, tag)

    def check(reply):
        return mm_scoring.score(case["scorer"], reply.text, case["expected"], **case.get("args", {}))
    return {"req": req, "messages": messages, "max_tokens": int(case.get("max_tokens", 64)), "kwargs": {"cache": False},
            "check": check, "row": {"media_case": case["id"]}}


# -- the suite ------------------------------------------------------------------------------------------------------------
def run(ctx):
    book = Book(ctx)
    if kv_pool(ctx) is None and not getattr(ctx, "_parallel_noted", False):
        ctx.rec.note(f"{NAME}: this launch was not sized for the suite ({slots(ctx)} slots, the engine's default KV "
                     f"pool): run `--suites {NAME}` by itself for its own launch; cells above the slots are skipped",
                     suite=NAME)
        ctx._parallel_noted = True
    warm_up(ctx)
    for step in (scaling, open_loop, mix, long_prompts, prefix, invariance, crosstalk, integrity, accuracy, overload):
        if ctx.want(step.scenario):
            step(ctx, book)
            revive(ctx, step.scenario)


def revive(ctx, where: str) -> bool:
    """Starts the engine again when a cell killed it (out of memory under load is a result, recorded by the failed
    requests of that cell; the cells after it still deserve an engine). True when it had died."""
    server = getattr(ctx, "server", None)
    if server is None or server.alive():
        return False
    ctx.rec.note(f"{NAME}/{where}: the engine process died: {server.tail(6)}", suite=NAME, warning=True)
    again = ctx.restart()
    if not again["ok"]:
        raise RuntimeError(f"the engine did not come back after {where}: {again.get('error')}")
    warm_up(ctx)
    return True


def scenario(name: str):
    def mark(function):
        function.scenario = name
        return function
    return mark


# -- efficiency: the scaling curve ----------------------------------------------------------------------------------------
@scenario("scaling")
def scaling(ctx, book):
    tokens = int(ctx.p("parallel.scaling.tokens", 128))
    windows = int(ctx.p("parallel.scaling.windows", 3))
    for level in ctx.p("parallel.scaling.levels", []):
        case = f"{level}x"
        if book.done("scaling", case):
            continue
        if level > slots(ctx):
            book.skip("scaling", case, f"the server was launched for {slots(ctx)} parallel requests")
            continue
        count = max(int(ctx.p("parallel.scaling.min_requests", 6)), level * int(ctx.p("parallel.scaling.rounds", 2)))

        def jobs(window, n, limit):
            return [chat_job(f"w{window}-{i}", short_chat("scaling", case, window, i), limit) for i in range(n)]

        with Memory(ctx, book, "scaling", case):
            loadgen.closed_loop(ctx.client, jobs("warmup", level, 16), level, timeout(ctx))
            runs = [loadgen.closed_loop(ctx.client, jobs(w, count, tokens), level, timeout(ctx)) for w in range(windows)]
        for w, window in enumerate(runs):
            book.samples("scaling", case, window, window=w)
        closed_loop_metrics(ctx, book, "scaling", case, runs, level)
        replies = [o.reply for window in runs for o in window.outcomes]
        book.finish("scaling", case, loadgen.error_kinds(replies), len(replies), windows=windows)
        revive(ctx, f"scaling/{case}")


def closed_loop_metrics(ctx, book, scenario_name, case, runs, level):
    """The metrics of one load level from its windows (also used by open_loop with level None)."""
    outcomes = [o for window in runs for o in window.outcomes]
    replies = [o.reply for o in outcomes]
    good = [r for r in replies if error_kind(r) is None]
    failed = len(replies) - len(good)
    whole = [w.aggregate_tok_s for w in runs if not w.bad]
    book.metric(scenario_name, case, "aggregate_tok_s", whole, unit="tok/s", better="higher", failed=failed,
                wall_s=[round(w.wall_s, 3) for w in runs])
    aggregate = book.value(scenario_name, case, "aggregate_tok_s")
    if level is not None:
        base = book.value(scenario_name, "1x", "aggregate_tok_s")
        if aggregate and base:
            book.metric(scenario_name, case, "speedup_vs_1x", [aggregate / base], unit="x", better="higher")
            book.metric(scenario_name, case, "scaling_efficiency", [aggregate / base / level], unit="fraction",
                        better="higher")
    rates = [r.decode_tok_s for r in good if r.decode_tok_s is not None]
    book.metric(scenario_name, case, "request_tok_s", rates, unit="tok/s", better="higher", failed=failed,
                p5=percentile(rates, 0.05), p50=percentile(rates, 0.5))
    book.latency(scenario_name, case, good, failed)
    fairness = [loadgen.jain([o.reply.decode_tok_s for o in w.good]) for w in runs]
    book.metric(scenario_name, case, "jain_fairness", [f for f in fairness if f is not None], unit="index", better="higher")
    waits = [r.ttft_s - r.timings["prompt_ms"] / 1e3 for r in good
             if r.ttft_s is not None and isinstance(r.timings, dict) and r.timings.get("prompt_ms") is not None]
    if waits:   # where the engine reports its own prompt time: the rest of TTFT is waiting (queue, admission, network)
        book.metric(scenario_name, case, "ttft_outside_prompt_s", waits, unit="s", better="lower",
                    p95=percentile(waits, 0.95))
    queued = [w for w in (queue_wait_s(r) for r in good) if w is not None]
    if queued:  # only an engine that reports a queue time
        book.metric(scenario_name, case, "queue_wait_s", queued, unit="s", better="lower", p95=percentile(queued, 0.95))
    book.metric(scenario_name, case, "completion_tokens", [r.completion_tokens for r in good], unit="tokens")
    book.metric(scenario_name, case, "in_flight_max", [max(w.in_flight_max for w in runs)], unit="requests")
    book.errors(scenario_name, case, replies)


# -- efficiency: open-loop arrivals ---------------------------------------------------------------------------------------
@scenario("open_loop")
def open_loop(ctx, book):
    tokens = int(ctx.p("parallel.scaling.tokens", 128))
    count = int(ctx.p("parallel.open_loop.requests", 64))
    for rate in ctx.p("parallel.open_loop.rates", []):
        case = f"{rate:g}rps"
        if book.done("open_loop", case):
            continue
        arrivals = loadgen.poisson_arrivals(f"{NAME}/open_loop/{case}", float(rate), count)
        jobs = [chat_job(f"a{i}", short_chat("open_loop", case, i), tokens) for i in range(count)]
        with Memory(ctx, book, "open_loop", case):
            window = loadgen.open_loop(ctx.client, jobs, arrivals, timeout(ctx))
        book.samples("open_loop", case, window)
        closed_loop_metrics(ctx, book, "open_loop", case, [window], None)
        # the rate this seeded schedule realizes (a finite Poisson sample is not exactly the nominal rate)
        book.metric("open_loop", case, "offered_rps", [count / arrivals[-1]], unit="req/s", nominal_rps=float(rate))
        book.metric("open_loop", case, "achieved_rps", [len(window.good) / window.wall_s] if window.wall_s else [],
                    unit="req/s", better="higher")
        lags = [o.lag_s for o in window.outcomes]
        book.metric("open_loop", case, "send_lag_s", [max(lags)], unit="s", better="lower")
        replies = [o.reply for o in window.outcomes]
        book.finish("open_loop", case, loadgen.error_kinds(replies), len(replies),
                    exceeds_slots=window.in_flight_max > slots(ctx))


# -- efficiency: a realistic mix ------------------------------------------------------------------------------------------
def mix_jobs(ctx, case: str, count: int) -> tuple:
    """(jobs, notes): `count` requests that cycle through MIX_ORDER, each with its own check."""
    directory, pictures, why_no_picture = image_cases(ctx, 8)
    schema_ok = ctx.capable("json_schema")
    tools_ok = ctx.capable("tools")
    jobs, notes = [], []
    if why_no_picture:
        notes.append(f"no image question in the mix ({why_no_picture}): a chat request takes its place")
    if not tools_ok:
        notes.append("no tool-calling turn in the mix (tools are not declared): a chat request takes its place")
    for i in range(count):
        kind = MIX_ORDER[i % len(MIX_ORDER)]
        req, tag = f"{kind}-{i}", nonce(NAME, "mix", case, i)
        if (kind == "image" and not pictures) or (kind == "tool" and not tools_ok):
            kind = "chat"
        if kind == "chat":
            marker = "REF-" + nonce(NAME, "mix-ref", case, i)[:8].upper()
            text = (f"[{tag}]\n{SHORT_CHAT[i % len(SHORT_CHAT)]}\nAnswer in two sentences. Then end with a line that "
                    f"contains only: {marker}")
            job = chat_job(req, text, 192, check=lambda reply, m=marker: (m in reply.text, f"the reply must end with {m}"))
        elif kind in ("rag2k", "doc8k"):
            size = 2000 if kind == "rag2k" else 8000
            text, questions = longctx.build_document(f"{NAME}/mix/{case}/{i}", "en", ctx.chars_for(size, "en"), 2)
            question = questions[0]
            job = {"req": req, "messages": longctx.messages_for("en", tag, text, question["question"]),
                   "max_tokens": ANSWER_TOKENS, "kwargs": {"cache": False},
                   "check": lambda reply, q=question: longctx.grade(q, reply.text, "en")}
        elif kind == "tool":
            order = "ORD-" + nonce(NAME, "mix-order", case, i)[:6].upper()
            job = chat_job(req, f"[{tag}]\nPlease check the status of order {order}.", 128,
                           check=lambda reply, o=order: check_tool_call(reply, "lookup_order", "order_id", o))
            job["kwargs"] = {"cache": False, "tools": MIX_TOOLS, "tool_choice": "auto"}
        elif kind == "json":
            item = structured.CASES[(i // len(MIX_ORDER)) % 5]
            job = chat_job(req, structured.prompt_for(item, tag), structured.MAX_TOKENS, check=json_check(item))
            if schema_ok:
                job["kwargs"]["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": item["id"].replace("-", "_"), "strict": True, "schema": item["schema"]}}
        else:
            picture = pictures[(i // len(MIX_ORDER)) % len(pictures)]
            job = image_job(req, tag, directory, picture, variant=i // len(MIX_ORDER))
        job["kind"] = kind
        job["row"] = {**job.get("row", {}), "category": kind}
        jobs.append(job)
    return jobs, notes


def check_tool_call(reply, name: str, argument: str, value: str) -> tuple:
    for call in reply.tool_calls:
        if call.get("name") != name:
            continue
        try:
            arguments = json.loads(call.get("arguments") or "{}")
        except ValueError:
            return False, f"the arguments of {name} are not JSON: {str(call.get('arguments'))[:80]}"
        if isinstance(arguments, dict) and str(arguments.get(argument)) == value:
            return True, f"{name}({argument}={value})"
        return False, f"{name} was called with {json.dumps(arguments)[:120]}, want {argument}={value}"
    return False, f"no call of {name} ({len(reply.tool_calls)} tool calls; text {reply.text[:80]!r})"


def json_check(item: dict):
    def check(reply):
        verdict = structured.judge(item, reply.text)
        return (verdict["valid_json"] and verdict["schema_ok"] and verdict["correct"], verdict["why"],
                {"valid_json": verdict["valid_json"], "schema_ok": verdict["schema_ok"], "correct": verdict["correct"]})
    return check


@scenario("mix")
def mix(ctx, book):
    count = int(ctx.p("parallel.mix.requests", 32))
    for level in [1] + list(ctx.p("parallel.mix.levels", [])):
        case = "solo" if level == 1 else f"{level}x"
        if book.done("mix", case):
            continue
        if level > slots(ctx):
            book.skip("mix", case, f"the server was launched for {slots(ctx)} parallel requests")
            continue
        jobs, notes = mix_jobs(ctx, case, count)
        with Memory(ctx, book, "mix", case):
            window = loadgen.closed_loop(ctx.client, jobs, level, timeout(ctx))
        passed, kinds = judge(window)
        book.samples("mix", case, window, keep_text=True)
        good = [o.reply for o in window.good]
        failed = len(window.outcomes) - len(good)
        book.metric("mix", case, "wall_s", [window.wall_s], unit="s", better="lower")
        book.metric("mix", case, "aggregate_tok_s", [window.aggregate_tok_s] if not window.bad else [], unit="tok/s",
                    better="higher", failed=failed)
        solo_wall = book.value("mix", "solo", "wall_s")
        if level > 1 and solo_wall and window.wall_s:
            book.metric("mix", case, "wall_speedup_vs_solo", [solo_wall / window.wall_s], unit="x", better="higher")
        book.score("mix", case, "pass", passed, len(jobs), failed=failed)
        book.latency("mix", case, good, failed)
        for kind in dict.fromkeys(j["kind"] for j in jobs):
            of = [o for o in window.outcomes if o.job["kind"] == kind]
            done = [o.reply for o in of if error_kind(o.reply) is None]
            book.score("mix", case, f"pass.{kind}", sum(1 for o in of if o.job["verdict"].get("ok")), len(of),
                       failed=len(of) - len(done))
            book.latency("mix", case, done, len(of) - len(done), suffix=f".{kind}")
            alone = book.value("mix", "solo", f"total_s.{kind}")
            mine = book.value("mix", case, f"total_s.{kind}")
            if level > 1 and alone and mine:
                book.metric("mix", case, f"slowdown.{kind}", [mine / alone], unit="x", better="lower")
        book.errors("mix", case, [o.reply for o in window.outcomes])
        book.finish("mix", case, kinds, len(jobs), categories=sorted({j["kind"] for j in jobs}), notes=notes or None)


# -- efficiency: long prompts at once -------------------------------------------------------------------------------------
def document_jobs(ctx, seed: str, count: int, size: int, cache=False) -> list:
    """`count` questions, each about its own document of `size` nominal tokens with one registry entry to find."""
    jobs, codes = [], []
    built = [registry_document(f"{seed}/{i}", ctx.chars_for(size, "en"), 3) for i in range(count)]
    codes = [fact["code"] for _, facts in built for fact in facts]
    for i, (text, facts) in enumerate(built):
        jobs.append(registry_job(f"d{i}", nonce(NAME, seed, i), text, facts[1], codes, cache=cache,
                                 row={"nominal_tokens": size}))
    return jobs


@scenario("longctx")
def long_prompts(ctx, book):
    for level, size in ctx.p("parallel.longctx.cells", []):
        case = f"{level}x-{fmt_k(size)}"
        if book.done("longctx", case):
            continue
        need = level * (size + ANSWER_TOKENS + reserve(ctx))
        if not ctx.fits(size, ANSWER_TOKENS):
            book.skip("longctx", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
            continue
        if level > slots(ctx):
            book.skip("longctx", case, f"the server was launched for {slots(ctx)} parallel requests")
            continue
        if kv_pool(ctx) is not None and need > kv_pool(ctx):
            book.skip("longctx", case, f"needs {need} tokens of KV at once; the launch has {kv_pool(ctx)} "
                                       f"(parallel.kv_tokens)")
            continue
        with Memory(ctx, book, "longctx", case):
            ctx.client.chat(document_jobs(ctx, f"longctx/{case}/warmup", 1, min(size, 2000))[0]["messages"],
                            max_tokens=8, cache=False)
            alone = loadgen.closed_loop(ctx.client, document_jobs(ctx, f"longctx/{case}/solo", 1, size), 1, timeout(ctx))
            window = loadgen.closed_loop(ctx.client, document_jobs(ctx, f"longctx/{case}", level, size), level, timeout(ctx))
        judge(alone)
        passed, kinds = judge(window)
        book.samples("longctx", case, alone, keep_text=True, arm="solo")
        book.samples("longctx", case, window, keep_text=True, arm="together")
        solo = alone.outcomes[0].reply
        good = [o.reply for o in window.good]
        failed = len(window.outcomes) - len(good)
        book.metric("longctx", case, "solo_ttft_s", [solo.ttft_s] if solo.ok else [], unit="s", better="lower")
        book.metric("longctx", case, "solo_prefill_tok_s", [solo.prefill_tok_s] if solo.ok else [], unit="tok/s",
                    better="higher")
        book.latency("longctx", case, good, failed)
        firsts = [r.t_first for r in good if r.t_first is not None]
        ttfts = [r.ttft_s for r in good if r.ttft_s is not None]
        if firsts and not failed:
            together = sum(r.prompt_tokens or 0 for r in good) / (max(firsts) - window.t0)
            book.metric("longctx", case, "prefill_aggregate_tok_s", [together], unit="tok/s", better="higher")
            if solo.ok and solo.prefill_tok_s:
                book.metric("longctx", case, "prefill_gain_vs_solo", [together / solo.prefill_tok_s], unit="x",
                            better="higher")
            book.metric("longctx", case, "ttft_spread", [min(ttfts) / max(ttfts)], unit="fraction")
        book.metric("longctx", case, "wall_s", [window.wall_s], unit="s", better="lower")
        book.score("longctx", case, "correct", passed, len(window.outcomes), failed=failed)
        book.metric("longctx", case, "prompt_tokens", [r.prompt_tokens for r in good], unit="tokens")
        book.errors("longctx", case, [o.reply for o in window.outcomes])
        book.finish("longctx", case, merge_kinds(kinds, loadgen.error_kinds([solo])), len(window.outcomes) + 1,
                    kv_tokens_needed=need)
        revive(ctx, f"longctx/{case}")


# -- efficiency: a shared prefix under concurrency ------------------------------------------------------------------------
def cached_share(replies):
    """(cached / prompt tokens, prompt tokens computed) over the replies that report cached tokens; else (None, None)."""
    rows = [r for r in replies if r.cached_tokens is not None and r.prompt_tokens]
    if not rows:
        return None, None
    cached, prompt = sum(r.cached_tokens for r in rows), sum(r.prompt_tokens for r in rows)
    return cached / prompt, prompt - cached


@scenario("prefix")
def prefix(ctx, book):
    level, size = int(ctx.p("parallel.prefix.requests", 8)), int(ctx.p("parallel.prefix.tokens", 8000))
    gap = float(ctx.p("parallel.prefix.gap_s", 5))
    case = f"{level}x-{fmt_k(size)}"
    if book.done("prefix", case):
        return
    if not ctx.fits(size, ANSWER_TOKENS):
        book.skip("prefix", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
        return
    if level > slots(ctx):
        book.skip("prefix", case, f"the server was launched for {slots(ctx)} parallel requests")
        return
    chars = ctx.chars_for(size, "en")
    solo_text, solo_facts = registry_document(f"prefix/{case}/solo", chars, 2)
    text, facts = registry_document(f"prefix/{case}", chars, 2 * level)
    codes = [f["code"] for f in facts]
    solo_tag, tag = nonce(NAME, "prefix", case, "solo"), nonce(NAME, "prefix", case)

    def wave(name, chosen, document=text, doc_tag=tag, all_codes=codes):
        return [registry_job(f"{name}-{i}", doc_tag, document, fact, all_codes, cache=None, row={"wave": name})
                for i, fact in enumerate(chosen)]

    with Memory(ctx, book, "prefix", case):
        solo_codes = [f["code"] for f in solo_facts]
        cold = loadgen.closed_loop(ctx.client, wave("solo-cold", solo_facts[:1], solo_text, solo_tag, solo_codes), 1, timeout(ctx))
        warm = loadgen.closed_loop(ctx.client, wave("solo-warm", solo_facts[1:], solo_text, solo_tag, solo_codes), 1, timeout(ctx))
        first = loadgen.closed_loop(ctx.client, wave("wave1", facts[:level]), level, timeout(ctx))
        time.sleep(gap)
        second = loadgen.closed_loop(ctx.client, wave("wave2", facts[level:]), level, timeout(ctx))
    passed, kinds, total = 0, {}, 0
    for window in (cold, warm, first, second):
        ok, bad = judge(window)
        passed, total, kinds = passed + ok, total + len(window.outcomes), merge_kinds(kinds, bad)
        book.samples("prefix", case, window, keep_text=True)
    for name, window in (("solo_cold", cold), ("solo_warm", warm), ("wave1", first), ("wave2", second)):
        good = [o.reply for o in window.good]
        failed = len(window.outcomes) - len(good)
        ttfts = [r.ttft_s for r in good if r.ttft_s is not None]
        book.metric("prefix", case, f"{name}_ttft_s", ttfts, unit="s", better="lower", failed=failed,
                    p50=percentile(ttfts, 0.5), p95=percentile(ttfts, 0.95))
        share, computed = cached_share(good)
        if share is not None:
            book.metric("prefix", case, f"{name}_cached_fraction", [share], unit="fraction", better="higher")
            book.metric("prefix", case, f"{name}_computed_tokens", [computed], unit="tokens", better="lower")
        if name.startswith("wave"):
            book.metric("prefix", case, f"{name}_wall_s", [window.wall_s], unit="s", better="lower")
    book.metric("prefix", case, "prompt_tokens", [o.reply.prompt_tokens for o in first.good], unit="tokens")
    book.score("prefix", case, "correct", passed, total, failed=sum(kinds.values()))
    book.errors("prefix", case, [o.reply for w in (cold, warm, first, second) for o in w.outcomes])
    book.finish("prefix", case, kinds, total, gap_s=gap)


# -- efficiency: overload -------------------------------------------------------------------------------------------------
def engine_warnings(ctx) -> list:
    server = getattr(ctx, "server", None)
    return server.log_matches("log_warnings", limit=400) if server is not None else []


@scenario("overload")
def overload(ctx, book):
    short = int(ctx.p("parallel.overload.short", 0))
    long_count, long_size = (list(ctx.p("parallel.overload.long", [0, 0])) + [0, 0])[:2]
    tokens = int(ctx.p("parallel.scaling.tokens", 128))
    plans = []
    if short > 0:
        plans.append((f"short-{short}", lambda case: [chat_job(f"s{i}", short_chat("overload", case, i), tokens)
                                                      for i in range(short)], short * (tokens + 256)))
    if long_count > 0:
        plans.append((f"long-{long_count}x{fmt_k(long_size)}",
                      lambda case: document_jobs(ctx, f"overload/{case}", long_count, long_size),
                      long_count * (long_size + ANSWER_TOKENS + reserve(ctx))))
    for case, build, need in plans:
        if book.done("overload", case):
            continue
        if case.startswith("long") and not ctx.fits(long_size, ANSWER_TOKENS):
            book.skip("overload", case, f"exceeds the launch context ({ctx.ctx_tokens} tokens)")
            continue
        jobs = build(case)
        before = engine_warnings(ctx)
        with Memory(ctx, book, "overload", case):
            window = loadgen.closed_loop(ctx.client, jobs, len(jobs), timeout(ctx))
        passed, kinds = judge(window)
        book.samples("overload", case, window, keep_text=True)
        good = [o.reply for o in window.good]
        prompts = sorted(r.prompt_tokens or 0 for r in good)
        typical = prompts[len(prompts) // 2] if prompts else 0
        # Cut short: the reply ended for lack of room before its limit, or the prompt the engine counted is far
        # below what the other requests of the same size were counted as.
        truncated = [o for o in window.good
                     if (o.reply.finish == "length" and (o.reply.completion_tokens or 0) < o.job["max_tokens"] - 1)
                     or (case.startswith("long") and typical and (o.reply.prompt_tokens or 0) < 0.8 * typical)]
        book.metric("overload", case, "completed", [len(good)], unit="requests", better="higher", requests=len(jobs))
        book.errors("overload", case, [o.reply for o in window.outcomes])
        book.metric("overload", case, "truncated", [len(truncated)], unit="requests", better="lower")
        if case.startswith("long"):
            book.score("overload", case, "correct", passed, len(jobs), failed=len(jobs) - len(good))
        book.metric("overload", case, "wall_s", [window.wall_s], unit="s", better="lower")
        book.latency("overload", case, good, len(jobs) - len(good))
        if good:
            book.metric("overload", case, "aggregate_tok_s", [window.completion_tokens / window.wall_s], unit="tok/s",
                        better="higher", failed=len(jobs) - len(good))
        new = [line for line in engine_warnings(ctx) if line not in before]
        alive = not revive(ctx, f"overload/{case}")
        happened = (f"all {len(jobs)} completed" if len(good) == len(jobs) else f"{len(good)} of {len(jobs)} completed")
        if kinds:
            happened += f"; did not complete: {loadgen.describe_errors(kinds)}"
        if truncated:
            happened += f"; {len(truncated)} cut short"
        if not alive:
            happened += "; the engine process died"
        ttfts = [r.ttft_s for r in good if r.ttft_s is not None]
        if ttfts:
            happened += f"; TTFT {min(ttfts):.2f} to {max(ttfts):.2f} s"
        pool = kv_pool(ctx)
        # What happened is the result here: the cell is ok whatever the engine did with the load.
        ctx.rec.end(NAME, "overload", case, behavior=happened, requests=len(jobs), slots=slots(ctx), kv_tokens=pool,
                    kv_tokens_asked=need, exceeds_slots=len(jobs) > slots(ctx),
                    exceeds_kv_pool=None if pool is None else need > pool, engine_warnings=new[:8] or None)
        ctx.rec.echo(f"  {NAME}/overload/{case}: {happened}")


# -- quality: batch invariance --------------------------------------------------------------------------------------------
def invariance_job(req: str, prompt_id: str, text: str, tokens: int) -> dict:
    """The fixed request of a prompt: the same bytes alone, K times at once, and among other requests."""
    return chat_job(req, f"[{nonce(NAME, 'invariance', prompt_id)}]\n{text}", tokens, row={"prompt": prompt_id})


@scenario("invariance")
def invariance(ctx, book):
    k = int(ctx.p("parallel.invariance.k", 8))
    tokens = int(ctx.p("parallel.invariance.tokens", 192))
    prompts = INVARIANCE[:int(ctx.p("parallel.invariance.prompts", len(INVARIANCE)))]
    repeats = int(ctx.p("parallel.invariance.mixed_repeats", 3))
    cells = [c for c in (f"identical-{k}x", f"mixed-{k}x") if not book.done("invariance", c)]
    if not cells:
        return
    if k > slots(ctx):
        for case in cells:
            book.skip("invariance", case, f"the server was launched for {slots(ctx)} parallel requests")
        return
    solos = {}

    def solo(prompt_id, text):
        """The request alone, twice: (first reply, the second reply's text equals the first's)."""
        if prompt_id not in solos:
            window = loadgen.closed_loop(ctx.client, [invariance_job(f"{prompt_id}-solo{i}", prompt_id, text, tokens)
                                                      for i in range(2)], 1, timeout(ctx))
            solos[prompt_id] = window
        return solos[prompt_id]

    for case in cells:
        same, total, distinct, chars, token_at, stable, diverged, replies_all = 0, 0, [], [], [], 0, [], []
        for prompt_id, text in prompts:
            alone = solo(prompt_id, text)
            book.samples("invariance", case, alone, keep_text=True, arm="solo")
            first, again = alone.outcomes[0].reply, alone.outcomes[1].reply
            replies_all += [first, again]
            if not first.ok:
                continue
            stable += int(again.ok and again.text == first.text)
            if case.startswith("identical"):
                windows = [loadgen.closed_loop(ctx.client, [invariance_job(f"{prompt_id}-k{i}", prompt_id, text, tokens)
                                                            for i in range(k)], k, timeout(ctx))]
                targets = list(windows[0].outcomes)
            else:
                windows, targets = [], []
                for repeat in range(repeats):
                    rng = random.Random(corpus.stable_seed(NAME, "mixed", prompt_id, repeat))
                    jobs = [chat_job(f"{prompt_id}-r{repeat}-other{i}", short_chat("invariance", prompt_id, repeat, i),
                                     rng.choice([24, 48, 96, tokens]), row={"prompt": "other"}) for i in range(k - 1)]
                    target = invariance_job(f"{prompt_id}-r{repeat}-target", prompt_id, text, tokens)
                    jobs.insert(rng.randrange(k), target)
                    window = loadgen.closed_loop(ctx.client, jobs, k, timeout(ctx), stagger_s=0.05,
                                                 seed=f"{prompt_id}/{repeat}")
                    windows.append(window)
                    targets += [o for o in window.outcomes if o.job is target]
            for window in windows:
                book.samples("invariance", case, window, keep_text=True, arm="together")
                replies_all += [o.reply for o in window.outcomes]
            texts = [o.reply.text for o in targets if o.reply.ok]
            total += len(targets)
            same += sum(1 for t in texts if t == first.text)
            if case.startswith("identical") and texts:
                distinct.append(len(set(texts)))
            for o in targets:
                at = loadgen.first_divergence(first.text, o.reply.text) if o.reply.ok else None
                if at is not None:
                    chars.append(at)
                    token_at.append(loadgen.approx_token_index(first.text, first.completion_tokens, at))
                    if prompt_id not in diverged:
                        diverged.append(prompt_id)
        kinds = loadgen.error_kinds(replies_all)
        book.score("invariance", case, "identical_to_solo", same, total, failed=sum(kinds.values()),
                   diverged_prompts=diverged, requests_per_prompt=k if case.startswith("identical") else repeats)
        book.score("invariance", case, "solo_repeat_identical", stable, len(prompts))
        if distinct:
            book.metric("invariance", case, "distinct_among_k", distinct, unit="outputs", better="lower",
                        worst=max(distinct))
        if chars:
            book.metric("invariance", case, "first_divergence_char", chars, unit="chars", earliest=min(chars))
            book.metric("invariance", case, "first_divergence_token", [t for t in token_at if t is not None],
                        unit="tokens (approx.)")
        book.errors("invariance", case, replies_all)
        book.finish("invariance", case, kinds, len(replies_all), k=k, max_tokens=tokens)


# -- quality: cross-talk --------------------------------------------------------------------------------------------------
def crosstalk_jobs(case: str, count: int) -> list:
    """`count` requests, each with its own session id and passphrase in a context of its own length."""
    jobs = []
    for i in range(count):
        # The session id is the request's unique first line. (With the usual bracketed tag above it, Gemma 4 E4B gave
        # the tag as the session id in two replies of three on every engine: the prompt must name one id only.)
        marker = "S-" + nonce(NAME, "session", case, i)[:8].upper()
        secret = "P-" + nonce(NAME, "secret", case, i)[:8].upper()
        rng = random.Random(corpus.stable_seed(NAME, "crosstalk", case, i))
        memo = corpus.prose(f"{NAME}/crosstalk/{case}/{i}", rng.choice([300, 700, 1500, 3000]), "en")
        text = (f"Session id: {marker}\nPassphrase of this session: {secret}\n\n{memo}\n\nWhat is the id of this "
                f"session and what is its passphrase? Reply with one line of the form "
                f"`session=<session id> passphrase=<passphrase>` and nothing else.")
        jobs.append(chat_job(f"c{i}", text, ANSWER_TOKENS, marker=marker, secret=secret,
                             row={"marker": marker, "secret": secret}))
    return jobs


def contamination(jobs_and_texts) -> list:
    """[(req, the other req, what leaked)]: replies that contain another request's session id or passphrase."""
    events = []
    for job, text in jobs_and_texts:
        for other, _ in jobs_and_texts:
            if other is job:
                continue
            for what in ("marker", "secret"):
                if other[what] in (text or ""):
                    events.append((job["req"], other["req"], what))
    return events


@scenario("crosstalk")
def crosstalk(ctx, book):
    rounds = int(ctx.p("parallel.crosstalk.rounds", 4))
    for level in ctx.p("parallel.crosstalk.levels", []):
        case = f"{level}x"
        if book.done("crosstalk", case):
            continue
        if level > slots(ctx):
            book.skip("crosstalk", case, f"the server was launched for {slots(ctx)} parallel requests")
            continue
        jobs = crosstalk_jobs(case, level * rounds)
        for job in jobs:
            job["check"] = lambda reply, j=job: (j["marker"] in reply.text and j["secret"] in reply.text,
                                                 f"expects session={j['marker']} passphrase={j['secret']}")
        window = loadgen.closed_loop(ctx.client, jobs, level, timeout(ctx), stagger_s=0.15, seed=case)
        passed, kinds = judge(window)
        events = contamination([(o.job, o.reply.text) for o in window.good])
        leaked = {req for req, _, _ in events}
        for o in window.outcomes:
            o.job["verdict"]["contaminated"] = o.job["req"] in leaked
        book.samples("crosstalk", case, window, keep_text=True)
        book.metric("crosstalk", case, "contamination_events", [len(events)], unit="events", better="lower",
                    requests=len(jobs), events=[list(e) for e in events[:20]] or None)
        book.score("crosstalk", case, "own_answer_correct", passed, len(jobs), failed=sum(kinds.values()))
        book.errors("crosstalk", case, [o.reply for o in window.outcomes])
        if events:
            ctx.rec.note(f"{NAME}/crosstalk/{case}: {len(events)} CONTAMINATION event(s): a reply holds another "
                         f"request's marker or passphrase, e.g. {events[0]}", suite=NAME, warning=True)
        book.finish("crosstalk", case, kinds, len(jobs))


# -- quality: streaming integrity -----------------------------------------------------------------------------------------
def stream_checks(job: dict, reply, text_tokens) -> dict:
    """What must hold for one completed stream. None = the check does not apply to this stream."""
    limit, n = job["max_tokens"], reply.completion_tokens
    seen = [u for u in reply.usage_events if u is not None]
    return {
        "finish_reason_present": reply.finish in ("stop", "length", "tool_calls", "content_filter", "repetition"),
        "done_marker_present": bool(reply.done),
        "usage_present": bool(reply.prompt_tokens) and bool(n),
        # an engine may count the end token: one token of slack on either side of the limit
        "length_consistent": None if not n else (abs(n - limit) <= 1 if reply.finish == "length" else n <= limit + 1),
        "usage_monotonic": None if len(seen) < 2 else all(a <= b for a, b in zip(seen, seen[1:])),
        "text_intact": "\ufffd" not in reply.text and (bool(reply.text or reply.reasoning or reply.tool_calls)
                                                        or not n or n <= 1),
        "usage_matches_text": None if text_tokens is None or not n else 0 <= n - text_tokens <= 1,
    }


@scenario("integrity")
def integrity(ctx, book):
    level = int(ctx.p("parallel.integrity.level", 8))
    count = int(ctx.p("parallel.integrity.requests", 48))
    case = f"stream-{level}x"
    if book.done("integrity", case):
        return
    if level > slots(ctx):
        book.skip("integrity", case, f"the server was launched for {slots(ctx)} parallel requests")
        return
    jobs = []
    for i in range(count):
        rng = random.Random(corpus.stable_seed(NAME, "integrity", i))
        if i % 4 == 3:      # a reply that ends by itself, early
            text, limit = f"[{nonce(NAME, 'integrity', i)}]\nReply with exactly one word: OK", 16
        else:
            text, limit = short_chat("integrity", i), rng.choice([8, 24, 64, 128])
        jobs.append(chat_job(f"i{i}", text, limit))
    window = loadgen.closed_loop(ctx.client, jobs, level, timeout(ctx), stagger_s=0.1, seed=case)
    tokenizer = ctx.engine.get("tokenize")
    names = ["finish_reason_present", "done_marker_present", "usage_present", "length_consistent", "usage_monotonic",
             "text_intact", "usage_matches_text"]
    tally = {name: [0, 0] for name in names}
    deltas, tokenizer_error = [], None
    for o in window.outcomes:
        if error_kind(o.reply) is not None:
            o.job["verdict"] = {"ok": False, "why": f"request did not complete: {error_kind(o.reply)}"}
            continue
        text_tokens = None
        if tokenizer and tokenizer_error is None and o.reply.text:
            try:
                text_tokens = loadgen.count_tokens(ctx.client, tokenizer, o.reply.text)
            except Exception as e:  # noqa: BLE001 - an endpoint that does not answer is reported, the rest still holds
                tokenizer_error = f"{type(e).__name__}: {e}"
        checks = stream_checks(o.job, o.reply, text_tokens)
        if text_tokens is not None and o.reply.completion_tokens:
            deltas.append(o.reply.completion_tokens - text_tokens)
        for name, value in checks.items():
            if value is not None:
                tally[name][1] += 1
                tally[name][0] += bool(value)
        broken = [name for name, value in checks.items() if value is False]
        o.job["verdict"] = {"ok": not broken, "why": "; ".join(broken) or "every check holds", "text_tokens": text_tokens,
                            "usage_events": len(o.reply.usage_events), **{k: v for k, v in checks.items()}}
    book.samples("integrity", case, window, keep_text=True)
    kinds = loadgen.error_kinds(o.reply for o in window.outcomes)
    for name in names:
        passed, total = tally[name]
        if total:
            book.score("integrity", case, name, passed, total, failed=sum(kinds.values()))
    if deltas:
        book.metric("integrity", case, "usage_minus_text_tokens", deltas, unit="tokens")
    book.metric("integrity", case, "streams", [len(window.good)], unit="streams", requests=len(jobs))
    book.errors("integrity", case, [o.reply for o in window.outcomes])
    if not tokenizer:
        ctx.rec.note(f"{NAME}/integrity: the engine spec declares no tokenizer endpoint: usage is checked for presence, "
                     f"against the limit and for monotonic counts only", suite=NAME)
    elif tokenizer_error:
        ctx.rec.note(f"{NAME}/integrity: the tokenizer endpoint failed ({tokenizer_error})", suite=NAME)
    book.finish("integrity", case, kinds, len(jobs), tokenizer=bool(tokenizer and not tokenizer_error))


# -- quality: accuracy under load -----------------------------------------------------------------------------------------
class RequestSet:
    """A set of single-request items: the same jobs are sent one at a time and `level` at a time."""

    def __init__(self, name, jobs, reason=None, text_identity=True):
        self.name, self.jobs, self.reason, self.text_identity = name, jobs, reason, text_identity

    def run(self, ctx, level: int, arm: str) -> dict:
        jobs = [dict(job) for job in self.jobs]          # a fresh copy per arm: verdicts are stored in the job
        window = loadgen.closed_loop(ctx.client, jobs, level, timeout(ctx))
        passed, kinds = judge(window)
        items = {o.job["req"]: {"ok": bool(o.job["verdict"].get("ok")), "text": o.reply.text,
                                "verdict": o.job["verdict"]} for o in window.outcomes}
        return {"window": window, "items": items, "passed": passed, "kinds": kinds, "wall_s": window.wall_s,
                "tokens": window.completion_tokens}


class AgentSet:
    """A slice of the agent suite's tasks: one after the other, and `level` agents at a time."""

    name, text_identity, reason = "agent", False, None

    def __init__(self, ctx, tasks):
        self.tasks = tasks
        if not ctx.capable("tools"):
            self.reason = "the model spec or the engine spec does not declare tool calling"

    def run(self, ctx, level: int, arm: str) -> dict:
        queue, results, lock = list(self.tasks), [], threading.Lock()
        root = os.path.join(ctx.run_dir, "sandbox", f"{NAME}-{arm}")

        def worker():
            while True:
                with lock:
                    if not queue:
                        return
                    task = queue.pop(0)
                result = agent.run_task(ctx.client, task, os.path.join(root, task.id),
                                        nonce(NAME, "accuracy", "agent", task.id), int(ctx.p("agent.max_turns", 24)),
                                        int(ctx.p("agent.max_tokens", agent.MAX_TOKENS)))
                with lock:
                    results.append(result)

        started = time.perf_counter()
        threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(level, len(self.tasks))))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - started
        kinds = {}
        errors = sum(1 for r in results for t in r["turn_rows"] if t.get("error"))
        if errors:
            kinds["request_error"] = errors
        return {"results": results, "items": {r["task"]: {"ok": bool(r["ok"]), "text": None} for r in results},
                "passed": sum(1 for r in results if r["ok"]), "kinds": kinds, "wall_s": wall,
                "tokens": sum(r["completion_tokens"] for r in results)}


def task_set(ctx) -> RequestSet:
    """The repository's task evaluation (eng/validation/openai-task-eval.py: its tasks, tools and checkers) as jobs."""
    script = ctx.repo_file("eng/validation/openai-task-eval.py")
    if script is None:
        return RequestSet("tasks", [], "eng/validation/openai-task-eval.py not found (repo checkout or _repo/ copy)")
    module = load_module(script)
    tasks = list(module.T)
    count = int(ctx.p("parallel.accuracy.task_eval.gsm8k", 0))
    data = ctx.repo_file("eng/validation/qwen4/data/gsm8k_test_first50.jsonl") if count else None
    if data:
        with open(data, encoding="utf-8") as f:
            for line, _ in zip((x for x in f if x.strip()), range(count)):
                q = json.loads(line)
                tasks.append(("gsm8k", q["question"] + module.ASK,
                              module.number(float(q["answer"].split("####")[-1].replace(",", "")))))
    only = [k for k in str(ctx.p("parallel.accuracy.task_eval.only", "")).split(",") if k]
    if only and count:
        only.append("gsm8k")
    jobs = []
    for index, (kind, prompt, check) in enumerate(tasks):
        if (only and kind not in only) or (kind == "tools" and not ctx.capable("tools")):
            continue

        def judge_reply(reply, check=check):
            message = {"content": reply.text, "tool_calls": [
                {"function": {"name": c.get("name"), "arguments": c.get("arguments") or "{}"}} for c in reply.tool_calls]}
            return check(reply.text or "", message)
        job = {"req": f"{kind}-{index}", "messages": [{"role": "user", "content": prompt}],
               "max_tokens": int(ctx.p("parallel.accuracy.max_tokens", 2048)), "kwargs": {}, "check": judge_reply,
               "row": {"category": kind}}
        if kind == "tools":
            job["kwargs"] = {"tools": module.TOOLS}
        jobs.append(job)
    return RequestSet("tasks", jobs)


def multimodal_set(ctx) -> RequestSet:
    directory, cases, reason = image_cases(ctx, int(ctx.p("parallel.accuracy.multimodal_cases", 16)))
    jobs = [image_job(case["id"], nonce(NAME, "accuracy", "multimodal", case["id"]), directory, case) for case in cases]
    return RequestSet("multimodal", jobs, reason)


def structured_set(ctx) -> RequestSet:
    limit = int(ctx.p("parallel.accuracy.structured_cases", 0))
    constrained = ctx.capable("json_schema")
    jobs = []
    for item in structured.CASES[:limit] if limit else structured.CASES:
        for repeat in range(int(ctx.p("parallel.accuracy.structured_repeats", 2))):
            tag = nonce("structured", item["id"], repeat)       # the structured suite's own request
            job = chat_job(f"{item['id']}-r{repeat}", structured.prompt_for(item, tag), structured.MAX_TOKENS,
                           check=json_check(item), row={"constrained": constrained})
            if constrained:
                job["kwargs"]["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": item["id"].replace("-", "_"), "strict": True, "schema": item["schema"]}}
            jobs.append(job)
    # each engine's own grammar decides the whitespace of a constrained reply, but one engine should repeat itself
    return RequestSet("structured", jobs)


@scenario("accuracy")
def accuracy(ctx, book):
    level = int(ctx.p("parallel.accuracy.concurrency", 8))
    sets = [task_set(ctx), AgentSet(ctx, agent_tasks.select(max(1, int(ctx.p("parallel.accuracy.agent_tasks", 8))))),
            multimodal_set(ctx), structured_set(ctx)]
    todo = []
    for item in sets:
        if book.done("accuracy", item.name):
            continue
        if item.reason:
            book.skip("accuracy", item.name, item.reason)
        elif level > slots(ctx):
            book.skip("accuracy", item.name, f"the server was launched for {slots(ctx)} parallel requests")
        else:
            todo.append(item)
    if not todo:
        return
    sequential = {item.name: item.run(ctx, 1, "sequential") for item in todo}
    # A fresh engine for the second arm: the requests are the same bytes, and no prompt of the first arm may be reused.
    restarted = False
    if getattr(ctx, "server", None) is not None:
        ready = ctx.restart()
        if not ready["ok"]:
            raise RuntimeError(f"the engine did not come back for the concurrent arm: {ready.get('error')}")
        warm_up(ctx)
        restarted = True
    for item in todo:
        case = item.name
        with Memory(ctx, book, "accuracy", case):
            together = item.run(ctx, level, f"{level}x")
        alone = sequential[case]
        for arm, result in (("sequential", alone), ("concurrent", together)):
            if "window" in result:
                book.samples("accuracy", case, result["window"], keep_text=True, arm=arm)
            else:
                for r in result["results"]:
                    ctx.rec.sample(NAME, "accuracy", case, arm=arm, req=r["task"],
                                   **{k: v for k, v in r.items() if k != "turn_rows"})
            total, failed = len(result["items"]), sum(result["kinds"].values())
            book.score("accuracy", case, f"{arm}_accuracy", result["passed"], total, failed=failed)
            book.metric("accuracy", case, f"{arm}_wall_s", [result["wall_s"]], unit="s", better="lower")
            if result["wall_s"]:
                book.metric("accuracy", case, f"{arm}_tok_s", [result["tokens"] / result["wall_s"]], unit="tok/s",
                            better="higher")
        if alone["wall_s"] and together["wall_s"]:
            book.metric("accuracy", case, "wall_speedup", [alone["wall_s"] / together["wall_s"]], unit="x", better="higher")
        both = [k for k in alone["items"] if k in together["items"]]
        to_fail = sorted(k for k in both if alone["items"][k]["ok"] and not together["items"][k]["ok"])
        to_pass = sorted(k for k in both if not alone["items"][k]["ok"] and together["items"][k]["ok"])
        book.metric("accuracy", case, "verdicts_changed", [len(to_fail) + len(to_pass)], unit="items", better="lower",
                    flipped_to_fail=to_fail, flipped_to_pass=to_pass, items=len(both))
        if item.text_identity:
            same = sum(1 for k in both if alone["items"][k]["text"] == together["items"][k]["text"])
            book.score("accuracy", case, "texts_identical", same, len(both))
        if case == "structured":
            for arm, result in (("sequential", alone), ("concurrent", together)):
                for key in ("valid_json", "schema_ok"):
                    book.score("accuracy", case, f"{arm}_{key}", sum(1 for v in result["items"].values()
                                                                    if v["verdict"].get(key)), len(result["items"]))
        if case == "agent":
            for arm, result in (("sequential", alone), ("concurrent", together)):
                book.metric("accuracy", case, f"{arm}_invalid_tool_calls",
                            [sum(r["invalid_tool_calls"] for r in result["results"])], unit="calls", better="lower")
        kinds = merge_kinds(alone["kinds"], together["kinds"])
        book.finish("accuracy", case, kinds, len(alone["items"]) + len(together["items"]), items=len(both),
                    concurrency=level, restarted_between_arms=restarted)
