"""Load generators for concurrent requests, and the statistics taken from them (standard library only).

A job is a dict: {"req": id unique within its cell, "messages": [...], "max_tokens": n, "kwargs": {extra arguments of
ChatClient.chat}, ...whatever the scenario needs to score the reply}. Every job has fixed bytes, whichever client sends
it and whenever, so every engine receives the same requests.

  closed_loop   `concurrency` clients; each takes the next job from the queue as soon as its previous reply has ended.
                The load is `concurrency` requests in flight until the queue runs dry.
  open_loop     job i is sent at a scheduled time after the start, whatever the state of the others (the arrivals of
                independent users). The schedule is given, e.g. poisson_arrivals(...): seeded, so it is the same for
                every engine.

Both return a Window: one Outcome per job in job order, the wall time from the first send to the last end, and the
largest number of requests that were in flight at once. A failed request is an outcome like any other: nothing is
retried, and error_kind() names what happened (http_503, timeout, dropped_stream, ...).

The client is one Python process with a thread per request in flight. It keeps up with a few thousand stream events a
second; `lag_s` (open loop) shows when it did not.
"""
from __future__ import annotations

import random
import threading
import time

from .client import Reply
from .corpus import stable_seed

NO_USAGE = "the server sent no usage block"


class Outcome:
    """One job and its reply. t_send / t_sched: seconds after the window started."""

    __slots__ = ("job", "reply", "client", "t_send", "t_sched")

    def __init__(self, job, reply, client, t_send, t_sched=None):
        self.job, self.reply, self.client, self.t_send, self.t_sched = job, reply, client, t_send, t_sched

    @property
    def lag_s(self):
        return None if self.t_sched is None else self.t_send - self.t_sched


class Window:
    def __init__(self, outcomes, t0, in_flight_max):
        self.outcomes, self.t0, self.in_flight_max = outcomes, t0, in_flight_max
        ends = [o.reply.t_end for o in outcomes if o.reply.t_end is not None]
        starts = [o.reply.t_start for o in outcomes if o.reply.t_start is not None]
        self.wall_s = (max(ends) - min(starts)) if ends and starts else 0.0

    @property
    def good(self) -> list:
        return [o for o in self.outcomes if error_kind(o.reply) is None]

    @property
    def bad(self) -> list:
        return [o for o in self.outcomes if error_kind(o.reply) is not None]

    @property
    def completion_tokens(self) -> int:
        return sum(o.reply.completion_tokens or 0 for o in self.good)

    @property
    def aggregate_tok_s(self):
        """All completion tokens of the completed requests / wall time of the window."""
        return self.completion_tokens / self.wall_s if self.wall_s > 0 and self.good else None


class _InFlight:
    def __init__(self):
        self.lock, self.now, self.peak = threading.Lock(), 0, 0

    def __enter__(self):
        with self.lock:
            self.now += 1
            self.peak = max(self.peak, self.now)

    def __exit__(self, *exc):
        with self.lock:
            self.now -= 1


def send(client, job: dict, timeout=None):
    try:
        return client.chat(job["messages"], max_tokens=job["max_tokens"], timeout=timeout, **job.get("kwargs", {}))
    except Exception as e:  # noqa: BLE001 - a request that could not be made is an outcome (kind "client"), not a crash
        reply = Reply()
        reply.error = f"{type(e).__name__}: {e}"
        reply.t_start = reply.t_end = time.perf_counter()
        return reply


def closed_loop(client, jobs, concurrency: int, timeout=None, stagger_s: float = 0.0, seed=None) -> Window:
    """`concurrency` clients work through `jobs` in order. stagger_s > 0 delays each client's first request by a seeded
    offset in [0, stagger_s), so the requests do not all enter the engine in the same step."""
    jobs = list(jobs)
    concurrency = max(1, min(int(concurrency), len(jobs) or 1))
    outcomes = [None] * len(jobs)
    lock, counter, flight, go = threading.Lock(), [0], _InFlight(), threading.Event()
    rng = random.Random(stable_seed("stagger", seed, concurrency))
    offsets = [rng.uniform(0.0, stagger_s) if stagger_s > 0 else 0.0 for _ in range(concurrency)]
    t0 = [0.0]

    def work(slot):
        go.wait()
        if offsets[slot]:
            time.sleep(offsets[slot])
        while True:
            with lock:
                index = counter[0]
                if index >= len(jobs):
                    return
                counter[0] += 1
            with flight:
                reply = send(client, jobs[index], timeout)
            outcomes[index] = Outcome(jobs[index], reply, slot, (reply.t_start or t0[0]) - t0[0])

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(concurrency)]
    for t in threads:
        t.start()
    t0[0] = time.perf_counter()
    go.set()
    for t in threads:
        t.join()
    return Window(outcomes, t0[0], flight.peak)


def open_loop(client, jobs, arrivals, timeout=None) -> Window:
    """Job i is sent `arrivals[i]` seconds after the start, in its own thread."""
    jobs = list(jobs)
    if len(arrivals) != len(jobs):
        raise ValueError("one arrival time per job")
    outcomes = [None] * len(jobs)
    flight, go, t0 = _InFlight(), threading.Event(), [0.0]

    def work(index):
        go.wait()
        wait = t0[0] + arrivals[index] - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        with flight:
            reply = send(client, jobs[index], timeout)
        outcomes[index] = Outcome(jobs[index], reply, index, (reply.t_start or t0[0]) - t0[0], arrivals[index])

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(len(jobs))]
    for t in threads:
        t.start()
    t0[0] = time.perf_counter()
    go.set()
    for t in threads:
        t.join()
    return Window(outcomes, t0[0], flight.peak)


def poisson_arrivals(seed, rate: float, count: int) -> list:
    """`count` arrival times (seconds) of a Poisson process of `rate` requests a second: exponential gaps from a
    generator seeded by `seed`, so the same schedule every time."""
    if rate <= 0:
        raise ValueError("rate must be positive")
    rng, now, out = random.Random(stable_seed("poisson", seed, rate, count)), 0.0, []
    for _ in range(count):
        now += rng.expovariate(rate)
        out.append(now)
    return out


# -- what happened to a request -----------------------------------------------------------------------------------------
def error_kind(reply):
    """None for a completed request, else a short name of the failure:

    http_<status>    the server answered with that status (http_503 busy, http_400 refused, http_500 ...)
    timeout          nothing arrived within the request timeout (before the reply or in the middle of it)
    connection       no HTTP response at all (refused, reset before the status line)
    dropped_stream   a 200 stream that ended without its finish reason and terminator, or broke while it was read
    error_event      a 200 stream that carried an error object
    no_usage         a complete stream without a usage block
    client           the request could not be built (e.g. the server lists no model)
    """
    if reply.error is None:
        # A stream can end early and still look complete to the reader when the engine sends usage in every chunk.
        return "dropped_stream" if (reply.finish is None and not reply.done) else None
    text = str(reply.error)
    name = text.split(":", 1)[0].strip()
    if "timed out" in text or name in ("TimeoutError", "timeout"):
        return "timeout"
    if reply.http_status is None:
        return "connection" if name.endswith("Error") or name in ("RemoteDisconnected", "BadStatusLine") else "client"
    if reply.http_status != 200:
        return f"http_{reply.http_status}"
    if text == NO_USAGE:
        return "no_usage" if reply.done else "dropped_stream"
    if text[:1] in "{\"[":
        return "error_event"
    return "dropped_stream"


def error_kinds(replies) -> dict:
    """{kind: count} over the replies that did not complete."""
    out = {}
    for reply in replies:
        kind = error_kind(reply)
        if kind:
            out[kind] = out.get(kind, 0) + 1
    return dict(sorted(out.items()))


def describe_errors(kinds: dict) -> str:
    return ", ".join(f"{kind}: {count}" for kind, count in kinds.items()) or "none"


# -- statistics -----------------------------------------------------------------------------------------------------------
def jain(values):
    """Jain's fairness index of positive numbers: (sum x)^2 / (n * sum x^2). 1 = every request got the same rate,
    1/n = one request got everything. None for an empty list."""
    numbers = [float(v) for v in values if v is not None]
    if not numbers:
        return None
    squares = sum(v * v for v in numbers)
    return (sum(numbers) ** 2) / (len(numbers) * squares) if squares > 0 else None


def first_divergence(a: str, b: str):
    """Index of the first character at which two texts differ (the length of the shorter one when it is a prefix of
    the other); None when they are equal."""
    if a == b:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def approx_token_index(text: str, completion_tokens, char_index):
    """About which token of a reply holds character `char_index`: the reply's own characters per token applied to the
    index (the client does not see token boundaries)."""
    if char_index is None or not completion_tokens or not text:
        return None
    return int(char_index * completion_tokens / len(text))


def count_tokens(client, spec: dict | None, text: str):
    """Tokens of `text` by the engine's own tokenizer endpoint, or None when the engine spec declares none.

    spec (the engine spec's "tokenize"): {"path": "/tokenize", "body": {... "{text}" and "{model}" placeholders ...},
    "count_key": "tokens"}; the count is the length of that key's list, or the key's number.
    """
    if not spec:
        return None

    def fill(value):
        if value == "{text}":
            return text
        if value == "{model}":
            return client.discover_model()
        return value
    reply = client.post_json(spec["path"], {k: fill(v) for k, v in (spec.get("body") or {}).items()})
    found = reply.get(spec.get("count_key", "tokens"))
    return len(found) if isinstance(found, list) else int(found) if found is not None else None
