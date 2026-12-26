"""Tests of the parallel suite: the load generators and the error kinds against the stand-in engine (real HTTP), the
scorers and every scenario against a scripted client, and run.py --suites parallel with summarize.py end to end."""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import mock_engine  # noqa: E402
import run as driver  # noqa: E402
from evalcore import engines, loadgen, profiles, records  # noqa: E402
from evalcore.client import ChatClient, Reply  # noqa: E402
from suites import longctx, parallel  # noqa: E402
from test_suites import GOOD, FakeContext  # noqa: E402


# -- the stand-in engine, in this process -------------------------------------------------------------------------------
class Engine:
    def __enter__(self):
        mock_engine.Handler.delay = 0.004
        mock_engine.Handler.in_flight = mock_engine.Handler.max_in_flight = mock_engine.Handler.requests = 0
        self.server = mock_engine.Server(("127.0.0.1", 0), mock_engine.Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = ChatClient(f"http://127.0.0.1:{self.server.server_address[1]}", timeout=10)
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def stats(self):
        return self.client.get_json("/stats")


def job(req, text="hello", max_tokens=8):
    return {"req": req, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "kwargs": {}}


class LoadGeneratorTests(unittest.TestCase):
    def test_closed_loop_keeps_n_in_flight_and_sends_every_job_once(self):
        with Engine() as engine:
            jobs = [job(f"j{i}", f"request {i}") for i in range(12)]
            window = loadgen.closed_loop(engine.client, jobs, 4)
            self.assertEqual([o.job["req"] for o in window.outcomes], [f"j{i}" for i in range(12)])
            self.assertTrue(all(o.reply.ok and o.reply.done and o.reply.finish == "stop" for o in window.outcomes))
            self.assertEqual(window.in_flight_max, 4)
            self.assertEqual(engine.stats(), {"requests": 12, "max_in_flight": 4})
            self.assertEqual(sorted({o.client for o in window.outcomes}), [0, 1, 2, 3])
            self.assertEqual(len({o.reply.request_sha256 for o in window.outcomes}), 12)
            self.assertGreater(window.wall_s, 0)
            self.assertAlmostEqual(window.aggregate_tok_s, 12 * 8 / window.wall_s)
            one = loadgen.closed_loop(engine.client, jobs[:3], 1)
            self.assertEqual(one.in_flight_max, 1)

    def test_open_loop_follows_a_seeded_schedule(self):
        arrivals = loadgen.poisson_arrivals("t", 40.0, 10)
        self.assertEqual(arrivals, loadgen.poisson_arrivals("t", 40.0, 10))
        self.assertNotEqual(arrivals, loadgen.poisson_arrivals("u", 40.0, 10))
        self.assertEqual(arrivals, sorted(arrivals))
        with Engine() as engine:
            window = loadgen.open_loop(engine.client, [job(f"a{i}") for i in range(10)], arrivals)
            for o, at in zip(window.outcomes, arrivals):
                self.assertGreaterEqual(o.t_send, at - 1e-4)
                self.assertLess(o.lag_s, 0.25)
            self.assertEqual(engine.stats()["requests"], 10)
            with self.assertRaises(ValueError):
                loadgen.open_loop(engine.client, [job("x")], [])

    def test_failures_are_outcomes_with_a_kind_and_nothing_is_retried(self):
        with Engine() as engine:
            jobs = [job("ok"), job("busy", "<<mock:status=503>>"), job("refused", "<<mock:status=400>>"),
                    job("dropped", "<<mock:drop=2>>"), job("slow", "<<mock:sleep=3>>")]
            window = loadgen.closed_loop(engine.client, jobs, 5, timeout=0.5)
            kinds = {o.job["req"]: loadgen.error_kind(o.reply) for o in window.outcomes}
            self.assertEqual(kinds, {"ok": None, "busy": "http_503", "refused": "http_400", "dropped": "dropped_stream",
                                     "slow": "timeout"})
            self.assertEqual(engine.stats()["requests"], 5)                      # one attempt each
            self.assertEqual(loadgen.error_kinds(o.reply for o in window.outcomes),
                             {"dropped_stream": 1, "http_400": 1, "http_503": 1, "timeout": 1})
            self.assertEqual(len(window.good), 1)
            self.assertEqual(window.outcomes[3].reply.text, "mock reply")        # what arrived before the stream broke
            self.assertEqual(loadgen.count_tokens(engine.client, {"path": "/tokenize", "body": {"content": "{text}"},
                                                                 "count_key": "tokens"}, "one two three"), 3)
            self.assertIsNone(loadgen.count_tokens(engine.client, None, "one two"))
            port = engine.server.server_address[1]
        gone = loadgen.closed_loop(ChatClient(f"http://127.0.0.1:{port}", model="m", timeout=2), [job("x")], 1)
        self.assertEqual(loadgen.error_kind(gone.outcomes[0].reply), "connection")

    def test_statistics(self):
        self.assertAlmostEqual(loadgen.jain([5, 5, 5, 5]), 1.0)
        self.assertAlmostEqual(loadgen.jain([8, 0, 0, 0]), 0.25)
        self.assertIsNone(loadgen.jain([]))
        self.assertIsNone(loadgen.first_divergence("same", "same"))
        self.assertEqual(loadgen.first_divergence("abcdef", "abcxef"), 3)
        self.assertEqual(loadgen.first_divergence("abc", "abcdef"), 3)
        self.assertEqual(loadgen.approx_token_index("x" * 400, 100, 200), 50)
        silent = Reply()
        silent.usage = {"prompt_tokens": 5, "completion_tokens": 3}             # usage arrived, the end never did
        self.assertEqual(loadgen.error_kind(silent), "dropped_stream")
        silent.finish, silent.done = "stop", True
        self.assertIsNone(loadgen.error_kind(silent))
        broken = Reply()
        broken.http_status, broken.error = 200, loadgen.NO_USAGE
        self.assertEqual(loadgen.error_kind(broken), "dropped_stream")
        broken.error = '{"message": "slot unavailable"}'
        self.assertEqual(loadgen.error_kind(broken), "error_event")


# -- a scripted model -------------------------------------------------------------------------------------------------------
def answer(text="", prompt=100, completion=20, cached=None, calls=None, error=None, status=200, finish="stop",
           seconds=0.002, usage_events=None):
    r = Reply()
    r.t_start = time.perf_counter()
    time.sleep(seconds)
    r.t_first = time.perf_counter()
    time.sleep(seconds)
    r.t_last = r.t_end = time.perf_counter()
    r.text, r.error, r.http_status, r.tool_calls = text, error, status, calls or []
    if error is None:
        r.usage = {"prompt_tokens": prompt, "completion_tokens": completion}
        if cached is not None:
            r.usage["prompt_tokens_details"] = {"cached_tokens": cached}
        r.finish, r.done, r.usage_events = finish, True, usage_events or [completion]
    r.request_sha256 = "d" * 64
    return r


def user_text(messages) -> str:
    content = messages[-1]["content"]
    return content if isinstance(content, str) else " ".join(p.get("text", "") for p in content)


def perfect(messages, kwargs):
    """Answers every request of the suite right, from the prompt alone."""
    text, system = user_text(messages), messages[0]["content"] if messages[0]["role"] == "system" else ""
    badge = re.search(r"badge code of agent (.+?)\?", text)
    if badge:                                           # a registry question: the entry is in the system prompt
        found = re.search(re.escape(f"badge code of agent {badge.group(1)} is ") + r"(\d+)", system)
        return answer(found.group(1) if found else "unknown", prompt=len(system) // 4)
    vault = re.search(r"access code for the (\w+) vault\?", text)
    if vault:                                           # the long-context suite's retrieval question
        return answer(re.search(rf"access code for the {vault.group(1)} vault is (\d+)", text).group(1))
    session = re.search(r"Session id: (S-\w+)\nPassphrase of this session: (P-\w+)", text)
    if session:
        return answer(f"session={session.group(1)} passphrase={session.group(2)}")
    order = re.search(r"status of order (ORD-\w+)", text)
    if order and kwargs.get("tools"):
        return answer(calls=[{"id": "c1", "name": "lookup_order", "arguments": json.dumps({"order_id": order.group(1)})}],
                      finish="tool_calls")
    for case_id, value in GOOD.items():
        case = next(c for c in parallel.structured.CASES if c["id"] == case_id)
        if case["prompt"] in text:
            return answer(json.dumps(value, ensure_ascii=False))
    marker = re.search(r"contains only: (REF-\w+)", text)
    if marker:
        return answer(f"Two sentences. Really.\n{marker.group(1)}")
    limit = kwargs.get("max_tokens", 20)
    return answer("word " * 12, completion=limit, finish="length")


def context(directory, model=perfect, overrides=(), slots=8, kv_tokens=81920, **more):
    ctx = FakeContext(directory, model, overrides=["parallel.prefix.gap_s=0", *overrides], **more)
    ctx.serving = {"slots": slots, "ctx": 24576, "kv_tokens": kv_tokens}
    ctx.ctx_tokens = 24576
    ctx.args = type("Args", (), {"media_dir": os.path.join(directory, "no-media")})()
    ctx.want = lambda scenario: scenario in ctx.only if getattr(ctx, "only", None) else True
    return ctx


def metrics(ctx) -> dict:
    return {(r["scenario"], r["case"], r["metric"]): r for r in ctx.rows("metric") if r["suite"] == "parallel"}


def cells(ctx) -> dict:
    return {(r["scenario"], r["case"]): r for r in ctx.rows("cell") if r["suite"] == "parallel"}


class ScenarioTests(unittest.TestCase):
    def run_only(self, ctx, *scenarios):
        ctx.only = scenarios
        self.addCleanup(ctx.rec.close)
        parallel.run(ctx)
        return metrics(ctx), cells(ctx)

    def test_scaling_curve_and_skips(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d, slots=4, overrides=["parallel.scaling.levels=[1, 4, 8]"])
            m, c = self.run_only(ctx, "scaling")
            self.assertEqual(c[("scaling", "1x")]["status"], "ok")
            self.assertEqual(c[("scaling", "4x")]["status"], "ok")
            self.assertEqual(c[("scaling", "8x")]["status"], "skipped")
            self.assertIn("launched for 4 parallel requests", c[("scaling", "8x")]["reason"])
            self.assertEqual(m[("scaling", "4x", "aggregate_tok_s")]["n"], 2)                 # two windows
            self.assertEqual(m[("scaling", "4x", "in_flight_max")]["value"], 4)
            base, four = m[("scaling", "1x", "aggregate_tok_s")]["value"], m[("scaling", "4x", "aggregate_tok_s")]["value"]
            self.assertAlmostEqual(m[("scaling", "4x", "speedup_vs_1x")]["value"], four / base)
            self.assertAlmostEqual(m[("scaling", "4x", "scaling_efficiency")]["value"], four / base / 4)
            self.assertAlmostEqual(m[("scaling", "1x", "scaling_efficiency")]["value"], 1.0)
            self.assertEqual(m[("scaling", "4x", "errors")]["value"], 0)
            self.assertEqual(m[("scaling", "4x", "ttft_s")]["n"], 16)                         # 2 windows x 8 requests
            self.assertIsNotNone(m[("scaling", "4x", "request_tok_s")]["p5"])
            self.assertGreater(m[("scaling", "4x", "jain_fairness")]["value"], 0.5)
            samples = [r for r in ctx.rows("sample") if r["scenario"] == "scaling"]
            self.assertEqual(len({(r["case"], r["window"], r["req"]) for r in samples}), len(samples))
            # every request has its own first line, and the bytes do not depend on the engine
            firsts = [messages[-1]["content"].splitlines()[0] for messages, _ in ctx.client.calls]
            self.assertEqual(len(set(firsts)), len(firsts))

    def test_a_failed_request_fails_the_cell_and_is_counted_by_kind(self):
        with tempfile.TemporaryDirectory() as d:
            seen = []

            def flaky(messages, kwargs):
                seen.append(1)
                if len(seen) % 5 == 0:
                    return answer(error="HTTP 503: busy", status=503)
                return perfect(messages, kwargs)
            ctx = context(d, flaky, overrides=["parallel.scaling.levels=[4]"])
            m, c = self.run_only(ctx, "scaling")
            self.assertEqual(c[("scaling", "4x")]["status"], "failed")
            self.assertIn("http_503", c[("scaling", "4x")]["reason"])
            self.assertGreater(m[("scaling", "4x", "errors")]["kinds"]["http_503"], 0)
            self.assertEqual(len(seen), 2 + 4 + 2 * 8)                                        # nothing was sent twice

    def test_mix_scores_every_kind_and_reports_the_slowdown(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d)
            m, c = self.run_only(ctx, "mix")
            self.assertEqual((c[("mix", "solo")]["status"], c[("mix", "8x")]["status"]), ("ok", "ok"))
            self.assertEqual(c[("mix", "8x")]["categories"], ["chat", "doc8k", "json", "rag2k", "tool"])   # no media here
            self.assertIn("no image question", c[("mix", "8x")]["notes"][0])
            for case in ("solo", "8x"):
                self.assertEqual((m[("mix", case, "pass")]["passed"], m[("mix", case, "pass")]["n"]), (8, 8))
                for kind, count in (("chat", 3), ("rag2k", 2), ("doc8k", 1), ("tool", 1), ("json", 1)):
                    self.assertEqual((m[("mix", case, f"pass.{kind}")]["passed"], m[("mix", case, f"pass.{kind}")]["n"]),
                                     (count, count), (case, kind))
            self.assertIn(("mix", "8x", "slowdown.doc8k"), m)
            self.assertIn(("mix", "8x", "wall_speedup_vs_solo"), m)
            self.assertNotIn(("mix", "solo", "wall_speedup_vs_solo"), m)
            # a model that answers nothing right passes nothing, and the cell is still a measured cell
            wrong = context(os.path.join(d, "w"), lambda messages, kwargs: answer("I do not know."))
            os.makedirs(os.path.join(d, "w"), exist_ok=True)
            m, c = self.run_only(wrong, "mix")
            self.assertEqual((m[("mix", "8x", "pass")]["passed"], c[("mix", "8x")]["status"]), (0, "ok"))

    def test_tool_call_check(self):
        call = answer(calls=[{"id": "1", "name": "lookup_order", "arguments": '{"order_id": "ORD-1"}'}])
        self.assertTrue(parallel.check_tool_call(call, "lookup_order", "order_id", "ORD-1")[0])
        self.assertFalse(parallel.check_tool_call(call, "lookup_order", "order_id", "ORD-2")[0])
        self.assertFalse(parallel.check_tool_call(answer("ORD-1 is shipped"), "lookup_order", "order_id", "ORD-1")[0])
        bad = answer(calls=[{"id": "1", "name": "lookup_order", "arguments": '{"order_id": '}])
        self.assertIn("not JSON", parallel.check_tool_call(bad, "lookup_order", "order_id", "ORD-1")[1])

    def test_long_prompts_at_once(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d, overrides=["parallel.longctx.cells=[[4, 16000], [8, 16000], [4, 32000]]"])
            m, c = self.run_only(ctx, "longctx")
            self.assertEqual(c[("longctx", "4x-16k")]["status"], "ok")
            self.assertIn("tokens of KV at once", c[("longctx", "8x-16k")]["reason"])        # 8 x 17K > the 82K pool
            self.assertIn("exceeds the launch context", c[("longctx", "4x-32k")]["reason"])
            self.assertEqual((m[("longctx", "4x-16k", "correct")]["passed"], m[("longctx", "4x-16k", "correct")]["n"]), (4, 4))
            for name in ("solo_ttft_s", "ttft_s", "prefill_aggregate_tok_s", "prefill_gain_vs_solo", "ttft_spread", "wall_s"):
                self.assertIsNotNone(m[("longctx", "4x-16k", name)]["value"], name)
            documents = {messages[0]["content"] for messages, _ in ctx.client.calls if messages[0]["role"] == "system"}
            self.assertEqual(len(documents), 6)                                # warm-up, solo and four different documents

    def test_registry_is_seeded_and_scored_strictly(self):
        self.assertEqual(parallel.registry("s", 16), parallel.registry("s", 16))
        facts = parallel.registry("s", 16)
        self.assertEqual(len({f["name"] for f in facts}), 16)
        self.assertEqual(len({f["code"] for f in facts}), 16)
        text, planted = parallel.registry_document("doc", 20000, 6)
        self.assertTrue(all(f["line"] in text for f in planted))
        self.assertLess(abs(len(text) - 20000), 2500)
        check = parallel.check_code(planted[0], [f["code"] for f in planted])
        self.assertTrue(check(answer(f"The code is {planted[0]['code']}."))[0])
        self.assertFalse(check(answer(f"{planted[0]['code']} or {planted[1]['code']}"))[0])   # naming another code fails
        self.assertFalse(check(answer(planted[1]["code"]))[0])

    def test_shared_prefix_waves(self):
        with tempfile.TemporaryDirectory() as d:
            seen = {}

            def caching(messages, kwargs):
                reply = perfect(messages, kwargs)
                document = messages[0]["content"]
                tokens = len(document) // 4
                reply.usage = {"prompt_tokens": tokens + 20, "completion_tokens": 4,
                               "prompt_tokens_details": {"cached_tokens": tokens if seen.get(document) else 0}}
                seen[document] = True
                return reply
            ctx = context(d, caching)
            m, c = self.run_only(ctx, "prefix")
            case = "8x-4k"
            self.assertEqual(c[("prefix", case)]["status"], "ok")
            self.assertEqual((m[("prefix", case, "correct")]["passed"], m[("prefix", case, "correct")]["n"]), (18, 18))
            self.assertEqual(m[("prefix", case, "solo_cold_cached_fraction")]["value"], 0)
            self.assertGreater(m[("prefix", case, "solo_warm_cached_fraction")]["value"], 0.9)
            self.assertGreater(m[("prefix", case, "wave2_cached_fraction")]["value"], 0.9)
            self.assertLess(m[("prefix", case, "wave2_computed_tokens")]["value"], m[("prefix", case, "wave1_computed_tokens")]["value"] + 1)
            self.assertEqual(m[("prefix", case, "wave1_ttft_s")]["n"], 8)
            waves = [messages for messages, _ in ctx.client.calls if messages[0]["role"] == "system"]
            self.assertEqual(len({w[0]["content"] for w in waves}), 2)           # the solo document and the shared one
            self.assertEqual(len({w[1]["content"] for w in waves}), 18)          # every request has its own last line
            self.assertTrue(all("cache" not in kwargs for messages, kwargs in ctx.client.calls
                                if messages[0]["role"] == "system"))             # reuse is what this cell measures

    def test_overload_reports_what_happened(self):
        with tempfile.TemporaryDirectory() as d:
            count = []

            def busy(messages, kwargs):
                count.append(1)
                if len(count) > 2 and len(count) % 3 == 0:
                    return answer(error="HTTP 503: no slot", status=503)
                if len(count) % 7 == 0:
                    return answer("cut", completion=5, finish="length")          # ended before its limit: cut short
                return perfect(messages, kwargs)
            ctx = context(d, busy, overrides=["parallel.overload.short=12", "parallel.overload.long=[6, 16000]"])
            m, c = self.run_only(ctx, "overload")
            short = c[("overload", "short-12")]
            self.assertEqual(short["status"], "ok")                              # a result, never a failed cell
            self.assertIn("of 12 completed", short["behavior"])
            self.assertIn("http_503", short["behavior"])
            self.assertTrue(short["exceeds_slots"])
            self.assertGreater(m[("overload", "short-12", "errors")]["kinds"]["http_503"], 0)
            self.assertGreater(m[("overload", "short-12", "truncated")]["value"], 0)
            long_cell = c[("overload", "long-6x16k")]
            self.assertTrue(long_cell["exceeds_kv_pool"])
            self.assertEqual(long_cell["kv_tokens"], 81920)
            self.assertEqual(m[("overload", "long-6x16k", "completed")]["requests"], 6)

    def test_batch_invariance_is_reported_never_failed(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d)
            m, c = self.run_only(ctx, "invariance")
            for case in ("identical-8x", "mixed-8x"):
                self.assertEqual(c[("invariance", case)]["status"], "ok")
                self.assertEqual(m[("invariance", case, "identical_to_solo")]["value"], 1.0)
                self.assertEqual(m[("invariance", case, "solo_repeat_identical")]["passed"], 2)
                self.assertNotIn(("invariance", case, "first_divergence_char"), m)
            self.assertEqual(m[("invariance", "identical-8x", "identical_to_solo")]["n"], 16)   # 2 prompts x K
            self.assertEqual(m[("invariance", "mixed-8x", "identical_to_solo")]["n"], 4)        # 2 prompts x 2 waves
            self.assertEqual(m[("invariance", "identical-8x", "distinct_among_k")]["worst"], 1)

            flight = {"now": 0, "lock": threading.Lock()}

            def batch_sensitive(messages, kwargs):
                with flight["lock"]:
                    flight["now"] += 1
                    crowded = flight["now"] > 1
                time.sleep(0.01)
                with flight["lock"]:
                    flight["now"] -= 1
                return answer("The clock ticks " + ("steadily" if crowded else "evenly") + " all day long.", completion=10)
            os.makedirs(os.path.join(d, "b"))
            other = context(os.path.join(d, "b"), batch_sensitive)
            m, c = self.run_only(other, "invariance")
            self.assertEqual(c[("invariance", "identical-8x")]["status"], "ok")
            self.assertLess(m[("invariance", "identical-8x", "identical_to_solo")]["value"], 1.0)
            self.assertEqual(m[("invariance", "identical-8x", "first_divergence_char")]["min"], 16)
            self.assertEqual(m[("invariance", "identical-8x", "first_divergence_token")]["min"], 4)   # 16 of 41 chars, 10 tokens
            self.assertEqual(m[("invariance", "identical-8x", "solo_repeat_identical")]["passed"], 2)
            self.assertEqual(sorted(m[("invariance", "identical-8x", "identical_to_solo")]["diverged_prompts"]), ["code", "prose"])
            # the K identical requests are the same bytes as the request alone
            targets = [json.dumps(messages) for messages, _ in ctx.client.calls
                       if "mechanical clock" in user_text(messages)]
            self.assertEqual(len(set(targets)), 1)
            self.assertEqual(len(targets), 2 + 8 + 2)                                # alone twice, K at once, 2 mixed waves

    def test_crosstalk_counts_contamination(self):
        jobs = parallel.crosstalk_jobs("8x", 24)
        self.assertEqual(len({j["marker"] for j in jobs} | {j["secret"] for j in jobs}), 48)
        self.assertEqual(jobs, parallel.crosstalk_jobs("8x", 24)[:24])
        clean = [(j, f"session={j['marker']} passphrase={j['secret']}") for j in jobs]
        self.assertEqual(parallel.contamination(clean), [])
        leaked = list(clean)
        leaked[3] = (jobs[3], f"session={jobs[3]['marker']} passphrase={jobs[5]['secret']}")
        self.assertEqual(parallel.contamination(leaked), [("c3", "c5", "secret")])
        leaked[3] = (jobs[3], f"session={jobs[7]['marker']} passphrase={jobs[3]['secret']}")
        self.assertEqual(parallel.contamination(leaked), [("c3", "c7", "marker")])
        firsts = [j["messages"][0]["content"].splitlines()[0] for j in jobs]      # the only id of a prompt, and unique
        self.assertEqual(firsts, [f"Session id: {j['marker']}" for j in jobs])
        self.assertTrue(all(j["messages"][0]["content"].count("S-") == 1 for j in jobs))
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d)
            m, c = self.run_only(ctx, "crosstalk")
            self.assertEqual(m[("crosstalk", "8x", "contamination_events")]["value"], 0)
            self.assertEqual(m[("crosstalk", "8x", "contamination_events")]["requests"], 24)
            self.assertEqual(m[("crosstalk", "8x", "own_answer_correct")]["passed"], 24)

            last = {"n": 0}

            def leaky(messages, kwargs):
                """An engine that sometimes hands a request the previous request's reply."""
                reply = perfect(messages, kwargs)
                previous, last["text"] = last.get("text"), reply.text
                last["n"] += 1
                if previous and last["n"] % 6 == 5:
                    reply.text = previous
                return reply
            os.makedirs(os.path.join(d, "l"))
            other = context(os.path.join(d, "l"), leaky)
            m, c = self.run_only(other, "crosstalk")
            self.assertGreater(m[("crosstalk", "8x", "contamination_events")]["value"], 0)
            self.assertLess(m[("crosstalk", "8x", "own_answer_correct")]["passed"], 24)
            self.assertEqual(c[("crosstalk", "8x")]["status"], "ok")
            self.assertTrue(any("CONTAMINATION" in r["text"] for r in other.rows("note")))
            self.assertTrue(any(r.get("contaminated") for r in other.rows("sample")))

    def test_stream_checks(self):
        good = answer("one two three", completion=3, usage_events=[1, 2, 3])
        checks = parallel.stream_checks({"max_tokens": 8}, good, 3)
        self.assertTrue(all(v for v in checks.values()), checks)
        self.assertTrue(parallel.stream_checks({"max_tokens": 8}, good, 2)["usage_matches_text"])    # the end token counted
        self.assertFalse(parallel.stream_checks({"max_tokens": 8}, good, 7)["usage_matches_text"])
        self.assertIsNone(parallel.stream_checks({"max_tokens": 8}, good, None)["usage_matches_text"])
        cut = answer("a b c d e f g h", completion=8, finish="length")
        self.assertTrue(parallel.stream_checks({"max_tokens": 8}, cut, None)["length_consistent"])
        self.assertFalse(parallel.stream_checks({"max_tokens": 64}, cut, None)["length_consistent"])
        self.assertFalse(parallel.stream_checks({"max_tokens": 4}, answer("x", completion=9), None)["length_consistent"])
        self.assertIsNone(parallel.stream_checks({"max_tokens": 8}, answer("x", completion=1), None)["usage_monotonic"])
        self.assertFalse(parallel.stream_checks({"max_tokens": 8}, answer("x", completion=3, usage_events=[2, 1, 3]), None)["usage_monotonic"])
        no_end = answer("x y", completion=2)
        no_end.finish, no_end.done = None, False
        got = parallel.stream_checks({"max_tokens": 8}, no_end, None)
        self.assertEqual((got["finish_reason_present"], got["done_marker_present"]), (False, False))
        self.assertFalse(parallel.stream_checks({"max_tokens": 8}, answer("bro\ufffdken", completion=3), None)["text_intact"])
        self.assertFalse(parallel.stream_checks({"max_tokens": 8}, answer("", completion=5), None)["text_intact"])

    def test_integrity_cell(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d)
            m, c = self.run_only(ctx, "integrity")
            self.assertEqual(c[("integrity", "stream-8x")]["status"], "ok")
            self.assertFalse(c[("integrity", "stream-8x")]["tokenizer"])
            for name in ("finish_reason_present", "done_marker_present", "usage_present", "length_consistent", "text_intact"):
                self.assertEqual((m[("integrity", "stream-8x", name)]["passed"], m[("integrity", "stream-8x", name)]["n"]), (16, 16), name)
            self.assertNotIn(("integrity", "stream-8x", "usage_matches_text"), m)
            self.assertTrue(any("no tokenizer endpoint" in r["text"] for r in ctx.rows("note")))
            limits = {kwargs["max_tokens"] for _, kwargs in ctx.client.calls}
            self.assertGreater(len(limits), 2)                                  # streams of different lengths

    def test_accuracy_under_load_pairs_the_arms(self):
        with tempfile.TemporaryDirectory() as d:
            flight = {"now": 0, "lock": threading.Lock()}

            def load_sensitive(messages, kwargs):
                """Right alone; under load one structured case comes back as broken JSON."""
                with flight["lock"]:
                    flight["now"] += 1
                    crowded = flight["now"] > 1
                time.sleep(0.005)
                with flight["lock"]:
                    flight["now"] -= 1
                reply = perfect(messages, kwargs)
                if crowded and "Classify this support ticket" in user_text(messages):
                    reply.text = reply.text[:-1]
                return reply
            ctx = context(d, load_sensitive, capabilities=("json_schema",))
            ctx.restarts = []
            ctx.server = type("Server", (), {"alive": lambda self: True, "log_matches": lambda self, key, limit=60: []})()
            ctx.restart = lambda cold=False: ctx.restarts.append(1) or {"ok": True}
            m, c = self.run_only(ctx, "accuracy")
            self.assertEqual(c[("accuracy", "structured")]["status"], "ok")
            self.assertTrue(c[("accuracy", "structured")]["restarted_between_arms"])
            self.assertEqual(len(ctx.restarts), 1)
            self.assertEqual((m[("accuracy", "structured", "sequential_accuracy")]["passed"],
                              m[("accuracy", "structured", "sequential_accuracy")]["n"]), (10, 10))
            self.assertEqual(m[("accuracy", "structured", "concurrent_accuracy")]["passed"], 8)
            changed = m[("accuracy", "structured", "verdicts_changed")]
            self.assertEqual((changed["value"], changed["flipped_to_fail"], changed["flipped_to_pass"]),
                             (2, ["ticket-r0", "ticket-r1"], []))
            self.assertEqual(m[("accuracy", "structured", "texts_identical")]["passed"], 8)
            self.assertEqual(m[("accuracy", "structured", "concurrent_valid_json")]["passed"], 8)
            self.assertEqual(m[("accuracy", "structured", "sequential_schema_ok")]["passed"], 10)
            self.assertIn(("accuracy", "structured", "wall_speedup"), m)
            # the two arms sent the same bytes
            sent = [json.dumps([messages, {k: v for k, v in kwargs.items() if k != "timeout"}], sort_keys=True)
                    for messages, kwargs in ctx.client.calls if "JSON schema" in user_text(messages)]
            self.assertEqual(sorted(sent[:10]), sorted(sent[10:]))
            # what this context cannot run is skipped with the reason
            self.assertIn("openai-task-eval.py not found", c[("accuracy", "tasks")]["reason"])
            self.assertIn("tool calling", c[("accuracy", "agent")]["reason"])
            self.assertIn("vision", c[("accuracy", "multimodal")]["reason"])

    def test_task_set_wraps_the_repository_tasks(self):
        script = driver.repo_file("eng/validation/openai-task-eval.py")
        if script is None:
            self.skipTest("the repository's task evaluation is not here")
        with tempfile.TemporaryDirectory() as d:
            ctx = context(d, capabilities=("json_schema", "tools"))
            ctx.repo_file = driver.repo_file
            ctx.profile["parallel.accuracy.task_eval.only"] = "tools,format"
            ctx.profile["parallel.accuracy.task_eval.gsm8k"] = 3
            tasks = parallel.task_set(ctx)
            kinds = [j["row"]["category"] for j in tasks.jobs]
            self.assertEqual((kinds.count("tools"), kinds.count("format"), kinds.count("gsm8k")), (5, 5, 3))
            tool_job = next(j for j in tasks.jobs if "250 US dollars" in j["messages"][0]["content"])
            self.assertTrue(tool_job["kwargs"]["tools"])
            call = answer(calls=[{"id": "1", "name": "convert_currency",
                                  "arguments": json.dumps({"amount": 250, "from": "USD", "to": "JPY"})}])
            self.assertTrue(tool_job["check"](call)[0])
            self.assertFalse(tool_job["check"](answer("About 37,000 yen."))[0])
            ctx.capabilities = {"json_schema"}
            self.assertNotIn("tools", [j["row"]["category"] for j in parallel.task_set(ctx).jobs])

    def test_the_task_evaluation_reads_the_number_a_reply_ends_with(self):
        script = driver.repo_file("eng/validation/openai-task-eval.py")
        if script is None:
            self.skipTest("the repository's task evaluation is not here")
        spec = importlib.util.spec_from_file_location("task_eval", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for reply, want in ((r"So $$a + b = \boxed{17}$$", 17), ("## Final Answer\n\na = 5, b = 12, so a + b = 17\n\n**17**", 17),
                            ("**Final answer:**\n6633 + 2842 - 945 = 8530\n\n8530", 8530), ("The answer is 1,250.\n\nThat is 5 a day.", 1250),
                            ("5 + 7\n\n$12.50", 12.5), ("It takes 3 hours, or 180 minutes.", 180), ("None.", None)):
            self.assertEqual(module.last_number(reply), want, reply)


class LaunchTests(unittest.TestCase):
    def test_the_suite_gets_its_own_launch_only_when_it_runs_alone(self):
        def arm(engine, suites_selected, overrides=()):
            profile = profiles.build("quick")
            got = driver.resolve_arm("mac.example", engine, "gemma-4-e4b", "plain", None, profile, [], tempfile.gettempdir(), False,
                                     overrides=overrides, selected=suites_selected)
            return got, profile
        got, profile = arm("llamacpp", ["parallel"])
        self.assertEqual((profile["parallel"], got["ctx_tokens"], got["variables"]["kv_tokens"]), (8, 24576, 81920))
        record = engines.serving_record(got["engine"], {**got["variables"], "model_file": "m.gguf", "mmproj_file": "p.gguf",
                                                        "llama_bin": "/bin"}, got["extra_args"])
        self.assertEqual(record["args"], {"-c": "81920", "-np": "8", "-kvu": True, "--kv-unified-per-slot": "24576"})
        self.assertEqual((record["slots"], record["ctx"], record["kv_tokens"]), (8, 24576, 81920))
        got, profile = arm("tensorsharp", ["parallel"], overrides=["parallel.slots=16", "parallel.kv_tokens=131072"])
        record = engines.serving_record(got["engine"], {**got["variables"], "model_file": "m.gguf", "mmproj_file": "p.gguf"},
                                        got["extra_args"])
        self.assertEqual(record["env"], {"TS_SCHED_MAX_RUNNING_SEQS": "16", "TS_SCHED_NUM_BLOCKS": "512"})
        self.assertEqual(record["args"], {"--max-context": "24576"})
        # beside other suites, and for every other suite, the launch is what it was
        for selected in (["speed"], ["speed", "parallel"], None):
            got, profile = arm("llamacpp", selected)
            self.assertEqual((profile["parallel"], got["ctx_tokens"]), (4, 16384))
            self.assertNotIn("kv_tokens", got["variables"])
            command = engines.expand(got["engine"]["launch"]["cmd"], {**got["variables"], "port": 1, "llama_bin": "/bin"})
            self.assertEqual(command[command.index("-c"):command.index("-c") + 5], ["-c", "16384", "-np", "4", "-kvu"])
            self.assertNotIn("--kv-unified-per-slot", command)
            ts, _ = arm("tensorsharp", selected)
            env = engines.expand_env(ts["engine"]["launch"]["env"], {**ts["variables"], "run_dir": "r", "launch": 1})
            self.assertFalse([k for k in env if k.startswith("TS_SCHED")])

    def test_a_stopped_launch_leaves_no_scratch_state(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir, outside = os.path.join(d, "run"), os.path.join(d, "elsewhere")
            spec = {"launch": {"cmd": [sys.executable, os.path.join(HERE, "mock_engine.py"), "--port", "{port}"],
                               "mkdirs": ["{run_dir}/state/cache/{launch}", "{run_dir}/logs"],
                               "cleanup": ["{run_dir}/state/cache/{launch}", "{outside}", "{run_dir}/absent", "{unset}/x"]},
                    "ready": {"path": "/health", "timeout_s": 30}, "stop": {"grace_s": 5}}
            os.makedirs(outside)
            server = engines.Server(spec, {"outside": outside}, run_dir, echo=lambda *a: None)
            self.assertTrue(server.start()["ok"])
            checkpoint = os.path.join(run_dir, "state", "cache", "1", "big.ckpt")
            with open(checkpoint, "w") as f:
                f.write("x")
            server.stop()
            self.assertFalse(os.path.exists(os.path.dirname(checkpoint)))      # the stopped launch's own scratch
            self.assertTrue(os.path.isdir(os.path.join(run_dir, "logs")))      # what is not listed stays
            self.assertTrue(os.path.isdir(outside))                            # nothing outside the run directory
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "server-1.log")))

    def test_a_model_spec_can_size_the_launch(self):
        with tempfile.TemporaryDirectory() as d:
            spec = engines.load_json(os.path.join(ROOT, "specs", "models", "gemma-4-e4b.json"))
            spec.setdefault("machines", {}).setdefault("mac", {})["profile"] = {"parallel.kv_tokens": 49152, "parallel.slots": 4}
            path = os.path.join(d, "model.json")
            with open(path, "w") as f:
                json.dump(spec, f)
            profile = profiles.build("quick")
            got = driver.resolve_arm("mac.example", "llamacpp", path, "plain", None, profile, [], d, False, selected=["parallel"])
            self.assertEqual((got["variables"]["kv_tokens"], got["variables"]["parallel"]), (49152, 4))
            profile = profiles.build("quick")
            got = driver.resolve_arm("mac.example", "llamacpp", path, "plain", None, profile, [], d, False,
                                     overrides=["parallel.kv_tokens=65536"], selected=["parallel"])
            self.assertEqual(got["variables"]["kv_tokens"], 65536)               # --set wins over the spec


class DriverTests(unittest.TestCase):
    def test_parallel_suite_end_to_end_against_the_stand_in_engine(self):
        with tempfile.TemporaryDirectory() as d:
            engine = {"engine": "mock",
                      "launch": {"cmd": [sys.executable, os.path.join(HERE, "mock_engine.py"), "--port", "{port}", "--delay-ms", "1"],
                                 "env": {"MOCK_SLOTS": {"if": "kv_tokens", "value": "{parallel}"}}},
                      "ready": {"path": "/health", "timeout_s": 30}, "stop": {"grace_s": 5},
                      "version": {"v": {"cmd": [sys.executable, "-c", "print('mock-1')"]}},
                      "request": {"no_think": {"think": False}, "no_cache": {"cache_prompt": False}},
                      "capabilities": {"tools": True, "vision": True, "json_schema": True},
                      "serving": {"args": ["--port"], "env": ["MOCK_SLOTS"]},
                      "tokenize": {"path": "/tokenize", "body": {"content": "{text}"}, "count_key": "tokens"}}
            model = {"model": "mock-model", "family": "mock", "ctx": 65536, "capabilities": {"tools": True, "vision": True},
                     "files": {}, "engines": {"mock": {"args": [], "variants": {"plain": [], "spec": []}}}}
            machine = {"machine": "test", "models_root": [], "backend": {"mock": "cpu"}, "engines": {"mock": {"vars": {}}}}
            paths = {}
            for name, value in (("engine", engine), ("model", model), ("machine", machine)):
                paths[name] = os.path.join(d, name + ".json")
                with open(paths[name], "w") as f:
                    json.dump(value, f)
            out = os.path.join(d, "r.jsonl")
            small = ["--set", "parallel.accuracy.agent_tasks=2", "--set", "parallel.accuracy.multimodal_cases=2",
                     "--set", "parallel.overload.long=[3, 16000]", "--set", "parallel.open_loop.rates=[20, 60]"]

            def run(*extra):
                command = [sys.executable, os.path.join(ROOT, "run.py"), "--machine", paths["machine"], "--engine", paths["engine"],
                           "--model", paths["model"], "--quick", "--suites", "parallel", "--out", out, *small, *extra]
                return subprocess.run(command, capture_output=True, text=True, timeout=900)
            done = run()
            self.assertIn(done.returncode, (0, 1), done.stdout[-3000:] + done.stderr[-3000:])
            rows = list(records.read_rows(out))
            found = {(r["scenario"], r["case"]): r for r in rows if r["kind"] == "cell" and r["suite"] == "parallel"}
            self.assertEqual([k for k in found if k[0] == "_suite"], [], found.get(("_suite", "_error")))
            for cell in (("scaling", "1x"), ("scaling", "4x"), ("scaling", "8x"), ("open_loop", "20rps"), ("mix", "solo"),
                         ("mix", "8x"), ("longctx", "4x-16k"), ("prefix", "8x-4k"), ("invariance", "identical-8x"),
                         ("invariance", "mixed-8x"), ("crosstalk", "8x"), ("integrity", "stream-8x"),
                         ("accuracy", "structured"), ("overload", "short-32"), ("overload", "long-3x16k")):
                self.assertEqual(found.get(cell, {}).get("status"), "ok", (cell, found.get(cell)))
            self.assertIn(found[("accuracy", "tasks")]["status"], ("ok", "skipped"))     # ok where the repository is
            self.assertEqual(found[("accuracy", "agent")]["status"], "ok")
            serving = {json.dumps(r.get("serving"), sort_keys=True) for r in rows}
            self.assertEqual(len(serving), 1)                                            # every row carries it
            record = json.loads(serving.pop())
            self.assertEqual((record["slots"], record["ctx"], record["kv_tokens"], record["env"]),
                             (8, 24576, 81920, {"MOCK_SLOTS": "8"}))
            m = {(r["scenario"], r["case"], r["metric"]): r for r in rows if r["kind"] == "metric" and r["suite"] == "parallel"}
            self.assertEqual(m[("scaling", "8x", "in_flight_max")]["value"], 8)
            self.assertEqual(m[("crosstalk", "8x", "contamination_events")]["value"], 0)
            self.assertEqual(m[("invariance", "identical-8x", "identical_to_solo")]["value"], 1.0)
            check = m[("integrity", "stream-8x", "usage_matches_text")]                  # the mock's tokenizer endpoint
            self.assertEqual((check["passed"], check["n"]), (16, 16))
            self.assertIn(("scaling", "8x", "peak_rss_mib"), m)
            self.assertIn(("memory", "parallel", "peak", "rss_mib"),
                          {(r["suite"], r["scenario"], r["case"], r["metric"]) for r in rows if r["kind"] == "metric"})
            self.assertEqual(found[("accuracy", "structured")]["restarted_between_arms"], True)
            self.assertEqual(len([r for r in rows if r["kind"] == "run"]), 1)

            before = len(rows)                                                            # a rerun measures nothing again
            again = run()
            self.assertIn(again.returncode, (0, 1), again.stderr[-2000:])
            self.assertEqual([r for r in list(records.read_rows(out))[before:] if r["kind"] == "sample"], [])

            spec = run("--variant", "spec", "--scenarios", "scaling")                     # speculation under concurrency
            self.assertEqual(spec.returncode, 0, spec.stderr[-2000:])
            report = subprocess.run([sys.executable, os.path.join(ROOT, "summarize.py"), out], capture_output=True, text=True)
            self.assertEqual(report.returncode, 0, report.stderr)
            for text in ("### parallel: how each engine was launched for concurrent requests", "MOCK_SLOTS=8",
                         "### parallel: scaling curve", "### parallel: a realistic mix", "### parallel: overload",
                         "### parallel: quality under load", "### parallel: longctx", "### parallel: prefix",
                         "### parallel: open_loop", "cross-talk (8x)", "batch invariance, K identical requests at once",
                         "mock / spec / cpu vs plain, scaling 8x", "same text 32/32 requests",
                         "accuracy, structured: one at a time -> 8 at a time"):
                self.assertIn(text, report.stdout)
            self.assertNotIn("### parallel: scaling\n", report.stdout)                   # the plain cell table: --detail
            detail = subprocess.run([sys.executable, os.path.join(ROOT, "summarize.py"), out, "--detail"],
                                    capture_output=True, text=True)
            self.assertIn("### parallel: scaling\n", detail.stdout)

    def test_all_does_not_include_the_parallel_suite(self):
        import suites
        self.assertNotIn("parallel", suites.ORDER)
        self.assertIn("parallel", suites.KNOWN)


if __name__ == "__main__":
    unittest.main()
