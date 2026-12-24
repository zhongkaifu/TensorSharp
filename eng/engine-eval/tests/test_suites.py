"""Unit tests of the structured and quality suites and of summarize.py, against a scripted client (no model)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import summarize  # noqa: E402
from evalcore import profiles, records  # noqa: E402
from evalcore.client import Reply  # noqa: E402
from suites import longctx, quality, structured  # noqa: E402


def reply(text="", error=None, prompt=100, completion=20, cached=None, ttft=0.1, logprobs=None):
    r = Reply()
    r.text, r.error = text, error
    r.usage = {"prompt_tokens": prompt, "completion_tokens": completion}
    if cached is not None:
        r.usage["prompt_tokens_details"] = {"cached_tokens": cached}
    r.t_start, r.t_first, r.t_last, r.t_end = 0.0, ttft, ttft + 1.0, ttft + 1.0
    r.request_sha256 = "d" * 64
    r.logprobs = logprobs or []
    return r


class FakeClient:
    def __init__(self, answer):
        self.answer, self.calls, self.url = answer, [], "http://fake"

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.answer(messages, kwargs)


class FakeContext:
    def __init__(self, directory, answer, overrides=(), capabilities=("json_schema", "tools")):
        identity = {"machine": "m", "engine": "e", "variant": "plain", "backend": "b", "model": "x", "profile": "quick"}
        self.rec = records.Recorder(os.path.join(directory, "r.jsonl"), identity, echo=lambda *a: None)
        self.client = FakeClient(answer)
        self.profile = profiles.build("quick", overrides)
        self.capabilities = set(capabilities)
        self.run_dir, self.ctx_tokens, self.engine = directory, 16384, {"request": {}}
        self.path = os.path.join(directory, "r.jsonl")

    def p(self, key, default=None):
        return self.profile.get(key, default)

    def want(self, scenario):
        return True

    def capable(self, feature):
        return feature in self.capabilities

    def chars_for(self, tokens, lang="en"):
        return int(tokens * (4.6 if lang == "en" else 1.45))

    def fits(self, prompt_tokens, reply_tokens=0):
        return prompt_tokens + reply_tokens + 1024 <= self.ctx_tokens

    def repo_file(self, relative):
        return None

    def rows(self, kind=None):
        self.rec.file.flush()
        return [r for r in records.read_rows(self.path) if kind is None or r["kind"] == kind]


GOOD = {
    "order": {"id": "K-2291", "items": [{"name": "espresso cup", "qty": 2}, {"name": "kettle", "qty": 1},
                                        {"name": "paper filter", "qty": 12}], "total": 86.4, "currency": "EUR"},
    "people": {"people": [{"name": "Maria Oliveira", "age": 34, "city": "Porto"}, {"name": "Tom", "age": 27, "city": "Braga"},
                          {"name": "Yusuf Demir", "age": 50, "city": "Lisbon"}]},
    "event": {"title": "Design review", "date": "2027-01-12", "start": "14:30", "duration_minutes": 45,
              "attendees": ["ana@example.com", "raj@example.com"], "online": False},
    "ticket": {"category": "billing", "priority": "high", "needs_human": True, "summary": "Charged twice."},
    "config": {"server": {"host": "api.internal.example", "port": 8443, "tls": True},
               "limits": {"max_connections": 250, "timeout_s": 2.5}, "tags": ["blue", "canary", "eu-west"]},
    "primes": {"primes": [7, 11, 2, 13], "count": 4},
    "zh-invoice": {"invoice_no": "FP-20261203-0457", "buyer": "青石镇图书馆", "amount": 1860.5,
                   "items": [{"name": "铜壶", "quantity": 3}, {"name": "马灯", "quantity": 12}]},
    "table": {"rows": [{"region": "North", "units": 12, "amount": 340.5}, {"region": "South", "units": 7, "amount": 199.0},
                       {"region": "East", "units": 20, "amount": 512.25}, {"region": "West", "units": 3, "amount": 88.75}],
              "total": 1140.5},
    "steps": {"steps": ["7 x 12 = 84", "84 - 15 = 69", "69 / 3 = 23"], "answer": 23},
    "squares": {"squares": [{"n": n, "square": n * n, "even": n % 2 == 0} for n in range(1, 25)]},
}


class StructuredTests(unittest.TestCase):
    def test_validator(self):
        schema = structured.obj({"a": structured.I, "b": structured.arr(structured.S, minItems=1, maxItems=2),
                                 "c": {"type": "string", "enum": ["x", "y"]}, "d": {"type": "number", "minimum": 0, "maximum": 1}})
        self.assertEqual(structured.validate({"a": 1, "b": ["s"], "c": "x", "d": 0.5}, schema), [])
        for bad in ({"a": 1.5, "b": ["s"], "c": "x", "d": 0.5}, {"a": True, "b": ["s"], "c": "x", "d": 0.5},
                    {"a": 1, "b": [], "c": "x", "d": 0.5}, {"a": 1, "b": ["s", "t", "u"], "c": "x", "d": 0.5},
                    {"a": 1, "b": [3], "c": "x", "d": 0.5}, {"a": 1, "b": ["s"], "c": "z", "d": 0.5},
                    {"a": 1, "b": ["s"], "c": "x", "d": 2}, {"a": 1, "b": ["s"], "c": "x"},
                    {"a": 1, "b": ["s"], "c": "x", "d": 0.5, "e": 1}, [1]):
            self.assertTrue(structured.validate(bad, schema), bad)

    def test_every_case_has_a_passing_answer_and_rejects_wrong_ones(self):
        self.assertEqual({c["id"] for c in structured.CASES}, set(GOOD))
        for case in structured.CASES:
            good = GOOD[case["id"]]
            verdict = structured.judge(case, json.dumps(good, ensure_ascii=False))
            self.assertEqual((verdict["valid_json"], verdict["schema_ok"], verdict["correct"]), (True, True, True), case["id"])
            fenced = structured.judge(case, "```json\n" + json.dumps(good, ensure_ascii=False) + "\n```")
            self.assertTrue(fenced["correct"], case["id"])
            self.assertFalse(structured.judge(case, "Here you go: " + json.dumps(good))["valid_json"])
            empty = structured.judge(case, "{}")
            self.assertEqual((empty["valid_json"], empty["schema_ok"], empty["correct"]), (True, False, False), case["id"])
            self.assertIn(json.dumps(case["schema"], ensure_ascii=False), structured.prompt_for(case, "t"))
        wrong = dict(GOOD["primes"], primes=[7, 11, 13, 2])
        self.assertFalse(structured.judge(structured.CASES[5], json.dumps(wrong))["correct"])

    def test_run_records_both_arms(self):
        def answer(messages, kwargs):
            text = messages[0]["content"]
            case = next(c for c in structured.CASES if c["prompt"] in text)
            body = json.dumps(GOOD[case["id"]], ensure_ascii=False)
            return reply(body if kwargs.get("response_format") else "Sure! " + body)
        with tempfile.TemporaryDirectory() as d:
            ctx = FakeContext(d, answer, ["structured.cases=2", "structured.repeats=2"])
            structured.run(ctx)
            metrics = {(r["scenario"], r["case"], r["metric"]): r for r in ctx.rows("metric")}
            self.assertEqual(metrics[("constrained", "order", "correct")]["passed"], 2)
            self.assertEqual(metrics[("free", "order", "valid_json")]["passed"], 0)
            self.assertEqual(metrics[("summary", "constrained", "schema_ok")]["n"], 4)
            constrained = [c for c in ctx.client.calls if c[1].get("response_format")]
            self.assertEqual(len(constrained), 4)
            self.assertEqual(constrained[0][1]["response_format"]["json_schema"]["schema"], structured.CASES[0]["schema"])
            free = [c for c in ctx.client.calls if not c[1].get("response_format")]
            self.assertEqual(constrained[0][0], free[0][0])           # the same prompt in both arms
            ctx.rec.close()
            again = FakeContext(d, answer, ["structured.cases=2", "structured.repeats=2"])
            structured.run(again)
            self.assertEqual(again.client.calls, [])                    # resumed: nothing is sent again
            again.rec.close()


class QualityTests(unittest.TestCase):
    def test_greedy_and_determinism(self):
        state = {"n": 0}

        def answer(messages, kwargs):
            state["n"] += 1
            text = "same answer" if "clock" in messages[0]["content"] else f"answer {state['n'] % 2}"
            return reply(text, logprobs=[{"token": "x", "logprob": -0.1, "top": [["x", -0.1], ["y", -2.0]]}] if kwargs.get("logprobs") else None)
        with tempfile.TemporaryDirectory() as d:
            ctx = FakeContext(d, answer, ["quality.greedy.prompts=2", "quality.determinism.repeats=2", "parallel=2"],
                              capabilities=("logprobs",))
            quality.greedy(ctx)
            quality.determinism(ctx)
            samples = [r for r in ctx.rows("sample") if r["scenario"] == "greedy"]
            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0]["logprobs"][0]["top"][1], ["y", -2.0])
            self.assertEqual(ctx.client.calls[0][1]["logprobs"], 5)
            metrics = {(r["scenario"], r["case"], r["metric"]): r for r in ctx.rows("metric")}
            sequential = metrics[("determinism", "sequential", "distinct_outputs")]
            self.assertEqual(sorted(sequential["values"]), [1.0, 2.0])   # the clock prompt is stable, the code prompt is not
            self.assertEqual(sequential["worst"], 2.0)
            self.assertIn(("determinism", "cached", "equals_uncached"), metrics)
            ctx.rec.close()

    def test_task_eval_is_skipped_without_the_script(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = FakeContext(d, lambda m, k: reply("x"))
            quality.task_eval(ctx)
            cells = ctx.rows("cell")
            self.assertEqual((cells[0]["status"], cells[0]["case"]), ("skipped", "all"))
            ctx.rec.close()

    def test_first_difference(self):
        self.assertEqual(quality.first_difference("abcd", "abxd"), 2)
        self.assertEqual(quality.first_difference("abc", "abcd"), 3)


class LongContextRunTests(unittest.TestCase):
    def test_depth_decode_and_conversation_with_a_perfect_model(self):
        with tempfile.TemporaryDirectory() as d:
            expected = {}

            def answer(messages, kwargs):
                # the document is named by the first line of the first user message, the question is the last line
                key = (messages[1]["content"].split("\n")[0], messages[-1]["content"].split("\n")[-1])
                return reply(str(expected.get(key, "x" * 50)), prompt=8000, completion=30,
                             cached=0 if len(messages) == 2 else 7900)
            ctx = FakeContext(d, answer, ["longctx.sizes=[8000, 64000]", "longctx.langs=[\"en\"]", "longctx.items=2"])
            _, questions = longctx.build_document(8000, "en", ctx.chars_for(8000, "en"), 2)
            tag = "[" + longctx.nonce("longctx", "en", 8000) + "]"
            expected.update({(tag, q["question"]): q["expected"] for q in questions})
            _, plan = longctx.conversation_plan("en", ctx.chars_for(6000, "en"), 5)
            tag = "[" + longctx.nonce("conversation", "en", 5) + "]"
            expected.update({(tag, q["question"]): q["expected"] for q in plan})
            longctx.run(ctx)
            metrics = {(r["scenario"], r["case"], r["metric"]): r for r in ctx.rows("metric")}
            for kind in ("retrieval", "multihop", "aggregation"):
                self.assertEqual(metrics[("depth", "en-8k", f"accuracy_{kind}")]["passed"], 2, kind)
            self.assertEqual(metrics[("conversation", "en-5t", "accuracy")]["passed"], 5)
            self.assertEqual(metrics[("depth", "en-8k", "later_question_ttft_s")]["n"], 5)
            self.assertIn(("decode", "8k", "decode_tok_s"), metrics)
            cells = {(r["scenario"], r["case"]): r for r in ctx.rows("cell")}
            self.assertEqual(cells[("depth", "en-64k")]["status"], "skipped")       # larger than the launch context
            self.assertIn("launch context", cells[("depth", "en-64k")]["reason"])
            first, second = ctx.client.calls[0][0], ctx.client.calls[1][0]
            shared = os.path.commonprefix([first[1]["content"], second[1]["content"]])
            self.assertGreater(len(shared), 0.95 * len(first[1]["content"]))          # questions share the document prefix
            self.assertNotIn("cache", ctx.client.calls[0][1])                         # reuse is allowed in this suite
            ctx.rec.close()


class SummarizeTests(unittest.TestCase):
    def test_tables_ratios_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.jsonl")
            base = {"machine": "m", "backend": "gpu", "model": "x", "profile": "full"}
            for engine, rate, text, lp in (("tensorsharp", 50.0, "The tide rises twice.", None),
                                           ("other", 40.0, "The tide rises two times.",
                                            [{"token": "The tide rises", "logprob": -0.1, "top": [["a", -0.1], ["b", -3.0]]},
                                             {"token": " two", "logprob": -0.6, "top": [[" two", -0.6], [" twice", -0.8]]}])):
                rec = records.Recorder(path, {**base, "engine": engine, "variant": "plain", "run_id": engine},
                                       echo=lambda *a: None)
                rec.write("run", command=["x"], files=[], engine_lines=["Placement: 1 device"], ready={"first_reply_s": 3.0})
                rec.metric("speed", "decode", "code", "decode_tok_s", [rate, rate + 1, rate - 1], unit="tok/s", better="higher")
                rec.metric("speed", "decode", "code", "ttft_s", [0.1, 0.2], unit="s", better="lower", failed=1)
                rec.end("speed", "decode", "code")
                rec.skip("speed", "prefill", "128k", "exceeds the launch context (16384 tokens)")
                rec.score("agent", "summary", "all", "success", 19, 31)
                rec.sample("quality", "greedy", "p1", text=text, logprobs=lp, request_sha256="s" * 64)
                rec.sample("quality", "greedy", "p2", text="same", request_sha256="t" * 64)
                rec.close()
            done = subprocess.run([sys.executable, os.path.join(ROOT, "summarize.py"), path], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            out = done.stdout
            self.assertIn("## m: x (full profile)", out)
            self.assertIn("| code | decode_tok_s | 50.0 [49.0-51.0] n=3 | 40.0 [39.0-41.0] n=3 | 1.25 |", out)
            self.assertIn("n=2 + !1", out)                      # fewer than 3 requests and a failed one are flagged
            self.assertIn("n/m: exceeds the launch context", out)
            self.assertIn("19/31 (61%)", out)
            self.assertIn("1/2 identical", out)
            self.assertIn("p1 at char 17 (top-2 gap 0.200 nats)", out)
            self.assertIn("2 of 2 requests sent by more than one arm were identical", out)

    def test_cell_text(self):
        self.assertEqual(summarize.cell_text(None, {"status": "failed", "reason": "HTTP 500"}), "FAILED: HTTP 500")
        self.assertEqual(summarize.cell_text(None, None), "—")
        self.assertEqual(summarize.cell_text({"value": 3.0, "n": 1, "unit": "", "min": 3.0, "max": 3.0}, None), "3")
        self.assertEqual(summarize.ratio({"value": 2.0, "better": "lower"}, {"value": 3.0}), "1.50")
        self.assertEqual(summarize.ratio({"value": 2.0, "better": None}, {"value": 3.0}), "")


class NllParityTests(unittest.TestCase):
    def test_parsers_and_pairing(self):
        import math
        import nll_parity
        text = ("perplexity: calculating perplexity over 3 chunks, n_ctx=512, batch_size=2048, n_seq=4\n"
                "[1]5.0000,[2]6.0000,[3]5.5000,\nFinal estimate: PPL = 5.5000 +/- 0.12345\n")
        got = nll_parity.parse_llama_perplexity(text)
        self.assertEqual((got["ppl"], got["ppl_error"], got["scored_per_chunk"]), (5.5, 0.12345, 256))
        self.assertAlmostEqual(math.exp(sum(got["chunk_mean_nll"]) / 3), 5.5, places=6)
        with self.assertRaises(ValueError):
            nll_parity.parse_llama_perplexity("llama_model_load: error")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "summary.json"), "w") as f:
                json.dump({"complete": True, "ppl": 5.4, "scored_per_chunk": 256, "all_finite": True,
                           "text_token_ids_sha256": "ab", "top1_accuracy": 0.5,
                           "chunk_rows": [{"nll_sum": 256 * 1.60, "scored": 256}, {"nll_sum": 256 * 1.98, "scored": 256},
                                          {"nll_sum": 256 * 1.52, "scored": 256}]}, f)
            tf = nll_parity.parse_teacher_forced(d)
            self.assertEqual([round(x, 2) for x in tf["chunk_mean_nll"]], [1.6, 1.98, 1.52])
            with open(os.path.join(d, "summary.json"), "w") as f:
                json.dump({"complete": False}, f)
            with self.assertRaises(ValueError):
                nll_parity.parse_teacher_forced(d)
            # two arms' rows as nll_parity writes them -> the paired comparison in the report
            path = os.path.join(d, "r.jsonl")
            base = {"machine": "m", "backend": "gpu", "model": "x", "profile": "full", "variant": "plain"}
            for engine, chunks in (("tensorsharp", tf["chunk_mean_nll"]), ("other", got["chunk_mean_nll"])):
                rec = records.Recorder(path, {**base, "engine": engine, "run_id": engine}, echo=lambda *a: None)
                rec.write("metric", suite="quality", scenario="nll", case="ctx512x3", metric="ppl", unit="ppl", n=3,
                          value=math.exp(sum(chunks) / 3), min=None, max=None, values=[], failed=0, better="lower",
                          chunk_nll=chunks, scored_per_chunk=256)
                rec.end("quality", "nll", "ctx512x3")
                rec.close()
            done = subprocess.run([sys.executable, os.path.join(ROOT, "summarize.py"), path], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("### Perplexity parity", done.stdout)
            self.assertIn("within two standard errors", done.stdout)
            self.assertIn("3 windows)", done.stdout)


if __name__ == "__main__":
    unittest.main()
