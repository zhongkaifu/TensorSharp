"""Unit tests of the harness core (no model, no engine): corpus, specs, launcher preflight, recorder, client parsing."""
import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from evalcore import client, corpus, engines, machine, profiles, records, util  # noqa: E402


class CorpusTests(unittest.TestCase):
    def test_same_bytes_everywhere(self):
        # Pinned: the corpus must be the same string on every machine and Python version (3.9 .. 3.12 checked).
        en = corpus.prose("pin", 20000, "en")
        zh = corpus.prose("pin", 6000, "zh")
        self.assertEqual(hashlib.sha256(en.encode()).hexdigest()[:16], "407fbea9b26e824f")
        self.assertEqual(hashlib.sha256(zh.encode()).hexdigest()[:16], "84fb79489b10b64a")

    def test_size_and_determinism(self):
        for lang, chars in (("en", 5000), ("zh", 3000)):
            a, b = corpus.prose(7, chars, lang), corpus.prose(7, chars, lang)
            self.assertEqual(a, b)
            self.assertLessEqual(len(a), chars)
            self.assertGreater(len(a), chars * 0.8)
            self.assertNotEqual(a, corpus.prose(8, chars, lang))

    def test_filler_never_mentions_reserved_subjects(self):
        text = (corpus.prose(1, 200000, "en") + corpus.prose(1, 80000, "zh")).lower()
        for word in corpus.RESERVED:
            self.assertNotIn(word, text)

    def test_document_plants_at_depth(self):
        inserts = [(0.1, "FACT-A is here."), (0.9, "FACT-B is here."), (0.5, "FACT-C is here.")]
        text, placed = corpus.document("d", 30000, "en", inserts)
        self.assertLessEqual(len(text), 30000 + 100)
        for (depth, fact), where in zip(inserts, placed):
            self.assertEqual(text[where["offset"]:where["offset"] + len(fact)], fact)
            self.assertAlmostEqual(where["actual_depth"], depth, delta=0.05)
        self.assertLess(text.index("FACT-A"), text.index("FACT-C"))
        self.assertLess(text.index("FACT-C"), text.index("FACT-B"))


class SpecTests(unittest.TestCase):
    def test_expand_and_conditionals(self):
        v = {"a": "x", "n": 3, "empty": ""}
        self.assertEqual(engines.expand(["{a}-{n}", {"if": "a", "args": ["--yes", "{a}"]},
                                         {"if": "empty", "args": ["--no"]}, {"unless": "empty", "args": ["--un"]}], v),
                         ["x-3", "--yes", "x", "--un"])
        with self.assertRaises(engines.SpecError):
            engines.expand("{missing}", v)

    def test_strip_jsonc(self):
        text = '{ // c\n "a": "http://x//y", /* b */ "l": [1, 2,],\n "s": "a \\" // not a comment",\n}'
        self.assertEqual(json.loads(engines.strip_jsonc(text)), {"a": "http://x//y", "l": [1, 2], "s": 'a " // not a comment'})

    def test_shipped_specs_parse(self):
        root = os.path.join(os.path.dirname(HERE), "specs")
        for kind in ("engines", "machines", "models"):
            for name in os.listdir(os.path.join(root, kind)):
                spec = engines.load_json(os.path.join(root, kind, name))
                self.assertIsInstance(spec, dict)
        for name in ("quick", "full"):
            self.assertIn("repeats", profiles.build(name, ["repeats=5"]))
        self.assertEqual(profiles.build("quick", ["repeats=5"])["repeats"], 5)

    def test_a_missing_machine_file_names_the_example_to_copy(self):
        import run
        with self.assertRaises(engines.SpecError) as raised:
            run.find_spec("machines", "no-such-machine")
        self.assertIn(".example.json", str(raised.exception))
        self.assertIn("no-such-machine.json", str(raised.exception))
        # A machine file holds one computer's own directories: what is shipped are examples with neutral ones.
        root = os.path.join(os.path.dirname(HERE), "specs", "machines")
        examples = [f for f in os.listdir(root) if f.endswith(".example.json")]
        self.assertTrue(examples)
        for name in examples:
            spec = engines.load_json(os.path.join(root, name))
            paths = spec["models_root"] + [v for e in spec["engines"].values() for k, v in e["vars"].items() if not k.endswith("_version")]
            self.assertTrue(all(p.startswith("~/") for p in paths), paths)

    def test_preset_preflight_refuses_missing_weights(self):
        spec = {"preflight": {"kind": "tensorsharp-preset", "preset_arg": "--config", "models_env": "TENSORSHARP_MODELS"}}
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "config"))
            os.makedirs(os.path.join(d, "models_a"))
            os.makedirs(os.path.join(d, "models_b", "sub"))
            with open(os.path.join(d, "config", "p.json"), "w") as f:
                f.write('''{
                  // a preset as the repo writes them
                  "variables": {"modelRoot": "${TENSORSHARP_MODELS:-../models}"},
                  "model": {"path": "${modelRoot}/sub/m.gguf", "urls": ["https://example.invalid/m.gguf"],
                            "files": [{"path": "${modelRoot}/sub/m2.gguf", "urls": ["https://example.invalid/m2"]}]},
                  "mmproj": {"path": "${modelRoot}/mm.gguf", "url": "https://example.invalid/mm.gguf"},
                  "temperature": 1.0,
                }''')
            command = ["dotnet", "x.dll", "--config", "config/p.json"]
            roots = {"models_roots": [os.path.join(d, "models_a"), os.path.join(d, "models_b")]}
            with self.assertRaises(engines.WeightsNotLocal) as raised:
                engines.preflight(spec, command, d, roots)
            self.assertIn("weights not local", str(raised.exception))
            for name in ("sub/m.gguf", "sub/m2.gguf", "mm.gguf"):
                open(os.path.join(d, "models_b", name), "w").close()
            self.assertEqual(engines.preflight(spec, command, d, roots), {"TENSORSHARP_MODELS": os.path.join(d, "models_b")})
            os.remove(os.path.join(d, "models_b", "mm.gguf"))
            with self.assertRaises(engines.WeightsNotLocal):
                engines.preflight(spec, command, d, roots)
            # an option the command line sets itself is not downloaded by the host, so it is not required
            self.assertEqual(engines.preflight(spec, command + ["--mmproj", "/x/y.gguf"], d, roots),
                             {"TENSORSHARP_MODELS": os.path.join(d, "models_b")})
            # no preset on the command line: nothing to check; no absolute root: refuse
            self.assertEqual(engines.preflight(spec, ["dotnet", "x.dll", "--model", "/m"], d, roots), {})
            with self.assertRaises(engines.WeightsNotLocal):
                engines.preflight(spec, command, d, {"models_roots": []})

    def test_server_refuses_to_start_without_weights(self):
        spec = {"launch": {"cmd": ["sh", "-c", "sleep 30", "--config", "config/p.json"], "cwd": "{root}"},
                "preflight": {"kind": "tensorsharp-preset"}}
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "config"))
            with open(os.path.join(d, "config", "p.json"), "w") as f:
                f.write('{"model": {"path": "${TENSORSHARP_MODELS:-../models}/m.gguf", "urls": ["https://example.invalid/m"]}}')
            server = engines.Server(spec, {"root": d, "models_roots": [os.path.join(d, "none")]}, d, echo=lambda *a: None)
            ready = server.start()
            self.assertFalse(ready["ok"])
            self.assertTrue(ready["not_local"])
            self.assertIsNone(server.process)

    def test_abort_pattern_stops_a_launch(self):
        spec = {"launch": {"cmd": ["sh", "-c", "echo '[config] model: downloading from https://example.invalid/x'; sleep 30"]},
                "abort_patterns": [": downloading from \\S+"], "ready": {"path": "/health", "timeout_s": 20},
                "stop": {"grace_s": 2}}
        with tempfile.TemporaryDirectory() as d:
            server = engines.Server(spec, {}, d, echo=lambda *a: None)
            ready = server.start()
            self.assertFalse(ready["ok"])
            self.assertIn("download", ready["error"])
            self.assertIsNone(server.process)


class RecorderTests(unittest.TestCase):
    def test_resume_and_metrics(self):
        identity = {"machine": "m", "engine": "e", "variant": "plain", "backend": "b", "model": "x", "profile": "quick"}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.jsonl")
            rec = records.Recorder(path, identity, echo=lambda *a: None)
            row = rec.metric("s", "sc", "c", "ttft_s", [3.0, 1.0, None, 2.0], unit="s")
            self.assertEqual((row["value"], row["n"], row["min"], row["max"], row["failed"]), (2.0, 3, 1.0, 3.0, 1))
            self.assertEqual(rec.score("s", "sc", "c", "accuracy", 3, 4)["value"], 0.75)
            rec.end("s", "sc", "c")
            rec.fail("s", "sc", "bad", "boom")
            rec.skip("s", "sc", "skipped", "no such feature")
            rec.close()
            again = records.Recorder(path, identity, echo=lambda *a: None)
            self.assertTrue(again.done("s", "sc", "c"))
            self.assertTrue(again.done("s", "sc", "bad"))
            self.assertTrue(again.done("s", "sc", "skipped"))
            self.assertFalse(again.done("s", "sc", "new"))
            again.close()
            retry = records.Recorder(path, identity, retry_failed=True, echo=lambda *a: None)
            self.assertFalse(retry.done("s", "sc", "bad"))
            self.assertTrue(retry.done("s", "sc", "c"))
            retry.close()
            other = records.Recorder(path, {**identity, "engine": "other"}, echo=lambda *a: None)
            self.assertFalse(other.done("s", "sc", "c"))
            other.close()
            forced = records.Recorder(path, identity, force=True, echo=lambda *a: None)
            self.assertFalse(forced.done("s", "sc", "c"))
            forced.close()
            with open(path, "a") as f:
                f.write('{"kind": "cell", "torn')     # a killed run's last line
            self.assertEqual(len([r for r in records.read_rows(path) if r["kind"] == "cell"]), 3)


class _Handler(http.server.BaseHTTPRequestHandler):
    events = []
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "fake-model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append(request)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in type(self).events:
            self.wfile.write(b": keep-alive\n\n" if event is None else b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def chat(self, events, spec=None, **kwargs):
        _Handler.events, _Handler.seen = events, []
        reply = client.ChatClient(self.url, request_spec=spec or {}).chat([{"role": "user", "content": "hi"}], **kwargs)
        return reply, _Handler.seen[-1]

    def test_text_stream_and_usage(self):
        delta = lambda **d: {"choices": [{"delta": d}]}  # noqa: E731
        events = [delta(role="assistant"), None, delta(reasoning_content="hm"), delta(content="Hel"), delta(content="lo"),
                  {"choices": [{"delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 7, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 5}},
                   "timings": {"prompt_ms": 3.0}}]
        reply, sent = self.chat(events, max_tokens=5)
        self.assertTrue(reply.ok)
        self.assertEqual((reply.text, reply.reasoning, reply.finish), ("Hello", "hm", "stop"))
        self.assertEqual((reply.prompt_tokens, reply.completion_tokens, reply.cached_tokens, reply.events), (7, 12, 5, 3))
        self.assertIsNotNone(reply.ttft_s)
        self.assertEqual(reply.timings, {"prompt_ms": 3.0})
        self.assertEqual((sent["model"], sent["temperature"], sent["max_tokens"], sent["stream"]), ("fake-model", 0, 5, True))
        self.assertEqual(sent["stream_options"], {"include_usage": True})

    def test_tool_calls_streamed_in_pieces_and_whole(self):
        piece = lambda **f: {"choices": [{"delta": {"tool_calls": [{"index": 0, **f}]}}]}  # noqa: E731
        usage = {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 2}}
        reply, _ = self.chat([piece(id="c1", function={"name": "read_file", "arguments": ""}),
                              piece(function={"arguments": '{"pa'}), piece(function={"arguments": 'th": "a"}'}), usage])
        self.assertEqual(reply.tool_calls, [{"id": "c1", "name": "read_file", "arguments": '{"path": "a"}'}])
        whole = {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "a", "function": {"name": "x", "arguments": "{}"}},
            {"index": 1, "id": "b", "function": {"name": "y", "arguments": {"k": 1}}}]}}]}
        reply, _ = self.chat([whole, usage])
        self.assertEqual([(c["name"], c["arguments"]) for c in reply.tool_calls], [("x", "{}"), ("y", '{"k": 1}')])
        self.assertEqual(reply.finish, "tool_calls")

    def test_engine_spellings_and_digest(self):
        spec = {"base": {"repeat_penalty": 1.0}, "no_think": {"chat_template_kwargs": {"enable_thinking": False}},
                "think": {"chat_template_kwargs": {"enable_thinking": True}}, "no_cache": {"cache_prompt": False}}
        usage = {"choices": [{"delta": {"content": "x"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        a, sent_a = self.chat([usage], spec, cache=False)
        b, sent_b = self.chat([usage], {"no_think": {"think": False}}, cache=False)
        self.assertEqual(sent_a["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual((sent_a["cache_prompt"], sent_a["repeat_penalty"]), (False, 1.0))
        self.assertEqual(sent_b["think"], False)
        self.assertNotIn("cache_prompt", sent_b)
        self.assertEqual(a.request_sha256, b.request_sha256)       # the engine-independent part is the same request
        c, sent_c = self.chat([usage], spec, thinking=True, max_tokens=9)
        self.assertEqual(sent_c["chat_template_kwargs"], {"enable_thinking": True})
        self.assertNotEqual(a.request_sha256, c.request_sha256)

    def test_errors_are_results(self):
        reply, _ = self.chat([{"error": {"message": "context exceeded"}}])
        self.assertIn("context exceeded", reply.error)
        reply, _ = self.chat([{"choices": [{"delta": {"content": "x"}}]}])
        self.assertEqual(reply.error, "the server sent no usage block")
        dead = client.ChatClient("http://127.0.0.1:9", model="m").chat([{"role": "user", "content": "x"}], timeout=2)
        self.assertFalse(dead.ok)


class MachineTests(unittest.TestCase):
    """nvidia-smi on a card cut in partitions: its queries have no memory, its table has the partitions'."""

    LIST = """GPU 0: NVIDIA RTX PRO 6000 Blackwell Server Edition (UUID: GPU-eadae074)
  MIG 1g.24gb     Device  0: (UUID: MIG-69b8cd82-ace5)
  MIG 1g.24gb     Device  1: (UUID: MIG-81a758af-8d05)
"""
    TABLE = """| MIG devices:                                                                            |
| GPU  GI  CI  MIG |              Shared Memory-Usage |        Vol|        Shared         |
|==================+==================================+===========+=======================|
|  0    4   0   0  |            8172MiB / 24192MiB    | 46      0 |  1   1    1    0    1 |
|                  |               0MiB /  8327MiB    |           |                       |
|  0    6   0   1  |           18808MiB / 24192MiB    | 46      0 |  1   1    1    0    1 |
|                  |               0MiB /  8327MiB    |           |                       |
"""

    def smi(self, whole_card):
        def run(cmd, timeout=20):
            if cmd[1:] == ["-L"]:
                return self.LIST if whole_card is None else self.LIST.splitlines()[0]
            if len(cmd) == 1:
                return self.TABLE
            if cmd[1].startswith("--query-gpu=index"):
                used, total = whole_card or ("[Insufficient Permissions]",) * 2
                return f"0, NVIDIA RTX PRO 6000, {total}, {used}, 595.112.07\n"
            if cmd[1] == "--query-gpu=memory.used":
                return f"{whole_card[0] if whole_card else '[Insufficient Permissions]'}\n"
            return "77, 512\n" if whole_card else "[Insufficient Permissions], [Insufficient Permissions]\n"
        return mock.patch.object(machine, "_run", run)

    def test_a_partition_reports_its_own_memory(self):
        with self.smi(None), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "MIG-81a758af-8d05"}):
            self.assertEqual(machine.vram_mib([77]), (18808.0, 18808.0))
            (gpu,) = machine.gpus()
            self.assertIsNone(gpu["memory_total_mib"])
            self.assertEqual([(p["profile"], p["memory_total_mib"]) for p in gpu["mig_partitions"]], [("1g.24gb", 24192.0)])

    def test_both_partitions_count_together(self):
        with self.smi(None), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "MIG-69b8cd82-ace5,MIG-81a758af-8d05"}):
            self.assertEqual(machine.vram_mib([77]), (26980.0, 26980.0))

    def test_a_whole_card_is_read_as_before(self):
        with self.smi(("600", "24564")):
            self.assertEqual(machine.vram_mib([77]), (512.0, 600.0))
            (gpu,) = machine.gpus()
            self.assertEqual((gpu["memory_total_mib"], gpu["memory_used_mib"]), (24564.0, 600.0))
            self.assertNotIn("mig_partitions", gpu)


class UtilTests(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual([util.fmt_k(n) for n in (500, 2000, 8000, 128000, 1500)], ["0.5k", "2k", "8k", "128k", "1.5k"])
        self.assertEqual(util.nonce("a", 1), util.nonce("a", 1))
        self.assertNotEqual(util.nonce("a", 1), util.nonce("a", 2))
        self.assertEqual(util.percentile([1, 2, 3, 4, 100], 0.95), 100)
        self.assertEqual(util.percentile([3, 1, 2], 0.5), 2)
        self.assertIsNone(util.percentile([], 0.5))


if __name__ == "__main__":
    unittest.main()
