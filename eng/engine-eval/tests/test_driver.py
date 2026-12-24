"""End-to-end test of run.py, every suite and summarize.py against a stand-in engine (tests/mock_engine.py): no model."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from evalcore import records  # noqa: E402


class DriverTests(unittest.TestCase):
    def specs(self, d):
        engine = {"engine": "mock",
                  "launch": {"cmd": [sys.executable, os.path.join(HERE, "mock_engine.py"), "--port", "{port}", "--delay-ms", "{delay}"]},
                  "ready": {"path": "/health", "timeout_s": 30}, "stop": {"grace_s": 5},
                  "version": {"v": {"cmd": [sys.executable, "-c", "print('mock-1')"]}},
                  "request": {"no_think": {"think": False}, "no_cache": {"cache_prompt": False}},
                  "capabilities": {"tools": True, "vision": True, "audio": True, "video": True, "json_schema": True, "logprobs": False},
                  "log_lines": ["listening"]}
        model = {"model": "mock-model", "family": "mock", "ctx": 16384,
                 "capabilities": {"tools": True, "vision": True, "audio": True, "video": True},
                 "files": {}, "engines": {"mock": {"args": [], "variants": {"plain": [], "slow": []}, "vars": {"delay": "1"}}}}
        machine = {"machine": "test", "models_root": [], "backend": {"mock": "cpu"}, "engines": {"mock": {"vars": {}}}}
        paths = {}
        for name, value in (("engine", engine), ("model", model), ("machine", machine)):
            paths[name] = os.path.join(d, name + ".json")
            with open(paths[name], "w") as f:
                json.dump(value, f)
        return paths

    def run_driver(self, paths, out, *extra, timeout=600):
        command = [sys.executable, os.path.join(ROOT, "run.py"), "--machine", paths["machine"], "--engine", paths["engine"],
                   "--model", paths["model"], "--quick", "--out", out, *extra]
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout)

    def test_quick_profile_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            paths, out = self.specs(d), os.path.join(d, "r.jsonl")
            done = self.run_driver(paths, out, "--set", "agent.tasks=2", "--set", "multimodal.cases=3")
            self.assertIn(done.returncode, (0, 1), done.stdout[-3000:] + done.stderr[-3000:])
            rows = list(records.read_rows(out))
            cells = {(r["suite"], r["scenario"], r["case"]): r for r in rows if r["kind"] == "cell"}
            errors = [(k, r.get("reason"), r.get("traceback")) for k, r in cells.items() if k[1] == "_suite"]
            self.assertEqual(errors, [], "a suite raised")
            run = next(r for r in rows if r["kind"] == "run")
            self.assertEqual((run["engine"], run["engine_version"], run["backend"], run["machine"]), ("mock", "mock-1", "cpu", "test"))
            self.assertTrue(run["engine_lines"])
            for cell in (("speed", "prefill", "8k"), ("speed", "decode", "code"), ("speed", "concurrency", "4x"),
                         ("speed", "ready", "warm"), ("longctx", "depth", "en-8k"), ("longctx", "depth", "zh-8k"),
                         ("longctx", "decode", "8k"), ("longctx", "conversation", "en-5t"), ("agent", "summary", "all"),
                         ("structured", "constrained", "order"), ("structured", "summary", "free"),
                         ("quality", "greedy", "explain-tides"), ("quality", "determinism", "sequential")):
                self.assertEqual(cells.get(cell, {}).get("status"), "ok", cell)
            metrics = {(r["suite"], r["scenario"], r["case"], r["metric"]): r for r in rows if r["kind"] == "metric"}
            self.assertEqual(metrics[("speed", "prefill", "8k", "ttft_s")]["n"], 3)
            self.assertEqual(metrics[("longctx", "depth", "en-8k", "accuracy_retrieval")]["passed"], 0)   # the mock knows nothing
            self.assertEqual(metrics[("quality", "determinism", "sequential", "distinct_outputs")]["value"], 1.0)
            self.assertIn(("memory", "speed", "peak", "rss_mib"), metrics)
            if os.path.isfile(os.path.join(ROOT, "media", "manifest.json")):
                self.assertIn(("multimodal", "summary", "all", "accuracy"), metrics)
            if ("quality", "task_eval", "all") in cells:      # the repository's task set, when the checkout is there
                self.assertIn(cells[("quality", "task_eval", "all")]["status"], ("ok", "skipped"))

            # a rerun measures nothing again
            before = len(rows)
            again = self.run_driver(paths, out, "--set", "agent.tasks=2", "--set", "multimodal.cases=3")
            self.assertIn(again.returncode, (0, 1), again.stderr[-2000:])
            new = list(records.read_rows(out))[before:]
            self.assertEqual([r for r in new if r["kind"] == "sample" and r["suite"] in ("speed", "longctx", "structured")], [])

            # another variant is another arm; summarize pairs it with plain
            slow = self.run_driver(paths, out, "--variant", "slow", "--suites", "speed", "--scenarios", "decode", "--var", "delay=3")
            self.assertEqual(slow.returncode, 0, slow.stderr[-2000:])
            report = subprocess.run([sys.executable, os.path.join(ROOT, "summarize.py"), out], capture_output=True, text=True)
            self.assertEqual(report.returncode, 0, report.stderr)
            self.assertIn("## test: mock-model (quick profile)", report.stdout)
            self.assertIn("### speed: prefill", report.stdout)
            self.assertIn("mock / slow / cpu vs plain, decode/code", report.stdout)
            self.assertIn("speed/decode text:", report.stdout)

    def test_time_limit_and_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            paths, out = self.specs(d), os.path.join(d, "r.jsonl")
            limited = self.run_driver(paths, out, "--suites", "speed", "--var", "delay=200", "--time-limit", "4")
            self.assertEqual(limited.returncode, 124, limited.stdout[-1500:] + limited.stderr[-1500:])
            self.assertIn("time limit", limited.stderr)
            with open(paths["model"]) as f:
                model = json.load(f)
            model["files"] = {"model_file": "absent.gguf"}
            with open(paths["model"], "w") as f:
                json.dump(model, f)
            missing = self.run_driver(paths, os.path.join(d, "m.jsonl"))
            self.assertEqual(missing.returncode, 3)
            self.assertIn("weights not local", missing.stderr)
            cell = [r for r in records.read_rows(os.path.join(d, "m.jsonl")) if r["kind"] == "cell"][0]
            self.assertEqual((cell["suite"], cell["scenario"], cell["case"], cell["status"]), ("run", "launch", "weights", "failed"))


if __name__ == "__main__":
    unittest.main()
