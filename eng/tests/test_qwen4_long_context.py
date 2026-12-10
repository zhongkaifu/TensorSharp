#!/usr/bin/env python3
"""Protocol/lifecycle tests with a local fake OpenAI server; no model or GPU."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from urllib.error import URLError
from urllib.request import urlopen

HARNESS = Path(__file__).resolve().parents[1] / "validation/qwen4/long_context.py"
SERVER = r'''
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, os, pathlib, sys, time
port, receipt, fail = int(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3] == "1"
with receipt.open("a") as f: f.write(json.dumps({"started": os.getpid()}) + "\n")
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(b'{"data":[{"id":"fake-qwen4"}]}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with receipt.open("a") as f: f.write(json.dumps(body) + "\n")
        retrieval = body["messages"][-1]["content"] == "retrieve"
        if retrieval and fail:
            self.send_response(500); self.end_headers(); self.wfile.write(b"retrieval failed"); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        content = "ACCESS-A\nACCESS-B\nACCESS-C" if retrieval else "summary text"
        count = 7 if retrieval else body["max_tokens"]
        events = [
            {"choices":[{"delta":{"content":content[:3]},"finish_reason":None}]},
            {"choices":[{"delta":{"content":content[3:]},"finish_reason":None}]},
            {"choices":[{"delta":{},"finish_reason":"stop" if retrieval else "length"}],
             "usage":{"prompt_tokens":4119,"completion_tokens":count,
                      "prompt_tokens_details":{"cached_tokens":0}}}]
        for event in events:
            self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode()); self.wfile.flush(); time.sleep(.002)
        self.wfile.write(b"data: [DONE]\n\n")
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


class LongContextTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.server = self.root / "server.py"
        self.server.write_text(SERVER)
        self.requests = self.root / "requests.jsonl"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.throughput = self.manifest("throughput", 3)
        self.retrieval = self.manifest("retrieval", 1)

    def tearDown(self):
        self.temporary.cleanup()

    def manifest(self, protocol, repeats):
        directory = self.root / protocol
        directory.mkdir()
        cases = []
        for repeat in range(1, repeats + 1):
            content = "retrieve" if protocol == "retrieval" else f"summarize-{repeat}"
            filename = f"{repeat}.txt"
            (directory / filename).write_text(content)
            case = dict(target_tokens=4096, payload_tokens=4096, repeat=repeat, file=filename,
                        sha256=hashlib.sha256(content.encode()).hexdigest())
            if protocol == "retrieval":
                case["needles"] = [{"code": f"ACCESS-{letter}"} for letter in "ABC"]
            cases.append(case)
        document = dict(protocol=protocol, tokenizer_sha256="tokenizer", corpus_sha256="corpus", cases=cases)
        path = directory / "manifest.json"
        path.write_text(json.dumps(document))
        return path

    def launch(self, followup=True, fail=False, sample_process=False):
        command = [sys.executable, str(HARNESS), "run", "--engine", "fake", "--lane", "test",
                   "--weights", "fixture", "--kv-dtype", "f16", "--revision", "fixture",
                   "--port", str(self.port), "--context-limit", "4352", "--manifest", str(self.throughput),
                   "--results", str(self.root / "results"), "--tokens", "128", "--timeout", "5", "--startup-timeout", "10"]
        if followup:
            command += ["--retrieval-manifest", str(self.retrieval)]
        if sample_process:
            command += ["--sample-process"]
        command += ["--", sys.executable, str(self.server), str(self.port), str(self.requests), str(int(fail))]
        result = subprocess.run(command, text=True, capture_output=True, timeout=25)
        with self.assertRaises((URLError, OSError)):
            urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=1)
        return result

    def status(self, lane="test"):
        return json.loads((self.root / "results" / lane / "status.json").read_text())

    def test_shared_server_keeps_protocols_separate_and_ordered(self):
        result = self.launch(sample_process=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        requests = [json.loads(line) for line in self.requests.read_text().splitlines()]
        self.assertEqual(len([x for x in requests if "started" in x]), 1)
        bodies = [x for x in requests if "messages" in x]
        self.assertEqual(len(bodies), 5)  # One common warmup, three throughput, then retrieval.
        self.assertEqual([x["messages"][-1]["content"] for x in bodies[1:]],
                         ["summarize-1", "summarize-2", "summarize-3", "retrieve"])
        self.assertTrue(all(x.get("ignore_eos") for x in bodies[:4]))
        self.assertFalse(bodies[-1].get("ignore_eos", False))
        main, child = self.status(), self.status("test-retrieval")
        self.assertEqual(main["protocol"], "throughput")
        self.assertEqual(len(main["cases"]), 3)
        self.assertTrue(all(x["status"] == "ok" and x["completion_tokens"] == 128 for x in main["cases"]))
        self.assertEqual(child["protocol"], "retrieval")
        self.assertEqual(child["cases"][0]["retrieval_recovered"], 3)
        self.assertEqual(child["cases"][0]["completion_tokens"], 7)
        self.assertEqual(child["shared_server_lane"], "test")
        self.assertNotIn("startup_s", child)  # Do not invent a second startup measurement.
        self.assertFalse((self.root / "results/test-retrieval/warmup.json").exists())
        self.assertTrue((self.root / "results/test-retrieval" / child["shared_server_log"]).is_file())
        self.assertLessEqual(main["throughput_ended_utc"], child["started_utc"])
        self.assertEqual(main["server_pid"], child["server_pid"])
        for case in main["cases"] + child["cases"]:
            before, after = case["process_before"], case["process_after"]
            self.assertEqual(before["pid"], main["server_pid"])
            self.assertLessEqual(before["utc"], case["request_started_utc"])
            self.assertLessEqual(case["request_started_utc"], case["request_ended_utc"])
            self.assertLessEqual(case["request_ended_utc"], after["utc"])
            if sys.platform.startswith("linux"):
                self.assertTrue(before["available"] and after["available"])
                self.assertEqual(before["start_time_ticks"], after["start_time_ticks"])
                for counter in ("minor_faults", "major_faults", "user_cpu_ticks", "system_cpu_ticks"):
                    self.assertGreaterEqual(after[counter], before[counter])
            else:
                self.assertFalse(before["available"] or after["available"])
                self.assertIn("error", before)

    def test_followup_failure_keeps_successful_throughput_and_returns_failure(self):
        result = self.launch(fail=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue(all(x["status"] == "ok" for x in self.status()["cases"]))
        self.assertEqual(self.status()["followup_exit_code"], 1)
        self.assertEqual(self.status("test-retrieval")["cases"][0]["status"], "request_failed")

    def test_default_still_runs_only_one_warmup_and_throughput(self):
        result = self.launch(followup=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.requests.read_text().splitlines()), 5)
        self.assertNotIn("followup_retrieval_lane", self.status())
        self.assertNotIn("server_pid", self.status())
        self.assertTrue(all("process_before" not in case for case in self.status()["cases"]))
        self.assertFalse((self.root / "results/test-retrieval").exists())

    def test_mismatched_tokenizer_rejected_before_startup(self):
        document = json.loads(self.retrieval.read_text())
        document["tokenizer_sha256"] = "different"
        self.retrieval.write_text(json.dumps(document))
        result = self.launch()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("tokenizer_sha256", result.stderr)
        self.assertFalse(self.requests.exists())


if __name__ == "__main__":
    unittest.main()
