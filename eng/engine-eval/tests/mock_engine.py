#!/usr/bin/env python3
"""A stand-in inference engine for the driver's end-to-end test: an OpenAI-compatible server that streams a fixed
reply. It knows nothing (every task is answered wrongly); it exists so that run.py, every suite and summarize.py can be
exercised in seconds without a model.   python3 mock_engine.py --port N [--delay-ms 1]

For the load-generator tests a request can script its own fate with directives anywhere in its last message:
  <<mock:status=503>>   answer with that HTTP status       <<mock:sleep=0.5>>   wait before the first word
  <<mock:drop=3>>       close the stream after 3 words     <<mock:say=a b c>>   reply with these words
GET /stats gives {"requests", "max_in_flight"}; POST /tokenize counts words, as the usage block does."""
import argparse
import http.server
import json
import re
import threading
import time

_DIRECTIVE = re.compile(r"<<mock:(\w+)=([^>]*)>>")


def last_text(messages) -> str:
    content = (messages or [{}])[-1].get("content") or ""
    if isinstance(content, list):
        content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content


class Handler(http.server.BaseHTTPRequestHandler):
    delay = 0.001
    protocol_version = "HTTP/1.1"
    lock, in_flight, max_in_flight, requests = threading.Lock(), 0, 0, 0

    def log_message(self, *args):
        pass

    def _json(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            self._json(200, {"data": [{"id": "mock-model"}]})
        elif self.path == "/stats":
            self._json(200, {"requests": Handler.requests, "max_in_flight": Handler.max_in_flight})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._json(200, {"tokens": list(range(len(str(request.get("content", "")).split())))})
            return
        with Handler.lock:
            Handler.in_flight += 1
            Handler.requests += 1
            Handler.max_in_flight = max(Handler.max_in_flight, Handler.in_flight)
        try:
            self._chat(request)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True       # the client gave up (its timeout): nothing to answer
        finally:
            with Handler.lock:
                Handler.in_flight -= 1

    def _chat(self, request):
        directives = dict(_DIRECTIVE.findall(last_text(request.get("messages"))))
        if "status" in directives:
            self._json(int(directives["status"]), {"error": {"message": "scripted failure"}})
            return
        if "sleep" in directives:
            time.sleep(float(directives["sleep"]))
        limit = int(request.get("max_tokens") or 16)
        words = ["{}"] if request.get("response_format") else ("mock reply number " + " ".join(str(i) for i in range(64))).split()
        words = words[:max(1, min(limit, 24))]
        if "say" in directives:
            words = directives["say"].split()[:max(1, limit)] or ["ok"]
        prompt_tokens = max(1, len(json.dumps(request.get("messages"))) // 4)
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(words),
                 "prompt_tokens_details": {"cached_tokens": 0}}
        if not request.get("stream"):
            self._json(200, {"choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": " ".join(words)}}], "usage": usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i, word in enumerate(words):
            if "drop" in directives and i >= int(directives["drop"]):
                self.close_connection = True       # the stream ends here: no finish reason, no usage, no [DONE]
                return
            time.sleep(self.delay)
            chunk = {"choices": [{"index": 0, "delta": {"content": word if i == 0 else " " + word}, "finish_reason": None}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()
        final = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}
        self.wfile.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 256       # many clients connect in the same instant
    daemon_threads = True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--delay-ms", type=float, default=1.0)
    args = ap.parse_args()
    Handler.delay = args.delay_ms / 1000
    print(f"mock engine listening on {args.port}", flush=True)
    Server(("127.0.0.1", args.port), Handler).serve_forever()
