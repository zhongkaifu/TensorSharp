"""One OpenAI-compatible chat request with client-side timings (standard library only).

Every suite sends its requests through ChatClient.chat, so every engine gets the same portable request (messages, tools,
tool_choice, response_format, max_tokens, greedy sampling) and is timed the same way. Only the engine spec's "request"
block differs between engines: it spells the same switches (thinking off, prompt cache off) the way each engine reads them.

Timings are taken on the client:
  ttft_s          send -> first streamed delta that carries content, reasoning or a tool call
  decode_tok_s    (completion_tokens - 1) / (last delta - first delta), only for replies of more than 8 tokens
  prefill_tok_s   prompt_tokens / ttft_s
Token counts come from the server's usage block, never from the number of stream events (one event can carry several
tokens, e.g. under speculative decoding).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import time
import urllib.parse

SAMPLING = {"temperature": 0, "top_p": 1, "seed": 1, "presence_penalty": 0, "frequency_penalty": 0}


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def merge(base: dict, extra: dict | None) -> dict:
    """Recursive dict merge (extra wins); neither argument is modified."""
    out = dict(base)
    for key, value in (extra or {}).items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


class Reply:
    """The outcome of one request. `error` is None for a completed request."""

    def __init__(self):
        self.error = None
        self.http_status = None
        self.text = ""
        self.reasoning = ""
        self.tool_calls = []        # [{"id", "name", "arguments" (string as sent)}]
        self.finish = None
        self.usage = {}
        self.timings = None         # the server's own timings object, when it sends one
        self.t_start = self.t_first = self.t_first_content = self.t_last = self.t_end = None
        self.events = 0
        self.gaps = []
        self.request_sha256 = None
        self.logprobs = []          # per token: {"token", "logprob", "top": [[token, logprob], ...]} when requested and sent
        self.done = False           # the stream's [DONE] terminator was read (always True for a non-streamed reply)
        self.usage_events = []      # completion_tokens of every usage block the stream carried, in order

    # -- derived numbers ------------------------------------------------------------------------------------------
    @property
    def ok(self):
        return self.error is None

    @property
    def prompt_tokens(self):
        return self.usage.get("prompt_tokens")

    @property
    def completion_tokens(self):
        return self.usage.get("completion_tokens")

    @property
    def cached_tokens(self):
        details = self.usage.get("prompt_tokens_details") or {}
        if details.get("cached_tokens") is not None:
            return details["cached_tokens"]
        if isinstance(self.timings, dict) and self.timings.get("cache_n") is not None:
            return self.timings["cache_n"]
        return None

    @property
    def ttft_s(self):
        return self.t_first - self.t_start if self.t_first is not None else None

    @property
    def total_s(self):
        return self.t_end - self.t_start if self.t_end is not None else None

    @property
    def prefill_tok_s(self):
        return self.prompt_tokens / self.ttft_s if self.prompt_tokens and self.ttft_s else None

    @property
    def decode_tok_s(self):
        n = self.completion_tokens
        if n and n > 8 and self.t_last is not None and self.t_first is not None and self.t_last > self.t_first:
            return (n - 1) / (self.t_last - self.t_first)
        return None

    def row(self, keep_text=True) -> dict:
        """The raw fields a suite stores for this request."""
        gaps = sorted(self.gaps)
        out = {
            "error": self.error, "http_status": self.http_status, "finish": self.finish,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens, "ttft_s": self.ttft_s, "total_s": self.total_s,
            "prefill_tok_s": self.prefill_tok_s, "decode_tok_s": self.decode_tok_s, "events": self.events,
            "gap_p50_ms": 1e3 * gaps[len(gaps) // 2] if gaps else None,
            "gap_p95_ms": 1e3 * gaps[int(len(gaps) * 0.95)] if gaps else None,
            "server_timings": self.timings, "request_sha256": self.request_sha256,
            "text_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
            "tool_calls": len(self.tool_calls) or None,
        }
        if keep_text:
            out["text"] = self.text
            if self.reasoning:
                out["reasoning_chars"] = len(self.reasoning)
        return out


class ChatClient:
    def __init__(self, url: str, model: str | None = None, request_spec: dict | None = None, timeout: float = 1800):
        self.url = url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.url)
        self.host, self.port = parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80)
        self.https = parsed.scheme == "https"
        self.prefix = parsed.path.rstrip("/")
        self.spec = request_spec or {}
        self.timeout = timeout
        self.model = model

    # -- plumbing ---------------------------------------------------------------------------------------------------
    def _connection(self, timeout):
        cls = http.client.HTTPSConnection if self.https else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def get_json(self, path: str, timeout: float = 30):
        conn = self._connection(timeout)
        try:
            conn.request("GET", self.prefix + path)
            response = conn.getresponse()
            body = response.read()
            if response.status != 200:
                raise RuntimeError(f"GET {path}: HTTP {response.status} {body[:200]!r}")
            return json.loads(body)
        finally:
            conn.close()

    def post_json(self, path: str, body: dict, timeout: float = 60):
        """POST a JSON body to another endpoint of the server (e.g. its tokenizer) and return the parsed reply."""
        conn = self._connection(timeout)
        try:
            conn.request("POST", self.prefix + path, json.dumps(body, ensure_ascii=False).encode("utf-8"),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"POST {path}: HTTP {response.status} {data[:200]!r}")
            return json.loads(data)
        finally:
            conn.close()

    def discover_model(self) -> str:
        if not self.model:
            listed = self.get_json("/v1/models")
            self.model = (listed.get("data") or [{}])[0].get("id") or (listed.get("models") or [{}])[0].get("name")
            if not self.model:
                raise RuntimeError(f"/v1/models lists no model: {listed!r}")
        return self.model

    def body(self, messages, max_tokens, tools=None, tool_choice=None, response_format=None, stream=True,
             thinking=False, cache=None, extra=None, logprobs=0, parallel_tool_calls=None) -> tuple:
        """(the JSON body to send, the sha256 of its engine-independent part)."""
        portable = {"messages": messages, "max_tokens": max_tokens}
        if tools:
            portable["tools"] = tools
        if tool_choice is not None:
            portable["tool_choice"] = tool_choice
        if response_format is not None:
            portable["response_format"] = response_format
        if parallel_tool_calls is not None:
            portable["parallel_tool_calls"] = parallel_tool_calls
        body = {"model": self.discover_model(), **portable, **SAMPLING, "stream": bool(stream)}
        if stream:
            body["stream_options"] = {"include_usage": True}
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = int(logprobs)
        body = merge(body, self.spec.get("base"))
        body = merge(body, self.spec.get("think" if thinking else "no_think"))
        if cache is False:
            body = merge(body, self.spec.get("no_cache"))
        if not stream:
            body = merge(body, self.spec.get("non_stream"))
            for key in self.spec.get("stream_only_keys", ["timings_per_token"]):
                body.pop(key, None)
        body = merge(body, extra)
        return body, digest(portable)

    # -- one request ------------------------------------------------------------------------------------------------
    def chat(self, messages, max_tokens=256, timeout=None, **kwargs) -> Reply:
        reply = Reply()
        stream = kwargs.get("stream", True)
        try:
            body, reply.request_sha256 = self.body(messages, max_tokens, **kwargs)
        except Exception as e:  # noqa: BLE001 - a server that lists no model is a result to record
            reply.error = f"{type(e).__name__}: {e}"
            reply.t_start = reply.t_end = time.perf_counter()
            return reply
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn = self._connection(timeout or self.timeout)
        reply.t_start = time.perf_counter()
        try:
            conn.request("POST", self.prefix + "/v1/chat/completions", payload,
                         {"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"})
            response = conn.getresponse()
            reply.http_status = response.status
            if response.status != 200:
                reply.error = f"HTTP {response.status}: {response.read()[:600].decode('utf-8', 'replace')}"
            elif stream:
                self._read_stream(response, reply)
            else:
                self._read_whole(json.loads(response.read()), reply)
        except Exception as e:  # noqa: BLE001 - a broken stream is a result to record
            reply.error = f"{type(e).__name__}: {e}"
        finally:
            reply.t_end = time.perf_counter()
            conn.close()
        if reply.error is None and not reply.usage:
            reply.error = "the server sent no usage block"
        return reply

    @staticmethod
    def _take_logprobs(choice, reply):
        for item in ((choice.get("logprobs") or {}).get("content") or []):
            reply.logprobs.append({"token": item.get("token"), "logprob": item.get("logprob"),
                                   "top": [[t.get("token"), t.get("logprob")] for t in item.get("top_logprobs") or []]})

    def _read_whole(self, data, reply):
        if data.get("error"):
            reply.error = json.dumps(data["error"], ensure_ascii=False)[:600]
            return
        reply.done = True
        reply.usage = data.get("usage") or {}
        reply.timings = data.get("timings")
        for choice in data.get("choices") or []:
            message = choice.get("message") or {}
            reply.text += message.get("content") or ""
            reply.reasoning += message.get("reasoning_content") or message.get("reasoning") or ""
            reply.finish = choice.get("finish_reason") or reply.finish
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                arguments = function.get("arguments")
                reply.tool_calls.append({"id": call.get("id"), "name": function.get("name"),
                                         "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)})
            self._take_logprobs(choice, reply)

    def _read_stream(self, response, reply):
        calls = {}   # index -> {"id", "name", "arguments"}
        while True:
            line = response.readline()
            if not line:
                break
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                reply.done = True
                break
            now = time.perf_counter()
            event = json.loads(data)
            if event.get("usage"):
                reply.usage = event["usage"]
                reply.usage_events.append(event["usage"].get("completion_tokens"))
            if event.get("timings"):
                reply.timings = event["timings"]
            if event.get("error"):
                reply.error = json.dumps(event["error"], ensure_ascii=False)[:600]
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                reply.finish = choice.get("finish_reason") or reply.finish
                content = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                progressed = bool(content or reasoning)
                for position, call in enumerate(delta.get("tool_calls") or []):
                    slot = calls.setdefault(call.get("index", position), {"id": None, "name": "", "arguments": ""})
                    function = call.get("function") or {}
                    slot["id"] = call.get("id") or slot["id"]
                    if function.get("name") and function["name"] != slot["name"]:
                        slot["name"] += function["name"]
                    arguments = function.get("arguments")
                    if arguments is not None:
                        slot["arguments"] += arguments if isinstance(arguments, str) else json.dumps(arguments)
                    progressed = True
                self._take_logprobs(choice, reply)
                if progressed:
                    if reply.t_first is None:
                        reply.t_first = now
                    else:
                        reply.gaps.append(now - reply.t_last)
                    if content and reply.t_first_content is None:
                        reply.t_first_content = now
                    reply.t_last = now
                    reply.events += 1
                    reply.text += content
                    reply.reasoning += reasoning
        reply.tool_calls = [calls[k] for k in sorted(calls)]
