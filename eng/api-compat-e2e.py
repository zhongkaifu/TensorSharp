#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""End-to-end check of a running TensorSharp server through the official client SDKs.

Drives the Anthropic Messages API (POST /v1/messages, /v1/messages/count_tokens, the
Anthropic shape of GET /v1/models) with the `anthropic` SDK, and the OpenAI-compatible
routes (Chat Completions, Responses, models) with the `openai` SDK, then writes a JSON
report. Every check is a real request against the hosted model; nothing is mocked.

  python eng/api-compat-e2e.py --base-url http://127.0.0.1:8080 \
      --out artifacts/api-compat/report.json [--vision] [--thinking]

Requirements: `pip install anthropic openai`. --vision sends a generated image (the hosted
model needs its projector, --mmproj); --thinking asks for reasoning (a thinking model).
Checks whose outcome depends on the model's wording (it calls the tool, it names the colour)
are marked "model" in the report; protocol checks are marked "protocol".
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
import traceback
import urllib.error
import urllib.request
import zlib

import anthropic
import openai

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name, e.g. Paris"}},
        "required": ["city"],
    },
}
OPENAI_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": WEATHER_TOOL["name"],
        "description": WEATHER_TOOL["description"],
        "parameters": WEATHER_TOOL["input_schema"],
    },
}
RESPONSES_WEATHER_TOOL = {"type": "function", **OPENAI_WEATHER_TOOL["function"]}
WEATHER_RESULT = "Sunny, 22 degrees Celsius, light wind."


def red_png(size: int = 64) -> bytes:
    """A solid red square as a PNG, without an imaging library."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    row = b"\x00" + b"\xff\x00\x00" * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b""))


class Report:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def run(self, name: str, kind: str, fn) -> None:
        started = time.time()
        try:
            detail = fn()
            ok = True
        except AssertionError as ex:
            ok, detail = False, f"assertion: {ex}"
        except Exception as ex:  # noqa: BLE001 - every failure is reported, none stops the run
            ok, detail = False, f"{type(ex).__name__}: {ex}\n{traceback.format_exc(limit=3)}"
        entry = {"name": name, "kind": kind, "ok": ok, "seconds": round(time.time() - started, 2), "detail": detail}
        self.checks.append(entry)
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] ({kind}) {name} ({entry['seconds']}s)" + ("" if ok else f"\n       {str(detail)[:600]}"), flush=True)


def raw(base_url: str, method: str, path: str, body: dict | None = None, headers: dict | None = None):
    request = urllib.request.Request(base_url + path, method=method,
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={"content-type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, dict(response.headers), response.read().decode()
    except urllib.error.HTTPError as ex:
        return ex.code, dict(ex.headers), ex.read().decode()


def sse_events(text: str) -> list[tuple[str, dict]]:
    events, name = [], None
    for line in text.split("\n"):
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: ") and line != "data: [DONE]":
            events.append((name, json.loads(line[6:])))
            name = None
    return events


def text_of(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", help="model id (default: the first id GET /v1/models lists)")
    parser.add_argument("--out", help="JSON report path")
    parser.add_argument("--vision", action="store_true", help="send an image (the model needs --mmproj)")
    parser.add_argument("--thinking", action="store_true", help="ask for reasoning (a thinking model)")
    parser.add_argument("--only", choices=["anthropic", "openai"], help="run one API's checks")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    status, _, body = raw(base, "GET", "/v1/models")
    assert status == 200, body
    model = args.model or json.loads(body)["data"][0]["id"]
    print(f"model: {model}  server: {base}", flush=True)

    claude = anthropic.Anthropic(base_url=base, api_key="not-needed", max_retries=0, timeout=600)
    oai = openai.OpenAI(base_url=base + "/v1", api_key="not-needed", max_retries=0, timeout=600)
    report = Report()
    png = base64.b64encode(red_png()).decode()

    # ------------------------------------------------------------------ Anthropic
    def a_models():
        page = claude.models.list()
        ids = [m.id for m in page.data]
        assert model in ids, ids
        one = claude.models.retrieve(model)
        assert one.type == "model" and one.id == model, one
        st, _, b = raw(base, "GET", "/v1/models", headers={"anthropic-version": "2023-06-01"})
        assert st == 200 and "has_more" in json.loads(b), b
        st, _, b = raw(base, "GET", "/v1/models/claude-not-hosted", headers={"anthropic-version": "2023-06-01"})
        assert st == 404 and json.loads(b)["error"]["type"] == "not_found_error", (st, b)
        return {"ids": ids, "created_at": str(one.created_at)}

    def a_basic():
        msg = claude.messages.create(model=model, max_tokens=64,
                                     messages=[{"role": "user", "content": "What is 17 * 23? Reply with just the number."}])
        text = text_of(msg)
        assert msg.type == "message" and msg.role == "assistant" and msg.id.startswith("msg_"), msg
        assert msg.stop_reason == "end_turn", msg.stop_reason
        assert msg.usage.input_tokens > 0 and msg.usage.output_tokens > 0, msg.usage
        assert "391" in text, text
        return {"text": text, "usage": msg.usage.model_dump()}

    def a_stream():
        with claude.messages.stream(model=model, max_tokens=128,
                                    messages=[{"role": "user", "content": "Name three primary colors, comma separated."}]) as stream:
            streamed = "".join(stream.text_stream)
            final = stream.get_final_message()
        assert streamed and streamed == text_of(final), (streamed, text_of(final))
        assert final.stop_reason == "end_turn", final.stop_reason
        assert final.usage.output_tokens > 0, final.usage
        return {"text": streamed, "usage": final.usage.model_dump()}

    def a_raw_stream_events():
        st, headers, b = raw(base, "POST", "/v1/messages",
                             {"model": model, "max_tokens": 32, "stream": True,
                              "messages": [{"role": "user", "content": "Say hi."}]},
                             {"anthropic-version": "2023-06-01", "x-api-key": "not-needed"})
        assert st == 200 and headers.get("Content-Type", headers.get("content-type", "")).startswith("text/event-stream"), (st, headers)
        names = [n for n, _ in sse_events(b) if n != "ping"]
        assert names[0] == "message_start" and names[-1] == "message_stop" and names[-2] == "message_delta", names
        assert all(d["type"] == n for n, d in sse_events(b)), "event name differs from data.type"
        return {"events": sorted(set(names))}

    def a_system_and_multiturn():
        msg = claude.messages.create(
            model=model, max_tokens=64,
            system=[{"type": "text", "text": "You are a test fixture."},
                    {"type": "text", "text": "Always end every reply with the word BANANA.", "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "My name is Zed."},
                      {"role": "assistant", "content": "Nice to meet you, Zed. BANANA"},
                      {"role": "user", "content": "What is my name?"}])
        text = text_of(msg)
        assert "Zed" in text, text
        assert "BANANA" in text.upper(), text
        return {"text": text}

    def a_stop_sequences():
        msg = claude.messages.create(model=model, max_tokens=64, stop_sequences=["5"],
                                     messages=[{"role": "user", "content": "Count from 1 to 10, separated by commas, nothing else."}])
        text = text_of(msg)
        assert msg.stop_reason == "stop_sequence" and msg.stop_sequence == "5", (msg.stop_reason, msg.stop_sequence, text)
        assert "4" in text and "5" not in text, text
        return {"text": text}

    def a_max_tokens():
        msg = claude.messages.create(model=model, max_tokens=5,
                                     messages=[{"role": "user", "content": "Write a long story about a dragon."}])
        assert msg.stop_reason == "max_tokens", msg.stop_reason
        assert msg.usage.output_tokens <= 5, msg.usage
        return {"text": text_of(msg)}

    def a_tool_loop(stream: bool):
        def ask(messages):
            if stream:
                with claude.messages.stream(model=model, max_tokens=256, tools=[WEATHER_TOOL], messages=messages) as s:
                    for _ in s:
                        pass
                    return s.get_final_message()
            return claude.messages.create(model=model, max_tokens=256, tools=[WEATHER_TOOL], messages=messages)
        messages = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        first = ask(messages)
        calls = [b for b in first.content if b.type == "tool_use"]
        assert first.stop_reason == "tool_use" and calls, (first.stop_reason, first.content)
        call = calls[0]
        assert call.name == "get_weather" and "paris" in str(call.input.get("city", "")).lower(), call
        assert call.id.startswith("toolu_"), call.id
        messages += [{"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in first.content]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": WEATHER_RESULT}]}]
        second = ask(messages)
        text = text_of(second)
        assert second.stop_reason == "end_turn", second.stop_reason
        assert "22" in text or "sunny" in text.lower(), text
        return {"call": call.model_dump(), "answer": text}

    def a_parallel_tools():
        msg = claude.messages.create(model=model, max_tokens=400, tools=[WEATHER_TOOL],
                                     messages=[{"role": "user", "content": "Get the weather in Paris and in Rome. Call the tool once per city, in parallel."}])
        cities = sorted(str(b.input.get("city")) for b in msg.content if b.type == "tool_use")
        assert len(cities) >= 2, cities
        single = claude.messages.create(model=model, max_tokens=400, tools=[WEATHER_TOOL],
                                        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                                        messages=[{"role": "user", "content": "Get the weather in Paris and in Rome. Call the tool once per city, in parallel."}])
        assert sum(1 for b in single.content if b.type == "tool_use") <= 1, single.content
        return {"cities": cities}

    def a_tool_choice():
        msg = claude.messages.create(model=model, max_tokens=256, tools=[WEATHER_TOOL],
                                     tool_choice={"type": "tool", "name": "get_weather"},
                                     messages=[{"role": "user", "content": "What's the weather in Tokyo?"}])
        assert any(b.type == "tool_use" and b.name == "get_weather" for b in msg.content), msg.content
        none = claude.messages.create(model=model, max_tokens=64, tools=[WEATHER_TOOL], tool_choice={"type": "none"},
                                      messages=[{"role": "user", "content": "Say OK."}])
        assert not any(b.type == "tool_use" for b in none.content), none.content
        return {"stop_reason": msg.stop_reason}

    def a_vision():
        msg = claude.messages.create(model=model, max_tokens=32, messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}},
            {"type": "text", "text": "What color is this image? Answer with one word."}]}])
        text = text_of(msg)
        assert "red" in text.lower(), text
        return {"text": text}

    def a_document():
        msg = claude.messages.create(model=model, max_tokens=48, messages=[{"role": "user", "content": [
            {"type": "document", "title": "Memo", "source": {"type": "text", "media_type": "text/plain",
                                                              "data": "The vault code is 7316. Do not share it."}},
            {"type": "text", "text": "What is the vault code in the memo? Reply with just the number."}]}])
        text = text_of(msg)
        assert "7316" in text, text
        return {"text": text}

    def a_count_tokens():
        messages = [{"role": "user", "content": "How many tokens is this sentence?"}]
        counted = claude.messages.count_tokens(model=model, messages=messages, tools=[WEATHER_TOOL])
        msg = claude.messages.create(model=model, max_tokens=8, messages=messages, tools=[WEATHER_TOOL])
        charged = msg.usage.input_tokens + (msg.usage.cache_read_input_tokens or 0)
        assert counted.input_tokens == charged, (counted.input_tokens, msg.usage)
        return {"input_tokens": counted.input_tokens, "usage": msg.usage.model_dump()}

    def a_prefix_reuse():
        system = "You are a careful assistant. " * 40
        messages = [{"role": "user", "content": "Reply with the word ready."}]
        claude.messages.create(model=model, max_tokens=8, system=system, messages=messages)
        again = claude.messages.create(model=model, max_tokens=8, system=system, messages=messages)
        assert (again.usage.cache_read_input_tokens or 0) > 0, again.usage
        return {"usage": again.usage.model_dump()}

    def a_thinking(stream: bool):
        kwargs = dict(model=model, max_tokens=2048, thinking={"type": "enabled", "budget_tokens": 1024},
                      messages=[{"role": "user", "content": "What is 17 * 23? Think it through, then give the number."}])
        if stream:
            kinds = set()
            with claude.messages.stream(**kwargs) as s:
                for event in s:
                    if event.type == "content_block_delta":
                        kinds.add(event.delta.type)
                msg = s.get_final_message()
            assert {"thinking_delta", "signature_delta", "text_delta"} <= kinds, kinds
        else:
            msg = claude.messages.create(**kwargs)
        types = [b.type for b in msg.content]
        assert types[0] == "thinking" and "text" in types, types
        assert msg.content[0].thinking and msg.content[0].signature, msg.content[0]
        assert "391" in text_of(msg), text_of(msg)
        follow = claude.messages.create(model=model, max_tokens=1024, thinking={"type": "enabled", "budget_tokens": 512},
                                        messages=kwargs["messages"] + [
                                            {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in msg.content]},
                                            {"role": "user", "content": "And 17 * 24?"}])
        assert "408" in text_of(follow), text_of(follow)
        return {"blocks": types, "thinking_chars": len(msg.content[0].thinking)}

    def a_errors():
        found = []
        try:
            claude.messages.create(model="claude-not-hosted", max_tokens=8, messages=[{"role": "user", "content": "hi"}])
        except anthropic.NotFoundError as ex:
            found.append(("not_found", ex.body["error"]["type"]))
        try:
            claude.messages.create(model=model, max_tokens=0, messages=[{"role": "user", "content": "hi"}])
        except anthropic.BadRequestError as ex:
            found.append(("max_tokens", ex.body["error"]["type"]))
        try:
            claude.messages.create(model=model, max_tokens=8, messages=[{"role": "user", "content": "Count"},
                                                                         {"role": "assistant", "content": "1, 2,"}])
        except anthropic.BadRequestError as ex:
            found.append(("prefill", ex.body["error"]["type"]))
        try:
            claude.messages.create(model=model, max_tokens=8, messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "!!not-base64!!"}}]}])
        except anthropic.BadRequestError as ex:
            found.append(("bad_image", ex.body["error"]["type"]))
        assert found == [("not_found", "not_found_error"), ("max_tokens", "invalid_request_error"),
                         ("prefill", "invalid_request_error"), ("bad_image", "invalid_request_error")], found
        return {"errors": found}

    def a_agent_client_shape():
        """What an agent client such as Claude Code sends: beta headers, metadata, cache_control on
        system and tool_result blocks, JSON Schema drafts with $schema, a large max_tokens, server
        tools mixed with custom ones, and fields this server does not use."""
        bash = {"name": "Bash", "description": "Run a shell command and return its output.",
                "input_schema": {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                                 "additionalProperties": False, "required": ["command"],
                                 "properties": {"command": {"type": "string", "description": "The command to run"},
                                                "timeout": {"type": "number"}}}}
        read = {"name": "Read", "description": "Read a file from the local filesystem.",
                "input_schema": {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                                 "additionalProperties": False, "required": ["file_path"],
                                 "properties": {"file_path": {"type": "string"}}}}
        body = {
            "model": model, "max_tokens": 32000, "stream": True, "temperature": 1,
            "metadata": {"user_id": "user_local_session_0"},
            "system": [{"type": "text", "text": "You are an interactive CLI agent.", "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": "Use the Bash tool to run commands. Be concise.", "cache_control": {"type": "ephemeral"}}],
            "tools": [bash, read, {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "<system-reminder>The working directory is /tmp/project.</system-reminder>"},
                {"type": "text", "text": "List the files in the working directory.", "cache_control": {"type": "ephemeral"}}]}],
            "context_management": {"edits": []},
        }
        headers = {"anthropic-version": "2023-06-01", "x-api-key": "not-needed",
                   "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14"}
        st, _, b = raw(base, "POST", "/v1/messages?beta=true", body, headers)
        assert st == 200, (st, b[:600])
        events = sse_events(b)
        starts = [d["content_block"] for n, d in events if n == "content_block_start"]
        tools_used = [s for s in starts if s["type"] == "tool_use"]
        assert tools_used and tools_used[0]["name"] == "Bash", starts
        index = [d["index"] for n, d in events if n == "content_block_start" and d["content_block"]["type"] == "tool_use"][0]
        arguments = json.loads("".join(d["delta"]["partial_json"] for n, d in events
                                       if n == "content_block_delta" and d["index"] == index))
        assert "ls" in arguments["command"], arguments
        # The result comes back as an array of text blocks carrying cache_control, as such clients send it.
        body["messages"] += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": tools_used[0]["id"], "name": "Bash", "input": arguments}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tools_used[0]["id"], "content": [
                {"type": "text", "text": "README.md\nmain.py\nrequirements.txt", "cache_control": {"type": "ephemeral"}}]}]}]
        st, _, b = raw(base, "POST", "/v1/messages?beta=true", body, headers)
        assert st == 200, (st, b[:600])
        events = sse_events(b)
        answer = "".join(d["delta"].get("text", "") for n, d in events if n == "content_block_delta")
        stop = [d["delta"]["stop_reason"] for n, d in events if n == "message_delta"]
        usage = [d["usage"] for n, d in events if n == "message_delta"][0]
        assert stop == ["end_turn"] and "main.py" in answer, (stop, answer)
        return {"command": arguments["command"], "answer": answer, "usage": usage}

    if args.only in (None, "anthropic"):
        report.run("anthropic: models list/retrieve", "protocol", a_models)
        report.run("anthropic: agent-client request shape (Claude Code style)", "model", a_agent_client_shape)
        report.run("anthropic: messages.create", "protocol", a_basic)
        report.run("anthropic: messages.stream", "protocol", a_stream)
        report.run("anthropic: raw SSE event order", "protocol", a_raw_stream_events)
        report.run("anthropic: system blocks + multi-turn", "model", a_system_and_multiturn)
        report.run("anthropic: stop_sequences", "protocol", a_stop_sequences)
        report.run("anthropic: max_tokens", "protocol", a_max_tokens)
        report.run("anthropic: tool loop", "model", lambda: a_tool_loop(False))
        report.run("anthropic: tool loop (stream)", "model", lambda: a_tool_loop(True))
        report.run("anthropic: parallel tool_use / disable_parallel_tool_use", "model", a_parallel_tools)
        report.run("anthropic: tool_choice tool / none", "model", a_tool_choice)
        report.run("anthropic: text document block", "model", a_document)
        if args.vision:
            report.run("anthropic: base64 image", "model", a_vision)
        report.run("anthropic: count_tokens = charged input", "protocol", a_count_tokens)
        report.run("anthropic: prefix cache read tokens", "protocol", a_prefix_reuse)
        if args.thinking:
            report.run("anthropic: thinking", "model", lambda: a_thinking(False))
            report.run("anthropic: thinking (stream)", "model", lambda: a_thinking(True))
        report.run("anthropic: error envelopes", "protocol", a_errors)

    # ------------------------------------------------------------------ OpenAI
    def o_models():
        ids = [m.id for m in oai.models.list().data]
        assert model in ids, ids
        one = oai.models.retrieve(model)
        assert one.id == model and one.object == "model" and one.created > 0, one
        try:
            oai.models.retrieve("gpt-not-hosted")
            raise AssertionError("expected 404")
        except openai.NotFoundError:
            pass
        return {"ids": ids}

    def o_chat():
        r = oai.chat.completions.create(model=model, max_tokens=64,
                                        messages=[{"role": "system", "content": "Be terse."},
                                                  {"role": "user", "content": "What is 17 * 23? Reply with just the number."}])
        text = r.choices[0].message.content
        assert r.choices[0].finish_reason == "stop" and "391" in text, (r.choices[0].finish_reason, text)
        assert r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0, r.usage
        return {"text": text, "usage": r.usage.model_dump()}

    def o_chat_stream():
        chunks = list(oai.chat.completions.create(model=model, max_tokens=64, stream=True, stream_options={"include_usage": True},
                                                  messages=[{"role": "user", "content": "Name three primary colors, comma separated."}]))
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        finish = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
        assert text and finish == ["stop"], (text, finish)
        assert chunks[-1].usage and chunks[-1].usage.completion_tokens > 0, chunks[-1]
        return {"text": text}

    def o_stop_and_length():
        r = oai.chat.completions.create(model=model, max_tokens=64, stop=["5"],
                                        messages=[{"role": "user", "content": "Count from 1 to 10, separated by commas, nothing else."}])
        text = r.choices[0].message.content
        assert r.choices[0].finish_reason == "stop" and "5" not in text and "4" in text, text
        r = oai.chat.completions.create(model=model, max_tokens=5,
                                        messages=[{"role": "user", "content": "Write a long story about a dragon."}])
        assert r.choices[0].finish_reason == "length", r.choices[0].finish_reason
        return {"stop_text": text}

    def o_chat_tools(stream: bool):
        messages = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        if stream:
            calls: dict[int, dict] = {}
            finish = None
            for c in oai.chat.completions.create(model=model, max_tokens=256, tools=[OPENAI_WEATHER_TOOL], messages=messages, stream=True):
                if not c.choices:
                    continue
                finish = c.choices[0].finish_reason or finish
                for d in c.choices[0].delta.tool_calls or []:
                    slot = calls.setdefault(d.index, {"id": None, "name": "", "arguments": ""})
                    slot["id"] = d.id or slot["id"]
                    slot["name"] += (d.function.name or "") if d.function else ""
                    slot["arguments"] += (d.function.arguments or "") if d.function else ""
            assert finish == "tool_calls" and calls, (finish, calls)
            call = calls[0]
            tool_calls = [{"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]
        else:
            r = oai.chat.completions.create(model=model, max_tokens=256, tools=[OPENAI_WEATHER_TOOL], messages=messages)
            assert r.choices[0].finish_reason == "tool_calls", r.choices[0]
            c = r.choices[0].message.tool_calls[0]
            call = {"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
            tool_calls = [c.model_dump()]
        assert call["name"] == "get_weather" and "paris" in json.loads(call["arguments"])["city"].lower(), call
        messages += [{"role": "assistant", "content": None, "tool_calls": tool_calls},
                     {"role": "tool", "tool_call_id": call["id"], "content": WEATHER_RESULT}]
        r = oai.chat.completions.create(model=model, max_tokens=256, tools=[OPENAI_WEATHER_TOOL], messages=messages)
        text = r.choices[0].message.content or ""
        assert r.choices[0].finish_reason == "stop" and ("22" in text or "sunny" in text.lower()), text
        return {"call": call, "answer": text}

    def o_json_mode():
        r = oai.chat.completions.create(
            model=model, max_tokens=128,
            response_format={"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": {
                "type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                "required": ["city", "country"], "additionalProperties": False}}},
            messages=[{"role": "user", "content": "Give the capital of France as JSON."}])
        data = json.loads(r.choices[0].message.content)
        assert set(data) == {"city", "country"} and "paris" in data["city"].lower(), data
        return data

    def o_vision():
        r = oai.chat.completions.create(model=model, max_tokens=32, messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
            {"type": "text", "text": "What color is this image? Answer with one word."}]}])
        text = r.choices[0].message.content
        assert "red" in text.lower(), text
        return {"text": text}

    def o_bad_image():
        try:
            oai.chat.completions.create(model=model, max_tokens=8, messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!not-base64!!"}}]}])
            raise AssertionError("expected 400")
        except openai.BadRequestError as ex:
            return {"status": ex.status_code, "body": ex.body}

    def o_responses():
        r = oai.responses.create(model=model, max_output_tokens=64, instructions="Be terse.",
                                 input="What is 17 * 23? Reply with just the number.")
        assert r.status == "completed" and "391" in r.output_text, (r.status, r.output_text)
        events = list(oai.responses.create(model=model, max_output_tokens=64, stream=True,
                                           input="Name three primary colors, comma separated."))
        kinds = [e.type for e in events]
        assert kinds[0] == "response.created" and kinds[-1] == "response.completed", kinds
        deltas = "".join(e.delta for e in events if e.type == "response.output_text.delta")
        assert deltas and deltas == events[-1].response.output_text, (deltas, events[-1].response.output_text)
        return {"text": r.output_text, "streamed": deltas}

    def o_responses_tool_loop(stream: bool):
        conversation: list = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
        if stream:
            done = [e for e in oai.responses.create(model=model, max_output_tokens=256, tools=[RESPONSES_WEATHER_TOOL],
                                                    input=conversation, stream=True) if e.type == "response.completed"]
            first = done[0].response
        else:
            first = oai.responses.create(model=model, max_output_tokens=256, tools=[RESPONSES_WEATHER_TOOL], input=conversation)
        calls = [o for o in first.output if o.type == "function_call"]
        assert calls and calls[0].name == "get_weather", first.output
        # Stateless loop: the response's items go back as input with an output per call.
        conversation += [o.model_dump(exclude_none=True) for o in first.output]
        conversation += [{"type": "function_call_output", "call_id": c.call_id, "output": WEATHER_RESULT} for c in calls]
        second = oai.responses.create(model=model, max_output_tokens=256, tools=[RESPONSES_WEATHER_TOOL], input=conversation)
        assert not [o for o in second.output if o.type == "function_call"], second.output
        text = second.output_text
        assert "22" in text or "sunny" in text.lower(), text
        return {"call": calls[0].arguments, "answer": text}

    def o_responses_vision():
        r = oai.responses.create(model=model, max_output_tokens=32, input=[{"role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64," + png},
            {"type": "input_text", "text": "What color is this image? Answer with one word."}]}])
        assert "red" in r.output_text.lower(), r.output_text
        return {"text": r.output_text}

    def o_ollama():
        st, _, b = raw(base, "POST", "/api/chat/ollama", {"model": model, "stream": False,
                                                    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]})
        assert st == 200 and "391" in json.loads(b)["message"]["content"], (st, b[:400])
        return {"content": json.loads(b)["message"]["content"]}

    if args.only in (None, "openai"):
        report.run("openai: models list/retrieve", "protocol", o_models)
        report.run("openai: chat.completions", "protocol", o_chat)
        report.run("openai: chat.completions stream + usage", "protocol", o_chat_stream)
        report.run("openai: stop / length", "protocol", o_stop_and_length)
        report.run("openai: chat tool loop", "model", lambda: o_chat_tools(False))
        report.run("openai: chat tool loop (stream)", "model", lambda: o_chat_tools(True))
        report.run("openai: json_schema response_format", "model", o_json_mode)
        if args.vision:
            report.run("openai: image_url data URI", "model", o_vision)
            report.run("openai: responses input_image", "model", o_responses_vision)
        report.run("openai: invalid base64 image is 400", "protocol", o_bad_image)
        report.run("openai: responses create + stream", "protocol", o_responses)
        report.run("openai: responses stateless tool loop", "model", lambda: o_responses_tool_loop(False))
        report.run("openai: responses stateless tool loop (stream)", "model", lambda: o_responses_tool_loop(True))
        report.run("ollama: /api/chat/ollama", "protocol", o_ollama)

    failed = [c for c in report.checks if not c["ok"]]
    print(f"\n{len(report.checks) - len(failed)}/{len(report.checks)} checks passed", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"base_url": base, "model": model, "anthropic_sdk": anthropic.__version__,
                       "openai_sdk": openai.__version__, "checks": report.checks}, f, indent=2, default=str)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
