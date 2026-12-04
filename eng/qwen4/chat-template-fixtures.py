#!/usr/bin/env python3
"""Reference renders of the Qwen4 (qwen4exp) chat template for InferenceWeb.Tests/Qwen4ChatProtocolTests.

Each case is an OpenAI chat-completions request body. It is rendered the way an OpenAI server built on Hugging Face
renders it (vLLM, SGLang): `chat_template_kwargs` and the flat `reasoning_effort` go to the template as variables,
`tool_calls[].function.arguments` JSON strings are decoded to the dicts the template reads, and the template is
compiled by transformers' own Jinja environment (`{% generation %}` included). The template is the GGUF's embedded
`tokenizer.chat_template` (InferenceWeb.Tests/Fixtures/Qwen4/chat_template.jinja), the same text llama.cpp ships as
models/templates/Qwen4-35B-A3B.jinja.

Usage (any Python with transformers >= 5 and jinja2):
  python eng/qwen4/chat-template-fixtures.py InferenceWeb.Tests/Fixtures/Qwen4/chat_template.jinja \
      > InferenceWeb.Tests/Fixtures/Qwen4/chat_reference.json
"""
import json
import sys

import transformers
from transformers.utils.chat_template_utils import _compile_jinja_template

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Current local time in a timezone.",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
    },
}


def user(text):
    return {"role": "user", "content": text}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


CASES = [
    ("user_default", {"messages": [user("Hello")]}),
    ("user_on", {"messages": [user("Hello")], "chat_template_kwargs": {"enable_thinking": True}}),
    ("user_off", {"messages": [user("Hello")], "chat_template_kwargs": {"enable_thinking": False}}),
    ("effort_low", {"messages": [user("Hello")], "reasoning_effort": "low"}),
    ("effort_high", {"messages": [user("Hello")], "reasoning_effort": "high"}),
    ("effort_xhigh", {"messages": [user("Hello")], "reasoning_effort": "xhigh"}),
    ("effort_off", {"messages": [user("Hello")], "reasoning_effort": "off"}),
    ("system_user_off", {
        "messages": [{"role": "system", "content": "You are a concise assistant."}, user("What is 2+2?")],
        "chat_template_kwargs": {"enable_thinking": False}}),
    ("developer_user_on", {
        "messages": [{"role": "developer", "content": "Answer in French."}, user("What is 2+2?")],
        "chat_template_kwargs": {"enable_thinking": True}}),
    ("multi_turn_reasoning_on", {
        "messages": [user("Hi"), {"role": "assistant", "content": "Hello! How can I help?", "reasoning_content": "The user greets me."},
                     user("Name a color.")],
        "chat_template_kwargs": {"enable_thinking": True}}),
    ("multi_turn_off", {
        "messages": [user("Hi"), {"role": "assistant", "content": "Hello! How can I help?"}, user("Name a color.")],
        "chat_template_kwargs": {"enable_thinking": False}}),
    ("tools_off", {"messages": [user("What's the weather in Paris?")], "tools": [WEATHER],
                   "chat_template_kwargs": {"enable_thinking": False}}),
    ("tools_on", {"messages": [user("What's the weather in Paris?")], "tools": [WEATHER, TIME],
                  "chat_template_kwargs": {"enable_thinking": True}}),
    ("tool_round_on", {
        "messages": [user("What's the weather in Paris?"),
                     {"role": "assistant", "content": "", "reasoning_content": "I should call the weather tool.",
                      "tool_calls": [call("call_1", "get_weather", {"city": "Paris", "unit": "celsius"})]},
                     {"role": "tool", "tool_call_id": "call_1", "content": "{\"temperature\": 21, \"condition\": \"sunny\"}"}],
        "tools": [WEATHER], "chat_template_kwargs": {"enable_thinking": True}}),
    ("tool_round_off", {
        "messages": [user("What's the weather in Paris?"),
                     {"role": "assistant", "content": None,
                      "tool_calls": [call("call_1", "get_weather", {"city": "Paris"})]},
                     {"role": "tool", "tool_call_id": "call_1", "content": "21 C, sunny"}],
        "tools": [WEATHER], "chat_template_kwargs": {"enable_thinking": False}}),
    ("parallel_calls_on", {
        "messages": [user("Weather in Paris and the time in Tokyo?"),
                     {"role": "assistant", "content": "Let me check both.", "reasoning_content": "Two tools.",
                      "tool_calls": [call("call_a", "get_weather", {"city": "Paris"}), call("call_b", "get_time", {"tz": "Asia/Tokyo"})]},
                     {"role": "tool", "tool_call_id": "call_a", "content": "18 C"},
                     {"role": "tool", "tool_call_id": "call_b", "content": "21:04"},
                     {"role": "assistant", "content": "Paris is 18 C and it is 21:04 in Tokyo.", "reasoning_content": "Report both."},
                     user("Thanks!")],
        "tools": [WEATHER, TIME], "chat_template_kwargs": {"enable_thinking": True}}),
]


def kwargs_of(request):
    kw = dict(request.get("chat_template_kwargs") or {})
    if "reasoning_effort" in request and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = request["reasoning_effort"]
    return kw


def template_messages(request):
    out = []
    for m in request["messages"]:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                c = json.loads(json.dumps(c))
                if isinstance(c["function"].get("arguments"), str):
                    c["function"]["arguments"] = json.loads(c["function"]["arguments"])
                calls.append(c)
            m["tool_calls"] = calls
        out.append(m)
    return out


def main():
    path = sys.argv[1]
    template_text = open(path, encoding="utf-8").read()
    template = _compile_jinja_template(template_text)
    cases = []
    for name, request in CASES:
        request = dict(request)
        request.setdefault("add_generation_prompt", True)
        rendered = template.render(messages=template_messages(request), tools=request.get("tools"),
                                   add_generation_prompt=request["add_generation_prompt"], **kwargs_of(request))
        cases.append({"name": name, "request": request, "expected": rendered})
    json.dump({
        "generator": "eng/qwen4/chat-template-fixtures.py",
        "source": "transformers %s _compile_jinja_template (the HF / vLLM / SGLang render path)" % transformers.__version__,
        "template": "the Qwen4-35B-A3B GGUF's tokenizer.chat_template (unsloth/Qwen4-35B-A3B-GGUF; llama.cpp models/templates/Qwen4-35B-A3B.jinja)",
        "cases": cases,
    }, sys.stdout, indent=1, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
