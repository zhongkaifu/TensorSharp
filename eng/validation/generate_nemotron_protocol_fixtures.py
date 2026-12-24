"""Regenerate the Nemotron 3 prompt expectations with Python's Jinja2 (requires jinja2 3.1.6).

The templates are tokenizer.chat_template of NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MXFP4_MOE.gguf and of
NVIDIA-Nemotron-3-Nano-Omni-30B-A3B-Reasoning-UD-Q4_K_XL.gguf, unchanged. Each case is the body of an OpenAI chat request;
the context is built from it as Hugging Face's apply_chat_template and llama.cpp build theirs (a call's arguments parsed)."""
import json
from pathlib import Path
import jinja2
import jinja2.sandbox

fixtures = Path(__file__).resolve().parents[2] / "InferenceWeb.Tests" / "Fixtures" / "Nemotron"
environment = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
templates = {name: environment.from_string((fixtures / f"chat_template_{name}.jinja").read_text(encoding="utf-8"))
             for name in ("3_5_lightning", "3_nano_omni")}


def tool(name, description=None, parameters=None):
    function = {"name": name}
    if description is not None:
        function["description"] = description
    if parameters is not None:
        function["parameters"] = parameters
    return {"type": "function", "function": function}


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


system = lambda text: {"role": "system", "content": text}
user = lambda text: {"role": "user", "content": text}
assistant = lambda text, **more: {"role": "assistant", "content": text, **more}
result = lambda text, id="call_1": {"role": "tool", "tool_call_id": id, "content": text}

weather = tool("get_weather", "Get the current weather of a city.", {"type": "object", "properties": {
    "city": {"type": "string", "description": "The city"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["city"]})
clock = tool("time.now", "Get the time.", {"type": "object", "properties": {}})
trip = tool("book_trip", "  Book a trip.\nAsk first.  ", {"type": "object", "properties": {
    "passengers": {"type": "array", "description": " Who travels ", "minItems": 1, "items": {
        "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}}, "required": ["name"]}},
    "options": {"type": "object", "properties": {
        "seat": {"type": "string", "enum": ["aisle", "window"], "default": "window"}, "meals": {"type": "array", "items": {"type": "string"}}},
        "additionalProperties": False},
    "budget": {"type": ["number", "null"], "description": "Upper limit in €", "default": None, "multipleOf": 0.5},
    "days": {"type": "integer", "minimum": 1, "maximum": 30, "default": 7},
    "flexible": {"type": "boolean", "default": False},
    "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Note & \"remarks\""},
    "class": {"type": "string", "enum": ["经济舱", "商务舱"], "description": "舱位 <必填>"}},
    "required": ["passengers", "class"], "additionalProperties": False})
optional = tool("list_files", "List files.", {"type": "object", "properties": {"path": {"type": "string"}}, "required": []})

question = "What is the capital of France?"
arguments = {"text": "line one\n  line <two> & \"three\"", "count": 3, "ratio": 0.5, "whole": 2.0, "yes": True, "no": False, "none": None,
             "list": ["a", 1, False], "object": {"城市": "北京", "nested": {"x": [1, 2]}}, "empty": ""}
cases = {
    "plain": {"messages": [user(question)]},
    "system": {"messages": [system("Answer in one word."), user(question)]},
    "system-empty": {"messages": [system(""), user(question)]},
    "whitespace": {"messages": [system("  Be brief. \n"), user("\n  Two leading spaces,\n\ttabs and blank lines at the end \n\n")]},
    "unicode": {"messages": [system("用中文回答。"), user("法国的首都是哪里？🙂")]},
    "turns": {"messages": [user("2 + 3?"), assistant("5."), user("And 2 + 4?"), assistant(" 6. "), user("Sum of both?")]},
    "turns-system": {"messages": [system("Be brief."), user("2 + 3?"), assistant("5."), user("And 2 + 4?")]},
    "answer-with-think-tags": {"messages": [user("2 + 3?"), assistant("<think>\nTwo and three.\n</think>\n\n5."), user("And 2 + 4?")]},
    "answer-with-close-tag": {"messages": [user("2 + 3?"), assistant("Two and three.</think>5."), user("And 2 + 4?")]},
    "empty-answer": {"messages": [user("Hello"), assistant(""), user("Are you there?")]},
    "past-reasoning": {"messages": [user("2 + 3?"), assistant("5.", reasoning_content="Two and three."), user("And 2 + 4?")]},
    "system-later": {"messages": [user("2 + 3?"), assistant("5."), system("Now answer in French."), user("And 2 + 4?")]},
    "tools": {"messages": [user("Weather in Oslo?")], "tools": [weather]},
    "tools-system": {"messages": [system("Be brief."), user("Weather in Oslo?")], "tools": [weather, clock]},
    "tools-schemas": {"messages": [user("Book a trip.")], "tools": [trip, optional, tool("ping"), tool("noop", "Does nothing.")]},
    "call": {"messages": [user("Weather in Oslo?"), assistant(None, tool_calls=[call("get_weather", {"city": "Oslo"})]), result("Sunny, 21 C")],
             "tools": [weather]},
    "call-with-text": {"messages": [user("Weather and time in Oslo?"), assistant("I check both. ", tool_calls=[
        call("get_weather", {"city": "Oslo", "unit": "celsius"}, "a"), call("time.now", {}, "b")]), result("Sunny, 21 C", "a"), result("12:00", "b")],
        "tools": [weather, clock]},
    "call-argument-types": {"messages": [user("Go."), assistant("", tool_calls=[call("mixed", arguments)]), result("{\"ok\": true}")], "tools": [clock]},
    "call-then-turn": {"messages": [system("Be brief."), user("Weather in Oslo?"), assistant(" I look it up. ", tool_calls=[
        call("get_weather", {"city": "Oslo"})]), result("Sunny, 21 C"), assistant("Sunny, 21 °C."), user("And in Rome?")], "tools": [weather]},
    "call-with-reasoning": {"messages": [user("Weather in Oslo?"), assistant("", reasoning_content="I need the tool.", tool_calls=[
        call("get_weather", {"city": "Oslo"})]), result("Sunny, 21 C")], "tools": [weather]},
    "two-calls-in-turn": {"messages": [user("Weather in Oslo, then in Rome."), assistant("", tool_calls=[call("get_weather", {"city": "Oslo"}, "a")]),
        result("Sunny", "a"), assistant("Oslo is sunny. Now Rome.", tool_calls=[call("get_weather", {"city": "Rome"}, "b")]), result("Rain", "b")],
        "tools": [weather]},
    "past-call-with-reasoning": {"messages": [user("Weather in Oslo?"), assistant("I look.", reasoning_content="I need the tool.", tool_calls=[
        call("get_weather", {"city": "Oslo"})]), result("Sunny"), assistant("It is sunny.", reasoning_content="Good."), user("And in Rome?")],
        "tools": [weather]},
    "think-in-a-path": {"messages": [system("Files are in /srv/think."), user("Read /srv/think/notes and keep </think> as it is. ")]},
    "no-think-in-a-text": {"messages": [user(" Hello /no_think ")]},
    "image": {"messages": [user([{"type": "image"}, {"type": "text", "text": "\n What is this? "}])]},
    "image-only": {"messages": [user([{"type": "image"}, {"type": "text", "text": ""}])]},
    "images-and-audio": {"messages": [user([{"type": "image"}, {"type": "image"}, {"type": "audio"}, {"type": "text", "text": "Compare."}]),
        assistant("They differ."), user([{"type": "audio"}, {"type": "text", "text": "And this?"}])]},
}
# Omni takes /think and /no_think in a text as a switch of the generation prompt too, where TensorSharp follows the request's
# flag: these are compared with the flag that agrees. Only Omni's template knows media.
only_flag = {"think-in-a-path": True, "no-think-in-a-text": False}
only_omni = ("image", "image-only", "images-and-audio")


def context(request):
    messages = []
    for message in request["messages"]:
        message = dict(message)
        if message.get("tool_calls"):
            message["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}} for c in message["tool_calls"]]
        messages.append(message)
    out = {"messages": messages, "add_generation_prompt": True, "bos_token": "<s>", "eos_token": "<|im_end|>"}
    if "tools" in request:
        out["tools"] = request["tools"]
    return out


rows = []
for name, request in cases.items():
    for thinking in (False, True):
        if only_flag.get(name, thinking) != thinking:
            continue
        expected = {key: t.render(**context(request), enable_thinking=thinking) for key, t in templates.items()
                    if key == "3_nano_omni" or name not in only_omni}
        rows.append({"name": name, "thinking": thinking, "request": request, "expected": expected})
(fixtures / "chat_reference.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {len(rows)} requests for {len(templates)} templates with Jinja2 {jinja2.__version__}.")
