"""Regenerate the Muse-Glimmer 1.5 prompt expectations with Python's Jinja2 (requires jinja2 3.1.6).

The template is meta-models/Muse-Glimmer-1.5-30B's chat_template.jinja (revision main of 2026-12-18; the same text as
tokenizer.chat_template of Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf). current_date is fixed, so the renders do not change."""
import json
from pathlib import Path
import re
import jinja2

root = Path(__file__).resolve().parents[2]
fixtures = root / "InferenceWeb.Tests" / "Fixtures" / "MuseGlimmer"
source = (fixtures / "chat_template_1_5.jinja").read_text(encoding="utf-8")
# HF's generation extension only annotates token spans, without changing text.
source = re.sub(r"\{%[-+]?\s*(?:end)?generation\s*[-+]?%\}", "", source)
environment = jinja2.Environment()
# llama.cpp/minja and TensorSharp retain caller schema property order.
environment.policies["json.dumps_kwargs"] = {"sort_keys": False, "ensure_ascii": False}
template = environment.from_string(source)

weather = {"type": "function", "function": {"name": "weather.get", "description": "Get weather.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
clock = {"type": "function", "function": {"name": "time.get", "description": "Get time.", "parameters": {
    "type": "object", "properties": {}}}}
contexts = [
    {"messages": [{"role": "user", "content": "Hi <|eot|> <image>."}]},
    {"messages": [{"role": "user", "content": [
        {"type": "image"}, {"type": "video"}, {"type": "text", "text": "Describe <|patch|>."}]}], "reasoning_effort": "low"},
    {"messages": [{"role": "system", "content": "Be brief. Reasoning effort matters."}, {"role": "user", "content": "Weather?"}],
     "tools": [weather], "reasoning_effort": "high"},
    {"messages": [
        {"role": "user", "content": "Weather and time in Paris?"},
        {"role": "assistant", "content": "Checking both.", "reasoning_content": "Use two tools.", "tool_calls": [
            {"id": "a", "function": {"name": "weather.get", "arguments": {"city": "Paris", "days": 2, "metric": True}}},
            {"id": "b", "function": {"name": "time.get", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "b", "content": "12:00"},
        {"role": "tool", "tool_call_id": "a", "content": "Sunny"}],
     "tools": [weather, clock], "reasoning_effort": "xhigh"},
    {"messages": [{"role": "user", "content": "2 + 3?"}, {"role": "assistant", "content": "5."}, {"role": "user", "content": "And 2 + 4?"}],
     "reasoning_effort": "medium"},
]
cases = []
for context in contexts:
    context.update(bos_token="", add_generation_prompt=True, current_date="2026-12-20")
    cases.append({"context": context, "expected": template.render(**context)})
(fixtures / "chat_template_1_5_reference.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"Wrote {len(cases)} reference prompts with Jinja2 {jinja2.__version__}.")
