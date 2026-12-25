"""The two run profiles. `quick` is a smoke test of every suite in minutes; `full` is the measured comparison.

A profile is a flat dict of knobs; --set key=json overrides one for a run (and is recorded in the run row). Sizes named in
tokens are nominal: the prompt is cut to tokens * chars_per_token characters of the harness corpus (model spec, default
below), and every row stores the token count the engine reported.
"""
from __future__ import annotations

import json

DEFAULT_CHARS_PER_TOKEN = {"en": 4.6, "zh": 1.45}

COMMON = {
    "repeats": 3,                       # measured requests per timing cell (median, min-max reported)
    "request_timeout_s": 1800,
    "memory_interval_s": 5,
    "context_reserve_tokens": 1024,     # room kept for the chat template and the reply when a prompt is sized to the context
    "agent.max_tokens": 2048,           # per turn: a model that pastes a small file into a tool call needs the room
    "agent.repeats": 1,
}

QUICK = {
    **COMMON,
    "ctx_cap": 16384,                   # launch context = min(model ctx, ctx_cap)
    "parallel": 4,                      # server slots / largest concurrency level
    "speed.ready.warm": 1, "speed.ready.cold": 0,
    "speed.prefill.tokens": [500, 2000, 8000],
    "speed.prefill.warmup_max_tokens": 8000,
    "speed.decode.tasks": ["code", "zh"], "speed.decode.tokens": 128,
    "speed.concurrency.levels": [1, 4], "speed.concurrency.repeats": 2, "speed.concurrency.tokens": 96,
    "longctx.sizes": [8000], "longctx.langs": ["en", "zh"], "longctx.items": 2,
    "longctx.decode.tokens": 96, "longctx.decode.repeats": 2,
    "longctx.conversation.turns": 5, "longctx.conversation.tokens": 6000,
    "agent.tasks": 7, "agent.max_turns": 16, "agent.concurrent": 2, "agent.concurrent_tasks": 2,   # 7 = one per category
    "multimodal.cases": 13, "multimodal.repeats": 1,                                             # 13 = every category
    "structured.cases": 3, "structured.repeats": 1,
    "quality.task_eval.only": "math,tools,format", "quality.task_eval.gsm8k": 0,
    "quality.greedy.prompts": 4, "quality.greedy.tokens": 96, "quality.determinism.repeats": 3,
    # The parallel suite is run by itself with its own launch: parallel.slots requests in flight, parallel.ctx_cap
    # tokens for one request (min with the model's ctx), parallel.kv_tokens of KV for all of them together.
    "parallel.slots": 8, "parallel.ctx_cap": 24576, "parallel.kv_tokens": 81920, "parallel.timeout_s": 300,
    "parallel.scaling.levels": [1, 4, 8], "parallel.scaling.tokens": 64, "parallel.scaling.windows": 2,
    "parallel.scaling.rounds": 2, "parallel.scaling.min_requests": 4,     # requests a window = max(min, level x rounds)
    "parallel.open_loop.rates": [1, 3], "parallel.open_loop.requests": 16,
    "parallel.mix.requests": 8, "parallel.mix.levels": [8],
    "parallel.longctx.cells": [[4, 16000]],                                # [requests at once, prompt tokens]
    "parallel.prefix.requests": 8, "parallel.prefix.tokens": 4000, "parallel.prefix.gap_s": 5,
    "parallel.invariance.prompts": 2, "parallel.invariance.k": 8, "parallel.invariance.tokens": 96,
    "parallel.invariance.mixed_repeats": 2,
    "parallel.crosstalk.levels": [8], "parallel.crosstalk.rounds": 3,
    "parallel.integrity.level": 8, "parallel.integrity.requests": 16,
    "parallel.accuracy.concurrency": 8, "parallel.accuracy.max_tokens": 2048,
    "parallel.accuracy.task_eval.only": "tools,format,json,chinese", "parallel.accuracy.task_eval.gsm8k": 0,
    "parallel.accuracy.agent_tasks": 4, "parallel.accuracy.multimodal_cases": 4,
    "parallel.accuracy.structured_cases": 5, "parallel.accuracy.structured_repeats": 2,
    "parallel.overload.short": 32, "parallel.overload.long": [6, 16000],   # [requests, prompt tokens]: past the KV pool
}

FULL = {
    **COMMON,
    "ctx_cap": 1 << 30,
    "parallel": 16,
    "speed.ready.warm": 3, "speed.ready.cold": 1,
    "speed.prefill.tokens": [500, 2000, 8000, 32000, 64000, 128000, 256000],
    "speed.prefill.warmup_max_tokens": 8000,
    "speed.decode.tasks": ["code", "prose", "zh", "edit"], "speed.decode.tokens": 384,
    "speed.concurrency.levels": [1, 4, 8, 16], "speed.concurrency.repeats": 3, "speed.concurrency.tokens": 384,
    "longctx.sizes": [8000, 32000, 64000, 128000], "longctx.langs": ["en", "zh"], "longctx.items": 4,
    "longctx.decode.tokens": 256, "longctx.decode.repeats": 3,
    "longctx.conversation.turns": 18, "longctx.conversation.tokens": 24000,
    "agent.tasks": 0, "agent.max_turns": 24, "agent.concurrent": 4, "agent.concurrent_tasks": 8,   # 0 = every task
    "multimodal.cases": 0, "multimodal.repeats": 3,
    "structured.cases": 0, "structured.repeats": 3,
    "quality.task_eval.only": "", "quality.task_eval.gsm8k": 50,
    "quality.greedy.prompts": 16, "quality.greedy.tokens": 192, "quality.determinism.repeats": 5,
    "parallel.slots": 32, "parallel.ctx_cap": 49152, "parallel.kv_tokens": 294912, "parallel.timeout_s": 900,
    "parallel.scaling.levels": [1, 2, 4, 8, 16, 32], "parallel.scaling.tokens": 128, "parallel.scaling.windows": 3,
    "parallel.scaling.rounds": 2, "parallel.scaling.min_requests": 6,
    "parallel.open_loop.rates": [1, 4], "parallel.open_loop.requests": 64,
    "parallel.mix.requests": 32, "parallel.mix.levels": [8, 16],
    "parallel.longctx.cells": [[4, 16000], [8, 16000], [4, 32000], [8, 32000]],
    "parallel.prefix.requests": 8, "parallel.prefix.tokens": 8000, "parallel.prefix.gap_s": 5,
    "parallel.invariance.prompts": 4, "parallel.invariance.k": 8, "parallel.invariance.tokens": 192,
    "parallel.invariance.mixed_repeats": 3,
    "parallel.crosstalk.levels": [8, 32], "parallel.crosstalk.rounds": 4,
    "parallel.integrity.level": 8, "parallel.integrity.requests": 48,
    "parallel.accuracy.concurrency": 8, "parallel.accuracy.max_tokens": 2048,
    "parallel.accuracy.task_eval.only": "", "parallel.accuracy.task_eval.gsm8k": 16,
    "parallel.accuracy.agent_tasks": 6, "parallel.accuracy.multimodal_cases": 16,
    "parallel.accuracy.structured_cases": 0, "parallel.accuracy.structured_repeats": 2,
    "parallel.overload.short": 96, "parallel.overload.long": [12, 32000],
}

PROFILES = {"quick": QUICK, "full": FULL}


def apply(profile: dict, overrides=()) -> dict:
    """Applies `key=json` overrides (--set) to a profile, in place."""
    for item in overrides:
        key, _, raw = item.partition("=")
        try:
            profile[key] = json.loads(raw)
        except ValueError:
            profile[key] = raw
    return profile


def build(name: str, overrides=()) -> dict:
    """The named profile with `key=json` overrides applied."""
    return apply(dict(PROFILES[name]), overrides)
