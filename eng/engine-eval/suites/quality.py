"""Suite `quality`: does the engine serve the model right? Task accuracy, greedy outputs for cross-engine identity, and
run-to-run determinism.

Scenarios and cells (metric definitions in README.md):

  task_eval    <kind>, all   the repository's eng/validation/openai-task-eval.py (49 self-checked tasks: math, logic,
                             code run against unit tests, JSON, tool calls, format, Chinese; plus the first
                             quality.task_eval.gsm8k GSM8K test questions), run as it is with this engine's thinking-off
                             spelling: accuracy = passed / tasks per kind
  greedy       <prompt id>   fixed prompts at temperature 0, quality.greedy.tokens tokens, the text kept (and each
                             token's log-probability with the top 5 alternatives where the engine returns logprobs).
                             One engine's row is not a result by itself: summarize.py compares engines on the same
                             machine and model prompt by prompt (identical or not, the first diverging character, and
                             the top-2 log-probability gap at that token where an engine reported logprobs: a gap
                             near zero is a numerical near-tie, a large one is a real difference).
  determinism  sequential    the same request (same bytes, prompt cache off) quality.determinism.repeats times, one
                             after the other: distinct_outputs (1 = deterministic)
               concurrent    the same request that many times at once: distinct_outputs (batch position should not
                             change a greedy answer)
               cached        the same request again with the prompt cache allowed, after the uncached runs:
                             equals_uncached (1 = the reused-prefix path gives the same text)

Perplexity / NLL parity needs no server: see nll_parity.py (llama-perplexity against eng/TeacherForcedNll on the same
text and windows).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

from evalcore.client import merge
from evalcore.util import nonce
from suites.speed import together

NAME = "quality"

GREEDY = [
    ("explain-tides", "Explain in one paragraph why there are two high tides a day in most places."),
    ("code-binary-search", "Write a Python function `bisect_left(a, x)` that returns the leftmost index at which x can be "
                           "inserted into the sorted list a. Reply with one Python code block and nothing else."),
    ("zh-essay", "请用中文写一段话，说明为什么城市需要公共图书馆。"),
    ("list-steps", "List the steps to change a flat bicycle tyre, as a numbered list of at most eight short steps."),
    ("translate-en-zh", "Translate into Chinese: \"The ferry leaves at dawn, and the market opens when it returns.\""),
    ("translate-zh-en", "把这句话翻译成英文：“图书馆的旧钢琴每个星期五下午有人来调音。”"),
    ("math-reasoning", "A tank holds 240 litres. It drains at 8 litres a minute for 12 minutes, then is refilled at 5 "
                       "litres a minute. How many minutes of refilling until it is full again? Explain briefly."),
    ("sql", "Write one SQL query that returns the three customers with the highest total order amount from tables "
            "customers(id, name) and orders(id, customer_id, amount)."),
    ("summarize", "Summarize in two sentences: \"The survey party left Port Ansel at dawn with a borrowed barometer and "
                  "reached the signal tower just as a northerly gale set in. They spent four days waiting for the "
                  "weather to clear, mapped the harbour wall in a single afternoon, and returned with a ledger full "
                  "of measurements that the council later used to plan the new ferry terminal.\""),
    ("json", "Reply with only a JSON object that has the keys \"planet\" (the largest planet of the solar system), "
             "\"moons_named\" (three of its moons as a list) and \"gas_giant\" (true or false)."),
    ("regex", "Explain what the regular expression ^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}Z$ matches, in two sentences."),
    ("story", "Continue this story for one paragraph: \"The lighthouse keeper found a sealed tin box on the third step.\""),
    ("compare", "In three short bullet points, compare a hash table and a balanced binary search tree."),
    ("zh-explain", "请用三句话解释什么是潮汐。"),
    ("shell", "Write a POSIX shell one-liner that prints the ten largest files under the current directory with their "
              "sizes. Reply with the command only."),
    ("definition", "Define the word \"ledger\" in one sentence and use it in a second sentence."),
]

DETERMINISM = [
    ("prose", "Describe how a mechanical clock keeps time, in about one hundred and fifty words."),
    ("code", "Write a Python class `Stack` with push, pop, peek and __len__, with docstrings. Reply with one code block."),
]


def user(tag: str, text: str) -> list:
    return [{"role": "user", "content": f"[{tag}]\n{text}"}]


def first_difference(a: str, b: str) -> int:
    """Index of the first differing character (len of the shorter one when one is a prefix of the other)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def run(ctx):
    if ctx.want("task_eval"):
        task_eval(ctx)
    if ctx.want("greedy"):
        greedy(ctx)
    if ctx.want("determinism"):
        determinism(ctx)


# -- the repository's task evaluation -----------------------------------------------------------------------------------
def task_eval(ctx):
    rec = ctx.rec
    if rec.done(NAME, "task_eval", "all"):
        return
    script = ctx.repo_file("eng/validation/openai-task-eval.py")
    if script is None:
        rec.skip(NAME, "task_eval", "all", "eng/validation/openai-task-eval.py not found (repo checkout or _repo/ copy)")
        return
    spec = ctx.engine.get("request", {})
    extra = merge(merge({}, spec.get("base")), spec.get("no_think"))
    for key in spec.get("stream_only_keys", ["timings_per_token"]):
        extra.pop(key, None)
    out_path = os.path.join(ctx.run_dir, "task-eval.json")
    only = [k for k in str(ctx.p("quality.task_eval.only", "")).split(",") if k]
    if not ctx.capable("tools"):
        only = [k for k in (only or ["math", "logic", "code", "json", "format", "chinese", "gsm8k"]) if k != "tools"]
    command = [sys.executable, script, "--url", ctx.client.url, "--label", ctx.rec.identity["engine"], "--out", out_path,
               "--effort", "", "--max-tokens", "2048", "--temperature", "0", "--extra-body", json.dumps(extra)]
    gsm8k = int(ctx.p("quality.task_eval.gsm8k", 0))
    if gsm8k:
        data = ctx.repo_file("eng/validation/qwen4/data/gsm8k_test_first50.jsonl")
        if data is None:
            rec.note("GSM8K file not found: the gsm8k kind is not run", suite=NAME)
        else:
            if gsm8k < 50:   # a shorter slice of the same file
                short = os.path.join(ctx.run_dir, f"gsm8k-first{gsm8k}.jsonl")
                with open(data, encoding="utf-8") as src, open(short, "w", encoding="utf-8") as dst:
                    dst.writelines(line for line, _ in zip((x for x in src if x.strip()), range(gsm8k)))
                data = short
            command += ["--gsm8k", data]
            if only and "gsm8k" not in only:
                only.append("gsm8k")
    if only:
        command += ["--only", ",".join(only)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=4 * 3600)
    if done.returncode != 0 or not os.path.exists(out_path):
        rec.fail(NAME, "task_eval", "all", f"openai-task-eval.py exited {done.returncode}: {(done.stderr or done.stdout)[-600:]}")
        return
    with open(out_path, encoding="utf-8") as f:
        result = json.load(f)
    for row in result["rows"]:
        rec.sample(NAME, "task_eval", row["kind"], task=row["task"], ok=bool(row["ok"]), why=str(row["why"])[:300],
                   finish=row["finish"], completion_tokens=row["tokens"], total_s=row["seconds"],
                   prompt=row["prompt"][:200], text=(row["answer"] or "")[:2000])
    errors = sum(1 for row in result["rows"] if row["finish"] == "error")
    for kind, (passed, total) in result["summary"].items():
        rec.score(NAME, "task_eval", kind, "accuracy", passed, total,
                  failed=sum(1 for row in result["rows"] if row["kind"] == kind and row["finish"] == "error"))
        rec.end(NAME, "task_eval", kind)
    rec.score(NAME, "task_eval", "all", "accuracy", result["total"][0], result["total"][1], failed=errors,
              completion_tokens=result["tokens"], command=" ".join(command[1:]))
    if errors:
        rec.fail(NAME, "task_eval", "all", f"{errors} of {result['total'][1]} requests failed")
    else:
        rec.end(NAME, "task_eval", "all")


# -- greedy outputs for cross-engine identity ---------------------------------------------------------------------------
def greedy(ctx):
    rec = ctx.rec
    tokens = int(ctx.p("quality.greedy.tokens", 192))
    count = int(ctx.p("quality.greedy.prompts", len(GREEDY)))
    want_logprobs = 5 if ctx.capable("logprobs") else 0
    for prompt_id, text in GREEDY[:count]:
        if rec.done(NAME, "greedy", prompt_id):
            continue
        reply = ctx.client.chat(user(nonce("greedy", prompt_id), text), max_tokens=tokens, cache=False,
                                logprobs=want_logprobs)
        if not reply.ok and want_logprobs:
            # An engine that declares logprobs but refuses this request still gives its text.
            retry = ctx.client.chat(user(nonce("greedy", prompt_id), text), max_tokens=tokens, cache=False)
            if retry.ok:
                rec.note(f"greedy/{prompt_id}: the request with logprobs failed ({reply.error}); text taken without", suite=NAME)
                reply = retry
        rec.sample(NAME, "greedy", prompt_id, max_tokens=tokens, logprobs=reply.logprobs or None, **reply.row())
        if reply.ok:
            rec.metric(NAME, "greedy", prompt_id, "completion_tokens", [reply.completion_tokens], unit="tokens")
            rec.end(NAME, "greedy", prompt_id)
        else:
            rec.fail(NAME, "greedy", prompt_id, reply.error)


# -- run-to-run determinism -----------------------------------------------------------------------------------------------
def determinism(ctx):
    rec = ctx.rec
    tokens = int(ctx.p("quality.greedy.tokens", 192))
    repeats = int(ctx.p("quality.determinism.repeats", 5))
    todo = [c for c in ("sequential", "concurrent", "cached") if not rec.done(NAME, "determinism", c)]
    if not todo:
        return
    texts = {}

    def ask(prompt_id, text, cache):
        return ctx.client.chat(user(nonce("determinism", prompt_id), text), max_tokens=tokens, cache=cache)

    def record(case, prompt_id, replies):
        outputs = [r.text for r in replies if r.ok]
        distinct = len(set(outputs))
        base = texts.get(prompt_id, outputs[0] if outputs else "")
        differ = [first_difference(base, o) for o in outputs if o != base]
        for index, reply in enumerate(replies):
            rec.sample(NAME, "determinism", case, prompt=prompt_id, repeat=index, **reply.row())
        return distinct, (min(differ) if differ else None), len(replies) - len(outputs)

    for case in todo:
        values, firsts, failed = [], [], 0
        if case == "concurrent" and repeats > int(ctx.p("parallel", 1)):
            rec.skip(NAME, "determinism", case, f"the server was launched for {ctx.p('parallel')} parallel requests")
            continue
        for prompt_id, text in DETERMINISM:
            if case == "sequential":
                replies = [ask(prompt_id, text, False) for _ in range(repeats)]
            elif case == "concurrent":
                replies = together(ctx, [lambda p=prompt_id, t=text: ask(p, t, False) for _ in range(repeats)])
            else:
                if prompt_id not in texts:
                    first = ask(prompt_id, text, False)
                    if first.ok:
                        texts[prompt_id] = first.text
                replies = [ask(prompt_id, text, None)]
            if case == "sequential" and replies and replies[0].ok:
                texts[prompt_id] = replies[0].text
            distinct, first_diff, errors = record(case, prompt_id, replies)
            failed += errors
            if case == "cached":
                ok = bool(replies and replies[0].ok and replies[0].text == texts.get(prompt_id))
                values.append(1.0 if ok else 0.0)
            else:
                values.append(float(distinct))
            if first_diff is not None:
                firsts.append(first_diff)
        if case == "cached":
            rec.score(NAME, "determinism", case, "equals_uncached", int(sum(values)), len(values), failed=failed,
                      first_difference_chars=min(firsts) if firsts else None)
        else:
            rec.metric(NAME, "determinism", case, "distinct_outputs", values, unit="outputs", better="lower", failed=failed,
                       worst=max(values) if values else None, requests_per_prompt=repeats,
                       first_difference_chars=min(firsts) if firsts else None)
        if failed:
            rec.fail(NAME, "determinism", case, f"{failed} requests failed")
        else:
            rec.end(NAME, "determinism", case)
