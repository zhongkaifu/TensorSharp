"""Suite `agent`: a fixed client-side tool-calling loop over programmatically checked tasks in a sandbox directory.

The agent is the same for every engine: one system prompt, the seven tools of evalcore/agent_tools.py passed through
`tools` with tool_choice "auto", and this loop: send the conversation, run the tool calls of the reply in the task's
sandbox, append the results, and repeat until a reply has no tool call (the final answer), a request fails, or
agent.max_turns is reached. Thinking is off, sampling is greedy. The engine sees a conversation that grows turn by turn,
so its prompt reuse across turns is part of what is measured: requests are never sent with the cache switched off here.
The first line of the system prompt is `[run <nonce>]`, fixed per task and repeat, so no two task runs share the prompt
text from that line on (a chat template that renders the tool list before the system text still shares that part).

Scenarios and cells (metric definitions in README.md):

  tasks       <task id>   one cell per task: a sample row per turn (TTFT, tokens, cached tokens, tools called, invalid
                          calls) and one per task (ok, why, turns, tool calls, invalid tool calls, wall time, tokens).
                          A task the model fails is a measured cell; a failed request makes the cell failed.
                          Success is the checker's verdict on the sandbox and the answer as the run left them,
                          however the run ended (an answer, agent.max_turns, a cut-off reply).
  summary     all, <category>, zh   success (passed / tasks), invalid_tool_calls, unparsed_tool_calls, cut_off_tasks,
                          turns, wall_s, first_turn_ttft_s, later_turn_ttft_s (turns >= 2; p95 beside the median),
                          later_turn_total_s, later_turn_server_prompt_ms (where the engine sends timings),
                          cached_fraction (cached / prompt tokens of turns >= 2, where the engine reports cached
                          tokens), completion_tokens, prompt_tokens
  concurrent  <N>x        agent.concurrent agents at once over the first agent.concurrent_tasks tasks: success, wall_s,
                          aggregate_tok_s (all completion tokens / wall time, tool time included), later_turn_ttft_s,
                          failed requests

Invalid tool call: unknown tool, arguments that are not a JSON object, unknown or missing parameters, a value of the
wrong JSON type. It is answered with an error text so the model can recover, and counted. Unparsed tool call: a final
reply whose text looks like a tool call the engine did not turn into `tool_calls` (a heuristic over the reply text;
reported so that a parser gap is not mistaken for a model failure). Cut-off task: a reply ended at
agent.max_tokens (finish_reason "length"), usually inside a long tool call; nothing of that reply is executed and the
loop stops there, whatever shape the engine gave the unfinished call.

TTFT is the client's time to the first streamed delta that carries text, reasoning or a tool call. An engine that sends
a tool call only once it is complete therefore shows the whole turn as TTFT on tool turns; later_turn_total_s (the whole
turn, the same for every streaming style) and the engine's own prompt time are reported beside it for that reason.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time

from evalcore import agent_tasks, agent_tools, records
from evalcore.util import nonce, percentile

NAME = "agent"
MAX_TOKENS = 2048   # per turn, unless the profile sets agent.max_tokens: room for a file-sized tool call

SYSTEM = """[run {run}]
You are an agent working in a project directory. You complete the user's task by calling the tools you are given.

- Look before you change: list, read or search files instead of guessing what they contain.
- Every path is relative to the project directory. There is no network access.
- A tool result that starts with "error:" means the call did not work: read the message and try another way.
- When the task is done, reply without calling a tool. If the task asks a question, end the reply with a line of the form
ANSWER: <value>"""

_UNPARSED = re.compile(
    r"<tool_call>|<\|tool_call|\[TOOL_CALLS\]|<function=|```tool_code|```tool_call|<start_function_call>|<\|python_tag\|>"
    r"|call:(?:%(names)s)\b|\"name\"\s*:\s*\"(?:%(names)s)\"|(?:^|\n)\s*(?:%(names)s)\s*\(\s*(?:\{|\w+\s*=)"
    % {"names": "|".join(agent_tools.TOOL_NAMES)})


def looks_like_tool_call(text: str) -> bool:
    return bool(_UNPARSED.search(text or ""))


# -- the loop -----------------------------------------------------------------------------------------------------------
def run_agent(client, prompt: str, sandbox, run: str, max_turns: int = 24, max_tokens: int = MAX_TOKENS) -> dict:
    """One task with the fixed agent. Returns the transcript: per-turn rows, the messages and how the run ended
    (outcome "answered", "cut_off" = the last reply hit max_tokens, "max_turns" or "request_error")."""
    messages = [{"role": "system", "content": SYSTEM.format(run=run)}, {"role": "user", "content": prompt}]
    turns, final_text, outcome, error = [], "", "max_turns", None
    started = time.perf_counter()
    for turn in range(1, max_turns + 1):
        reply = client.chat(messages, max_tokens=max_tokens, tools=agent_tools.TOOLS, tool_choice="auto")
        timings = reply.timings if isinstance(reply.timings, dict) else {}
        row = {"turn": turn, "ttft_s": reply.ttft_s, "total_s": reply.total_s, "prompt_tokens": reply.prompt_tokens,
               "cached_tokens": reply.cached_tokens, "completion_tokens": reply.completion_tokens,
               "finish": reply.finish, "error": reply.error, "tools": [], "invalid": 0, "tool_errors": 0,
               "server_prompt_ms": timings.get("prompt_ms"), "server_predicted_ms": timings.get("predicted_ms")}
        turns.append(row)
        if reply.error:
            outcome, error = "request_error", reply.error
            break
        final_text = reply.text or ""
        if reply.finish == "length":
            # The reply ran into agent.max_tokens, usually inside a long tool call. Engines hand such a reply back in
            # different shapes (the unfinished call as text, or as a tool call with unfinished arguments), so the loop
            # treats every one the same way: nothing of it is executed and the run ends here.
            outcome = "cut_off"
            row["tools"] = [call.get("name") or "" for call in reply.tool_calls]
            messages.append({"role": "assistant", "content": final_text})
            break
        if not reply.tool_calls:
            outcome = "answered"
            messages.append({"role": "assistant", "content": final_text})
            break
        calls, results = [], []
        for index, call in enumerate(reply.tool_calls):
            name, arguments = call.get("name") or "", call.get("arguments")
            arguments = "" if arguments is None else arguments
            result = sandbox.call(name, arguments)
            row["tools"].append(name)
            row["invalid"] += int(result.invalid)
            row["tool_errors"] += int(result.error and not result.invalid)
            # The history must stay well-formed for every engine's chat template: arguments that are not a JSON object
            # go back as {} (the tool result says what was wrong with them), an empty name as a placeholder.
            calls.append({"id": call.get("id") or f"call_{turn}_{index}", "type": "function",
                          "function": {"name": name or "unknown_tool", "arguments": arguments if _is_object(arguments) else "{}"}})
            results.append(result.result)
        messages.append({"role": "assistant", "content": reply.text or None, "tool_calls": calls})
        for call, result in zip(calls, results):
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    return {"turns": turns, "messages": messages, "final_text": final_text, "outcome": outcome, "error": error,
            "wall_s": time.perf_counter() - started}


def _is_object(arguments: str) -> bool:
    try:
        return isinstance(json.loads(arguments), dict)
    except (ValueError, TypeError):
        return False


def run_task(client, task, sandbox_dir: str, run: str, max_turns: int, max_tokens: int) -> dict:
    """Sets the task up in a fresh sandbox, runs the agent, checks the result. The transcript is written beside the
    sandbox (<sandbox>.transcript.json), outside the agent's reach."""
    if os.path.isdir(sandbox_dir):
        shutil.rmtree(sandbox_dir)
    os.makedirs(sandbox_dir)
    task.setup(sandbox_dir)
    sandbox = agent_tools.Sandbox(sandbox_dir)
    run_result = run_agent(client, task.prompt, sandbox, run, max_turns, max_tokens)
    try:
        ok, why = task.check(sandbox_dir, run_result["final_text"], run_result["turns"])
    except Exception as e:  # noqa: BLE001 - a checker that trips over the model's files is a failed task, not a crash
        ok, why = False, f"checker error {type(e).__name__}: {e}"
    turns = run_result["turns"]
    result = {
        "task": task.id, "category": task.category, "lang": task.lang, "ok": bool(ok) and run_result["outcome"] != "request_error",
        "why": str(why)[:300], "outcome": run_result["outcome"], "error": run_result["error"], "turns": len(turns),
        "tool_calls": sum(len(t["tools"]) for t in turns), "invalid_tool_calls": sum(t["invalid"] for t in turns),
        "tool_errors": sum(t["tool_errors"] for t in turns), "parallel_turns": sum(1 for t in turns if len(t["tools"]) > 1),
        "wall_s": run_result["wall_s"], "prompt_tokens": sum(t["prompt_tokens"] or 0 for t in turns),
        "completion_tokens": sum(t["completion_tokens"] or 0 for t in turns),
        "suspect_unparsed_call": run_result["outcome"] == "answered" and looks_like_tool_call(run_result["final_text"]),
        "cut_off": run_result["outcome"] == "cut_off",
        "isolation": agent_tools.python_isolation(), "final_text": run_result["final_text"][:2000], "turn_rows": turns,
    }
    with open(sandbox_dir.rstrip("/") + ".transcript.json", "w", encoding="utf-8") as f:
        json.dump({"task": task.id, "prompt": task.prompt, "result": {k: v for k, v in result.items() if k != "turn_rows"},
                   "turns": turns, "messages": run_result["messages"]}, f, ensure_ascii=False, indent=1)
    return result


def write_result(rec, scenario: str, case: str, result: dict, **extra):
    for turn in result["turn_rows"]:
        rec.sample(NAME, scenario, case, row="turn", task=result["task"], **extra, **turn)
    rec.sample(NAME, scenario, case, row="task", **extra, **{k: v for k, v in result.items() if k != "turn_rows"})


# -- the suite ------------------------------------------------------------------------------------------------------
def run(ctx):
    rec = ctx.rec
    tasks = agent_tasks.select(int(ctx.p("agent.tasks", 0)))
    level = int(ctx.p("agent.concurrent", 4))
    if not ctx.capable("tools"):
        reason = "the model spec or the engine spec does not declare tool calling"
        cells = [("tasks", t.id) for t in tasks] + [("summary", c) for c in summary_cases(tasks)] + [("concurrent", f"{level}x")]
        for scenario, case in cells:
            if ctx.want(scenario) and not rec.done(NAME, scenario, case):
                rec.skip(NAME, scenario, case, reason)
        return
    ran = False
    if ctx.want("tasks"):
        ran = sequential(ctx, tasks)
    if ctx.want("summary"):
        summary(ctx, tasks, ran)
    if ctx.want("concurrent"):
        concurrent(ctx, level)


def sandbox_root(ctx) -> str:
    return os.path.join(ctx.run_dir, "sandbox")


def sequential(ctx, tasks) -> bool:
    """Runs the tasks that are not in the results yet, one at a time. True when any ran."""
    rec, ran = ctx.rec, False
    repeats = int(ctx.p("agent.repeats", 1))
    for task in tasks:
        if rec.done(NAME, "tasks", task.id):
            continue
        ran, errors = True, []
        for repeat in range(repeats):
            result = run_task(ctx.client, task, os.path.join(sandbox_root(ctx), f"{task.id}-r{repeat}"),
                              nonce("agent", "tasks", task.id, repeat), int(ctx.p("agent.max_turns", 24)),
                              int(ctx.p("agent.max_tokens", MAX_TOKENS)))
            write_result(rec, "tasks", task.id, result, repeat=repeat)
            rec.echo(f"  agent/tasks/{task.id} r{repeat}: {'pass' if result['ok'] else 'FAIL'} turns={result['turns']} "
                     f"calls={result['tool_calls']} invalid={result['invalid_tool_calls']} {result['wall_s']:.1f}s"
                     + ("" if result["ok"] else f" ({result['outcome']}: {result['why'][:100]})"))
            sys.stdout.flush()   # progress stays visible when the output goes to a file
            if result["outcome"] == "request_error":
                errors.append(result["error"])
        if errors:
            rec.fail(NAME, "tasks", task.id, str(errors[0])[:400])
        else:
            rec.end(NAME, "tasks", task.id)
    return ran


def load_results(rec, scenario: str, wanted_ids) -> list:
    """This identity's latest result of every (task, repeat) in the results file, with its turn rows."""
    key = tuple(rec.identity.get(k) for k in records.IDENTITY)
    latest, turn_rows = {}, {}
    for row in records.read_rows(rec.path):
        if row.get("kind") != "sample" or row.get("suite") != NAME or row.get("scenario") != scenario:
            continue
        if tuple(row.get(k) for k in records.IDENTITY) != key or row.get("task") not in wanted_ids:
            continue
        slot = (row["task"], row.get("repeat", 0))
        if row.get("row") == "task":
            latest[slot] = row
        elif row.get("row") == "turn":
            turn_rows.setdefault((slot, row.get("run_id")), []).append(row)
    out = []
    for slot, row in sorted(latest.items()):
        result = dict(row)
        result["turn_rows"] = sorted(turn_rows.get((slot, row.get("run_id")), []), key=lambda t: t["turn"])[-row["turns"]:]
        out.append(result)
    return out


def summary_cases(tasks) -> list:
    cases = ["all"] + [c for c in agent_tasks.CATEGORIES if any(t.category == c for t in tasks)]
    return cases + (["zh"] if any(t.lang == "zh" for t in tasks) else [])


def write_metrics(rec, scenario: str, case: str, results, wall_s=None):
    """The aggregate rows of a set of task results."""
    turns = [t for r in results for t in r["turn_rows"]]
    later = [t for t in turns if t["turn"] >= 2 and not t.get("error")]
    request_errors = sum(1 for t in turns if t.get("error"))
    rec.score(NAME, scenario, case, "success", sum(1 for r in results if r["ok"]), len(results), failed=request_errors,
              tasks_failed=sorted(r["task"] for r in results if not r["ok"]))
    rec.metric(NAME, scenario, case, "invalid_tool_calls", [sum(r["invalid_tool_calls"] for r in results)], unit="calls",
               better="lower", tool_calls=sum(r["tool_calls"] for r in results),
               tool_errors=sum(r["tool_errors"] for r in results), parallel_turns=sum(r["parallel_turns"] for r in results))
    rec.metric(NAME, scenario, case, "unparsed_tool_calls", [sum(1 for r in results if r.get("suspect_unparsed_call"))],
               unit="tasks", better="lower")
    rec.metric(NAME, scenario, case, "cut_off_tasks", [sum(1 for r in results if r.get("cut_off"))], unit="tasks",
               better="lower")
    rec.metric(NAME, scenario, case, "turns", [r["turns"] for r in results], unit="turns")
    rec.metric(NAME, scenario, case, "wall_s", [r["wall_s"] for r in results] if wall_s is None else [wall_s], unit="s",
               better="lower", total=sum(r["wall_s"] for r in results))
    # A turn without any streamed delta (an empty final reply) has no TTFT: it is left out, not counted as failed.
    rec.metric(NAME, scenario, case, "first_turn_ttft_s",
               [t["ttft_s"] for t in turns if t["turn"] == 1 and not t.get("error") and t["ttft_s"] is not None],
               unit="s", better="lower")
    ttfts = [t["ttft_s"] for t in later if t["ttft_s"] is not None]
    rec.metric(NAME, scenario, case, "later_turn_ttft_s", ttfts, unit="s", better="lower", p50=percentile(ttfts, 0.5),
               p95=percentile(ttfts, 0.95))
    totals = [t["total_s"] for t in later if t["total_s"] is not None]
    rec.metric(NAME, scenario, case, "later_turn_total_s", totals, unit="s", better="lower", p95=percentile(totals, 0.95))
    served = [t["server_prompt_ms"] for t in later if t.get("server_prompt_ms") is not None]
    if served:
        rec.metric(NAME, scenario, case, "later_turn_server_prompt_ms", served, unit="ms", better="lower",
                   p95=percentile(served, 0.95))
    fractions, cached, prompt = [], 0, 0
    for r in results:
        rows = [t for t in r["turn_rows"] if t["turn"] >= 2 and t.get("cached_tokens") is not None and t.get("prompt_tokens")]
        if rows:
            fractions.append(sum(t["cached_tokens"] for t in rows) / sum(t["prompt_tokens"] for t in rows))
            cached += sum(t["cached_tokens"] for t in rows)
            prompt += sum(t["prompt_tokens"] for t in rows)
    if fractions:
        rec.metric(NAME, scenario, case, "cached_fraction", fractions, unit="fraction", better="higher",
                   overall=cached / prompt)
    rec.metric(NAME, scenario, case, "completion_tokens", [r["completion_tokens"] for r in results], unit="tokens",
               total=sum(r["completion_tokens"] for r in results))
    rec.metric(NAME, scenario, case, "prompt_tokens", [r["prompt_tokens"] for r in results], unit="tokens",
               total=sum(r["prompt_tokens"] for r in results))
    return request_errors


def summary(ctx, tasks, ran: bool):
    """Aggregates over every selected task this results file holds for the identity (this run's and resumed ones)."""
    rec = ctx.rec
    results = load_results(rec, "tasks", {t.id for t in tasks})
    for case in summary_cases(tasks):
        if rec.done(NAME, "summary", case) and not ran:
            continue
        chosen = [r for r in results if case == "all" or r["category"] == case or (case == "zh" and r.get("lang") == "zh")]
        if not chosen:
            rec.skip(NAME, "summary", case, "no task of this group was measured")
            continue
        write_metrics(rec, "summary", case, chosen)
        rec.end(NAME, "summary", case, tasks=len(chosen), tasks_selected=len(tasks))


def concurrent(ctx, level: int):
    rec = ctx.rec
    case = f"{level}x"
    if rec.done(NAME, "concurrent", case):
        return
    if level < 2:
        rec.skip(NAME, "concurrent", case, "agent.concurrent is below 2")
        return
    if level > int(ctx.p("parallel", level)):
        rec.skip(NAME, "concurrent", case, f"the server was launched for {ctx.p('parallel')} parallel requests")
        return
    tasks = agent_tasks.select(max(1, int(ctx.p("agent.concurrent_tasks", 8))))
    queue, results, lock = list(tasks), [], threading.Lock()

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                task = queue.pop(0)
            result = run_task(ctx.client, task, os.path.join(sandbox_root(ctx), f"concurrent-{case}", task.id),
                              nonce("agent", "concurrent", case, task.id), int(ctx.p("agent.max_turns", 24)),
                              int(ctx.p("agent.max_tokens", MAX_TOKENS)))
            with lock:
                results.append(result)

    started = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(level)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - started
    results.sort(key=lambda r: [t.id for t in tasks].index(r["task"]))
    for result in results:
        write_result(rec, "concurrent", case, result, concurrent=level)
    request_errors = write_metrics(rec, "concurrent", case, results, wall_s=wall)
    rec.metric(NAME, "concurrent", case, "aggregate_tok_s", [sum(r["completion_tokens"] for r in results) / wall],
               unit="tok/s", better="higher", failed=request_errors)
    if request_errors:
        rec.fail(NAME, "concurrent", case, f"{request_errors} requests failed", tasks=len(results))
    else:
        rec.end(NAME, "concurrent", case, tasks=len(results))
