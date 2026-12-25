"""Unit tests of the agent suite: the tools, every task with its checker, and the loop against a scripted client.

    python3 -m unittest discover -s eng/engine-eval/tests -p 'test_agent.py'

No model and no server are needed. run_python cases start child interpreters (a few seconds in all).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from evalcore import agent_tasks, agent_tools, records  # noqa: E402
from evalcore.client import Reply  # noqa: E402
from suites import agent  # noqa: E402

# sha256 over every task's files (id, path, content): the fixtures are the same bytes on every machine and Python.
FIXTURES_SHA256 = "1015838a53be5a907c8e3a95c72b51ba649e6450bde9a8617c6a1544b15b0745"


class Scratch(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="agent-test-")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.box = agent_tools.Sandbox(os.path.join(self.root, "box"))

    def call(self, name, **arguments):
        return self.box.call(name, json.dumps(arguments, ensure_ascii=False))

    def good(self, name, **arguments) -> str:
        outcome = self.call(name, **arguments)
        self.assertFalse(outcome.error, outcome.result)
        return outcome.result

    def bad(self, name, **arguments) -> str:
        outcome = self.call(name, **arguments)
        self.assertTrue(outcome.error, outcome.result)
        self.assertFalse(outcome.invalid, outcome.result)
        self.assertTrue(outcome.result.startswith("error:") or "[exit code" in outcome.result, outcome.result)
        return outcome.result


class FileTools(Scratch):
    def test_paths_cannot_leave_the_sandbox(self):
        outside = os.path.join(self.root, "outside.txt")
        with open(outside, "w") as f:
            f.write("secret")
        os.symlink(self.root, os.path.join(self.box.root, "up"))
        os.symlink(outside, os.path.join(self.box.root, "link.txt"))
        for path in ("/etc/passwd", outside, "../outside.txt", "a/../../outside.txt", "~/x", "up/outside.txt", "link.txt",
                     "C:\\Windows\\win.ini"):
            self.assertIn("error:", self.bad("read_file", path=path), path)
            self.bad("write_file", path=path, content="x")
            self.bad("edit_file", path=path, old_string="secret", new_string="x")
        self.bad("list_dir", path="..")
        self.bad("search_files", pattern="secret", path="up")
        with open(outside) as f:
            self.assertEqual(f.read(), "secret")
        self.assertNotIn("secret", self.good("search_files", pattern="secret"))   # the walk does not follow the links

    def test_write_read_and_pages(self):
        self.assertEqual(self.good("write_file", path="a/b/notes.txt", content="one\ntwo\n"), "wrote 8 characters to a/b/notes.txt")
        self.assertEqual(self.good("read_file", path="a/b/notes.txt"), "one\ntwo")
        self.good("write_file", path="long.txt", content="".join(f"line {i}\n" for i in range(1, 501)))
        first = self.good("read_file", path="long.txt")
        self.assertTrue(first.startswith("line 1\nline 2\n"))
        self.assertTrue(first.endswith("line 200\n[lines 1-200 of 500; call read_file with offset=201 for the next lines]"))
        self.assertTrue(self.good("read_file", path="long.txt", offset=451, limit=300).endswith("line 500\n[lines 451-500 of 500]"))
        self.assertIn("[lines 1-300 of 500;", self.good("read_file", path="long.txt", limit=10000))
        self.assertEqual(self.good("read_file", path="long.txt", offset=7, limit=1), "line 7\n[lines 7-7 of 500; call read_file with offset=8 for the next lines]")
        self.assertIn("past the end", self.bad("read_file", path="long.txt", offset=501))
        self.bad("read_file", path="long.txt", offset=0)
        self.bad("read_file", path="missing.txt")
        self.bad("read_file", path="a")
        self.good("write_file", path="wide.txt", content="".join("x" * 990 + "\n" for _ in range(50)))
        wide = self.good("read_file", path="wide.txt")
        self.assertLessEqual(len(wide), agent_tools.READ_MAX_CHARS + 100)
        self.assertIn("[lines 1-10 of 50;", wide)
        self.good("write_file", path="empty.txt", content="")
        self.assertEqual(self.good("read_file", path="empty.txt"), "(empty file)")

    def test_edit_needs_exactly_one_match(self):
        self.good("write_file", path="conf.ini", content="[a]\ntimeout = 30\n[b]\ntimeout = 30\nname = x\n")
        self.assertIn("occurs 2 times", self.bad("edit_file", path="conf.ini", old_string="timeout = 30", new_string="timeout = 9"))
        self.assertIn("was not found", self.bad("edit_file", path="conf.ini", old_string="timeout=30", new_string="timeout = 9"))
        self.bad("edit_file", path="conf.ini", old_string="", new_string="x")
        self.bad("edit_file", path="conf.ini", old_string="name = x", new_string="name = x")
        self.assertEqual(self.good("edit_file", path="conf.ini", old_string="[b]\ntimeout = 30", new_string="[b]\ntimeout = 9"), "edited conf.ini")
        self.assertEqual(self.good("read_file", path="conf.ini"), "[a]\ntimeout = 30\n[b]\ntimeout = 9\nname = x")

    def test_search_and_list(self):
        self.good("write_file", path="src/a.py", content="alpha = 1\nbeta = 2\n")
        self.good("write_file", path="src/deep/b.txt", content="alphabet\n")
        self.good("write_file", path="top.md", content="# alpha\n")
        self.assertEqual(self.good("search_files", pattern="^alpha"), "src/a.py:1:alpha = 1\nsrc/deep/b.txt:1:alphabet\n[2 matching lines]")
        self.assertEqual(self.good("search_files", pattern="beta", path="src/a.py"), "src/a.py:2:beta = 2\n[1 matching line]")
        self.assertEqual(self.good("search_files", pattern="nothing here"), "no matches")
        self.assertIn("not a valid regular expression", self.bad("search_files", pattern="(unclosed"))
        self.assertEqual(self.good("list_dir"), "src/\ntop.md")
        self.assertEqual(self.good("list_dir", path="src", recursive=True), "src/a.py\nsrc/deep/b.txt")
        self.bad("list_dir", path="top.md")
        self.bad("list_dir", path="nowhere")
        self.good("write_file", path="many.log", content="".join(f"hit {i}\n" for i in range(200)))
        capped = self.good("search_files", pattern="hit", path="many.log")
        self.assertEqual(len(capped.splitlines()), agent_tools.SEARCH_MAX_MATCHES + 1)
        self.assertTrue(capped.endswith(f"[{agent_tools.SEARCH_MAX_MATCHES} of 200 matching lines shown; narrow the pattern or the path to see the rest]"))


class Calc(Scratch):
    def test_arithmetic(self):
        for expression, value in (("2 + 3 * 4", "14"), ("(1250.5 * 3 + 80) / 2", "1915.75"), ("7 // 2", "3"), ("7 % 4", "3"),
                                  ("2 ** 10", "1024"), ("-3.5 + 1", "-2.5"), ("round(sum([1.5, 2.25]) * 1.08, 2)", "4.05"),
                                  ("max(3, 9, 4) - min([5, 2])", "7"), ("sqrt(144) + abs(-2) + len([1, 2, 3])", "17"),
                                  ("10 / 4", "2.5"), ("0.1 + 0.2", "0.3"), ("[1 + 1, 2 * 3]", "[2, 6]")):
            self.assertEqual(self.good("calc", expression=expression), value, expression)

    def test_only_arithmetic(self):
        for expression in ("__import__('os').system('true')", "open('x')", "x + 1", "(1).real", "'a' * 3", "1 if 2 else 3",
                           "[i for i in [1]]", "lambda: 1", "pow(2, 3)", "sum([1], start=2)", "1,250 * 2", "9 ** 9999", "2 ^ 3",
                           "1 / 0", "sqrt(-1)", "80%", "len(5)", "True + 1", "f'{1}'", "1 +"):
            self.assertTrue(self.bad("calc", expression=expression).startswith("error:"), expression)


class RunPython(Scratch):
    def test_runs_in_the_sandbox(self):
        self.good("write_file", path="data.csv", content="n\n1\n2\n3\n")
        out = self.good("run_python", code="import csv, statistics\nrows = [int(r['n']) for r in csv.DictReader(open('data.csv'))]\n"
                        "print(sum(rows), statistics.mean(rows))\nopen('out/x.txt'.replace('out/', ''), 'w').write('done')\n")
        self.assertEqual(out.strip(), "6 2")
        self.assertEqual(self.good("read_file", path="x.txt"), "done")
        self.assertIn("no output", self.good("run_python", code="x = 1"))
        # Writing creates missing folders, as write_file does (the code cannot import os to make them).
        self.good("run_python", code="with open('work/deep/ok.txt', 'w') as f:\n    f.write('1')\nprint(open('work/deep/ok.txt').read())")
        self.assertEqual(self.good("read_file", path="work/deep/ok.txt"), "1")
        self.assertIn("FileNotFoundError", self.bad("run_python", code="open('nowhere/in.txt').read()"))
        self.assertFalse(os.path.exists(os.path.join(self.box.root, "nowhere")))

    def test_local_modules_can_be_imported_without_bytecode(self):
        self.good("write_file", path="helper.py", content="def double(x):\n    return 2 * x\n")
        self.good("write_file", path="pkg/__init__.py", content="")
        self.good("write_file", path="pkg/inner.py", content="from helper import double\nVALUE = double(21)\n")
        self.assertEqual(self.good("run_python", code="from pkg.inner import VALUE\nprint(VALUE)").strip(), "42")
        self.assertFalse(any("__pycache__" in dirs for _, dirs, _ in os.walk(self.box.root)))

    def test_refusals(self):
        for code in ("import os\nprint(os.getcwd())", "import subprocess", "from pathlib import Path", "import socket",
                     "__import__('os')", "eval('1+1')", "exec('x = 1')", "print(().__class__.__bases__)",
                     "import json\nprint(json.codecs.sys)", "getattr(print, '__self__')", "import collections\ncollections._sys",
                     "import helper"):
            result = self.bad("run_python", code=code)
            self.assertTrue(result.startswith("error: refused:"), f"{code!r} -> {result}")
        self.good("write_file", path="helper.py", content="import shutil\n")
        result = self.bad("run_python", code="print(1)")
        self.assertIn("helper.py", result)
        self.assertTrue(result.startswith("error: refused:"))

    def test_guards_at_run_time(self):
        target = os.path.join(self.root, "escaped.txt")
        result = self.bad("run_python", code=f"open({target!r}, 'w').write('x')")
        self.assertIn("PermissionError", result)
        self.assertFalse(os.path.exists(target))
        self.assertIn("PermissionError", self.bad("run_python", code="print(open('/etc/hosts').read())"))
        self.assertIn("PermissionError", self.bad("run_python", code="print(open('../box/../escaped.txt', 'w'))"))
        failing = self.bad("run_python", code="values = [1, 2]\nprint(values[5])")
        self.assertIn("IndexError", failing)
        self.assertIn("line 2", failing)
        self.assertTrue(failing.rstrip().endswith("[exit code 1]"))
        long = self.good("run_python", code="print('y' * 9000)")
        self.assertIn("[output truncated: ", long)
        self.assertLess(len(long), agent_tools.PYTHON_MAX_OUTPUT + 100)

    def test_time_limit(self):
        text, ok = agent_tools.run_python(self.box.root, "while True:\n    pass\n", timeout=1)
        self.assertFalse(ok)
        self.assertEqual(text, "error: timed out after 1 seconds")

    def test_isolation_is_probed(self):
        self.assertIn(agent_tools.python_isolation(), ("sandbox-exec", "landlock", "guards-only"))
        self.assertEqual(self.good("run_python", code="open('inside.txt', 'w').write('ok')\nprint(open('inside.txt').read())").strip(), "ok")


class Validity(Scratch):
    def test_invalid_calls_are_counted_and_answered(self):
        self.good("write_file", path="a.txt", content="x\n")
        cases = [("no_such_tool", "{}"), ("read_file", "{not json"), ("read_file", ""), ("read_file", "[1, 2]"), ("read_file", '"a.txt"'),
                 ("read_file", '{"file": "a.txt"}'), ("read_file", "{}"), ("read_file", '{"path": 5}'),
                 ("read_file", '{"path": "a.txt", "limit": "10"}'), ("read_file", '{"path": "a.txt", "offset": true}'),
                 ("read_file", '{"path": "a.txt", "limit": 2.5}'), ("list_dir", '{"recursive": "yes"}'),
                 ("write_file", '{"path": "b.txt"}'), ("calc", '{"expression": 12}'), ("", '{"path": "a.txt"}')]
        for name, arguments in cases:
            outcome = self.box.call(name, arguments)
            self.assertTrue(outcome.invalid and outcome.error, (name, arguments))
            self.assertTrue(outcome.result.startswith("error:"), outcome.result)
        self.assertFalse(os.path.exists(os.path.join(self.box.root, "b.txt")))
        ok = self.box.call("read_file", '{"path": "a.txt", "offset": 1, "limit": 5}')
        self.assertFalse(ok.invalid or ok.error)
        self.assertFalse(self.box.call("list_dir", "{}").error)
        self.assertFalse(self.box.call("list_dir", {"path": "."}).error)   # an already parsed object is accepted too

    def test_same_call_same_result(self):
        other = agent_tools.Sandbox(os.path.join(self.root, "twin"))
        calls = [("write_file", {"path": "d/a.txt", "content": "alpha\nbeta\n"}), ("list_dir", {"recursive": True}),
                 ("read_file", {"path": "d/a.txt"}), ("search_files", {"pattern": "a$"}), ("calc", {"expression": "3 * 7 / 2"}),
                 ("edit_file", {"path": "d/a.txt", "old_string": "zzz", "new_string": "y"}), ("read_file", {"path": "nope"}),
                 ("run_python", {"code": "print(sorted(open('d/a.txt').read().split()))"})]
        for name, arguments in calls:
            self.assertEqual(self.box.call(name, json.dumps(arguments)).result, other.call(name, json.dumps(arguments)).result, name)

    def test_tool_definitions(self):
        self.assertEqual(agent_tools.TOOL_NAMES, ["list_dir", "read_file", "write_file", "edit_file", "search_files", "calc", "run_python"])
        for tool in agent_tools.TOOLS:
            parameters = tool["function"]["parameters"]
            self.assertTrue(set(parameters["required"]) <= set(parameters["properties"]))
            self.assertTrue(all(p["type"] in ("string", "integer", "boolean") for p in parameters["properties"].values()))
        self.assertLess(len(json.dumps(agent_tools.TOOLS)), 6000)


class Tasks(unittest.TestCase):
    def fresh(self, task) -> str:
        root = tempfile.mkdtemp(prefix="agent-task-")
        self.addCleanup(shutil.rmtree, root, True)
        task.setup(root)
        return root

    def test_catalogue(self):
        tasks = agent_tasks.ALL
        self.assertGreaterEqual(len(tasks), 24)
        self.assertEqual(len({t.id for t in tasks}), len(tasks))
        minimum = {"edit": 4, "search_fix": 4, "data": 5, "planning": 4, "long_output": 2, "parallel": 2, "recovery": 3}
        for category, count in minimum.items():
            self.assertGreaterEqual(sum(t.category == category for t in tasks), count, category)
        self.assertTrue(all(t.category in agent_tasks.CATEGORIES for t in tasks))
        self.assertGreaterEqual(sum(t.lang == "zh" for t in tasks), 3)
        self.assertTrue(all(t.prompt and t.id == t.id.lower() and " " not in t.id for t in tasks))

    def test_order_covers_the_categories_first(self):
        order = agent_tasks.ordered()
        self.assertEqual(sorted(t.id for t in order), sorted(t.id for t in agent_tasks.ALL))
        self.assertEqual([t.category for t in order[:7]], agent_tasks.CATEGORIES)
        self.assertEqual([t.id for t in agent_tasks.select(6)], [t.id for t in order[:6]])
        self.assertEqual(len(agent_tasks.select(0)), len(agent_tasks.ALL))
        self.assertEqual([t.id for t in agent_tasks.ordered()], [t.id for t in order])

    def test_fixtures_are_pinned(self):
        digest = hashlib.sha256()
        for task in sorted(agent_tasks.ALL, key=lambda t: t.id):
            for path, content in sorted(task.files().items()):
                digest.update(f"{task.id}\0{path}\0{content}\0".encode("utf-8"))
            self.assertEqual(task.files(), task.files(), task.id)
        self.assertEqual(digest.hexdigest(), FIXTURES_SHA256)

    def test_fixture_code_passes_the_static_check(self):
        for task in agent_tasks.ALL:
            root = self.fresh(task)
            local = agent_tools.local_modules(root)
            for path, content in task.files().items():
                if path.endswith(".py"):
                    self.assertIsNone(agent_tools.check_python(content, local, path), f"{task.id} {path}")

    def test_every_task_is_solvable_and_its_checker_is_not_vacuous(self):
        for task in agent_tasks.ALL:
            with self.subTest(task=task.id):
                root = self.fresh(task)
                for reply in ("", "Done.", "ANSWER: 0", "ANSWER: none", "The answer is req-000000 or 1234."):
                    ok, why = task.check(root, reply, [])
                    self.assertFalse(ok, f"{task.id}: the untouched sandbox passes with reply {reply!r}")
                    self.assertTrue(why)
                final = task.solve(agent_tools.Sandbox(root))
                ok, why = task.check(root, final, [])
                self.assertTrue(ok, f"{task.id}: the reference solution fails: {why}")

    def test_answers_must_be_the_right_value(self):
        by_id = {t.id: t for t in agent_tasks.ALL}
        revenue = by_id["csv-region-revenue"]
        root = self.fresh(revenue)
        want = revenue.expected()
        self.assertTrue(revenue.check(root, f"The total is {want:,.2f}.\nANSWER: {want:,.2f}", [])[0])
        self.assertTrue(revenue.check(root, f"ANSWER: ${want:.2f} in total", [])[0])
        self.assertTrue(revenue.check(root, f"North made {want:.2f}", [])[0])                 # no marker: the last line
        self.assertTrue(revenue.check(root, f"The total is {want:.2f}, rounded to 2 decimals.\nLet me know if you need more.", [])[0])
        self.assertFalse(revenue.check(root, f"I first got {want:.2f}.\nAfter a correction the total is {want - 250:.2f}.", [])[0])
        self.assertFalse(revenue.check(root, f"ANSWER:\n{want + 3:.2f}", [])[0])
        self.assertTrue(revenue.check(root, f"**ANSWER:** {want:.2f}", [])[0])
        self.assertTrue(revenue.check(root, f"ANSWER:\n{want:.2f}", [])[0])
        self.assertFalse(revenue.check(root, f"ANSWER: {want + 0.02:.2f}", [])[0])
        self.assertFalse(revenue.check(root, f"{want:.2f}\nANSWER: {want + 5:.2f}", [])[0])   # the marker wins
        top = by_id["json-top-customer"]
        root = self.fresh(top)
        name, total = top.expected()
        other = next(c for c in top.CUSTOMERS if c != name)
        self.assertTrue(top.check(root, f"ANSWER: {name}, {total:.2f}", [])[0])
        self.assertFalse(top.check(root, f"ANSWER: {other}, {total:.2f}", [])[0])
        self.assertFalse(top.check(root, f"ANSWER: {name} or {other}, {total:.2f}", [])[0])
        self.assertTrue(top.check(root, f"{other} spent less.\nThe top customer is {name} with {total:.2f}.", [])[0])
        self.assertFalse(top.check(root, f"{name} spent {total:.2f}.\nSo the top customer is {other}.", [])[0])
        self.assertFalse(top.check(root, f"ANSWER: {name}, {total + 1:.2f}", [])[0])
        slow = by_id["log-slowest-checkout"]
        root = self.fresh(slow)
        self.assertTrue(slow.check(root, f"ANSWER: {slow.expected()}", [])[0])
        self.assertFalse(slow.check(root, f"ANSWER: {slow.expected()} and req-0a0a0a", [])[0])
        self.assertTrue(slow.check(root, f"I compared req-0a0a0a and others.\nThe slowest is {slow.expected()}.", [])[0])
        book = by_id["handbook-cross-reference"]
        root = self.fresh(book)
        wrong = next(e for e in book.facts()[1].values() if e != book.expected())
        self.assertTrue(book.check(root, f"Team extension: {book.expected()} (handbook, section 11, updated 2025).", [])[0])
        self.assertFalse(book.check(root, f"ANSWER: {wrong}", [])[0])
        self.assertFalse(book.check(root, f"It is {book.expected()} or {wrong}.", [])[0])
        mean = by_id["recover-bad-rows"]
        root = self.fresh(mean)
        self.assertTrue(mean.check(root, f"ANSWER: {mean.expected():.3f}", [])[0])
        self.assertFalse(mean.check(root, f"ANSWER: {mean.expected() + 0.002:.3f}", [])[0])

    def test_state_checkers_reject_near_misses(self):
        by_id = {t.id: t for t in agent_tasks.ALL}
        task = by_id["recover-ambiguous-edit"]
        root = self.fresh(task)
        with open(os.path.join(root, "server.conf"), "w") as f:
            f.write(task.CONF.replace("timeout = 30", "timeout = 120"))          # both sections changed
        self.assertFalse(task.check(root, "", [])[0])
        task = by_id["migrate-settings"]
        root = self.fresh(task)
        os.makedirs(os.path.join(root, "config"))
        with open(os.path.join(root, "config", "config.json"), "w") as f:
            json.dump({"app": {"name": "harbour-log", "debug": 0, "port": 8080},
                       "storage": {"path": "/var/lib/harbour", "quota_mb": 512, "compress": 1}}, f)   # numbers, not booleans
        self.assertFalse(task.check(root, "", [])[0])
        task = by_id["fix-failing-test"]
        root = self.fresh(task)
        with open(os.path.join(root, "test_window.py"), "w") as f:
            f.write('print("PASS")\n')                                              # the test gutted instead of the bug fixed
        self.assertFalse(task.check(root, "", [])[0])
        task = by_id["rename-function"]
        root = self.fresh(task)
        with open(os.path.join(root, "taxes.py"), "a") as f:
            f.write("\ncompute_tax = calc_tax\n")                                   # an alias is not a rename
        self.assertFalse(task.check(root, "", [])[0])
        task = by_id["fix-zh-prices"]
        root = self.fresh(task)
        for name in ("docs/catalog.md", "docs/promo.md", "docs/faq.md"):
            path = os.path.join(root, name)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            with open(path, "w", encoding="utf-8") as f:
                f.write(text.replace("86", "68"))                                   # the tray's price changed too
        self.assertFalse(task.check(root, "", [])[0])


def reply(text="", calls=(), error=None, prompt=100, completion=20, cached=80, finish="stop"):
    r = Reply()
    r.text, r.error, r.finish = text, error, ("tool_calls" if calls else finish)
    r.tool_calls = [dict(c) for c in calls]
    r.usage = {} if error else {"prompt_tokens": prompt, "completion_tokens": completion,
                                "prompt_tokens_details": {"cached_tokens": cached}}
    r.t_start, r.t_first, r.t_last, r.t_end = 0.0, 0.25, 0.75, 1.0
    return r


class ScriptedClient:
    """Replies in order; remembers what it was sent."""

    def __init__(self, replies, forever=None):
        self.replies, self.forever, self.requests = list(replies), forever, []

    def chat(self, messages, max_tokens=256, **kwargs):
        self.requests.append({"messages": copy.deepcopy(messages), "max_tokens": max_tokens, **kwargs})
        return self.replies.pop(0) if self.replies else self.forever()


class Loop(Scratch):
    def run_loop(self, replies, forever=None, max_turns=6):
        client = ScriptedClient(replies, forever)
        return client, agent.run_agent(client, "Do the thing.", self.box, "abc123", max_turns=max_turns, max_tokens=512)

    def test_tool_round_trip(self):
        self.good("write_file", path="a.txt", content="41\n")
        client, result = self.run_loop([
            reply("Let me look.", [{"id": "call_x", "name": "read_file", "arguments": '{"path": "a.txt"}'}]),
            reply("It says 41.\nANSWER: 41")])
        self.assertEqual(result["outcome"], "answered")
        self.assertEqual(result["final_text"], "It says 41.\nANSWER: 41")
        first, second = client.requests
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user"])
        self.assertTrue(first["messages"][0]["content"].startswith("[run abc123]\n"))
        self.assertEqual(first["tools"], agent_tools.TOOLS)
        self.assertEqual(first["tool_choice"], "auto")
        self.assertEqual(first["max_tokens"], 512)
        self.assertNotIn("cache", first)
        self.assertEqual(second["messages"][2], {"role": "assistant", "content": "Let me look.", "tool_calls": [
            {"id": "call_x", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]})
        self.assertEqual(second["messages"][3], {"role": "tool", "tool_call_id": "call_x", "content": "41"})
        self.assertEqual(second["messages"][:2], first["messages"])     # the prefix is resent unchanged
        self.assertEqual([t["tools"] for t in result["turns"]], [["read_file"], []])
        self.assertEqual(result["turns"][0]["ttft_s"], 0.25)
        self.assertEqual(result["turns"][0]["cached_tokens"], 80)

    def test_invalid_calls_are_answered_and_counted(self):
        client, result = self.run_loop([
            reply("", [{"id": None, "name": "read_file", "arguments": '{"path": "a.txt"'},          # cut-off JSON, no id
                       {"id": "c2", "name": "open_file", "arguments": '{"path": "a.txt"}'},           # unknown tool
                       {"id": "c3", "name": "read_file", "arguments": '["a.txt"]'},                   # not an object
                       {"id": "c4", "name": "", "arguments": None},                                   # nothing usable
                       {"id": "c5", "name": "read_file", "arguments": '{"path": "missing.txt"}'}]),   # valid, but fails
            reply("Giving up.")])
        turn = result["turns"][0]
        self.assertEqual((turn["invalid"], turn["tool_errors"], len(turn["tools"])), (4, 1, 5))
        sent = client.requests[1]["messages"]
        calls = sent[2]["tool_calls"]
        self.assertIsNone(sent[2]["content"])
        self.assertEqual([c["id"] for c in calls], ["call_1_0", "c2", "c3", "c4", "c5"])
        self.assertEqual([c["function"]["arguments"] for c in calls], ["{}", '{"path": "a.txt"}', "{}", "{}", '{"path": "missing.txt"}'])
        self.assertEqual([c["function"]["name"] for c in calls], ["read_file", "open_file", "read_file", "unknown_tool", "read_file"])
        tools = sent[3:]
        self.assertEqual([m["tool_call_id"] for m in tools], ["call_1_0", "c2", "c3", "c4", "c5"])
        self.assertTrue(all(m["role"] == "tool" and m["content"].startswith("error:") for m in tools))
        self.assertIn("not valid JSON", tools[0]["content"])
        self.assertIn("no tool named 'open_file'", tools[1]["content"])
        self.assertIn("no such file", tools[4]["content"])

    def test_parallel_calls_run_in_order(self):
        client, result = self.run_loop([
            reply("", [{"id": "w", "name": "write_file", "arguments": '{"path": "n.txt", "content": "7"}'},
                       {"id": "r", "name": "read_file", "arguments": '{"path": "n.txt"}'}]),
            reply("ANSWER: 7")])
        self.assertEqual([m["content"] for m in client.requests[1]["messages"][3:]], ["wrote 1 characters to n.txt", "7"])
        self.assertEqual(len(result["turns"][0]["tools"]), 2)

    def test_stops_at_max_turns(self):
        client, result = self.run_loop([], forever=lambda: reply("", [{"id": "x", "name": "list_dir", "arguments": "{}"}]), max_turns=4)
        self.assertEqual((result["outcome"], len(result["turns"]), len(client.requests)), ("max_turns", 4, 4))

    def test_stops_on_a_request_error(self):
        client, result = self.run_loop([reply("", [{"id": "x", "name": "list_dir", "arguments": "{}"}]),
                                        reply(error="HTTP 500: out of memory")])
        self.assertEqual((result["outcome"], result["error"], len(result["turns"])), ("request_error", "HTTP 500: out of memory", 2))

    def test_a_reply_cut_at_the_token_limit_ends_the_run_in_every_shape(self):
        self.good("write_file", path="a.txt", content="1\n")
        as_text = reply("call:run_python{code:<|\"|>import csv", finish="length")                 # the unfinished call as text
        as_call = reply("", [{"id": "x", "name": "write_file", "arguments": '{"path": "a.txt", "content": "9'}])
        as_call.finish = "length"                                                                 # or as a call
        whole = reply("", [{"id": "y", "name": "write_file", "arguments": '{"path": "a.txt", "content": "9"}'}])
        whole.finish = "length"                                                                   # even a complete one
        for cut in (as_text, as_call, whole):
            client, result = self.run_loop([reply("", [{"id": "l", "name": "list_dir", "arguments": "{}"}]), cut, reply("never sent")])
            self.assertEqual((result["outcome"], len(result["turns"]), len(client.requests)), ("cut_off", 2, 2))
            self.assertEqual(result["turns"][1]["invalid"], 0)
            self.assertEqual(self.good("read_file", path="a.txt"), "1")

    def test_unparsed_call_heuristic(self):
        for text in ('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>', "call:read_file{path:a.txt}",
                     '```json\n{"name": "list_dir", "arguments": {}}\n```', "read_file(path='a.txt')", "[TOOL_CALLS] [..]"):
            self.assertTrue(agent.looks_like_tool_call(text), text)
        for text in ("ANSWER: 42", "I read the file with read_file and the total is 7.", "The function calc_tax was renamed.", ""):
            self.assertFalse(agent.looks_like_tool_call(text), text)


class FakeContext:
    def __init__(self, root, client, profile, capable=True, scenarios=()):
        self.run_dir = os.path.join(root, "run")
        self.rec = records.Recorder(os.path.join(root, "results.jsonl"), {
            "machine": "test", "engine": "fake", "variant": "plain", "backend": "none", "model": "m", "profile": "quick",
            "run_id": f"run-{len(os.listdir(root))}"}, echo=lambda *_: None)
        self.client, self.profile, self._capable, self.scenarios = client, profile, capable, list(scenarios)

    def p(self, key, default=None):
        return self.profile.get(key, default)

    def want(self, scenario):
        return not self.scenarios or scenario in self.scenarios

    def capable(self, feature):
        return self._capable


class SolvingClient:
    """Answers each task with its reference solution's final text after one list_dir call (thread-safe)."""

    def __init__(self, fail_task=None):
        self.lock, self.calls, self.fail_task = threading.Lock(), 0, fail_task
        self.answers = {}
        for task in agent_tasks.ALL:
            root = tempfile.mkdtemp(prefix="agent-ref-")
            try:
                task.setup(root)
                self.answers[task.prompt] = (task, task.solve(agent_tools.Sandbox(root)))
            finally:
                shutil.rmtree(root, True)

    def chat(self, messages, max_tokens=256, **kwargs):
        with self.lock:
            self.calls += 1
        task, final = self.answers[messages[1]["content"]]
        if task.id == self.fail_task:
            return reply(error="HTTP 500: boom")
        if len(messages) == 2:
            return reply("", [{"id": "c1", "name": "list_dir", "arguments": "{}"}], prompt=900, cached=0)
        return reply(final, prompt=1000, cached=900)


class Suite(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="agent-suite-")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.profile = {"agent.tasks": 7, "agent.max_turns": 5, "agent.concurrent": 2, "agent.concurrent_tasks": 3, "parallel": 4}

    def rows(self):
        return list(records.read_rows(os.path.join(self.root, "results.jsonl")))

    def test_records_resume_and_summary(self):
        client = SolvingClient()
        context = FakeContext(self.root, client, self.profile)
        agent.run(context)
        context.rec.close()
        rows = self.rows()
        cells = {(r["scenario"], r["case"]): r["status"] for r in rows if r["kind"] == "cell"}
        tasks = agent_tasks.select(7)
        self.assertEqual({c for s, c in cells if s == "tasks"}, {t.id for t in tasks})
        self.assertEqual({c for s, c in cells if s == "summary"}, {"all", *agent_tasks.CATEGORIES})
        self.assertEqual(cells[("concurrent", "2x")], "ok")
        self.assertTrue(all(status == "ok" for status in cells.values()))
        # File-state tasks are not solved by a client that only answers: the checker, not the reply, decides.
        task_rows = {r["case"]: r for r in rows if r["kind"] == "sample" and r["scenario"] == "tasks" and r.get("row") == "task"}
        self.assertFalse(task_rows["edit-ini-port"]["ok"])
        self.assertTrue(task_rows["csv-region-revenue"]["ok"])
        self.assertEqual((task_rows["csv-region-revenue"]["turns"], task_rows["csv-region-revenue"]["tool_calls"]), (2, 1))
        turn_rows = [r for r in rows if r["kind"] == "sample" and r["scenario"] == "tasks" and r.get("row") == "turn"]
        self.assertEqual(len(turn_rows), 14)
        metrics = {(r["scenario"], r["case"], r["metric"]): r for r in rows if r["kind"] == "metric"}
        success = metrics[("summary", "all", "success")]
        answer_tasks = [t for t in tasks if t.id in ("csv-region-revenue", "recover-wrong-path", "parallel-status-sum", "log-error-count")]
        self.assertEqual((success["passed"], success["n"]), (len(answer_tasks), 7))
        self.assertEqual(metrics[("summary", "all", "invalid_tool_calls")]["value"], 0)
        self.assertEqual(metrics[("summary", "all", "turns")]["value"], 2)
        self.assertEqual(metrics[("summary", "all", "later_turn_ttft_s")]["n"], 7)
        self.assertAlmostEqual(metrics[("summary", "all", "cached_fraction")]["value"], 0.9)
        self.assertEqual(metrics[("summary", "all", "first_turn_ttft_s")]["n"], 7)
        self.assertEqual(metrics[("concurrent", "2x", "success")]["n"], 3)
        self.assertEqual(metrics[("concurrent", "2x", "aggregate_tok_s")]["n"], 1)
        self.assertTrue(os.path.isfile(os.path.join(context.run_dir, "sandbox", "edit-ini-port-r0.transcript.json")))
        self.assertTrue(os.path.isfile(os.path.join(context.run_dir, "sandbox", "edit-ini-port-r0", "config", "app.ini")))
        # A second run finds every cell done: no request, no new row.
        before, calls = len(rows), client.calls
        again = FakeContext(self.root, client, self.profile)
        agent.run(again)
        again.rec.close()
        self.assertEqual((len(self.rows()), client.calls), (before, calls))
        # More tasks later: only the new ones run, and the summary covers all of them.
        more = FakeContext(self.root, client, dict(self.profile, **{"agent.tasks": 9}), scenarios=["tasks", "summary"])
        agent.run(more)
        more.rec.close()
        self.assertEqual(client.calls, calls + 4)
        latest = [r for r in self.rows() if r["kind"] == "metric" and (r["scenario"], r["case"], r["metric"]) == ("summary", "all", "success")][-1]
        self.assertEqual(latest["n"], 9)

    def test_a_failed_request_fails_the_cell_and_the_task(self):
        client = SolvingClient(fail_task="csv-region-revenue")
        context = FakeContext(self.root, client, self.profile, scenarios=["tasks", "summary"])
        agent.run(context)
        context.rec.close()
        rows = self.rows()
        cells = {(r["scenario"], r["case"]): r for r in rows if r["kind"] == "cell"}
        self.assertEqual(cells[("tasks", "csv-region-revenue")]["status"], "failed")
        self.assertIn("boom", cells[("tasks", "csv-region-revenue")]["reason"])
        success = [r for r in rows if r["kind"] == "metric" and (r["scenario"], r["case"], r["metric"]) == ("summary", "all", "success")][-1]
        self.assertEqual((success["n"], success["failed"]), (7, 1))
        self.assertIn("csv-region-revenue", success["tasks_failed"])

    def test_metrics_leave_out_turns_without_a_first_delta(self):
        context = FakeContext(self.root, None, self.profile)

        def turn(number, ttft, total, cached=900, prompt=1000, served=None):
            return {"turn": number, "ttft_s": ttft, "total_s": total, "prompt_tokens": prompt, "cached_tokens": cached,
                    "completion_tokens": 10, "finish": "stop", "error": None, "tools": [], "invalid": 0, "tool_errors": 0,
                    "server_prompt_ms": served}

        results = [{"task": "a", "category": "edit", "ok": True, "turns": 3, "tool_calls": 2, "invalid_tool_calls": 1,
                    "tool_errors": 0, "parallel_turns": 0, "wall_s": 3.0, "prompt_tokens": 3000, "completion_tokens": 30,
                    "suspect_unparsed_call": False, "cut_off": False,
                    "turn_rows": [turn(1, 0.5, 0.6, cached=0), turn(2, 0.2, 1.0, served=40.0), turn(3, None, 0.05, served=20.0)]},
                   {"task": "b", "category": "edit", "ok": False, "turns": 1, "tool_calls": 0, "invalid_tool_calls": 0,
                    "tool_errors": 0, "parallel_turns": 0, "wall_s": 9.0, "prompt_tokens": 1000, "completion_tokens": 1024,
                    "suspect_unparsed_call": False, "cut_off": True, "turn_rows": [turn(1, 0.4, 9.0, cached=None)]}]
        self.assertEqual(agent.write_metrics(context.rec, "summary", "all", results), 0)
        context.rec.close()
        metrics = {r["metric"]: r for r in self.rows() if r["kind"] == "metric"}
        self.assertEqual((metrics["success"]["passed"], metrics["success"]["n"], metrics["success"]["failed"]), (1, 2, 0))
        self.assertEqual((metrics["later_turn_ttft_s"]["n"], metrics["later_turn_ttft_s"]["failed"], metrics["later_turn_ttft_s"]["value"]), (1, 0, 0.2))
        self.assertEqual((metrics["later_turn_total_s"]["n"], metrics["later_turn_total_s"]["max"]), (2, 1.0))
        self.assertEqual((metrics["later_turn_server_prompt_ms"]["n"], metrics["later_turn_server_prompt_ms"]["value"]), (2, 30.0))
        self.assertEqual(metrics["first_turn_ttft_s"]["n"], 2)
        self.assertEqual((metrics["cached_fraction"]["n"], metrics["cached_fraction"]["value"]), (1, 0.9))
        self.assertEqual(metrics["invalid_tool_calls"]["value"], 1)
        self.assertEqual(metrics["cut_off_tasks"]["value"], 1)
        self.assertEqual(metrics["completion_tokens"]["total"], 1054)

    def test_without_tool_support_every_cell_is_skipped(self):
        client = ScriptedClient([])
        context = FakeContext(self.root, client, self.profile, capable=False)
        agent.run(context)
        context.rec.close()
        cells = [r for r in self.rows() if r["kind"] == "cell"]
        self.assertEqual(len(cells), 7 + 8 + 1)
        self.assertTrue(all(r["status"] == "skipped" and "tool calling" in r["reason"] for r in cells))
        self.assertEqual(client.requests, [])


if __name__ == "__main__":
    unittest.main()
