#!/usr/bin/env python3
"""Small task evaluation of a chat model behind an OpenAI-compatible server, to compare engines (or an engine's arithmetics)
serving the same weights: every task has an answer the script checks itself. Math word problems, logic, code (run against
unit tests), JSON extraction, tool calls, format constraints and Chinese prompts.

It is a regression and parity check, not a benchmark of the model: the tasks are few and were written for this script. Two
engines that serve one model right should pass nearly the same tasks.

usage: openai-task-eval.py --url http://127.0.0.1:8000 --label NAME --out results.json
       [--effort low] [--max-tokens 2048] [--temperature 0] [--only math,code] [--repeat 1] [--parallel 1]
       [--gsm8k eng/validation/qwen4/data/gsm8k_test_first50.jsonl] [--extra-body '{"think": false}']

--gsm8k adds the public GSM8K test questions of a JSONL file (question, answer) as the kind "gsm8k". --extra-body merges a JSON
object into every request: engines spell the same switch differently ("think": false; "chat_template_kwargs": {...}).

Generated code runs in a child python with a time limit; on macOS under sandbox-exec without network or file writes. Elsewhere
run the script in a container.
"""
import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

NUM = r"-?\d[\d,]*(?:\.\d+)?"


def last_number(text):
    """The number a reply ends with: the boxed one, a last line that is nothing else (what the tasks ask for), the one after the
    last "answer", or the last of the text."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed and re.search(NUM, boxed[-1]):
        text = boxed[-1]
    lines = [line for line in text.splitlines() if line.strip()]
    alone = lines and re.fullmatch(r"[\s*_$`\\()\[\]]*(" + NUM + r")[\s*_$`%.\\()\[\]]*", lines[-1])
    if alone:
        return float(alone.group(1).replace(",", ""))
    marked = re.findall(r"answer\s*(?:is|:)?\s*\**\s*[^\d\-]{0,12}(" + NUM + ")", text, re.I)
    found = marked or re.findall(NUM, text)
    return float(found[-1].replace(",", "")) if found else None


def number(want, tol=1e-6):
    def check(text, _):
        got = last_number(text)
        return got is not None and abs(got - want) <= tol, f"got {got}, want {want}"
    return check


def word(*alternatives):
    def check(text, _):
        tail = text.strip().splitlines()[-1] if text.strip() else ""
        ok = any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", tail, re.I) for a in alternatives)
        return ok, f"last line {tail[:80]!r}, want {alternatives}"
    return check


def code(function, tests):
    def check(text, _):
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
        source = next((b for b in reversed(blocks) if f"def {function}" in b), None)
        if source is None:
            return False, "no code block defines " + function
        program = source + "\n\n" + "\n".join(f"assert {t}, {t!r}" for t in tests) + "\nprint('PASS')\n"
        with tempfile.TemporaryDirectory() as d:
            command = [sys.executable, "-I", "-c", program]
            if sys.platform == "darwin":
                command = ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)(deny file-write*)"] + command
            try:
                p = subprocess.run(command, cwd=d, capture_output=True, text=True, timeout=10, env={"PATH": os.environ["PATH"]})
            except subprocess.TimeoutExpired:
                return False, "timed out"
        return p.stdout.strip().endswith("PASS"), (p.stderr.strip().splitlines() or ["?"])[-1][:120]
    return check


def as_json(test):
    def check(text, _):
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            value = json.loads(body)
        except ValueError as e:
            return False, f"not JSON: {e}"
        try:
            return bool(test(value)), json.dumps(value)[:120]
        except (KeyError, TypeError, IndexError) as e:
            return False, f"{type(e).__name__} {e}: {json.dumps(value)[:100]}"
    return check


def call(name, test):
    def check(_, message):
        calls = message.get("tool_calls") or []
        if name is None:
            return not calls and bool(message.get("content")), f"{len(calls)} calls"
        for c in calls:
            if c["function"]["name"] == name:
                args = json.loads(c["function"]["arguments"])
                try:
                    if test(args):
                        return True, json.dumps(args)
                except (KeyError, TypeError):
                    pass
        return False, json.dumps([c["function"] for c in calls])[:160]
    return check


def holds(test, why):
    def check(text, _):
        return bool(test(text.strip())), why
    return check


def tool(name, description, required, **properties):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


TOOLS = [
    tool("get_weather", "Current weather for a city.", ["city"], city={"type": "string"},
         unit={"type": "string", "enum": ["celsius", "fahrenheit"]}),
    tool("search_flights", "Find flights on a date.", ["origin", "destination", "date"], origin={"type": "string", "description": "IATA code"},
         destination={"type": "string", "description": "IATA code"}, date={"type": "string", "description": "YYYY-MM-DD"},
         max_stops={"type": "integer"}),
    tool("create_event", "Add an event to the calendar.", ["title", "start", "duration_minutes"], title={"type": "string"},
         start={"type": "string", "description": "YYYY-MM-DDTHH:MM"}, duration_minutes={"type": "integer"},
         attendees={"type": "array", "items": {"type": "string"}}),
    tool("convert_currency", "Convert an amount between currencies.", ["amount", "from", "to"], amount={"type": "number"},
         **{"from": {"type": "string", "description": "ISO code"}, "to": {"type": "string", "description": "ISO code"}}),
]

ASK = " Give the final answer as a number on the last line."
LAST = " End with the answer alone on the last line."
T = [
    ("math", "A bakery sells muffins at 3 for $4.50. Dana buys 14 muffins and pays with a $50 bill. How much change does she get, in dollars?" + ASK, number(29)),
    ("math", "A train leaves at 09:40 and travels 330 km at 88 km/h without stopping. How many minutes does the trip take?" + ASK, number(225)),
    ("math", "Pipe A fills a tank in 6 hours, pipe B in 8 hours, and pipe C empties it in 12 hours. All three open at noon and C is closed at 14:00. How many hours after noon is the tank full?" + ASK, number(4)),
    ("math", "In a class of 40, 22 study French, 18 study Spanish and 7 study both. How many study neither?" + ASK, number(7)),
    ("math", "A shirt is discounted 25%, then a further 20% off the reduced price. The final price is $36. What was the original price in dollars?" + ASK, number(60)),
    ("math", "What is the sum of all positive integers below 200 divisible by 3 or 7?" + ASK, number(8530)),
    ("math", "How many positive divisors does 2520 have?" + ASK, number(48)),
    ("math", "Find the remainder when 7^222 is divided by 11." + ASK, number(5)),
    ("math", "Two fair dice are rolled. The probability that the sum is a prime number is a/b in lowest terms. What is a + b?" + ASK, number(17)),
    ("math", "The sides of a triangle are 13, 14 and 15. What is its area?" + ASK, number(84)),
    ("math", "If 3x + 2y = 31 and 5x - 4y = 15, what is x * y?" + ASK, number(35)),
    ("math", "A sequence starts 2, 5 and each later term is the sum of the previous two. What is the 10th term?" + ASK, number(212)),
    ("math", "How many ways can the letters of the word LEVEL be arranged?" + ASK, number(30)),
    ("math", "A car loses 15% of its value each year. It costs $24,000 new. What is it worth after 3 years, to the nearest dollar?" + ASK, number(14739)),
    ("math", "A 5% salt solution of 300 g is mixed with a 20% salt solution of 200 g. What is the percentage of salt in the mixture?" + ASK, number(11)),
    ("math", "Compute the determinant of the matrix [[2, -1, 3], [0, 4, 5], [1, 2, -2]]." + ASK, number(-53)),
    ("logic", "Anna is taller than Ben. Carla is shorter than Ben. Dora is taller than Anna. Who is the second tallest?" + LAST, word("Anna")),
    ("logic", "Three boxes are labeled Apples, Oranges and Mixed; every label is wrong. You draw one fruit from the box labeled Mixed and it is an apple. What does the box labeled Oranges contain: Apples, Oranges or Mixed?" + LAST, word("Mixed")),
    ("logic", "If all bloops are razzies and some razzies are lazzies, must some bloops be lazzies? Answer yes or no." + LAST, word("no")),
    ("logic", "Today is Wednesday. What day of the week will it be 100 days from now?" + LAST, word("Friday")),
    ("logic", "A says: B is lying. B says: C is lying. C says: A and B are both lying. Exactly one of them tells the truth. Who?" + LAST, word("B")),
    ("logic", "Which number continues the series 1, 1, 2, 6, 24, 120, ...?" + ASK, number(720)),
    ("logic", "A farmer has 17 sheep. All but 9 run away. How many are left?" + ASK, number(9)),
    ("logic", "Sort these words alphabetically and give the third one: walnut, almond, pecan, cashew, hazelnut." + LAST, word("hazelnut")),
    ("code", "Write a Python function `merge_intervals(intervals)` that merges overlapping or touching closed integer intervals given as [start, end] lists and returns them sorted. Reply with one Python code block.",
     code("merge_intervals", ["merge_intervals([[1,3],[2,6],[8,10],[10,12]]) == [[1,6],[8,12]]", "merge_intervals([]) == []", "merge_intervals([[5,7],[1,2]]) == [[1,2],[5,7]]", "merge_intervals([[1,10],[2,3]]) == [[1,10]]"])),
    ("code", "Write a Python function `roman_to_int(s)` that converts a Roman numeral to an integer. Reply with one Python code block.",
     code("roman_to_int", ["roman_to_int('MCMXCIV') == 1994", "roman_to_int('LVIII') == 58", "roman_to_int('IV') == 4", "roman_to_int('MMXXVI') == 2026"])),
    ("code", "Write a Python function `lru(capacity, ops)` simulating an LRU cache. `ops` is a list of ('put', key, value) and ('get', key) tuples; return the list of results of the gets, -1 for a miss. A put of an existing key updates it and makes it most recent. Reply with one Python code block.",
     code("lru", ["lru(2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),('get',3),('get',4)]) == [1,-1,-1,3,4]", "lru(1, [('put','a',1),('put','a',2),('get','a')]) == [2]"])),
    ("code", "Write a Python function `evaluate(expr)` that evaluates an arithmetic expression string with +, -, *, /, parentheses, spaces and unary minus, without using eval or exec. Division is true division. Reply with one Python code block.",
     code("evaluate", ["evaluate('2 + 3 * 4') == 14", "evaluate('(2 + 3) * -4') == -20", "abs(evaluate('7 / 2 - 1') - 2.5) < 1e-9", "evaluate('-(3 - 5)') == 2", "evaluate('2*(3+(4-1))') == 12"])),
    ("code", "Write a Python function `longest_unique(s)` returning the length of the longest substring without repeated characters. Reply with one Python code block.",
     code("longest_unique", ["longest_unique('abcabcbb') == 3", "longest_unique('') == 0", "longest_unique('dvdf') == 3", "longest_unique('bbbb') == 1"])),
    ("code", "This function should return the second largest distinct value or None, and it is wrong for some inputs. Fix it. Reply with one Python code block.\n```python\ndef second_largest(xs):\n    a = b = 0\n    for x in xs:\n        if x > a:\n            a, b = x, a\n        elif x > b:\n            b = x\n    return b\n```",
     code("second_largest", ["second_largest([3,1,2]) == 2", "second_largest([5,5,4]) == 4", "second_largest([7]) is None", "second_largest([-3,-1,-2]) == -2", "second_largest([2,2]) is None"])),
    ("code", "Write a Python function `topo(n, edges)` returning a topological order of nodes 0..n-1 for directed edges (a, b), choosing the smallest available node each time, or [] if there is a cycle. Reply with one Python code block.",
     code("topo", ["topo(4, [(3,1),(1,0)]) == [2,3,1,0]", "topo(2, [(0,1),(1,0)]) == []", "topo(3, []) == [0,1,2]"])),
    ("json", "Extract the order as JSON with keys id (string), items (list of {name, qty}) and total (number). Reply with JSON only, no code fence.\n\nOrder #K-2291: two espresso cups, one kettle and 12 filters. The total came to 86.40 euros.",
     as_json(lambda v: v["total"] == 86.4 and "K-2291" in v["id"] and [i["qty"] for i in v["items"]] == [2, 1, 12])),
    ("json", "Reply with only a JSON array of the five largest planets of the solar system by diameter, largest first, as lowercase strings.",
     as_json(lambda v: v == ["jupiter", "saturn", "uranus", "neptune", "earth"])),
    ("json", "Convert to JSON only, an object mapping each name to its age as an integer: Maria is thirty-four, Tom is 7 and Yusuf turned fifty last week.",
     as_json(lambda v: {k.lower(): a for k, a in v.items()} == {"maria": 34, "tom": 7, "yusuf": 50})),
    ("json", "Reply with only JSON: {\"even\": [...], \"odd\": [...], \"sum\": n} for the numbers 7, 12, 5, 40, 33, 8. Keep the order in which they were given.",
     as_json(lambda v: v == {"even": [12, 40, 8], "odd": [7, 5, 33], "sum": 105})),
    ("tools", "What's the weather in Oslo right now, in Celsius?", call("get_weather", lambda a: a["city"].lower().startswith("oslo") and a.get("unit", "celsius") == "celsius")),
    ("tools", "Find me a nonstop flight from Lisbon to Zurich on March 3rd 2027.", call("search_flights", lambda a: (a["origin"], a["destination"], a["date"], a.get("max_stops")) == ("LIS", "ZRH", "2027-03-03", 0))),
    ("tools", "Put a 45 minute design review with ana@example.com and raj@example.com on my calendar for 2027-01-12 at 2:30 pm.",
     call("create_event", lambda a: a["start"].startswith("2027-01-12T14:30") and a["duration_minutes"] == 45 and sorted(a["attendees"]) == ["ana@example.com", "raj@example.com"])),
    ("tools", "How much is 250 US dollars in Japanese yen?", call("convert_currency", lambda a: (float(a["amount"]), a["from"].upper(), a["to"].upper()) == (250, "USD", "JPY"))),
    ("tools", "Who wrote the novel Middlemarch? You don't need any tool for this.", call(None, None)),
    ("format", "Name four rivers in Europe. Reply with exactly four lines, each a dash, a space and the river's name.", holds(lambda t: len(t.splitlines()) == 4 and all(re.fullmatch(r"- \S.*", x) for x in t.splitlines()), "four dashed lines")),
    ("format", "Describe the sea in exactly one sentence of exactly eight words.", holds(lambda t: len(re.findall(r"[\w'’-]+", t)) == 8, "eight words")),
    ("format", "Write the word 'lantern' backwards. Reply with the reversed word only.", holds(lambda t: t.strip(" .`*\"'").lower() == "nretnal", "nretnal")),
    ("format", "Reply with the numbers from 20 down to 10, comma-separated without spaces, and nothing else.", holds(lambda t: t == ",".join(map(str, range(20, 9, -1))), "20..10")),
    ("format", "Reply in capital letters only: what is the capital of Australia?", holds(lambda t: "CANBERRA" in t and t == t.upper(), "capitals")),
    ("chinese", "一个水果店有苹果和梨共96个，苹果的数量是梨的3倍。请问苹果有多少个？最后一行只写数字。", number(72)),
    ("chinese", "小明早上8:15出门，步行25分钟到车站，等车12分钟，乘车48分钟到公司。他几点到公司？最后一行只写时间，格式为HH:MM。", holds(lambda t: bool(re.search(r"0?9:40", t.splitlines()[-1])), "9:40")),
    ("chinese", "请用中文写一句恰好包含“月亮”和“河流”两个词的句子，只输出这一句。", holds(lambda t: "月亮" in t and "河流" in t and len(t.splitlines()) == 1, "both words, one line")),
    ("chinese", "把下面的句子翻译成英文，只输出译文：图书馆每周一闭馆。", holds(lambda t: re.search(r"library", t, re.I) and re.search(r"monday", t, re.I) and re.search(r"clos", t, re.I), "library closed Monday")),
]


def ask(args, model, prompt, kind):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": args.max_tokens, "temperature": args.temperature}
    if args.effort:
        body["reasoning_effort"] = args.effort
    if kind == "tools":
        body["tools"] = TOOLS
    body.update(args.extra_body)
    request = urllib.request.Request(args.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1200) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--effort", default="low")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--only", default="")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--parallel", type=int, default=1)
    p.add_argument("--gsm8k", help="a JSONL file of GSM8K questions and answers")
    p.add_argument("--extra-body", type=json.loads, default={}, help="a JSON object merged into every request")
    args = p.parse_args()
    model = json.load(urllib.request.urlopen(args.url + "/v1/models", timeout=30))["data"][0]["id"]
    if args.gsm8k:
        with open(args.gsm8k, encoding="utf-8") as f:
            for q in map(json.loads, filter(str.strip, f)):
                T.append(("gsm8k", q["question"] + ASK, number(float(q["answer"].split("####")[-1].replace(",", "")))))
    kinds = [k for k in args.only.split(",") if k]
    work = [(i, r) for r in range(args.repeat) for i, t in enumerate(T) if not kinds or t[0] in kinds]

    def one(item):
        i, r = item
        kind, prompt, check = T[i]
        start = time.time()
        try:
            reply = ask(args, model, prompt, kind)
            message, choice = reply["choices"][0]["message"], reply["choices"][0]
            text = message.get("content") or ""
            usage, finish = reply.get("usage", {}), choice.get("finish_reason")
            try:
                ok, why = check(text, message)
            except Exception as e:  # an answer its check cannot read (empty, JSON of another shape) is a wrong one, not the end of the run
                ok, why = False, f"{type(e).__name__}: {e}"
        except urllib.error.HTTPError as e:
            ok, why, text, usage, finish = False, f"HTTP {e.code} {e.read()[:200]!r}", "", {}, "error"
        except (ValueError, KeyError) as e:
            ok, why, usage, finish = False, f"{type(e).__name__}: {e}", {}, "error"
            text = ""
        row = dict(task=i, repeat=r, kind=kind, ok=ok, why=why, finish=finish, tokens=usage.get("completion_tokens"),
                   seconds=round(time.time() - start, 2), prompt=prompt, answer=text)
        if not ok:
            print(f"{args.label:14} {kind:8} #{i:<3} WRONG {finish} {str(why)[:150]}", flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(one, work))
    summary = {}
    for k in dict.fromkeys(t[0] for t in T):
        of = [r for r in rows if r["kind"] == k]
        if of:
            summary[k] = [sum(r["ok"] for r in of), len(of)]
    total = [sum(r["ok"] for r in rows), len(rows)]
    tokens = sum(r["tokens"] or 0 for r in rows)
    print(f"{args.label:14} " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in summary.items()) + f"  ALL {total[0]}/{total[1]}  tokens {tokens}")
    with open(args.out, "w") as f:
        json.dump(dict(label=args.label, args=vars(args), summary=summary, total=total, tokens=tokens, rows=rows), f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
