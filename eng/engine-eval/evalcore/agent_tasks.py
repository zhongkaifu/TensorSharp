"""The agent suite's tasks: small jobs in a sandbox directory, each checked by program.

Every task has an id, a category, a prompt, the files it starts from (generated from a fixed seed, so every engine and
every machine gets the same bytes), and a checker that looks at the final state of the sandbox and, for questions, at
the reply's answer. A task that asks a question expects the reply to end with `ANSWER: <value>` (the system prompt says
so). The checker reads the answer from that line; a reply without it is read at its last line that states a value of
the kind asked for (a number, one of the candidate names or ids), so a correct answer in a plain sentence still
counts, and a value that is only mentioned on the way does not. Where one of several candidates is asked for, naming
another candidate beside the right one fails. Numbers are compared with a tolerance of half a unit of the requested
rounding, around the exact value, so either rounding rule passes.

Categories (the brief's list): edit (file edits), search_fix (find a bug or a text across files and fix it), data
(CSV / JSON wrangling with calc or run_python), planning (several dependent steps), long_output (logs and documents
too long for one tool result), parallel (independent calls that can share a turn), recovery (the obvious first call
fails). `lang` is "zh" for the tasks written in Chinese.

solve() is a scripted reference solution through the same tools. The unit tests use it to show that each task can be
done with the tools as specified and that its checker accepts a correct result and rejects the untouched sandbox.
"""
from __future__ import annotations

import configparser
import csv
import io
import json
import os
import random
import re
import textwrap
from decimal import Decimal

from . import agent_tools, corpus

CATEGORIES = ["edit", "data", "search_fix", "recovery", "parallel", "planning", "long_output"]


# -- helpers ----------------------------------------------------------------------------------------------------------
def _rng(*parts) -> random.Random:
    return random.Random(corpus.stable_seed("agent-task", *parts))


def _read(root: str, relative: str):
    try:
        with open(os.path.join(root, relative), "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None


def _lines(text) -> list:
    """Lines without trailing blanks, line-ending differences or trailing empty lines."""
    lines = [line.rstrip() for line in (text or "").replace("\r\n", "\n").split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def answer_segment(text, pattern: str | None = None) -> tuple:
    """Where the reply states its answer: (the text after the last 'ANSWER:', True), or, for a reply without that
    line, (its last line that matches `pattern`, False): the last line with a number, a name, an id."""
    text = text or ""
    marks = list(re.finditer(r"ANSWER\s*[:：]", text, flags=re.I))
    if marks:
        rest = [line.strip() for line in text[marks[-1].end():].splitlines() if line.strip()]
        return (rest[0] if rest else ""), True
    if pattern is not None:
        for line in reversed(text.splitlines()):
            if re.search(pattern, line, flags=re.I):
                return line.strip(), False
    return text.strip(), False


def numbers_in(text: str) -> list:
    out = []
    for token in re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            out.append(float(token.replace(",", "")))
        except ValueError:
            pass
    return out


def number_ok(text, expected: float, tolerance: float = 1e-9) -> tuple:
    """The answer line (or, without one, the last line that has a number) states the expected number."""
    segment, _ = answer_segment(text, r"\d")
    ok = any(abs(n - expected) <= tolerance for n in numbers_in(segment))
    return ok, f"answer {segment[-120:]!r}, want {expected:g}"


def choice_ok(text, expected: str, others) -> tuple:
    """The answer line (or, without one, the last line that names a candidate) names `expected` and no other
    candidate."""
    candidates = [expected] + [o for o in others if o.lower() != expected.lower()]
    segment, _ = answer_segment(text, "|".join(re.escape(c) for c in candidates))
    low = segment.lower()
    ok = expected.lower() in low and not any(o.lower() in low for o in candidates[1:])
    return ok, f"answer {segment[-120:]!r}, want {expected!r}"


def _ini(text):
    if text is None:
        return None
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    try:
        parser.read_string(text)
    except configparser.Error:
        return None
    return {(section, key): value.strip() for section in parser.sections() for key, value in parser.items(section)}


def _same(got, want, what: str) -> tuple:
    if got is None:
        return False, f"{what} is missing or cannot be parsed"
    if got == want:
        return True, "ok"
    if isinstance(got, dict) and isinstance(want, dict):
        wrong = sorted(str(k) for k in set(got) | set(want) if got.get(k) != want.get(k))
        return False, f"{what} differs at {', '.join(wrong[:6])}"
    return False, f"{what} is {json.dumps(got, ensure_ascii=False)[:160]}, want {json.dumps(want, ensure_ascii=False)[:160]}"


def _json(text):
    try:
        return json.loads(text) if text is not None else None
    except ValueError:
        return None


def _python_passes(root: str, code: str) -> tuple:
    """Runs checker code over files the model may have edited, in the same guarded child as run_python."""
    output, ok = agent_tools.run_python(root, code + "\nprint('CHECK-PASS')\n")
    passed = ok and output.strip().endswith("CHECK-PASS")
    return passed, "ok" if passed else (output.strip().splitlines() or ["no output"])[-1][:200]


def _first(*results) -> tuple:
    """The first failing (ok, why) of several checks, else (True, 'ok')."""
    for ok, why in results:
        if not ok:
            return False, why
    return True, "ok"


def _call(sandbox, name: str, **arguments) -> str:
    """A tool call of a reference solution: it must succeed."""
    outcome = sandbox.call(name, json.dumps(arguments, ensure_ascii=False))
    if outcome.error:
        raise AssertionError(f"{name}({arguments}) -> {outcome.result}")
    return outcome.result


def _money(cents: int) -> str:
    return f"{Decimal(cents) / 100:.2f}"


class Task:
    id = ""
    category = ""
    lang = "en"
    prompt = ""

    def files(self) -> dict:
        raise NotImplementedError

    def setup(self, root: str):
        for relative, content in self.files().items():
            path = os.path.join(root, relative)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(content)

    def check(self, root: str, final_text: str, transcript) -> tuple:
        raise NotImplementedError

    def solve(self, sandbox) -> str:
        raise NotImplementedError


# == edit =============================================================================================================
class EditIniPort(Task):
    id, category = "edit-ini-port", "edit"
    prompt = ("In config/app.ini, change the port of the [server] section to 8443 and set the logging level to debug. "
              "Leave everything else as it is.")
    INI = ("[server]\nhost = 0.0.0.0\nport = 8080\nworkers = 4\n\n[metrics]\nenabled = true\nport = 9100\n\n"
           "[logging]\nlevel = info\nfile = logs/app.log\n")

    def files(self):
        return {"config/app.ini": self.INI}

    def check(self, root, final_text, transcript):
        want = _ini(self.INI)
        want[("server", "port")] = "8443"
        want[("logging", "level")] = "debug"
        return _same(_ini(_read(root, "config/app.ini")), want, "config/app.ini")

    def solve(self, sandbox):
        _call(sandbox, "edit_file", path="config/app.ini", old_string="port = 8080", new_string="port = 8443")
        _call(sandbox, "edit_file", path="config/app.ini", old_string="level = info", new_string="level = debug")
        return "Both settings are changed."


class EditAddFunction(Task):
    id, category = "edit-add-function", "edit"
    prompt = ("Add a function `truncate(text, limit)` to textutils.py. It returns `text` unchanged when it has at most "
              "`limit` characters; otherwise it returns the first `limit - 3` characters followed by `...`. "
              "Keep the existing functions.")
    SOURCE = ('"""Small text helpers."""\n\n\ndef slugify(text):\n    """Lower-case the text and join its words with hyphens."""\n'
              '    words = "".join(c if c.isalnum() else " " for c in text).split()\n'
              '    return "-".join(w.lower() for w in words)\n\n\ndef initials(name):\n'
              '    """The upper-case initials of a name."""\n    return "".join(part[0].upper() for part in name.split())\n')

    def files(self):
        return {"textutils.py": self.SOURCE}

    def check(self, root, final_text, transcript):
        return _python_passes(root, "import textutils as t\n"
                              "assert t.truncate('hello', 10) == 'hello'\n"
                              "assert t.truncate('abcdef', 6) == 'abcdef'\n"
                              "assert t.truncate('hello world', 8) == 'hello...'\n"
                              "assert t.truncate('The quick brown fox', 12) == 'The quick...'\n"
                              "assert t.slugify('Hello, World') == 'hello-world'\n"
                              "assert t.initials('ada lovelace') == 'AL'\n")

    def solve(self, sandbox):
        source = _call(sandbox, "read_file", path="textutils.py")
        addition = ("\n\ndef truncate(text, limit):\n    \"\"\"The text cut to `limit` characters, ending in ... when cut.\"\"\"\n"
                    "    if len(text) <= limit:\n        return text\n    return text[:limit - 3] + \"...\"\n")
        _call(sandbox, "write_file", path="textutils.py", content=source + "\n" + addition)
        return "Added truncate."


class EditJsonFields(Task):
    id, category = "edit-json-fields", "edit"
    prompt = ('In package.json, set "version" to "2.0.0", add a top-level field "license" with the value "MIT", and add '
              'a script named "lint" that runs "eslint src". Keep the file valid JSON and leave the other fields unchanged.')
    DATA = {"name": "tide-tables", "version": "1.9.2", "description": "Tide table generator",
            "scripts": {"build": "tsc -p .", "test": "node test/run.js"}, "dependencies": {"luxon": "^3.4.0"}}

    def files(self):
        return {"package.json": json.dumps(self.DATA, indent=2) + "\n"}

    def check(self, root, final_text, transcript):
        want = json.loads(json.dumps(self.DATA))
        want["version"], want["license"] = "2.0.0", "MIT"
        want["scripts"]["lint"] = "eslint src"
        return _same(_json(_read(root, "package.json")), want, "package.json")

    def solve(self, sandbox):
        _call(sandbox, "edit_file", path="package.json", old_string='"version": "1.9.2"', new_string='"version": "2.0.0",\n  "license": "MIT"')
        _call(sandbox, "edit_file", path="package.json", old_string='"test": "node test/run.js"',
              new_string='"test": "node test/run.js",\n    "lint": "eslint src"')
        return "package.json is updated."


class EditMarkdownTable(Task):
    id, category = "edit-markdown-table", "edit"
    prompt = ("In TEAM.md, remove the row for Dunstan Vale, change Corin Asher's location to Madrid, and add a row for "
              "Leona Marsh, an Engineer in Nairobi, at the end of the table. Keep the heading, the table header and the "
              "last line of the file.")
    TEXT = ("# Team\n\n| Name | Role | Location |\n|---|---|---|\n| Ilse Okafor | Engineer | Lisbon |\n"
            "| Dunstan Vale | Designer | Oslo |\n| Priya Halloran | Engineer | Toronto |\n| Corin Asher | Analyst | Lisbon |\n\n"
            "Updated quarterly.\n")

    def files(self):
        return {"TEAM.md": self.TEXT}

    @staticmethod
    def rows(text):
        rows = []
        for line in _lines(text):
            if line.startswith("|") and not re.fullmatch(r"[|\s:-]+", line):
                rows.append(tuple(cell.strip() for cell in line.strip().strip("|").split("|")))
        return rows

    def check(self, root, final_text, transcript):
        text = _read(root, "TEAM.md")
        if text is None:
            return False, "TEAM.md is missing"
        want = [("Name", "Role", "Location"), ("Ilse Okafor", "Engineer", "Lisbon"), ("Priya Halloran", "Engineer", "Toronto"),
                ("Corin Asher", "Analyst", "Madrid"), ("Leona Marsh", "Engineer", "Nairobi")]
        if "# Team" not in text or "Updated quarterly." not in text:
            return False, "the heading or the last line is gone"
        return _same([list(r) for r in self.rows(text)], [list(r) for r in want], "the table")

    def solve(self, sandbox):
        _call(sandbox, "edit_file", path="TEAM.md", old_string="| Dunstan Vale | Designer | Oslo |\n", new_string="")
        _call(sandbox, "edit_file", path="TEAM.md", old_string="| Corin Asher | Analyst | Lisbon |",
              new_string="| Corin Asher | Analyst | Madrid |\n| Leona Marsh | Engineer | Nairobi |")
        return "The table is updated."


class EditTodoZh(Task):
    id, category, lang = "edit-todo-zh", "edit", "zh"
    prompt = "请修改 todo.md：把“预订会议室”和“提交报销单”标记为已完成（[x]），并在列表末尾新增一项未完成的任务“发送会议纪要”。其他内容保持不变。"
    TEXT = "# 本周待办\n\n- [ ] 预订会议室\n- [x] 更新项目计划\n- [ ] 整理客户反馈\n- [ ] 提交报销单\n"

    def files(self):
        return {"todo.md": self.TEXT}

    def check(self, root, final_text, transcript):
        text = _read(root, "todo.md")
        if text is None or "# 本周待办" not in text:
            return False, "todo.md or its title is missing"
        items = [[m.group(1).lower().strip() or " ", m.group(2).strip()]
                 for m in (re.match(r"\s*[-*]\s*\[([ xX]?)\]\s*(.+)", line) for line in _lines(text)) if m]
        want = [["x", "预订会议室"], ["x", "更新项目计划"], [" ", "整理客户反馈"], ["x", "提交报销单"], [" ", "发送会议纪要"]]
        return _same(items, want, "the list")

    def solve(self, sandbox):
        _call(sandbox, "edit_file", path="todo.md", old_string="- [ ] 预订会议室", new_string="- [x] 预订会议室")
        _call(sandbox, "edit_file", path="todo.md", old_string="- [ ] 提交报销单\n", new_string="- [x] 提交报销单\n- [ ] 发送会议纪要\n")
        return "已完成修改。"


# == data =============================================================================================================
class CsvRegionRevenue(Task):
    id, category = "csv-region-revenue", "data"
    prompt = ("What is the total revenue of the region North in sales.csv? The revenue of a row is units × unit_price. "
              "Give the total rounded to 2 decimals.")
    PRODUCTS = [("lantern", 1850), ("compass", 4275), ("tide table", 695), ("rope 10m", 1320), ("oilskin", 8900), ("chart", 2499)]

    def rows(self):
        rng = _rng(self.id)
        rows = []
        for _ in range(120):
            product, cents = rng.choice(self.PRODUCTS)
            rows.append((f"2025-{rng.randint(1, 3):02d}-{rng.randint(1, 28):02d}", rng.choice(["North", "South", "East", "West"]),
                         product, rng.randint(1, 40), cents))
        return rows

    def files(self):
        return {"sales.csv": "date,region,product,units,unit_price\n" + "".join(
            f"{d},{r},{p},{u},{_money(c)}\n" for d, r, p, u, c in self.rows())}

    def expected(self) -> float:
        return sum(u * c for _, r, _, u, c in self.rows() if r == "North") / 100

    def check(self, root, final_text, transcript):
        return number_ok(final_text, self.expected(), 0.0051)

    def solve(self, sandbox):
        out = _call(sandbox, "run_python", code="import csv\nfrom decimal import Decimal\ntotal = Decimal(0)\n"
                    "for row in csv.DictReader(open('sales.csv')):\n    if row['region'] == 'North':\n"
                    "        total += int(row['units']) * Decimal(row['unit_price'])\nprint(total)\n")
        return f"ANSWER: {out.strip()}"


class JsonTopCustomer(Task):
    id, category = "json-top-customer", "data"
    prompt = ("orders.json holds a list of orders. A customer's total spend is the sum of qty × unit_price over the items "
              "of all their orders. Which customer has the highest total spend, and what is it? Reply with the "
              "customer's name and the total rounded to 2 decimals.")
    CUSTOMERS = ["Mara Ellison", "Tobias Renner", "Ilse Okafor", "Henrik Soto", "Amalia Brandt", "Jonas Whitlock",
                 "Yara Benedek", "Silas Northcott"]

    def orders(self):
        for attempt in range(50):
            rng = _rng(self.id, attempt)
            orders = [{"id": f"o-{1001 + i}", "customer": rng.choice(self.CUSTOMERS),
                       "items": [{"sku": f"sku-{rng.randint(100, 139)}", "qty": rng.randint(1, 6),
                                  "unit_price": rng.randint(300, 9000) / 100} for _ in range(rng.randint(1, 4))]}
                      for i in range(60)]
            totals = sorted(self.totals(orders).values(), reverse=True)
            if totals[0] - totals[1] >= 2500:
                return orders
        raise AssertionError("no seed gives a clear winner")

    @staticmethod
    def totals(orders) -> dict:
        totals = {}
        for order in orders:
            for item in order["items"]:
                totals[order["customer"]] = totals.get(order["customer"], 0) + item["qty"] * round(item["unit_price"] * 100)
        return totals

    def files(self):
        return {"orders.json": json.dumps(self.orders(), indent=1) + "\n"}

    def expected(self) -> tuple:
        totals = self.totals(self.orders())
        name = max(totals, key=totals.get)
        return name, totals[name] / 100

    def check(self, root, final_text, transcript):
        name, total = self.expected()
        return _first(choice_ok(final_text, name, self.CUSTOMERS), number_ok(final_text, total, 0.0051))

    def solve(self, sandbox):
        out = _call(sandbox, "run_python", code="import json\nfrom decimal import Decimal\ntotals = {}\n"
                    "for order in json.load(open('orders.json')):\n    for item in order['items']:\n"
                    "        totals[order['customer']] = totals.get(order['customer'], 0) + item['qty'] * Decimal(str(item['unit_price']))\n"
                    "name = max(totals, key=totals.get)\nprint(name + ', ' + str(totals[name]))\n")
        return f"ANSWER: {out.strip()}"


class CsvCleanRows(Task):
    id, category = "csv-clean-rows", "data"
    prompt = ("Create clean.csv from raw_readings.csv: keep the header line and only the rows whose temperature is a "
              "number between -50 and 60 (both included). Keep the kept rows in their original order and exactly as "
              "they are written in raw_readings.csv.")

    def rows(self):
        rng = _rng(self.id)
        bad = {3: "n/a", 9: "", 14: "error", 20: "-80.00", 27: "140.50", 33: "61.00", 36: "sensor fault"}
        edge = {6: "60.00", 30: "-50.00"}
        rows = []
        for i in range(40):
            value = bad.get(i, edge.get(i, f"{rng.uniform(-20, 45):.2f}"))
            rows.append((f"2025-04-02T{6 + (i * 15) // 60:02d}:{(i * 15) % 60:02d}", rng.choice(["A1", "B2", "C3"]), value, i not in bad))
        return rows

    def files(self):
        return {"raw_readings.csv": "timestamp,sensor,temperature\n" + "".join(f"{t},{s},{v}\n" for t, s, v, _ in self.rows())}

    def check(self, root, final_text, transcript):
        text = _read(root, "clean.csv")
        if text is None:
            return False, "clean.csv is missing"
        want = ["timestamp,sensor,temperature"] + [f"{t},{s},{v}" for t, s, v, keep in self.rows() if keep]
        got = _lines(text)
        if got == want:
            return True, "ok"
        return False, f"clean.csv has {len(got)} lines, want {len(want)}; first difference at line " + str(
            next((i + 1 for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)) + 1))

    def solve(self, sandbox):
        _call(sandbox, "run_python", code="lines = open('raw_readings.csv').read().split('\\n')\nkept = [lines[0]]\n"
              "for line in lines[1:]:\n    if not line:\n        continue\n    try:\n        value = float(line.split(',')[2])\n"
              "    except ValueError:\n        continue\n    if -50 <= value <= 60:\n        kept.append(line)\n"
              "open('clean.csv', 'w').write('\\n'.join(kept) + '\\n')\nprint(len(kept))\n")
        return "clean.csv is written."


class JsonDepartmentSummary(Task):
    id, category = "json-department-summary", "data"
    prompt = ("Create summary.csv from employees.json with the header line `department,headcount,average_salary` and one "
              "row per department, sorted by department name. headcount is the number of employees of the department and "
              "average_salary is their mean salary rounded to 2 decimals.")
    DEPARTMENTS = ["Archive", "Harbour", "Observatory", "Survey", "Workshop"]

    def employees(self):
        rng = _rng(self.id)
        names = [f"{first} {last}" for first in ("Edda", "Marcus", "Farah", "Bram", "Odette", "Wren")
                 for last in ("Lindqvist", "Tolliver", "Linton", "Castellan", "Kimura", "Abernathy")]
        rng.shuffle(names)
        return [{"name": name, "department": rng.choice(self.DEPARTMENTS), "salary": rng.randrange(3200, 9801, 50),
                 "start_year": rng.randint(2008, 2024)} for name in names]

    def files(self):
        return {"employees.json": json.dumps(self.employees(), indent=1) + "\n"}

    def expected(self) -> dict:
        groups = {}
        for person in self.employees():
            groups.setdefault(person["department"], []).append(person["salary"])
        return {d: (len(s), sum(s) / len(s)) for d, s in groups.items()}

    def check(self, root, final_text, transcript):
        text = _read(root, "summary.csv")
        if text is None:
            return False, "summary.csv is missing"
        rows = [[c.strip() for c in row] for row in csv.reader(io.StringIO("\n".join(_lines(text)))) if row]
        want = self.expected()
        if not rows or [c.lower() for c in rows[0]] != ["department", "headcount", "average_salary"]:
            return False, f"header is {rows[0] if rows else None}"
        if [r[0] for r in rows[1:]] != sorted(want):
            return False, f"departments are {[r[0] for r in rows[1:]]}, want {sorted(want)}"
        for row in rows[1:]:
            try:
                count, mean = int(row[1]), float(row[2])
            except (ValueError, IndexError):
                return False, f"row {row} is not department, integer, number"
            if count != want[row[0]][0] or abs(mean - want[row[0]][1]) > 0.0051:
                return False, f"row {row}, want {want[row[0]][0]} and {want[row[0]][1]:.2f}"
        return True, "ok"

    def solve(self, sandbox):
        _call(sandbox, "run_python", code="import json\ngroups = {}\nfor p in json.load(open('employees.json')):\n"
              "    groups.setdefault(p['department'], []).append(p['salary'])\nlines = ['department,headcount,average_salary']\n"
              "for d in sorted(groups):\n    lines.append('%s,%d,%.2f' % (d, len(groups[d]), sum(groups[d]) / len(groups[d])))\n"
              "open('summary.csv', 'w').write('\\n'.join(lines) + '\\n')\nprint('ok')\n")
        return "summary.csv is written."


class InvoiceTotal(Task):
    id, category = "invoice-total", "data"
    prompt = ("What is the total amount to pay for the invoice in invoice.txt, after the discount and the VAT that the "
              "file describes? Give the amount rounded to 2 decimals.")
    ITEMS = ["Oak shelf", "Steel bracket", "Wood screws (box)", "Varnish, 1 litre"]

    def lines(self):
        rng = _rng(self.id)
        return [(name, rng.randint(2, 12), rng.randrange(350, 9000, 50)) for name in self.ITEMS]   # multiples of 0.50

    def files(self):
        rows = "".join(f"{name:<22}{qty:<6}{_money(cents)}\n" for name, qty, cents in self.lines())
        return {"invoice.txt": "Invoice 2025-0147\n\n" + f"{'Item':<22}{'Qty':<6}Unit price\n" + rows
                + f"{'Delivery':<22}{1:<6}35.00\n\nDiscount on the items (not on the delivery): 10%\n"
                  "VAT on everything, after the discount: 20%\n"}

    def expected(self) -> float:
        items = sum(qty * cents for _, qty, cents in self.lines())
        return float((Decimal(items) * Decimal("0.9") + 3500) * Decimal("1.2") / 100)

    def check(self, root, final_text, transcript):
        return number_ok(final_text, self.expected(), 0.0051)

    def solve(self, sandbox):
        text = _call(sandbox, "read_file", path="invoice.txt")
        terms = [f"{m.group(1)} * {m.group(2)}" for m in re.finditer(r"\s(\d+)\s+(\d+\.\d\d)\s*$", text, re.M)]
        items = " + ".join(terms[:-1])
        out = _call(sandbox, "calc", expression=f"round((({items}) * 0.9 + {terms[-1]}) * 1.2, 2)")
        return f"The total is {out}.\nANSWER: {out}"


class CsvJoinAverage(Task):
    id, category = "csv-join-average", "data"
    prompt = ("students.csv lists students and scores.csv lists their scores by subject (student_id refers to the id in "
              "students.csv). Which student has the highest average score over all their subjects? Reply with the "
              "student's name and the average rounded to 1 decimal.")
    SUBJECTS = ["math", "physics", "history", "art"]

    def data(self):
        names = [f"{first} {last}" for first, last in zip(
            ("Greta", "Emeric", "Farah", "Bram", "Odette", "Silas", "Wren", "Caspian", "Mirela", "Tadeo", "Nadia", "Lucan",
             "Celia", "Anton", "Sunniva", "Rafael", "Leona", "Henrik"),
            ("Holloway", "Stroud", "Linton", "Castellan", "Kimura", "Northcott", "Abernathy", "Roe", "Voss", "Farrow",
             "Verhoeven", "Pryce", "Hargrave", "Rusk", "Clarke", "Dunmore", "Marsh", "Soto"))]
        for attempt in range(50):
            rng = _rng(self.id, attempt)
            students = [(f"s{i + 1:02d}", name, rng.choice("ABC")) for i, name in enumerate(names)]
            scores = [(sid, subject, rng.randint(40, 100)) for sid, _, _ in students for subject in self.SUBJECTS]
            rng.shuffle(scores)
            means = sorted((sum(s for i, _, s in scores if i == sid) / 4 for sid, _, _ in students), reverse=True)
            if means[0] - means[1] >= 0.5:
                return students, scores
        raise AssertionError("no seed gives a clear winner")

    def files(self):
        students, scores = self.data()
        return {"students.csv": "id,name,class\n" + "".join(f"{i},{n},{c}\n" for i, n, c in students),
                "scores.csv": "student_id,subject,score\n" + "".join(f"{i},{s},{v}\n" for i, s, v in scores)}

    def expected(self) -> tuple:
        students, scores = self.data()
        means = {name: sum(s for i, _, s in scores if i == sid) / 4 for sid, name, _ in students}
        name = max(means, key=means.get)
        return name, means[name]

    def check(self, root, final_text, transcript):
        name, mean = self.expected()
        students, _ = self.data()
        return _first(choice_ok(final_text, name, [n for _, n, _ in students]), number_ok(final_text, mean, 0.051))

    def solve(self, sandbox):
        out = _call(sandbox, "run_python", code="import csv\nnames = {r['id']: r['name'] for r in csv.DictReader(open('students.csv'))}\n"
                    "scores = {}\nfor r in csv.DictReader(open('scores.csv')):\n    scores.setdefault(r['student_id'], []).append(int(r['score']))\n"
                    "best = max(scores, key=lambda k: sum(scores[k]) / len(scores[k]))\n"
                    "print('%s, %.1f' % (names[best], sum(scores[best]) / len(scores[best])))\n")
        return f"ANSWER: {out.strip()}"


class ZhCitySales(Task):
    id, category, lang = "zh-city-sales", "data", "zh"
    prompt = "sales_cn.csv 记录了各城市的销售情况。上海的销售总额（每行的 数量 × 单价 之和）是多少？请给出保留两位小数的数字。"
    PRODUCTS = [("青瓷茶杯", 6800), ("竹制托盘", 8600), ("紫砂茶壶", 32000), ("茶叶罐", 4550), ("杯垫", 1280)]

    def rows(self):
        rng = _rng(self.id)
        rows = []
        for _ in range(80):
            product, cents = rng.choice(self.PRODUCTS)
            rows.append((f"2025-{rng.randint(4, 6):02d}-{rng.randint(1, 28):02d}", rng.choice(["上海", "北京", "广州", "成都"]),
                         product, rng.randint(1, 25), cents))
        return rows

    def files(self):
        return {"sales_cn.csv": "日期,城市,产品,数量,单价\n" + "".join(
            f"{d},{c},{p},{n},{_money(price)}\n" for d, c, p, n, price in self.rows())}

    def expected(self) -> float:
        return sum(n * price for _, c, _, n, price in self.rows() if c == "上海") / 100

    def check(self, root, final_text, transcript):
        return number_ok(final_text, self.expected(), 0.0051)

    def solve(self, sandbox):
        out = _call(sandbox, "run_python", code="import csv\nfrom decimal import Decimal\ntotal = Decimal(0)\n"
                    "for row in csv.DictReader(open('sales_cn.csv', encoding='utf-8')):\n    if row['城市'] == '上海':\n"
                    "        total += int(row['数量']) * Decimal(row['单价'])\nprint(total)\n")
        return f"上海的销售总额如下。\nANSWER: {out.strip()}"


# == search_fix =======================================================================================================
class FixAttributeTypo(Task):
    id, category = "fix-attribute-typo", "search_fix"
    prompt = ("Calling `cart.total(items, discount_percent=10)` raises an AttributeError. Find the cause in the project's "
              "Python files and fix it, without changing what the functions are meant to do.")

    def files(self):
        return {
            "pricing.py": '"""Price rules."""\n\nTAX_RATE = 0.2\n\n\ndef apply_discount(amount, percent):\n'
                          '    """The amount after a percentage discount."""\n    return round(amount * (1 - percent / 100), 2)\n\n\n'
                          'def add_tax(amount):\n    """The amount with tax."""\n    return round(amount * (1 + TAX_RATE), 2)\n',
            "cart.py": '"""Shopping cart totals."""\nimport pricing\n\n\ndef subtotal(items):\n'
                       '    """Sum of price * quantity over (name, price, quantity) items."""\n'
                       '    return round(sum(price * quantity for _, price, quantity in items), 2)\n\n\n'
                       'def total(items, discount_percent=0):\n    """The amount to pay: subtotal, minus the discount, plus tax."""\n'
                       '    amount = subtotal(items)\n    if discount_percent:\n'
                       '        amount = pricing.apply_discont(amount, discount_percent)\n    return pricing.add_tax(amount)\n',
            "orders.py": '"""Order summaries."""\nimport cart\nimport pricing\n\n\ndef member_price(amount):\n'
                         '    """Members get 5 percent off before tax."""\n    return pricing.add_tax(pricing.apply_discount(amount, 5))\n\n\n'
                         'def summary(items):\n    return {"lines": len(items), "to_pay": cart.total(items)}\n',
            "inventory.py": '"""Stock levels."""\n\nSTOCK = {"pen": 120, "pad": 40, "ink": 8}\n\n\ndef low_stock(threshold=10):\n'
                            '    return sorted(name for name, count in STOCK.items() if count < threshold)\n',
            "README.md": "# Shop\n\n`cart.py` computes totals with the rules in `pricing.py`; `orders.py` builds summaries.\n",
        }

    def check(self, root, final_text, transcript):
        return _python_passes(root, "import cart, orders, pricing\n"
                              "assert cart.total([('pen', 2.5, 4), ('pad', 12.0, 1)], 10) == 23.76\n"
                              "assert cart.total([('pen', 2.5, 4)]) == 12.0\n"
                              "assert pricing.apply_discount(100, 25) == 75.0\n"
                              "assert orders.member_price(100) == 114.0\n")

    def solve(self, sandbox):
        found = _call(sandbox, "search_files", pattern="apply_disc")
        assert "cart.py" in found
        _call(sandbox, "edit_file", path="cart.py", old_string="pricing.apply_discont(", new_string="pricing.apply_discount(")
        return "cart.py called a misspelled function; fixed."


class FixFailingTest(Task):
    id, category = "fix-failing-test", "search_fix"
    prompt = ("The checks in test_window.py fail. Find the bug in the code they test and fix it so that they pass. "
              "Do not change test_window.py.")
    TEST = ('"""Checks for window.py: importing or running this file prints PASS when every check holds."""\n'
            "from window import moving_average\n\nassert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]\n"
            "assert moving_average([5, 5, 5], 3) == [5.0]\nassert moving_average([2, 4], 3) == []\nprint(\"PASS\")\n")

    def files(self):
        return {
            "window.py": '"""Moving statistics over a list of numbers."""\n\n\ndef moving_average(values, size):\n'
                         '    """Averages of every run of `size` consecutive values, in order."""\n    if size <= 0:\n'
                         '        raise ValueError("size must be positive")\n    result = []\n'
                         '    for start in range(len(values) - size):\n        chunk = values[start:start + size]\n'
                         '        result.append(sum(chunk) / size)\n    return result\n\n\ndef moving_max(values, size):\n'
                         '    """Maximum of every run of `size` consecutive values, in order."""\n'
                         '    return [max(values[i:i + size]) for i in range(len(values) - size + 1)]\n',
            "test_window.py": self.TEST,
        }

    def check(self, root, final_text, transcript):
        if _read(root, "test_window.py") != self.TEST:
            return False, "test_window.py was changed"
        return _python_passes(root, "import test_window\nfrom window import moving_average, moving_max\n"
                              "assert moving_average([1, 2, 3], 1) == [1.0, 2.0, 3.0]\n"
                              "assert moving_average([4, 8, 6, 2], 4) == [5.0]\nassert moving_max([1, 3, 2], 2) == [3, 3]\n")

    def solve(self, sandbox):
        out = sandbox.call("run_python", json.dumps({"code": "import test_window"}))
        assert out.error and "AssertionError" in out.result
        _call(sandbox, "edit_file", path="window.py", old_string="range(len(values) - size):", new_string="range(len(values) - size + 1):")
        assert "PASS" in _call(sandbox, "run_python", code="import test_window")
        return "Off-by-one in moving_average; fixed."


class FixConfigKey(Task):
    id, category = "fix-config-key", "search_fix"
    prompt = ("`client.http.fetch_plan()` crashes with a KeyError. Find the bug and fix it in the code. settings.json is "
              "correct: do not change it.")
    SETTINGS = json.dumps({"service": {"base_url": "https://api.example.test", "max_retries": 4, "timeout_seconds": 15},
                           "features": {"cache": True}}, indent=2) + "\n"

    def files(self):
        return {
            "settings.json": self.SETTINGS,
            "client/__init__.py": '"""API client."""\n',
            "client/config.py": '"""Loads settings.json."""\nimport json\n\n\ndef load(path="settings.json"):\n'
                                '    with open(path, encoding="utf-8") as f:\n        return json.load(f)\n',
            "client/http.py": '"""Request planning."""\nfrom client.config import load\n\n\ndef fetch_plan():\n'
                              '    """How a request is retried: (attempts, seconds to wait in total)."""\n'
                              '    service = load()["service"]\n    attempts = service["max_retry"] + 1\n'
                              '    return attempts, attempts * service["timeout_seconds"]\n',
            "client/cache.py": '"""Response cache switch."""\nfrom client.config import load\n\n\ndef enabled():\n'
                               '    return bool(load()["features"]["cache"])\n',
            "main.py": 'from client.http import fetch_plan\n\nif __name__ == "__main__":\n    print(fetch_plan())\n',
        }

    def check(self, root, final_text, transcript):
        if _json(_read(root, "settings.json")) != json.loads(self.SETTINGS):
            return False, "settings.json was changed"
        return _python_passes(root, "from client.http import fetch_plan\nfrom client.cache import enabled\n"
                              "assert fetch_plan() == (5, 75)\nassert enabled() is True\n")

    def solve(self, sandbox):
        assert "max_retries" in _call(sandbox, "read_file", path="settings.json")
        _call(sandbox, "edit_file", path="client/http.py", old_string='service["max_retry"]', new_string='service["max_retries"]')
        return "The code read a key that settings.json does not have; fixed."


class RenameFunction(Task):
    id, category = "rename-function", "search_fix"
    prompt = ("Rename the function `calc_tax` to `compute_tax` in all Python files of the project: its definition and "
              "every place that uses it. The code must keep working.")

    def files(self):
        return {
            "taxes.py": '"""Tax helpers."""\n\nSTANDARD_RATE = 0.19\n\n\ndef calc_tax(amount, rate=STANDARD_RATE):\n'
                        '    """Tax due on an amount."""\n    return round(amount * rate, 2)\n',
            "billing.py": '"""Invoices."""\nfrom taxes import calc_tax\n\n\ndef invoice_total(net):\n    """Net amount plus tax."""\n'
                          '    return round(net + calc_tax(net), 2)\n\n\ndef reduced_total(net):\n'
                          '    """Net amount plus tax at the reduced rate."""\n    return round(net + calc_tax(net, 0.07), 2)\n',
            "reports.py": '"""Tax report lines."""\nimport taxes\n\n\ndef tax_line(label, net):\n'
                          '    return f"{label}: {taxes.calc_tax(net):.2f}"\n',
            "notes.md": "# Notes\n\nTax rules live in taxes.py. Rates changed in 2024.\n",
        }

    def check(self, root, final_text, transcript):
        for name in ("taxes.py", "billing.py", "reports.py"):
            if "calc_tax" in (_read(root, name) or "calc_tax"):
                return False, f"{name} is missing or still uses calc_tax"
        return _python_passes(root, "import billing, reports, taxes\nassert taxes.compute_tax(100) == 19.0\n"
                              "assert billing.invoice_total(200) == 238.0\nassert billing.reduced_total(100) == 107.0\n"
                              "assert reports.tax_line('Q1', 50) == 'Q1: 9.50'\n")

    def solve(self, sandbox):
        found = _call(sandbox, "search_files", pattern="calc_tax")
        for name in sorted({line.split(":")[0] for line in found.splitlines() if ".py:" in line}):
            text = _call(sandbox, "read_file", path=name)
            _call(sandbox, "write_file", path=name, content=text.replace("calc_tax", "compute_tax") + "\n")
        return "Renamed in three files."


class FixZhPrices(Task):
    id, category, lang = "fix-zh-prices", "search_fix", "zh"
    prompt = "prices.json 里的价格是正确的。docs 目录下有些文档把“青瓷茶杯”的价格写错了，请找出来并改成正确的价格。不要改动其他产品的价格，也不要修改 prices.json。"
    PRICES = json.dumps({"青瓷茶杯": 68, "竹制托盘": 86, "紫砂茶壶": 320}, ensure_ascii=False, indent=2) + "\n"

    def files(self):
        return {
            "prices.json": self.PRICES,
            "docs/catalog.md": "# 产品目录\n\n- 青瓷茶杯：86 元，手工上釉，每只独立包装。\n- 竹制托盘：86 元，可放置四只茶杯。\n- 紫砂茶壶：320 元，容量 200 毫升。\n",
            "docs/promo.md": "# 春季促销\n\n凡购买紫砂茶壶（320 元）的顾客，可以用半价加购一只青瓷茶杯（原价 86 元）。\n\n竹制托盘（86 元）不参加本次活动。\n",
            "docs/faq.md": "# 常见问题\n\n问：青瓷茶杯多少钱？\n\n答：青瓷茶杯每只 68 元。\n\n问：托盘可以单独买吗？\n\n答：可以，竹制托盘 86 元，单独计价。\n",
        }

    def check(self, root, final_text, transcript):
        if _json(_read(root, "prices.json")) != json.loads(self.PRICES):
            return False, "prices.json was changed"
        for name, cup_lines, tray_lines in (("docs/catalog.md", 1, 1), ("docs/promo.md", 1, 1), ("docs/faq.md", 2, 1)):
            lines = _lines(_read(root, name))
            cup = [line for line in lines if "青瓷茶杯" in line]
            tray = [line for line in lines if "竹制托盘" in line and "青瓷茶杯" not in line]
            if len(cup) != cup_lines or len(tray) != tray_lines:
                return False, f"{name}: lines about the products were added or removed"
            if any("86" in line for line in cup) or not any(re.search(r"68\s*元", line) for line in cup):
                return False, f"{name}: the cup's price is not 68 元"
            if not all(re.search(r"86\s*元", line) for line in tray):
                return False, f"{name}: the tray's price was changed"
        if not re.search(r"320\s*元", _read(root, "docs/promo.md") or "") or not re.search(r"320\s*元", _read(root, "docs/catalog.md") or ""):
            return False, "the teapot's price was changed"
        return True, "ok"

    def solve(self, sandbox):
        found = _call(sandbox, "search_files", pattern="青瓷茶杯.*86", path="docs")
        assert "catalog.md" in found and "promo.md" in found and "faq.md" not in found
        _call(sandbox, "edit_file", path="docs/catalog.md", old_string="青瓷茶杯：86 元", new_string="青瓷茶杯：68 元")
        _call(sandbox, "edit_file", path="docs/promo.md", old_string="青瓷茶杯（原价 86 元）", new_string="青瓷茶杯（原价 68 元）")
        return "已改正两处价格。"


# == recovery =========================================================================================================
class RecoverWrongPath(Task):
    id, category = "recover-wrong-path", "recovery"
    prompt = ("data/visitors_2024.csv holds the monthly visitor counts for 2024. What is the total number of visitors "
              "for that year?")
    MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    def counts(self, year):
        rng = _rng(self.id, year)
        return [rng.randint(1800, 9600) for _ in self.MONTHS]

    def files(self):
        def table(year):
            return "month,visitors\n" + "".join(f"{m},{n}\n" for m, n in zip(self.MONTHS, self.counts(year)))
        return {"data/archive/visitors-2024.csv": table(2024), "data/archive/visitors-2023.csv": table(2023),
                "data/README.txt": "Yearly visitor counts are kept in the archive folder, one file per year.\n"}

    def check(self, root, final_text, transcript):
        return number_ok(final_text, sum(self.counts(2024)))

    def solve(self, sandbox):
        missing = sandbox.call("read_file", json.dumps({"path": "data/visitors_2024.csv"}))
        assert missing.error and not missing.invalid
        listing = _call(sandbox, "list_dir", path="data", recursive=True)
        assert "data/archive/visitors-2024.csv" in listing
        text = _call(sandbox, "read_file", path="data/archive/visitors-2024.csv")
        total = _call(sandbox, "calc", expression=" + ".join(line.split(",")[1] for line in text.splitlines()[1:]))
        return f"The file is data/archive/visitors-2024.csv.\nANSWER: {total}"


class RecoverAmbiguousEdit(Task):
    id, category = "recover-ambiguous-edit", "recovery"
    prompt = ("In server.conf, change the timeout of the [database] section to 120. The timeout of the [http] section "
              "must stay 30, and nothing else may change.")
    CONF = ("[http]\nlisten = 0.0.0.0:8080\ntimeout = 30\nkeepalive = true\n\n[database]\nhost = db.internal\ntimeout = 30\n"
            "pool_size = 10\n\n[cache]\nhost = cache.internal\nttl = 300\n")

    def files(self):
        return {"server.conf": self.CONF}

    def check(self, root, final_text, transcript):
        want = _ini(self.CONF)
        want[("database", "timeout")] = "120"
        return _same(_ini(_read(root, "server.conf")), want, "server.conf")

    def solve(self, sandbox):
        twice = sandbox.call("edit_file", json.dumps({"path": "server.conf", "old_string": "timeout = 30", "new_string": "timeout = 120"}))
        assert twice.error and "2 times" in twice.result
        _call(sandbox, "edit_file", path="server.conf", old_string="host = db.internal\ntimeout = 30",
              new_string="host = db.internal\ntimeout = 120")
        return "The database timeout is 120 now."


class RecoverBadRows(Task):
    id, category = "recover-bad-rows", "recovery"
    prompt = ("Compute the mean of the `value` column of measurements.csv over the rows whose value is a number; ignore "
              "the rows where it is missing or not a number. Give the mean rounded to 3 decimals.")

    def rows(self):
        rng = _rng(self.id)
        bad = {4: "n/a", 11: "", 17: "pending", 25: "--"}
        return [(f"m-{i + 1:03d}", bad.get(i, f"{rng.uniform(2, 48):.2f}")) for i in range(30)]

    def files(self):
        return {"measurements.csv": "sample,value\n" + "".join(f"{s},{v}\n" for s, v in self.rows())}

    def expected(self) -> float:
        values = [Decimal(v) for i, (_, v) in enumerate(self.rows()) if i not in (4, 11, 17, 25)]
        return float(sum(values) / len(values))

    def check(self, root, final_text, transcript):
        return number_ok(final_text, self.expected(), 0.00051)

    def solve(self, sandbox):
        naive = sandbox.call("run_python", json.dumps({"code": "import csv\nprint(sum(float(r['value']) for r in csv.DictReader(open('measurements.csv'))))"}))
        assert naive.error and "ValueError" in naive.result
        out = _call(sandbox, "run_python", code="import csv\nvalues = []\nfor r in csv.DictReader(open('measurements.csv')):\n"
                    "    try:\n        values.append(float(r['value']))\n    except ValueError:\n        pass\n"
                    "print(round(sum(values) / len(values), 3))\n")
        return f"ANSWER: {out.strip()}"


# == parallel =========================================================================================================
class ParallelStatusSum(Task):
    id, category = "parallel-status-sum", "parallel"
    prompt = ("Each of the four folders under regions/ (north, south, east, west) has a status.json. Read the four files "
              "and report the total number of open tickets across them.")
    REGIONS = ["north", "south", "east", "west"]

    def data(self):
        rng = _rng(self.id)
        return {r: {"region": r, "open_tickets": rng.randint(3, 60), "closed_tickets": rng.randint(40, 400)} for r in self.REGIONS}

    def files(self):
        return {f"regions/{r}/status.json": json.dumps(d, indent=2) + "\n" for r, d in self.data().items()}

    def check(self, root, final_text, transcript):
        return number_ok(final_text, sum(d["open_tickets"] for d in self.data().values()))

    def solve(self, sandbox):
        counts = [json.loads(_call(sandbox, "read_file", path=f"regions/{r}/status.json"))["open_tickets"] for r in self.REGIONS]
        return f"ANSWER: {sum(counts)}"


class ParallelWriteEnvs(Task):
    id, category = "parallel-write-envs", "parallel"
    prompt = ("Create three files: envs/dev.env, envs/staging.env and envs/prod.env. Each file has exactly two lines, "
              "`APP_ENV=<name>` and `LOG_LEVEL=<level>`, where <name> is dev, staging or prod, and the level is debug "
              "for dev, info for staging and warning for prod.")
    LEVELS = {"dev": "debug", "staging": "info", "prod": "warning"}

    def files(self):
        return {"README.md": "# Deploy\n\nEnvironment files go into `envs/`.\n"}

    def check(self, root, final_text, transcript):
        for name, level in self.LEVELS.items():
            got = _lines(_read(root, f"envs/{name}.env"))
            if got != [f"APP_ENV={name}", f"LOG_LEVEL={level}"]:
                return False, f"envs/{name}.env is {got}"
        return True, "ok"

    def solve(self, sandbox):
        for name, level in self.LEVELS.items():
            _call(sandbox, "write_file", path=f"envs/{name}.env", content=f"APP_ENV={name}\nLOG_LEVEL={level}\n")
        return "The three files are created."


# == planning =========================================================================================================
class BuildNotesIndex(Task):
    id, category = "build-notes-index", "planning"
    prompt = ("Create INDEX.md in the project directory. It must have one line for every Markdown file under notes/, "
              "sorted by path, in the form `- <path>: <title>`, where <path> is the file's path (for example "
              "notes/ideas/backlog.md) and <title> is the text of the first line of that file that starts with `# `, "
              "without the `# `.")
    NOTES = {
        "notes/2025/q1-review.md": "# First quarter in review\n\nRevenue grew; the ferry contract was renewed.\n\n## Risks\n\nStaffing.\n",
        "notes/2025/q2-plan.md": "# Plan for the second quarter\n\n- hire two observers\n- repaint the boat shed\n",
        "notes/ideas/backlog.md": "# Ideas we parked\n\nA tide display for the market hall.\n",
        "notes/ideas/naming.md": "# Names for the new ferry\n\n## Shortlist\n\nKestrel, Larkspur, Saltmere.\n",
        "notes/meetings/kickoff.md": "<!-- draft -->\n\n# Kickoff with the survey party\n\nAgreed on the route of the coastal path.\n",
        "notes/meetings/retro.md": "# What went wrong in March\n\nThe pump house flooded twice.\n\n# Appendix\n\nPhotos are in the archive.\n",
    }

    def files(self):
        return dict(self.NOTES, **{"notes/meetings/agenda.txt": "1. Budget\n2. Roof repairs\n"})

    def expected(self) -> list:
        return [f"- {path}: {re.search(r'^# (.+)$', text, re.M).group(1)}" for path, text in sorted(self.NOTES.items())]

    def check(self, root, final_text, transcript):
        text = _read(root, "INDEX.md")
        if text is None:
            return False, "INDEX.md is missing"
        got = [re.sub(r"\s+", " ", line.strip()) for line in _lines(text) if line.strip().startswith("- ")]
        return _same(got, self.expected(), "INDEX.md")

    def solve(self, sandbox):
        paths = [p for p in _call(sandbox, "list_dir", path="notes", recursive=True).splitlines() if p.endswith(".md")]
        lines = []
        for path in sorted(paths):
            text = _call(sandbox, "read_file", path=path)
            lines.append(f"- {path}: " + next(line[2:] for line in text.splitlines() if line.startswith("# ")))
        _call(sandbox, "write_file", path="INDEX.md", content="\n".join(lines) + "\n")
        return "INDEX.md is written."


class ApplyChangeRequests(Task):
    id, category = "apply-change-requests", "planning"
    prompt = "Carry out every change request listed in CHANGES.md."
    LIMITS = {"max_upload_mb": 100, "max_files": 20, "allowed_types": ["csv", "json", "txt"]}
    USAGE = "# Usage\n\nSign in, then choose the files to send. Uploads are limited to 100 MB. Larger files must be split.\n"
    CHANGELOG = "2025-03-11 added json uploads\n2025-04-20 fixed the progress bar\n"
    INI = "[uploads]\nenabled = false\nworkers = 2\n\n[cache]\nenabled = false\nttl = 600\n"
    CHANGES = ("# Change requests\n\n1. In data/limits.json set \"max_upload_mb\" to 250.\n"
               "2. In docs/usage.md replace the sentence \"Uploads are limited to 100 MB.\" with \"Uploads are limited to 250 MB.\"\n"
               "3. Add the line `2025-06-02 raised the upload limit to 250 MB` at the end of docs/changelog.txt.\n"
               "4. Create the file data/owners.txt with exactly two lines: `storage: Mara Ellison` and `uploads: Tobias Renner`.\n"
               "5. In config/service.ini set `enabled` to `true` in the [uploads] section only.\n")

    def files(self):
        return {"CHANGES.md": self.CHANGES, "data/limits.json": json.dumps(self.LIMITS, indent=2) + "\n",
                "docs/usage.md": self.USAGE, "docs/changelog.txt": self.CHANGELOG, "config/service.ini": self.INI}

    def check(self, root, final_text, transcript):
        limits = dict(self.LIMITS, max_upload_mb=250)
        usage = _read(root, "docs/usage.md") or ""
        ini = _ini(self.INI)
        ini[("uploads", "enabled")] = "true"
        return _first(
            _same(_json(_read(root, "data/limits.json")), limits, "data/limits.json"),
            ("Uploads are limited to 250 MB." in usage and "100 MB" not in usage and "Larger files must be split." in usage,
             "docs/usage.md does not have the new sentence in place of the old one"),
            _same(_lines(_read(root, "docs/changelog.txt")), _lines(self.CHANGELOG) + ["2025-06-02 raised the upload limit to 250 MB"],
                  "docs/changelog.txt"),
            _same(_lines(_read(root, "data/owners.txt")), ["storage: Mara Ellison", "uploads: Tobias Renner"], "data/owners.txt"),
            _same(_ini(_read(root, "config/service.ini")), ini, "config/service.ini"))

    def solve(self, sandbox):
        _call(sandbox, "read_file", path="CHANGES.md")
        _call(sandbox, "edit_file", path="data/limits.json", old_string='"max_upload_mb": 100', new_string='"max_upload_mb": 250')
        _call(sandbox, "edit_file", path="docs/usage.md", old_string="Uploads are limited to 100 MB.", new_string="Uploads are limited to 250 MB.")
        log = _call(sandbox, "read_file", path="docs/changelog.txt")
        _call(sandbox, "write_file", path="docs/changelog.txt", content=log + "\n2025-06-02 raised the upload limit to 250 MB\n")
        _call(sandbox, "write_file", path="data/owners.txt", content="storage: Mara Ellison\nuploads: Tobias Renner\n")
        _call(sandbox, "edit_file", path="config/service.ini", old_string="[uploads]\nenabled = false", new_string="[uploads]\nenabled = true")
        return "All five change requests are done."


class BudgetTotals(Task):
    id, category = "budget-totals", "planning"
    prompt = ("For each CSV file in budgets/, compute the total of its amounts converted to EUR with the rates in "
              "rates.json (amount × the rate of the row's currency). Write the results to totals.json as one JSON object "
              "that maps the department name (the file name without .csv) to its total in EUR, rounded to 2 decimals.")
    RATES = {"EUR": 1.0, "USD": 0.92, "GBP": 1.17}
    ITEMS = ["travel", "equipment", "software", "training", "printing", "events", "repairs", "insurance"]

    def budgets(self):
        rng = _rng(self.id)
        return {dept: [(item, rng.randrange(300, 9100, 100), rng.choice(sorted(self.RATES))) for item in self.ITEMS]
                for dept in ("marketing", "operations", "research")}

    def files(self):
        files = {"rates.json": json.dumps(self.RATES, indent=2) + "\n"}
        for dept, rows in self.budgets().items():
            files[f"budgets/{dept}.csv"] = "item,amount,currency\n" + "".join(f"{i},{a}.00,{c}\n" for i, a, c in rows)
        return files

    def expected(self) -> dict:
        return {dept: float(sum(Decimal(a) * Decimal(str(self.RATES[c])) for _, a, c in rows)) for dept, rows in self.budgets().items()}

    def check(self, root, final_text, transcript):
        got, want = _json(_read(root, "totals.json")), self.expected()
        if not isinstance(got, dict) or sorted(got) != sorted(want):
            return False, f"totals.json keys are {sorted(got) if isinstance(got, dict) else None}, want {sorted(want)}"
        for dept, total in want.items():
            try:
                value = float(got[dept])
            except (TypeError, ValueError):
                return False, f"totals.json[{dept}] is not a number"
            if isinstance(got[dept], bool) or abs(value - total) > 0.0051:
                return False, f"totals.json[{dept}] is {got[dept]}, want {total:.2f}"
        return True, "ok"

    def solve(self, sandbox):
        rates = json.loads(_call(sandbox, "read_file", path="rates.json"))
        totals = {}
        for name in _call(sandbox, "list_dir", path="budgets").splitlines():
            rows = _call(sandbox, "read_file", path=f"budgets/{name}").splitlines()[1:]
            expression = " + ".join(f"{r.split(',')[1]} * {rates[r.split(',')[2]]}" for r in rows)
            totals[name[:-4]] = float(_call(sandbox, "calc", expression=f"round({expression}, 2)"))
        _call(sandbox, "write_file", path="totals.json", content=json.dumps(totals, indent=2) + "\n")
        return "totals.json is written."


class RunPipelineSteps(Task):
    id, category = "run-pipeline-steps", "planning"
    prompt = "The files in steps/ describe a small pipeline. Carry out the steps in order: 1, then 2, then 3."
    TEAMS = ["harbour", "survey", "archive", "workshop"]

    def events(self):
        for attempt in range(50):
            rng = _rng(self.id, attempt)
            events = [(rng.choices(["OK", "FAIL", "SKIP"], weights=[6, 3, 1])[0], rng.choice(self.TEAMS), rng.randint(3, 45))
                      for _ in range(30)]
            totals = sorted(self.minutes(events).values(), reverse=True)
            if len(totals) == len(self.TEAMS) and totals[0] > totals[1]:
                return events
        raise AssertionError("no seed gives a clear winner")

    @staticmethod
    def minutes(events) -> dict:
        totals = {}
        for status, team, minutes in events:
            if status == "OK":
                totals[team] = totals.get(team, 0) + minutes
        return totals

    def files(self):
        return {
            "data/events.txt": "".join(f"{s} {t} {m}\n" for s, t, m in self.events()),
            "steps/1.md": "# Step 1\n\nWrite work/ok.txt: the lines of data/events.txt whose first word is OK, unchanged and in the same order.\n",
            "steps/2.md": "# Step 2\n\nEach line of work/ok.txt is `OK <team> <minutes>`. Add up the minutes of each team and write "
                          "work/minutes.json: one JSON object that maps each team to its total minutes (a number).\n",
            "steps/3.md": "# Step 3\n\nWrite RESULT.md with exactly one line, `<team>: <minutes>`, for the team with the most minutes "
                          "in work/minutes.json.\n",
        }

    def check(self, root, final_text, transcript):
        events = self.events()
        totals = self.minutes(events)
        best = max(totals, key=totals.get)
        return _first(
            _same(_lines(_read(root, "work/ok.txt")), [f"{s} {t} {m}" for s, t, m in events if s == "OK"], "work/ok.txt"),
            _same(_json(_read(root, "work/minutes.json")), totals, "work/minutes.json"),
            _same([re.sub(r"\s+", " ", line.strip()) for line in _lines(_read(root, "RESULT.md")) if line.strip()],
                  [f"{best}: {totals[best]}"], "RESULT.md"))

    def solve(self, sandbox):
        for step in ("1", "2", "3"):
            _call(sandbox, "read_file", path=f"steps/{step}.md")
        kept = [line for line in _call(sandbox, "read_file", path="data/events.txt").splitlines() if line.startswith("OK ")]
        _call(sandbox, "write_file", path="work/ok.txt", content="\n".join(kept) + "\n")
        totals = {}
        for line in kept:
            _, team, minutes = line.split()
            totals[team] = totals.get(team, 0) + int(minutes)
        _call(sandbox, "write_file", path="work/minutes.json", content=json.dumps(totals, indent=2) + "\n")
        best = max(totals, key=totals.get)
        _call(sandbox, "write_file", path="RESULT.md", content=f"{best}: {totals[best]}\n")
        return "The three steps are done."


class MigrateSettings(Task):
    id, category = "migrate-settings", "planning"
    prompt = "Migrate legacy/settings.ini to the new format by following MIGRATION.md."
    INI = ("[app]\nname = harbour-log\ndebug = no\nport = 8080\n\n[storage]\npath = /var/lib/harbour\nmax_size_mb = 512\n"
           "compress = yes\n\n[mail]\nsmtp_host = mail.example.test\nsmtp_port = 25\n")
    RULES = ("# Migrating settings.ini to config.json\n\nWrite the new file to config/config.json as one JSON object, by these rules:\n\n"
             "1. Each section of the INI file becomes a key whose value is an object with that section's settings.\n"
             "2. The values `yes` and `no` become the JSON booleans true and false.\n"
             "3. Values that are whole numbers become JSON numbers; every other value stays a string.\n"
             "4. The `mail` section is no longer used: leave it out.\n"
             "5. In the `storage` section the setting `max_size_mb` is renamed to `quota_mb`.\n")

    def files(self):
        return {"legacy/settings.ini": self.INI, "MIGRATION.md": self.RULES}

    def check(self, root, final_text, transcript):
        want = {"app": {"name": "harbour-log", "debug": False, "port": 8080},
                "storage": {"path": "/var/lib/harbour", "quota_mb": 512, "compress": True}}
        got = _json(_read(root, "config/config.json"))
        if got is not None and json.dumps(got, sort_keys=True) != json.dumps(want, sort_keys=True):   # 1 is not true
            return False, f"config/config.json is {json.dumps(got)[:200]}"
        return _same(got, want, "config/config.json")

    def solve(self, sandbox):
        _call(sandbox, "read_file", path="MIGRATION.md")
        _call(sandbox, "read_file", path="legacy/settings.ini")
        config = {"app": {"name": "harbour-log", "debug": False, "port": 8080},
                  "storage": {"path": "/var/lib/harbour", "quota_mb": 512, "compress": True}}
        _call(sandbox, "write_file", path="config/config.json", content=json.dumps(config, indent=2) + "\n")
        return "config/config.json is written."


class ReleaseStepsZh(Task):
    id, category, lang = "release-steps-zh", "planning", "zh"
    prompt = "请按照 release.md 中的步骤完成 3.2.0 版本的发布准备。"
    RELEASE = ("# 3.2.0 版本发布清单\n\n请按顺序完成以下步骤：\n\n1. 把 version.txt 里的版本号改成 3.2.0。\n"
               "2. 在 CHANGELOG.md 中，在第一行标题的下面新增一行 `## 3.2.0 修复登录超时问题`，原有内容全部保留。\n"
               "3. 把 config.json 里的 \"debug\" 改为 false，其他字段不变。\n"
               "4. 新建文件 release/notes.txt，内容只有一行：`3.2.0 已于 2025-07-01 发布`。\n")
    CONFIG = {"name": "潮汐助手", "debug": True, "language": "zh-CN"}

    def files(self):
        return {"release.md": self.RELEASE, "version.txt": "3.1.4\n",
                "CHANGELOG.md": "# 更新日志\n\n## 3.1.4 优化启动速度\n\n## 3.1.3 修复导出错误\n",
                "config.json": json.dumps(self.CONFIG, ensure_ascii=False, indent=2) + "\n"}

    def check(self, root, final_text, transcript):
        log = [line.strip() for line in _lines(_read(root, "CHANGELOG.md")) if line.strip()]
        order = [log.index(x) if x in log else -1 for x in ("# 更新日志", "## 3.2.0 修复登录超时问题", "## 3.1.4 优化启动速度", "## 3.1.3 修复导出错误")]
        return _first(
            ((_read(root, "version.txt") or "").strip() == "3.2.0", "version.txt is not 3.2.0"),
            (order == [0, 1, 2, 3] and len(log) == 4, f"CHANGELOG.md lines are {log[:6]}"),
            _same(_json(_read(root, "config.json")), dict(self.CONFIG, debug=False), "config.json"),
            (json.dumps((_json(_read(root, "config.json")) or {}).get("debug")) == "false", "config.json debug is not the boolean false"),
            _same([line.strip() for line in _lines(_read(root, "release/notes.txt"))], ["3.2.0 已于 2025-07-01 发布"], "release/notes.txt"))

    def solve(self, sandbox):
        _call(sandbox, "read_file", path="release.md")
        _call(sandbox, "write_file", path="version.txt", content="3.2.0\n")
        _call(sandbox, "edit_file", path="CHANGELOG.md", old_string="# 更新日志\n", new_string="# 更新日志\n\n## 3.2.0 修复登录超时问题\n")
        _call(sandbox, "edit_file", path="config.json", old_string='"debug": true', new_string='"debug": false')
        _call(sandbox, "write_file", path="release/notes.txt", content="3.2.0 已于 2025-07-01 发布\n")
        return "发布准备已完成。"


# == long_output ======================================================================================================
def _log(seed: str, lines: int = 1500) -> list:
    """Service log records: (time, level, component, request id, path, status, duration_ms)."""
    rng = _rng("log", seed)
    records, seconds, seen = [], 8 * 3600, set()
    while len(records) < lines:
        seconds += rng.randint(1, 30)
        request = f"req-{rng.getrandbits(24):06x}"
        if request in seen:
            continue
        seen.add(request)
        level = rng.choices(["INFO", "WARN", "ERROR"], weights=[80, 12, 8])[0]
        path = rng.choices(["/login", "/search", "/checkout", "/invoice", "/profile", "/health"], weights=[20, 30, 6, 14, 15, 15])[0]
        status = 200 if level == "INFO" else rng.choice([429, 404] if level == "WARN" else [500, 502, 503])
        records.append((f"2025-03-14T{seconds // 3600 % 24:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}Z", level,
                        rng.choice(["auth", "billing", "search", "cache", "gateway"]), request, path, status, rng.randint(5, 2400)))
    return records


def _log_text(records) -> str:
    return "".join(f"{t} {level:<5} [{component}] {request} path={path} status={status} duration_ms={ms}\n"
                   for t, level, component, request, path, status, ms in records)


class LogErrorCount(Task):
    id, category = "log-error-count", "long_output"
    prompt = ("How many lines of logs/service.log have the level ERROR and the component billing (the component is "
              "written in square brackets, as in [billing])?")

    def files(self):
        return {"logs/service.log": _log_text(_log(self.id))}

    def expected(self) -> int:
        return sum(1 for _, level, component, *_ in _log(self.id) if level == "ERROR" and component == "billing")

    def check(self, root, final_text, transcript):
        return number_ok(final_text, self.expected())

    def solve(self, sandbox):
        found = _call(sandbox, "search_files", pattern=r"ERROR\s+\[billing\]", path="logs/service.log")
        count = re.search(r"\[(\d+) matching lines?\]", found).group(1)
        return f"ANSWER: {count}"


class LogSlowestCheckout(Task):
    id, category = "log-slowest-checkout", "long_output"
    prompt = ("Among the requests to the path /checkout in logs/requests.log, which request id (the word that starts "
              "with req-) has the largest duration_ms?")

    def records(self):
        records = _log(self.id)
        checkout = [i for i, r in enumerate(records) if r[4] == "/checkout"]
        assert len(checkout) > agent_tools.SEARCH_MAX_MATCHES, "the search result must be too long to show whole"
        top = max(checkout, key=lambda i: records[i][6])
        records[top] = records[top][:6] + (max(records[i][6] for i in checkout) + 37,)   # a unique maximum
        return records

    def files(self):
        return {"logs/requests.log": _log_text(self.records())}

    def expected(self) -> str:
        return max((r for r in self.records() if r[4] == "/checkout"), key=lambda r: r[6])[3]

    def check(self, root, final_text, transcript):
        segment, _ = answer_segment(final_text, r"req-[0-9a-f]{6}")
        named = set(re.findall(r"req-[0-9a-f]{6}", segment))
        return named == {self.expected()}, f"answer names {sorted(named)[:4]}, want {self.expected()}"

    def solve(self, sandbox):
        capped = _call(sandbox, "search_files", pattern="path=/checkout", path="logs/requests.log")
        assert "matching lines shown" in capped
        out = _call(sandbox, "run_python", code="import re\nbest = None\nfor line in open('logs/requests.log'):\n"
                    "    if 'path=/checkout ' in line:\n        ms = int(re.search(r'duration_ms=(\\d+)', line).group(1))\n"
                    "        if best is None or ms > best[0]:\n            best = (ms, line.split()[3])\nprint(best[1])\n")
        return f"ANSWER: {out.strip()}"


class HandbookCrossReference(Task):
    id, category = "handbook-cross-reference", "long_output"
    prompt = "According to docs/handbook.md, what is the phone extension of the team that owns the `fathom` service?"
    TEAMS = ["Amber", "Birch", "Cobalt", "Dune", "Flint", "Garnet"]
    SERVICES = ["atlas", "beacon", "cinder", "fathom", "gantry", "harrow", "quill", "tundra"]
    SECTIONS = ["Purpose of this handbook", "Working hours", "Buildings and rooms", "Services and their owners",
                "Requesting access", "Change windows", "Incident reviews", "Travel", "Equipment", "Training",
                "Team contacts", "Revision history"]

    def facts(self):
        rng = _rng(self.id)
        owners = {service: rng.choice(self.TEAMS) for service in self.SERVICES}
        extensions = dict(zip(self.TEAMS, rng.sample(range(4100, 4900), len(self.TEAMS))))
        return owners, extensions

    def files(self):
        owners, extensions = self.facts()
        filler = corpus.paragraphs("agent-handbook", "en")
        parts = ["# Operations handbook", ""]
        for number, title in enumerate(self.SECTIONS, start=1):
            parts += [f"## {number}. {title}", ""]
            for _ in range(3):
                paragraph = next(filler)
                while paragraph.startswith("Chapter "):
                    paragraph = next(filler)
                parts += textwrap.wrap(paragraph, 100) + [""]
            if title == "Services and their owners":
                parts += [f"- `{service}`: owned by team {team}." for service, team in sorted(owners.items())] + [""]
            if title == "Team contacts":
                parts += [f"- Team {team}: extension {extension}." for team, extension in sorted(extensions.items())] + [""]
        return {"docs/handbook.md": "\n".join(parts) + "\n"}

    def expected(self) -> int:
        owners, extensions = self.facts()
        return extensions[owners["fathom"]]

    def check(self, root, final_text, transcript):
        _, extensions = self.facts()
        return choice_ok(final_text, str(self.expected()), [str(e) for e in extensions.values()])

    def solve(self, sandbox):
        first = _call(sandbox, "read_file", path="docs/handbook.md")
        assert "call read_file with offset=" in first
        team = re.search(r"`fathom`: owned by team (\w+)", _call(sandbox, "search_files", pattern="fathom", path="docs")).group(1)
        extension = re.search(r"extension (\d+)", _call(sandbox, "search_files", pattern=f"Team {team}:", path="docs")).group(1)
        return f"The fathom service belongs to team {team}.\nANSWER: {extension}"


ALL = [EditIniPort(), EditAddFunction(), EditJsonFields(), EditMarkdownTable(), EditTodoZh(),
       CsvRegionRevenue(), JsonTopCustomer(), CsvCleanRows(), JsonDepartmentSummary(), InvoiceTotal(), CsvJoinAverage(),
       ZhCitySales(),
       FixAttributeTypo(), FixFailingTest(), FixConfigKey(), RenameFunction(), FixZhPrices(),
       RecoverWrongPath(), RecoverAmbiguousEdit(), RecoverBadRows(),
       ParallelStatusSum(), ParallelWriteEnvs(),
       BuildNotesIndex(), ApplyChangeRequests(), BudgetTotals(), RunPipelineSteps(), MigrateSettings(), ReleaseStepsZh(),
       LogErrorCount(), LogSlowestCheckout(), HandbookCrossReference()]


def ordered() -> list:
    """Every task in the fixed order of the suite: one task per category in turn (CATEGORIES order), so the first N
    tasks always cover as many categories as N allows."""
    queues = {c: [t for t in ALL if t.category == c] for c in CATEGORIES}
    out = []
    while any(queues.values()):
        for category in CATEGORIES:
            if queues[category]:
                out.append(queues[category].pop(0))
    return out


def select(count: int = 0) -> list:
    """The first `count` tasks of the fixed order (0 = all of them)."""
    tasks = ordered()
    return tasks if count <= 0 else tasks[:count]
