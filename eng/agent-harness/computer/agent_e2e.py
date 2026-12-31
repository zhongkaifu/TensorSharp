#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""
The catalog's computer server in the hands of a real model: a few tasks on a desktop of their own.

Starts the desktop of computer_e2e.py and, on it, a TensorSharp server with `--mcp computer`. The model gets each task in
one message, as a person would write it, and has the computer's tools only. A task is judged by what the programs did (a
file that was saved, a page that was sent) and by the reply. The task with a picture needs a model that sees (--mmproj).

  agent_e2e.py --server <TensorSharp.Server.Host.dll> --model <gguf> [--mmproj <gguf>] --backend <backend> --out <dir>
               [--chromium <chrome>] [--port 5932] [--max-context 32768] [--size 1280x800] [--only <regex>]

Needs mousepad, gnome-calculator, thunar and what the desktop needs (computer_e2e.py lists the packages); the tasks in a
browser are left out without --chromium. Results: <out>/result.json, with every call and its time, and <out>/server.log;
the exit code is 1 when a task failed.

Only the Python standard library is used.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys

from computer_e2e import CHROMIUM, PAGE, Desktop

# What a program paints is in its picture only. (Chromium gives a canvas the text that was drawn on it as its name: these are boxes, like a clock's.)
PAINTED = """<!doctype html><meta charset=utf-8><title>Painted</title><canvas id=c width=600 height=300></canvas><script>
const g = c.getContext("2d"), boxes = {a: [0, 0, 80, 14], b: [66, 0, 14, 80], c: [66, 66, 14, 80], d: [0, 132, 80, 14], f: [0, 0, 14, 80], g: [0, 66, 80, 14]};
["abc", "abcdg", "abcdfg", "bc"].forEach((digit, i) => { for (const box of digit) g.fillRect(70 + 120 * i + boxes[box][0], 70 + boxes[box][1], boxes[box][2], boxes[box][3]) })
</script>"""


def tasks(desktop, options):
    letter = desktop.file("letter.txt", "Dear Ada,\nthe cake is ready.\n")
    papers = os.path.dirname(desktop.file("papers/plan.txt", "a plan\n"))
    yield {"case": "calculator", "prompt": "Work out 48 × 17 − 9 with the calculator of this computer and tell me what it shows.",
           "tools": ["open_app"], "tools_any": ["click", "type", "press_key"], "expect": ["807"]}
    yield {"case": "letter", "prompt": f"Open {letter} in Mousepad, add the line “See you on Friday, 李雷” at its end, and save it.",
           "check_file": {"path": letter, "contains": "Dear Ada,\nthe cake is ready.\nSee you on Friday, 李雷"}}
    # Thunar describes the files in its list view, not its icons: the model has to find that out.
    yield {"case": "files", "prompt": f"With the file manager Thunar, rename the file plan.txt in {papers} to final.txt.",
           "check_exists": [os.path.join(papers, "final.txt")], "check_absent": [os.path.join(papers, "plan.txt")]}
    yield {"case": "windows", "prompt": "Which programs have a window open on this computer?", "tools": ["list_apps"], "expect": ["Mousepad", "Calculator"]}
    if options.chromium:
        desktop.install("Chromium", options.chromium, *CHROMIUM, "--user-data-dir=" + os.path.join(desktop.out, "chromium"))
        yield {"case": "form", "prompt": f"Open {desktop.file('form.html', PAGE)} in Chromium, fill in the order form for Ada Lovelace: size Large, "
               "without the newsletter. Send it and tell me what the page answers.", "tools": ["click"], "expect": ["Ada Lovelace (Large)"]}
        if options.mmproj:
            yield {"case": "picture", "prompt": f"Open {desktop.file('painted.html', PAINTED)} in Chromium. Which number is painted on the page?",
                   "tools": ["take_screenshot"], "expect": ["7391"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mmproj")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--chromium", help="a Chromium or Chrome program for the tasks in a browser")
    parser.add_argument("--port", type=int, default=5932)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--size", default="1280x800")
    parser.add_argument("--only", help="run the tasks whose name matches this expression")
    options = parser.parse_args()
    out = os.path.abspath(options.out)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    desktop = Desktop(out, options.size)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    cases, result = os.path.join(out, "cases.json"), os.path.join(out, "result.json")
    try:
        desktop.start()
        with open(cases, "w", encoding="utf-8") as file:
            json.dump(list(tasks(desktop, options)), file, indent=1, ensure_ascii=False)
        harness = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent_harness_e2e.py")
        subprocess.run([sys.executable, harness, "mcp", "--server", os.path.abspath(options.server), "--model", os.path.abspath(options.model),
                        *(["--mmproj", os.path.abspath(options.mmproj)] if options.mmproj else []), "--backend", options.backend,
                        "--port", str(options.port), "--max-context", str(options.max_context), "--max-tokens", "800",
                        "--mcp", "computer", "--mcp-cases", cases, *(["--case-filter", options.only] if options.only else []),
                        "--server-cwd", desktop.home, "--out", result, "--log", os.path.join(out, "server.log")], env=desktop.env, check=True)
    finally:
        desktop.stop()
    with open(result, encoding="utf-8") as file:
        done = json.load(file)["cases"]
    return 0 if done and all(case["ok"] for case in done) else 1


if __name__ == "__main__":
    sys.exit(main())
