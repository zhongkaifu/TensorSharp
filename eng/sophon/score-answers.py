#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Score the replies that spoken-questions.py kept, by rules: no judge model.

    score-answers.py puzzles REPLIES.jsonl... [--field text|asr] [--show]
        Big Bench Audio (valid or invalid, back at the start or not, who tells the truth, how many): a reply is right if the last
        answer that it states is the official one. What no rule reads is counted as unclear and printed.
    score-answers.py functions REPLIES.jsonl... [--questions function-questions.json] [--show]
        whether each question had the right functions called with the right arguments, and no others, and whether the reply tells what
        the function returned; with the medians of the times

--show prints what was wrong: read it, the rules are only rules.
"""
import argparse
import collections
import json
import os
import re
import statistics

WORDS = {word: i for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
    "nineteen twenty twenty-one twenty-two".split())}
WORDS["none"] = 0
NUMBER = re.compile(r"\b(?:" + "|".join(sorted(WORDS, key=len, reverse=True)) + r"|\d+)\b")


def numbers(text):
    return [WORDS[m[0]] if m[0] in WORDS else int(m[0]) for m in NUMBER.finditer(text)]


def last(found):
    """The answer that stands last, of (position, answer)."""
    return max(found, default=(0, None))[1]


def validity(text):
    found = []
    for m in re.finditer(r"\b(?:(not|isn't|is not|n't|never|neither)\b[^.;,]{0,30}?\b)?(invalid|valid)\b(?! or\b)", text):
        # "whether it is valid or invalid" states nothing.
        if not re.search(r"\b(valid or|whether|if)\b[^.;?!]{0,40}$", text[:m.start(2)][-45:]):
            found.append((m.start(2), "invalid" if (m[2] == "invalid") != bool(m[1]) else "valid"))
    for m in re.finditer(r"(?:does not|doesn't|do not|don't|cannot|can't|not) (?:logically |necessarily |actually )*(?:follow|be concluded|conclude|guarantee)", text):
        found.append((m.start(), "invalid"))
    stated = [f for f in found if re.search(r"(answer|argument|conclusion|deductively|it) (?:is|'s|isn't|was)\b[^.]{0,30}$", text[:f[0]])]
    return last(stated or found)


def yes_or_no(text, no, yes):
    stated = [(m.start(), m[1]) for m in re.finditer(r"\banswer(?: is|:| would be|'s)?\s*[:,\"']*\s*(yes|no)\b", text)]
    if stated:
        return last(stated)
    found = [(m.start(), m[1]) for m in re.finditer(r"(?:^|[.!?:;,] |\bso |\bis )(yes|no)\b(?! (?:one|need|way|matter|longer|problem|net))", text)]
    return last(found + [(m.start(), "no") for m in re.finditer(no, text)] + [(m.start(), "yes") for m in re.finditer(yes, text)])


def way_back(text):
    return yes_or_no(
        text,
        r"\b(?:do not|don't|would not|wouldn't|won't|did not|didn't|not) (?:actually )?(?:return|end up|get|come|be|finish|arrive|land)(?: back)?[^.]{0,25}(?:start|where you)",
        r"\byou(?:'d| would| do| will|'ll)? (?:indeed |do )?(?:return|end up|get|come|are|be|finish|arrive|land)(?: right)?(?: back)?[^.]{0,15}(?:at|to) "
        r"(?:the |your )?(?:exact |same )?(?:start|where you)")


def truth(text):
    return yes_or_no(
        text,
        r"\b(?:is lying|lies|does not tell the truth|doesn't tell the truth|is not telling the truth|isn't telling the truth)\b",
        r"(?<!not )\b(?:tells the truth|is telling the truth|is truthful)\b")


def count(text):
    answers = list(re.finditer(r"\banswer\b", text))
    if answers and (stated := numbers(text[answers[-1].end():answers[-1].end() + 60])):
        return str(stated[0])
    # The last sentence with a number: its last number.
    for sentence in reversed(re.split(r"(?<=[.!?])\s+", text)):
        if stated := numbers(sentence):
            return str(stated[-1])
    return None


READ = {"formal_fallacies": validity, "navigate": way_back, "web_of_lies": truth, "object_counting": count}


def puzzles(path, rows, options):
    rows = list({row["id"]: row for row in rows}.values())  # the last answer to a question
    asked, right, notes = collections.Counter(), collections.Counter(), []
    unclear = 0
    for row in rows:
        if "error" in row:
            notes.append(f"  FAILED {row['id']}: {row['error']}")
            continue
        reply = row.get(options.field) or ""
        read = READ[row["category"]](re.sub(r"\s+", " ", reply.lower().replace("’", "'").replace("**", "")))
        asked[row["category"]] += 1
        if read is not None and read == str(row["reference"]).lower():
            right[row["category"]] += 1
            continue
        unclear += read is None
        if read is None or options.show:
            notes.append(f"  {'WRONG' if read else 'UNCLEAR'} {row['id']}: wanted {row['reference']}, read {read}: ...{reply[-330:]!r}")
    total = sum(right.values())
    print(f"{path}: {total} of {len(rows)} right = {100 * total / max(1, len(rows)):.1f} %, {unclear} unclear;",
          ", ".join(f"{category} {right[category]}/{asked[category]}" for category in sorted(asked)))
    print("\n".join(notes), end="\n" if notes else "")


def fits(call, wanted):
    try:
        given = json.loads(call["arguments"])
    except ValueError:
        return False

    def is_it(value, pattern):
        value = str(value).replace(",", "")
        return re.search(rf"(?i)^({pattern})(\.0)?$" if pattern.isdigit() else f"(?i){pattern}", value) is not None
    return call["name"] == wanted["name"] and all(name in given and is_it(given[name], pattern) for name, pattern in wanted["arguments"].items())


def functions(path, rows, options):
    with open(options.questions, encoding="utf-8") as f:
        questions = {question["id"]: question for question in json.load(f)["questions"]}
    needs, others, notes = [], [], []
    for row in rows:
        question, calls = questions[row["id"]], row.get("calls") or []
        called = all(any(fits(call, wanted) for call in calls) for wanted in question["calls"])
        more = len(calls) - len(question["calls"])
        answered = bool(row["text"]) if question["answer"] is None else re.search(f"(?i){question['answer']}", row["text"]) is not None
        (needs if question["calls"] else others).append((row, called, more > 0, answered))
        if not called or more > 0 or not answered:
            what = [said for said, holds in (("WRONG CALL", not called), (f"{more} MORE", more > 0), ("NO ANSWER", not answered)) if holds]
            notes.append(f"  {row['id']}: {', '.join(what)} {[(call['name'], call['arguments']) for call in calls]} -> {row['text'][:220]!r}")

    def median(values):
        values = [value for value in values if value]
        return f"{statistics.median(values):.2f}" if values else "-"

    def share(group, i):
        return f"{sum(judged[i] for judged in group)}/{len(group)}"
    print(f"{path}: called right {share(needs, 1)}, needless calls in {share(needs, 2)} and {share(others, 2)}, answered from the result {share(needs, 3)}, "
          f"without one {share(others, 3)}; median seconds after the question: call {median(row['calls'][0]['at'] for row, *_ in needs if row.get('calls'))}, "
          f"first sound with a call {median(row.get('first') for row, *_ in needs)}, answer {median(row.get('answer') for row, *_ in needs)}, "
          f"first sound without {median(row.get('first') for row, *_ in others)}")
    if options.show:
        print("\n".join(notes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kinds = parser.add_subparsers(dest="kind", required=True)
    for kind in (puzzles, functions):
        command = kinds.add_parser(kind.__name__)
        command.add_argument("replies", nargs="+")
        command.add_argument("--show", action="store_true")
        command.set_defaults(score=kind)
    kinds.choices["puzzles"].add_argument("--field", default="text")
    kinds.choices["functions"].add_argument("--questions", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "function-questions.json"))
    options = parser.parse_args()
    for path in options.replies:
        with open(path, encoding="utf-8") as f:
            options.score(path, [json.loads(line) for line in f], options)


if __name__ == "__main__":
    main()
