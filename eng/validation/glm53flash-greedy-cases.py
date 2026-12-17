#!/usr/bin/env python3
"""Turns the greedy references a glm53flash-serving-bench.py run recorded (plain session, think:false, greedy) into the
`--cases` file of eng/TeacherForcedNll, so the same model can be teacher-forced on them: per continuation token its
log-probability, rank, top-K and top-2 margin (the near-tie rule of docs/design/glm53flash-unified.md section 6.1 needs the
reference's margin at the step where a candidate parts).

The prompt is GLM-5.3 Flash's rendered chat prompt for one user message as the server renders a think:false request
(ChatTemplate.RenderGlm5Next: the server logs effort=low for think:false, so the template writes "Reasoning Effort: Low";
it always opens <think>). The continuation is the streamed reasoning, then "</think>" and the answer: the model closes the
block itself (the server's log shows "</think>" as the reply's first token when the reasoning is empty). The server's
parser may trim whitespace at the seam, so the teacher-forced tokens can differ from the generated ones there:
TeacherForcedNll's prefix_ok and the share of rank-0 tokens say how closely the reconstruction follows what was generated.

Usage: glm53flash-greedy-cases.py RESULT.json CASES.json
"""
import json
import sys


def main():
    run = json.load(open(sys.argv[1]))
    cases = []
    for r in run["sessions"]["plain"]["greedy"]:
        prompt = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>" + r["prompt"] + "<|assistant|><think>"
        cont = r["thinking"] + "</think>" + r["content"]
        cases.append({"name": r["name"], "prompt": prompt, "continuation": cont})
    json.dump(cases, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
    print(f"{len(cases)} cases -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
