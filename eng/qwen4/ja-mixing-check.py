#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
"""Mixed-in Chinese and English in Japanese answers (the PC Watch article's check on long Japanese outputs).

Reads thinking-length-probe.py result files (--out JSON with whole answers) and, for every answer to a Japanese question,
counts characters that only Simplified Chinese writes (a fixed list of common simplified forms Japanese does not use) and
Latin-alphabet words (ASCII letters, 2+ long, outside code spans and URLs). An answer "mixes" when it has any. Stdlib only.

  python3 eng/qwen4/ja-mixing-check.py runs18/ts-nohost/think.json runs18/llama/think.json ...
"""
import json
import re
import sys

# Common Simplified Chinese forms that Japanese writes differently (or not at all), checked against Japanese shinjitai
# (forms Japanese shares, such as 当 学 声 写 宝 旧 随 干 恋, are left out): a mixed-in Chinese word almost always carries one.
SIMPLIFIED = set("们这么说时门东过还对现发经动为长样关应开问题见书车马鸟鱼头义无讲认识让记议语请论觉买卖电话师帅边达远运进连选适钱银铁错难离阳阴际陆队险陈层岁岛帮带归录总态怀惊乐兴举历压厅县报场块坏处备复够奋奖妈宁实审宫导岗币帐广庆库废异弃张弹强彻")
LATIN_WORD = re.compile(r"(?<![A-Za-z])[A-Za-z]{2,}(?![A-Za-z])")
CODE = re.compile(r"`[^`]*`|```.*?```|https?://\S+", re.S)
KANA = re.compile(r"[぀-ヿ]")


def check(text):
    plain = CODE.sub(" ", text or "")
    simplified = [c for c in plain if c in SIMPLIFIED]
    latin = LATIN_WORD.findall(plain)
    return dict(chars=len(plain), kana=len(KANA.findall(plain)), simplified=len(simplified),
                simplified_sample="".join(simplified[:20]), latin=len(latin), latin_sample=latin[:10])


def main():
    for path in sys.argv[1:]:
        data = json.load(open(path, encoding="utf-8"))
        rows = [r for r in data.get("results", []) if r.get("question") == "japanese" and "content" in r]
        mixed = 0
        print(f"== {path} ({data.get('label')}): {len(rows)} Japanese answers")
        for r in rows:
            c = check(r["content"])
            m = c["simplified"] > 0 or c["latin"] > 0
            mixed += m
            print(f"  run {r.get('run')}: {c['chars']} chars, kana {c['kana']}, simplified-only {c['simplified']} "
                  f"{c['simplified_sample']!r}, latin words {c['latin']} {c['latin_sample']} -> {'MIXED' if m else 'clean'}")
        print(f"  mixed {mixed} of {len(rows)}")


if __name__ == "__main__":
    sys.exit(main())
