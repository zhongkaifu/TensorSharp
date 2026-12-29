#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""The silence a talker leaves in and after what it says. Sophon-Realtime's sometimes goes on for seconds without a word once
its text is read; SophonSpeaker ends such a reply.

    speech-silences.py URL OUT_DIR [--count N] [--parallel P]

Asks /v1/audio/speech for N short texts, each with a seed of its own, P at a time, keeps them as OUT_DIR/NNN.wav with a
manifest for eng/lfm3/speech-whisper.py (were all the words said?), and prints how long the silence at their ends is and the
longest pauses within them. Silence is anything under 0.003. Stdlib only.
"""
import argparse
import array
import concurrent.futures
import io
import json
import os
import time
import urllib.request
import wave

QUIET = 98  # of 32768
TEXTS = ["我听得见，你说吧。", "I'm doing great, thanks for asking! How about you?", "我听得见你，想聊就接着说呗。",
         "I can't hear you clearly. Please speak louder.", "好的，我这就帮你关掉客厅的灯。", "Sorry, I don't know that one.",
         "[cough]我听得见，你说吧。", "哈哈，你真会聊天。", "It will rain tomorrow, so take an umbrella.", "一年有四个季节，春天、夏天、秋天、冬天。"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("out")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--parallel", type=int, default=2)
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with urllib.request.urlopen(a.url + "/v1/models") as r:
        model = json.load(r)["data"][0]["id"]

    def say(i):
        body = {"model": model, "input": TEXTS[i % len(TEXTS)], "voice": "chelsie", "response_format": "wav", "seed": 1000 + i}
        request = urllib.request.Request(a.url + "/v1/audio/speech", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as r:
            wav = r.read()
        with open(f"{a.out}/{i:03d}.wav", "wb") as f:
            f.write(wav)
        with wave.open(io.BytesIO(wav)) as w:
            rate, samples = w.getframerate(), array.array("h", w.readframes(w.getnframes()))
        loud = [k for k, sample in enumerate(samples) if abs(sample) > QUIET]
        pause = max((after - before - 1 for before, after in zip(loud, loud[1:])), default=0)
        return dict(seconds=len(samples) / rate, tail=(len(samples) - 1 - (loud[-1] if loud else -1)) / rate, pause=pause / rate)

    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(a.parallel) as pool:
        replies = list(pool.map(say, range(a.count)))
    took = time.time() - started
    with open(f"{a.out}/manifest.tsv", "w", encoding="utf-8") as f:
        for i in range(a.count):
            text = TEXTS[i % len(TEXTS)]
            f.write(f"{i:03d}\t{'en' if text.isascii() else 'zh'}\t{i:03d}.wav\t{text.removeprefix('[cough]')}\n")
    tails, pauses = sorted(r["tail"] for r in replies), sorted((r["pause"] for r in replies), reverse=True)
    print(f"{a.count} replies, {sum(r['seconds'] for r in replies):.0f} s of speech in {took:.0f} s\n"
          f"silence at the end: median {tails[len(tails) // 2]:.2f} s, 95% under {tails[int(len(tails) * 0.95)]:.2f} s, most {[round(t, 1) for t in tails[-8:]]}\n"
          f"longest pauses within: {[round(p, 2) for p in pauses[:8]]}")


if __name__ == "__main__":
    main()
