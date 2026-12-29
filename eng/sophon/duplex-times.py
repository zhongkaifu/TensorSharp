#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""How fast and how evenly a server spoke in the conversations duplex-client.py wrote down.

    duplex-times.py RUN.json...

For each reply: how long after the user's clip its first audio came (or that it began in a pause of the clip: the user goes on
and cuts it off), how much it says, and whether a player that starts at once would have run dry: the least it had left when a
piece came, and how long it was silent in all. Stdlib only.
"""
import json
import sys

RATE = 24000


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            run = json.load(f)
        marks = [mark for mark in run["marks"] if mark["what"].startswith("speech")]
        replies = {}
        for row in run["log"]:
            if "samples" not in row:
                continue
            reply = replies.setdefault(row["reply"], dict(first=row["t"], until=row["t"], said=0, least=None, dry=0.0))
            left = reply["until"] - row["t"]
            if reply["said"]:
                reply["least"] = left if reply["least"] is None else min(reply["least"], left)
                reply["dry"] += max(0.0, -left)
            reply["until"] = max(reply["until"], row["t"]) + row["samples"] / RATE
            reply["said"] += row["samples"]
        print(path)
        for reply in replies.values():
            before = [mark for mark in marks if mark["t"] <= reply["first"]][-1]
            waited = f"{reply['first'] - before['t']:5.2f} s after the user" if before["what"] == "speech end" else "in the user's pause "
            least = "in one piece" if reply["least"] is None else f"at least {reply['least']:5.2f} s in hand, silent {reply['dry']:4.2f} s"
            print(f"  {waited}, {reply['said'] / RATE:5.2f} s of speech, {least}")


if __name__ == "__main__":
    main()
