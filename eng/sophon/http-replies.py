#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""Spoken replies to spoken questions over HTTP, from TensorSharp.Server or from the project's own server.

    http-replies.py URL OUT_DIR WAV... [--reference] [--against GREEDY.json] [--sample] [--reps N] [--think]

Each clip (16 kHz mono; a name that begins with en_ is English, any other Chinese) is a user's turn under the project's system
prompt, answered in text and speech: greedily, or with --sample as the project samples (0.7, top-p 0.9). OUT_DIR gets the
speech (NAME.MODE.REP.wav), MODE.json (texts, prompt tokens, times) and manifest.tsv, which eng/lfm3/speech-whisper.py scores.

    --reference   URL is the project's server (flash/start.sh), whose requests and events differ from OpenAI's
    --against     compare the texts and the prompts' token counts with those of an earlier greedy.json
    --think       leave out the empty think block, as the project's chat endpoint renders the prompt

SOPHON_SOURCE is a checkout of https://github.com/adventists-ai/sophon-realtime (for the system prompts).
"""
import argparse
import base64
import io
import json
import os
import re
import statistics
import time
import urllib.request
import wave

RATE = 24000
STYLE = re.compile(r"\[[a-z_]+\]|</?[a-z]+>")  # the tags the voice acts on


def pcm_of(piece):
    """The samples of a WAV piece (the project's server sends one for every part of the speech)."""
    with wave.open(io.BytesIO(piece)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, RATE)
        return w.readframes(w.getnframes())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("out")
    parser.add_argument("wavs", nargs="+")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--against")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--think", action="store_true")
    a = parser.parse_args()
    mode = "sample" if a.sample else "greedy"
    os.makedirs(a.out, exist_ok=True)
    with open(os.environ["SOPHON_SOURCE"] + "/flash/config/system_prompt.json", encoding="utf-8") as f:
        prompts = json.load(f)
    expected = {}
    if a.against:
        with open(a.against, encoding="utf-8") as f:
            for row in json.load(f):
                expected.setdefault(row["name"], row)
    with urllib.request.urlopen(a.url + "/v1/models") as r:
        model = json.load(r)["data"][0]["id"]

    def ask(path, language, seed):
        with open(path, "rb") as f:
            clip = {"type": "input_audio", "input_audio": {"data": base64.b64encode(f.read()).decode(), "format": "wav"}}
        body = {"model": model, "stream": True, "modalities": ["text", "audio"], "max_tokens": 300,
                "temperature": 0.7 if a.sample else 0.0, "top_p": 0.9 if a.sample else 1.0,
                "messages": [{"role": "system", "content": prompts[language]},
                             {"role": "user", "content": [{"type": "text", "text": "<|audio|>"}, clip] if a.reference else [clip]}]}
        if a.reference:
            body["language"] = language
        else:
            body.update(top_k=0, seed=seed, stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": a.think},
                        audio={"voice": "chelsie", "format": "pcm16", "language": language, "seed": seed})
        request = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        started, first_text, first_audio, text, pcm, usage = time.time(), None, None, "", b"", None
        with urllib.request.urlopen(request) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                event = json.loads(line[5:])
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if a.reference:
                        words, speech = delta.get("content") or "", b""
                        if event.get("modality") == "audio":
                            words, speech = "", pcm_of(base64.b64decode(words)) if words else b""
                    else:
                        audio = delta.get("audio") or {}
                        words, speech = audio.get("transcript") or "", base64.b64decode(audio.get("data") or "")
                    now = time.time() - started
                    if words:
                        text, first_text = text + words, first_text or now
                    if speech:
                        pcm, first_audio = pcm + speech, first_audio or now
        return dict(text=text, first_text_s=first_text, first_audio_s=first_audio, total_s=time.time() - started,
                    audio_s=len(pcm) / 2 / RATE, usage=usage), pcm

    rows, manifest, same = [], [], 0
    for path in a.wavs:
        name = os.path.splitext(os.path.basename(path))[0]
        language = "en" if name.startswith("en_") else "zh"
        for rep in range(a.reps):
            reply, pcm = ask(path, language, rep)
            wav = f"{name}.{mode}.{rep}.wav"
            with wave.open(f"{a.out}/{wav}", "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(pcm)
            rows.append(dict(name=name, rep=rep, lang=language, **reply))
            manifest.append(f"{name}.{rep}\t{language}\t{wav}\t" + " ".join(STYLE.sub("", reply["text"]).split()))
            tokens = lambda row: (row.get("usage") or {}).get("prompt_tokens")
            note = ""
            if a.against:
                other = expected.get(name, {})
                equal = reply["text"] == other.get("text")
                same += equal
                note = f" (there {tokens(other)})" + ("" if equal else f"\n      there: {other.get('text')}")
            ms = lambda seconds: f"{(seconds or 0) * 1000:.0f} ms"
            print(f"{name}.{rep}: text {ms(reply['first_text_s'])}, audio {ms(reply['first_audio_s'])}, all {reply['total_s']:.2f} s, "
                  f"speech {reply['audio_s']:.2f} s | {reply['text']} | prompt {tokens(reply)}{note}", flush=True)
    with open(f"{a.out}/{mode}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    with open(f"{a.out}/manifest.tsv", "w", encoding="utf-8") as f:
        f.write("\n".join(manifest) + "\n")
    median = lambda key: statistics.median(r[key] or 0 for r in rows) * 1000
    print((f"{same} of {len(rows)} texts as there; " if a.against else "") +
          f"median first text {median('first_text_s'):.0f} ms, first audio {median('first_audio_s'):.0f} ms")


if __name__ == "__main__":
    main()
