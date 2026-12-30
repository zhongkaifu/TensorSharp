#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""A person in a live conversation: streams clips to a realtime server as a microphone would, 20 ms at a time, and writes down
when each event came. It speaks OpenAI's protocol, and that of Sophon-Realtime's own server.

    duplex-client.py URL OUT.json CLIP_DIR CLIP[@SECONDS]... [--reference] [--language L] [--voice V] [--model M]
                     [--instructions TEXT] [--tools FILE] [--session JSON] [--patience SECONDS]

A CLIP (CLIP_DIR/CLIP.wav, 16 kHz mono) begins one second after the reply before it has been heard; CLIP@SECONDS begins that
long after the reply's first audio, so it cuts the reply off. Between them the microphone hears a quiet room.

    duplex-client.py ws://127.0.0.1:5000/v1/realtime out/talk.json cases16 zh_chat1 zh_know zh_joke zh_weather
    duplex-client.py ws://127.0.0.1:5000/v1/realtime out/cut.json cases16 zh_joke zh_know@1.5 zh_chat3

    --reference   URL is the server of the project (flash/start.sh), with events and session fields of its own
    --tools       functions the model may call: function-questions.json, or a JSON list of declarations, each with the "result" that a call of
                  it gets
    --session     fields to add to the session (OpenAI's protocol)
    --patience    the next CLIP begins this long (25 s) after the last one even where the reply has not ended. Sophon-Realtime v2
                  thinks while it speaks: give a slow device 90

OUT.json holds the clips' times ("marks"), the replies with their texts and every event with its time; OUT.N.wav is what the N-th
reply said.
duplex-times.py reads the first. Needs numpy and websockets.
"""
import argparse
import asyncio
import base64
import collections
import json
import os
import time
import wave

import numpy as np
import websockets

HEARD, SPOKEN = 16000, 24000  # the clips' rate and the replies'
STEP = HEARD // 50


def read_clip(path):
    """The speech in a clip, with 50 ms around it."""
    with wave.open(path) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, HEARD), f"{path} is not 16 kHz mono PCM16"
        samples = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    loud = np.nonzero(np.abs(samples) > 0.02)[0]
    return samples[max(0, loud[0] - 800):loud[-1] + 800]


def write_speech(path, pcm):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SPOKEN)
        w.writeframes(pcm.astype("<i2").tobytes())


def declared(tools):
    return [{k: v for k, v in tool.items() if k != "result"} for tool in tools]


def answer_to(tools, call):
    """What a call returns: the function's "result" with the arguments that it names filled in."""
    try:
        given = json.loads(call["arguments"])
    except ValueError:
        return "error: the arguments are not JSON"
    text = next((tool["result"] for tool in tools if tool["name"] == call["name"]), "error: no such function")
    for name, value in given.items():
        text = text.replace("{" + name + "}", str(value))
    return text


def session_of(a):
    if a.reference:
        session = {"modalities": ["audio", "text"], "input_audio_format": "pcm_f32le", "output_audio_format": "pcm16",
                   "turn_detection": {"type": "server_vad"}, "extra_body": {"auto_response": True, "language": a.language or "zh"}}
        if a.functions:
            session["tools"] = declared(a.functions)
        return {**session, "voice": a.voice} if a.voice else session
    pcm = {"type": "audio/pcm", "rate": SPOKEN}
    session = {"type": "realtime", "output_modalities": ["audio"], "audio": {"input": {"format": pcm}, "output": {"format": pcm}}}
    if a.voice:
        session["audio"]["output"]["voice"] = a.voice
    if a.language:
        session["audio"]["output"]["language"] = a.language
    if a.instructions:
        session["instructions"] = a.instructions
    if a.functions:
        session["tools"] = declared(a.functions)
    return {**session, **json.loads(a.session)}


def append(a, samples):
    if a.reference:
        return {"type": "input_audio_buffer.append", "audio": base64.b64encode(samples.astype("<f4").tobytes()).decode(),
                "format": "pcm_f32le", "sample_rate_hz": HEARD}
    faster = np.interp(np.arange(len(samples) * 3 // 2) / 1.5, np.arange(len(samples)), samples)
    return {"type": "input_audio_buffer.append", "audio": base64.b64encode((np.clip(faster, -1, 1) * 32767).astype("<i2").tobytes()).decode()}


async def talk(a):
    script = []
    for item in a.clips:
        name, _, after = item.partition("@")
        script.append((name, float(after) if after else None))
    began = time.monotonic()
    now = lambda: time.monotonic() - began
    log, marks, replies, texts, calls = [], [], {}, {}, []
    done, first_audio, heard_until, speaking = 0, None, 0.0, None
    async with websockets.connect(a.url + (f"?model={a.model}" if a.model else ""), max_size=None,
                                  additional_headers={"Authorization": "Bearer none"}) as socket:
        await socket.send(json.dumps({"type": "session.update", "session": session_of(a)}))

        async def listen():
            nonlocal done, first_audio, heard_until, speaking
            async for message in socket:
                event, at = json.loads(message), now()
                kind = event.get("type", "")
                row = dict(t=round(at, 3), type=kind)
                sound = event.get("delta") if "audio" in kind and kind.endswith("delta") and "transcript" not in kind else event.get("audio")
                if isinstance(sound, str) and len(sound) > 200:
                    pcm = np.frombuffer(base64.b64decode(sound), "<i2")
                    reply = event.get("response_id") or (event.get("response") or {}).get("id") or "reply"
                    row.update(reply=reply, samples=len(pcm))
                    replies.setdefault(reply, dict(first=at, pcm=[]))["pcm"].append(pcm)
                    if speaking != reply:
                        speaking, first_audio, heard_until = reply, at, at
                    heard_until = max(heard_until, at) + len(pcm) / SPOKEN
                else:
                    row["e"] = {k: v for k, v in event.items() if k not in ("type", "event_id")} if len(message) < 6000 else str(event)[:600]
                if kind in ("response.output_audio_transcript.delta", "response.output_text.delta"):
                    reply = event.get("response_id", "reply")
                    texts[reply] = texts.get(reply, "") + (event.get("delta") or "")
                if kind == "response.output_item.done" and event["item"].get("type") == "function_call":
                    calls.append(event["item"])
                if kind == "response.done":
                    if (event.get("response") or {}).get("status") == "cancelled":
                        calls.clear()  # it is over, but the user has not been answered
                    elif calls:
                        for call in calls:
                            answer = dict(type="function_call_output", call_id=call["call_id"], output=answer_to(a.functions, call))
                            await socket.send(json.dumps(dict(type="conversation.item.create", item=answer)))
                        if not a.reference:
                            await socket.send(json.dumps(dict(type="response.create")))
                        calls.clear()
                    else:
                        done += 1
                        row["done"] = done
                log.append(row)

        listener = asyncio.ensure_future(listen())
        noise = np.random.default_rng(1)
        sent, at_clip, queue, begin, replied, silent_since = 0, 0, [], 1.0, 0, 0.0
        while True:
            t = now()
            if not queue and at_clip < len(script):
                if begin is None:
                    after = script[at_clip][1]
                    if after is None and done > replied and t > max(heard_until, silent_since) + 1.0:
                        begin = t
                    elif after is not None and first_audio is not None and first_audio > silent_since and t >= first_audio + after:
                        begin = t
                    elif t > silent_since + a.patience:
                        begin = t
                        marks.append(dict(t=round(t, 3), what=f"the reply has not ended after {a.patience:g} s"))
                if begin is not None and t >= begin:
                    name = script[at_clip][0]
                    clip = read_clip(f"{a.clip_dir}/{name}.wav")
                    queue = [np.pad(part, (0, STEP - len(part))) for part in (clip[i:i + STEP] for i in range(0, len(clip), STEP))]
                    marks.append(dict(t=round(t, 3), what="speech start", clip=name, seconds=round(len(clip) / HEARD, 2)))
                    at_clip, begin, replied = at_clip + 1, None, done
            piece = queue.pop(0) if queue else np.zeros(STEP, np.float32)
            if marks and marks[-1]["what"] == "speech start" and not queue:
                silent_since = now()
                marks.append(dict(t=round(silent_since, 3), what="speech end", clip=marks[-1]["clip"]))
            await socket.send(json.dumps(append(a, piece + noise.normal(0, 3e-4, STEP).astype(np.float32))))  # a quiet room
            sent += 1
            if at_clip == len(script) and not queue and (done > replied and now() > heard_until + 1.0 or now() > silent_since + a.patience):
                break
            await asyncio.sleep(max(0, began + sent * 0.02 - time.monotonic()))
        listener.cancel()
        if a.reference:
            await socket.send(json.dumps({"type": "session.close"}))

    base = os.path.splitext(a.out)[0]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    summary = {}
    for i, (reply, r) in enumerate(replies.items()):
        pcm = np.concatenate(r["pcm"])
        write_speech(f"{base}.{i}.wav", pcm)
        summary[reply] = dict(index=i, first=round(r["first"], 3), seconds=round(len(pcm) / SPOKEN, 2), text=texts.get(reply, "").strip())
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(marks=marks, replies=summary, log=log), f, ensure_ascii=False, indent=0)
    print(json.dumps(dict(marks=marks, replies=summary, kinds=collections.Counter(r["type"] for r in log)), ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("url", "out", "clip_dir"):
        parser.add_argument(name)
    parser.add_argument("clips", nargs="+", metavar="CLIP[@SECONDS]")
    parser.add_argument("--reference", action="store_true")
    for name in ("language", "voice", "model", "instructions"):
        parser.add_argument("--" + name, default="")
    parser.add_argument("--tools")
    parser.add_argument("--session", default="{}")
    parser.add_argument("--patience", type=float, default=25)
    a = parser.parse_args()
    a.functions = []
    if a.tools:
        with open(a.tools, encoding="utf-8") as f:
            a.functions = json.load(f)
        if isinstance(a.functions, dict):
            a.functions = a.functions["functions"]
    asyncio.run(talk(a))


if __name__ == "__main__":
    main()
