#!/usr/bin/env python3
"""Measure how image requests and a decoding text request share a model's GPU lock.

python3 eng/gpu-lock-mixed-traffic.py --endpoint http://127.0.0.1:5199 \
    --output artifacts/gpu-lock/run-a --trials 3 --images 3

Against a running TensorSharp server with a vision-capable model. Each trial streams one
long text reply; once it is decoding, it sends --images image requests at the same time
(each with its own generated picture, so no embedding cache serves it) and streams their
replies. Reported per trial: the text reply's gaps between streamed chunks while the image
requests were being prepared and answered (the window from the first image request to the
last image's first chunk), the same gaps outside that window, and each image request's
time to its first streamed chunk. Times are client-side wall clock and include HTTP and
rendering; compare builds on the same machine, model and flags, back to back.

Standard library only. Writes summary.json under --output, which must be inside this
checkout's ignored artifacts/ or docs/validation/.
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import statistics
import struct
import threading
import time
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def output_directory(value: str) -> Path:
    path = Path(value).resolve()
    if not any(path.is_relative_to((ROOT / parent).resolve()) for parent in ("artifacts", "docs/validation")):
        raise SystemExit("--output must be inside this checkout's ignored artifacts/ or docs/validation/")
    path.mkdir(parents=True, exist_ok=True)
    return path


def png(width: int, height: int, seed: int) -> bytes:
    """A noisy RGB picture with a few blocks of colour, different for every seed."""
    rng = random.Random(seed)
    dim = bytes(value >> 2 for value in range(256))
    blocks = [(rng.randrange(width), rng.randrange(height), rng.randrange(40, width // 2),
               bytes((rng.randrange(256), rng.randrange(256), rng.randrange(256)))) for _ in range(6)]
    rows = bytearray()
    for y in range(height):
        row = bytearray(rng.randbytes(width * 3).translate(dim))
        for bx, by, size, colour in blocks:
            if by <= y < by + size:
                end = min(width, bx + size)
                if end > bx:
                    row[bx * 3:end * 3] = colour * (end - bx)
        rows.append(0)
        rows.extend(row)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")


def stream_chat(endpoint: str, model: str, content, max_tokens: int, record: dict) -> None:
    """POST a streamed chat completion and record the wall time of every chunk that carries text."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }).encode()
    request = urllib.request.Request(endpoint + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    record["sent"] = time.perf_counter()
    chunks = record.setdefault("chunks", [])
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        chunks.append(time.perf_counter())
    except Exception as error:  # recorded, reported, never hidden
        record["error"] = repr(error)
    record["ended"] = time.perf_counter()


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def gap_stats(gaps):
    if not gaps:
        return {"count": 0}
    return {
        "count": len(gaps),
        "p50_ms": round(statistics.median(gaps) * 1000, 2),
        "p95_ms": round(percentile(gaps, 0.95) * 1000, 2),
        "max_ms": round(max(gaps) * 1000, 2),
        "mean_ms": round(statistics.fmean(gaps) * 1000, 2),
    }


def run_trial(endpoint, model, trial, images, image_size, text_tokens, start_after):
    pictures = [base64.b64encode(png(image_size, image_size, seed=trial * 1000 + index)).decode()
                for index in range(images)]
    text = {}
    prompt = (f"(trial {trial}) Write a long, detailed story about a lighthouse keeper who restores an old "
              "clockwork boat. Describe every step, the tools, the weather and the people who help.")
    text_thread = threading.Thread(target=stream_chat, args=(endpoint, model, prompt, text_tokens, text))
    text_thread.start()
    deadline = time.perf_counter() + 300
    while len(text.get("chunks", [])) < start_after and text_thread.is_alive() and time.perf_counter() < deadline:
        time.sleep(0.005)
    image_records = [{} for _ in range(images)]
    threads = []
    for index, (record, picture) in enumerate(zip(image_records, pictures)):
        content = [
            {"type": "text", "text": f"(trial {trial}, image {index}) What colours are the blocks in this picture?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}},
        ]
        threads.append(threading.Thread(target=stream_chat, args=(endpoint, model, content, 16, record)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    text_thread.join()

    first_sent = min(record["sent"] for record in image_records)
    firsts = [record["chunks"][0] for record in image_records if record.get("chunks")]
    window_end = max(firsts) if firsts else max(record["ended"] for record in image_records)
    chunks = text.get("chunks", [])
    inside, outside = [], []
    for earlier, later in zip(chunks, chunks[1:]):
        (inside if later >= first_sent and earlier <= window_end else outside).append(later - earlier)
    return {
        "trial": trial,
        "text_chunks": len(chunks),
        "text_error": text.get("error"),
        "text_gaps_during_images": gap_stats(inside),
        "text_gaps_otherwise": gap_stats(outside),
        "image_window_ms": round((window_end - first_sent) * 1000, 1),
        "image_ttft_ms": [round((record["chunks"][0] - record["sent"]) * 1000, 1) if record.get("chunks") else None
                          for record in image_records],
        "image_errors": [record.get("error") for record in image_records if record.get("error")],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--endpoint", default="http://127.0.0.1:5199")
    parser.add_argument("--model", help="hosted model name (default: the first /v1/models entry)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=768)
    parser.add_argument("--text-tokens", type=int, default=400)
    parser.add_argument("--start-after", type=int, default=24, help="text chunks streamed before the images are sent")
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    out = output_directory(args.output)
    model = args.model
    if not model:
        with urllib.request.urlopen(args.endpoint + "/v1/models", timeout=30) as response:
            model = json.load(response)["data"][0]["id"]
    for warm in range(args.warmup):
        run_trial(args.endpoint, model, 900 + warm, args.images, args.image_size, args.text_tokens // 4, 8)
    trials = [run_trial(args.endpoint, model, trial, args.images, args.image_size, args.text_tokens, args.start_after)
              for trial in range(args.trials)]
    inside = [t["text_gaps_during_images"] for t in trials if t["text_gaps_during_images"]["count"]]
    ttfts = [v for t in trials for v in t["image_ttft_ms"] if v is not None]
    summary = {
        "label": args.label,
        "model": model,
        "images_per_trial": args.images,
        "image_size": args.image_size,
        "trials": trials,
        "median_image_ttft_ms": statistics.median(ttfts) if ttfts else None,
        "max_image_ttft_ms": max(ttfts) if ttfts else None,
        "median_text_gap_p95_during_images_ms": statistics.median(s["p95_ms"] for s in inside) if inside else None,
        "median_text_gap_max_during_images_ms": statistics.median(s["max_ms"] for s in inside) if inside else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
