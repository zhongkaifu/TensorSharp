#!/usr/bin/env python3
"""sheets.py: contact sheets for the report, one image per cell with every arm's output side by side, labeled.

    <venv>/bin/python sheets.py --runs <out>/runs/mac-qwen-image.jsonl [--scores <out>/scores/mac-qwen-image.jsonl] --out <out>/sheets

A picture cell becomes one row of panels (the source picture first for an edit, then one panel per arm); a video cell
becomes one row of evenly spaced frames per arm. Each panel is labeled with the arm, the request's wall time and step
time, and its scores when a scores file is given. Panels are scaled to --panel pixels on the long side (JPEG, quality
90): the sheets are for looking, the original files stay under <out>/outputs/. Runs in the metrics venv (Pillow, PyAV).
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def fit(image, long_side):
    scale = long_side / max(image.size)
    if scale < 1:
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    return image


def open_rgb(path):
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            checker = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(checker, rgba).convert("RGB")
        return im.convert("RGB")


def video_frames(path, count):
    import av
    import numpy as np
    frames = []
    with av.open(path) as container:
        for frame in container.decode(container.streams.video[0]):
            frames.append(frame.to_ndarray(format="rgb24"))
    if not frames:
        return []
    index = sorted({int(round(i)) for i in np.linspace(0, len(frames) - 1, min(count, len(frames)))})
    return [(i, Image.fromarray(frames[i])) for i in index]


def label_lines(record, score):
    stages = record.get("stages") or {}
    first = record["arm"]
    second = []
    if record.get("wall_seconds"):
        second.append(f"wall {record['wall_seconds']:.1f}s")
    if stages.get("step_steady_median"):
        second.append(f"step {stages['step_steady_median']:.2f}s")
    third = []
    m = (score or {}).get("metrics") or {}
    for key, name, digits in (("clip", "CLIP", 1), ("ocr_similarity", "OCR", 2), ("clip_directional", "dir", 3),
                              ("source_psnr_outside", "outside", 1), ("temporal_lpips", "tLPIPS", 3)):
        if m.get(key) is not None:
            third.append(f"{name} {m[key]:.{digits}f}")
    if m.get("preserved_exact") is not None:
        third.append("kept exact" if m["preserved_exact"] else "kept NOT exact")
    if m.get("audio_present") is not None:
        third.append(f"audio {m.get('audio_seconds', 0):.1f}s" if m["audio_present"] else "no audio")
    return [first, "  ".join(second), "  ".join(third)]


def panel(image, lines, width, text_size):
    pad, line_height = 6, text_size + 4
    canvas = Image.new("RGB", (width, image.height + pad + line_height * len(lines) + pad), (255, 255, 255))
    canvas.paste(image, ((width - image.width) // 2, 0))
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(lines):
        draw.text((pad, image.height + pad + i * line_height), text, fill=(0, 0, 0) if i == 0 else (70, 70, 70), font=font(text_size))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--scores", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--panel", type=int, default=640, help="long side of a picture panel in pixels (default 640)")
    parser.add_argument("--frames", type=int, default=6, help="frames per video row (default 6)")
    parser.add_argument("--only", help="only cells whose id contains this text")
    args = parser.parse_args()
    records = [r for path in args.runs for r in read_jsonl(path)]
    scores = {(s["family"], s["cell"], s["arm"]): s for path in args.scores for s in read_jsonl(path) if s.get("type") == "output"}
    cells = OrderedDict()
    for r in records:
        if r.get("status") != "ok" or r.get("mode") != "cli" or r.get("purpose", "measure") != "measure":
            continue
        if args.only and args.only not in r["cell"]:
            continue
        by_arm = cells.setdefault((r["family"], r["cell"]), OrderedDict())
        current = by_arm.get(r["arm"])
        if current is None or (current.get("warmup") and not r.get("warmup")):
            by_arm[r["arm"]] = r
    os.makedirs(args.out, exist_ok=True)
    text_size = 15
    written = 0
    for (family, cell), by_arm in cells.items():
        first = next(iter(by_arm.values()))
        video = first["output"]["path"].endswith((".mp4", ".webm", ".avi"))
        title = f"{family}  {cell}"
        rows = []
        if video:
            frame_side = max(160, args.panel // 2)
            for arm, record in by_arm.items():
                frames = video_frames(record["output"]["path"], args.frames)
                if not frames:
                    continue
                tiles = [fit(image, frame_side) for _, image in frames]
                strip = Image.new("RGB", (sum(t.width for t in tiles) + 4 * (len(tiles) - 1), max(t.height for t in tiles)), (255, 255, 255))
                x = 0
                for tile in tiles:
                    strip.paste(tile, (x, 0))
                    x += tile.width + 4
                lines = label_lines(record, scores.get((family, cell, arm)))
                lines[0] += "   frames " + ", ".join(str(i) for i, _ in frames)
                rows.append(panel(strip, lines, strip.width, text_size))
            if not rows:
                continue
            sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 30), (255, 255, 255))
            ImageDraw.Draw(sheet).text((6, 6), title, fill=(0, 0, 0), font=font(text_size + 2))
            y = 30
            for row in rows:
                sheet.paste(row, (0, y))
                y += row.height
        else:
            panels = []
            for index, reference in enumerate(first.get("references") or []):
                if reference["path"].endswith(".png") and "/masks/" not in reference["path"]:
                    image = fit(open_rgb(reference["path"]), args.panel)
                    panels.append(panel(image, [f"source {index + 1}", os.path.basename(reference["path"])[:60], ""], image.width, text_size))
            for arm, record in by_arm.items():
                image = fit(open_rgb(record["output"]["path"]), args.panel)
                panels.append(panel(image, label_lines(record, scores.get((family, cell, arm))), image.width, text_size))
            gap = 8
            sheet = Image.new("RGB", (sum(p.width for p in panels) + gap * (len(panels) - 1), max(p.height for p in panels) + 30), (255, 255, 255))
            ImageDraw.Draw(sheet).text((6, 6), title, fill=(0, 0, 0), font=font(text_size + 2))
            x = 0
            for p in panels:
                sheet.paste(p, (x, 30))
                x += p.width + gap
        directory = os.path.join(args.out, family)
        os.makedirs(directory, exist_ok=True)
        target = os.path.join(directory, cell.replace("/", "_").replace("@", "__") + ".jpg")
        sheet.save(target, quality=90)
        written += 1
    print(f"wrote {written} contact sheet(s) under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
