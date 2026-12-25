#!/usr/bin/env python3
"""Generates the media set of the `multimodal` suite: pictures, frame sequences, a few audio clips and video files whose
answers the generator knows, plus manifest.json with every question, expected answer, scorer and file hash.

  python3 eng/engine-eval/gen_media.py eng/engine-eval/media            # generate (Pillow; fonts below)
  python3 eng/engine-eval/gen_media.py eng/engine-eval/media --check    # verify an existing set against its manifest
  python3 eng/engine-eval/gen_media.py --list                           # the cases, without rendering anything

The set is generated ONCE (on one machine) and copied to the other machines, because rasterization depends on the
font files and the Pillow version: every machine and every engine then sends identical bytes, and the manifest's SHA-256
values prove it. The suite never regenerates. The media directory is not committed (ignore eng/engine-eval/media/).

Content is drawn from a seed (--seed, default 1): which code is on the label, which bar is asked, where the shapes sit.
Every case has three repeat variants that differ visibly (the width and gray level of the picture's frame; trailing
silence for audio) but not in the answer, so each timed repeat makes an engine encode media it has not seen.

Fonts: Latin, monospace and CJK TrueType files are looked up in FONT_CANDIDATES (macOS system fonts first, then common
Linux paths); --font role=path overrides one. A missing font, or a character the chosen font cannot draw, stops the run:
a picture with a missing-glyph box would have no correct answer.

Audio needs macOS `say` and `afconvert`; video files need `ffmpeg`. Where a tool is missing, those cases are left out and
the manifest says why (the suite then reports them as not measured).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from evalcore import corpus  # noqa: E402  (word lists and the process-independent seed)

SCHEMA = 1
VARIANTS = 3
DEFAULT_DIR = os.path.join(HERE, "media")
CATEGORY_ORDER = ["ocr", "chinese", "chart", "table", "count", "ui", "multi_image", "video_frames", "color", "position",
                  "resolution", "audio", "video_file"]

FONT_CANDIDATES = {
    "latin": ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"],
    "latin_bold": ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf",
                   "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                   "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"],
    "mono": ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"],
    "cjk": ["/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
            "/Library/Fonts/Arial Unicode.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"],
}

PALETTE = {"red": (220, 38, 38), "green": (22, 163, 74), "blue": (37, 99, 235), "yellow": (250, 204, 21),
           "orange": (249, 115, 22), "purple": (126, 34, 206), "black": (24, 24, 27)}
COLOR_ALIASES = {"purple": ["violet"], "black": [], "yellow": [], "orange": [], "red": [], "green": [], "blue": []}
SHAPES = ["circle", "square", "triangle", "star"]
INK, MUTED, RULE, PAPER, ACCENT = (24, 24, 27), (95, 100, 110), (125, 130, 140), (255, 255, 255), (37, 99, 235)
CODE_LETTERS = "ABCDEFGHJKMNPQRSTUVWXYZ"   # no I, L or O: nothing that can be read as a digit
ANSWER_NUMBER = " Answer with only the number, in digits."
ZH_WEEKDAYS = ["一", "二", "三", "四", "五", "六", "日"]


class MediaError(Exception):
    pass


# -- drawing ----------------------------------------------------------------------------------------------------------
class Painter:
    """Pillow drawing with named fonts, glyph checks and the per-variant frame."""

    def __init__(self, font_paths: dict):
        from PIL import Image, ImageDraw, ImageFont   # imported here: listing the cases needs no Pillow
        self.Image, self.ImageDraw, self.ImageFont = Image, ImageDraw, ImageFont
        self.paths = font_paths
        self._fonts, self._missing = {}, {}

    def font(self, role: str, size):
        key = (role, int(round(size)))
        if key not in self._fonts:
            self._fonts[key] = self.ImageFont.truetype(self.paths[role], key[1])
        return self._fonts[key]

    def _glyph_bytes(self, role: str, ch: str) -> bytes:
        image = self.Image.new("L", (64, 64), 0)
        self.ImageDraw.Draw(image).text((8, 4), ch, font=self.font(role, 40), fill=255)
        return image.tobytes()

    def check(self, role: str, text: str):
        """Stops when the font has no glyph for a character (it would draw the missing-glyph box)."""
        for ch in text:
            key = (role, ch)
            if key not in self._missing:
                self._missing[key] = (not ch.isspace()) and self._glyph_bytes(role, ch) in (
                    self._glyph_bytes(role, "￿"), bytes(64 * 64))
            if self._missing[key]:
                raise MediaError(f"font {self.paths[role]} ({role}) has no glyph for {ch!r} (U+{ord(ch):04X}); "
                                 f"pass --font {role}=<a font that has it>")

    def canvas(self, width: int, height: int, background=PAPER):
        image = self.Image.new("RGB", (int(width), int(height)), background)
        return image, self.ImageDraw.Draw(image)

    def text(self, draw, xy, text: str, role: str, size, fill=INK, anchor: str = "la"):
        self.check(role, text)
        draw.text(xy, text, font=self.font(role, size), fill=fill, anchor=anchor)

    def width(self, text: str, role: str, size) -> float:
        return self.font(role, size).getlength(text)

    def wrap(self, text: str, role: str, size, max_width: float, by_char: bool = False) -> list:
        units = list(text) if by_char else text.split(" ")
        joiner = "" if by_char else " "
        lines, line = [], ""
        for unit in units:
            candidate = unit if not line else line + joiner + unit
            if line and self.width(candidate, role, size) > max_width:
                lines.append(line)
                line = unit
            else:
                line = candidate
        if line:
            lines.append(line)
        return lines

    def finish(self, image, variant: int, scale: int = 1):
        """Downsamples a supersampled drawing and adds the variant's frame (width and gray level differ per variant)."""
        if scale != 1:
            image = image.resize((image.width // scale, image.height // scale), self.Image.LANCZOS)
        draw = self.ImageDraw.Draw(image)
        thickness = 3 + 2 * variant
        gray = 190 - 45 * variant
        for i in range(thickness):
            draw.rectangle([i, i, image.width - 1 - i, image.height - 1 - i], outline=(gray, gray, gray))
        return image


def draw_shape(draw, shape: str, cx: float, cy: float, r: float, fill):
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape == "square":
        half = r * 0.9
        draw.rectangle([cx - half, cy - half, cx + half, cy + half], fill=fill)
    elif shape == "triangle":
        draw.polygon([(cx, cy - r), (cx - r * 0.95, cy + r * 0.8), (cx + r * 0.95, cy + r * 0.8)], fill=fill)
    elif shape == "star":
        points = []
        for k in range(10):
            radius = r * 1.08 if k % 2 == 0 else r * 0.45
            angle = -math.pi / 2 + k * math.pi / 5
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
        draw.polygon(points, fill=fill)
    else:
        raise ValueError(shape)


# -- cases ------------------------------------------------------------------------------------------------------------
class Case:
    def __init__(self, id, category, question, expected, scorer, render=None, args=None, lang="en", max_tokens=64,
                 modality="image", speech=None, frame_times=None, needs=None, source=None):
        self.id, self.category, self.question, self.expected, self.scorer = id, category, question, expected, scorer
        self.render, self.args, self.lang, self.max_tokens, self.modality = render, args or {}, lang, max_tokens, modality
        self.speech, self.frame_times, self.needs, self.source = speech, frame_times, needs, source

    def meta(self) -> dict:
        out = {"id": self.id, "category": self.category, "lang": self.lang, "modality": self.modality,
               "question": self.question, "expected": self.expected, "scorer": self.scorer, "args": self.args,
               "max_tokens": self.max_tokens}
        if self.frame_times:
            out["frame_times_s"] = self.frame_times
        return out


def _rng(seed, case_id: str) -> random.Random:
    return random.Random(corpus.stable_seed("multimodal", seed, case_id))


def _sentence(rng: random.Random) -> str:
    w = {k: rng.choice(v) for k, v in corpus.EN.items()}
    return rng.choice([
        "{person} carried the {adj} {object} to the {facility} on {weekday}.",
        "The {team} met at the {facility} in {place} before the {event}.",
        "After the {event}, {person} checked the {object} near the {facility}.",
        "Last {weekday} the {team} walked from {place} to the {adj} {facility}.",
    ]).format(**w)


def _zh_sentence(rng: random.Random) -> str:
    w = {k: rng.choice(v) for k, v in corpus.ZH.items()}
    return rng.choice([
        "{person}在{place}的{facility}检查了{object}。",
        "{weekday}早上，{team}把{object}搬进了{facility}。",
        "{person}从{place}步行到{facility}，带回了一个{object}。",
    ]).format(**w)


def _distinct(rng: random.Random, low: int, high: int, count: int) -> list:
    return rng.sample(range(low, high + 1), count)


def _color_args() -> dict:
    return {"options": list(PALETTE), "aliases": COLOR_ALIASES}


# ---- OCR ------------------------------------------------------------------------------------------------------------
def case_ocr_code(seed):
    rng = _rng(seed, "ocr-code")
    code = "{}{}{}-{}-{}{}".format(rng.choice(CODE_LETTERS), rng.choice(CODE_LETTERS), rng.randint(2, 9),
                                   "".join(str(rng.randint(0, 9)) for _ in range(4)),
                                   rng.choice(CODE_LETTERS), rng.choice(CODE_LETTERS))

    def render(p, variant):
        image, draw = p.canvas(768, 432, (244, 245, 247))
        draw.rounded_rectangle([40, 40, 728, 392], radius=24, fill=PAPER, outline=RULE, width=3)
        p.text(draw, (384, 110), "ASSET TAG", "latin_bold", 34, MUTED, "mm")
        p.text(draw, (384, 230), code, "mono", 88, INK, "mm")
        draw.line([120, 310, 648, 310], fill=RULE, width=2)
        return [p.finish(image, variant)]

    return Case("ocr-code", "ocr", "What is the code printed on the label? Answer with only the code.", code, "text",
                render)


def _text_page(p, lines, role, size, variant, width=768, margin=48, leading=1.5, top=None):
    height = max(256, int(2 * margin + len(lines) * size * leading))
    image, draw = p.canvas(width, height)
    y = margin if top is None else top
    for line in lines:
        p.text(draw, (margin, y), line, role, size)
        y += size * leading
    return p.finish(image, variant)


def case_ocr_sentence(seed):
    rng = _rng(seed, "ocr-sentence")
    sentence = _sentence(rng)

    def render(p, variant):
        return [_text_page(p, p.wrap(sentence, "latin", 40, 672), "latin", 40, variant)]

    return Case("ocr-sentence", "ocr", "Transcribe the sentence shown in the image exactly. Answer with only the sentence.",
                sentence, "ocr", render, max_tokens=96)


def case_ocr_paragraph(seed):
    rng = _rng(seed, "ocr-paragraph")
    text = " ".join(_sentence(rng) for _ in range(2))

    def render(p, variant):
        return [_text_page(p, p.wrap(text, "latin", 30, 672), "latin", 30, variant)]

    return Case("ocr-paragraph", "ocr",
                "Transcribe all the text in the image exactly, as one paragraph. Answer with only the text.",
                text, "ocr", render, max_tokens=160)


def case_ocr_small(seed):
    rng = _rng(seed, "ocr-small")
    sentence = _sentence(rng)

    def render(p, variant):
        image, draw = p.canvas(768, 768)
        y = 360
        for line in p.wrap(sentence, "latin", 15, 520):
            p.text(draw, (124, y), line, "latin", 15)
            y += 24
        return [p.finish(image, variant)]

    return Case("ocr-small", "ocr",
                "Transcribe the small line of text in the image exactly. Answer with only the text.",
                sentence, "ocr", render, max_tokens=96)


def case_ocr_receipt(seed):
    rng = _rng(seed, "ocr-receipt")
    names = rng.sample(["Bread", "Milk", "Apples", "Coffee", "Butter", "Rice", "Tea", "Honey", "Eggs", "Pasta"], 4)
    cents = [5 * rng.randint(24, 199) for _ in names]
    total = sum(cents)
    cash = (total // 1000 + 1) * 1000
    money = lambda c: f"{c // 100}.{c % 100:02d}"  # noqa: E731

    def render(p, variant):
        image, draw = p.canvas(640, 768, (250, 250, 247))
        p.text(draw, (320, 70), "CORNER MARKET", "latin_bold", 40, INK, "mm")
        draw.line([60, 120, 580, 120], fill=RULE, width=2)
        y = 160
        for name, c in zip(names, cents):
            p.text(draw, (70, y), name, "mono", 32)
            p.text(draw, (570, y), money(c), "mono", 32, INK, "ra")
            y += 66
        draw.line([60, y, 580, y], fill=RULE, width=2)
        for label, value, role in (("TOTAL", total, "latin_bold"), ("CASH", cash, "latin"),
                                   ("CHANGE", cash - total, "latin")):
            y += 28 if label == "TOTAL" else 62
            p.text(draw, (70, y), label, role, 34)
            p.text(draw, (570, y), money(value), "mono", 34, INK, "ra")
        return [p.finish(image, variant)]

    return Case("ocr-receipt", "ocr", "What is the TOTAL amount on the receipt?" + ANSWER_NUMBER, total / 100, "number",
                render)


# ---- Chinese --------------------------------------------------------------------------------------------------------
def case_zh_phrase(seed):
    rng = _rng(seed, "zh-phrase")
    phrase = rng.choice(corpus.ZH["place"]) + rng.choice(corpus.ZH["facility"])

    def render(p, variant):
        image, draw = p.canvas(768, 384)
        size = 104
        while p.width(phrase, "cjk", size) > 660:
            size -= 4
        p.text(draw, (384, 192), phrase, "cjk", size, INK, "mm")
        return [p.finish(image, variant)]

    return Case("zh-phrase", "chinese", "图片中的文字是什么？只回答图片中的文字。", phrase, "ocr", render,
                args={"zh": True}, lang="zh")


def case_zh_sentence(seed):
    rng = _rng(seed, "zh-sentence")
    sentence = _zh_sentence(rng)

    def render(p, variant):
        return [_text_page(p, p.wrap(sentence, "cjk", 44, 672, by_char=True), "cjk", 44, variant, leading=1.6)]

    return Case("zh-sentence", "chinese", "请准确抄写图片中的句子，只输出这句话。", sentence, "ocr", render,
                args={"zh": True}, lang="zh", max_tokens=96)


def case_zh_notice(seed):
    rng = _rng(seed, "zh-notice")
    facility = rng.choice(["图书馆", "阅览室", "档案馆", "天文台"])
    closed = rng.randint(1, 5)   # Tuesday .. Saturday: never the first or the last weekday
    hours = rng.choice([("8:30", "17:00"), ("9:00", "17:30"), ("9:30", "18:00")])
    days = rng.choice([14, 21, 30])
    lines = [f"开放时间：{hours[0]} - {hours[1]}", f"每周{ZH_WEEKDAYS[closed]}闭馆", f"借阅期限：{days}天"]

    def render(p, variant):
        image, draw = p.canvas(768, 560, (247, 248, 250))
        draw.rectangle([0, 0, 768, 130], fill=(30, 64, 120))
        p.text(draw, (384, 65), f"{facility}通知", "cjk", 60, PAPER, "mm")
        y = 190
        for line in lines:
            p.text(draw, (80, y), line, "cjk", 46)
            y += 110
        return [p.finish(image, variant)]

    options = ["星期" + d for d in ZH_WEEKDAYS]
    aliases = {"星期" + d: ["周" + d, "礼拜" + d] for d in ZH_WEEKDAYS}
    aliases["星期日"] += ["星期天", "周天", "礼拜天"]
    return Case("zh-notice", "chinese", f"根据通知，{facility}每周哪一天闭馆？只回答星期几。", "星期" + ZH_WEEKDAYS[closed],
                "choice", render, args={"options": options, "aliases": aliases}, lang="zh")


def _table(p, headers, rows, variant, size=768, unit=1.0, title=None, row_h=100, first_w=260, col_w=150, font=28,
           role="latin", bold="latin_bold"):
    """A ruled table drawn in a 768-unit coordinate system scaled by `unit` (so the same table renders at any size)."""
    u = lambda v: int(round(v * unit))  # noqa: E731
    image, draw = p.canvas(size, size)
    total_w = first_w + col_w * (len(headers) - 1)
    left = (768 - total_w) / 2
    top = 96 if title else (768 - row_h * (len(rows) + 1)) / 2
    if title:
        p.text(draw, (u(384), u(48)), title, bold, max(8, font * 1.1 * unit), INK, "mm")
    draw.rectangle([u(left), u(top), u(left + total_w), u(top + row_h)], fill=(226, 232, 240))
    xs = [left, left + first_w] + [left + first_w + col_w * (i + 1) for i in range(len(headers) - 1)]
    for r, row in enumerate([headers] + rows):
        y = top + r * row_h
        for c, cell in enumerate(row):
            use = bold if r == 0 else role
            if c == 0:
                p.text(draw, (u(xs[0] + 18), u(y + row_h / 2)), str(cell), use, max(8, font * unit), INK, "lm")
            else:
                p.text(draw, (u((xs[c] + xs[c + 1]) / 2), u(y + row_h / 2)), str(cell), use, max(8, font * unit), INK, "mm")
    line = max(1, u(2))
    for r in range(len(rows) + 2):
        draw.line([u(left), u(top + r * row_h), u(left + total_w), u(top + r * row_h)], fill=RULE, width=line)
    for x in xs:
        draw.line([u(x), u(top), u(x), u(top + row_h * (len(rows) + 1))], fill=RULE, width=line)
    return p.finish(image, variant)


def case_zh_table(seed):
    rng = _rng(seed, "zh-table")
    fruits = rng.sample(["苹果", "香蕉", "橙子", "葡萄", "西瓜", "桃子", "草莓"], 4)
    counts = _distinct(rng, 6, 48, 4)
    prices = _distinct(rng, 51, 99, 4)   # a disjoint range: no price equals a quantity
    ask = rng.randint(1, 2)

    def render(p, variant):
        rows = [[f, c, pr] for f, c, pr in zip(fruits, counts, prices)]
        return [_table(p, ["水果", "数量", "单价"], rows, variant, row_h=110, first_w=280, col_w=190, font=44,
                       role="cjk", bold="cjk")]

    return Case("zh-table", "chinese", f"表格中{fruits[ask]}的数量是多少？只回答数字。", counts[ask], "number", render,
                lang="zh")


# ---- charts ---------------------------------------------------------------------------------------------------------
def _bar_chart(p, title, labels, values, variant, value_labels=True, grid=False):
    image, draw = p.canvas(768, 768)
    p.text(draw, (384, 50), title, "latin_bold", 30, INK, "mm")
    left, right, base, top = 100, 728, 640, 130
    span = base - top   # 510 px = 100 units
    if grid:
        for tick in range(0, 101, 10):
            y = base - span * tick / 100
            draw.line([left, y, right, y], fill=(215, 219, 226), width=2)
            p.text(draw, (left - 14, y), str(tick), "latin", 22, MUTED, "rm")
    slot = (right - left) / len(labels)
    for i, (label, value) in enumerate(zip(labels, values)):
        cx = left + slot * (i + 0.5)
        y = base - span * value / 100
        draw.rectangle([cx - slot * 0.3, y, cx + slot * 0.3, base], fill=(70, 120, 200))
        if value_labels:
            p.text(draw, (cx, y - 22), str(value), "latin_bold", 28, INK, "mm")
        p.text(draw, (cx, base + 34), label, "latin", 28, INK, "mm")
    draw.line([left, base, right, base], fill=INK, width=3)
    draw.line([left, top - 10, left, base], fill=INK, width=3)
    return p.finish(image, variant)


def case_chart_bar_read(seed):
    rng = _rng(seed, "chart-bar-read")
    labels, values = ["Mon", "Tue", "Wed", "Thu", "Fri"], _distinct(rng, 12, 95, 5)
    ask = rng.randint(1, 3)
    return Case("chart-bar-read", "chart", f"What is the value of the bar labeled {labels[ask]}?" + ANSWER_NUMBER,
                values[ask], "number",
                lambda p, v: [_bar_chart(p, "Units sold per day", labels, values, v)])


def case_chart_bar_max(seed):
    rng = _rng(seed, "chart-bar-max")
    labels, values = ["Atlas", "Birch", "Comet", "Delta", "Ember"], _distinct(rng, 12, 95, 5)
    return Case("chart-bar-max", "chart", "Which bar is the tallest? Answer with only its label.",
                labels[values.index(max(values))], "choice",
                lambda p, v: [_bar_chart(p, "Orders by product", labels, values, v)], args={"options": labels})


def case_chart_bar_sum(seed):
    rng = _rng(seed, "chart-bar-sum")
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    while True:
        values = _distinct(rng, 12, 95, 5)
        a, b = sorted(rng.sample(range(5), 2))
        if values[a] + values[b] not in values:
            break
    return Case("chart-bar-sum", "chart",
                f"What is the sum of the values of the bars labeled {labels[a]} and {labels[b]}?" + ANSWER_NUMBER,
                values[a] + values[b], "number",
                lambda p, v: [_bar_chart(p, "Visitors per day", labels, values, v)])


def case_chart_axis(seed):
    rng = _rng(seed, "chart-axis")
    labels, values = ["A", "B", "C", "D"], [10 * x for x in _distinct(rng, 2, 9, 4)]
    ask = rng.randint(0, 3)
    return Case("chart-axis", "chart", f"What is the value of bar {labels[ask]}? Read it from the vertical axis."
                + ANSWER_NUMBER, values[ask], "number",
                lambda p, v: [_bar_chart(p, "Score by group", labels, values, v, value_labels=False, grid=True)])


def case_chart_line(seed):
    rng = _rng(seed, "chart-line-point")
    labels, values = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"], _distinct(rng, 15, 90, 6)
    ask = rng.randint(1, 4)

    def render(p, variant):
        s = 2
        image, draw = p.canvas(768 * s, 768 * s)
        p.text(draw, (384 * s, 50 * s), "Rainfall by month (mm)", "latin_bold", 30 * s, INK, "mm")
        left, right, base, top = 100 * s, 728 * s, 640 * s, 150 * s
        draw.line([left, base, right, base], fill=INK, width=3 * s)
        draw.line([left, top - 20 * s, left, base], fill=INK, width=3 * s)
        slot = (right - left) / len(labels)
        points = [(left + slot * (i + 0.5), base - (base - top) * value / 100) for i, value in enumerate(values)]
        draw.line(points, fill=(70, 120, 200), width=4 * s, joint="curve")
        for i, ((x, y), label, value) in enumerate(zip(points, labels, values)):
            draw.ellipse([x - 9 * s, y - 9 * s, x + 9 * s, y + 9 * s], fill=(30, 64, 150))
            # The value sits on the side the line does not leave from: under a local minimum, above anything else,
            # on a white patch so the line never runs through the digits.
            neighbors = [values[j] for j in (i - 1, i + 1) if 0 <= j < len(values)]
            ty = y + 34 * s if all(n > value for n in neighbors) else y - 32 * s
            half = p.width(str(value), "latin_bold", 26 * s) / 2 + 5 * s
            draw.rectangle([x - half, ty - 17 * s, x + half, ty + 17 * s], fill=PAPER)
            p.text(draw, (x, ty), str(value), "latin_bold", 26 * s, INK, "mm")
            p.text(draw, (x, base + 34 * s), label, "latin", 28 * s, INK, "mm")
        return [p.finish(image, variant, s)]

    return Case("chart-line-point", "chart", f"What is the value at {labels[ask]}?" + ANSWER_NUMBER, values[ask],
                "number", render)


# ---- tables ---------------------------------------------------------------------------------------------------------
def _region_table(rng, rows=5):
    regions = rng.sample(corpus.EN["place"], rows)
    values = _distinct(rng, 10, 99, rows * 3)
    return regions, [[regions[r]] + values[r * 3:r * 3 + 3] for r in range(rows)]


def case_table_cell(seed):
    rng = _rng(seed, "table-cell")
    regions, rows = _region_table(rng)
    r, c = rng.randint(1, 3), rng.randint(1, 2)
    quarter = ["Q1", "Q2", "Q3"][c - 1]
    return Case("table-cell", "table", f"What is the {quarter} value for {regions[r]}?" + ANSWER_NUMBER, rows[r][c],
                "number", lambda p, v: [_table(p, ["Region", "Q1", "Q2", "Q3"], rows, v, title="Sales by region")])


def case_table_row_total(seed):
    rng = _rng(seed, "table-row-total")
    regions, rows = _region_table(rng)
    r = rng.randint(1, 3)
    return Case("table-row-total", "table", f"What is the sum of the Q1, Q2 and Q3 values for {regions[r]}?"
                + ANSWER_NUMBER, sum(rows[r][1:]), "number",
                lambda p, v: [_table(p, ["Region", "Q1", "Q2", "Q3"], rows, v, title="Sales by region")])


def case_table_argmax(seed):
    rng = _rng(seed, "table-argmax")
    regions, rows = _region_table(rng)
    best = max(rows, key=lambda row: row[3])[0]
    return Case("table-argmax", "table", "Which region has the largest Q3 value? Answer with only the region name.",
                best, "choice", lambda p, v: [_table(p, ["Region", "Q1", "Q2", "Q3"], rows, v, title="Sales by region")],
                args={"options": regions})


# ---- counting, colors, positions ------------------------------------------------------------------------------------
def _scatter(p, items, variant, size=768):
    """items: [(shape, color name, cell 0..15)] on a jittered 4 x 4 grid, supersampled."""
    s = 2
    image, draw = p.canvas(size * s, size * s)
    cell = size / 4
    for shape, color, slot, dx, dy in items:
        cx, cy = (slot % 4 + 0.5) * cell + dx, (slot // 4 + 0.5) * cell + dy
        draw_shape(draw, shape, cx * s, cy * s, 56 * s, PALETTE[color])
    return p.finish(image, variant, s)


def case_count_circles(seed):
    rng = _rng(seed, "count-circles")
    circles, others = rng.randint(4, 8), rng.randint(4, 6)
    slots = rng.sample(range(16), circles + others)
    shapes = ["circle"] * circles + [rng.choice(["square", "triangle"]) for _ in range(others)]
    items = [(shape, rng.choice(["red", "green", "blue", "orange", "purple"]), slot, rng.randint(-22, 22),
              rng.randint(-22, 22)) for shape, slot in zip(shapes, slots)]
    return Case("count-circles", "count", "How many circles are in the image?" + ANSWER_NUMBER, circles, "number",
                lambda p, v: [_scatter(p, items, v)])


def case_count_red(seed):
    rng = _rng(seed, "count-red")
    red, others = rng.randint(3, 6), rng.randint(6, 8)
    slots = rng.sample(range(16), red + others)
    colors = ["red"] * red + [rng.choice(["blue", "green", "yellow"]) for _ in range(others)]
    items = [(rng.choice(["circle", "square", "triangle"]), color, slot, rng.randint(-22, 22), rng.randint(-22, 22))
             for color, slot in zip(colors, slots)]
    return Case("count-red", "count", "How many red shapes are in the image?" + ANSWER_NUMBER, red, "number",
                lambda p, v: [_scatter(p, items, v)])


def _row_of_shapes(p, shapes, colors, variant, width=896, height=320, radius=78):
    s = 2
    image, draw = p.canvas(width * s, height * s)
    slot = width / len(shapes)
    for i, (shape, color) in enumerate(zip(shapes, colors)):
        draw_shape(draw, shape, (i + 0.5) * slot * s, height / 2 * s, radius * s, PALETTE[color])
    return p.finish(image, variant, s)


def case_color_of_shape(seed):
    rng = _rng(seed, "color-of-shape")
    shapes = rng.sample(SHAPES, 4)
    colors = rng.sample(["red", "green", "blue", "yellow", "orange", "purple"], 4)
    ask = rng.randint(0, 3)
    return Case("color-of-shape", "color", f"What color is the {shapes[ask]}? Answer with only the color name.",
                colors[ask], "choice", lambda p, v: [_row_of_shapes(p, shapes, colors, v)], args=_color_args())


def case_color_box_word(seed):
    rng = _rng(seed, "color-box-word")
    words = rng.sample(["EXIT", "OPEN", "STOP", "PUSH", "WAIT", "PULL"], 3)
    colors = rng.sample(["red", "green", "blue", "purple", "orange", "black"], 3)
    ask = rng.randint(0, 2)

    def render(p, variant):
        image, draw = p.canvas(768, 640)
        for i, (word, color) in enumerate(zip(words, colors)):
            y = 50 + i * 190
            draw.rounded_rectangle([124, y, 644, y + 150], radius=18, fill=PALETTE[color])
            p.text(draw, (384, y + 75), word, "latin_bold", 84, PAPER, "mm")
        return [p.finish(image, variant)]

    return Case("color-box-word", "color",
                f"What is the background color of the box that contains the word {words[ask]}? "
                "Answer with only the color name.", colors[ask], "choice", render, args=_color_args())


def case_position_corner(seed):
    rng = _rng(seed, "position-corner")
    shapes = rng.sample(SHAPES, 4)
    colors = rng.sample(["red", "green", "blue", "orange", "purple"], 4)
    corners = ["top-left", "top-right", "bottom-left", "bottom-right"]
    ask = rng.randint(0, 3)

    def render(p, variant):
        s = 2
        image, draw = p.canvas(768 * s, 768 * s)
        for i, (shape, color) in enumerate(zip(shapes, colors)):
            draw_shape(draw, shape, (192 + 384 * (i % 2)) * s, (192 + 384 * (i // 2)) * s, 110 * s, PALETTE[color])
        return [p.finish(image, variant, s)]

    return Case("position-corner", "position",
                f"Which shape is in the {corners[ask]} corner of the image: circle, square, triangle or star? "
                "Answer with only the shape name.", shapes[ask], "choice", render, args={"options": SHAPES})


def case_position_next_to(seed):
    rng = _rng(seed, "position-next-to")
    shapes = rng.sample(SHAPES, 4)
    colors = rng.sample(["red", "green", "blue", "orange", "purple"], 4)
    side = rng.choice(["right", "left"])
    anchor = rng.randint(0, 2) if side == "right" else rng.randint(1, 3)
    answer = shapes[anchor + 1] if side == "right" else shapes[anchor - 1]
    return Case("position-next-to", "position",
                f"Which shape is immediately to the {side} of the {shapes[anchor]}? Answer with only the shape name.",
                answer, "choice", lambda p, v: [_row_of_shapes(p, shapes, colors, v)], args={"options": SHAPES})


# ---- a user interface mock ------------------------------------------------------------------------------------------
TAB_POOL = ["Overview", "Billing", "Members", "Settings", "Reports", "Alerts", "Usage"]
TOGGLE_POOL = ["Dark mode", "Email alerts", "Auto-save", "Weekly digest", "Two-factor login"]
BUTTON_POOL = ["Save changes", "Cancel", "Export report", "Invite member", "Delete project", "Preview"]
BANNER_POOL = ["Upload failed after three retries", "Payment could not be processed",
               "Session expired please sign in again", "Storage limit reached for this project"]


def _ui_spec(rng: random.Random, banner: bool = False) -> dict:
    person = rng.choice(corpus.EN["person"])
    toggles = rng.sample(TOGGLE_POOL, 3)
    states = [True, False, rng.random() < 0.5]
    rng.shuffle(states)
    return {"tabs": rng.sample(TAB_POOL, 4), "selected": rng.randint(0, 3),
            "fields": [("Name", person), ("Email", person.lower().replace(" ", ".") + "@example.com"),
                       ("Seats", str(rng.randint(3, 48))), ("Plan", rng.choice(["Basic", "Team", "Business"]))],
            "toggles": list(zip(toggles, states)), "buttons": rng.sample(BUTTON_POOL, 3), "primary": rng.randint(0, 2),
            "banner": rng.choice(BANNER_POOL) if banner else None}


def _ui(p, spec: dict, variant: int):
    image, draw = p.canvas(1024, 704, (246, 247, 249))
    draw.rectangle([0, 0, 1024, 48], fill=(228, 230, 235))
    for i in range(3):
        draw.ellipse([20 + i * 26, 16, 36 + i * 26, 32], fill=(170, 175, 185))
    p.text(draw, (512, 24), "Project settings", "latin", 22, MUTED, "mm")
    x = 40
    for i, tab in enumerate(spec["tabs"]):
        selected = i == spec["selected"]
        role = "latin_bold" if selected else "latin"
        p.text(draw, (x, 88), tab, role, 26, ACCENT if selected else MUTED, "lm")
        width = p.width(tab, role, 26)
        if selected:
            draw.rectangle([x, 110, x + width, 114], fill=ACCENT)
        x += width + 56
    draw.line([0, 116, 1024, 116], fill=(205, 209, 217), width=2)
    if spec["banner"]:
        draw.rounded_rectangle([40, 132, 984, 188], radius=10, fill=(200, 40, 40))
        p.text(draw, (64, 160), spec["banner"], "latin_bold", 26, PAPER, "lm")
    y = 210
    for label, value in spec["fields"]:
        p.text(draw, (40, y), label, "latin", 20, MUTED)
        draw.rounded_rectangle([40, y + 28, 520, y + 76], radius=8, fill=PAPER, outline=(190, 195, 205), width=2)
        p.text(draw, (56, y + 52), value, "latin", 24, INK, "lm")
        y += 100
    p.text(draw, (580, 222), "Preferences", "latin_bold", 24, INK, "lm")
    y = 262
    for label, on in spec["toggles"]:
        p.text(draw, (580, y + 20), label, "latin", 24, INK, "lm")
        draw.rounded_rectangle([880, y, 964, y + 40], radius=20, fill=ACCENT if on else (190, 195, 205))
        knob = 944 if on else 900
        draw.ellipse([knob - 16, y + 4, knob + 16, y + 36], fill=PAPER)
        y += 84
    right = 984
    for i in reversed(range(len(spec["buttons"]))):
        label = spec["buttons"][i]
        primary = i == spec["primary"]
        role = "latin_bold" if primary else "latin"
        width = p.width(label, role, 24) + 44
        draw.rounded_rectangle([right - width, 620, right, 672], radius=10, fill=ACCENT if primary else PAPER,
                               outline=ACCENT if primary else (150, 155, 165), width=2)
        p.text(draw, (right - width / 2, 646), label, role, 24, PAPER if primary else INK, "mm")
        right -= width + 16
    return p.finish(image, variant)


def case_ui_button(seed):
    spec = _ui_spec(_rng(seed, "ui-button"))
    return Case("ui-button", "ui", "What is the label of the highlighted (filled) button? Answer with only the label.",
                spec["buttons"][spec["primary"]], "choice", lambda p, v: [_ui(p, spec, v)],
                args={"options": spec["buttons"]})


def case_ui_toggle(seed):
    rng = _rng(seed, "ui-toggle")
    spec = _ui_spec(rng)
    label, on = spec["toggles"][rng.randint(0, 2)]
    return Case("ui-toggle", "ui", f"Is the '{label}' toggle switched on or off? Answer with only one word: on or off.",
                "on" if on else "off", "choice", lambda p, v: [_ui(p, spec, v)], args={"options": ["on", "off"]})


def case_ui_tab(seed):
    spec = _ui_spec(_rng(seed, "ui-tab"))
    return Case("ui-tab", "ui", "Which tab is selected? Answer with only the tab name.", spec["tabs"][spec["selected"]],
                "choice", lambda p, v: [_ui(p, spec, v)], args={"options": spec["tabs"]})


def case_ui_field(seed):
    spec = _ui_spec(_rng(seed, "ui-field"))
    return Case("ui-field", "ui", "What value is entered in the Seats field?" + ANSWER_NUMBER,
                int(spec["fields"][2][1]), "number", lambda p, v: [_ui(p, spec, v)])


def case_ui_error(seed):
    spec = _ui_spec(_rng(seed, "ui-error"), banner=True)
    return Case("ui-error", "ui", "What does the red error banner say? Answer with only its text.", spec["banner"],
                "text", lambda p, v: [_ui(p, spec, v)])


# ---- several images in one message ----------------------------------------------------------------------------------
def _single_shape(p, shape, color, variant, size=512):
    s = 2
    image, draw = p.canvas(size * s, size * s)
    draw_shape(draw, shape, size / 2 * s, size / 2 * s, 150 * s, PALETTE[color])
    return p.finish(image, variant, s)


def case_multi_which(seed):
    rng = _rng(seed, "multi-which")
    shapes = rng.sample(SHAPES, 3)
    colors = [rng.choice(["red", "green", "blue", "orange", "purple"]) for _ in shapes]
    ask = rng.randint(0, 2)
    return Case("multi-which", "multi_image",
                f"You are given three images. Which image shows a {shapes[ask]}: the first, the second or the third? "
                "Answer with only the number 1, 2 or 3.", ask + 1, "number",
                lambda p, v: [_single_shape(p, shape, color, v) for shape, color in zip(shapes, colors)])


def _number_card(p, value, variant, size=512):
    image, draw = p.canvas(size, size, (244, 245, 247))
    draw.rounded_rectangle([56, 96, size - 56, size - 96], radius=32, fill=PAPER, outline=RULE, width=4)
    p.text(draw, (size / 2, size / 2), str(value), "latin_bold", 220, INK, "mm")
    return p.finish(image, variant)


def case_multi_sum(seed):
    rng = _rng(seed, "multi-sum")
    a, b = rng.randint(11, 89), rng.randint(11, 89)
    return Case("multi-sum", "multi_image",
                "You are given two images. Add the number shown in the first image to the number shown in the second "
                "image." + ANSWER_NUMBER, a + b, "number",
                lambda p, v: [_number_card(p, a, v), _number_card(p, b, v)])


def case_multi_diff(seed):
    rng = _rng(seed, "multi-diff")
    shapes = ["circle", "square", "triangle"]
    rng.shuffle(shapes)
    colors = rng.sample(["red", "green", "blue", "orange", "purple"], 4)
    changed = rng.randint(0, 2)
    second = list(colors[:3])
    second[changed] = colors[3]
    return Case("multi-diff", "multi_image",
                "You are given two images of the same three shapes. Which shape has a different color in the second "
                "image: circle, square or triangle? Answer with only the shape name.", shapes[changed], "choice",
                lambda p, v: [_row_of_shapes(p, shapes, colors[:3], v, 768, 320, 84),
                              _row_of_shapes(p, shapes, second, v, 768, 320, 84)],
                args={"options": ["circle", "square", "triangle"]})


# ---- the same content at a high and a low resolution ---------------------------------------------------------------
def _dense_table(seed):
    rng = _rng(seed, "resolution-table")
    names = rng.sample(corpus.EN["place"], 12)
    values = _distinct(rng, 100, 999, 48)
    rows = [[names[r]] + values[r * 4:r * 4 + 4] for r in range(12)]
    r, c = rng.randint(2, 9), rng.randint(1, 3)
    return rows, names[r], ["North", "South", "East", "West"][c - 1], rows[r][c]


def _resolution_table(seed, size, name):
    rows, region, column, value = _dense_table(seed)
    return Case(f"resolution-table-{name}", "resolution", f"What is the {column} value for {region}?" + ANSWER_NUMBER,
                value, "number",
                lambda p, v: [_table(p, ["Station", "North", "South", "East", "West"], rows, v, size=size,
                                     unit=size / 768, row_h=56, first_w=250, col_w=120, font=19)],
                args={})


def _resolution_text(seed, size, name):
    rng = _rng(seed, "resolution-text")
    sentence = _sentence(rng)

    def render(p, variant):
        unit = size / 768
        image, draw = p.canvas(size, size)
        font = max(8, 20 * unit)
        y = 300 * unit
        for line in p.wrap(sentence, "latin", font, 640 * unit):
            p.text(draw, (64 * unit, y), line, "latin", font)
            y += 34 * unit
        return [p.finish(image, variant)]

    return Case(f"resolution-text-{name}", "resolution",
                "Transcribe the sentence shown in the image exactly. Answer with only the sentence.", sentence, "ocr",
                render, max_tokens=96)


# ---- video as timed frames ------------------------------------------------------------------------------------------
def _times_line(times) -> str:
    listed = ", ".join(f"{t} s" for t in times[:-1]) + f" and {times[-1]} s"
    return f"The {len(times)} images are frames of one video, in order, taken at {listed}. "


def _progress(draw, index, count, size, s=1):
    draw.rectangle([40 * s, (size - 40) * s, (size - 40) * s, (size - 28) * s], fill=(215, 219, 226))
    draw.rectangle([40 * s, (size - 40) * s, (40 + (size - 80) * (index + 1) / count) * s, (size - 28) * s],
                   fill=(110, 115, 125))


def _counter_frames(seed):
    rng = _rng(seed, "video-counter")
    start, step = rng.randint(10, 40), rng.randint(3, 9)
    values = [start + i * step for i in range(6)]

    def render(p, variant):
        frames = []
        for i, value in enumerate(values):
            image, draw = p.canvas(512, 512, (244, 245, 247))
            p.text(draw, (256, 110), "COUNT", "latin_bold", 56, MUTED, "mm")
            p.text(draw, (256, 270), str(value), "latin_bold", 200, INK, "mm")
            _progress(draw, i, len(values), 512)
            frames.append(p.finish(image, variant))
        return frames

    return values, rng.randint(2, 4), render


def case_video_counter(seed):
    values, ask, render = _counter_frames(seed)
    times = list(range(6))
    return Case("video-counter", "video_frames",
                _times_line(times) + f"What number does the counter show at {ask} s?" + ANSWER_NUMBER, values[ask],
                "number", render, frame_times=times)


def case_video_color_change(seed):
    rng = _rng(seed, "video-color-change")
    change, times = rng.randint(2, 4), list(range(6))

    def render(p, variant):
        frames = []
        for i in times:
            s = 2
            image, draw = p.canvas(512 * s, 512 * s)
            draw_shape(draw, "circle", 256 * s, 236 * s, 140 * s, PALETTE["red" if i >= change else "blue"])
            _progress(draw, i, len(times), 512, s)
            frames.append(p.finish(image, variant, s))
        return frames

    return Case("video-color-change", "video_frames",
                _times_line(times) + "The circle is blue at first and later turns red. At what time, in seconds, is it "
                "red for the first time?" + ANSWER_NUMBER, change, "number", render, frame_times=times)


MOTION = {"right": (1, 0), "left": (-1, 0), "bottom": (0, 1), "top": (0, -1)}
MOTION_ALIASES = {"top": ["up", "upward", "upwards"], "bottom": ["down", "downward", "downwards"],
                  "left": ["leftward", "leftwards"], "right": ["rightward", "rightwards"]}


def _motion_frames(seed):
    rng = _rng(seed, "video-motion")
    direction = rng.choice(list(MOTION))
    dx, dy = MOTION[direction]

    def render(p, variant):
        frames = []
        for i in range(5):
            s = 2
            image, draw = p.canvas(512 * s, 512 * s)
            along = -170 + 340 * i / 4
            draw_shape(draw, "circle", (256 + dx * along) * s, (256 + dy * along) * s, 46 * s, PALETTE["red"])
            frames.append(p.finish(image, variant, s))
        return frames

    return direction, render


def case_video_motion(seed):
    direction, render = _motion_frames(seed)
    times = list(range(5))
    return Case("video-motion", "video_frames",
                _times_line(times) + "Toward which edge of the frame does the ball move: left, right, top or bottom? "
                "Answer with only one word.", direction, "choice", render,
                args={"options": list(MOTION), "aliases": MOTION_ALIASES}, frame_times=times)


# ---- audio (macOS say + afconvert) and real video files (ffmpeg) ---------------------------------------------------
def case_audio_digits(seed):
    rng = _rng(seed, "audio-digits")
    digits = "".join(str(d) for d in rng.sample(range(1, 10), 6))   # distinct, and no zero (it can be spoken as "oh")
    return Case("audio-digits", "audio", "Listen to the audio. Write the digits that are spoken, in order, with no "
                "spaces. Answer with only the digits.", digits, "digits", modality="audio",
                speech=", ".join(digits) + ".", needs="say")


def case_audio_sentence(seed):
    rng = _rng(seed, "audio-sentence")
    sentence = rng.choice(["The repair team cleaned the copper kettle after the evening meeting.",
                           "The night shift moved the telescope into the reading room on Friday.",
                           "Every Monday the garden society meets beside the old stone bridge."])
    return Case("audio-sentence", "audio", "Transcribe the spoken sentence. Answer with only the sentence.", sentence,
                "transcript", modality="audio", speech=sentence, needs="say", max_tokens=96)


def case_videofile_counter(seed):
    values, _, render = _counter_frames(seed)
    return Case("videofile-counter-max", "video_file",
                "The video shows a counter. What is the largest number the counter shows in the video?" + ANSWER_NUMBER,
                values[-1], "number", modality="video", needs="ffmpeg", source=render)


def case_videofile_motion(seed):
    direction, render = _motion_frames(seed)
    return Case("videofile-motion", "video_file",
                "The video shows a ball. Toward which edge of the frame does the ball move: left, right, top or bottom? "
                "Answer with only one word.", direction, "choice", modality="video", needs="ffmpeg", source=render,
                args={"options": list(MOTION), "aliases": MOTION_ALIASES})


BUILDERS = [
    case_ocr_code, case_ocr_sentence, case_ocr_paragraph, case_ocr_small, case_ocr_receipt,
    case_zh_phrase, case_zh_sentence, case_zh_notice, case_zh_table,
    case_chart_bar_read, case_chart_bar_max, case_chart_bar_sum, case_chart_axis, case_chart_line,
    case_table_cell, case_table_row_total, case_table_argmax,
    case_count_circles, case_count_red,
    case_ui_button, case_ui_toggle, case_ui_tab, case_ui_field, case_ui_error,
    case_multi_sum, case_multi_which, case_multi_diff,
    case_video_counter, case_video_color_change, case_video_motion,
    case_color_of_shape, case_color_box_word,
    case_position_corner, case_position_next_to,
    lambda seed: _resolution_table(seed, 1568, "high"), lambda seed: _resolution_table(seed, 448, "low"),
    lambda seed: _resolution_text(seed, 1568, "high"), lambda seed: _resolution_text(seed, 448, "low"),
    case_audio_digits, case_audio_sentence,
    case_videofile_counter, case_videofile_motion,
]


def build_cases(seed=1) -> list:
    """Every case of the set, with its question and expected answer (no Pillow needed)."""
    return [builder(seed) for builder in BUILDERS]


def run_order(cases) -> list:
    """Case ids in the order the suite runs them: round-robin over the categories, so the first N cover N categories."""
    by_category = {c: [case.id for case in cases if case.category == c] for c in CATEGORY_ORDER}
    order, depth = [], 0
    while any(len(ids) > depth for ids in by_category.values()):
        order += [ids[depth] for ids in by_category.values() if len(ids) > depth]
        depth += 1
    return order


# -- writing the set --------------------------------------------------------------------------------------------------
def resolve_fonts(overrides: dict) -> dict:
    paths = {}
    for role, candidates in FONT_CANDIDATES.items():
        chosen = overrides.get(role) or next((c for c in candidates if os.path.isfile(c)), None)
        if not chosen or not os.path.isfile(chosen):
            raise MediaError(f"no {role} font found (looked for {overrides.get(role) or candidates}); "
                             f"pass --font {role}=/path/to/font, or copy the media set generated on another machine")
        paths[role] = chosen
    return paths


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _file_entry(out_dir: str, name: str, **extra) -> dict:
    path = os.path.join(out_dir, name)
    return {"file": name, "bytes": os.path.getsize(path), "sha256": sha256_file(path), **extra}


def _speak(text: str, voice: str, work: str) -> bytes:
    """16 kHz mono 16-bit PCM of the spoken text."""
    aiff, wav = os.path.join(work, "speech.aiff"), os.path.join(work, "speech.wav")
    subprocess.run(["say", "-v", voice, "-o", aiff, text], check=True, capture_output=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav], check=True, capture_output=True)
    with wave.open(wav, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, 16000):
            raise MediaError(f"unexpected audio format from afconvert: {w.getparams()}")
        return w.readframes(w.getnframes())


def _write_wav(path: str, pcm: bytes, silence_ms: int):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm + bytes(2 * 16 * silence_ms))


def _encode_video(frames, path: str, work: str, hold: int = 4, fps: int = 4):
    """H.264 MP4 of the frames, each held for hold / fps seconds (so sampling at 1 fps or more sees every frame)."""
    for i, frame in enumerate(frames):
        for k in range(hold):
            frame.save(os.path.join(work, f"f{i * hold + k:04d}.png"), format="PNG", compress_level=6)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(work, "f%04d.png"),
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-threads", "1",
                    "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-movflags", "+faststart",
                    path], check=True, capture_output=True)


def _warmup_frames(p) -> list:
    frames = []
    for color in ("green", "purple"):
        image, draw = p.canvas(512, 512, (244, 245, 247))
        p.text(draw, (256, 150), "WARM-UP", "latin_bold", 64, MUTED, "mm")
        draw_shape(draw, "square", 256, 330, 90, PALETTE[color])
        frames.append(p.finish(image, 0))
    return frames


def generate(out_dir: str, seed=1, font_overrides=None, echo=print, modalities=("image", "audio", "video")) -> dict:
    """Writes the set and its manifest. modalities: which kinds to generate (the unit tests render pictures only)."""
    import PIL
    fonts = resolve_fonts(font_overrides or {})
    painter = Painter(fonts)
    cases = build_cases(seed)
    os.makedirs(out_dir, exist_ok=True)
    tools = {"say": bool(shutil.which("say") and shutil.which("afconvert")), "ffmpeg": bool(shutil.which("ffmpeg"))}
    voice = "Samantha"
    notes, listed = [], []
    # One file per modality for the suite's unrecorded warm-up request (no case uses them).
    warmup, frames = {}, _warmup_frames(painter)
    frames[0].save(os.path.join(out_dir, "warmup.png"), format="PNG", compress_level=6)
    warmup["image"] = _file_entry(out_dir, "warmup.png", width=512, height=512, type="image/png")
    if "audio" in modalities and tools["say"]:
        with tempfile.TemporaryDirectory() as work:
            pcm = _speak("This clip only warms up the audio encoder.", voice, work)
        _write_wav(os.path.join(out_dir, "warmup.wav"), pcm, 100)
        warmup["audio"] = _file_entry(out_dir, "warmup.wav", type="audio/wav")
    if "video" in modalities and tools["ffmpeg"]:
        with tempfile.TemporaryDirectory() as work:
            _encode_video(frames, os.path.join(out_dir, "warmup.mp4"), work)
        warmup["video"] = _file_entry(out_dir, "warmup.mp4", type="video/mp4")
    for case in cases:
        if case.modality not in modalities:
            notes.append(f"{case.id}: not generated ({case.modality} was not requested)")
            continue
        if case.needs and not tools[case.needs]:
            notes.append(f"{case.id}: not generated ({case.needs} is not available on this machine)")
            continue
        entry = case.meta()
        entry["variants"] = []
        for variant in range(VARIANTS):
            files = []
            if case.modality == "image":
                for index, image in enumerate(case.render(painter, variant)):
                    suffix = f".{index}" if case.frame_times or case.category == "multi_image" else ""
                    name = f"{case.id}.r{variant}{suffix}.png"
                    image.save(os.path.join(out_dir, name), format="PNG", compress_level=6)
                    files.append(_file_entry(out_dir, name, width=image.width, height=image.height, type="image/png"))
            elif case.modality == "audio":
                with tempfile.TemporaryDirectory() as work:
                    pcm = _speak(case.speech, voice, work)
                name = f"{case.id}.r{variant}.wav"
                _write_wav(os.path.join(out_dir, name), pcm, 150 * (variant + 1))
                files.append(_file_entry(out_dir, name, seconds=round(len(pcm) / 32000 + 0.15 * (variant + 1), 2),
                                         type="audio/wav"))
            elif case.modality == "video":
                frames = case.source(painter, variant)
                name = f"{case.id}.r{variant}.mp4"
                with tempfile.TemporaryDirectory() as work:
                    _encode_video(frames, os.path.join(out_dir, name), work)
                files.append(_file_entry(out_dir, name, width=frames[0].width, height=frames[0].height,
                                         seconds=float(len(frames)), frames=len(frames), type="video/mp4"))
            entry["variants"].append({"files": files})
        listed.append(entry)
        echo(f"  {case.id:26} {case.category:13} {len(entry['variants'][0]['files'])} file(s) per variant")
    manifest = {
        "schema": SCHEMA,
        "generator": {"seed": seed, "pillow": PIL.__version__, "python": platform.python_version(),
                      "platform": platform.platform(),
                      "fonts": [{"role": role, "path": path, "sha256": sha256_file(path)} for role, path in fonts.items()],
                      "speech": f"say -v {voice} + afconvert LEI16@16000 mono" if tools["say"] else None,
                      "video": "ffmpeg libx264 crf 18, 4 fps, each frame held 1 s" if tools["ffmpeg"] else None,
                      "notes": notes},
        "variants": VARIANTS,
        "warmup": warmup,
        "order": [i for i in run_order(cases) if i in {e["id"] for e in listed}],
        "cases": listed,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
        f.write("\n")
    return manifest


def load_manifest(media_dir: str) -> dict | None:
    path = os.path.join(media_dir, "manifest.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def check(media_dir: str) -> list:
    """Problems of a media directory against its manifest (missing files, wrong sizes or hashes); [] when it is intact."""
    manifest = load_manifest(media_dir)
    if manifest is None:
        return [f"no manifest.json in {media_dir}"]
    problems = []
    groups = [[{"files": list((manifest.get("warmup") or {}).values())}]] + [c["variants"] for c in manifest["cases"]]
    for variants in groups:
        for variant in variants:
            for entry in variant["files"]:
                path = os.path.join(media_dir, entry["file"])
                if not os.path.isfile(path):
                    problems.append(f"{entry['file']}: missing")
                elif os.path.getsize(path) != entry["bytes"] or sha256_file(path) != entry["sha256"]:
                    problems.append(f"{entry['file']}: differs from the manifest")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", default=DEFAULT_DIR)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--font", action="append", default=[], metavar="ROLE=PATH",
                    help=f"font file for a role ({', '.join(FONT_CANDIDATES)})")
    ap.add_argument("--check", action="store_true", help="verify out_dir against its manifest and exit")
    ap.add_argument("--list", action="store_true", help="print the cases and exit")
    args = ap.parse_args()
    if args.list:
        cases = {c.id: c for c in build_cases(args.seed)}
        for case_id in run_order(cases.values()):
            c = cases[case_id]
            print(f"{c.id:26} {c.category:13} {c.scorer:10} {c.expected!r:44} {c.question}")
        return 0
    if args.check:
        problems = check(args.out_dir)
        print("\n".join(problems) if problems else f"{args.out_dir}: intact")
        return 1 if problems else 0
    try:
        manifest = generate(args.out_dir, args.seed, dict(item.split("=", 1) for item in args.font))
    except MediaError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ImportError as e:
        print(f"error: Pillow is needed to generate the media set ({e})", file=sys.stderr)
        return 2
    files = sum(len(v["files"]) for c in manifest["cases"] for v in c["variants"])
    size = sum(f["bytes"] for c in manifest["cases"] for v in c["variants"] for f in v["files"])
    print(f"{len(manifest['cases'])} cases, {files} files, {size / 2**20:.1f} MiB in {args.out_dir}")
    for note in manifest["generator"]["notes"]:
        print("note:", note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
