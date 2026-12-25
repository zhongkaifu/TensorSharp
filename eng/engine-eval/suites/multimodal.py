"""Suite `multimodal`: questions about pictures, frame sequences, audio clips and video files whose answers are known.

The media set comes from gen_media.py (generated once, copied to every machine; see its docstring), so every engine on
every machine is sent the same bytes: each sample row stores the SHA-256 of the files it sent. Categories (= scenarios):

  ocr           English text: a code on a label, a sentence, a paragraph, small print, the total of a receipt
  chinese       Chinese text: a phrase, a sentence, a notice (which weekday), a table cell
  chart         bar charts (read a bar, the tallest bar, the sum of two bars, a bar read from the axis), a line chart
  table         a cell, a row total, the row with the largest value
  count         circles among other shapes, red shapes among other colors
  color         the color of a named shape, the background of the box with a given word
  position      the shape in a named corner, the shape next to another
  ui            a settings window: the filled button, a toggle's state, the selected tab, a field's value, the error banner
  multi_image   two or three images in one message: the sum of two numbers, which image shows X, what changed
  video_frames  4-6 frames sent as images after a line that states each frame's time: a counter's value at a time,
                when a circle turns red, where a ball moves
  resolution    the same table and the same sentence at 1568 px and at 448 px (two cases each: the resolution effect)
  audio         spoken digits and a spoken sentence, as an OpenAI `input_audio` part (16 kHz mono WAV)
  video_file    the counter and the ball as H.264 MP4 files in a `video_url` part: each engine's own frame sampling

One request per case and repeat: the media parts first, then one text part whose first line is a unique tag and whose
rest is the question. Each repeat uses another variant of the case's media (same answer, different bytes), so a repeat
never hits an engine's media cache. Before it, a text-only twin of the request (same text, no media, 1 output token)
gives the token count of the text alone.

Metrics per case cell: accuracy (passed / repeats), ttft_s (the media request: encoding the media and processing its
tokens are in it), image_tokens_per_image = (prompt_tokens - the twin's prompt_tokens) / images (the template's markers
around an image count as that image's tokens); audio_tokens and video_tokens likewise per clip. Scenario `summary` has
the same over every case (`all`) and per category, plus cer (character error rate, lower is better) over the
transcription cases and media_ttft_extra_s (ttft_s minus the twin's ttft_s). Scorers: evalcore/mm_scoring.py.

Knobs: multimodal.cases (0 = every case, N = the first N of the manifest's order, which cycles through the categories),
multimodal.repeats (1 .. 3). Needs ctx.capable("vision") for pictures and frames, "audio" for audio, "video" for files.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os

from evalcore import mm_scoring, records
from evalcore.util import nonce

NAME = "multimodal"
HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDS = {"image": "vision", "audio": "audio", "video": "video"}
TOKEN_METRIC = {"image": "image_tokens_per_image", "audio": "audio_tokens", "video": "video_tokens"}
NO_MEDIA = "media set not generated: run gen_media.py or sync media/"


def media_dir(ctx) -> str | None:
    """The directory that holds manifest.json: --media-dir, <harness>/media, or media/ beside the results file."""
    explicit = getattr(ctx.args, "media_dir", None)
    candidates = [explicit] if explicit else [os.path.join(HARNESS, "media"),
                                              os.path.join(os.path.dirname(os.path.abspath(ctx.rec.path)), "media")]
    return next((c for c in candidates if c and os.path.isfile(os.path.join(c, "manifest.json"))), None)


def select(order, limit: int) -> list:
    return list(order) if not limit or limit <= 0 else list(order)[:limit]


def read_media(directory: str, entry: dict) -> bytes:
    """The file's bytes, checked against the manifest (a file that differs would not be the same test)."""
    with open(os.path.join(directory, entry["file"]), "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"{entry['file']} differs from the manifest (regenerate or re-sync the media set)")
    return data


def media_part(entry: dict, data: bytes) -> dict:
    encoded = base64.b64encode(data).decode("ascii")
    kind = entry.get("type", "image/png")
    if kind.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{encoded}"}}
    if kind.startswith("audio/"):
        return {"type": "input_audio", "input_audio": {"data": encoded, "format": kind.split("/", 1)[1]}}
    if kind.startswith("video/"):
        return {"type": "video_url", "video_url": {"url": f"data:{kind};base64,{encoded}"}}
    raise ValueError(f"unsupported media type {kind}")


def build_messages(case: dict, parts: list, tag: str) -> tuple:
    """(the request's messages, its text-only twin's messages): the media parts first, then the tagged question."""
    text = {"type": "text", "text": f"[{tag}]\n{case['question']}"}
    return ([{"role": "user", "content": list(parts) + [text]}], [{"role": "user", "content": [text]}])


def prior_samples(ctx) -> dict:
    """Samples an earlier run of the same identity stored, by (scenario, case): the summary of a resumed run covers
    them. Only the rows of the last run that measured a cell are kept."""
    wanted = tuple(ctx.rec.identity.get(k) for k in records.IDENTITY)
    found, owner = {}, {}
    for row in records.read_rows(ctx.rec.path):
        if row.get("kind") != "sample" or row.get("suite") != NAME or tuple(row.get(k) for k in records.IDENTITY) != wanted:
            continue
        key = (row.get("scenario"), row.get("case"))
        if owner.get(key) != row.get("run_id"):
            owner[key], found[key] = row.get("run_id"), []
        found[key].append(row)
    return found


def run(ctx):
    rec = ctx.rec
    limit = int(ctx.p("multimodal.cases", 0) or 0)
    directory = media_dir(ctx)
    if directory is None:
        import gen_media   # the case list needs no Pillow
        cases = {c.id: c for c in gen_media.build_cases()}
        for case_id in select(gen_media.run_order(cases.values()), limit):
            category = cases[case_id].category
            if ctx.want(category) and not rec.done(NAME, category, case_id):
                rec.skip(NAME, category, case_id, NO_MEDIA)
        return
    with open(os.path.join(directory, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    cases = {c["id"]: c for c in manifest["cases"]}
    for note in manifest.get("generator", {}).get("notes", []):
        rec.note(f"media set: {note}", suite=NAME)
    repeats = max(1, min(int(ctx.p("multimodal.repeats", 1)), int(manifest.get("variants", 1))))
    selected = [cases[i] for i in select(manifest["order"], limit) if i in cases]
    earlier = prior_samples(ctx)
    results, measured, warmed = {}, 0, set()
    for case in selected:
        category, case_id, modality = case["category"], case["id"], case.get("modality", "image")
        if not ctx.want(category):
            continue
        if rec.done(NAME, category, case_id):
            results[case_id] = earlier.get((category, case_id), [])
            continue
        if not ctx.capable(NEEDS[modality]):
            rec.skip(NAME, category, case_id, f"the model spec or the engine spec does not declare `{NEEDS[modality]}`")
            continue
        if modality not in warmed:
            warm_up(ctx, directory, manifest, modality)
            warmed.add(modality)
        results[case_id] = run_case(ctx, directory, case, repeats)
        measured += 1
    if ctx.want("summary") and (measured or not rec.done(NAME, "summary", "all")):
        summarize(ctx, selected, results)


def warm_up(ctx, directory: str, manifest: dict, modality: str):
    """One unrecorded request per modality with the set's warm-up file: the first media request of a server builds the
    encoder's graphs, which no measured cell should pay."""
    entry = (manifest.get("warmup") or {}).get(modality)
    if not entry:
        return
    try:
        part = media_part(entry, read_media(directory, entry))
    except (OSError, ValueError):
        return
    question = {"type": "text", "text": f"[{nonce('multimodal', 'warmup', modality)}]\nDescribe this in one short sentence."}
    ctx.client.chat([{"role": "user", "content": [part, question]}], max_tokens=16, cache=False)


def run_case(ctx, directory: str, case: dict, repeats: int) -> list:
    rec = ctx.rec
    category, case_id, modality = case["category"], case["id"], case.get("modality", "image")
    samples = []
    for repeat in range(repeats):
        entries = case["variants"][repeat]["files"]
        tag = nonce("multimodal", case_id, repeat)
        try:
            parts = [media_part(entry, read_media(directory, entry)) for entry in entries]
        except (OSError, ValueError) as e:
            samples.append(rec.sample(NAME, category, case_id, repeat=repeat, ok=False, why=str(e), error=str(e)))
            continue
        messages, twin_messages = build_messages(case, parts, tag)
        twin = ctx.client.chat(twin_messages, max_tokens=1, cache=False)
        reply = ctx.client.chat(messages, max_tokens=int(case.get("max_tokens", 64)), cache=False)
        fields = reply.row(keep_text=False)
        ok, why = (False, reply.error) if not reply.ok else mm_scoring.score(
            case["scorer"], reply.text, case["expected"], **case.get("args", {}))
        media_tokens = None
        if reply.ok and twin.ok and reply.prompt_tokens is not None and twin.prompt_tokens is not None:
            media_tokens = reply.prompt_tokens - twin.prompt_tokens
        fields.update(
            repeat=repeat, ok=bool(ok), why=why, answer=reply.text, expected=case["expected"], scorer=case["scorer"],
            modality=modality,
            media=[{k: e[k] for k in ("file", "sha256", "width", "height", "seconds") if k in e} for e in entries],
            media_items=len(entries), text_prompt_tokens=twin.prompt_tokens if twin.ok else None,
            text_ttft_s=twin.ttft_s if twin.ok else None, twin_error=twin.error, media_tokens=media_tokens,
            media_tokens_per_item=media_tokens / len(entries) if media_tokens is not None else None,
            media_ttft_extra_s=(reply.ttft_s - twin.ttft_s) if reply.ttft_s and twin.ttft_s else None)
        if case["scorer"] == "ocr" and reply.ok:
            fields["cer"] = mm_scoring.cer(reply.text, case["expected"], zh=bool(case.get("args", {}).get("zh")))
        samples.append(rec.sample(NAME, category, case_id, **fields))
    good = [s for s in samples if not s.get("error")]
    errors = len(samples) - len(good)
    rec.score(NAME, category, case_id, "accuracy", sum(1 for s in good if s["ok"]), len(samples), failed=errors)
    rec.metric(NAME, category, case_id, "ttft_s", [s["ttft_s"] for s in good], unit="s", better="lower", failed=errors)
    rec.metric(NAME, category, case_id, TOKEN_METRIC[modality], [s["media_tokens_per_item"] for s in good
                                                                 if s.get("media_tokens_per_item") is not None],
               unit="tokens")
    if errors:
        rec.fail(NAME, category, case_id, next(s["error"] for s in samples if s.get("error")))
    else:
        rec.end(NAME, category, case_id)
    return samples


def summarize(ctx, selected, results):
    """Scenario `summary`: every scored item of the selected cases (`all`) and of each category."""
    rec = ctx.rec
    groups = {"all": []}
    for case in selected:
        for sample in results.get(case["id"], []):
            item = dict(sample, category=case["category"], modality=case.get("modality", "image"))
            groups["all"].append(item)
            groups.setdefault(case["category"], []).append(item)
    for name, items in groups.items():
        if not items:
            continue
        good = [s for s in items if not s.get("error")]
        errors = len(items) - len(good)
        rec.score(NAME, "summary", name, "accuracy", sum(1 for s in good if s.get("ok")), len(items), failed=errors,
                  cases=len({s["case"] for s in items}))
        rec.metric(NAME, "summary", name, "ttft_s", [s.get("ttft_s") for s in good if s.get("ttft_s") is not None],
                   unit="s", better="lower", failed=errors)
        extra = [s["media_ttft_extra_s"] for s in good if s.get("media_ttft_extra_s") is not None]
        if extra:
            rec.metric(NAME, "summary", name, "media_ttft_extra_s", extra, unit="s", better="lower")
        for modality, metric in TOKEN_METRIC.items():
            tokens = [s["media_tokens_per_item"] for s in good
                      if s.get("modality") == modality and s.get("media_tokens_per_item") is not None]
            if tokens:
                rec.metric(NAME, "summary", name, metric, tokens, unit="tokens")
        rates = [s["cer"] for s in good if s.get("cer") is not None]
        if rates:
            rec.metric(NAME, "summary", name, "cer", rates, unit="fraction", better="lower",
                       mean=sum(rates) / len(rates))
        rec.end(NAME, "summary", name)
