"""Unit tests of the multimodal suite: scorers, the case list, the media generator and the suite against a fake client.

  python3 -m unittest discover -s eng/engine-eval/tests -p 'test_multimodal.py'

No model is needed. The generator tests need Pillow and the fonts gen_media.py looks for; they skip where either is
missing (the suite itself never needs Pillow: it reads the generated set).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)

import gen_media  # noqa: E402
from evalcore import mm_scoring as sc  # noqa: E402
from evalcore import records  # noqa: E402
from evalcore.client import Reply  # noqa: E402
from evalcore.util import nonce  # noqa: E402
from suites import multimodal  # noqa: E402

try:
    import PIL  # noqa: F401
    gen_media.resolve_fonts({})
    CAN_RENDER, WHY_NOT = True, ""
except ImportError:
    CAN_RENDER, WHY_NOT = False, "Pillow is not installed"
except gen_media.MediaError as e:
    CAN_RENDER, WHY_NOT = False, str(e)


class Scorers(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(sc.edit_distance("kitten", "sitting"), 3)
        self.assertEqual(sc.edit_distance("", "abc"), 3)
        self.assertEqual(sc.edit_distance("abc", "abc"), 0)
        self.assertEqual(sc.edit_distance("图书馆", "图书室"), 1)

    def test_ocr_is_an_exact_transcription(self):
        want = "The crew met at the library in Port Ansel."
        self.assertTrue(sc.score("ocr", want, want)[0])
        self.assertTrue(sc.score("ocr", "The crew met at the\nlibrary  in Port Ansel.", want)[0], "line breaks are layout")
        self.assertTrue(sc.score("ocr", '"The crew met at the library in Port Ansel."', want)[0], "quotes around the answer")
        self.assertTrue(sc.score("ocr", "```\nThe crew met at the library in Port Ansel.\n```", want)[0], "a code fence")
        self.assertTrue(sc.score("ocr", "The crew met at the library in Port Ansel", want)[0], "the final period is not scored")
        self.assertFalse(sc.score("ocr", "the crew met at the library in port ansel.", want)[0], "case counts")
        self.assertFalse(sc.score("ocr", "The crew met at the library, in Port Ansel.", want)[0], "inner punctuation counts")
        self.assertFalse(sc.score("ocr", "The text says: The crew met at the library in Port Ansel.", want)[0])
        self.assertFalse(sc.score("ocr", "", want)[0])

    def test_ocr_chinese_ignores_spacing_and_punctuation_forms(self):
        want = "周一早上，测绘队把气压计搬进了图书馆。"
        self.assertTrue(sc.score("ocr", "周一早上,测绘队把气压计搬进了图书馆", want, zh=True)[0])
        self.assertTrue(sc.score("ocr", "周一早上， 测绘队把气压计 搬进了图书馆。", want, zh=True)[0])
        self.assertFalse(sc.score("ocr", "周一早上，测绘队把气压计搬进了阅览室。", want, zh=True)[0])
        self.assertTrue(sc.score("ocr", "借阅期限：３０天", "借阅期限:30天", zh=True)[0], "full-width forms are unified")

    def test_cer(self):
        self.assertEqual(sc.cer("abcd", "abcd"), 0.0)
        self.assertAlmostEqual(sc.cer("abxd", "abcd"), 0.25)
        self.assertEqual(sc.cer("something entirely different and far longer", "abcd"), 1.0, "clipped to 1")
        self.assertAlmostEqual(sc.cer("望海角图书室", "望海角图书馆", zh=True), 1 / 6)
        self.assertEqual(sc.cer("abcd.", "abcd"), 0.0)

    def test_text_needs_the_whole_expected_text(self):
        self.assertTrue(sc.score("text", "The code is QX7-4821-MB.", "QX7-4821-MB")[0])
        self.assertTrue(sc.score("text", "qx7-4821-mb", "QX7-4821-MB")[0], "labels and codes are case-insensitive")
        self.assertFalse(sc.score("text", "QX7-4821-MB2", "QX7-4821-MB")[0], "glued to another character")
        self.assertFalse(sc.score("text", "QX7-4821", "QX7-4821-MB")[0])
        self.assertTrue(sc.score("text", "**Upload failed after three retries**", "Upload failed after three retries")[0])
        self.assertTrue(sc.score("text", "上面写着“望海角图书馆”。", "望海角图书馆", zh=True)[0])

    def test_choice_names_exactly_one_option(self):
        colors = {"options": ["red", "green", "blue", "purple"], "aliases": {"purple": ["violet"]}}
        self.assertTrue(sc.score("choice", "Blue.", "blue", **colors)[0])
        self.assertTrue(sc.score("choice", "The triangle is blue", "blue", **colors)[0])
        self.assertTrue(sc.score("choice", "violet", "purple", **colors)[0], "an alias is the same option")
        self.assertFalse(sc.score("choice", "blue or green", "blue", **colors)[0], "two options named")
        self.assertFalse(sc.score("choice", "red", "blue", **colors)[0])
        self.assertFalse(sc.score("choice", "bluish", "blue", **colors)[0], "whole words only")
        self.assertFalse(sc.score("choice", "", "blue", **colors)[0])
        switch = {"options": ["on", "off"]}
        self.assertTrue(sc.score("choice", "On", "on", **switch)[0])
        self.assertFalse(sc.score("choice", "confirmation", "on", **switch)[0], "'on' inside a word is not the option")
        self.assertFalse(sc.score("choice", "It is on, not off.", "on", **switch)[0])
        labels = {"options": ["Save changes", "Cancel", "Export report"]}
        self.assertTrue(sc.score("choice", "export report", "Export report", **labels)[0])
        self.assertFalse(sc.score("choice", "Save changes, Cancel, Export report", "Export report", **labels)[0],
                         "a list of every candidate is not an answer")

    def test_choice_chinese_weekdays(self):
        days = ["一", "二", "三", "四", "五", "六", "日"]
        args = {"options": ["星期" + d for d in days], "aliases": {"星期" + d: ["周" + d, "礼拜" + d] for d in days}}
        self.assertTrue(sc.score("choice", "每周四", "星期四", **args)[0])
        self.assertTrue(sc.score("choice", "星期四。", "星期四", **args)[0])
        self.assertFalse(sc.score("choice", "周四或周五", "星期四", **args)[0])
        self.assertFalse(sc.score("choice", "周五", "星期四", **args)[0])

    def test_number_reads_the_last_standalone_number(self):
        self.assertTrue(sc.score("number", "93", 93)[0])
        self.assertTrue(sc.score("number", "The value is 93.", 93)[0])
        self.assertTrue(sc.score("number", "23 + 93 = 116", 116)[0])
        self.assertFalse(sc.score("number", "116 (23 + 93)", 116)[0], "the last number is what is scored")
        self.assertTrue(sc.score("number", "1,240", 1240)[0], "thousands separator")
        self.assertTrue(sc.score("number", "Q3 is 47", 47)[0])
        self.assertFalse(sc.score("number", "Q3", 3)[0], "a digit glued to a letter is not a number")
        self.assertTrue(sc.score("number", "24.35", 24.35)[0])
        self.assertFalse(sc.score("number", "24.3", 24.35)[0])
        self.assertTrue(sc.score("number", "９３", 93)[0], "full-width digits")
        self.assertTrue(sc.score("number", "19个", 19)[0])
        self.assertTrue(sc.score("number", "Five", 5)[0], "a number word when there are no digits")
        self.assertTrue(sc.score("number", "七", 7)[0])
        self.assertTrue(sc.score("number", "十二个", 12)[0])
        self.assertTrue(sc.score("number", "二十", 20)[0])
        self.assertFalse(sc.score("number", "several", 5)[0])
        self.assertEqual(sc.numbers("a 3, then 12.5 and -4; 1,000"), [3.0, 12.5, -4.0, 1000.0])

    def test_digits_and_transcript(self):
        self.assertTrue(sc.score("digits", "936524", "936524")[0])
        self.assertTrue(sc.score("digits", "9 3 6 5 2 4.", "936524")[0])
        self.assertTrue(sc.score("digits", "nine, three, six, five, two, four", "936524")[0])
        self.assertFalse(sc.score("digits", "93652", "936524")[0])
        want = "The repair team cleaned the copper kettle after the evening meeting."
        self.assertTrue(sc.score("transcript", "the repair team cleaned the copper kettle after the evening meeting", want)[0])
        self.assertFalse(sc.score("transcript", "The repair team cleaned the kettle after the evening meeting.", want)[0])

    def test_unknown_scorer(self):
        with self.assertRaises(ValueError):
            sc.score("nope", "a", "a")


class CaseList(unittest.TestCase):
    def setUp(self):
        self.cases = gen_media.build_cases(1)

    def test_coverage(self):
        ids = [c.id for c in self.cases]
        self.assertGreaterEqual(len(ids), 30)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(c.category in gen_media.CATEGORY_ORDER for c in self.cases))
        self.assertEqual({c.category for c in self.cases}, set(gen_media.CATEGORY_ORDER))
        self.assertGreaterEqual(sum(1 for c in self.cases if c.lang == "zh"), 4)
        for c in self.cases:
            self.assertTrue(c.question and c.expected not in (None, ""), c.id)
            self.assertIn(c.scorer, sc.SCORERS, c.id)

    def test_the_expected_answer_passes_its_own_scorer(self):
        for c in self.cases:
            self.assertTrue(sc.score(c.scorer, str(c.expected), c.expected, **c.args)[0], c.id)
            self.assertFalse(sc.score(c.scorer, "", c.expected, **c.args)[0], c.id)
            if c.scorer == "choice":
                self.assertIn(c.expected, c.args["options"], c.id)
                self.assertFalse(sc.score(c.scorer, ", ".join(c.args["options"]), c.expected, **c.args)[0], c.id)

    def test_content_follows_the_seed(self):
        again = gen_media.build_cases(1)
        self.assertEqual([c.meta() for c in self.cases], [c.meta() for c in again])
        other = gen_media.build_cases(2)
        self.assertNotEqual([c.expected for c in self.cases], [c.expected for c in other])

    def test_run_order_cycles_through_the_categories(self):
        order = gen_media.run_order(self.cases)
        self.assertEqual(sorted(order), sorted(c.id for c in self.cases))
        by_id = {c.id: c for c in self.cases}
        self.assertEqual(len({by_id[i].category for i in order[:8]}), 8)

    def test_frame_cases_state_their_times(self):
        for c in self.cases:
            if c.frame_times:
                self.assertIn(f"{c.frame_times[-1]} s", c.question, c.id)


@unittest.skipUnless(CAN_RENDER, WHY_NOT)
class Generator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.a, cls.b = os.path.join(cls.tmp.name, "a"), os.path.join(cls.tmp.name, "b")
        quiet = lambda *_: None  # noqa: E731
        cls.first = gen_media.generate(cls.a, 1, echo=quiet, modalities=("image",))
        cls.second = gen_media.generate(cls.b, 1, echo=quiet, modalities=("image",))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def hashes(manifest):
        return {f["file"]: f["sha256"] for c in manifest["cases"] for v in c["variants"] for f in v["files"]}

    def test_two_runs_give_identical_files(self):
        self.assertEqual(self.hashes(self.first), self.hashes(self.second))
        self.assertEqual(self.first["warmup"]["image"]["sha256"], self.second["warmup"]["image"]["sha256"])

    def test_every_case_has_three_different_variants(self):
        self.assertGreaterEqual(len(self.first["cases"]), 30)
        for case in self.first["cases"]:
            self.assertEqual(len(case["variants"]), 3, case["id"])
            self.assertEqual(len({tuple(f["sha256"] for f in v["files"]) for v in case["variants"]}), 3, case["id"])
            counts = {len(v["files"]) for v in case["variants"]}
            self.assertEqual(len(counts), 1, case["id"])
            for variant in case["variants"]:
                for entry in variant["files"]:
                    path = os.path.join(self.a, entry["file"])
                    self.assertEqual(os.path.getsize(path), entry["bytes"], entry["file"])
                    self.assertGreater(entry["width"], 0)
            if case.get("frame_times_s"):
                self.assertEqual(counts, {len(case["frame_times_s"])}, case["id"])

    def test_manifest(self):
        m = self.first
        self.assertEqual(m["schema"], gen_media.SCHEMA)
        self.assertEqual(sorted(m["order"]), sorted(c["id"] for c in m["cases"]))
        self.assertEqual({f["role"] for f in m["generator"]["fonts"]}, set(gen_media.FONT_CANDIDATES))
        self.assertTrue(all(len(f["sha256"]) == 64 for f in m["generator"]["fonts"]))
        self.assertTrue(any("audio" in note for note in m["generator"]["notes"]), "skipped modalities are noted")
        self.assertEqual(gen_media.load_manifest(self.a)["order"], m["order"])

    def test_check_finds_a_changed_file(self):
        self.assertEqual(gen_media.check(self.b), [])
        name = self.second["cases"][0]["variants"][0]["files"][0]["file"]
        with open(os.path.join(self.b, name), "ab") as f:
            f.write(b"x")
        self.assertEqual(gen_media.check(self.b), [f"{name}: differs from the manifest"])

    def test_a_missing_glyph_stops_the_run(self):
        painter = gen_media.Painter(gen_media.resolve_fonts({}))
        with self.assertRaises(gen_media.MediaError):
            painter.check("mono", "望")
        painter.check("cjk", "望海角图书馆")
        painter.check("latin", "Port Ansel 123")


# -- the suite against a fake client ----------------------------------------------------------------------------------
class FakeClient:
    """Answers from a table {question: answer}; a media request reports 40 + 258 prompt tokens per media part."""

    def __init__(self, answers, fail=()):
        self.answers, self.fail, self.calls = answers, set(fail), []

    def chat(self, messages, max_tokens=256, **kwargs):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, **kwargs})
        content = messages[0]["content"]
        text = content[-1]["text"]
        question = text.split("\n", 1)[1]
        media = len(content) - 1
        reply = Reply()
        reply.t_start, reply.t_first, reply.t_last, reply.t_end = 0.0, 0.1 + 0.2 * media, 0.3 + 0.2 * media, 0.4 + 0.2 * media
        reply.request_sha256 = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        if media and question in self.fail:
            reply.error = "HTTP 500: boom"
            return reply
        reply.usage = {"prompt_tokens": 40 + 258 * media, "completion_tokens": 3}
        reply.text = self.answers.get(question, "") if media else "x"
        reply.finish = "stop"
        return reply


class FakeContext:
    def __init__(self, out, media_dir, client, profile=None, capabilities=("vision", "audio", "video"), scenarios=()):
        self.args = types.SimpleNamespace(media_dir=media_dir)
        self.rec = records.Recorder(out, {"machine": "test", "engine": "fake", "variant": "plain", "backend": "none",
                                          "model": "m", "profile": "quick", "run_id": str(id(self))},
                                    echo=lambda *_: None)
        self.client, self.profile, self.capabilities, self.scenarios = client, profile or {}, capabilities, scenarios

    def p(self, key, default=None):
        return self.profile.get(key, default)

    def want(self, scenario):
        return not self.scenarios or scenario in self.scenarios

    def capable(self, feature):
        return feature in self.capabilities


def write_fake_set(directory):
    """A media set with arbitrary bytes for files: the suite never decodes them."""
    os.makedirs(directory, exist_ok=True)

    def entry(name, kind, payload):
        with open(os.path.join(directory, name), "wb") as f:
            f.write(payload)
        return {"file": name, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "type": kind}

    def case(case_id, category, question, expected, scorer, kind="image/png", files=1, modality="image", **args):
        ext = kind.split("/")[1]
        return {"id": case_id, "category": category, "lang": "en", "modality": modality, "question": question,
                "expected": expected, "scorer": scorer, "args": args, "max_tokens": 64,
                "variants": [{"files": [entry(f"{case_id}.r{r}.{i}.{ext}", kind, f"{case_id}/{r}/{i}".encode())
                                        for i in range(files)]} for r in range(3)]}

    cases = [case("ocr-a", "ocr", "Transcribe.", "Hello there.", "ocr"),
             case("chart-a", "chart", "Value of B?", 42, "number"),
             case("multi-a", "multi_image", "Sum?", 7, "number", files=2),
             case("audio-a", "audio", "Digits?", "123", "digits", kind="audio/wav", modality="audio")]
    manifest = {"schema": 1, "generator": {"notes": []}, "variants": 3, "order": [c["id"] for c in cases], "cases": cases,
                "warmup": {"image": entry("warmup.png", "image/png", b"warm")}}
    with open(os.path.join(directory, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return manifest


def rows(path, kind=None):
    return [r for r in records.read_rows(path) if kind is None or r["kind"] == kind]


class Suite(unittest.TestCase):
    ANSWERS = {"Transcribe.": "Hello there", "Value of B?": "41", "Sum?": "The sum is 7.", "Digits?": "1 2 3"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.media = os.path.join(self.tmp.name, "media")
        self.manifest = write_fake_set(self.media)
        self.out = os.path.join(self.tmp.name, "out.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def run_suite(self, client=None, **kwargs):
        client = client or FakeClient(self.ANSWERS)
        ctx = FakeContext(self.out, kwargs.pop("media_dir", self.media), client, **kwargs)
        multimodal.run(ctx)
        ctx.rec.close()
        return client

    def test_request_shape(self):
        case = self.manifest["cases"][2]
        entries = case["variants"][1]["files"]
        parts = [multimodal.media_part(e, multimodal.read_media(self.media, e)) for e in entries]
        messages, twin = multimodal.build_messages(case, parts, "abc")
        content = messages[0]["content"]
        self.assertEqual([p["type"] for p in content], ["image_url", "image_url", "text"], "media first, then the text")
        self.assertEqual(content[-1]["text"], "[abc]\nSum?")
        for part, e in zip(content, entries):
            prefix, encoded = part["image_url"]["url"].split(",", 1)
            self.assertEqual(prefix, "data:image/png;base64")
            self.assertEqual(hashlib.sha256(base64.b64decode(encoded)).hexdigest(), e["sha256"])
        self.assertEqual(twin, [{"role": "user", "content": [content[-1]]}], "the twin is the same text without media")
        audio = multimodal.media_part({"type": "audio/wav"}, b"RIFF")
        self.assertEqual(audio, {"type": "input_audio", "input_audio": {"data": base64.b64encode(b"RIFF").decode(), "format": "wav"}})
        video = multimodal.media_part({"type": "video/mp4"}, b"mp4")
        self.assertEqual(video["type"], "video_url")
        self.assertTrue(video["video_url"]["url"].startswith("data:video/mp4;base64,"))

    def test_run_scores_and_measures(self):
        client = self.run_suite(profile={"multimodal.repeats": 2})
        asked = [c for c in client.calls if c["max_tokens"] != 16]
        self.assertEqual(len(client.calls) - len(asked), 1, "one warm-up for images; none for audio without a warm-up file")
        self.assertTrue(all(c["cache"] is False for c in client.calls))
        self.assertEqual(len(asked), 4 * 2 * 2, "a twin and a media request per case and repeat")
        first = asked[1]["messages"][0]["content"][-1]["text"]
        self.assertEqual(first, f"[{nonce('multimodal', 'ocr-a', 0)}]\nTranscribe.")
        self.assertEqual(asked[0]["max_tokens"], 1)
        samples = {(r["case"], r["repeat"]): r for r in rows(self.out, "sample")}
        self.assertEqual(len(samples), 8)
        self.assertTrue(samples[("ocr-a", 0)]["ok"])
        self.assertEqual(samples[("ocr-a", 0)]["cer"], 0.0)
        self.assertFalse(samples[("chart-a", 0)]["ok"])
        self.assertEqual(samples[("multi-a", 1)]["media_tokens"], 516)
        self.assertEqual(samples[("multi-a", 1)]["media_tokens_per_item"], 258)
        self.assertEqual([m["file"] for m in samples[("multi-a", 1)]["media"]], ["multi-a.r1.0.png", "multi-a.r1.1.png"])
        self.assertEqual(len(samples[("multi-a", 1)]["media"][0]["sha256"]), 64)
        self.assertAlmostEqual(samples[("multi-a", 0)]["media_ttft_extra_s"], 0.4)
        metrics = {(r["scenario"], r["case"], r["metric"]): r for r in rows(self.out, "metric")}
        self.assertEqual(metrics[("ocr", "ocr-a", "accuracy")]["passed"], 2)
        self.assertEqual(metrics[("chart", "chart-a", "accuracy")]["value"], 0.0)
        self.assertEqual(metrics[("multi_image", "multi-a", "image_tokens_per_image")]["value"], 258)
        self.assertEqual(metrics[("audio", "audio-a", "audio_tokens")]["value"], 258)
        self.assertEqual((metrics[("summary", "all", "accuracy")]["passed"], metrics[("summary", "all", "accuracy")]["n"]), (6, 8))
        self.assertEqual(metrics[("summary", "ocr", "cer")]["value"], 0.0)
        self.assertNotIn(("summary", "chart", "cer"), metrics)
        cells = {(r["scenario"], r["case"]): r["status"] for r in rows(self.out, "cell")}
        self.assertEqual(cells[("ocr", "ocr-a")], "ok")
        self.assertEqual(cells[("summary", "all")], "ok")

    def test_case_limit_and_capabilities(self):
        client = self.run_suite(profile={"multimodal.cases": 2})
        self.assertEqual({r["case"] for r in rows(self.out, "sample")}, {"ocr-a", "chart-a"})
        os.remove(self.out)
        self.run_suite(capabilities=("vision",))
        cells = {(r["scenario"], r["case"]): r for r in rows(self.out, "cell")}
        self.assertEqual(cells[("audio", "audio-a")]["status"], "skipped")
        self.assertIn("audio", cells[("audio", "audio-a")]["reason"])
        self.assertEqual(cells[("ocr", "ocr-a")]["status"], "ok")
        self.assertTrue(client.calls)

    def test_missing_media_set_skips_every_case(self):
        client = self.run_suite(media_dir=os.path.join(self.tmp.name, "nowhere"), profile={"multimodal.cases": 5})
        self.assertEqual(client.calls, [])
        cells = rows(self.out, "cell")
        self.assertEqual(len(cells), 5)
        self.assertTrue(all(c["status"] == "skipped" and c["reason"] == multimodal.NO_MEDIA for c in cells))

    def test_a_changed_file_or_a_request_error_fails_the_cell(self):
        with open(os.path.join(self.media, "ocr-a.r0.0.png"), "ab") as f:
            f.write(b"!")
        self.run_suite(client=FakeClient(self.ANSWERS, fail={"Sum?"}))
        cells = {(r["scenario"], r["case"]): r for r in rows(self.out, "cell")}
        self.assertEqual(cells[("ocr", "ocr-a")]["status"], "failed")
        self.assertIn("differs from the manifest", cells[("ocr", "ocr-a")]["reason"])
        self.assertEqual(cells[("multi_image", "multi-a")]["status"], "failed")
        self.assertIn("HTTP 500", cells[("multi_image", "multi-a")]["reason"])
        self.assertEqual(cells[("chart", "chart-a")]["status"], "ok")
        accuracy = [r for r in rows(self.out, "metric") if r["scenario"] == "summary" and r["case"] == "all"
                    and r["metric"] == "accuracy"][0]
        self.assertEqual((accuracy["passed"], accuracy["n"], accuracy["failed"]), (1, 4, 2))

    def test_a_rerun_skips_measured_cells_and_keeps_the_summary_whole(self):
        self.run_suite(scenarios=("ocr", "chart"))
        self.assertEqual({r["case"] for r in rows(self.out, "sample")}, {"ocr-a", "chart-a"})
        self.assertFalse([r for r in rows(self.out, "cell") if r["scenario"] == "summary"], "a filtered run writes no summary")
        client = self.run_suite()
        asked = {c["messages"][0]["content"][-1]["text"].split("\n", 1)[1] for c in client.calls if c["max_tokens"] != 16}
        self.assertEqual(asked, {"Sum?", "Digits?"}, "the measured cells are not asked again")
        accuracy = [r for r in rows(self.out, "metric") if r["scenario"] == "summary" and r["case"] == "all"
                    and r["metric"] == "accuracy"][-1]
        self.assertEqual((accuracy["passed"], accuracy["n"]), (3, 4), "the summary covers the earlier run's samples too")


if __name__ == "__main__":
    unittest.main()
