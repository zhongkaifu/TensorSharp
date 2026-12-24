"""Unit tests of media-eval's log readers, planner helpers and text matcher (no engine, no model, no network).

    python3 -m unittest discover -s eng/media-eval/tests -v
"""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import engines  # noqa: E402
import media_eval  # noqa: E402
import textmatch  # noqa: E402

# Lines as TensorSharp.Cli printed them for a Qwen-Image-2.1-Turbo request (paths shortened).
TS_IMAGE_LOG = """
09:55:59 info: TensorSharp.Cli[1400] Loading model qwen-image-2.1-turbo-Q5_K_S.gguf on backend GgmlMetal kvCacheDtype=auto (path=/m/t.gguf)
ggml_metal_device_init: recommendedMaxWorkingSetSize  = 40200.90 MB
Backend: GgmlMetal
Native: ggml 1.3.0 (1b7fc2e968acd728a254926a97e673ce375e0942)
09:55:59 info: TensorSharp.Cli[1401] Loaded model qwen-image-2.1-turbo-Q5_K_S.gguf architecture=qwen_image contextLength=0 kvCacheDtype=f32 elapsedMs=556.9
Qwen-Image-2.1-Turbo: 512x512, 8 steps, its own fixed sigmas, cfg 1, seed 42, 0 reference(s)
[diffusion-residency] 512x512, 0 reference(s): keep every component resident (peak 13.6 GB, budget 37.7 GB)
  Quantized: 4788 MB (4788 MB file-backed), F32: 1 MB
  [qwen21] prefix KV cache: 20 tokens, 10.0 MiB F16/F16; later steps compute only the target image
  [diffusion] qwen_image step 1/8 sigma 1 -> 0.97845 2.76s
  [diffusion] qwen_image step 2/8 sigma 0.97845 -> 0.95418 1.65s
  [diffusion] qwen_image step 3/8 sigma 0.95418 -> 0.92663 1.64s
  [diffusion] qwen_image step 4/8 sigma 0.92663 -> 0.89508 1.66s
  [diffusion] qwen_image 512x512, 20 conditioning rows, 0 reference(s): text 0.69s, vision 0.00s, VAE encode 0.00s, denoise 14.28s (1.79s/step), decode 1.48s, total 16.50s
Saved 512x512 image to /o/x.png (16.5s)
09:56:16 info: TensorSharp.Cli[1701] tensorsharp-cli completed exitCode=0
"""

TS_VIDEO_LOG = """
  [diffusion] minimax_h3 step 1/20 sigma 1 -> 0.98 7.60s
  [diffusion] minimax_h3 step 2/20 sigma 0.98 -> 0.96 4.85s
  [diffusion] minimax_h3 step 3/20 sigma 0.96 -> 0.93 4.87s
  [diffusion] minimax_h3 640x384x22, 87 conditioning rows: condition 3.10s, denoiser 1.20s, encode 0.00s, denoise 101.20s (5.06s/step), decode 6.40s, audio 0.80s, total 113.00s
"""

# Lines as sd-cli -v printed them (master-1288), progress bars with carriage returns and erase sequences.
SD_LOG = (
    "[I] flash attention auto: MTL0 -> on (Metal) --- flash_attn.cpp:95\n"
    "[V] auto-fit plan: 3 models, 3 phases, 28378.02 MiB RAM for weights --- run_plan.cpp:76\n"
    "[I] loading 397/399 tensors from /m/te.gguf --- model_loader.cpp:1319\n"
    "  |#################                                 | 129/397 -   5.72GB/s\x1b[K\r  |####| 397/397 -   6.82GB/s\x1b[K\n"
    "[I] loading tensors completed, taking 0.62s (read: 0.52s, memcpy: 0.00s, convert: 0.00s, copy_to_backend: 0.06s) --- model_loader.cpp:1586\n"
    "[I] encode_prompt completed in 996.89 ms --- executor.cpp:22\n"
    "[I] sampling started: method=euler, steps=8 --- sampling.cpp:59\n"
    "[I] loading tensors completed, taking 0.62s (read: 0.39s, memcpy: 0.00s, convert: 0.00s, copy_to_backend: 0.03s) --- model_loader.cpp:1586\n"
    "[V] qwen_image_2_1 compute buffer size: 197.65 MB(VRAM) on MTL0 (peak across 1 segment) --- execution_engine.cpp:978\n"
    "\r  |======>                                           | 1/8 -   2.10s/it - ETA 00:14\x1b[K"
    "\r  |============>                                     | 2/8 -   1.15it/s - ETA 00:08\x1b[K"
    "\r  |==================>                               | 3/8 -   1.17it/s - ETA 00:06\x1b[K"
    "\r  |==================================================| 8/8 -   1.17it/s\x1b[K\n"
    "[I] sample completed in 8.09 s --- executor.cpp:22\n"
    "[I] vae_decode completed in 826.47 ms --- executor.cpp:22\n"
    "[I] DGL execution completed in 10.51 s --- executor.cpp:22\n"
    "[I] save result image 0 to '/o/x.png' (success) --- main.cpp:481\n"
    "[I] 1/1 images saved --- main.cpp:557\n")


class TensorSharpLog(unittest.TestCase):
    def setUp(self):
        self.adapter = engines.TensorSharp({"kind": "tensorsharp", "root": "/nowhere", "backend": "ggml_metal"})

    def test_image_request(self):
        parsed = self.adapter.parse(TS_IMAGE_LOG)
        stages = parsed["stages"]
        self.assertTrue(parsed["complete"])
        self.assertEqual(stages["steps"], [2.76, 1.65, 1.64, 1.66])
        self.assertAlmostEqual(stages["load"], 0.5569)
        self.assertEqual((stages["text"], stages["vision"], stages["vae_encode"]), (0.69, 0.0, 0.0))
        self.assertEqual((stages["denoise"], stages["decode"], stages["engine_total"]), (14.28, 1.48, 16.50))
        self.assertEqual(stages["conditioning_rows"], 20)
        self.assertTrue(any(line.startswith("[diffusion-residency]") for line in parsed["placement"]))
        self.assertTrue(any("prefix KV cache" in line for line in parsed["placement"]))
        self.assertEqual(parsed["errors"], [])

    def test_video_request(self):
        stages = self.adapter.parse(TS_VIDEO_LOG)["stages"]
        self.assertEqual(stages["steps"], [7.60, 4.85, 4.87])
        self.assertEqual((stages["text"], stages["denoiser_load"], stages["denoise"]), (3.10, 1.20, 101.20))
        self.assertEqual((stages["decode"], stages["audio_decode"], stages["engine_total"]), (6.40, 0.80, 113.00))

    def test_an_unfinished_log_is_not_complete(self):
        parsed = self.adapter.parse(TS_IMAGE_LOG.split("  [diffusion] qwen_image 512x512")[0])
        self.assertFalse(parsed["complete"])

    def test_a_server_log_splits_into_its_requests(self):
        pieces = self.adapter.split_requests(TS_IMAGE_LOG + TS_IMAGE_LOG.replace("2.76s", "1.70s"))
        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0]["stages"]["steps"][0], 2.76)
        self.assertEqual(pieces[1]["stages"]["steps"][0], 1.70)

    def test_commands(self):
        files = {"dit": "/m/d.gguf", "vae": "/m/v.safetensors", "llm": "/m/l.gguf", "mmproj": "/m/p.gguf"}
        case = {"prompt": "a cat", "width": 1024, "height": 1024, "steps": 8, "cfg": 1, "images": ["/s/a.png"], "mask": "/s/m.png",
                "mask_crop": True}
        command = self.adapter.cli_job("qwen-image", "turbo", files, case, 7, "/o/x.png")["command"]
        for flag, value in (("--qwen-image-variant", "turbo"), ("--diffusion-seed", "7"), ("--image", "/s/a.png"),
                            ("--mask", "/s/m.png"), ("--backend", "ggml_metal"), ("--output", "/o/x.png")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--mask-crop", command)
        h3 = self.adapter.cli_job("h3-image", "base", {"dit": "/d", "llm": "/l", "vae": "/v"},
                                  {"prompt": "p", "width": 2048, "height": 2048, "steps": 6}, 1, "/o/y.png")["command"]
        self.assertNotIn("--cfg", h3)       # H3-Image's guidance is the model's
        self.assertEqual(h3[h3.index("--video-text-encoder") + 1], "/l")


class SdCppLog(unittest.TestCase):
    def setUp(self):
        self.adapter = engines.SdCpp({"kind": "sdcpp", "root": "/nowhere"})

    def test_image_request(self):
        parsed = self.adapter.parse(SD_LOG)
        stages = parsed["stages"]
        self.assertTrue(parsed["complete"])
        self.assertAlmostEqual(stages["text"], 0.99689)
        self.assertAlmostEqual(stages["denoise"], 8.09)
        self.assertAlmostEqual(stages["decode"], 0.82647)
        self.assertAlmostEqual(stages["engine_total"], 10.51)
        self.assertAlmostEqual(stages["load"], 1.24)
        self.assertEqual(len(stages["steps"]), 4)          # steps 1, 2, 3 and 8 are in the excerpt
        self.assertAlmostEqual(stages["steps"][0], 2.10)
        self.assertAlmostEqual(stages["steps"][1], 1 / 1.15)
        self.assertTrue(any("flash attention auto" in line for line in parsed["placement"]))

    def test_the_weight_loading_bar_is_not_a_step(self):
        stages = self.adapter.parse(SD_LOG)["stages"]
        self.assertTrue(all(value < 10 for value in stages["steps"]))

    def test_commands(self):
        files = {"dit": "/m/d.gguf", "vae": "/m/v.safetensors", "llm": "/m/l.gguf", "mmproj": "/m/p.gguf"}
        turbo = self.adapter.cli_job("qwen-image", "turbo", files, {"prompt": "p", "width": 1024, "height": 1024}, 42, "/o/x.png")["command"]
        self.assertEqual(turbo[turbo.index("--sigmas") + 1], "qwen-image-2.1-turbo")
        self.assertEqual(turbo[turbo.index("--rng") + 1], "cuda")
        base = self.adapter.cli_job("qwen-image", "base", files, {"prompt": "p", "width": 1024, "height": 1024, "steps": 40}, 42, "/o/x.png")["command"]
        self.assertEqual(len(base[base.index("--sigmas") + 1].split(",")), 41)
        edit = self.adapter.cli_job("qwen-image", "turbo", files, {"prompt": "p", "width": 1024, "height": 1024, "images": ["/a.png"]}, 1, "/o/x.png")["command"]
        self.assertEqual(edit[edit.index("--llm_vision") + 1], "/m/p.gguf")
        h3 = self.adapter.cli_job("h3-image", "base", files, {"prompt": "p", "width": 2048, "height": 2048, "steps": 6}, 1, "/o/x.png")["command"]
        self.assertEqual(h3[h3.index("--rng") + 1], "cpu")
        self.assertEqual(h3[h3.index("--sigmas") + 1], "minimax-h3-image")

    def test_a_masked_edit_is_unsupported(self):
        self.assertIsNotNone(self.adapter.supports({"mask": "/m.png"}))
        self.assertIsNone(self.adapter.supports({"prompt": "p"}))


class Schedules(unittest.TestCase):
    def test_qwen21_sigmas(self):
        sigmas = engines.qwen21_sigmas(40, 64 * 64)
        self.assertEqual(len(sigmas), 41)
        self.assertEqual(sigmas[0], 1.0)
        self.assertAlmostEqual(sigmas[-2], 0.02, places=6)
        self.assertEqual(sigmas[-1], 0.0)
        self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])))
        self.assertEqual(engines.qwen21_sigmas(1, 1024), [1.0, 0.0])

    def test_h3_video_sigmas(self):
        sigmas = engines.h3_video_sigmas(20)
        self.assertEqual(len(sigmas), 21)
        self.assertEqual(sigmas[0], 1.0)
        self.assertEqual(sigmas[-1], 0.0)
        self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])))

    def test_steady_step(self):
        self.assertEqual(engines.steady([9.0, 2.0, 4.0, 3.0]), 3.0)
        self.assertEqual(engines.steady([9.0, 2.0, 4.0]), 3.0)
        self.assertIsNone(engines.steady([9.0]))


class MachineFile(unittest.TestCase):
    def test_the_examples_load_and_name_nobodys_directories(self):
        root = os.path.join(os.path.dirname(HERE), "machines")
        examples = [f for f in os.listdir(root) if f.endswith(".example.json")]
        self.assertTrue(examples)
        for name in examples:
            stored = media_eval.read_json(os.path.join(root, name))
            self.assertIn(stored["source_arm"], stored["arms"])
            for path in [stored["models"]] + [arm["root"] for arm in stored["arms"].values()]:
                self.assertTrue(path.startswith("~/"), path)
            machine = media_eval.load_machine(os.path.join(root, name))
            self.assertEqual(machine["models"], os.path.expanduser("~/models"))
            for arm in machine["arms"].values():
                self.assertTrue(os.path.isabs(arm["root"]))
                engines.make(arm)

    def test_a_missing_file_says_what_to_copy(self):
        with self.assertRaises(SystemExit) as raised:
            media_eval.load_machine(os.path.join(HERE, "no-such-machine.json"))
        self.assertIn("copy an example", str(raised.exception))


class Planner(unittest.TestCase):
    def test_arm_rotation_is_abba_for_two_arms(self):
        order = [media_eval.rotated(["A", "B"], rep) for rep in range(4)]
        self.assertEqual(order, [["A", "B"], ["B", "A"], ["B", "A"], ["A", "B"]])

    def test_every_arm_leads_once_with_three_arms(self):
        leads = [media_eval.rotated(["A", "B", "C"], rep)[0] for rep in range(3)]
        self.assertEqual(sorted(leads), ["A", "B", "C"])

    def test_cases_files_load_and_their_suites_select_cases(self):
        cases_dir = os.path.join(os.path.dirname(HERE), "cases")
        for name in ("qwen-image.json", "h3-image.json", "h3-video.json"):
            family = media_eval.Family(os.path.join(cases_dir, name))
            for suite_name, suite in family.spec["suites"].items():
                self.assertTrue(family.select(suite["cases"]), f"{name} {suite_name}")
                for variant in suite["variants"]:
                    self.assertIn(variant, family.spec["variants"])
                self.assertIn(suite["size"], family.spec["sizes"])
            for source in family.spec.get("sources", {}).values():
                self.assertTrue(source["case"].startswith("t2i-"))
        qwen = media_eval.Family(os.path.join(cases_dir, "qwen-image.json"))
        self.assertGreaterEqual(len(qwen.select(["t2i-*"])), 12)
        self.assertEqual(qwen.cell_id("t2i-en-neon", "turbo", "std", 42), "t2i-en-neon@turbo@1024x1024@s42")

    def test_mask_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "m", "mask.png")
            box = media_eval.write_mask_png(path, 64, 32, [0.25, 0.5, 0.75, 1.0])
            self.assertEqual(box, [16, 16, 48, 32])
            self.assertEqual(media_eval.png_size(path), (64, 32))


class TextMatch(unittest.TestCase):
    def test_exact_and_similar(self):
        lines = [{"text": "PEN"}, {"text": "LATE"}, {"text": "清風茶社"}]
        scores = textmatch.ocr_scores(["OPEN LATE", ["清风茶社", "清風茶社"]], lines)
        self.assertEqual(scores["ocr_exact"], 0.5)
        self.assertAlmostEqual(scores["ocr_strings"][0]["similarity"], 0.875)
        self.assertTrue(scores["ocr_strings"][1]["exact"])
        self.assertEqual(scores["ocr_strings"][1]["matched_spelling"], "清風茶社")

    def test_case_spacing_and_punctuation_do_not_count(self):
        scores = textmatch.ocr_scores(["Take one tablet daily with food"], [{"text": "TAKE ONE TABLET"}, {"text": "daily, with food."}])
        self.assertEqual(scores["ocr_exact"], 1.0)

    def test_nothing_recognized(self):
        scores = textmatch.ocr_scores(["Q1"], [])
        self.assertEqual((scores["ocr_exact"], scores["ocr_similarity"]), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
