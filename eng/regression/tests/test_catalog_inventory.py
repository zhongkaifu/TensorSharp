"""Source-linked guards: added configs/architectures must not vanish from coverage."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import unittest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "eng"))
from regression.configs import read_config


class CatalogInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((REPO / "config/regression/catalog.json").read_text(encoding="utf-8"))
        cls.presets = {row["id"]: row for row in cls.catalog["presets"]}
        cls.families = {row["id"]: row for row in cls.catalog["families"]}

    def test_every_config_has_one_inventory_entry(self):
        actual = {path.relative_to(REPO).as_posix() for path in (REPO / "config").rglob("*.json")
                  if "regression" not in path.relative_to(REPO / "config").parts}
        inventoried = [row["config"] for row in self.presets.values()]
        self.assertEqual(actual, set(inventoried))
        self.assertEqual(len(inventoried), len(set(inventoried)))

    def test_registered_architecture_sources_have_family_inventory(self):
        manifest = (REPO / "TensorSharp.Models/Architecture/BuiltInArchitectures.cs").read_text()
        # The manifest lists each descriptor in BuiltInArchitectures.Descriptors ("Qwen35Architecture.Descriptor,").
        classes = set(re.findall(r"(?:\w+\.)?(\w+Architecture)\.(?:Descriptor|FlashDescriptor)\b", manifest))
        self.assertTrue(classes)
        evidence = {path for family in self.families.values() for path in family["source_evidence"]}
        for architecture in classes:
            matches = list((REPO / "TensorSharp.Models").rglob(architecture + ".cs"))
            self.assertEqual(1, len(matches), architecture)
            self.assertIn(matches[0].relative_to(REPO).as_posix(), evidence, architecture)
        for embedding in ("bert", "nomic-bert", "gemma-embedding2"):
            self.assertIn(embedding, self.families)

    def test_evidence_and_references_exist(self):
        scenarios = {row["id"] for row in self.catalog["scenarios"]}
        self.assertEqual(len(scenarios), len(self.catalog["scenarios"]))
        for row in self.catalog["families"] + self.catalog["presets"] + self.catalog["scenarios"]:
            for path in row.get("source_evidence", row.get("evidence", [])):
                self.assertTrue((REPO / path).is_file(), path)
        for preset in self.presets.values():
            self.assertIn(preset["family"], self.families)
            self.assertFalse(set(preset["scenarios"]) - scenarios)
            self.assertRegex(preset["id"], r"^[A-Za-z0-9_.-]+$")

    def test_refused_backend_routes_are_not_automatically_planned(self):
        forbidden = {
            "qwen4exp": {"mlx"}, "qwen_image": {"cuda", "mlx"},
            "bert": {"cuda", "mlx", "ggml_vulkan"}, "nomic-bert": {"cuda", "mlx", "ggml_vulkan"},
            "gemma-embedding2": {"ggml_vulkan"}, "bonsai2": {"cpu", "cuda", "mlx"},
            "minimax-m3": {"cpu", "cuda", "mlx", "ggml_metal", "ggml_vulkan"},
        }
        for family, backends in forbidden.items():
            self.assertFalse(set(self.families[family]["backends"]) & backends, family)
            for preset in self.presets.values():
                if preset["family"] == family:
                    self.assertFalse(set(preset["backends"]) & backends, preset["id"])
        self.assertEqual({"cpu", "cuda", "ggml_cpu", "ggml_cuda", "ggml_metal"},
                         set(next(s for s in self.catalog["scenarios"] if s["id"] == "forced_logits_sequence")["backends"]))

    def test_family_gaps_are_explicit_and_do_not_look_configured(self):
        for family in self.families.values():
            configs = [p["id"] for p in self.presets.values() if p["family"] == family["id"]]
            self.assertEqual(sorted(configs), sorted(family["presets"]))
            if not configs:
                self.assertEqual("missing_preset", family["configuration_status"])
                self.assertTrue(family["gap_reason"])

    def test_new_model_presets_use_source_pins_and_complete_shards(self):
        additions = ["bonsai-2-27b-ptq1", "nemotron-h-8b", "nemotron-h-47b",
                     "nemotron-3-nano-omni-30b-a3b", "nemotron-3.5-lightning-30b-a3b",
                     "mistral-small-3.1-24b", "hunyuan-hy-mt2-1.8b",
                     "glm-5.2", "glm-5.3", "glm-5.3-flash", "qwen3.8-27b",
                     "lfm3-1.7b", "lfm3-omni-2b", "sophon-realtime-4b-flash", "sophon-realtime-v2-29b-q4"]
        source = "\n".join(path.read_text(encoding="utf-8") for path in
                           (REPO / "TensorAgent/src/TensorAgent.Core/Catalog").glob("ModelCatalog*.cs"))
        source += (REPO / "config/agent-qwen3.8-27b.json").read_text(encoding="utf-8")
        for name in additions:
            resolved = read_config(REPO / self.presets[name]["config"], REPO / "models", environ={})
            self.assertTrue(resolved.files, name)
            shards = []
            for spec in resolved.files:
                self.assertRegex(spec.sha256 or "", r"^[0-9a-f]{64}$")
                self.assertIn(spec.sha256, source, spec.path.name)
                self.assertTrue(spec.urls)
                for url in spec.urls:
                    self.assertRegex(url, r"^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/")
                match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", spec.path.name)
                if match and spec.option == "model":
                    shards.append(tuple(map(int, match.groups())))
            if shards:
                total = shards[0][1]
                self.assertEqual(list(range(1, total + 1)), sorted(number for number, count in shards))
                self.assertTrue(all(count == total for number, count in shards))

    def test_publisher_metadata_pins_match_new_family_presets(self):
        receipt = json.loads((REPO / "config/regression/source-pins.json").read_text(encoding="utf-8"))
        seen = set()
        pinned_by_config = defaultdict(set)
        for source in receipt["repositories"]:
            self.assertRegex(source["revision"], r"^[0-9a-f]{40}$")
            self.assertRegex(source["metadata_sha256"], r"^[0-9a-f]{64}$")
            self.assertFalse(source["gated"])
            self.assertGreater(source["metadata_bytes"], 0)
            self.assertLessEqual(source["metadata_bytes"], 2 * 1024 * 1024)
            self.assertEqual("https://huggingface.co/api/models/" + source["repository"] + "/revision/" +
                             source["revision"] + "?blobs=true", source["metadata_url"])
            preset = next(row for row in self.presets.values() if row["config"] == source["config"])
            self.assertEqual(source["architecture"], preset["family"])
            resolved = read_config(REPO / source["config"], REPO / "models", environ={})
            files = {file.path.name: file for file in resolved.files}
            pinned = pinned_by_config[source["config"]]
            shards = []
            for expected in source["files"]:
                name = Path(expected["path"]).name
                self.assertNotIn(name, pinned, source["config"])
                self.assertIn(name, files, source["config"])
                pinned.add(name)
                file = files[name]
                self.assertEqual(expected["sha256"], file.sha256)
                self.assertEqual(expected["size_bytes"], preset["file_sizes"][file.path.name])
                self.assertEqual(("https://huggingface.co/" + source["repository"] + "/resolve/" +
                                  source["revision"] + "/" + expected["path"],), file.urls)
                match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", file.path.name)
                if match:
                    shards.append(tuple(map(int, match.groups())))
            if shards:
                self.assertTrue(all(total == shards[0][1] for number, total in shards))
                self.assertEqual(list(range(1, shards[0][1] + 1)), sorted(number for number, total in shards))
            seen.add(preset["family"])
        for config, pinned in pinned_by_config.items():
            resolved = read_config(REPO / config, REPO / "models", environ={})
            self.assertEqual(pinned, {file.path.name for file in resolved.files}, config)
        self.assertEqual({"deepseek41", "muse-glimmer", "muse-spark", "minimax-m3", "qwen35", "qwen4exp"}, seen)

    def test_flash_next_iq1m_is_a_distinct_complete_quantization(self):
        preset = self.presets["qwen3.8-flash-next-iq1_m"]
        self.assertEqual("qwen4exp", preset["family"])
        self.assertEqual("moe", preset["layout"])
        self.assertNotIn("mlx", preset["backends"])
        self.assertNotIn("cuda", preset["backends"])
        root = REPO / "artifacts" / "source-only-model-root"
        resolved = read_config(REPO / preset["config"], root, environ={})
        models = [file for file in resolved.files if file.option == "model"]
        self.assertEqual(3, len(models))
        expected = [(10946618, "b0d883bb9464021f31074145af74bfc2aa2d4bf0cf506f26f6f5107f4ca6ce17"),
                    (39196009888, "bddcd79634ccddbb2e0951345c73c6ae8bd7b12594f55a2a529474701757391e"),
                    (28800138432, "05716382c280d999b81afff92b2d527fadbfd926ac225ffdc273f2d1d13331c6")]
        for number, (file, (size, digest)) in enumerate(zip(models, expected), 1):
            self.assertEqual(f"Qwen3.8-Flash-Next-UD-IQ1_M-{number:05}-of-00003.gguf", file.path.name)
            self.assertEqual(root / "Qwen3.8-Flash-Next-GGUF", file.path.parent)
            self.assertEqual(size, preset["file_sizes"][file.path.name])
            self.assertEqual(digest, file.sha256)
            self.assertFalse(file.optional)
        self.assertEqual(68007094938, sum(preset["file_sizes"][file.path.name] for file in models))
        projector, = [file for file in resolved.files if file.option == "mmproj"]
        self.assertTrue(projector.optional)
        self.assertEqual(907542944, preset["file_sizes"][projector.path.name])
        self.assertEqual("f16", resolved.options["kv-cache-dtype"])
        self.assertNotIn("spec", resolved.options)
        self.assertNotIn("draft-model", resolved.options)
        q2 = read_config(REPO / self.presets["qwen3.8-flash-next"]["config"], root, environ={})
        self.assertFalse({file.sha256 for file in models} & {file.sha256 for file in q2.files if file.option == "model"})

    def test_small_qwen35_has_complete_pinned_local_layout(self):
        preset = self.presets["qwen3.5-0.8b"]
        self.assertEqual("qwen35", preset["family"])
        self.assertEqual("dense", preset["layout"])
        self.assertEqual({"Qwen3.5-0.8B-Q8_0.gguf": 811843840,
                          "mmproj-F16.gguf": 204987232}, preset["file_sizes"])
        root = REPO / "artifacts" / "source-only-model-root"
        resolved = read_config(REPO / preset["config"], root, environ={})
        self.assertEqual({"model", "mmproj"}, {file.option for file in resolved.files})
        for file in resolved.files:
            self.assertEqual(root / "Qwen3.5-0.8B-GGUF" / file.path.name, file.path)
            self.assertEqual(file.option == "mmproj", file.optional)
        self.assertNotIn("spec", resolved.options)
        self.assertNotIn("draft-model", resolved.options)
        self.assertIn("forced_logits_sequence", preset["scenarios"])
        self.assertIn("cli_image", preset["scenarios"])
        self.assertIn("InferenceWeb.Tests/DirectCudaRealModelTests.cs", preset["source_evidence"])


if __name__ == "__main__":
    unittest.main()
