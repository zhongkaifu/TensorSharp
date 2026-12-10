"""Model-free checks for immutable modality release-profile identity."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
INVENTORY = SCRIPTS.parents[1] / "docs/validation/ggml-no-patch-2026-09-15/download-inventory-complete.json"


class ModalityProfileTests(unittest.TestCase):
    def command(self, output, baseline="b" * 64, candidate="c" * 64):
        return [sys.executable, str(SCRIPTS / "make-modality-release-profiles.py"),
                "--inventory", str(INVENTORY), "--output", str(output),
                "--baseline-sha256", baseline, "--candidate-sha256", candidate]

    def test_every_modality_profile_has_explicit_role_pin_and_cpu_absence(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "plans"
            result = subprocess.run(self.command(output), capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(len(manifest["profiles"]), 40)
            self.assertEqual(manifest["pending"], [])
            self.assertEqual(manifest["inventory_sha256"], hashlib.sha256(INVENTORY.read_bytes()).hexdigest())
            for entry in manifest["profiles"]:
                profile = json.loads(Path(entry["path"]).read_text())
                expected = "b" * 64 if profile["revision_role"] == "baseline" else "c" * 64
                self.assertEqual(profile["expected_native_sha256"], expected)
                self.assertEqual(profile["native_policy"], "absent" if profile["backend"] == "cpu" else "exact")
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            retry = subprocess.run(self.command(output), capture_output=True, text=True)
            self.assertNotEqual(retry.returncode, 0)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})

    def test_invalid_pin_fails_before_output_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            for index, bad in enumerate(("", "A" * 64, "g" * 64, "c" * 63)):
                output = Path(folder) / str(index)
                result = subprocess.run(self.command(output, candidate=bad), capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
