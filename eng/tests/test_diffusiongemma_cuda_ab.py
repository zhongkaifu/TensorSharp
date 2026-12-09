"""CPU-only contracts for the CUDA A/B runner's acceptance gate."""
import importlib.util
from pathlib import Path
import unittest


module = Path(__file__).resolve().parents[1] / "validation" / "diffusiongemma-cuda-ab.py"
spec = importlib.util.spec_from_file_location("diffusion_ab", module)
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def row(lane, ms=20, thermal=0, content="answer", usage=None):
    return dict(prompt=0, lane=lane, ms=ms, thermal_delta_us=thermal, text=content,
                reasoning=None, finish="stop", usage=usage or {"completion_tokens": 2})


class AcceptanceTests(unittest.TestCase):
    def test_matching_requests_report_a_median(self):
        result = ab.summarize([row("main", 20), row("main", 24), row("trial", 25)], ["main", "trial"], 1)
        self.assertEqual(result["median_ms"], {"main": 22, "trial": 25})

    def test_even_one_throttled_request_invalidates_comparison(self):
        result = ab.summarize([row("main"), row("trial", thermal=102)], ["main", "trial"], 1)
        self.assertEqual(result["thermal_throttled_requests"], 1)
        self.assertIsNone(result["median_ms"])

    def test_different_text_or_token_counts_invalidates_comparison(self):
        for mismatch in (row("trial", content="different"), row("trial", usage={"completion_tokens": 3})):
            with self.subTest(mismatch=mismatch):
                result = ab.summarize([row("main"), mismatch], ["main", "trial"], 1)
                self.assertEqual(result["exact_output_parity_by_prompt"], [False])
                self.assertIsNone(result["median_ms"])

    def test_thermal_counter_rejects_reset_and_counts_both_limits(self):
        self.assertEqual(ab.thermal_delta(dict(sw_us=10, hw_us=2), dict(sw_us=14, hw_us=3)), 5)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            ab.thermal_delta(dict(sw_us=10, hw_us=2), dict(sw_us=0, hw_us=20))


if __name__ == "__main__":
    unittest.main()
