import importlib.util
from pathlib import Path
import sqlite3
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "qwen4" / "summarize_decode_trace.py"
spec = importlib.util.spec_from_file_location("qwen4_decode_trace", SCRIPT)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class DecodeTraceTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (1, 'before_marker'), (2, 'gdn_decode_scan'), (3, 'cudaGraphLaunch');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (
                start INTEGER, end INTEGER, demangledName INTEGER, deviceId INTEGER,
                graphId INTEGER, graphNodeId INTEGER, correlationId INTEGER, gridX INTEGER
            );
        """)

    def test_correlated_graph_cycles_trim_and_count_overlapping_activity_once(self):
        for t in range(0, 71, 10):
            self.db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, 0, 5, ?, ?, ?)", (
                (t, t + 2, 1, 6, t + 100, 16),
                (t + 2, t + 5, 2, 7, t + 100, 32),
                (t + 4, t + 6, 2, 8, t + 100, 32),
            ))
        self.db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, deviceId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (24, 27, 0), (27, 30, 1);
        """)
        result = summary.measure_steps(self.db, start=10, end=66, markers_per_step=2, min_steps=2,
                                       discard_first=1, discard_last=1)
        self.assertEqual(result["boundary_mode"], "first_kernel_of_graph_correlation")
        self.assertEqual([cycle["start_ns"] for cycle in result["cycles"]], [20, 30, 40])
        self.assertEqual(result["kernel_calls"], 9)
        self.assertEqual(result["kernel_graph_node_calls"], 9)
        self.assertEqual(result["copy_memset_calls"], 1)
        self.assertEqual(result["gpu_activity_union_ms"], 19 / 1e6)
        self.assertEqual(result["gpu_observed_gap_ms"], 11 / 1e6)
        self.assertEqual(result["launch_shapes"][0]["grid"], (32, None, None))

    def test_uncaptured_cycles_require_expected_repeating_launches(self):
        for t in range(0, 81, 10):
            self.db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, 0, NULL, NULL, ?, ?)", (
                (t + 1, t + 2, 2, t + 101, 32),
                (t + 3, t + 4, 2, t + 102, 32),
            ))
        result = summary.measure_steps(self.db, markers_per_step=2, min_steps=3, discard_first=0, discard_last=0)
        self.assertEqual(result["boundary_mode"], "marker_kernel_start")
        self.assertEqual(result["kernel_calls"], 16)
        self.db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX = 64 WHERE start = 41")
        with self.assertRaisesRegex(ValueError, "Longest stable run has 4 cycles"):
            summary.measure_steps(self.db, markers_per_step=2, min_steps=5, discard_first=0, discard_last=0)

    def test_graph_launches_without_kernel_node_trace_fail(self):
        self.db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 2, 0, NULL, NULL, ?, 32)",
                            ((t, t + 2, t + 100) for t in range(0, 61, 10)))
        self.db.executescript("""
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (11, 12, 3);
        """)
        with self.assertRaisesRegex(ValueError, "graph launches have no captured kernel node records"):
            summary.measure_steps(self.db, markers_per_step=1, min_steps=2, discard_first=0, discard_last=0)


if __name__ == "__main__":
    unittest.main()
