import sqlite3
import unittest
from pathlib import Path

from profile_backward import analyze, coverage, gap_details
from profile_backward_host import instrument


class BackwardProfileTests(unittest.TestCase):
    def test_timer_targets_only_single_root_backward(self):
        path = Path(__file__).resolve().parents[1]/"crates/fire-tensor/src/autograd.rs"
        source = path.read_text(encoding="utf8")
        timed = instrument(source)
        self.assertEqual(timed.count("FIRE_HOST "), 1)
        self.assertEqual(timed.count("precompute_topo_ancestors("),
                         source.count("precompute_topo_ancestors("))
        self.assertEqual(source, path.read_text(encoding="utf8"))
        with self.assertRaises(ValueError):
            instrument("unrelated source")

    def test_overlapping_streams(self):
        self.assertEqual(coverage([(30, 40), (10, 20), (11, 15), (19, 23)]), 23)

    def test_host_wait_is_clipped_to_actual_gaps(self):
        kernels = [("a", 0, 10), ("b", 5, 8), ("c", 20, 30), ("d", 35, 40)]
        gaps = gap_details(kernels, [(3, 33, "sync"), (12, 22, "copy")])
        self.assertEqual(gaps["count"], 2)
        self.assertEqual(gaps["largest"][0]["after"], "a")
        self.assertEqual(gaps["overlap_ms"], {"sync": 13e-6, "copy": 8e-6})
        self.assertEqual(gaps["covered_ms"], 13e-6)

    def test_trace_accounting(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript("""
                CREATE TABLE StringIds(id, value);
                INSERT INTO StringIds VALUES (1, 'kernel');
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(shortName, start, end,
                    gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread,
                    staticSharedMemory, dynamicSharedMemory);
            """)
            with self.assertRaises(ValueError):
                analyze(db)
            db.executemany("""INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (1,?,?,?,1,1,128,1,1,64,1024,512)""",
                [(0, 2000000, 5), (1000000, 3000000, 5), (4000000, 5000000, 8)])
            report = analyze(db)
        self.assertEqual(report["kernel_busy_ms"], 4)
        self.assertEqual(report["gap_ms"], 1)
        self.assertEqual(report["kernels"][0]["ms"], 5)
        self.assertEqual(report["configs"][0]["shared_bytes"], 1536)
        self.assertEqual(len(report["configs"]), 2)
