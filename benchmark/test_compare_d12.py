import json
import tempfile
import unittest
from pathlib import Path

from compare_d12 import HISTORY, compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        baseline = json.loads(HISTORY.read_text())
        init = next(r["init_sha256"] for r in baseline["runs"] if r["seed"] == 73)
        for variant in ("full", "baseline", "no_scale", "no_dw", "no_decay"):
            ms = 8 if variant == "full" else 10
            self.run_data = dict(variant=variant, seed=73, init_sha256=init,
                                 mode="constant" if variant in ("no_decay", "baseline") else "decay",
                                 fp32_dw=variant not in ("baseline", "no_dw"),
                                 dynamic_scale=variant not in ("baseline", "no_scale"),
                                 base_lr=baseline["base_lr"], batches=baseline["dataset"]["batch_sha256"],
                                 train=[8]*50, val={"0": 10.397605299949646,
                                                  "50": 7.434208810329437 if ms == 8 else 8},
                                 step_ms=[100]*10 + [ms-1]*20 + [ms+1]*20, retries=[],
                                 final_sha256="c"*64, schedule_steps=3000)
            self.write(self.run_data)

    def write(self, data):
        (self.root / f"{data['variant']}_73.json").write_text(json.dumps(data))

    def test_matched_update_and_post_warmup_speed(self):
        result = compare(self.root)["73"]
        self.assertTrue(result["full_val_exact"])
        row = result["variants"]["baseline"]
        self.assertEqual(row["median_ms"], 10)
        self.assertEqual(row["tokens_per_s"], 204800)
        self.assertEqual(row["ms_pct_vs_full"], 25)
        self.assertAlmostEqual(row["val_delta_vs_full"], 0.56579118967)
        self.assertAlmostEqual(row["val_delta_vs_history"], 0.56579118967)

    def test_exact_check_includes_initial_validation(self):
        self.write(dict(self.run_data, variant="full", mode="decay", val={"0": 10, "50": 7.434208810329437}))
        self.assertFalse(compare(self.root)["73"]["full_val_exact"])

    def test_missing_history_point_is_not_exact(self):
        for path in self.root.glob("*.json"):
            run = json.loads(path.read_text())
            del run["val"]["0"]
            self.write(run)
        self.assertFalse(compare(self.root)["73"]["full_val_exact"])

    def test_reject_unpaired_or_invalid_data(self):
        for change in [dict(mode="decay"), dict(fp32_dw=False), dict(dynamic_scale=False),
                       dict(base_lr=[0.2]), dict(init_sha256="e"*64), dict(batches="d"*64), dict(schedule_steps=1000),
                       dict(step_ms=[10]*49), dict(train=[float("nan")]*50), dict(val={"0": 10})]:
            self.write(dict(self.run_data, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.root)

    def test_slow_retry_counts_toward_throughput(self):
        self.write(dict(self.run_data, step_ms=[100]*10 + [10]*39 + [50], retries=[[50, 256]]))
        row = compare(self.root)["73"]["variants"]["no_decay"]
        self.assertEqual(row["median_ms"], 10)
        self.assertEqual(row["mean_ms"], 11)
        self.assertAlmostEqual(row["tokens_per_s"], 2048000/11)
        self.assertAlmostEqual(row["mean_pct_vs_baseline"], 10)
