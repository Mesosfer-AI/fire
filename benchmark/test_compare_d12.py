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

    def test_duel_variants_with_legacy_and_pytorch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = json.loads(HISTORY.read_text())
            init = next(r["init_sha256"] for r in baseline["runs"] if r["seed"] == 73)
            for variant, ms, train, sha in [
                ("full", 10, [8]*50, "a"*64),
                ("legacy", 12, [8]*50, "a"*64),
                ("no_scale", 9, [8]*20 + [9]*30, "b"*64),
                ("pytorch", 20, [8]*10 + [8.1]*40, "c"*64),
            ]:
                data = dict(variant=variant, seed=73, init_sha256=init, mode="decay",
                            fp32_dw=True, dynamic_scale=variant != "no_scale",
                            base_lr=baseline["base_lr"], batches=baseline["dataset"]["batch_sha256"],
                            train=train, val={"0": 10.397605299949646, "50": 7.434208810329437},
                            step_ms=[50]*10 + [ms]*40, retries=[], final_sha256=sha,
                            schedule_steps=3000, peak_cpu_hwm_mib=500.0,
                            vram={"peak_active_mib": 4000.0, "reserved_pooled_mib": 4500.0})
                if variant != "pytorch":
                    data["execution_stats"] = {"cuda_ops": 1000, "cpu_ops": 10, "cpu_fallback_ops": 0}
                (root / f"{variant}_73.json").write_text(json.dumps(data))
            out = compare(root)["73"]["variants"]
            self.assertAlmostEqual(out["full"]["speedup_vs_pytorch"], 2.0)
            self.assertAlmostEqual(out["legacy"]["ms_delta_vs_full"], 2.0)
            self.assertTrue(out["legacy"]["train_exact_vs_full"])
            self.assertIsNone(out["legacy"]["first_different_train_loss_vs_full"])
            self.assertTrue(out["legacy"]["final_sha256_exact_vs_full"])
            self.assertEqual(out["no_scale"]["first_different_train_loss_vs_full"], 21)
            self.assertEqual(out["pytorch"]["first_different_train_loss_vs_full"], 11)
            self.assertEqual(out["full"]["peak_cpu_hwm_mib"], 500.0)
            # Reject non-zero CPU fallback ops on Fire runs.
            bad = json.loads((root / "full_73.json").read_text())
            bad["execution_stats"]["cpu_fallback_ops"] = 1
            (root / "full_73.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                compare(root)
            # Restore valid full_73 and reject an unpaired seed missing pytorch_42.
            bad["execution_stats"]["cpu_fallback_ops"] = 0
            (root / "full_73.json").write_text(json.dumps(bad))
            init42 = next(r["init_sha256"] for r in baseline["runs"] if r["seed"] == 42)
            (root / "full_42.json").write_text(json.dumps(dict(bad, seed=42, init_sha256=init42)))
            with self.assertRaises(ValueError):
                compare(root)
