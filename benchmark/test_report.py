import unittest
import numpy as np
from run import compare_arrays, diagnostics, metrics


class ReportTests(unittest.TestCase):
    def test_tc_muon_workspace_includes_aligned_packed_inputs(self):
        from native_muon import workspace_plan
        for b, r, c, chunk in [(13, 768, 768, 1), (5, 768, 3072, 3), (5, 3072, 768, 3)]:
            tile, capacity = workspace_plan(b, r, c, chunk, compact=True, tc=True)
            for count in range(1, tile+1):
                end = count*(2*r*c + 768**2 + (r*c+768**2)//2 + max(r,c)) + (count+7)//8*8
                self.assertLessEqual(end, capacity)
        with self.assertRaises(ValueError):
            workspace_plan(2, 768, 768, 1, tc=True)

    def test_muon_workspace_reuses_tiles_with_tail(self):
        from native_muon import workspace_plan, WORKSPACE_BYTES
        for b, r, c, chunk, expected in [(48, 768, 768, 1, 6), (12, 768, 3072, 3, 2),
                                         (13, 3072, 768, 1, 2), (1, 384, 384, 1, 1)]:
            tile, capacity = workspace_plan(b, r, c, chunk)
            self.assertEqual(tile, expected)
            self.assertLessEqual(capacity * 4, WORKSPACE_BYTES)
            per_matrix = 2*r*c + (2 if chunk == 1 else 4)*min(r,c)**2 + max(r,c) + 1
            self.assertEqual(capacity, tile*per_matrix)
            self.assertTrue(all(min(b-start, tile)*per_matrix <= capacity
                                for start in range(0, b, tile)))

    def test_compact_polar_workspace(self):
        from native_muon import workspace_plan
        for b, r, c, chunk, tile in [(13, 768, 768, 1, 12), (5, 768, 3072, 3, 4),
                                     (5, 3072, 768, 3, 4)]:
            actual, capacity = workspace_plan(b, r, c, chunk, compact=True)
            self.assertEqual(actual, tile)
            self.assertEqual(capacity, tile*(2*r*c + 768**2 + max(r, c) + 1))
            self.assertLessEqual(capacity*4, 82*1024**2)
            self.assertLessEqual(tile*21, 256)  # one thread per triangle block
            self.assertLessEqual(3*21*8, max(r, c)*4)  # pointer tables fit sums
        for r, c in [(384, 384), (768, 1536)]:
            with self.assertRaises(ValueError):
                workspace_plan(2, r, c, 3, compact=True)

    def test_polar_products_and_startup(self):
        from polar_report import products, summarize
        self.assertEqual(products(), {"compact": 1140 * 768**3, "polar": 910 * 768**3})
        row = dict(warmup_steps=4, step_samples_ms=[600]*6 + [500]*4,
                   step_median_ms=600, phases_median_ms={"optimizer_muon": 310},
                   validation_loss=.25, vram={"peak_active_mib": 6400})
        summary = summarize(row, 10)
        self.assertEqual(summary["post_switch_steps"], 4)
        self.assertEqual(summary["post_switch_ms"], 500)
        self.assertEqual(summary["before_switch_ms"], 600)
        with self.assertRaises(ValueError):
            summarize(row, 14)

    def test_muon_workspace_minimum_one_matrix(self):
        from native_muon import workspace_plan, WORKSPACE_BYTES
        tile, capacity = workspace_plan(2, 4096, 4096, 1)
        self.assertEqual(tile, 1)
        self.assertGreater(capacity*4, WORKSPACE_BYTES)

    def test_previous_run_matches_and_cpu_trace_reports_actual_ops(self):
        import json, run, worker, torch
        previous = json.loads(run.PREVIOUS.read_text(encoding="utf8"))
        base = json.loads(run.BASELINE.read_text(encoding="utf8"))
        rows, reasons = run.compare_baseline(base, previous)
        self.assertFalse(reasons)
        fused = next(row for row in rows if row["case"] == "train/d12/float16/fire_fused")
        self.assertAlmostEqual(fused["step_delta_pct"], -7.773)
        ref = previous["runs"][fused["case"]]
        trial = run.trial_comparison(ref, dict(ref, step_median_ms=ref["step_median_ms"] * .9))
        self.assertTrue(trial["passed"])
        self.assertEqual(trial["step_delta_pct"], -10.)
        self.assertFalse(run.trial_comparison(ref, dict(ref, validation_loss=1.0))["passed"])
        q = torch.randn(1, 2, 8, 4, requires_grad=True)
        ops = worker.trace_ops(torch, lambda: torch.nn.functional.scaled_dot_product_attention(
            q, q, q, is_causal=True).sum().backward())
        self.assertIn("aten::scaled_dot_product_attention", ops)
        self.assertGreater(ops["aten::sum"], 0)

    def test_saved_t4_baseline_compares_every_training_variant(self):
        import json, run
        base = json.loads(run.BASELINE.read_text(encoding="utf8"))
        rows, reasons = run.compare_baseline(base, base)
        self.assertEqual(len(rows), 12)
        self.assertFalse(reasons)
        self.assertTrue(all(row["step_delta_pct"] == 0 for row in rows))
        self.assertTrue(all(row["relative_speedup"] == 1 for row in rows))
        case = "train/d12/float16/fire_fused"
        newer = json.loads(run.BASELINE.read_text(encoding="utf8"))
        newer["runs"][case]["step_median_ms"] *= 0.8
        row = next(r for r in run.compare_baseline(base, newer)[0] if r["case"] == case)
        self.assertAlmostEqual(row["relative_speedup"], 1.25)
        self.assertAlmostEqual(row["step_delta_pct"], -20)
        newer["environment"]["threads"] = 1
        self.assertIn("threads", run.compare_baseline(base, newer)[1])
        newer["runs"][case]["timed_execution_stats"]["cpu_fallback_ops"] = 2
        self.assertIn(case, run.compare_baseline(base, newer)[1])

    def test_attention_requires_all_three_gradients(self):
        import run
        ref = {name: np.ones(3) for name in ("output", "grad_q", "grad_k", "grad_v")}
        got = dict(ref, grad_v=np.zeros(3))
        self.assertFalse(run.attention_check(ref, got)["passed"])
        self.assertTrue(run.attention_check(ref, ref)["passed"])

    def test_threads_are_consistent_for_both_workers(self):
        import run
        env = run.worker_env(2, "persistent")
        for key in ("FIRE_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self.assertEqual(env[key], "2")
        self.assertEqual(env["FIRE_CPU_GEMM_WORKERS"], "persistent")

    def test_early_fallback_is_reported_even_if_last_step_is_clean(self):
        events = {"timed_execution_stats": {"cpu_fallback_ops": 2},
                  "step_execution_stats": {"cpu_fallback_ops": 0}}
        self.assertEqual(diagnostics(events), ["/timed_execution_stats/cpu_fallback_ops=2"])

    def test_bad_parity_data(self):
        for bad in (np.ones(2), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                compare_arrays(np.ones(1), bad)

    def test_nested_fallback_and_failures(self):
        data = {"ops": {"a": {"cpu_fallback_ops": 1}, "b": {"error": "OOM"}},
                "passed": False, "more": {"cpu_fallback_ops": 0}}
        self.assertEqual(len(diagnostics(data)), 3)

    def test_training_report(self):
        data = dict(peak_cpu_hwm_mib=15, vram=dict(peak_active_mib=8, reserved_pooled_mib=20),
                    step_median_ms=2, step_samples_ms=[1, 2, 3], tok_per_s=512000,
                    phases_median_ms=dict(backward=0.9))
        row = metrics("train", data)
        self.assertAlmostEqual(row["step_p95_ms"], 2.9)
        self.assertEqual(row["backward_ms"], 0.9)
        self.assertEqual(row["vram_active_peak_mib"], 8)

    def test_micro_excludes_errors(self):
        row = metrics("micro", {"a": {"median_ms": 1, "iters": 5}, "b": {"error": "OOM"}})
        self.assertEqual(row, {"a/median_ms": 1})

    def test_kv_separates_batches(self):
        data = dict(peak_cpu_hwm_mib=15, vram=dict(peak_active_mib=8),
                    batches={"B1": {"tpot_ms": 5}, "B8": {"decode_tok_per_s": 100}})
        row = metrics("kv", data)
        self.assertEqual(row["B1/tpot_ms"], 5)
        self.assertEqual(row["B8/decode_tok_per_s"], 100)
