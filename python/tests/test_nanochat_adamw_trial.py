"""Regression coverage for the opt-in NanoChat benchmark dispatch."""

from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import benchmark_nanochat_colab_t4 as benchmark
from run_colab_t4_suite import (
    _adamw_same_gradient_probe, compare_adamw_trial_state, compare_adamw_trial_timing,
    write_adamw_trial_snapshot,
)


@dataclass
class Parameter:
    _handle: int
    dtype: object = torch.float32
    device: str = "cuda:0"
    shape: tuple[int, ...] = (32768, 768)

    def is_contiguous(self) -> bool:
        return True

    @property
    def storage_id(self) -> int:
        return self._handle


class FusedAdamWTrialTests(unittest.TestCase):
    def setUp(self):
        self.original = Mock()
        self.native = Mock(return_value=1)
        self.optim = SimpleNamespace(adamw_step_fused=self.original)
        self.ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_step=self.native),
            check_nonneg=lambda status: status if status >= 0 else self.fail("simulated FFI launch error"),
        )
        self.fire = SimpleNamespace(_ffi=self.ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=self.optim)}):
            self.counts = benchmark.install_fused_adamw(self.fire)
        self.tensors = tuple(Parameter(i) for i in range(1, 5))
        self.scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (13, 0.013, 0.79, 0.997, 1e-10, 0.003))

    def test_passes_cpu_fp32_coefficients_to_cuda(self):
        self.optim.adamw_step_fused(*self.tensors, *self.scalars)
        step, lr, b1, b2, eps, wd = self.scalars
        self.native.assert_called_once_with(
            1, 2, 3, 4,
            (1 - lr * wd).item(),
            (1 - b1).item(),
            (1 - b2).item(),
            (1 - b2 ** step).item(),
            eps.item(),
            (-(lr / (1 - b1 ** step))).item(),
        )
        self.original.assert_not_called()
        self.assertEqual(self.counts, {"applied": 1, "skipped": 0, "d12_matrix_updates": 1, "gradient_packs": 0})

    def test_ineligible_layout_uses_original_update_once(self):
        self.native.return_value = 0
        self.optim.adamw_step_fused(*self.tensors, *self.scalars)
        self.original.assert_called_once_with(*self.tensors, *self.scalars)
        self.assertEqual(self.counts, {"applied": 0, "skipped": 1, "d12_matrix_updates": 0, "gradient_packs": 0})

    def test_mixed_dtype_skips_native_update(self):
        self.tensors[0].dtype = torch.float16
        self.optim.adamw_step_fused(*self.tensors, *self.scalars)
        self.native.assert_not_called()
        self.original.assert_called_once_with(*self.tensors, *self.scalars)

    def test_packs_transposed_gradient_and_keeps_original_for_eager_fallback(self):
        grad = self.tensors[1]
        grad.is_contiguous = Mock(return_value=False)
        grad.contiguous = Mock(return_value=Parameter(49))
        self.native.return_value = 0
        self.optim.adamw_step_fused(*self.tensors, *self.scalars)
        grad.contiguous.assert_called_once()
        self.assertEqual(self.native.call_args.args[:4], (1, 49, 3, 4))
        self.original.assert_called_once_with(*self.tensors, *self.scalars)
        self.assertEqual(self.counts["gradient_packs"], 1)

    def test_aliased_transposed_gradient_remains_eager(self):
        param, grad, *_ = self.tensors
        grad._handle = param._handle
        grad.is_contiguous = Mock(return_value=False)
        grad.contiguous = Mock()
        self.optim.adamw_step_fused(*self.tensors, *self.scalars)
        grad.contiguous.assert_not_called()
        self.native.assert_not_called()
        self.original.assert_called_once_with(*self.tensors, *self.scalars)

    def test_cuda_launch_error_does_not_retry_eager(self):
        self.native.return_value = -1
        with self.assertRaisesRegex(AssertionError, "simulated FFI launch error"):
            self.optim.adamw_step_fused(*self.tensors, *self.scalars)
        self.original.assert_not_called()


class FusedAdamWTrialGateTests(unittest.TestCase):
    def setUp(self):
        self.eager = {
            "scale": "d12", "dtype": "float16", "seed": 42,
            "warmup_steps": 1, "timed_steps": 2, "validation_loss": 4.0,
            "step_median_ms": 1200.0, "phases_median_ms": {"optimizer_adamw": 190.0},
        }
        self.fused = {
            **self.eager, "step_median_ms": 1100.0,
            "phases_median_ms": {"optimizer_adamw": 90.0},
            "fused_adamw_timed": {"applied": 16, "d12_matrix_updates": 16, "skipped": 0},
            "step_execution_stats": {"cpu_fallback_ops": 0},
            "fused_adamw_fallback_ops": 0,
        }

    def test_requires_full_d12_matrix_coverage(self):
        self.assertTrue(compare_adamw_trial_timing(self.eager, self.fused)["passed"])
        self.fused["fused_adamw_timed"]["d12_matrix_updates"] = 15
        self.assertFalse(compare_adamw_trial_timing(self.eager, self.fused)["passed"])

    def test_rejects_fallback_in_any_timed_step(self):
        self.fused["fused_adamw_fallback_ops"] = 1
        self.assertFalse(compare_adamw_trial_timing(self.eager, self.fused)["passed"])

    def test_rejects_mismatched_seed_or_nonfinite_loss(self):
        self.fused["seed"] = 43
        self.assertFalse(compare_adamw_trial_timing(self.eager, self.fused)["passed"])
        self.fused["seed"] = 42
        self.fused["validation_loss"] = float("nan")
        self.assertFalse(compare_adamw_trial_timing(self.eager, self.fused)["passed"])

    def test_checks_both_moments_and_parameters(self):
        eager = {k: np.array([1e-4], dtype=np.float32) for k in ("losses", "parameter::p", "exp_avg::p", "exp_avg_sq::p")}
        self.assertTrue(compare_adamw_trial_state(eager, eager)["passed"])
        bad_candidates = (
            {**eager, "parameter::p": np.array([0.2], dtype=np.float32)},
            {**eager, "exp_avg::p": np.array([np.nan], dtype=np.float32)},
            {**eager, "exp_avg_sq::p": np.array([1e-4], dtype=np.float16)},
        )
        for candidate in bad_candidates:
            with self.subTest(candidate=candidate):
                self.assertFalse(compare_adamw_trial_state(eager, candidate)["passed"])

    def test_snapshot_streams_named_state_and_checks_exact_initialization(self):
        materialized = []

        def tensor(name, value):
            host = Mock()
            host.detach.return_value.cpu.return_value.numpy.side_effect = lambda: (
                materialized.append(name) or np.array([value], dtype=np.float32)
            )
            return host

        eager = {
            "initialization_sha256": np.arange(32, dtype=np.uint8),
            "losses": np.array([1.0], dtype=np.float32),
            "parameter::lm_head.weight": tensor("parameter", 0.1),
            "exp_avg::lm_head.weight": tensor("exp_avg", 1e-3),
            "exp_avg_sq::lm_head.weight": tensor("exp_avg_sq", 2e-6),
        }
        with TemporaryDirectory() as temp:
            path = Path(temp) / "states.npz"
            write_adamw_trial_snapshot(path, eager)
            self.assertEqual(materialized, ["parameter", "exp_avg", "exp_avg_sq"])
            materialized.clear()
            with np.load(path, allow_pickle=False) as reference:
                parity = compare_adamw_trial_state(reference, eager)
                self.assertTrue(parity["passed"])
                self.assertEqual(parity["checked_tensors"], 3)
                self.assertEqual(materialized, ["parameter", "exp_avg", "exp_avg_sq"])
                materialized.clear()
                changed = {**eager, "initialization_sha256": np.zeros(32, dtype=np.uint8)}
                self.assertFalse(compare_adamw_trial_state(reference, changed)["passed"])
                self.assertEqual(materialized, [])

    def test_same_gradient_probe_attributes_first_step_moment_difference(self):
        param = torch.ones((70, 2), dtype=torch.float32)
        grad = torch.full_like(param, 0.125)
        first, second = torch.zeros_like(param), torch.zeros_like(param)
        tensors = (param, grad, first, second)
        model = SimpleNamespace(named_parameters=lambda: [("lm_head.weight", param)])
        observe, result = _adamw_same_gradient_probe(model)

        def eager(p, g, m, v, *scalars):
            p.add_(g)
            m.add_(g * 0.5)
            v.add_(g.square())

        self.assertIsNone(observe(eager, tensors, (torch.tensor(2.0),)))
        check = observe(eager, tensors, (torch.tensor(1.0),))
        self.assertTrue(torch.equal(param, torch.ones_like(param)))
        eager(*tensors)
        second[0, 0] = 0.1
        check()
        self.assertEqual(result["checked_updates"], 1)
        self.assertEqual(result["failures"], ["exp_avg_sq::lm_head.weight"])
        self.assertEqual(result["max_abs_diff"]["parameter"], 0.0)


if __name__ == "__main__":
    unittest.main()
