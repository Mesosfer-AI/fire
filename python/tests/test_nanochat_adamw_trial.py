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


PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))
SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from fire import _optim_cuda as fire_optim_cuda
import benchmark_nanochat_colab_t4 as benchmark
import run_colab_t4_suite as colab_suite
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
    def test_optimizer_phase_diagnostic_uses_the_real_step_order(self):
        order = ("_reduce_adamw", "_reduce_muon", "_compute_adamw", "_compute_muon", "_finish_gathers")
        calls = []
        weights = dict(zip(order, (1, 2, 3, 4, 5)))
        methods = {name: Mock(side_effect=lambda name=name: calls.append(name)) for name in order}
        optimizer = SimpleNamespace(**methods)
        optimizer.step = lambda: [getattr(optimizer, name)() for name in order]
        optimizer.zero_grad = Mock()
        sync = Mock()

        def read_stats():
            return {"cuda_ops": sum(weights[name] for name in calls), "cpu_ops": 0, "cpu_fallback_ops": 0}

        elapsed, stats = benchmark.measure_optimizer_phases(optimizer, sync, read_stats)

        self.assertEqual(calls, list(order))
        optimizer.zero_grad.assert_called_once_with(set_to_none=True)
        self.assertEqual(sync.call_count, 4)
        self.assertGreaterEqual(elapsed["optimizer_adamw"], 0)
        self.assertGreaterEqual(elapsed["optimizer_muon"], 0)
        self.assertEqual(stats["optimizer_adamw"]["cuda_ops"], 4)
        self.assertEqual(stats["optimizer_muon"]["cuda_ops"], 11)
        self.assertTrue(all(getattr(optimizer, name) is method for name, method in methods.items()))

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

    def test_comparison_reports_all_phase_medians_and_step_samples(self):
        self.eager["phases_median_ms"].update(forward_loss=31.0, backward=34.0, optimizer_muon=49.0)
        self.fused["phases_median_ms"].update(forward_loss=30.0, backward=35.0, optimizer_muon=62.0)
        self.eager["step_samples_ms"] = [1200.0, 1208.0]
        self.fused["step_samples_ms"] = [1260.0, 1000.0]
        comparison = compare_adamw_trial_timing(self.eager, self.fused)
        self.assertEqual(comparison["phases_median_ms"]["optimizer_muon"], {"eager": 49.0, "fused": 62.0, "delta": 13.0})
        self.assertEqual(comparison["phases_median_ms"]["forward_loss"]["delta"], -1.0)
        self.assertEqual(comparison["phases_median_ms"]["backward"]["delta"], 1.0)
        self.assertEqual(comparison["phases_median_ms"]["optimizer_adamw"]["delta"], -100.0)
        self.assertEqual(comparison["step_samples_ms"]["fused"], [1260.0, 1000.0])

    def test_d6_repeat_balances_order_and_preserves_pair_configuration(self):
        def run_worker(cmd, env, label, **kwargs):
            fixture = self.fused if "--fused-adamw" in cmd else self.eager
            return {**fixture, "scale": "d6", "warmup_steps": 4, "timed_steps": 7}

        with patch.object(colab_suite, "run_child", side_effect=run_worker) as run:
            result = colab_suite.run_d6_fp16_adamw_repeat("bench.py", {})

        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(["--fused-adamw" in cmd for cmd in commands], [False, True, True, False])
        self.assertEqual(len({tuple(arg for arg in cmd if arg != "--fused-adamw") for cmd in commands}), 1)
        self.assertEqual(commands[0][commands[0].index("--warmup") + 1], "4")
        self.assertEqual(commands[0][commands[0].index("--steps") + 1], "7")
        self.assertEqual(commands[0][commands[0].index("--seed") + 1], "42")
        self.assertEqual(commands[0][commands[0].index("--scale") + 1], "d6")
        self.assertEqual(commands[0][commands[0].index("--dtype") + 1], "float16")
        self.assertEqual([pair["order"] for pair in result["pairs"]], [("eager", "fused"), ("fused", "eager")])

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


class MultiAdamWHookTests(unittest.TestCase):
    def _make_quad(self, base_handle: int, *, shape=(64, 32), dtype=torch.float32, device="cuda:0"):
        return tuple(Parameter(base_handle + i, dtype=dtype, device=device, shape=shape) for i in range(4))

    def test_disabled_when_symbol_missing(self):
        opt = SimpleNamespace(param_groups=[{"kind": "adamw", "params": [Parameter(1)]}], _compute_adamw=Mock())
        fire = SimpleNamespace(
            _ffi=SimpleNamespace(get_lib=lambda: SimpleNamespace(), check_nonneg=lambda x: x),
            float32=torch.float32,
        )
        res = benchmark.install_multi_adamw(fire, opt)
        self.assertEqual(res, {"enabled": False, "param_ids": set(), "batches": 0, "applied": 0, "fallbacks": 0})

    def test_batches_multiple_adamw_groups_into_single_ffi_call_with_grad_scale(self):
        q0 = self._make_quad(10)
        q1 = self._make_quad(20)
        q2 = self._make_quad(30)
        # Non-contiguous gradient on q1 must be packed before FFI dispatch.
        q1[1].is_contiguous = Mock(return_value=False)
        q1[1].contiguous = Mock(return_value=Parameter(999, shape=q1[1].shape))
        fp16_p = Parameter(40, dtype=torch.float16)
        muon_p = Parameter(50, dtype=torch.float32)

        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (7, 0.01, 0.8, 0.99, 1e-8, 0.02))
        quads_by_param = {id(q[0]): q for q in (q0, q1, q2)}

        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)

        g0 = {"kind": "adamw", "params": [q0[0], fp16_p]}
        g1 = {"kind": "adamw", "params": [q1[0], q2[0]]}
        g_muon = {"kind": "muon", "params": [muon_p]}

        def compute_adamw(group):
            for p in group["params"]:
                if id(p) in quads_by_param:
                    optim.adamw_step_fused(*quads_by_param[id(p)], *scalars)

        opt = SimpleNamespace(param_groups=[g_muon, g0, g1], _compute_adamw=compute_adamw)
        recorded = []

        def fake_multi(handles_arr, coeffs_arr, count):
            recorded.append((list(handles_arr), list(coeffs_arr), count))
            return 1

        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=fake_multi),
            check_nonneg=lambda status: status if status >= 0 else self.fail("unexpected error"),
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        grad_scale = 1.0 / 256.0
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats = benchmark.install_multi_adamw(fire, opt, grad_scale_getter=lambda: grad_scale)

        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["param_ids"], {id(q0[0]), id(q1[0]), id(q2[0])})

        opt._compute_adamw(g0)
        self.assertEqual(len(recorded), 0)
        opt._compute_adamw(g1)
        self.assertEqual(len(recorded), 1)
        handles, coeffs, count = recorded[0]
        self.assertEqual(count, 3)
        self.assertEqual(handles, [10, 11, 12, 13, 20, 999, 22, 23, 30, 31, 32, 33])
        expected6 = benchmark._adamw_fp32_coeffs(*scalars)
        for item_idx in range(3):
            sl = coeffs[item_idx * 7 : (item_idx + 1) * 7]
            for got, exp in zip(sl[:6], expected6):
                self.assertAlmostEqual(got, exp, places=6)
            self.assertAlmostEqual(sl[6], grad_scale, places=7)
        q1[1].contiguous.assert_called_once()
        original.assert_not_called()
        self.assertEqual(stats["batches"], 1)
        self.assertEqual(stats["applied"], 3)
        self.assertEqual(stats["fallbacks"], 0)

    def test_status_zero_falls_back_per_item_and_scales_grad(self):
        class ScalableParam(Parameter):
            def __mul__(self, scale):
                return ("scaled", self._handle, scale)

        q0 = (ScalableParam(100), ScalableParam(101), ScalableParam(102), ScalableParam(103))
        q1 = (ScalableParam(200), ScalableParam(201), ScalableParam(202), ScalableParam(203))
        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (3, 0.005, 0.9, 0.999, 1e-8, 0.01))
        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)
        g0 = {"kind": "adamw", "params": [q0[0], q1[0]]}

        def compute_adamw(group):
            optim.adamw_step_fused(*q0, *scalars)
            optim.adamw_step_fused(*q1, *scalars)

        opt = SimpleNamespace(param_groups=[g0], _compute_adamw=compute_adamw)
        multi = Mock(return_value=0)
        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=multi),
            check_nonneg=lambda status: status,
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats = benchmark.install_multi_adamw(fire, opt, grad_scale_getter=lambda: 0.25)

        opt._compute_adamw(g0)
        multi.assert_called_once()
        self.assertEqual(original.call_count, 2)
        self.assertEqual(original.call_args_list[0].args[:4], (q0[0], ("scaled", 101, 0.25), q0[2], q0[3]))
        self.assertEqual(original.call_args_list[1].args[:4], (q1[0], ("scaled", 201, 0.25), q1[2], q1[3]))
        self.assertEqual(stats["batches"], 0)
        self.assertEqual(stats["applied"], 0)
        self.assertEqual(stats["fallbacks"], 2)

    def test_fire_scalar_coeffs_avoid_tensor_ops_and_match_fp32(self):
        class FakeFireScalar:
            __module__ = "fire.tensor"

            def __init__(self, value: float):
                self._value = value

            def item(self) -> float:
                return self._value

        raw = (13.0, 0.013, 0.79, 0.997, 1e-10, 0.003)
        fire_scalars = tuple(FakeFireScalar(v) for v in raw)
        torch_scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in raw)
        got = benchmark._adamw_fp32_coeffs(*fire_scalars)
        expected = benchmark._adamw_fp32_coeffs(*torch_scalars)
        for a, b in zip(got, expected):
            self.assertAlmostEqual(a, b, places=6)

    def test_mutable_shared_scalars_preserve_per_group_values_on_status_zero_fallback(self):
        q0 = self._make_quad(100)
        q1 = self._make_quad(200)
        shared_scalars = tuple(torch.tensor(0.0, dtype=torch.float32) for _ in range(6))
        g0_vals = (1.0, 0.01, 0.8, 0.99, 1e-8, 0.02)
        g1_vals = (5.0, 0.002, 0.9, 0.999, 1e-6, 0.0)
        g0 = {"kind": "adamw", "params": [q0[0]], "vals": g0_vals, "quad": q0}
        g1 = {"kind": "adamw", "params": [q1[0]], "vals": g1_vals, "quad": q1}

        captured_calls = []

        def original(p, g, m, v, *scalars):
            captured_calls.append((p, scalars, tuple(float(t.item()) for t in scalars)))

        optim = SimpleNamespace(adamw_step_fused=original)

        def compute_adamw(group):
            for t, val in zip(shared_scalars, group["vals"]):
                t.fill_(val)
            optim.adamw_step_fused(*group["quad"], *shared_scalars)

        opt = SimpleNamespace(param_groups=[g0, g1], _compute_adamw=compute_adamw)
        multi = Mock(return_value=0)
        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=multi),
            check_nonneg=lambda status: status,
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats = benchmark.install_multi_adamw(fire, opt)

        opt._compute_adamw(g0)
        opt._compute_adamw(g1)

        multi.assert_called_once()
        self.assertEqual(len(captured_calls), 2)
        self.assertIs(captured_calls[0][0], q0[0])
        self.assertIs(captured_calls[1][0], q1[0])
        for got, exp in zip(captured_calls[0][2], g0_vals):
            self.assertAlmostEqual(got, exp, places=6)
        for got, exp in zip(captured_calls[1][2], g1_vals):
            self.assertAlmostEqual(got, exp, places=6)
        # Fallback clones must not alias or mutate the optimizer's shared scalar tensors.
        for _, passed_scalars, _ in captured_calls:
            for passed, shared in zip(passed_scalars, shared_scalars):
                self.assertIsNot(passed, shared)
        for shared, exp in zip(shared_scalars, g1_vals):
            self.assertAlmostEqual(float(shared.item()), exp, places=6)
        self.assertEqual(stats["batches"], 0)
        self.assertEqual(stats["applied"], 0)
        self.assertEqual(stats["fallbacks"], 2)

    def test_compute_adamw_exception_clears_pending_without_flushing(self):
        q0 = self._make_quad(10)
        q1 = self._make_quad(20)
        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (2, 0.01, 0.9, 0.99, 1e-8, 0.01))
        g0 = {"kind": "adamw", "params": [q0[0]]}
        g1 = {"kind": "adamw", "params": [q1[0]]}
        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)
        should_fail = [True]

        def compute_adamw(group):
            if group is g0:
                optim.adamw_step_fused(*q0, *scalars)
                return
            if should_fail[0]:
                raise RuntimeError("simulated compute_adamw failure")
            optim.adamw_step_fused(*q1, *scalars)

        opt = SimpleNamespace(
            param_groups=[g0, g1],
            _compute_adamw=compute_adamw,
            step=lambda: (opt._compute_adamw(g0), opt._compute_adamw(g1)),
        )
        recorded_counts = []

        def fake_multi(_handles, _coeffs, count):
            recorded_counts.append(count)
            return 1

        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=fake_multi),
            check_nonneg=lambda status: status,
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats = benchmark.install_multi_adamw(fire, opt)

        with self.assertRaisesRegex(RuntimeError, "simulated compute_adamw failure"):
            opt.step()

        self.assertEqual(recorded_counts, [])
        original.assert_not_called()
        self.assertEqual(stats["batches"], 0)
        self.assertEqual(stats["applied"], 0)

        # A subsequent clean call on g1 alone must see only q1, proving g0 was discarded.
        should_fail[0] = False
        opt._compute_adamw(g1)
        self.assertEqual(recorded_counts, [1])
        self.assertEqual(stats["batches"], 1)
        self.assertEqual(stats["applied"], 1)

    def test_fallback_skips_grad_scale_for_fp16_grad_and_outside_compute(self):
        class ScalableParam(Parameter):
            def __mul__(self, scale):
                return ("scaled", self._handle, scale)

        p_fp32 = ScalableParam(10, dtype=torch.float32)
        g_fp16 = ScalableParam(11, dtype=torch.float16)
        m_fp32 = ScalableParam(12, dtype=torch.float32)
        v_fp32 = ScalableParam(13, dtype=torch.float32)

        g_fp32_aliased = ScalableParam(10, dtype=torch.float32)
        g_fp32_aliased.is_contiguous = Mock(return_value=False)

        g_fp32_direct = ScalableParam(14, dtype=torch.float32)

        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (4, 0.01, 0.9, 0.99, 1e-8, 0.01))
        g0 = {"kind": "adamw", "params": [p_fp32]}
        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)

        def compute_adamw(group):
            # FP16 grad on FP32 param was already unscaled in-place by DynamicScaler.
            optim.adamw_step_fused(p_fp32, g_fp16, m_fp32, v_fp32, *scalars)
            # Aliased non-contiguous FP32 grad falls back and MUST be unscaled.
            optim.adamw_step_fused(p_fp32, g_fp32_aliased, m_fp32, v_fp32, *scalars)

        opt = SimpleNamespace(param_groups=[g0], _compute_adamw=compute_adamw)
        multi = Mock(return_value=1)
        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=multi),
            check_nonneg=lambda status: status,
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats = benchmark.install_multi_adamw(fire, opt, grad_scale_getter=lambda: 0.25)

        opt._compute_adamw(g0)
        multi.assert_not_called()
        self.assertEqual(original.call_count, 2)
        self.assertIs(original.call_args_list[0].args[1], g_fp16)
        self.assertEqual(original.call_args_list[1].args[1], ("scaled", 10, 0.25))
        self.assertEqual(stats["fallbacks"], 2)

        # Direct call outside _compute_adamw (in_compute == 0) must not apply grad_scale or count fallback.
        optim.adamw_step_fused(p_fp32, g_fp32_direct, m_fp32, v_fp32, *scalars)
        multi.assert_not_called()
        self.assertEqual(original.call_count, 3)
        self.assertIs(original.call_args_list[2].args[1], g_fp32_direct)
        self.assertEqual(stats["fallbacks"], 2)

    def test_disabled_when_all_adamw_params_are_cpu_or_fp16(self):
        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)
        orig_compute = Mock()
        orig_step = Mock()
        opt = SimpleNamespace(
            param_groups=[
                {"kind": "adamw", "params": [Parameter(1, dtype=torch.float32, device="cpu")]},
                {"kind": "adamw", "params": [Parameter(2, dtype=torch.float16, device="cuda:0")]},
            ],
            _compute_adamw=orig_compute,
            step=orig_step,
        )
        multi = Mock(return_value=1)
        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=multi),
            check_nonneg=lambda status: status,
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            res = benchmark.install_multi_adamw(fire, opt)

        self.assertEqual(res, {"enabled": False, "param_ids": set(), "batches": 0, "applied": 0, "fallbacks": 0})
        self.assertIs(optim.adamw_step_fused, original)
        self.assertIs(opt._compute_adamw, orig_compute)
        self.assertIs(opt.step, orig_step)

    def test_ineligible_trailing_group_and_opt_step_safety_flush(self):
        q0 = self._make_quad(10)
        q1 = self._make_quad(20)
        cpu_p = Parameter(30, dtype=torch.float32, device="cpu")
        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (3, 0.01, 0.9, 0.99, 1e-8, 0.01))

        # Part 1: trailing ineligible AdamW group must not prevent flush at last eligible group.
        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)
        g_elig = {"kind": "adamw", "params": [q0[0]]}
        g_tail = {"kind": "adamw", "params": [cpu_p]}

        def compute_tail(group):
            if group is g_elig:
                optim.adamw_step_fused(*q0, *scalars)

        opt_tail = SimpleNamespace(param_groups=[g_elig, g_tail], _compute_adamw=compute_tail)
        counts_tail = []
        ffi_tail = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=lambda _h, _c, n: counts_tail.append(n) or 1),
            check_nonneg=lambda status: status,
        )
        fire_tail = SimpleNamespace(_ffi=ffi_tail, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats_tail = benchmark.install_multi_adamw(fire_tail, opt_tail)

        opt_tail._compute_adamw(g_elig)
        self.assertEqual(counts_tail, [1])
        self.assertEqual(stats_tail["batches"], 1)
        self.assertEqual(stats_tail["applied"], 1)

        # Part 2: opt.step safety-flushes queued items if last_group is skipped (e.g. grad is None).
        optim2 = SimpleNamespace(adamw_step_fused=Mock())
        g0 = {"kind": "adamw", "params": [q0[0]]}
        g1 = {"kind": "adamw", "params": [q1[0]]}

        def compute_skip(group):
            if group is g0:
                optim2.adamw_step_fused(*q0, *scalars)
            elif group is g1:
                optim2.adamw_step_fused(*q1, *scalars)

        counts_skip = []
        opt_skip = SimpleNamespace(
            param_groups=[g0, g1],
            _compute_adamw=compute_skip,
            step=lambda: opt_skip._compute_adamw(g0),
        )
        ffi_skip = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=lambda _h, _c, n: counts_skip.append(n) or 1),
            check_nonneg=lambda status: status,
        )
        fire_skip = SimpleNamespace(_ffi=ffi_skip, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim2)}):
            stats_skip = benchmark.install_multi_adamw(fire_skip, opt_skip)

        opt_skip.step()
        self.assertEqual(counts_skip, [1])
        self.assertEqual(stats_skip["batches"], 1)
        self.assertEqual(stats_skip["applied"], 1)

    def test_install_multi_adamw_composes_with_measure_optimizer_phases(self):
        q0 = self._make_quad(10)
        q1 = self._make_quad(20)
        muon_p = Parameter(30, dtype=torch.float32)
        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (6, 0.01, 0.85, 0.99, 1e-8, 0.01))

        g0 = {"kind": "adamw", "params": [q0[0]]}
        g1 = {"kind": "adamw", "params": [q1[0]]}
        g_muon = {"kind": "muon", "params": [muon_p]}
        quads = {id(q0[0]): q0, id(q1[0]): q1}

        original = Mock()
        optim = SimpleNamespace(adamw_step_fused=original)
        cuda_ops = [0]
        multi_counts = []

        def fake_multi(_handles, _coeffs, count):
            multi_counts.append(count)
            cuda_ops[0] += 10
            return 1

        class FakeOptimizer:
            def __init__(self):
                self.param_groups = [g_muon, g0, g1]
                self.zero_grad = Mock()

            def _reduce_adamw(self, group):
                return None

            def _compute_adamw(self, group):
                for p in group["params"]:
                    if id(p) in quads:
                        optim.adamw_step_fused(*quads[id(p)], *scalars)

            def _reduce_muon(self, group):
                return None

            def _compute_muon(self, group):
                cuda_ops[0] += 3

            def _finish_gathers(self):
                return None

            def step(self):
                for group in self.param_groups:
                    if group["kind"] == "adamw":
                        self._reduce_adamw(group)
                for group in self.param_groups:
                    if group["kind"] == "adamw":
                        self._compute_adamw(group)
                for group in self.param_groups:
                    if group["kind"] == "muon":
                        self._reduce_muon(group)
                        self._compute_muon(group)
                self._finish_gathers()

        opt = FakeOptimizer()
        ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=fake_multi),
            check_nonneg=lambda status: status,
        )
        fire = SimpleNamespace(_ffi=ffi, float32=torch.float32)
        with patch.dict(sys.modules, {"nanochat": SimpleNamespace(optim=optim)}):
            stats = benchmark.install_multi_adamw(fire, opt)

        def read_stats():
            return {"cuda_ops": cuda_ops[0], "cpu_ops": 0, "cpu_fallback_ops": 0}

        sync = Mock()
        elapsed, phase_stats = benchmark.measure_optimizer_phases(opt, sync, read_stats)

        self.assertEqual(multi_counts, [2])
        self.assertEqual(phase_stats["optimizer_adamw"]["cuda_ops"], 10)
        self.assertEqual(phase_stats["optimizer_muon"]["cuda_ops"], 3)
        self.assertGreaterEqual(elapsed["optimizer_adamw"], 0.0)
        self.assertGreaterEqual(elapsed["optimizer_muon"], 0.0)
        self.assertEqual(stats["batches"], 1)
        self.assertEqual(stats["applied"], 2)

        # Hook remains intact after measure_optimizer_phases restores optimizer methods.
        opt.step()
        self.assertEqual(multi_counts, [2, 2])
        self.assertEqual(stats["batches"], 2)
        self.assertEqual(stats["applied"], 4)


class FireOptimCudaMultiDtypeTests(unittest.TestCase):
    def _make_quad(
        self,
        base_handle: int,
        *,
        dtypes=(torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16),
        device="cuda:0",
        shape=(64, 32),
    ):
        return tuple(
            Parameter(base_handle + i, dtype=dt, device=device, shape=shape)
            for i, dt in enumerate(dtypes)
        )

    def test_multi_adamw_batches_bfloat16_and_mixed_bf16_f32_f16_groups(self):
        q_bf16 = self._make_quad(100, dtypes=(torch.bfloat16,) * 4)
        q_bf16_str = self._make_quad(110, dtypes=("bf16", "bf16", "f32", "f32"))
        q_f32 = self._make_quad(120, dtypes=(torch.float32,) * 4)
        q_f16 = self._make_quad(130, dtypes=(torch.float16, "f16", "f32", "f32"))
        q_f64 = self._make_quad(140, dtypes=(torch.float64,) * 4)
        q_cpu_bf16 = self._make_quad(150, dtypes=(torch.bfloat16,) * 4, device="cpu")
        muon_p = Parameter(160, dtype=torch.bfloat16, device="cuda:0")

        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (9, 0.01, 0.8, 0.99, 1e-8, 0.02))
        quads = {id(q[0]): q for q in (q_bf16, q_bf16_str, q_f32, q_f16, q_f64, q_cpu_bf16)}
        original = Mock()
        target_mod = SimpleNamespace(adamw_step_fused=original)

        g_embed = {"kind": "adamw", "params": [q_bf16[0], q_bf16_str[0]]}
        g_mixed = {"kind": "adamw", "params": [q_f32[0], q_f16[0], q_f64[0], q_cpu_bf16[0]]}
        g_muon = {"kind": "muon", "params": [muon_p]}

        def compute_adamw(group):
            for p in group["params"]:
                target_mod.adamw_step_fused(*quads[id(p)], *scalars)

        opt = SimpleNamespace(
            param_groups=[g_muon, g_embed, g_mixed],
            _compute_adamw=compute_adamw,
            step=lambda: (opt._compute_adamw(g_embed), opt._compute_adamw(g_mixed)),
        )
        recorded = []

        def fake_multi(handles_arr, coeffs_arr, count):
            recorded.append((list(handles_arr), list(coeffs_arr), count))
            return 1

        fake_ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=fake_multi),
            check_nonneg=lambda status: status if status >= 0 else self.fail("unexpected error"),
        )
        fake_fire = SimpleNamespace(_ffi=fake_ffi, float32=torch.float32)
        grad_scale = 0.5
        stats = fire_optim_cuda.install_multi_adamw(
            fake_fire, opt, grad_scale_getter=lambda: grad_scale, target_module=target_mod
        )

        self.assertTrue(stats["enabled"])
        self.assertEqual(
            stats["param_ids"],
            {id(q_bf16[0]), id(q_bf16_str[0]), id(q_f32[0]), id(q_f16[0])},
        )
        self.assertEqual(opt._fire_deferred_param_ids, stats["param_ids"])

        opt.step()
        self.assertEqual(len(recorded), 1)
        handles, coeffs, count = recorded[0]
        self.assertEqual(count, 4)
        self.assertEqual(
            handles,
            [100, 101, 102, 103, 110, 111, 112, 113, 120, 121, 122, 123, 130, 131, 132, 133],
        )
        for item_idx in range(4):
            self.assertAlmostEqual(coeffs[item_idx * 7 + 6], grad_scale, places=7)
        self.assertEqual(stats["batches"], 1)
        self.assertEqual(stats["applied"], 4)
        self.assertEqual(stats["fallbacks"], 0)
        # Ineligible float64 and CPU bf16 params still run through the original eager step.
        self.assertEqual(original.call_count, 2)
        self.assertIs(original.call_args_list[0].args[0], q_f64[0])
        self.assertIs(original.call_args_list[1].args[0], q_cpu_bf16[0])

    def test_multi_adamw_bfloat16_only_group_and_fallback_grad_scaling(self):
        class ScalableParam(Parameter):
            def __mul__(self, scale):
                return ("scaled", self._handle, scale)

        q_bf16 = tuple(ScalableParam(200 + i, dtype=torch.bfloat16) for i in range(4))
        q_f16 = tuple(ScalableParam(210 + i, dtype="f16") for i in range(4))
        g_f64 = ScalableParam(221, dtype=torch.float64)
        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (4, 0.01, 0.9, 0.99, 1e-8, 0.01))
        original = Mock()
        target_mod = SimpleNamespace(adamw_step_fused=original)
        g0 = {"kind": "adamw", "params": [q_bf16[0], q_f16[0]]}

        def compute_adamw(_group):
            target_mod.adamw_step_fused(*q_bf16, *scalars)
            target_mod.adamw_step_fused(*q_f16, *scalars)
            # Unsupported float64 grad on tracked bf16 param falls back without scaling.
            target_mod.adamw_step_fused(q_bf16[0], g_f64, q_bf16[2], q_bf16[3], *scalars)

        opt = SimpleNamespace(param_groups=[g0], _compute_adamw=compute_adamw)
        multi = Mock(return_value=0)
        fake_ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=multi),
            check_nonneg=lambda status: status,
        )
        fake_fire = SimpleNamespace(_ffi=fake_ffi, float32=torch.float32)
        stats = fire_optim_cuda.install_multi_adamw(
            fake_fire, opt, grad_scale_getter=lambda: 0.25, target_module=target_mod
        )

        self.assertTrue(stats["enabled"])
        self.assertEqual(stats["param_ids"], {id(q_bf16[0]), id(q_f16[0])})

        opt._compute_adamw(g0)
        multi.assert_called_once()
        self.assertEqual(original.call_count, 3)
        # Immediate fallback for float64 grad happens first, unscaled.
        self.assertIs(original.call_args_list[0].args[1], g_f64)
        # Flush status==0 fallbacks scale both bf16 and f16 gradients.
        self.assertEqual(original.call_args_list[1].args[1], ("scaled", 201, 0.25))
        self.assertEqual(original.call_args_list[2].args[1], ("scaled", 211, 0.25))
        self.assertEqual(stats["fallbacks"], 3)

    def test_fused_adamw_accepts_bf16_f16_and_rejects_f64_i32(self):
        original = Mock()
        native = Mock(return_value=1)
        target_mod = SimpleNamespace(adamw_step_fused=original)
        fake_ffi = SimpleNamespace(
            get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_step=native),
            check_nonneg=lambda status: status,
        )
        fake_fire = SimpleNamespace(_ffi=fake_ffi, float32=torch.float32)
        counts = fire_optim_cuda.install_fused_adamw(target_mod, fire_mod=fake_fire)
        scalars = tuple(torch.tensor(v, dtype=torch.float32) for v in (5, 0.01, 0.9, 0.99, 1e-8, 0.01))

        for dtypes in (
            (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16),
            ("bf16", "bf16", "f32", "f32"),
            (torch.float16, "f16", "f32", "f16"),
        ):
            quad = self._make_quad(300, dtypes=dtypes)
            target_mod.adamw_step_fused(*quad, *scalars)
        self.assertEqual(counts["applied"], 3)
        self.assertEqual(counts["skipped"], 0)
        original.assert_not_called()

        for bad_dt in (torch.float64, torch.int32):
            quad = self._make_quad(400, dtypes=(bad_dt, torch.bfloat16, torch.bfloat16, torch.bfloat16))
            target_mod.adamw_step_fused(*quad, *scalars)
        self.assertEqual(counts["applied"], 3)
        self.assertEqual(counts["skipped"], 2)
        self.assertEqual(original.call_count, 2)


if __name__ == "__main__":
    unittest.main()
