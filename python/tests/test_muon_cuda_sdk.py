"""Unit tests for native CUDA Muon SDK hooks, workspace planning, state sync, and deferred GradScaler."""

from __future__ import annotations

import ast
from collections import defaultdict
from contextlib import nullcontext
import ctypes
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire
from fire import _ffi, _muon_cuda, nn_utils_ext


class _FakeCudaTensor:
    """Lightweight mock tensor simulating CUDA FP32 buffers on a CPU-only test host."""

    _next_handle = 1000

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        device: str = "cuda:0",
        dtype: str = "f32",
        requires_grad: bool = False,
        contiguous: bool = True,
        fill: float = 0.0,
    ) -> None:
        _FakeCudaTensor._next_handle += 1
        self._handle = _FakeCudaTensor._next_handle
        self.shape = tuple(shape)
        self.device = device
        self.dtype = dtype
        self.requires_grad = requires_grad
        self._contiguous = contiguous
        self.fill_value = float(fill)
        self.grad: _FakeCudaTensor | None = None
        self.copied_from: list[_FakeCudaTensor] = []
        self.to_calls: list[tuple[str, str]] = []
        self.mul_calls: list[float] = []

    @property
    def handle(self) -> int:
        return self._handle

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> _FakeCudaTensor:
        if self._contiguous:
            return self
        return _FakeCudaTensor(self.shape, device=self.device, dtype=self.dtype, fill=self.fill_value)

    def select(self, dim: int, index: int) -> _FakeCudaTensor:
        assert dim == 0 and 0 <= index < self.shape[0]
        return _FakeCudaTensor(self.shape[1:], device=self.device, dtype=self.dtype, fill=self.fill_value)

    def detach(self) -> _FakeCudaTensor:
        return self

    def to(self, *, device: str | None = None, dtype: str | None = None) -> _FakeCudaTensor:
        dev = self.device if device is None else str(device)
        dt = self.dtype if dtype is None else str(dtype)
        self.to_calls.append((dev, dt))
        return _FakeCudaTensor(self.shape, device=dev, dtype=dt, fill=self.fill_value)

    def copy_(self, src: _FakeCudaTensor) -> _FakeCudaTensor:
        assert self.shape == src.shape and self.device == src.device and self.dtype == src.dtype
        self.fill_value = src.fill_value
        self.copied_from.append(src)
        return self

    def zero_(self) -> _FakeCudaTensor:
        self.fill_value = 0.0
        return self

    def __mul__(self, scalar: float) -> _FakeCudaTensor:
        self.mul_calls.append(float(scalar))
        return _FakeCudaTensor(
            self.shape, device=self.device, dtype=self.dtype, fill=self.fill_value * float(scalar)
        )


def _fake_swap_data(obj: _FakeCudaTensor, view: _FakeCudaTensor, req: bool, _name: str) -> None:
    obj._handle = view._handle
    obj.requires_grad = req


def _make_fake_fire(native_fn: object) -> SimpleNamespace:
    def fake_stack(tensors: list[_FakeCudaTensor]) -> _FakeCudaTensor:
        t0 = tensors[0]
        return _FakeCudaTensor((len(tensors), *t0.shape), device=t0.device, dtype=t0.dtype)

    def fake_zeros(shape: tuple[int, ...], *, device: str = "cuda:0", dtype: str = "f32") -> _FakeCudaTensor:
        return _FakeCudaTensor(shape, device=device, dtype=dtype, fill=0.0)

    empty_calls: list[tuple[tuple[int, ...], str, str]] = []
    empty_refs: list[weakref.ref[_FakeCudaTensor]] = []

    def fake_empty(shape: tuple[int, ...], *, device: str = "cuda:0", dtype: str = "f32") -> _FakeCudaTensor:
        out = _FakeCudaTensor(shape, device=device, dtype=dtype)
        empty_calls.append((tuple(shape), str(device), str(dtype)))
        empty_refs.append(weakref.ref(out))
        return out

    fake_lib = SimpleNamespace(fire_muon_f32_cuda_step=native_fn)
    fake_ffi = SimpleNamespace(get_lib=lambda: fake_lib, check_nonneg=lambda s: int(s))
    return SimpleNamespace(
        _ffi=fake_ffi,
        float32="f32",
        no_grad=nullcontext,
        stack=fake_stack,
        zeros=fake_zeros,
        empty=fake_empty,
        empty_calls=empty_calls,
        empty_refs=empty_refs,
    )


class _MockMuonOptimizer:
    def __init__(self, groups: list[dict[str, object]]) -> None:
        self.param_groups = groups
        self.state: defaultdict[object, dict[str, object]] = defaultdict(dict)
        self.fallback_reduce_calls: list[tuple[dict[str, object], int]] = []
        self.fallback_compute_calls: list[tuple[dict[str, object], object, object, int, list[float]]] = []

    def _reduce_muon(self, group: dict[str, object], world_size: int) -> object:
        self.fallback_reduce_calls.append((group, world_size))
        return [p.grad.fill_value for p in group["params"]]  # type: ignore[index,attr-defined]

    def _compute_muon(self, group: dict[str, object], info: object, gather_list: object, rank: int) -> str:
        seen = [p.grad.fill_value for p in group["params"]]  # type: ignore[index,attr-defined]
        self.fallback_compute_calls.append((group, info, gather_list, rank, seen))
        return "fallback_done"

    def step(self) -> None:
        with fire.no_grad():
            for group in self.param_groups:
                info = self._reduce_muon(group, 1)
                self._compute_muon(group, info, None, 0)

    def load_state_dict(self, sd: dict[str, object]) -> None:
        # Mimic PyTorch Optimizer.load_state_dict replacing group dict instances and state tensors.
        new_groups = []
        for cur, saved in zip(self.param_groups, sd["param_groups"]):  # type: ignore[arg-type]
            new_groups.append({**saved, "params": list(cur["params"])})  # type: ignore[index,arg-type]
        self.param_groups = new_groups
        self.state = defaultdict(dict)
        for p, st in sd["state"].items():  # type: ignore[attr-defined]
            self.state[p] = dict(st)


class MuonExportsAndFfiBindingTests(unittest.TestCase):
    def test_optim_export_coeffs_ffi_signature_and_line_budgets(self) -> None:
        self.assertIn("install_multi_muon", fire.optim.__all__)
        self.assertIs(fire.optim.install_multi_muon, _muon_cuda.install_multi_muon)
        self.assertEqual(len(_muon_cuda.POLAR_EXPRESS_COEFFS), 5)
        for row in _muon_cuda.POLAR_EXPRESS_COEFFS:
            self.assertEqual(len(row), 3)
            self.assertTrue(all(math.isfinite(v) for v in row))

        fire_dir = PYTHON_ROOT / "fire"
        for py_file in sorted(fire_dir.rglob("*.py")):
            lines = len(py_file.read_text(encoding="utf-8").splitlines())
            self.assertLess(lines, 450, f"{py_file.name} has {lines} lines (must be < 450)")
        self.assertLess(len((fire_dir / "_muon_cuda.py").read_text(encoding="utf-8").splitlines()), 320)

        tree = ast.parse((fire_dir / "_ffi_hp.py").read_text(encoding="utf-8"))
        found_spec = None
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Tuple)
                and len(node.elts) == 3
                and isinstance(node.elts[0], ast.Constant)
                and node.elts[0].value == "fire_muon_f32_cuda_step"
            ):
                arg_names = [elt.id for elt in node.elts[1].elts]  # type: ignore[attr-defined]
                ret_name = node.elts[2].id  # type: ignore[attr-defined]
                found_spec = (arg_names, ret_name)
                break
        self.assertEqual(
            found_spec,
            (
                ["U", "U", "U", "U", "PU", "Z", "Z", "Z", "Z", "F", "F", "F", "F", "PF", "Z", "Z", "I", "F"],
                "I",
            ),
        )


class MuonWorkspacePlanTests(unittest.TestCase):
    def test_exact_values_alignment_and_subbatch_bounds(self) -> None:
        cases = [
            (12, 768, 768, 1, True),
            (12, 768, 768, 1, False),
            (12, 768, 3072, 3, True),
            (12, 3072, 768, 3, True),
            (8, 384, 1536, 3, True),
            (16, 64, 128, 3, False),
            (16, 64, 128, 1, True),
        ]
        for batch, rows, cols, chunk, compact in cases:
            d, l = min(rows, cols), max(rows, cols)
            ext_mult = 1 if compact else (4 if chunk > 1 else 2)
            stride = 2 * rows * cols + ext_mult * d * d + l + 1
            budget = (82 if compact else 56) * 1024 * 1024

            for tc_level in (0, 1, 2):
                tile, cap = _muon_cuda.muon_workspace_plan(batch, rows, cols, chunk, compact=compact, tc_level=tc_level)
                if tc_level == 0:
                    exp_tile = min(batch, max(1, budget // (4 * stride)))
                    exp_cap = exp_tile * stride
                else:
                    extra_s = 2 if (tc_level == 2 and chunk > 1) else 1
                    fp16_per = (rows * cols + extra_s * d * d) // 2
                    exp_tile = min(batch, max(1, budget // (4 * (stride + fp16_per))))
                    exp_cap = exp_tile * (stride - 1 + fp16_per) + ((exp_tile + 7) // 8) * 8
                    if exp_tile > 1 and 4 * exp_cap > budget:
                        exp_tile -= 1
                        exp_cap = exp_tile * (stride - 1 + fp16_per) + ((exp_tile + 7) // 8) * 8
                self.assertEqual((tile, cap), (exp_tile, exp_cap))
                if tile > 1:
                    self.assertLessEqual(cap * 4, budget)

                for sub_b in range(1, tile + 1):
                    size = sub_b * rows * cols
                    small = sub_b * d * d
                    norms_off = sub_b * (stride - 1)
                    sx_off = norms_off + ((sub_b + 7) // 8) * 8
                    sx_bytes = sx_off * 4
                    sm_bytes = sx_bytes + size * 2
                    s2_bytes = sm_bytes + small * 2
                    self.assertEqual(sx_bytes % 16, 0)
                    self.assertEqual(sm_bytes % 16, 0)
                    self.assertEqual(s2_bytes % 16, 0)
                    if tc_level == 0:
                        self.assertLessEqual(sub_b * stride, cap)
                    else:
                        extra_s = 2 if (tc_level == 2 and chunk > 1) else 1
                        self.assertLessEqual(sx_off + (size + extra_s * small) // 2, cap)

        # Verify known D12 exact tile counts (both FP32 and budget-aware TC=2).
        self.assertEqual(_muon_cuda.muon_workspace_plan(12, 768, 768, 1, compact=True, tc_level=0)[0], 12)
        self.assertEqual(_muon_cuda.muon_workspace_plan(12, 768, 3072, 3, compact=True, tc_level=0)[0], 4)
        self.assertEqual(_muon_cuda.muon_workspace_plan(12, 768, 768, 1, compact=True, tc_level=2)[0], 9)
        self.assertEqual(_muon_cuda.muon_workspace_plan(12, 768, 3072, 3, compact=True, tc_level=2)[0], 3)

    def test_validation_rejects_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            _muon_cuda.muon_workspace_plan(4, 64, 128, 3, compact=True, tc_level=2)
        for bad_kwargs in (
            dict(batch=0, rows=64, cols=64, chunk=1),
            dict(batch=True, rows=64, cols=64, chunk=1),
            dict(batch=2, rows=16, cols=64, chunk=1),
            dict(batch=2, rows=64, cols=48, chunk=1),
            dict(batch=2, rows=64, cols=64, chunk=0),
            dict(batch=2, rows=64, cols=64, chunk=1, tc_level=-1),
            dict(batch=2, rows=64, cols=64, chunk=1, tc_level=3),
            dict(batch=2, rows=64, cols=64, chunk=1, tc_level=True),
        ):
            with self.assertRaises(ValueError):
                _muon_cuda.muon_workspace_plan(**bad_kwargs)


class MuonInstallAndDispatchTests(unittest.TestCase):
    def test_graceful_disable_on_cpu_unaligned_and_missing_hooks(self) -> None:
        cpu_p = fire.zeros((64, 64), dtype="f32", device="cpu").requires_grad_(True)
        cpu_opt = _MockMuonOptimizer([{"kind": "muon", "params": [cpu_p], "lr": 0.02, "momentum": 0.95, "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5}])
        stats_cpu = fire.optim.install_multi_muon(cpu_opt)
        self.assertFalse(stats_cpu["enabled"])
        self.assertEqual(stats_cpu["param_ids"], set())
        self.assertIsNone(fire.optim.install_multi_muon(cpu_opt, return_engine=True))

        # Unaligned shape (6, 12) on mocked CUDA must also disable cleanly.
        fake_fire = _make_fake_fire(lambda *a: 1)
        small_p = _FakeCudaTensor((6, 12), requires_grad=True)
        small_opt = _MockMuonOptimizer([{"kind": "muon", "params": [small_p], "lr": 0.02, "momentum": 0.95, "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5}])
        stats_small = fire.optim.install_multi_muon(fake_fire, small_opt)
        self.assertFalse(stats_small["enabled"])

        # Missing _reduce_muon / _compute_muon or missing FFI symbol disables cleanly.
        cuda_p = _FakeCudaTensor((64, 64), requires_grad=True)
        no_hook_opt = SimpleNamespace(param_groups=[{"kind": "muon", "params": [cuda_p]}])
        self.assertFalse(fire.optim.install_multi_muon(fake_fire, no_hook_opt)["enabled"])
        no_sym_fire = _make_fake_fire(None)
        valid_opt = _MockMuonOptimizer([{"kind": "muon", "params": [cuda_p]}])
        self.assertFalse(fire.optim.install_multi_muon(no_sym_fire, valid_opt)["enabled"])

    def test_dispatch_tc_flags_env_override_tiling_grad_scale_and_both_call_styles(self) -> None:
        # Verify default tc_level=2, compact bit=4 -> mode_flags=6, budget-aware tiling for 10x(768,3072) -> tile=3 (3,3,3,1).
        recorded: list[tuple[object, ...]] = []

        def fake_native(*args: object) -> int:
            grad_handles = [int(args[4][i]) for i in range(int(args[5]))]  # type: ignore[index,arg-type]
            recorded.append((*args[:4], grad_handles, *args[5:]))
            return 1

        fake_fire = _make_fake_fire(fake_native)
        params = [_FakeCudaTensor((768, 3072), requires_grad=True) for _ in range(10)]
        for i, p in enumerate(params):
            p.grad = _FakeCudaTensor((768, 3072), contiguous=(i % 2 == 0), fill=float(i + 1))
        opt = _MockMuonOptimizer([{
            "kind": "muon", "params": params, "lr": 0.02, "momentum": 0.95,
            "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5,
        }])
        scale_box = [1.0 / 256.0]
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(nn_utils_ext, "_swap_data", side_effect=_fake_swap_data),
        ):
            os.environ.pop("FIRE_MUON_TC", None)
            os.environ.pop("FIRE_MUON_COMPACT", None)
            stats = fire.optim.install_multi_muon(fake_fire, opt, grad_scale_getter=lambda: scale_box[0])
            self.assertTrue(stats["enabled"])
            self.assertTrue(stats["tc"])
            self.assertEqual(stats["tc_level"], 2)
            self.assertTrue(stats["compact"])
            self.assertEqual(stats["param_ids"], {id(p) for p in params})
            self.assertEqual(stats["layouts"], [[10, 768, 3072, 3, 3]])
            # Zero persistent workspace allocated at install time; transient allocation released right after step().
            self.assertEqual(fake_fire.empty_calls, [])
            opt.step()
            self.assertEqual(len(fake_fire.empty_calls), 1)
            self.assertIsNone(fake_fire.empty_refs[0]())

        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["gram_calls"], 1)
        self.assertEqual(len(recorded), 4)
        self.assertEqual([(c[5], c[6]) for c in recorded], [(3, 0), (3, 3), (3, 6), (1, 9)])
        # Check mode_flags = (1 << 2) | 2 = 6, eff_lr = 0.02 * sqrt(1.0), grad_scale = 1/256, chunk = 3.
        for call in recorded:
            self.assertEqual((call[7], call[8]), (768, 3072))
            self.assertAlmostEqual(float(call[11]), 0.02, places=6)  # type: ignore[arg-type]
            self.assertEqual((call[14], call[15], call[16]), (5, 3, 6))
            self.assertAlmostEqual(float(call[17]), 1.0 / 256.0, places=9)  # type: ignore[arg-type]

        # Verify single-arg call style + FIRE_MUON_TC=1 + FIRE_MUON_COMPACT=0 + tall matrix eff_lr scaling.
        recorded2: list[tuple[object, ...]] = []

        def fake_native2(*args: object) -> int:
            recorded2.append(args)
            return 1

        tall_p = _FakeCudaTensor((128, 64), requires_grad=True)
        tall_p.grad = _FakeCudaTensor((128, 64), fill=2.0)
        opt2 = _MockMuonOptimizer([{
            "kind": "muon", "params": [tall_p], "lr": 0.02, "momentum": 0.9,
            "beta2": 0.95, "weight_decay": 0.0, "ns_steps": 5,
        }])
        with (
            patch.dict(os.environ, {"FIRE_MUON_TC": "1", "FIRE_MUON_COMPACT": "0"}, clear=False),
            patch.object(
                _ffi,
                "get_lib",
                return_value=SimpleNamespace(
                    fire_muon_f32_cuda_step=fake_native2,
                    fire_autograd_set_grad_enabled=lambda _v: 1,
                ),
            ),
            patch.object(_muon_cuda, "_resolve_ops", return_value=(nullcontext, fake_fire.stack, fake_fire.zeros, fake_fire.empty)),
            patch.object(nn_utils_ext, "_swap_data", side_effect=_fake_swap_data),
        ):
            engine = fire.optim.install_multi_muon(opt2, return_engine=True)
            self.assertIsNotNone(engine)
            self.assertEqual(engine.stats["tc_level"], 1)
            self.assertFalse(engine.stats["compact"])
            engine.grad_scale = 0.5
            opt2.step()

        self.assertEqual(len(recorded2), 1)
        # compact=False, tc_level=1 -> mode_flags = 1; eff_lr = 0.02 * sqrt(128/64) = 0.02 * sqrt(2).
        self.assertEqual(recorded2[0][16], 1)
        self.assertAlmostEqual(float(recorded2[0][11]), 0.02 * (2.0 ** 0.5), places=6)  # type: ignore[arg-type]
        self.assertAlmostEqual(float(recorded2[0][17]), 0.5, places=6)  # type: ignore[arg-type]

        with patch.dict(os.environ, {"FIRE_MUON_TC": "9"}, clear=False):
            with self.assertRaises(ValueError):
                fire.optim.install_multi_muon(fake_fire, opt2)

    def test_status_zero_fallback_applies_grad_scale_without_mutating_orig_grad(self) -> None:
        fake_fire = _make_fake_fire(lambda *a: 0)
        p0 = _FakeCudaTensor((64, 64), requires_grad=True)
        p1 = _FakeCudaTensor((64, 64), requires_grad=True)
        g0 = _FakeCudaTensor((64, 64), fill=16.0)
        g1 = _FakeCudaTensor((64, 64), fill=-8.0)
        p0.grad, p1.grad = g0, g1
        opt = _MockMuonOptimizer([{
            "kind": "muon", "params": [p0, p1], "lr": 0.02, "momentum": 0.95,
            "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5,
        }])
        with patch.object(nn_utils_ext, "_swap_data", side_effect=_fake_swap_data):
            stats = fire.optim.install_multi_muon(fake_fire, opt, grad_scale_getter=lambda: 0.25)
            opt.step()

        self.assertEqual(stats["calls"], 0)
        self.assertEqual(stats["fallbacks"], 1)
        self.assertEqual(len(opt.fallback_compute_calls), 1)
        _, info_seen, _, _, grads_seen = opt.fallback_compute_calls[0]
        self.assertEqual(info_seen, [4.0, -2.0])
        self.assertEqual(grads_seen, [4.0, -2.0])
        # Original gradients must be restored and unmutated.
        self.assertIs(p0.grad, g0)
        self.assertIs(p1.grad, g1)
        self.assertEqual((g0.fill_value, g1.fill_value), (16.0, -8.0))

        # Partial tile fallback (status == 0 on start > 0) must raise BACKEND_ERROR.
        tile_calls = [0]

        def fail_second_tile(*_args: object) -> int:
            tile_calls[0] += 1
            return 1 if tile_calls[0] == 1 else 0

        fake_fire2 = _make_fake_fire(fail_second_tile)
        params2 = [_FakeCudaTensor((768, 3072), requires_grad=True) for _ in range(6)]
        for p in params2:
            p.grad = _FakeCudaTensor((768, 3072), fill=1.0)
        opt2 = _MockMuonOptimizer([{
            "kind": "muon", "params": params2, "lr": 0.02, "momentum": 0.95,
            "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5,
        }])
        with patch.object(nn_utils_ext, "_swap_data", side_effect=_fake_swap_data):
            fire.optim.install_multi_muon(fake_fire2, opt2)
            with self.assertRaises(_ffi.FireError) as ctx:
                opt2.step()
            self.assertEqual(ctx.exception.code, "BACKEND_ERROR")

    def test_load_state_dict_syncs_buffers_and_survives_group_dict_replacement(self) -> None:
        native_calls = [0]

        def fake_native(*_args: object) -> int:
            native_calls[0] += 1
            return 1

        fake_fire = _make_fake_fire(fake_native)
        p0 = _FakeCudaTensor((64, 64), requires_grad=True)
        p1 = _FakeCudaTensor((64, 64), requires_grad=True)
        p0.grad = _FakeCudaTensor((64, 64), fill=1.0)
        p1.grad = _FakeCudaTensor((64, 64), fill=1.0)
        orig_group = {
            "kind": "muon", "params": [p0, p1], "lr": 0.02, "momentum": 0.95,
            "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5,
        }
        opt = _MockMuonOptimizer([orig_group])
        with patch.object(nn_utils_ext, "_swap_data", side_effect=_fake_swap_data):
            engine = fire.optim.install_multi_muon(fake_fire, opt, return_engine=True)
            persistent_mom = opt.state[p0]["momentum_buffer"]
            persistent_var = opt.state[p0]["second_momentum_buffer"]
            self.assertEqual(persistent_mom.shape, (2, 64, 64))
            self.assertEqual(persistent_var.shape, (2, 64, 1))

            restored_mom = _FakeCudaTensor((2, 64, 64), device="cpu", dtype="f16", fill=3.5)
            restored_var = _FakeCudaTensor((2, 64, 1), device="cpu", dtype="f32", fill=0.25)
            opt.load_state_dict({
                "param_groups": [{
                    "kind": "muon", "lr": 0.01, "momentum": 0.9,
                    "beta2": 0.95, "weight_decay": 0.02, "ns_steps": 5,
                }],
                "state": {p0: {"momentum_buffer": restored_mom, "second_momentum_buffer": restored_var}},
            })

        # Group dict was replaced, buffers were copied and rebound, and step still hits native path.
        self.assertIsNot(opt.param_groups[0], orig_group)
        self.assertIs(opt.state[p0]["momentum_buffer"], persistent_mom)
        self.assertIs(opt.state[p0]["second_momentum_buffer"], persistent_var)
        self.assertEqual(persistent_mom.fill_value, 3.5)
        self.assertEqual(persistent_var.fill_value, 0.25)
        self.assertEqual(restored_mom.to_calls, [("cuda:0", "f32")])
        self.assertEqual(restored_var.to_calls, [("cuda:0", "f32")])

        opt.step()
        self.assertEqual(native_calls[0], 1)
        self.assertEqual(engine.stats["calls"], 1)
        self.assertEqual(opt.fallback_compute_calls, [])

        # Restoring an empty step-0 state must zero stale GPU momentum/variance buffers.
        opt.load_state_dict({
            "param_groups": [{
                "kind": "muon", "lr": 0.01, "momentum": 0.9,
                "beta2": 0.95, "weight_decay": 0.02, "ns_steps": 5,
            }],
            "state": {},
        })
        self.assertIs(opt.state[p0]["momentum_buffer"], persistent_mom)
        self.assertIs(opt.state[p0]["second_momentum_buffer"], persistent_var)
        self.assertEqual(persistent_mom.fill_value, 0.0)
        self.assertEqual(persistent_var.fill_value, 0.0)

    def test_reduce_and_nonzero_rank_fallbacks_apply_deferred_grad_scale(self) -> None:
        p0 = _FakeCudaTensor((64, 64), requires_grad=True)
        p1 = _FakeCudaTensor((64, 64), requires_grad=True)
        g0 = _FakeCudaTensor((64, 64), fill=16.0)
        g1 = _FakeCudaTensor((64, 64), fill=32.0)
        p0.grad, p1.grad = g0, g1
        group = {
            "kind": "muon", "params": [p0, p1], "lr": 0.02,
            "momentum": 0.95, "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5,
        }
        opt = _MockMuonOptimizer([group])
        fake_fire = _make_fake_fire(lambda *_a: 1)
        with patch.object(nn_utils_ext, "_swap_data", side_effect=_fake_swap_data):
            stats = fire.optim.install_multi_muon(fake_fire, opt, grad_scale_getter=lambda: 0.25)

        # Fallback triggered in reduce() (world_size > 1) must apply grad_scale transiently.
        reduced = opt._reduce_muon(group, 2)
        self.assertEqual(reduced, [4.0, 8.0])
        self.assertIs(p0.grad, g0)
        self.assertIs(p1.grad, g1)
        self.assertEqual(stats["fallbacks"], 1)

        # Fallback triggered in compute() with fast info and rank != 0 must scale and call orig_compute cleanly.
        fast_info = opt._reduce_muon(group, 1)
        res = opt._compute_muon(group, fast_info, None, 1)
        self.assertEqual(res, "fallback_done")
        self.assertEqual(opt.fallback_compute_calls[-1][1], [4.0, 8.0])
        self.assertEqual(opt.fallback_compute_calls[-1][3], 1)
        self.assertEqual(opt.fallback_compute_calls[-1][4], [4.0, 8.0])
        self.assertIs(p0.grad, g0)
        self.assertIs(p1.grad, g1)
        self.assertEqual(stats["fallbacks"], 2)


class GradScalerDeferredCustomOptimizerTests(unittest.TestCase):
    def test_grad_scaler_enable_deferred_propagates_and_resets_for_custom_optimizer(self) -> None:
        p_def = SimpleNamespace(handle=501, grad=SimpleNamespace(dtype="f32", device="cuda:0"))
        p_f16 = SimpleNamespace(handle=502, grad=SimpleNamespace(dtype="f16", device="cuda:0"))
        seen_flags: list[list[int] | None] = []
        seen_step_scales: list[float] = []
        state = {"found_inf": 0, "unscale_called": False}

        def fake_unscale_ext(_h, _arr, flags_arr, count, req_scale, out_gs_ptr):
            self.assertEqual(req_scale, 1)
            seen_flags.append([int(flags_arr[i]) for i in range(count)] if flags_arr is not None else None)
            if state["found_inf"]:
                ctypes.cast(out_gs_ptr, ctypes.POINTER(ctypes.c_double))[0] = 1.0
                return 1
            if state["unscale_called"]:
                ctypes.cast(out_gs_ptr, ctypes.POINTER(ctypes.c_double))[0] = 1.0
                return 0
            state["unscale_called"] = True
            has_ro = flags_arr is not None and any(int(flags_arr[i]) for i in range(count))
            ctypes.cast(out_gs_ptr, ctypes.POINTER(ctypes.c_double))[0] = (1.0 / 256.0) if has_ro else 1.0
            return 0

        def fake_update(_h):
            state["unscale_called"] = False
            state["found_inf"] = 0
            return 0

        fake_lib = SimpleNamespace(
            fire_grad_scaler_new=lambda *a: 777,
            fire_grad_scaler_free=lambda _h: 0,
            fire_grad_scaler_unscale_grads_ext=fake_unscale_ext,
            fire_grad_scaler_found_inf=lambda _h: state["found_inf"],
            fire_grad_scaler_update=fake_update,
        )
        with patch.object(_ffi, "get_lib", return_value=fake_lib):
            scaler = fire.amp.GradScaler("cpu", init_scale=256.0)
            scaler.enable_deferred([id(p_def)])

            # Unwired non-AdamW optimizer (no _fire_deferred_param_ids) must unscale in place (flags=None).
            unwired_opt = SimpleNamespace(
                param_groups=[{"params": [p_def, p_f16]}],
                step=lambda: seen_step_scales.append(scaler.grad_scale),
            )
            self.assertTrue(scaler.step(unwired_opt))
            self.assertIsNone(seen_flags[-1])
            self.assertAlmostEqual(seen_step_scales[-1], 1.0, places=9)
            scaler.update()

            # Wired custom optimizer (e.g. install_multi_muon / install_multi_adamw with grad_scale_getter).
            opt = SimpleNamespace(
                param_groups=[{"params": [p_def, p_f16]}],
                _fire_deferred_param_ids={id(p_def)},
                step=lambda: seen_step_scales.append(scaler.grad_scale),
            )

            # Finite step: unscale_() sets grad_scale = 1/256, survives unwired unscale_(), step() preserves it, update() resets it.
            scaler.unscale_(opt)
            self.assertEqual(seen_flags[-1], [1, 0])
            self.assertAlmostEqual(scaler.grad_scale, 1.0 / 256.0, places=9)
            scaler.unscale_(unwired_opt)
            self.assertIsNone(seen_flags[-1])
            self.assertAlmostEqual(scaler.grad_scale, 1.0 / 256.0, places=9)
            self.assertTrue(scaler.step(opt))
            self.assertEqual(len(seen_step_scales), 2)
            self.assertAlmostEqual(seen_step_scales[-1], 1.0 / 256.0, places=9)
            scaler.update()
            self.assertEqual(scaler.grad_scale, 1.0)

            # Overflow step: resets grad_scale to 1.0 and skips optimizer.step().
            state["found_inf"] = 1
            self.assertFalse(scaler.step(opt))
            self.assertEqual(scaler.grad_scale, 1.0)
            self.assertEqual(len(seen_step_scales), 2)
            scaler.update()
            self.assertEqual(scaler.grad_scale, 1.0)


if __name__ == "__main__":
    unittest.main()
