"""Autocast keeps norm-upcast f32 activations on the f16/bf16-input FP32-weight fast paths."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire
from fire import _ffi, _fused_transformer as ft1, _fused_transformer_v2 as ft2

FAST_SYMBOLS = ("fire_op_linear_fp32_grad", "fire_qkv_linear_fp32_grad")


class _FastPathHit(Exception):
    def __init__(self, dtype: str, fp32_out: bool | None) -> None:
        super().__init__(dtype)
        self.dtype = dtype
        self.fp32_out = fp32_out


class _SpyLib:
    """Delegates to the real lib but raises `_FastPathHit(input dtype, fp32_out flag)` on fast-path symbols."""

    def __init__(self, real: object) -> None:
        self._real = real

    def __getattr__(self, name: str) -> object:
        if name in FAST_SYMBOLS:
            def spy(x_handle: int, *args: object) -> int:
                code = self._real.fire_tensor_dtype(x_handle)
                flag = bool(args[1]) if name == "fire_op_linear_fp32_grad" else None
                raise _FastPathHit(_ffi.CODE_TO_DTYPE.get(code, str(code)), flag)
            return spy
        return getattr(self._real, name)


class AutocastFastPathGateTests(unittest.TestCase):
    """CPU-runnable: pretend tensors are CUDA and spy on the fused FFI symbols.

    The spy relies on callers resolving the lib via the `_ffi.get_lib` module attribute.
    """

    def _reached(self, call) -> tuple[str, bool | None] | None:
        spy = _SpyLib(_ffi.get_lib())
        with mock.patch.object(ft1, "_is_cuda", lambda t: True), \
             mock.patch.object(ft2, "_is_cuda", lambda t: True), \
             mock.patch.object(_ffi, "get_lib", lambda: spy):
            try:
                call()
            except _FastPathHit as hit:
                return hit.dtype, hit.fp32_out
        return None

    def _reached_dtype(self, call) -> str | None:
        hit = self._reached(call)
        return hit and hit[0]

    def _check(self, call) -> None:
        with fire.autocast("cuda", dtype="bf16"):
            self.assertEqual(self._reached_dtype(call), "bf16")
            with fire.autocast("cuda", dtype="bf16", enabled=False):
                self.assertIsNone(self._reached_dtype(call))
        self.assertIsNone(self._reached_dtype(call))
        with fire.autocast("cuda", dtype="f32"):
            self.assertIsNone(self._reached_dtype(call))

    def test_linear_fp32_grad(self) -> None:
        x, w = fire.randn(4, 8), fire.randn(6, 8)
        self._check(lambda: ft1.linear_fp32_grad(x, w))

    def test_qkv_linear_fp32_grad(self) -> None:
        x = fire.randn(4, 8)
        wq, wk, wv = fire.randn(6, 8), fire.randn(6, 8), fire.randn(6, 8)
        self._check(lambda: ft2.qkv_linear_fp32_grad(x, wq, wk, wv))

    def test_installed_fp32_linear_forward(self) -> None:
        layer = fire.nn.Linear(8, 6)
        self.assertEqual(ft1.install_fp32_linear_weights(layer), 1)
        x = fire.randn(4, 8)
        self._check(lambda: layer.forward(x))

    def _check_fp32_out(self, call) -> None:
        # Float8Linear rule: under autocast fp32_out promotes only f16 outputs.
        with fire.autocast("cuda", dtype="bf16"):
            self.assertEqual(self._reached(call), ("bf16", False))
        with fire.autocast("cuda", dtype="f16"):
            self.assertEqual(self._reached(call), ("f16", True))
        self.assertIsNone(self._reached(call))

    def test_fp32_out_under_autocast(self) -> None:
        x, w = fire.randn(4, 8), fire.randn(6, 8)
        self._check_fp32_out(lambda: ft1.linear_fp32_grad(x, w, fp32_out=True))

    def test_installed_fp32_out_module_under_autocast(self) -> None:
        layer = fire.nn.Linear(8, 6)
        self.assertEqual(ft1.install_fp32_linear_weights(layer, fp32_out_modules=[layer]), 1)
        x = fire.randn(4, 8)
        self._check_fp32_out(lambda: layer.forward(x))

    def test_explicit_bf16_input_keeps_fp32_out(self) -> None:
        x, w = fire.randn(4, 8).to(dtype="bf16"), fire.randn(6, 8)
        with fire.autocast("cuda", dtype="bf16"):
            self.assertEqual(self._reached(lambda: ft1.linear_fp32_grad(x, w, fp32_out=True)), ("bf16", True))

    def test_non_f32_weight_is_not_cast(self) -> None:
        x, w = fire.randn(4, 8), fire.randn(6, 8).to(dtype="bf16")
        with fire.autocast("cuda", dtype="bf16"):
            self.assertIsNone(self._reached_dtype(lambda: ft1.linear_fp32_grad(x, w)))


def _cos(a: fire.Tensor, b: fire.Tensor) -> float:
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float(((a * b).sum() / ((a * a).sum().sqrt() * (b * b).sum().sqrt() + 1e-12)).item())


def _finite(t: fire.Tensor) -> bool:
    t = t.float()
    return bool(((t - t) == 0).all().item())


@unittest.skipUnless(fire.cuda_is_available(), "CUDA not available")
class AutocastFastPathCudaParityTests(unittest.TestCase):
    def _run(self, fast: bool, symbol: str = "fire_qkv_linear_fp32_grad", inner=None) -> list[fire.Tensor]:
        real, calls = _ffi.get_lib(), []

        class _CountingLib:
            def __getattr__(self, name: str) -> object:
                if name == symbol:
                    calls.append(name)
                return getattr(real, name)

        with mock.patch.object(_ffi, "get_lib", lambda: _CountingLib()):
            out = (inner or self._run_inner)(fast)
        self.assertEqual(bool(calls), fast)
        return out

    def _run_inner(self, fast: bool) -> list[fire.Tensor]:
        fire.manual_seed(0)
        x = fire.randn(16, 64, device="cuda:0").to(dtype="bf16")
        ws = [fire.randn(32, 64, device="cuda:0").mul(0.1).detach().requires_grad_(True) for _ in range(3)]
        with fire.autocast("cuda", dtype="bf16"):
            h = fire.rms_norm(x, (64,))
            self.assertEqual(str(h.dtype), "f32")
            if fast:
                outs = ft2.qkv_linear_fp32_grad(h, *ws)
            else:
                outs = tuple(ft1._linear_general(h, w, None, fp32_out=False) for w in ws)
        sum(o.float().square().sum() for o in outs).backward()
        return [*outs, *(w.grad for w in ws)]

    def _lm_head_inner(self, fast: bool) -> list[fire.Tensor]:
        fire.manual_seed(0)
        x = fire.randn(16, 64, device="cuda:0").to(dtype="bf16")
        w = fire.randn(48, 64, device="cuda:0").mul(0.1).detach().requires_grad_(True)
        with fire.autocast("cuda", dtype="bf16"):
            h = fire.rms_norm(x, (64,))
            if fast:
                out = ft1.linear_fp32_grad(h, w, fp32_out=True)
            else:
                out = ft1._linear_general(h, w, None, fp32_out=True)
        self.assertEqual(str(out.dtype), "bf16")
        out.float().square().sum().backward()
        return [out, w.grad]

    def test_lm_head_fp32_out_matches_autocast_fallback(self) -> None:
        self._assert_parity("fire_op_linear_fp32_grad", self._lm_head_inner)

    def test_qkv_matches_autocast_fallback(self) -> None:
        self._assert_parity("fire_qkv_linear_fp32_grad", None)

    def _assert_parity(self, symbol: str, inner) -> None:
        before = fire.execution_stats()["cpu_fallback_ops"]
        fast = self._run(True, symbol, inner)
        delta = fire.execution_stats()["cpu_fallback_ops"] - before
        ref = self._run(False, symbol, inner)
        self.assertEqual(delta, 0)
        for a, b in zip(fast, ref):
            self.assertTrue(_finite(a))
            self.assertGreaterEqual(_cos(a, b), 0.9995)


if __name__ == "__main__":
    unittest.main()
