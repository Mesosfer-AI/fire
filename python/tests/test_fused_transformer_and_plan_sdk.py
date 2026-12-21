"""Unit tests for fused transformer functional SDK, CUDA TrainingPlan, and BF16 capability check."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire
from fire import _ffi, device_backends, gpu_async, nn
from fire.nn import functional as F


class _MockCudaTensor(fire.Tensor):
    """Lightweight Tensor subclass recording native CUDA fast-path invocations on CPU-only hosts."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        device: str = "cuda:0",
        dtype: str = "f16",
        contiguous: bool = True,
        log: list[tuple[str, tuple[object, ...]]] | None = None,
    ) -> None:
        self._handle = 0
        self._shape = tuple(shape)
        self._device = device
        self._dtype = dtype
        self._contiguous = contiguous
        self._log = log if log is not None else []

    def __del__(self) -> None:
        self._handle = 0

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    def is_contiguous(self) -> bool:
        return self._contiguous

    def contiguous(self) -> _MockCudaTensor:
        self._log.append(("contiguous", (self._shape,)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, contiguous=True, log=self._log)

    def reshape(self, *shape: int) -> _MockCudaTensor:
        dims = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (list, tuple)) else tuple(shape)
        self._log.append(("reshape", (dims,)))
        return _MockCudaTensor(dims, device=self._device, dtype=self._dtype, contiguous=True, log=self._log)

    def to(self, *args: object, device: object = None, dtype: object = None, **kwargs: object) -> _MockCudaTensor:
        _ = (args, kwargs)
        dt = self._dtype if dtype is None else str(dtype)
        dev = self._device if device is None else str(device)
        self._log.append(("to", (dev, dt)))
        return _MockCudaTensor(self._shape, device=dev, dtype=dt, contiguous=self._contiguous, log=self._log)

    def float(self) -> _MockCudaTensor:
        self._log.append(("float", ()))
        return _MockCudaTensor(self._shape, device=self._device, dtype="f32", contiguous=self._contiguous, log=self._log)

    def tanh(self) -> _MockCudaTensor:
        self._log.append(("tanh", ()))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, contiguous=self._contiguous, log=self._log)

    def __add__(self, other: object) -> _MockCudaTensor:
        self._log.append(("add", (getattr(other, "dtype", type(other).__name__),)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, contiguous=self._contiguous, log=self._log)

    def __mul__(self, other: object) -> _MockCudaTensor:
        self._log.append(("mul", (other,)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, contiguous=self._contiguous, log=self._log)

    def __truediv__(self, other: object) -> _MockCudaTensor:
        self._log.append(("truediv", (other,)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, contiguous=self._contiguous, log=self._log)

    def linear_fp32_grad(self, weight: _MockCudaTensor, fp32_out: bool = False) -> _MockCudaTensor:
        self._log.append(("linear_fp32_grad", (self._shape, weight._shape, fp32_out)))
        out_shape = (*self._shape[:-1], weight._shape[0])
        return _MockCudaTensor(out_shape, device=self._device, dtype="f32" if fp32_out else self._dtype, log=self._log)

    def matmul_fp32_out(self, other: _MockCudaTensor) -> _MockCudaTensor:
        self._log.append(("matmul_fp32_out", (self._shape, other._shape)))
        return _MockCudaTensor((self._shape[0], other._shape[1]), device=self._device, dtype="f32", log=self._log)

    def relu2(self) -> _MockCudaTensor:
        self._log.append(("relu2", (self._shape, self._dtype)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, log=self._log)

    def scaled_relu2(self) -> _MockCudaTensor:
        self._log.append(("scaled_relu2", (self._shape,)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, log=self._log)

    def mlp_residual4(self, projection: _MockCudaTensor) -> _MockCudaTensor:
        self._log.append(("mlp_residual4", (self._shape, projection._dtype)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, log=self._log)

    def residual_rms768(self, branch: _MockCudaTensor, eps: float = 1e-5) -> tuple[_MockCudaTensor, _MockCudaTensor]:
        self._log.append(("residual_rms768", (self._shape, branch._dtype, eps)))
        norm_dt = "bf16" if (self._dtype == "bf16" or (self._dtype == "f32" and branch._dtype == "bf16")) else "f16"
        return (
            _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, log=self._log),
            _MockCudaTensor(self._shape, device=self._device, dtype=norm_dt, log=self._log),
        )

    def mix_rms768(
        self, branch: _MockCudaTensor, a: _MockCudaTensor, b: _MockCudaTensor, eps: float = 1e-5
    ) -> tuple[_MockCudaTensor, _MockCudaTensor]:
        self._log.append(("mix_rms768", (self._shape, a._shape, b._shape, eps)))
        norm_dt = "bf16" if (self._dtype == "bf16" or (self._dtype == "f32" and branch._dtype == "bf16")) else "f16"
        return (
            _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, log=self._log),
            _MockCudaTensor(self._shape, device=self._device, dtype=norm_dt, log=self._log),
        )

    def softcap15(self) -> _MockCudaTensor:
        self._log.append(("softcap15", (self._shape,)))
        return _MockCudaTensor(self._shape, device=self._device, dtype="f32", log=self._log)

    def unsqueeze(self, dim: int) -> _MockCudaTensor:
        self._log.append(("unsqueeze", (dim,)))
        idx = dim if dim >= 0 else len(self._shape) + 1 + dim
        out_shape = (*self._shape[:idx], 1, *self._shape[idx:])
        return _MockCudaTensor(out_shape, device=self._device, dtype=self._dtype, contiguous=self._contiguous, log=self._log)

    def sigmoid_gated_add(self, ve: _MockCudaTensor, gate: _MockCudaTensor, scale: float = 3.0) -> _MockCudaTensor:
        self._log.append(("sigmoid_gated_add", (self._shape, ve._shape, gate._shape, self._dtype, gate._dtype, scale)))
        return _MockCudaTensor(self._shape, device=self._device, dtype=self._dtype, log=self._log)


def _rms_norm_np(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = x.astype(np.float32)
    rms = np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    return (x32 / rms).astype(np.float32)


def _rms_norm_backward_np(x: np.ndarray, grad_out: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    x32 = x.astype(np.float32)
    g32 = grad_out.astype(np.float32)
    inv_rms = 1.0 / np.sqrt(np.mean(x32 * x32, axis=-1, keepdims=True) + np.float32(eps))
    n = x32 * inv_rms
    dot = np.mean(g32 * n, axis=-1, keepdims=True)
    return ((g32 - n * dot) * inv_rms).astype(np.float32)


class TestExports(unittest.TestCase):
    def test_functional_tensor_and_cuda_exports(self) -> None:
        expected_f = (
            "linear_fp32_grad", "matmul_fp32_out", "relu2", "scaled_relu2", "mlp_residual4",
            "residual_rms_norm", "mix_rms_norm", "logit_softcap", "sigmoid_gated_add", "install_fp32_linear_weights",
            "softcap_cross_entropy", "embedding_cast", "qkv_linear_fp32_grad", "qk_rope_rms_norm", "fp8_quantize",
            "fp8_linear", "fp8_qkv_linear",
        )
        for name in expected_f:
            self.assertTrue(hasattr(F, name), f"missing fire.nn.functional.{name}")
            self.assertTrue(hasattr(fire.F, name), f"missing fire.F.{name}")
            self.assertIn(name, F.__all__)
            self.assertIn(name, fire.functional_longtail.__all__)

        self.assertTrue(callable(getattr(fire.Tensor, "relu2", None)))
        self.assertTrue(callable(getattr(fire.Tensor, "sigmoid_gated_add", None)))
        self.assertTrue(callable(getattr(fire.Tensor, "softcap_cross_entropy", None)))
        self.assertTrue(callable(getattr(fire.Tensor, "qkv_linear_fp32_grad", None)))
        self.assertTrue(callable(getattr(fire.Tensor, "fp8_quantize", None)))
        self.assertTrue(callable(getattr(fire.Tensor, "fp8_linear", None)))
        self.assertTrue(callable(getattr(fire.Tensor, "fp8_qkv_linear", None)))

        self.assertIs(fire.Tensor.residual_rms_norm, fire.Tensor.residual_rms768)
        self.assertIs(fire.Tensor.mix_rms_norm, fire.Tensor.mix_rms768)
        self.assertIs(fire.cuda.training_plan, gpu_async.cuda_training_plan)
        self.assertIs(fire.cuda.TrainingPlan, gpu_async.CudaTrainingPlan)
        self.assertIn("training_plan", fire.cuda.__all__)
        self.assertIn("TrainingPlan", fire.cuda.__all__)
        self.assertIn("cuda_training_plan", gpu_async.__all__)
        self.assertIn("CudaTrainingPlan", gpu_async.__all__)


class TestFusedTransformerCPU(unittest.TestCase):
    def test_linear_fp32_grad_ranks_bias_and_backward(self) -> None:
        rng = np.random.default_rng(7)
        for in_shape in ((8,), (3, 8), (2, 4, 8)):
            for with_bias in (False, True):
                for fp32_out in (False, True):
                    x_np = rng.standard_normal(in_shape).astype(np.float16)
                    w_np = rng.standard_normal((6, 8)).astype(np.float32)
                    b_np = rng.standard_normal((6,)).astype(np.float32) if with_bias else None

                    x = fire.from_numpy(x_np).requires_grad_(True)
                    w = fire.from_numpy(w_np).requires_grad_(True)
                    b = fire.from_numpy(b_np).requires_grad_(True) if b_np is not None else None

                    y = F.linear_fp32_grad(x, w, b, fp32_out=fp32_out)
                    self.assertEqual(tuple(y.shape), (*in_shape[:-1], 6))
                    self.assertEqual(str(y.dtype), "f32" if fp32_out else "f16")

                    w16 = w_np.astype(np.float16).astype(np.float32)
                    ref = x_np.astype(np.float32) @ w16.T
                    if b_np is not None:
                        ref = ref + b_np
                    np.testing.assert_allclose(y.detach().float().numpy(), ref, atol=2e-2, rtol=2e-2)

                    go_np = rng.standard_normal(y.shape).astype(np.float32)
                    go = fire.from_numpy(go_np if fp32_out else go_np.astype(np.float16))
                    y.backward(go)

                    self.assertEqual(str(x.grad.dtype), "f16")
                    self.assertEqual(str(w.grad.dtype), "f32")
                    ref_dx = go_np @ w16
                    ref_dw = go_np.reshape(-1, 6).T @ x_np.astype(np.float32).reshape(-1, 8)
                    np.testing.assert_allclose(x.grad.detach().float().numpy(), ref_dx, atol=3e-2, rtol=3e-2)
                    np.testing.assert_allclose(w.grad.detach().numpy(), ref_dw, atol=3e-2, rtol=3e-2)
                    if b is not None:
                        self.assertEqual(str(b.grad.dtype), "f32")
                        ref_db = go_np.reshape(-1, 6).sum(axis=0)
                        np.testing.assert_allclose(b.grad.detach().numpy(), ref_db, atol=3e-2, rtol=3e-2)

        with self.assertRaises(_ffi.FireError) as ctx:
            F.linear_fp32_grad(fire.zeros((2, 5)), fire.zeros((6, 4)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.linear_fp32_grad(fire.tensor(1.0), fire.zeros((6, 1)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.linear_fp32_grad(fire.zeros((2, 4)), fire.zeros((2, 3, 4)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")

    def test_linear_fp32_grad_cpu_fp16_overflow_safety(self) -> None:
        x = fire.from_numpy(np.full((16, 128), 64.0, dtype=np.float16)).requires_grad_(True)
        w = fire.from_numpy(np.full((16, 128), 12.0, dtype=np.float32)).requires_grad_(True)
        y = F.linear_fp32_grad(x, w, fp32_out=True)
        self.assertEqual(str(y.dtype), "f32")
        np.testing.assert_allclose(y.detach().numpy(), np.full((16, 16), 98304.0, dtype=np.float32), atol=1e-2)
        y.backward(fire.from_numpy(np.full((16, 16), 1.0 / 64.0, dtype=np.float32)))
        self.assertEqual(str(w.grad.dtype), "f32")
        self.assertEqual(str(x.grad.dtype), "f16")
        np.testing.assert_allclose(w.grad.detach().numpy(), np.full((16, 128), 16.0, dtype=np.float32), atol=1e-3)
        np.testing.assert_allclose(x.grad.detach().float().numpy(), np.full((16, 128), 3.0, dtype=np.float32), atol=1e-2)

    def test_matmul_fp32_out_2d_3d_and_fp16_overflow_safety(self) -> None:
        a_np = np.full((2, 4, 64), 32.0, dtype=np.float16)
        b_np = np.full((64, 8), 40.0, dtype=np.float16)
        a = fire.from_numpy(a_np).requires_grad_(True)
        b = fire.from_numpy(b_np).requires_grad_(True)
        y = F.matmul_fp32_out(a, b)
        self.assertEqual(str(y.dtype), "f32")
        self.assertEqual(tuple(y.shape), (2, 4, 8))
        np.testing.assert_allclose(y.detach().numpy(), np.full((2, 4, 8), 81920.0, dtype=np.float32), atol=1e-2)
        y.backward(fire.from_numpy(np.full((2, 4, 8), 0.01, dtype=np.float32)))
        self.assertEqual(str(a.grad.dtype), "f16")
        self.assertEqual(str(b.grad.dtype), "f16")
        np.testing.assert_allclose(a.grad.detach().float().numpy(), np.full((2, 4, 64), 3.2, dtype=np.float32), atol=1e-1)
        np.testing.assert_allclose(b.grad.detach().float().numpy(), np.full((64, 8), 2.56, dtype=np.float32), atol=1e-1)

    def test_scaled_relu2_fp16_large_input_and_backward(self) -> None:
        x_np = np.array([-5.0, -0.5, 0.0, 2.0, 10.0, 400.0], dtype=np.float16)
        x = fire.from_numpy(x_np).requires_grad_(True)
        y = F.scaled_relu2(x)
        self.assertEqual(str(y.dtype), "f16")
        expected_y = np.square(np.maximum(x_np.astype(np.float32), 0.0) * 0.5)
        np.testing.assert_allclose(y.detach().float().numpy(), expected_y, atol=1e-2, rtol=1e-2)
        self.assertTrue(np.isfinite(y.detach().float().numpy()).all())

        y.sum().backward()
        expected_dx = np.where(x_np > 0, 0.5 * x_np.astype(np.float32), 0.0)
        np.testing.assert_allclose(x.grad.detach().float().numpy(), expected_dx, atol=1e-2, rtol=1e-2)

        x_big = fire.from_numpy(np.array([400.0], dtype=np.float16)).requires_grad_(True)
        y_big = F.scaled_relu2(x_big)
        self.assertEqual(str(y_big.dtype), "f16")
        self.assertAlmostEqual(float(y_big.float().item()), 40000.0, delta=1.0)
        y_big.backward(fire.from_numpy(np.array([200.0], dtype=np.float16)))
        self.assertEqual(str(x_big.grad.dtype), "f16")
        self.assertTrue(np.isfinite(x_big.grad.detach().float().numpy()).all())
        self.assertAlmostEqual(float(x_big.grad.float().item()), 40000.0, delta=64.0)

    def test_mlp_residual4_parity_and_validation(self) -> None:
        rng = np.random.default_rng(11)
        s_np = rng.standard_normal((4, 16)).astype(np.float32)
        p_np = rng.standard_normal((4, 16)).astype(np.float16)
        s = fire.from_numpy(s_np).requires_grad_(True)
        p = fire.from_numpy(p_np).requires_grad_(True)
        y = F.mlp_residual4(s, p)
        self.assertEqual(str(y.dtype), "f32")
        np.testing.assert_allclose(y.detach().numpy(), s_np + 4.0 * p_np.astype(np.float32), atol=1e-4)

        go_np = rng.standard_normal((4, 16)).astype(np.float32)
        y.backward(fire.from_numpy(go_np))
        np.testing.assert_allclose(s.grad.detach().numpy(), go_np, atol=1e-5)
        np.testing.assert_allclose(p.grad.detach().float().numpy(), 4.0 * go_np, atol=2e-2, rtol=2e-2)

        with self.assertRaises(_ffi.FireError) as ctx:
            F.mlp_residual4(fire.zeros((4, 16)), fire.zeros((4, 8)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")

    def test_residual_rms_norm_non768_widths_and_backward(self) -> None:
        rng = np.random.default_rng(13)
        for width in (64, 384, 768, 1024):
            s_np = rng.standard_normal((3, width)).astype(np.float32)
            b_np = rng.standard_normal((3, width)).astype(np.float16)
            s = fire.from_numpy(s_np).requires_grad_(True)
            br = fire.from_numpy(b_np).requires_grad_(True)
            res, normed = F.residual_rms_norm(s, br, eps=1e-5)
            self.assertEqual(str(res.dtype), "f32")
            self.assertEqual(str(normed.dtype), "f16")

            ref_res = s_np + b_np.astype(np.float32)
            ref_norm = _rms_norm_np(ref_res, eps=1e-5)
            np.testing.assert_allclose(res.detach().numpy(), ref_res, atol=1e-4)
            np.testing.assert_allclose(normed.detach().float().numpy(), ref_norm, atol=5e-3, rtol=5e-3)

            g_res = rng.standard_normal((3, width)).astype(np.float32)
            g_norm = rng.standard_normal((3, width)).astype(np.float32)
            loss = (res * fire.from_numpy(g_res)).sum() + (normed.float() * fire.from_numpy(g_norm)).sum()
            loss.backward()
            ref_grad = g_res + _rms_norm_backward_np(ref_res, g_norm, eps=1e-5)
            np.testing.assert_allclose(s.grad.detach().numpy(), ref_grad, atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(br.grad.detach().float().numpy(), ref_grad, atol=3e-2, rtol=3e-2)

        res32, norm32 = F.residual_rms_norm(fire.ones((2, 64)), fire.ones((2, 64)), eps=1e-5)
        self.assertEqual(str(res32.dtype), "f32")
        self.assertEqual(str(norm32.dtype), "f32")
        _, norm_forced = F.residual_rms_norm(fire.ones((2, 64)), fire.ones((2, 64)), out_dtype=fire.float16)
        self.assertEqual(str(norm_forced.dtype), "f16")

        with self.assertRaises(_ffi.FireError) as ctx:
            F.residual_rms_norm(fire.zeros((2, 16)), fire.zeros((2, 8)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")

    def test_mix_rms_norm_tensor_and_float_scales_backward(self) -> None:
        rng = np.random.default_rng(19)
        s_np = rng.standard_normal((4, 128)).astype(np.float32)
        b_np = rng.standard_normal((4, 128)).astype(np.float32)
        a_val, c_val = 0.75, 0.35

        s = fire.from_numpy(s_np).requires_grad_(True)
        br = fire.from_numpy(b_np).requires_grad_(True)
        sa = fire.tensor(a_val, dtype="f32", requires_grad=True)
        sb = fire.tensor(c_val, dtype="f32", requires_grad=True)

        res, normed = F.mix_rms_norm(s, br, sa, sb, eps=1e-5)
        self.assertEqual(str(res.dtype), "f32")
        self.assertEqual(str(normed.dtype), "f16")

        ref_res = s_np * a_val + b_np * c_val
        ref_norm = _rms_norm_np(ref_res, eps=1e-5)
        np.testing.assert_allclose(res.detach().numpy(), ref_res, atol=1e-4)
        np.testing.assert_allclose(normed.detach().float().numpy(), ref_norm, atol=5e-3, rtol=5e-3)

        g_res = rng.standard_normal((4, 128)).astype(np.float32)
        g_norm = rng.standard_normal((4, 128)).astype(np.float32)
        loss = (res * fire.from_numpy(g_res)).sum() + (normed.float() * fire.from_numpy(g_norm)).sum()
        loss.backward()

        d_total = g_res + _rms_norm_backward_np(ref_res, g_norm, eps=1e-5)
        np.testing.assert_allclose(s.grad.detach().numpy(), d_total * a_val, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(br.grad.detach().numpy(), d_total * c_val, atol=2e-2, rtol=2e-2)
        self.assertAlmostEqual(float(sa.grad.item()), float((d_total * s_np).sum()), delta=5e-2)
        self.assertAlmostEqual(float(sb.grad.item()), float((d_total * b_np).sum()), delta=5e-2)

        res_f, norm_f = F.mix_rms_norm(fire.from_numpy(s_np), fire.from_numpy(b_np), a_val, c_val, out_dtype="f32")
        self.assertEqual(str(norm_f.dtype), "f32")
        np.testing.assert_allclose(res_f.detach().numpy(), ref_res, atol=1e-5)
        np.testing.assert_allclose(norm_f.detach().numpy(), ref_norm, atol=1e-5)

        for preserve_dt in ("f64", "bf16"):
            sp = fire.from_numpy(s_np).to(dtype=preserve_dt)
            bp = fire.from_numpy(b_np).to(dtype=preserve_dt)
            res_p, norm_p = F.mix_rms_norm(sp, bp, a_val, c_val, eps=1e-5)
            self.assertEqual(str(res_p.dtype), preserve_dt)
            self.assertEqual(str(norm_p.dtype), preserve_dt)

    def test_logit_softcap_parity_backward_and_validation(self) -> None:
        rng = np.random.default_rng(23)
        for cap in (15.0, 30.0):
            x_np = (rng.standard_normal((3, 17)) * 20.0).astype(np.float16)
            x = fire.from_numpy(x_np).requires_grad_(True)
            y = F.logit_softcap(x, cap=cap)
            self.assertEqual(str(y.dtype), "f32")
            x32 = x_np.astype(np.float32)
            t = np.tanh(x32 / cap)
            ref = cap * t
            np.testing.assert_allclose(y.detach().numpy(), ref, atol=1e-4, rtol=1e-4)

            go_np = rng.standard_normal((3, 17)).astype(np.float32)
            y.backward(fire.from_numpy(go_np))
            ref_dx = go_np * (1.0 - t * t)
            np.testing.assert_allclose(x.grad.detach().float().numpy(), ref_dx, atol=2e-2, rtol=2e-2)

        for bad in (0.0, -5.0, float("nan"), float("inf"), True, "15"):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.logit_softcap(fire.zeros((2, 4)), cap=bad)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    def test_logit_softcap_and_cross_entropy_bf16_cpu_and_cuda(self) -> None:
        rng = np.random.default_rng(29)
        x_np = (rng.standard_normal((2, 3, 17)) * 20.0).astype(np.float32)
        targets_np = np.array([0, 5, -100, 16, 2, 1], dtype=np.int64)

        x_bf16 = fire.from_numpy(x_np).to(dtype=fire.bfloat16).detach().requires_grad_(True)
        x_ref_np = x_bf16.detach().float().numpy()
        targets = fire.from_numpy(targets_np)

        y = F.logit_softcap(x_bf16, cap=15.0)
        self.assertEqual(tuple(y.shape), (2, 3, 17))
        self.assertEqual(str(y.dtype), "f32")
        t = np.tanh(x_ref_np / 15.0)
        ref_y = 15.0 * t
        np.testing.assert_allclose(y.detach().numpy(), ref_y, atol=1e-4, rtol=1e-4)

        loss = F.cross_entropy(y.reshape(6, 17), targets, ignore_index=-100)
        self.assertEqual(tuple(loss.shape), ())
        self.assertEqual(str(loss.dtype), "f32")
        loss.backward()
        self.assertIsNotNone(x_bf16.grad)
        self.assertEqual(tuple(x_bf16.grad.shape), (2, 3, 17))
        self.assertEqual(str(x_bf16.grad.dtype), "bf16")

        ref_logits = ref_y.reshape(6, 17)
        shifted = ref_logits - ref_logits.max(axis=1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        valid_mask = targets_np != -100
        ref_loss = float(
            -np.log(probs[valid_mask, targets_np[valid_mask]]).mean()
        )
        self.assertAlmostEqual(float(loss.item()), ref_loss, places=4)

        d_logits = probs.copy()
        d_logits[valid_mask, targets_np[valid_mask]] -= 1.0
        d_logits[valid_mask] /= float(valid_mask.sum())
        d_logits[~valid_mask] = 0.0
        ref_dx = d_logits.reshape(2, 3, 17) * (1.0 - t * t)
        got_dx = x_bf16.grad.detach().float().numpy()
        np.testing.assert_allclose(got_dx, ref_dx, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(got_dx.reshape(6, 17)[2], 0.0, atol=0.0)

        x_cap30 = fire.from_numpy(x_np).to(dtype=fire.bfloat16).detach().requires_grad_(True)
        y30 = F.logit_softcap(x_cap30, cap=30.0)
        self.assertEqual(str(y30.dtype), "f32")
        y30.sum().backward()
        self.assertEqual(str(x_cap30.grad.dtype), "bf16")

        if fire.cuda.is_available():
            x_cuda = fire.from_numpy(x_np).to(device="cuda:0", dtype=fire.bfloat16).detach().requires_grad_(True)
            x_eager = x_cuda.detach().clone().requires_grad_(True)
            t_cuda = fire.from_numpy(targets_np).to(device="cuda:0")

            y_fused = F.logit_softcap(x_cuda, cap=15.0)
            self.assertEqual(str(y_fused.dtype), "f32")
            loss_fused = F.cross_entropy(y_fused.reshape(6, 17), t_cuda, ignore_index=-100)
            loss_fused.backward()

            y_eager = (x_eager.float() / 15.0).tanh() * 15.0
            loss_eager = F.cross_entropy(y_eager.reshape(6, 17), t_cuda, ignore_index=-100)
            loss_eager.backward()

            self.assertEqual(str(x_cuda.grad.dtype), "bf16")
            self.assertEqual(tuple(x_cuda.grad.shape), (2, 3, 17))
            np.testing.assert_allclose(
                y_fused.detach().to(device="cpu").numpy(),
                y_eager.detach().to(device="cpu").numpy(),
                atol=1e-4,
                rtol=1e-4,
            )
            self.assertAlmostEqual(float(loss_fused.item()), float(loss_eager.item()), places=4)
            np.testing.assert_allclose(
                x_cuda.grad.detach().float().to(device="cpu").numpy(),
                x_eager.grad.detach().float().to(device="cpu").numpy(),
                atol=2e-2,
                rtol=2e-2,
            )

            x_sc = fire.from_numpy(x_np).to(device="cuda:0", dtype=fire.bfloat16).detach().requires_grad_(True)
            x_sc_ref = x_sc.detach().clone().requires_grad_(True)
            go_cuda = fire.from_numpy(rng.standard_normal((2, 3, 17)).astype(np.float32)).to(device="cuda:0")
            F.logit_softcap(x_sc, cap=15.0).backward(go_cuda)
            ((x_sc_ref.float() / 15.0).tanh() * 15.0).backward(go_cuda)
            self.assertEqual(str(x_sc.grad.dtype), "bf16")
            np.testing.assert_allclose(
                x_sc.grad.detach().float().to(device="cpu").numpy(),
                x_sc_ref.grad.detach().float().to(device="cpu").numpy(),
                atol=2e-2,
                rtol=2e-2,
            )

    def test_install_fp32_linear_weights_and_shared_submodules(self) -> None:
        class _ToyNet(nn.Module):
            def __init__(self) -> None:
                self.proj = nn.Linear(8, 8, bias=True, seed=1)
                self.shared_alias = self.proj
                self.head = nn.Linear(8, 4, bias=False, seed=2)
                self.f16_lin = nn.Linear(4, 4, bias=False, seed=3)
                self.f16_lin.weight = self.f16_lin.weight.detach().to(dtype="f16").requires_grad_(True)
                self.norm = nn.RMSNorm(8)

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return self.head(self.proj(x))

        net = _ToyNet()
        patched = F.install_fp32_linear_weights(net, fp32_out_modules=(net.head,))
        self.assertEqual(patched, 2)

        x16 = fire.from_numpy(np.random.default_rng(31).standard_normal((2, 3, 8)).astype(np.float16)).requires_grad_(True)
        h = net.proj(x16)
        out = net.head(h)
        self.assertEqual(str(h.dtype), "f16")
        self.assertEqual(str(out.dtype), "f32")
        out.sum().backward()
        self.assertEqual(str(net.proj.weight.grad.dtype), "f32")
        self.assertEqual(str(net.head.weight.grad.dtype), "f32")

        x32 = fire.ones((2, 8), dtype="f32")
        out32 = net(x32)
        self.assertEqual(str(out32.dtype), "f32")
        self.assertEqual(tuple(out32.shape), (2, 4))

        class _CustomModulesContainer:
            def __init__(self, lin: nn.Linear) -> None:
                self._lin = lin

            def modules(self) -> list[object]:
                return [self, self._lin, self._lin]

        solo = nn.Linear(4, 3, seed=5)
        self.assertEqual(F.install_fp32_linear_weights(_CustomModulesContainer(solo)), 1)

    def test_relu2_and_bf16_fused_sdk_cpu_parity_and_backward(self) -> None:
        rng = np.random.default_rng(43)

        # 1. relu2 across f32, f16, bf16
        x_raw = np.array([-3.0, -0.5, 0.0, 1.5, 3.0], dtype=np.float32)
        g_raw = np.array([1.0, 2.0, 3.0, 0.5, -1.25], dtype=np.float32)
        for dt, tol in (("f32", 1e-5), ("f16", 2e-2), ("bf16", 4e-2)):
            x = fire.from_numpy(x_raw).to(dtype=dt).detach().requires_grad_(True)
            xq = x.detach().float().numpy()
            y = F.relu2(x)
            self.assertEqual(str(y.dtype), dt)
            np.testing.assert_allclose(y.detach().float().numpy(), np.square(np.maximum(xq, 0.0)), atol=tol, rtol=tol)
            y.backward(fire.from_numpy(g_raw).to(dtype=dt))
            self.assertEqual(str(x.grad.dtype), dt)
            np.testing.assert_allclose(
                x.grad.detach().float().numpy(), 2.0 * np.maximum(xq, 0.0) * g_raw, atol=tol, rtol=tol
            )

        # 2. BF16 scaled_relu2 & mlp_residual4
        x_bf = fire.from_numpy(x_raw).to(dtype="bf16").detach().requires_grad_(True)
        y_sr = F.scaled_relu2(x_bf)
        self.assertEqual(str(y_sr.dtype), "bf16")
        y_sr.sum().backward()
        self.assertEqual(str(x_bf.grad.dtype), "bf16")
        np.testing.assert_allclose(
            x_bf.grad.detach().float().numpy(), 0.5 * np.maximum(x_bf.detach().float().numpy(), 0.0), atol=4e-2
        )

        s_np = rng.standard_normal((3, 16)).astype(np.float32)
        p_np = rng.standard_normal((3, 16)).astype(np.float32)
        s_bf = fire.from_numpy(s_np).to(dtype="bf16").detach().requires_grad_(True)
        p_bf = fire.from_numpy(p_np).to(dtype="bf16").detach().requires_grad_(True)
        y_mlp = F.mlp_residual4(s_bf, p_bf)
        self.assertEqual(str(y_mlp.dtype), "bf16")
        y_mlp.sum().backward()
        self.assertEqual(str(s_bf.grad.dtype), "bf16")
        self.assertEqual(str(p_bf.grad.dtype), "bf16")
        np.testing.assert_allclose(p_bf.grad.detach().float().numpy(), np.full((3, 16), 4.0), atol=5e-2)

        # 3. BF16 residual_rms_norm & mix_rms_norm with F32 0-D Tensor scales
        s_r = fire.from_numpy(s_np).to(dtype="bf16").detach().requires_grad_(True)
        b_r = fire.from_numpy(p_np).to(dtype="bf16").detach().requires_grad_(True)
        res_r, norm_r = F.residual_rms_norm(s_r, b_r, eps=1e-5)
        self.assertEqual((str(res_r.dtype), str(norm_r.dtype)), ("bf16", "bf16"))
        (res_r.float().sum() + norm_r.float().sum()).backward()
        self.assertEqual((str(s_r.grad.dtype), str(b_r.grad.dtype)), ("bf16", "bf16"))

        s_f32 = fire.from_numpy(s_np).requires_grad_(True)
        b_bf_in = fire.from_numpy(p_np).to(dtype="bf16").detach().requires_grad_(True)
        res_m, norm_m = F.residual_rms_norm(s_f32, b_bf_in, eps=1e-5)
        self.assertEqual((str(res_m.dtype), str(norm_m.dtype)), ("f32", "bf16"))

        s_mix = fire.from_numpy(s_np).to(dtype="bf16").detach().requires_grad_(True)
        b_mix = fire.from_numpy(p_np).to(dtype="bf16").detach().requires_grad_(True)
        sa = fire.tensor(0.75, dtype="f32", requires_grad=True)
        sb = fire.tensor(0.35, dtype="f32", requires_grad=True)
        res_x, norm_x = F.mix_rms_norm(s_mix, b_mix, sa, sb, eps=1e-5)
        self.assertEqual((str(res_x.dtype), str(norm_x.dtype)), ("bf16", "bf16"))
        (res_x.float().sum() + norm_x.float().sum()).backward()
        self.assertEqual((str(s_mix.grad.dtype), str(b_mix.grad.dtype)), ("bf16", "bf16"))
        self.assertEqual((str(sa.grad.dtype), str(sb.grad.dtype)), ("f32", "f32"))

        # 4. BF16 linear_fp32_grad, install_fp32_linear_weights, & matmul_fp32_out
        x_lin = fire.from_numpy(rng.standard_normal((2, 4, 8)).astype(np.float32)).to(dtype="bf16").detach().requires_grad_(True)
        w_lin = fire.from_numpy(rng.standard_normal((6, 8)).astype(np.float32)).requires_grad_(True)
        for fp32_out in (False, True):
            y_lin = F.linear_fp32_grad(x_lin, w_lin, fp32_out=fp32_out)
            self.assertEqual(str(y_lin.dtype), "f32" if fp32_out else "bf16")
            y_lin.float().sum().backward()
            self.assertEqual(str(w_lin.grad.dtype), "f32")
            self.assertEqual(str(x_lin.grad.dtype), "bf16")

        lin = nn.Linear(8, 4, bias=False, seed=9)
        self.assertEqual(F.install_fp32_linear_weights(lin), 1)
        out_bf = lin(fire.from_numpy(rng.standard_normal((2, 8)).astype(np.float32)).to(dtype="bf16"))
        self.assertEqual(str(out_bf.dtype), "bf16")

        a_bf = fire.from_numpy(rng.standard_normal((2, 3, 8)).astype(np.float32)).to(dtype="bf16").detach().requires_grad_(True)
        b_bf = fire.from_numpy(rng.standard_normal((8, 5)).astype(np.float32)).to(dtype="bf16").detach().requires_grad_(True)
        m_bf = F.matmul_fp32_out(a_bf, b_bf)
        self.assertEqual((tuple(m_bf.shape), str(m_bf.dtype)), ((2, 3, 5), "f32"))
        m_bf.sum().backward()
        self.assertEqual((str(a_bf.grad.dtype), str(b_bf.grad.dtype)), ("bf16", "bf16"))

    def test_sigmoid_gated_add_cpu_parity_backward_and_validation(self) -> None:
        rng = np.random.default_rng(53)
        for v_shape, dt, g_dt, scale, tol in (
            ((4, 8), "f32", "f32", 3.0, 1e-5),
            ((2, 3, 2, 8), "f16", "f16", 3.0, 3e-2),
            ((2, 3, 2, 8), "bf16", "bf16", 2.0, 6e-2),
            ((2, 3, 2, 8), "bf16", "f32", 3.0, 6e-2),
            ((3, 6), "f32", "f32", 1.0, 1e-5),
        ):
            g_shape = v_shape[:-1]
            v = fire.from_numpy(rng.standard_normal(v_shape).astype(np.float32)).to(dtype=dt).detach().requires_grad_(True)
            ve = fire.from_numpy(rng.standard_normal(v_shape).astype(np.float32)).to(dtype=dt).detach().requires_grad_(True)
            gl = fire.from_numpy(rng.standard_normal(g_shape).astype(np.float32)).to(dtype=g_dt).detach().requires_grad_(True)
            go = fire.from_numpy(rng.standard_normal(v_shape).astype(np.float32)).to(dtype=dt)

            y = F.sigmoid_gated_add(v, ve, gl, scale=scale)
            self.assertEqual(tuple(y.shape), v_shape)
            self.assertEqual(str(y.dtype), dt)
            y.backward(go)

            vq = v.detach().float().numpy()
            veq = ve.detach().float().numpy()
            glq = gl.detach().float().numpy()
            goq = go.detach().float().numpy()
            sig = 1.0 / (1.0 + np.exp(-glq))
            g = scale * sig
            ref_y = vq + g[..., None] * veq
            ref_dve = goq * g[..., None]
            ref_dgl = (goq * veq).sum(axis=-1) * g * (1.0 - sig)

            np.testing.assert_allclose(y.detach().float().numpy(), ref_y, atol=tol, rtol=tol)
            self.assertEqual((str(v.grad.dtype), str(ve.grad.dtype), str(gl.grad.dtype)), (dt, dt, g_dt))
            np.testing.assert_allclose(v.grad.detach().float().numpy(), goq, atol=tol, rtol=tol)
            np.testing.assert_allclose(ve.grad.detach().float().numpy(), ref_dve, atol=tol, rtol=tol)
            np.testing.assert_allclose(gl.grad.detach().float().numpy(), ref_dgl, atol=tol, rtol=tol)

        # Positional scale works identically to keyword scale.
        vp = fire.ones((2, 4), dtype="f32")
        vep = fire.ones((2, 4), dtype="f32")
        glp = fire.zeros((2,), dtype="f32")
        np.testing.assert_allclose(
            F.sigmoid_gated_add(vp, vep, glp, 2.0).numpy(),
            F.sigmoid_gated_add(vp, vep, glp, scale=2.0).numpy(),
            atol=1e-6,
        )

        # Validation guards.
        for bad_scale in (True, float("nan"), float("inf"), "3.0"):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.sigmoid_gated_add(vp, vep, glp, scale=bad_scale)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.sigmoid_gated_add("not_a_tensor", vep, glp)  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        for bad_v, bad_ve, bad_gl in (
            (fire.zeros((2, 4)), fire.zeros((2, 3)), fire.zeros((2,))),
            (fire.zeros((4,)), fire.zeros((4,)), fire.zeros(())),
            (fire.zeros((2, 0)), fire.zeros((2, 0)), fire.zeros((2,))),
            (fire.zeros((2, 4)), fire.zeros((2, 4)), fire.zeros((3,))),
        ):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.sigmoid_gated_add(bad_v, bad_ve, bad_gl)
            self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")


class TestMockCudaFastPath(unittest.TestCase):
    def test_all_fused_ops_dispatch_cuda_methods(self) -> None:
        log: list[tuple[str, tuple[object, ...]]] = []

        x_lin = _MockCudaTensor((2, 8, 128), dtype="f16", log=log)
        w_lin = _MockCudaTensor((64, 128), dtype="f32", log=log)
        b_lin = _MockCudaTensor((64,), dtype="f32", log=log)
        out_lin = F.linear_fp32_grad(x_lin, w_lin, b_lin, fp32_out=True)
        self.assertEqual(out_lin.dtype, "f32")
        self.assertEqual(out_lin.shape, (2, 8, 64))
        self.assertIn(("linear_fp32_grad", ((2, 8, 128), (64, 128), True)), log)

        log.clear()
        out_lin16 = F.linear_fp32_grad(x_lin, w_lin, b_lin, fp32_out=False)
        self.assertEqual(out_lin16.dtype, "f16")
        self.assertIn(("linear_fp32_grad", ((2, 8, 128), (64, 128), False)), log)
        self.assertIn(("to", ("cuda:0", "f16")), log)

        log.clear()
        a2 = _MockCudaTensor((16, 64), dtype="f16", log=log)
        b2 = _MockCudaTensor((64, 32), dtype="f16", log=log)
        m2 = F.matmul_fp32_out(a2, b2)
        self.assertEqual((m2.shape, m2.dtype), ((16, 32), "f32"))
        self.assertEqual(log, [("matmul_fp32_out", ((16, 64), (64, 32)))])

        log.clear()
        a3 = _MockCudaTensor((2, 5, 64), dtype="f16", contiguous=False, log=log)
        m3 = F.matmul_fp32_out(a3, b2)
        self.assertEqual((m3.shape, m3.dtype), ((2, 5, 32), "f32"))
        self.assertEqual(
            log,
            [
                ("contiguous", ((2, 5, 64),)),
                ("reshape", ((10, 64),)),
                ("matmul_fp32_out", ((10, 64), (64, 32))),
                ("reshape", ((2, 5, 32),)),
            ],
        )

        log.clear()
        act = F.scaled_relu2(_MockCudaTensor((4, 128), dtype="f16", log=log))
        self.assertEqual(act.dtype, "f16")
        self.assertEqual(log, [("scaled_relu2", ((4, 128),))])

        log.clear()
        s = _MockCudaTensor((16, 128), dtype="f32", log=log)
        p16 = _MockCudaTensor((16, 128), dtype="f16", log=log)
        r_mlp = F.mlp_residual4(s, p16)
        self.assertEqual(r_mlp.dtype, "f32")
        self.assertEqual(log, [("mlp_residual4", ((16, 128), "f16"))])

        log.clear()
        r_sum, r_norm = F.residual_rms_norm(s, p16, eps=1e-6)
        self.assertEqual((r_sum.dtype, r_norm.dtype), ("f32", "f16"))
        self.assertEqual(log, [("residual_rms768", ((16, 128), "f16", 1e-6))])

        log.clear()
        s2 = _MockCudaTensor((16, 128), dtype="f32", log=log)
        r32_16_sum, r32_16_norm = F.residual_rms_norm(s, s2, eps=1e-5, out_dtype=fire.float16)
        self.assertEqual((r32_16_sum.dtype, r32_16_norm.dtype), ("f32", "f16"))
        self.assertEqual(log, [("residual_rms768", ((16, 128), "f32", 1e-5))])

        log.clear()
        with patch.object(
            fire.ops,
            "rms_norm",
            side_effect=lambda x, w=None, eps=1e-5: (
                log.append(("ops.rms_norm", (x.shape, x.dtype, eps))),
                _MockCudaTensor(x.shape, device=x.device, dtype=x.dtype, log=log),
            )[1],
        ):
            r32_sum, r32_norm = F.residual_rms_norm(s, s2, eps=1e-5)
        self.assertEqual((r32_sum.dtype, r32_norm.dtype), ("f32", "f32"))
        self.assertFalse(any(op == "residual_rms768" for op, _ in log))
        self.assertIn(("ops.rms_norm", ((16, 128), "f32", 1e-5)), log)

        log.clear()
        sa = _MockCudaTensor((), dtype="f32", log=log)
        sb = _MockCudaTensor((), dtype="f32", log=log)
        m_sum, m_norm = F.mix_rms_norm(s, s2, sa, sb, eps=1e-5)
        self.assertEqual((m_sum.dtype, m_norm.dtype), ("f32", "f16"))
        self.assertEqual(log, [("mix_rms768", ((16, 128), (), (), 1e-5))])

        log.clear()
        cap15 = F.logit_softcap(_MockCudaTensor((2, 8, 128), dtype="f16", log=log), cap=15.0)
        self.assertEqual(cap15.dtype, "f32")
        self.assertEqual(log, [("softcap15", ((2, 8, 128),))])

        log.clear()
        cap15_bf16 = F.logit_softcap(_MockCudaTensor((2, 8, 128), dtype="bf16", log=log), cap=15.0)
        self.assertEqual(cap15_bf16.dtype, "f32")
        self.assertEqual(log, [("softcap15", ((2, 8, 128),))])

        log.clear()
        cap30 = F.logit_softcap(_MockCudaTensor((2, 8, 128), dtype="f16", log=log), cap=30.0)
        self.assertEqual(cap30.dtype, "f32")
        self.assertFalse(any(op == "softcap15" for op, _ in log))
        self.assertIn(("truediv", (30.0,)), log)
        self.assertIn(("tanh", ()), log)

        log.clear()
        cap30_bf16 = F.logit_softcap(_MockCudaTensor((2, 8, 128), dtype="bf16", log=log), cap=30.0)
        self.assertEqual(cap30_bf16.dtype, "f32")
        self.assertFalse(any(op == "softcap15" for op, _ in log))
        self.assertIn(("truediv", (30.0,)), log)
        self.assertIn(("tanh", ()), log)

        log.clear()
        cap15_f32 = F.logit_softcap(_MockCudaTensor((2, 8, 128), dtype="f32", log=log), cap=15.0)
        self.assertEqual(cap15_f32.dtype, "f32")
        self.assertFalse(any(op == "softcap15" for op, _ in log))

        log.clear()
        lin = nn.Linear.from_tensors(_MockCudaTensor((64, 128), dtype="f32", log=log), None)
        self.assertEqual(F.install_fp32_linear_weights(lin, fp32_out_modules=(lin,)), 1)
        out_patched = lin(_MockCudaTensor((2, 8, 128), dtype="f16", log=log))
        self.assertEqual((out_patched.shape, out_patched.dtype), ((2, 8, 64), "f32"))
        self.assertIn(("linear_fp32_grad", ((2, 8, 128), (64, 128), True)), log)

    def test_bf16_and_relu2_dispatch_cuda_methods(self) -> None:
        log: list[tuple[str, tuple[object, ...]]] = []

        # relu2 and scaled_relu2 on CUDA f16/bf16/f32
        for dt in ("f16", "bf16", "f32"):
            log.clear()
            r = F.relu2(_MockCudaTensor((4, 64), dtype=dt, log=log))
            self.assertEqual(r.dtype, dt)
            self.assertEqual(log, [("relu2", ((4, 64), dt))])

            log.clear()
            sr = F.scaled_relu2(_MockCudaTensor((4, 64), dtype=dt, log=log))
            self.assertEqual(sr.dtype, dt)
            self.assertEqual(log, [("scaled_relu2", ((4, 64),))])

        # mlp_residual4 on BF16 / F32 / F16
        for s_dt, p_dt in (("bf16", "bf16"), ("f32", "bf16"), ("f16", "f16")):
            log.clear()
            out = F.mlp_residual4(
                _MockCudaTensor((8, 64), dtype=s_dt, log=log),
                _MockCudaTensor((8, 64), dtype=p_dt, log=log),
            )
            self.assertEqual(out.dtype, s_dt)
            self.assertEqual(log, [("mlp_residual4", ((8, 64), p_dt))])

        # residual_rms_norm on BF16 / F32+BF16 / F16
        for s_dt, b_dt, out_dt, exp_norm_dt in (
            ("bf16", "bf16", None, "bf16"),
            ("bf16", "f32", "bf16", "bf16"),
            ("f32", "bf16", None, "bf16"),
            ("f16", "f16", None, "f16"),
        ):
            log.clear()
            rs, rn = F.residual_rms_norm(
                _MockCudaTensor((8, 64), dtype=s_dt, log=log),
                _MockCudaTensor((8, 64), dtype=b_dt, log=log),
                eps=1e-5,
                out_dtype=out_dt,
            )
            self.assertEqual((rs.dtype, rn.dtype), (s_dt, exp_norm_dt))
            self.assertEqual(log, [("residual_rms768", ((8, 64), b_dt, 1e-5))])

        # mix_rms_norm on BF16/F16 with F32 & BF16 0-D scalar scales
        for s_dt, b_dt, sc_dt, exp_norm_dt in (
            ("bf16", "bf16", "f32", "bf16"),
            ("bf16", "f32", "bf16", "bf16"),
            ("f16", "f16", "f32", "f16"),
            ("f32", "f32", "bf16", "f16"),
        ):
            log.clear()
            ms, mn = F.mix_rms_norm(
                _MockCudaTensor((8, 64), dtype=s_dt, log=log),
                _MockCudaTensor((8, 64), dtype=b_dt, log=log),
                _MockCudaTensor((), dtype=sc_dt, log=log),
                _MockCudaTensor((), dtype=sc_dt, log=log),
                eps=1e-5,
            )
            self.assertEqual((ms.dtype, mn.dtype), (s_dt, exp_norm_dt))
            self.assertEqual(log, [("mix_rms768", ((8, 64), (), (), 1e-5))])

        # linear_fp32_grad, install_fp32_linear_weights, & matmul_fp32_out on BF16 CUDA
        log.clear()
        x_bf = _MockCudaTensor((2, 8, 128), dtype="bf16", log=log)
        w_f32 = _MockCudaTensor((64, 128), dtype="f32", log=log)
        out_bf = F.linear_fp32_grad(x_bf, w_f32, fp32_out=False)
        self.assertEqual((out_bf.shape, out_bf.dtype), ((2, 8, 64), "bf16"))
        self.assertIn(("linear_fp32_grad", ((2, 8, 128), (64, 128), False)), log)

        log.clear()
        lin = nn.Linear.from_tensors(_MockCudaTensor((64, 128), dtype="f32", log=log), None)
        self.assertEqual(F.install_fp32_linear_weights(lin), 1)
        out_lin = lin(_MockCudaTensor((2, 8, 128), dtype="bf16", log=log))
        self.assertEqual((out_lin.shape, out_lin.dtype), ((2, 8, 64), "bf16"))
        self.assertIn(("linear_fp32_grad", ((2, 8, 128), (64, 128), False)), log)

        log.clear()
        a_bf = _MockCudaTensor((2, 5, 64), dtype="bf16", contiguous=False, log=log)
        b_bf = _MockCudaTensor((64, 32), dtype="bf16", log=log)
        m_bf = F.matmul_fp32_out(a_bf, b_bf)
        self.assertEqual((m_bf.shape, m_bf.dtype), ((2, 5, 32), "f32"))
        self.assertIn(("matmul_fp32_out", ((10, 64), (64, 32))), log)

        # sigmoid_gated_add on CUDA across bf16/f16/f32 and mixed gate dtypes
        for v_dt, g_dt, sc in (
            ("bf16", "bf16", 3.0),
            ("bf16", "f32", 3.0),
            ("f16", "f16", 2.0),
            ("f16", "f32", 1.0),
            ("f32", "f32", 3.0),
        ):
            log.clear()
            out_sg = F.sigmoid_gated_add(
                _MockCudaTensor((2, 4, 8, 64), dtype=v_dt, log=log),
                _MockCudaTensor((2, 4, 8, 64), dtype=v_dt, log=log),
                _MockCudaTensor((2, 4, 8), dtype=g_dt, log=log),
                scale=sc,
            )
            self.assertEqual((out_sg.shape, out_sg.dtype), ((2, 4, 8, 64), v_dt))
            self.assertEqual(
                log,
                [("sigmoid_gated_add", ((2, 4, 8, 64), (2, 4, 8, 64), (2, 4, 8), v_dt, g_dt, sc))],
            )

        # Ineligible CUDA dtypes (f64) fall back to composed ops instead of fused kernel.
        log.clear()
        with patch.object(
            fire.ops,
            "sigmoid",
            side_effect=lambda t: (
                log.append(("ops.sigmoid", (t.shape, t.dtype))),
                _MockCudaTensor(t.shape, device=t.device, dtype=t.dtype, log=log),
            )[1],
        ):
            out_fb = F.sigmoid_gated_add(
                _MockCudaTensor((2, 8), dtype="f64", log=log),
                _MockCudaTensor((2, 8), dtype="f64", log=log),
                _MockCudaTensor((2,), dtype="f64", log=log),
                scale=3.0,
            )
        self.assertEqual((out_fb.shape, out_fb.dtype), ((2, 8), "f64"))
        self.assertFalse(any(op == "sigmoid_gated_add" for op, _ in log))
        self.assertIn(("ops.sigmoid", ((2,), "f64")), log)


class TestTrainingPlanAndBf16(unittest.TestCase):
    def test_training_plan_commands_and_validation(self) -> None:
        calls: list[int] = []
        fake_stats = {"bytes": 4096, "slots": 3, "requests": 5, "hits": 5, "misses": 0, "steps": 1}

        fake_lib = SimpleNamespace(
            fire_cuda_training_plan_json=lambda code: (calls.append(int(code)), json.dumps(fake_stats))[1]
        )
        with patch.object(_ffi, "get_lib", return_value=fake_lib), patch.object(
            _ffi, "take_json_string", side_effect=lambda raw: json.loads(raw)
        ):
            for cmd, expected in (
                ("release", 0), ("capture", 1), ("freeze", 2),
                ("begin", 3), ("end", 4), ("pause", 4), ("stats", 5),
                (0, 0), (5, 5),
            ):
                res = fire.cuda.training_plan(cmd)
                self.assertEqual(res, fake_stats)
                self.assertEqual(calls[-1], expected)

        for bad in (True, False, -1, 6, "bogus", 1.5, None):
            with self.assertRaises(_ffi.FireError) as ctx:
                fire.cuda.training_plan(bad)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    def test_training_plan_lifecycle_and_exception_cleanup(self) -> None:
        events: list[tuple[str, int]] = []
        step_hits = {"n": 0}

        def fake_plan_json(code: int) -> str:
            events.append(("plan", int(code)))
            if code == 4:
                step_hits["n"] += 1
            return json.dumps({
                "bytes": 8192 if code != 0 else 0,
                "slots": 4 if code != 0 else 0,
                "requests": 6 if code != 0 else 0,
                "hits": 6 * step_hits["n"],
                "misses": 0,
                "steps": step_hits["n"],
            })

        def fake_sync(dev_code: int) -> int:
            events.append(("sync", int(dev_code)))
            return 0

        fake_lib = SimpleNamespace(fire_cuda_training_plan_json=fake_plan_json, fire_synchronize=fake_sync)
        cuda0_code = _ffi.parse_device("cuda:0")

        with patch.object(_ffi, "get_lib", return_value=fake_lib), patch.object(
            _ffi, "take_json_string", side_effect=lambda raw: json.loads(raw)
        ):
            plan = fire.cuda.TrainingPlan()
            self.assertFalse(plan.is_frozen)
            self.assertEqual(plan.stats(), {})

            with plan.step():
                pass
            self.assertEqual(events, [])

            with plan.capture():
                pass
            self.assertTrue(plan.is_frozen)
            self.assertEqual(events, [("plan", 1), ("sync", cuda0_code), ("plan", 2)])

            events.clear()
            with plan.step():
                pass
            self.assertEqual(events, [("plan", 3), ("plan", 4)])

            events.clear()
            st = plan.stats()
            self.assertEqual(events, [("plan", 5)])
            self.assertEqual(st["hits"], 6)
            self.assertEqual(st["misses"], 0)

            events.clear()
            with self.assertRaises(RuntimeError):
                with plan.step():
                    raise RuntimeError("boom in step")
            self.assertEqual(events, [("plan", 3), ("plan", 4)])

            events.clear()
            plan.release()
            self.assertFalse(plan.is_frozen)
            self.assertEqual(events, [("plan", 0)])
            self.assertEqual(plan.stats()["bytes"], 0)

            events.clear()
            with self.assertRaises(ValueError):
                with plan.capture():
                    raise ValueError("boom in capture")
            self.assertFalse(plan.is_frozen)
            self.assertEqual(events, [("plan", 1), ("plan", 0)])

    def test_capture_cleanup_error_does_not_mask_original_exception(self) -> None:
        calls: list[int] = []

        def fake_plan_json(code: int) -> str:
            calls.append(int(code))
            if code == 0:
                raise _ffi.FireError("cleanup failed", code="BACKEND_ERROR")
            return json.dumps({"bytes": 0, "slots": 0, "requests": 0, "hits": 0, "misses": 0, "steps": 0})

        fake_lib = SimpleNamespace(fire_cuda_training_plan_json=fake_plan_json)
        with patch.object(_ffi, "get_lib", return_value=fake_lib), patch.object(
            _ffi, "take_json_string", side_effect=lambda raw: json.loads(raw)
        ):
            plan = fire.cuda.TrainingPlan()
            with self.assertRaisesRegex(ValueError, "original failure"):
                with plan.capture():
                    raise ValueError("original failure")
            self.assertFalse(plan.is_frozen)
            self.assertEqual(calls, [1, 0])

    def test_capture_releases_plan_when_sync_or_freeze_fails(self) -> None:
        empty_stats = json.dumps({"bytes": 0, "slots": 0, "requests": 0, "hits": 0, "misses": 0, "steps": 0})

        sync_events: list[tuple[str, int]] = []

        def fake_plan_sync(code: int) -> str:
            sync_events.append(("plan", int(code)))
            return empty_stats

        def failing_sync(dev_code: int) -> int:
            sync_events.append(("sync", int(dev_code)))
            raise _ffi.FireError("cuda sync failed", code="BACKEND_ERROR")

        lib_sync = SimpleNamespace(fire_cuda_training_plan_json=fake_plan_sync, fire_synchronize=failing_sync)
        with patch.object(_ffi, "get_lib", return_value=lib_sync), patch.object(
            _ffi, "take_json_string", side_effect=lambda raw: json.loads(raw)
        ):
            plan = fire.cuda.TrainingPlan()
            plan._frozen = True
            with self.assertRaisesRegex(_ffi.FireError, "cuda sync failed"):
                with plan.capture():
                    pass
            self.assertFalse(plan.is_frozen)
            self.assertEqual(sync_events, [("plan", 1), ("sync", _ffi.parse_device("cuda:0")), ("plan", 0)])

        freeze_events: list[tuple[str, int]] = []

        def fake_plan_freeze(code: int) -> str:
            freeze_events.append(("plan", int(code)))
            if code == 2:
                raise _ffi.FireError("empty capture cannot freeze", code="INVALID_ARGUMENT")
            return empty_stats

        def ok_sync(dev_code: int) -> int:
            freeze_events.append(("sync", int(dev_code)))
            return 0

        lib_freeze = SimpleNamespace(fire_cuda_training_plan_json=fake_plan_freeze, fire_synchronize=ok_sync)
        with patch.object(_ffi, "get_lib", return_value=lib_freeze), patch.object(
            _ffi, "take_json_string", side_effect=lambda raw: json.loads(raw)
        ):
            plan2 = fire.cuda.TrainingPlan()
            plan2._frozen = True
            with self.assertRaisesRegex(_ffi.FireError, "empty capture cannot freeze"):
                with plan2.capture():
                    pass
            self.assertFalse(plan2.is_frozen)
            self.assertEqual(
                freeze_events,
                [("plan", 1), ("sync", _ffi.parse_device("cuda:0")), ("plan", 2), ("plan", 0)],
            )

    def test_cuda_is_bf16_supported_checks_capability(self) -> None:
        with patch.object(device_backends, "_cuda_is_available", return_value=False):
            self.assertFalse(fire.cuda.is_bf16_supported())

        with patch.object(device_backends, "_cuda_is_available", return_value=True):
            with patch.object(fire.cuda, "get_device_capability", return_value=(7, 5)):
                self.assertFalse(fire.cuda.is_bf16_supported())
            with patch.object(fire.cuda, "get_device_capability", return_value=(8, 0)):
                self.assertTrue(fire.cuda.is_bf16_supported())
            with patch.object(fire.cuda, "get_device_capability", return_value=(8, 9)):
                self.assertTrue(fire.cuda.is_bf16_supported())


class TestRopeRmsNormSdk(unittest.TestCase):
    def test_rope_rms_norm_forward_backward_parity_and_validation(self) -> None:
        import numpy as np

        rng = np.random.default_rng(77)
        x_np = rng.standard_normal((2, 5, 3, 16)).astype(np.float32)
        ang = rng.standard_normal((1, 8, 1, 8)).astype(np.float32)
        cos_full = fire.from_numpy(np.cos(ang).astype(np.float32))
        sin_full = fire.from_numpy(np.sin(ang).astype(np.float32))
        cos = cos_full[:, 2:7, :, :]
        sin = sin_full[:, 2:7, :, :]
        w_out = fire.from_numpy(rng.standard_normal((2, 5, 3, 16)).astype(np.float32))

        for conj in (False, True):
            x_f = fire.from_numpy(x_np).requires_grad_(True)
            x_r = fire.from_numpy(x_np).requires_grad_(True)
            y_f = fire.nn.functional.rope_rms_norm(x_f, cos, sin, eps=1e-6, scale=1.2, conj=conj)
            half = 8
            x1, x2 = x_r[..., :half], x_r[..., half:]
            r1, r2 = (x1 * cos + x2 * sin, x2 * cos - x1 * sin) if conj else (x1 * cos - x2 * sin, x1 * sin + x2 * cos)
            y_r = fire.nn.functional.rms_norm(fire.cat([r1, r2], dim=3), (16,), eps=1e-6) * 1.2
            np.testing.assert_allclose(y_f.detach().numpy(), y_r.detach().numpy(), atol=1e-5, rtol=1e-5)
            (y_f * w_out).sum().backward()
            (y_r * w_out).sum().backward()
            np.testing.assert_allclose(x_f.grad.detach().numpy(), x_r.grad.detach().numpy(), atol=1e-5, rtol=1e-5)

        # Weighted + scale=0 fallback paths
        xw = fire.from_numpy(x_np).requires_grad_(True)
        wt = fire.from_numpy(rng.standard_normal((16,)).astype(np.float32)).requires_grad_(True)
        yw = fire.nn.functional.rope_rms_norm(xw, cos, sin, weight=wt, eps=1e-6, scale=1.2, conj=True)
        (yw * w_out).sum().backward()
        self.assertIsNotNone(xw.grad)
        self.assertIsNotNone(wt.grad)

        xz = fire.from_numpy(x_np).requires_grad_(True)
        yz = fire.nn.functional.rope_rms_norm(xz, cos, sin, eps=1e-6, scale=0.0, conj=True)
        np.testing.assert_allclose(yz.detach().numpy(), np.zeros_like(x_np), atol=0.0)

        with self.assertRaises(_ffi.FireError):
            fire.nn.functional.rope_rms_norm(fire.zeros((2, 4, 3, 15)), cos, sin)
        with self.assertRaises(_ffi.FireError):
            fire.nn.functional.rope_rms_norm(fire.zeros((2, 5, 3, 16)), cos, sin, eps=-1.0)


class TestPerfV5FusedSdkCPU(unittest.TestCase):
    def test_softcap_cross_entropy_parity_method_binding_and_validation(self) -> None:
        rng = np.random.default_rng(101)
        x_np = (rng.standard_normal((2, 3, 11)) * 12.0).astype(np.float32)
        t_np = np.array([[0, -100, 10], [4, 2, 7]], dtype=np.int64)

        for dt, tol in (("f32", 1e-4), ("f16", 3e-2), ("bf16", 7e-2)):
            for red in ("mean", "sum", "none"):
                for ls in (0.0, 0.1):
                    x_f = fire.from_numpy(x_np).to(dtype=dt).detach().requires_grad_(True)
                    x_r = x_f.detach().clone().requires_grad_(True)
                    tgt = fire.from_numpy(t_np)

                    loss_f = F.softcap_cross_entropy(x_f, tgt, cap=15.0, ignore_index=-100, reduction=red, label_smoothing=ls)
                    loss_r = F.cross_entropy(
                        F.logit_softcap(x_r, cap=15.0).reshape(6, 11),
                        tgt.reshape(6),
                        ignore_index=-100,
                        reduction=red,
                        label_smoothing=ls,
                    )
                    if red == "none":
                        loss_r = loss_r.reshape(2, 3)
                        self.assertEqual(tuple(loss_f.shape), (2, 3))
                    else:
                        self.assertEqual(tuple(loss_f.shape), ())
                    self.assertEqual(str(loss_f.dtype), "f32")
                    np.testing.assert_allclose(loss_f.detach().numpy(), loss_r.detach().numpy(), atol=1e-4, rtol=1e-4)

                    if red == "none":
                        w = fire.from_numpy(np.array([[1.0, 2.0, 0.5], [1.5, -0.5, 0.75]], dtype=np.float32))
                        (loss_f * w).sum().backward()
                        (loss_r * w).sum().backward()
                    else:
                        loss_f.backward()
                        loss_r.backward()
                    self.assertEqual(str(x_f.grad.dtype), dt)
                    np.testing.assert_allclose(
                        x_f.grad.detach().float().numpy(),
                        x_r.grad.detach().float().numpy(),
                        atol=tol,
                        rtol=tol,
                    )

        # Tensor method binding matches F.softcap_cross_entropy.
        xm = fire.from_numpy(x_np)
        tm = fire.from_numpy(t_np)
        np.testing.assert_allclose(
            xm.softcap_cross_entropy(tm, cap=20.0).numpy(),
            F.softcap_cross_entropy(xm, tm, cap=20.0).numpy(),
            atol=1e-6,
        )

        # Validation paths.
        for bad_cap in (0.0, -5.0, float("nan"), True):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.softcap_cross_entropy(xm, tm, cap=bad_cap)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.softcap_cross_entropy(xm, tm, label_smoothing=1.2)
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        for bad_ign in (True, 1 << 64, -(1 << 64)):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.softcap_cross_entropy(xm, tm, ignore_index=bad_ign)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.softcap_cross_entropy(xm, fire.zeros((2, 3), dtype="f32"))
        self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.softcap_cross_entropy(xm, fire.zeros((2, 4), dtype="i64"))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")

    def test_embedding_cast_parity_backward_and_validation(self) -> None:
        rng = np.random.default_rng(103)
        w_np = rng.standard_normal((10, 16)).astype(np.float32)
        idx_np = np.array([[2, 5, 2], [0, 9, 5]], dtype=np.int64)
        go_np = rng.standard_normal((2, 3, 16)).astype(np.float32)

        for out_dt, tol in ((fire.float16, 5e-3), (fire.bfloat16, 4e-2), (None, 1e-5)):
            w_f = fire.from_numpy(w_np).requires_grad_(True)
            w_r = fire.from_numpy(w_np).requires_grad_(True)
            idx = fire.from_numpy(idx_np)

            y_f = F.embedding_cast(idx, w_f, out_dtype=out_dt)
            y_r = fire.ops.embedding(w_r, idx)
            if out_dt is not None:
                y_r = y_r.to(dtype=out_dt)
            self.assertEqual(str(y_f.dtype), str(y_r.dtype))
            np.testing.assert_allclose(y_f.detach().float().numpy(), y_r.detach().float().numpy(), atol=tol, rtol=tol)

            go = fire.from_numpy(go_np).to(dtype=str(y_f.dtype))
            y_f.backward(go)
            y_r.backward(go)
            self.assertEqual(str(w_f.grad.dtype), "f32")
            np.testing.assert_allclose(w_f.grad.detach().numpy(), w_r.grad.detach().numpy(), atol=tol, rtol=tol)

        with self.assertRaises(_ffi.FireError) as ctx:
            F.embedding_cast(fire.zeros((2,), dtype="i64"), fire.zeros((4,)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.embedding_cast(fire.zeros((2,), dtype="f32"), fire.zeros((4, 8)))
        self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")
        for w_dt, out_dt in (("f32", fire.int32), ("i32", fire.int32), ("i32", None), ("f32", "bool")):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.embedding_cast(fire.zeros((2,), dtype="i64"), fire.zeros((4, 8), dtype=w_dt), out_dtype=out_dt)
            self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")

    def test_qkv_linear_fp32_grad_parity_method_binding_and_validation(self) -> None:
        rng = np.random.default_rng(107)
        x_np = rng.standard_normal((2, 3, 8)).astype(np.float16)
        wq_np = rng.standard_normal((6, 8)).astype(np.float32)
        wk_np = rng.standard_normal((4, 8)).astype(np.float32)
        wv_np = rng.standard_normal((4, 8)).astype(np.float32)
        bq_np = rng.standard_normal((6,)).astype(np.float32)
        gv_np = rng.standard_normal((2, 3, 4)).astype(np.float16)
        gq_np = rng.standard_normal((2, 3, 6)).astype(np.float16)
        gk_np = rng.standard_normal((2, 3, 4)).astype(np.float16)

        x1 = fire.from_numpy(x_np).requires_grad_(True)
        wq1 = fire.from_numpy(wq_np).requires_grad_(True)
        wk1 = fire.from_numpy(wk_np).requires_grad_(True)
        wv1 = fire.from_numpy(wv_np).requires_grad_(True)
        bq1 = fire.from_numpy(bq_np).requires_grad_(True)

        x2 = fire.from_numpy(x_np).requires_grad_(True)
        wq2 = fire.from_numpy(wq_np).requires_grad_(True)
        wk2 = fire.from_numpy(wk_np).requires_grad_(True)
        wv2 = fire.from_numpy(wv_np).requires_grad_(True)
        bq2 = fire.from_numpy(bq_np).requires_grad_(True)

        q1, k1, v1 = F.qkv_linear_fp32_grad(x1, wq1, wk1, wv1, bias_q=bq1)
        q2 = F.linear_fp32_grad(x2, wq2, bq2, fp32_out=False)
        k2 = F.linear_fp32_grad(x2, wk2, None, fp32_out=False)
        v2 = F.linear_fp32_grad(x2, wv2, None, fp32_out=False)

        for a, b in ((q1, q2), (k1, k2), (v1, v2)):
            self.assertEqual(str(a.dtype), "f16")
            np.testing.assert_allclose(a.detach().float().numpy(), b.detach().float().numpy(), atol=1e-2, rtol=1e-2)

        gq, gk, gv = fire.from_numpy(gq_np), fire.from_numpy(gk_np), fire.from_numpy(gv_np)
        ((q1 * gq).float().sum() + (k1 * gk).float().sum() + (v1 * gv).float().sum()).backward()
        ((q2 * gq).float().sum() + (k2 * gk).float().sum() + (v2 * gv).float().sum()).backward()

        self.assertEqual((str(wq1.grad.dtype), str(wk1.grad.dtype), str(wv1.grad.dtype)), ("f32", "f32", "f32"))
        for g1, g2 in ((x1.grad, x2.grad), (wq1.grad, wq2.grad), (wk1.grad, wk2.grad), (wv1.grad, wv2.grad), (bq1.grad, bq2.grad)):
            np.testing.assert_allclose(g1.detach().float().numpy(), g2.detach().float().numpy(), atol=2e-2, rtol=2e-2)

        # Tensor method binding matches functional API.
        qm, km, vm = fire.from_numpy(x_np).qkv_linear_fp32_grad(fire.from_numpy(wq_np), fire.from_numpy(wk_np), fire.from_numpy(wv_np))
        qf, kf, vf = F.qkv_linear_fp32_grad(fire.from_numpy(x_np), fire.from_numpy(wq_np), fire.from_numpy(wk_np), fire.from_numpy(wv_np))
        for a, b in ((qm, qf), (km, kf), (vm, vf)):
            np.testing.assert_allclose(a.float().numpy(), b.float().numpy(), atol=1e-5)

        with self.assertRaises(_ffi.FireError) as ctx:
            F.qkv_linear_fp32_grad(fire.zeros((2, 8)), fire.zeros((6, 7)), fire.zeros((4, 8)), fire.zeros((4, 8)))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")

    def test_qk_rope_rms_norm_gqa_conj_parity_and_validation(self) -> None:
        rng = np.random.default_rng(109)
        q_np = rng.standard_normal((2, 4, 6, 16)).astype(np.float32)
        k_np = rng.standard_normal((2, 4, 2, 16)).astype(np.float32)
        ang = rng.standard_normal((1, 6, 1, 8)).astype(np.float32)
        cos = fire.from_numpy(np.cos(ang).astype(np.float32))[:, 1:5, :, :]
        sin = fire.from_numpy(np.sin(ang).astype(np.float32))[:, 1:5, :, :]
        gq = fire.from_numpy(rng.standard_normal((2, 4, 6, 16)).astype(np.float32))
        gk = fire.from_numpy(rng.standard_normal((2, 4, 2, 16)).astype(np.float32))

        for conj in (False, True):
            q1 = fire.from_numpy(q_np).requires_grad_(True)
            k1 = fire.from_numpy(k_np).requires_grad_(True)
            q2 = fire.from_numpy(q_np).requires_grad_(True)
            k2 = fire.from_numpy(k_np).requires_grad_(True)

            yq1, yk1 = F.qk_rope_rms_norm(q1, k1, cos, sin, eps=1e-6, scale_q=1.2, scale_k=0.8, conj=conj)
            yq2 = F.rope_rms_norm(q2, cos, sin, eps=1e-6, scale=1.2, conj=conj)
            yk2 = F.rope_rms_norm(k2, cos, sin, eps=1e-6, scale=0.8, conj=conj)

            np.testing.assert_allclose(yq1.detach().numpy(), yq2.detach().numpy(), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(yk1.detach().numpy(), yk2.detach().numpy(), atol=1e-5, rtol=1e-5)
            ((yq1 * gq).sum() + (yk1 * gk).sum()).backward()
            ((yq2 * gq).sum() + (yk2 * gk).sum()).backward()
            np.testing.assert_allclose(q1.grad.detach().numpy(), q2.grad.detach().numpy(), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(k1.grad.detach().numpy(), k2.grad.detach().numpy(), atol=1e-5, rtol=1e-5)

        with self.assertRaises(_ffi.FireError) as ctx:
            F.qk_rope_rms_norm(fire.zeros((2, 4, 6, 15)), fire.zeros((2, 4, 2, 15)), cos, sin)
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.qk_rope_rms_norm(fire.zeros((2, 4, 6, 16)), fire.zeros((2, 4, 2, 16)), cos, sin, eps=-1.0)
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

        # Mixed-dtype fallback (q:f16, k:f32) must preserve full f32 precision on k.
        q_f16 = fire.from_numpy(q_np.astype(np.float16))
        k_f32 = fire.from_numpy(k_np)
        yq_mix, yk_mix = F.qk_rope_rms_norm(q_f16, k_f32, cos, sin, eps=1e-6, scale_q=1.2, scale_k=0.8, conj=True)
        yk_ref = F.rope_rms_norm(k_f32, cos, sin, eps=1e-6, scale=0.8, conj=True)
        self.assertEqual((str(yq_mix.dtype), str(yk_mix.dtype)), ("f16", "f32"))
        np.testing.assert_allclose(yk_mix.detach().numpy(), yk_ref.detach().numpy(), atol=1e-6, rtol=1e-6)

    def test_fp8_quantize_transpose_method_binding_and_validation(self) -> None:
        rng = np.random.default_rng(113)
        x_np = rng.standard_normal((5, 7)).astype(np.float32) * 3.0
        x = fire.from_numpy(x_np)

        for fp8_dt, expected_dt_str in ((fire.float8_e4m3fn, "f8e4m3fn"), (fire.float8_e5m2, "f8e5m2")):
            q, inv_s = F.fp8_quantize(x, fp8_dt, transpose=False)
            qt, inv_st = F.fp8_quantize(x, fp8_dt, transpose=True)
            qm, inv_sm = x.fp8_quantize(fp8_dt, transpose=True)

            self.assertEqual((tuple(q.shape), str(q.dtype)), ((5, 7), expected_dt_str))
            self.assertEqual((tuple(qt.shape), str(qt.dtype)), ((7, 5), expected_dt_str))
            self.assertEqual((tuple(inv_s.shape), str(inv_s.dtype)), ((1,), "f32"))
            np.testing.assert_allclose(inv_s.numpy(), inv_st.numpy(), atol=0.0)
            np.testing.assert_allclose(inv_st.numpy(), inv_sm.numpy(), atol=0.0)
            np.testing.assert_allclose(qt.float().numpy(), q.float().numpy().T, atol=0.0)
            np.testing.assert_allclose(qm.float().numpy(), qt.float().numpy(), atol=0.0)
            deq = q.float().numpy() * inv_s.numpy()
            np.testing.assert_allclose(deq, x_np, atol=0.6, rtol=0.25)

        with self.assertRaises(_ffi.FireError) as ctx:
            F.fp8_quantize(fire.zeros((5,)), fire.float8_e4m3fn, transpose=True)
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.fp8_quantize(x, fire.float16)
        self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")
        with self.assertRaises(_ffi.FireError) as ctx:
            F.fp8_quantize("not_a_tensor", fire.float8_e4m3fn)  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    @staticmethod
    def _ref_fp8_linear_np(
        x: fire.Tensor, w: fire.Tensor, b: fire.Tensor | None, go: fire.Tensor
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        x2d = x.detach().reshape(-1, x.shape[-1])
        xq, xi = F.fp8_quantize(x2d, fire.float8_e4m3fn)
        wq, wi = F.fp8_quantize(w.detach(), fire.float8_e4m3fn)
        go2d = go.detach().reshape(-1, w.shape[0])
        goq, goi = F.fp8_quantize(go2d, fire.float8_e5m2)
        xf = xq.float().numpy() * float(xi.item())
        wf = wq.float().numpy() * float(wi.item())
        gof = goq.float().numpy() * float(goi.item())
        y = (xf @ wf.T).reshape(*x.shape[:-1], w.shape[0])
        if b is not None:
            y = y + b.detach().float().numpy()
        dx = (gof @ wf).reshape(x.shape)
        dw = gof.T @ xf
        db = go.detach().float().numpy().reshape(-1, w.shape[0]).sum(axis=0) if b is not None else None
        return y, dx, dw, db

    def test_fp8_linear_ranks_bias_out_dtype_mixed_precision_and_validation(self) -> None:
        rng = np.random.default_rng(127)
        # 1D, 2D, and 3D inputs with optional bias and out_dtype=fire.float32.
        for in_shape in ((8,), (4, 8), (2, 3, 8)):
            for with_bias in (False, True):
                for out_dt in (None, fire.float32):
                    x_np = rng.standard_normal(in_shape).astype(np.float16)
                    w_np = rng.standard_normal((6, 8)).astype(np.float32)
                    b_np = rng.standard_normal((6,)).astype(np.float32) if with_bias else None

                    x = fire.from_numpy(x_np).requires_grad_(True)
                    w = fire.from_numpy(w_np).requires_grad_(True)
                    b = fire.from_numpy(b_np).requires_grad_(True) if b_np is not None else None

                    y = F.fp8_linear(x, w, b, out_dtype=out_dt)
                    exp_dt = "f32" if out_dt is not None else "f16"
                    self.assertEqual(tuple(y.shape), (*in_shape[:-1], 6))
                    self.assertEqual(str(y.dtype), exp_dt)

                    go_np = rng.standard_normal(y.shape).astype(np.float32)
                    go = fire.from_numpy(go_np if exp_dt == "f32" else go_np.astype(np.float16))
                    ref_y, ref_dx, ref_dw, ref_db = self._ref_fp8_linear_np(x, w, b, go)
                    np.testing.assert_allclose(y.detach().float().numpy(), ref_y, atol=3e-2, rtol=3e-2)

                    y.backward(go)
                    self.assertEqual(str(x.grad.dtype), "f16")
                    self.assertEqual(str(w.grad.dtype), "f32")
                    np.testing.assert_allclose(x.grad.detach().float().numpy(), ref_dx, atol=3e-2, rtol=3e-2)
                    np.testing.assert_allclose(w.grad.detach().numpy(), ref_dw, atol=3e-2, rtol=3e-2)
                    if b is not None:
                        self.assertEqual(str(b.grad.dtype), "f32")
                        np.testing.assert_allclose(b.grad.detach().numpy(), ref_db, atol=3e-2, rtol=3e-2)

        # BF16 input + F32 weight mixed precision: BF16 dx and F32 dw/db.
        for out_dt, exp_dt in ((None, "bf16"), (fire.float32, "f32")):
            x_bf = fire.from_numpy(rng.standard_normal((2, 4, 8)).astype(np.float32)).to(dtype="bf16").detach().requires_grad_(True)
            w_f32 = fire.from_numpy(rng.standard_normal((6, 8)).astype(np.float32)).requires_grad_(True)
            b_f32 = fire.from_numpy(rng.standard_normal((6,)).astype(np.float32)).requires_grad_(True)
            y_bf = F.fp8_linear(x_bf, w_f32, b_f32, out_dtype=out_dt)
            self.assertEqual((tuple(y_bf.shape), str(y_bf.dtype)), ((2, 4, 6), exp_dt))
            go_bf = fire.from_numpy(rng.standard_normal((2, 4, 6)).astype(np.float32)).to(dtype=exp_dt)
            ref_y, ref_dx, ref_dw, ref_db = self._ref_fp8_linear_np(x_bf, w_f32, b_f32, go_bf)
            np.testing.assert_allclose(y_bf.detach().float().numpy(), ref_y, atol=6e-2, rtol=6e-2)
            y_bf.backward(go_bf)
            self.assertEqual(str(x_bf.grad.dtype), "bf16")
            self.assertEqual(str(w_f32.grad.dtype), "f32")
            self.assertEqual(str(b_f32.grad.dtype), "f32")
            np.testing.assert_allclose(x_bf.grad.detach().float().numpy(), ref_dx, atol=6e-2, rtol=6e-2)
            np.testing.assert_allclose(w_f32.grad.detach().numpy(), ref_dw, atol=6e-2, rtol=6e-2)
            np.testing.assert_allclose(b_f32.grad.detach().numpy(), ref_db, atol=6e-2, rtol=6e-2)

        # Partial requires_grad combinations.
        x_base = rng.standard_normal((3, 8)).astype(np.float32)
        w_base = rng.standard_normal((5, 8)).astype(np.float32)
        b_base = rng.standard_normal((5,)).astype(np.float32)
        go_p = fire.from_numpy(rng.standard_normal((3, 5)).astype(np.float32))
        for req_x, req_w, req_b in ((False, True, False), (True, False, False), (False, False, True), (False, False, False)):
            xp = fire.from_numpy(x_base).requires_grad_(req_x)
            wp = fire.from_numpy(w_base).requires_grad_(req_w)
            bp = fire.from_numpy(b_base).requires_grad_(req_b) if req_b else None
            yp = F.fp8_linear(xp, wp, bp)
            self.assertEqual(yp.requires_grad, req_x or req_w or req_b)
            if yp.requires_grad:
                _, ref_dx, ref_dw, ref_db = self._ref_fp8_linear_np(xp, wp, bp, go_p)
                yp.backward(go_p)
                if req_x:
                    np.testing.assert_allclose(xp.grad.detach().numpy(), ref_dx, atol=1e-3, rtol=1e-3)
                else:
                    self.assertIsNone(xp.grad)
                if req_w:
                    np.testing.assert_allclose(wp.grad.detach().numpy(), ref_dw, atol=1e-3, rtol=1e-3)
                else:
                    self.assertIsNone(wp.grad)
                if bp is not None:
                    np.testing.assert_allclose(bp.grad.detach().numpy(), ref_db, atol=1e-3, rtol=1e-3)

        # Tensor method binding matches F.fp8_linear.
        xm = fire.from_numpy(x_base)
        wm = fire.from_numpy(w_base)
        bm = fire.from_numpy(b_base)
        np.testing.assert_allclose(
            xm.fp8_linear(wm, bm, out_dtype=fire.float32).numpy(),
            F.fp8_linear(xm, wm, bm, out_dtype=fire.float32).numpy(),
            atol=0.0,
        )

        # Validation guards.
        for bad_args in (("bad", wm, None), (xm, "bad", None), (xm, wm, "bad")):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.fp8_linear(*bad_args)  # type: ignore[arg-type]
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        for bad_x, bad_w, bad_b in (
            (fire.tensor(1.0), fire.zeros((4, 1)), None),
            (fire.zeros((2, 4)), fire.zeros((2, 3, 4)), None),
            (fire.zeros((2, 5)), fire.zeros((6, 4)), None),
            (fire.zeros((2, 4)), fire.zeros((6, 4)), fire.zeros((5,))),
            (fire.zeros((2, 4)), fire.zeros((6, 4)), fire.zeros((1, 6))),
        ):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.fp8_linear(bad_x, bad_w, bad_b)
            self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        for bad_dt in (fire.int32, fire.float64, fire.float8_e4m3fn):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.fp8_linear(xm, wm, out_dtype=bad_dt)
            self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")
        real_lib = _ffi.get_lib()
        missing_fp8_lin = type(
            "_Lib",
            (),
            {"__getattr__": lambda _s, name: (_ for _ in ()).throw(AttributeError(name)) if name == "fire_fp8_linear" else getattr(real_lib, name)},
        )()
        with patch.object(_ffi, "get_lib", return_value=missing_fp8_lin):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.fp8_linear(xm, wm)
            self.assertEqual(ctx.exception.code, "BACKEND_UNAVAILABLE")

    def test_fp8_qkv_linear_mha_gqa_partial_backward_method_and_validation(self) -> None:
        rng = np.random.default_rng(131)

        def unit_amax(arr: np.ndarray) -> np.ndarray:
            return (arr / np.max(np.abs(arr))).astype(np.float32)

        # MHA (8/8/8) and GQA (8/4/4) across f32 and bf16+f32 mixed precision.
        for (dq, dk, dv), in_dt, with_all_bias, tol in (
            ((8, 8, 8), "f32", True, 1e-3),
            ((8, 4, 4), "bf16", False, 6e-2),
        ):
            x_np = rng.standard_normal((2, 3, 8)).astype(np.float32)
            wq_np = unit_amax(rng.standard_normal((dq, 8)).astype(np.float32))
            wk_np = unit_amax(rng.standard_normal((dk, 8)).astype(np.float32))
            wv_np = unit_amax(rng.standard_normal((dv, 8)).astype(np.float32))
            bq_np = rng.standard_normal((dq,)).astype(np.float32)
            bk_np = rng.standard_normal((dk,)).astype(np.float32) if with_all_bias else None
            bv_np = rng.standard_normal((dv,)).astype(np.float32) if with_all_bias else None

            x1 = fire.from_numpy(x_np).to(dtype=in_dt).detach().requires_grad_(True)
            wq1 = fire.from_numpy(wq_np).requires_grad_(True)
            wk1 = fire.from_numpy(wk_np).requires_grad_(True)
            wv1 = fire.from_numpy(wv_np).requires_grad_(True)
            bq1 = fire.from_numpy(bq_np).requires_grad_(True)
            bk1 = fire.from_numpy(bk_np).requires_grad_(True) if bk_np is not None else None
            bv1 = fire.from_numpy(bv_np).requires_grad_(True) if bv_np is not None else None

            x2 = x1.detach().clone().requires_grad_(True)
            wq2 = fire.from_numpy(wq_np).requires_grad_(True)
            wk2 = fire.from_numpy(wk_np).requires_grad_(True)
            wv2 = fire.from_numpy(wv_np).requires_grad_(True)
            bq2 = fire.from_numpy(bq_np).requires_grad_(True)
            bk2 = fire.from_numpy(bk_np).requires_grad_(True) if bk_np is not None else None
            bv2 = fire.from_numpy(bv_np).requires_grad_(True) if bv_np is not None else None

            q1, k1, v1 = F.fp8_qkv_linear(x1, wq1, wk1, wv1, bias_q=bq1, bias_k=bk1, bias_v=bv1)
            q2 = F.fp8_linear(x2, wq2, bq2)
            k2 = F.fp8_linear(x2, wk2, bk2)
            v2 = F.fp8_linear(x2, wv2, bv2)

            self.assertEqual((tuple(q1.shape), tuple(k1.shape), tuple(v1.shape)), ((2, 3, dq), (2, 3, dk), (2, 3, dv)))
            for a, b in ((q1, q2), (k1, k2), (v1, v2)):
                self.assertEqual(str(a.dtype), in_dt)
                np.testing.assert_allclose(a.detach().float().numpy(), b.detach().float().numpy(), atol=tol, rtol=tol)

            gq = fire.from_numpy(unit_amax(rng.standard_normal((2, 3, dq)).astype(np.float32))).to(dtype=in_dt)
            gk = fire.from_numpy(unit_amax(rng.standard_normal((2, 3, dk)).astype(np.float32))).to(dtype=in_dt)
            gv = fire.from_numpy(unit_amax(rng.standard_normal((2, 3, dv)).astype(np.float32))).to(dtype=in_dt)
            ((q1 * gq).float().sum() + (k1 * gk).float().sum() + (v1 * gv).float().sum()).backward()
            ((q2 * gq).float().sum() + (k2 * gk).float().sum() + (v2 * gv).float().sum()).backward()

            self.assertEqual(str(x1.grad.dtype), in_dt)
            self.assertEqual((str(wq1.grad.dtype), str(wk1.grad.dtype), str(wv1.grad.dtype)), ("f32", "f32", "f32"))
            pairs = [(x1.grad, x2.grad), (wq1.grad, wq2.grad), (wk1.grad, wk2.grad), (wv1.grad, wv2.grad), (bq1.grad, bq2.grad)]
            if bk1 is not None and bk2 is not None and bv1 is not None and bv2 is not None:
                pairs.extend([(bk1.grad, bk2.grad), (bv1.grad, bv2.grad)])
            for g1, g2 in pairs:
                np.testing.assert_allclose(g1.detach().float().numpy(), g2.detach().float().numpy(), atol=tol, rtol=tol)

        # Partial unused output backward (loss uses only Q and V; K branch is unused).
        x_np = rng.standard_normal((2, 3, 8)).astype(np.float32)
        wq_np = unit_amax(rng.standard_normal((6, 8)).astype(np.float32))
        wk_np = unit_amax(rng.standard_normal((4, 8)).astype(np.float32))
        wv_np = unit_amax(rng.standard_normal((4, 8)).astype(np.float32))
        gq_f = fire.from_numpy(unit_amax(rng.standard_normal((2, 3, 6)).astype(np.float32)))
        gv_f = fire.from_numpy(unit_amax(rng.standard_normal((2, 3, 4)).astype(np.float32)))
        for wk_req in (True, False):
            xp1 = fire.from_numpy(x_np).requires_grad_(True)
            wqp1 = fire.from_numpy(wq_np).requires_grad_(True)
            wkp1 = fire.from_numpy(wk_np).requires_grad_(wk_req)
            wvp1 = fire.from_numpy(wv_np).requires_grad_(True)
            xp2 = fire.from_numpy(x_np).requires_grad_(True)
            wqp2 = fire.from_numpy(wq_np).requires_grad_(True)
            wvp2 = fire.from_numpy(wv_np).requires_grad_(True)

            qp1, _kp1, vp1 = F.fp8_qkv_linear(xp1, wqp1, wkp1, wvp1)
            qp2 = F.fp8_linear(xp2, wqp2)
            vp2 = F.fp8_linear(xp2, wvp2)
            ((qp1 * gq_f).sum() + (vp1 * gv_f).sum()).backward()
            ((qp2 * gq_f).sum() + (vp2 * gv_f).sum()).backward()

            if not wk_req:
                self.assertIsNone(wkp1.grad)
            elif wkp1.grad is not None:
                np.testing.assert_allclose(wkp1.grad.detach().numpy(), 0.0, atol=0.0)
            for g1, g2 in ((xp1.grad, xp2.grad), (wqp1.grad, wqp2.grad), (wvp1.grad, wvp2.grad)):
                np.testing.assert_allclose(g1.detach().numpy(), g2.detach().numpy(), atol=1e-3, rtol=1e-3)

        # Tensor.fp8_qkv_linear matches F.fp8_qkv_linear.
        xm = fire.from_numpy(x_np)
        wqm, wkm, wvm = fire.from_numpy(wq_np), fire.from_numpy(wk_np), fire.from_numpy(wv_np)
        qm, km, vm = xm.fp8_qkv_linear(wqm, wkm, wvm)
        qf, kf, vf = F.fp8_qkv_linear(xm, wqm, wkm, wvm)
        for a, b in ((qm, qf), (km, kf), (vm, vf)):
            np.testing.assert_allclose(a.numpy(), b.numpy(), atol=0.0)

        # Validation guards.
        with self.assertRaises(_ffi.FireError) as ctx:
            F.fp8_qkv_linear("bad", wqm, wkm, wvm)  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        for bad_call in (
            (fire.tensor(1.0), fire.zeros((4, 1)), fire.zeros((4, 1)), fire.zeros((4, 1))),
            (fire.zeros((2, 8)), fire.zeros((6, 7)), fire.zeros((4, 8)), fire.zeros((4, 8))),
            (fire.zeros((2, 8)), fire.zeros((6, 8)), fire.zeros((4, 8)), fire.zeros((4, 8)), fire.zeros((5,))),
        ):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.fp8_qkv_linear(*bad_call)
            self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        real_lib = _ffi.get_lib()
        missing_fp8_qkv = type(
            "_Lib",
            (),
            {"__getattr__": lambda _s, name: (_ for _ in ()).throw(AttributeError(name)) if name == "fire_fp8_qkv_linear" else getattr(real_lib, name)},
        )()
        with patch.object(_ffi, "get_lib", return_value=missing_fp8_qkv):
            with self.assertRaises(_ffi.FireError) as ctx:
                F.fp8_qkv_linear(xm, wqm, wkm, wvm)
            self.assertEqual(ctx.exception.code, "BACKEND_UNAVAILABLE")

    def test_float8_linear_fp32_out_f16_vs_bf16_and_from_linear(self) -> None:
        rng = np.random.default_rng(137)
        x_np = rng.standard_normal((2, 3, 8)).astype(np.float32)

        lin = fire.Float8Linear(8, 6, bias=True, seed=7, fp32_out=True)
        self.assertTrue(lin.fp32_out)

        # float16 input with fp32_out=True produces float32 output and preserves f16 dx / f32 dw.
        x_f16 = fire.from_numpy(x_np.astype(np.float16)).requires_grad_(True)
        y_f16 = lin(x_f16)
        self.assertEqual((tuple(y_f16.shape), str(y_f16.dtype)), ((2, 3, 6), "f32"))
        ref_f16 = F.fp8_linear(x_f16.detach(), lin.weight.detach(), lin.bias.detach(), out_dtype=fire.float32)
        np.testing.assert_allclose(y_f16.detach().numpy(), ref_f16.numpy(), atol=0.0)
        y_f16.sum().backward()
        self.assertEqual(str(x_f16.grad.dtype), "f16")
        self.assertEqual(str(lin.weight.grad.dtype), "f32")
        self.assertEqual(str(lin.bias.grad.dtype), "f32")

        # bfloat16 input with fp32_out=True keeps bfloat16 output (no unnecessary FP32 cast).
        lin.zero_grad()
        x_bf16 = fire.from_numpy(x_np).to(dtype="bf16").detach().requires_grad_(True)
        y_bf16 = lin(x_bf16)
        self.assertEqual((tuple(y_bf16.shape), str(y_bf16.dtype)), ((2, 3, 6), "bf16"))
        ref_bf16 = F.fp8_linear(x_bf16.detach(), lin.weight.detach(), lin.bias.detach())
        np.testing.assert_allclose(y_bf16.detach().float().numpy(), ref_bf16.float().numpy(), atol=0.0)
        y_bf16.float().sum().backward()
        self.assertEqual(str(x_bf16.grad.dtype), "bf16")
        self.assertEqual(str(lin.weight.grad.dtype), "f32")
        self.assertEqual(str(lin.bias.grad.dtype), "f32")

        # Default fp32_out=False keeps float16 output on float16 input.
        lin_default = fire.Float8Linear(8, 6, bias=False, seed=7)
        self.assertFalse(lin_default.fp32_out)
        self.assertEqual(str(lin_default(fire.from_numpy(x_np.astype(np.float16))).dtype), "f16")

        # from_tensors & from_linear propagate fp32_out.
        w_t = fire.from_numpy(rng.standard_normal((6, 8)).astype(np.float32)).requires_grad_(True)
        b_t = fire.from_numpy(rng.standard_normal((6,)).astype(np.float32)).requires_grad_(True)
        ft = fire.Float8Linear.from_tensors(w_t, b_t, fp32_out=True)
        self.assertTrue(ft.fp32_out)
        self.assertEqual(str(ft(fire.from_numpy(x_np.astype(np.float16))).dtype), "f32")
        self.assertEqual(str(ft(fire.from_numpy(x_np).to(dtype="bf16")).dtype), "bf16")

        base_plain = nn.Linear(8, 6, bias=True, seed=3)
        self.assertFalse(fire.Float8Linear.from_linear(base_plain).fp32_out)
        base_fp32 = nn.Linear(8, 6, bias=True, seed=4)
        base_fp32.fp32_out = True  # type: ignore[attr-defined]
        conv_fp32 = fire.Float8Linear.from_linear(base_fp32)
        self.assertTrue(conv_fp32.fp32_out)
        self.assertEqual(str(conv_fp32(fire.from_numpy(x_np.astype(np.float16))).dtype), "f32")
        self.assertEqual(str(conv_fp32(fire.from_numpy(x_np).to(dtype="bf16")).dtype), "bf16")

        # Weight/bias attribute validation.
        bad_lin = fire.Float8Linear(4, 3, bias=False, seed=1)
        bad_lin.weight = "not_a_tensor"  # type: ignore[assignment]
        with self.assertRaises(_ffi.FireError) as ctx:
            bad_lin(fire.zeros((2, 4)))
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        bad_lin2 = fire.Float8Linear(4, 3, bias=False, seed=1)
        bad_lin2.bias = "not_a_tensor"  # type: ignore[assignment]
        with self.assertRaises(_ffi.FireError) as ctx:
            bad_lin2(fire.zeros((2, 4)))
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    def test_float8_linear_releases_native_handle_and_validates_inputs(self) -> None:
        lin = fire.Float8Linear(4, 3, bias=True, seed=7)
        self.assertEqual(lin._handle, 0)
        self.assertEqual((lin.in_features, lin.out_features), (4, 3))

        lin.to(dtype="bf16")
        self.assertEqual(lin._handle, 0)
        self.assertEqual(str(lin.weight.dtype), "bf16")
        self.assertEqual(str(lin.bias.dtype), "bf16")
        self.assertTrue(lin.weight.requires_grad)
        self.assertTrue(lin.bias.requires_grad)
        y_bf = lin(fire.ones((2, 4), dtype="bf16"))
        self.assertEqual((tuple(y_bf.shape), str(y_bf.dtype)), ((2, 3), "bf16"))

        w = fire.zeros((3, 4), dtype="f32").requires_grad_(True)
        b = fire.zeros((3,), dtype="f32").requires_grad_(True)
        ft = fire.Float8Linear.from_tensors(w, b)
        self.assertEqual(ft._handle, 0)
        self.assertEqual((ft.in_features, ft.out_features), (4, 3))

        with self.assertRaises(_ffi.FireError) as ctx:
            fire.Float8Linear.from_tensors("bad")  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(_ffi.FireError) as ctx:
            fire.Float8Linear.from_tensors(w, "bad")  # type: ignore[arg-type]
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

        for bad_w_dt in ("f64", "f8e4m3fn", "i32"):
            with self.assertRaises(_ffi.FireError) as ctx:
                fire.Float8Linear.from_tensors(fire.zeros((3, 4), dtype=bad_w_dt))
            self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")

        ft.weight = fire.zeros((2, 3, 4), dtype="f32")
        with self.assertRaises(_ffi.FireError) as ctx:
            ft(fire.zeros((2, 4), dtype="f32"))
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        self.assertEqual((ft.in_features, ft.out_features), (4, 3))

    def test_fp8_qkv_linear_prevalidates_bias_dtype_and_device(self) -> None:
        x = fire.zeros((2, 8), dtype="f32")
        wq = fire.zeros((6, 8), dtype="f32")
        wk = fire.zeros((4, 8), dtype="f32")
        wv = fire.zeros((4, 8), dtype="f32")
        bad_dtypes = {
            (kw, bad_dt): fire.zeros((dim,), dtype=bad_dt)
            for bad_dt in ("i32", "bool", "c64")
            for kw, dim in (("bias_q", 6), ("bias_k", 4), ("bias_v", 4))
        }
        meta_biases = {
            kw: fire.zeros((dim,), dtype="f32", device="meta")
            for kw, dim in (("bias_q", 6), ("bias_k", 4), ("bias_v", 4))
        }

        def _fail_native(*_args: object) -> int:
            raise AssertionError("fire_fp8_qkv_linear must not execute on invalid bias")

        real_lib = _ffi.get_lib()
        spy_lib = type(
            "_SpyLib",
            (),
            {
                "__getattr__": lambda _s, name: (
                    _fail_native if name == "fire_fp8_qkv_linear" else getattr(real_lib, name)
                )
            },
        )()

        with patch.object(_ffi, "get_lib", return_value=spy_lib):
            for (kw, _bad_dt), b_bad in bad_dtypes.items():
                with self.assertRaises(_ffi.FireError) as ctx:
                    F.fp8_qkv_linear(x, wq, wk, wv, **{kw: b_bad})
                self.assertEqual(ctx.exception.code, "DTYPE_MISMATCH")

            for kw, b_meta in meta_biases.items():
                with self.assertRaises(_ffi.FireError) as ctx:
                    F.fp8_qkv_linear(x, wq, wk, wv, **{kw: b_meta})
                self.assertEqual(ctx.exception.code, "DEVICE_MISMATCH")

    def test_dup_handle_and_optimizer_load_state_dict_dtype_cast(self) -> None:
        x = fire.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32)).requires_grad_(True)
        y = x * 2.0
        orig_h, orig_sid = y.handle, y.storage_id
        dup_h = int(_ffi.get_lib().fire_tensor_dup_handle(orig_h))
        self.assertNotEqual(dup_h, 0)
        self.assertNotEqual(dup_h, orig_h)
        y_dup = fire.Tensor(dup_h)
        self.assertEqual(y_dup.storage_id, orig_sid)
        self.assertTrue(y_dup.requires_grad)
        del y
        np.testing.assert_allclose(y_dup.detach().numpy(), np.array([2.0, 4.0, 6.0], dtype=np.float32), atol=0.0)
        y_dup.sum().backward()
        np.testing.assert_allclose(x.grad.detach().numpy(), np.array([2.0, 2.0, 2.0], dtype=np.float32), atol=1e-6)
        self.assertEqual(int(_ffi.get_lib().fire_tensor_dup_handle(0)), 0)

        p_f32 = fire.ones((4,), dtype="f32").requires_grad_(True)
        p_bf16 = fire.ones((4,), dtype="bf16").requires_grad_(True)
        opt = fire.optim.Optimizer([p_f32, p_bf16], {"lr": 1e-3})
        opt.load_state_dict({
            "state": {
                0: {"exp_avg": fire.full((4,), 0.5, dtype="f16"), "step": fire.tensor(7, dtype="i64"), "count": 3},
                1: {"exp_avg": fire.full((4,), 1.5, dtype="f32")},
            },
            "param_groups": [{"lr": 1e-3, "params": [0, 1]}],
        })
        self.assertEqual(str(opt.state[p_f32]["exp_avg"].dtype), "f32")
        self.assertEqual(str(opt.state[p_f32]["step"].dtype), "i64")
        self.assertEqual(opt.state[p_f32]["count"], 3)
        self.assertEqual(str(opt.state[p_bf16]["exp_avg"].dtype), "bf16")
        np.testing.assert_allclose(opt.state[p_f32]["exp_avg"].numpy(), np.full((4,), 0.5, dtype=np.float32), atol=1e-3)
        np.testing.assert_allclose(opt.state[p_bf16]["exp_avg"].float().numpy(), np.full((4,), 1.5, dtype=np.float32), atol=1e-2)


class TestModuleLineBudget(unittest.TestCase):
    def test_all_python_fire_modules_under_450_lines(self) -> None:
        fire_dir = PYTHON_ROOT / "fire"

        def line_count(path: Path) -> int:
            with path.open("rb") as handle:
                return sum(1 for _ in handle)

        for path in sorted(fire_dir.glob("*.py")):
            lines = line_count(path)
            self.assertLess(lines, 450, f"{path.name} has {lines} lines (must be < 450)")
        self.assertLess(line_count(fire_dir / "_fused_transformer.py"), 300)
        self.assertLess(line_count(fire_dir / "functional_longtail.py"), 300)
        self.assertLess(line_count(fire_dir / "_tensor_dropin.py"), 160)
        self.assertLess(line_count(fire_dir / "gpu_async.py"), 440)
        self.assertLess(line_count(fire_dir / "device_backends.py"), 420)
        self.assertLess(line_count(fire_dir / "_muon_cuda.py"), 320)
        self.assertLess(line_count(fire_dir / "_optim_cuda.py"), 240)
        self.assertLess(line_count(fire_dir / "_dropin_nanochat.py"), 300)


if __name__ == "__main__":
    unittest.main()
