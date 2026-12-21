"""Comprehensive Wave 7 High-Priority PyTorch 2.14.1 raw parity, zero-copy interop, and guard tests."""

from __future__ import annotations

import ast
import ctypes
import gc
import math
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import unittest
import weakref

import numpy as np
import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402


def det_sin(shape: list[int] | tuple[int, ...], seed: float, scale: float = 1.0) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=torch.float32).reshape(list(shape))


def w_loss(out: fire.Tensor, w: torch.Tensor) -> fire.Tensor:
    return fire.sum(out * fire.from_torch(w, device=out.device))


def pick_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def ref_to_fp8_dynamic(x: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_max = torch.finfo(fp8_dtype).max
    x_f32 = x.float()
    amax = x_f32.abs().max()
    scale = (fp8_max / amax.double().clamp(min=1e-12)).float()
    x_fp8 = (x_f32 * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    inv_scale = scale.reciprocal()
    return x_fp8, inv_scale


class _RefFloat8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x_fp8, x_inv = ref_to_fp8_dynamic(x, torch.float8_e4m3fn)
        w_fp8, w_inv = ref_to_fp8_dynamic(w, torch.float8_e4m3fn)
        ctx.save_for_backward(x_fp8, x_inv, w_fp8, w_inv)
        return (torch.matmul(x_fp8.float(), w_fp8.float().t()) * (x_inv * w_inv)).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_fp8, x_inv, w_fp8, w_inv = ctx.saved_tensors
        go_fp8, go_inv = ref_to_fp8_dynamic(grad_out.contiguous(), torch.float8_e5m2)
        gx = (torch.matmul(go_fp8.float(), w_fp8.float()) * (go_inv * w_inv)).to(grad_out.dtype)
        gw = (torch.matmul(go_fp8.float().t(), x_fp8.float()) * (go_inv * x_inv)).to(grad_out.dtype)
        return gx, gw


class FireHighPriorityParityTest(unittest.TestCase):
    """Live PyTorch 2.14.1 & NumPy parity tests across Wave 7 Groups 1-6 plus structural guards."""

    def _close(self, actual: fire.Tensor, expected: torch.Tensor, tol: float = 1e-4) -> None:
        torch.testing.assert_close(actual.to_torch(), expected.detach().cpu(), rtol=tol, atol=tol)

    # ------------------------------------------------------------------
    # Group 3: True Zero-Copy DLPack (v0.8 & v1.0+, Views, FP8) & NumPy
    # ------------------------------------------------------------------

    def test_dlpack_zero_copy_bidirectional_v08_and_v10(self) -> None:
        # 1. Default v1.0+ protocol via __dlpack__(max_version=(1, 0)) Fire -> Torch
        f_a = fire.arange(12, dtype="f32").reshape([3, 4])
        self.assertEqual(f_a.__dlpack_device__(), (1, 0))
        t_from_f = torch.from_dlpack(f_a)
        self.assertEqual(t_from_f.data_ptr(), f_a.data_ptr())
        self.assertEqual(tuple(t_from_f.shape), (3, 4))
        # Mutate PyTorch view -> immediately visible in Fire
        t_from_f[0, 1] = 99.5
        self.assertAlmostEqual(float(f_a[0, 1].item()), 99.5, places=6)
        # Mutate Fire tensor -> immediately visible in PyTorch
        f_a[2, 3] = -42.25
        self.assertAlmostEqual(float(t_from_f[2, 3].item()), -42.25, places=6)

        # 2. Explicit v1.0+ capsule & legacy v0.8 capsule Fire -> Torch
        f_v1 = fire.tensor([[1.0, 2.0], [3.0, 4.0]], dtype="f32")
        t_v1 = torch.from_dlpack(f_v1.__dlpack__(max_version=(1, 0)))
        self.assertEqual(t_v1.data_ptr(), f_v1.data_ptr())
        t_v1[1, 0] = 7.25
        self.assertAlmostEqual(float(f_v1[1, 0].item()), 7.25, places=6)

        f_v08 = fire.tensor([[10.0, 20.0], [30.0, 40.0]], dtype="f32")
        t_v08 = torch.from_dlpack(fire.to_dlpack(f_v08))
        self.assertEqual(t_v08.data_ptr(), f_v08.data_ptr())
        t_v08[0, 0] = -13.5
        self.assertAlmostEqual(float(f_v08[0, 0].item()), -13.5, places=6)

        # 3. Torch -> Fire (both v1.0+ via __dlpack__ and v0.8 via torch.utils.dlpack.to_dlpack)
        t_src = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        f_from_t = fire.from_dlpack(t_src)
        self.assertEqual(f_from_t.data_ptr(), t_src.data_ptr())
        self.assertEqual(f_from_t.shape, (3, 4))
        f_from_t[1, 2] = 123.75
        self.assertAlmostEqual(float(t_src[1, 2].item()), 123.75, places=6)
        t_src[2, 0] = -8.5
        self.assertAlmostEqual(float(f_from_t[2, 0].item()), -8.5, places=6)

        t_legacy = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float64)
        f_legacy = fire.from_dlpack(torch.utils.dlpack.to_dlpack(t_legacy))
        self.assertEqual(f_legacy.data_ptr(), t_legacy.data_ptr())
        self.assertEqual(f_legacy.dtype, "f64")
        f_legacy[0, 1] = -99.125
        self.assertAlmostEqual(float(t_legacy[0, 1].item()), -99.125, places=9)

        # 4. Lifetime safety after deleting producer
        t_temp = torch.arange(8, dtype=torch.float32) * 2.0
        f_owner = fire.from_dlpack(t_temp)
        del t_temp
        gc.collect()
        self.assertEqual(f_owner.tolist(), [float(i * 2) for i in range(8)])

    def test_dlpack_non_contiguous_offset_views_and_fp8(self) -> None:
        # Non-contiguous + non-zero offset view: Fire -> Torch
        base_f = fire.arange(24, dtype="f32").reshape([4, 6])
        view_f = base_f.narrow(0, 1, 2).narrow(1, 2, 3).transpose(0, 1)  # shape (3, 2), strides (1, 6), offset > 0
        self.assertFalse(view_f.is_contiguous)
        t_view = torch.from_dlpack(view_f)
        self.assertEqual(t_view.data_ptr(), view_f.data_ptr())
        self.assertEqual(tuple(t_view.shape), view_f.shape)
        self.assertEqual(tuple(t_view.stride()), view_f.strides)
        torch.testing.assert_close(t_view, view_f.to_torch())
        t_view[2, 1] = 555.0
        self.assertAlmostEqual(float(base_f[2, 4].item()), 555.0, places=5)

        # Non-contiguous + non-zero offset view: Torch -> Fire
        base_t = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        view_t = base_t[1:3, 2:5].transpose(0, 1)
        f_view = fire.from_dlpack(view_t)
        self.assertEqual(f_view.data_ptr(), view_t.data_ptr())
        self.assertEqual(f_view.shape, tuple(view_t.shape))
        self.assertEqual(f_view.strides, tuple(view_t.stride()))
        self._close(f_view, view_t, 1e-6)
        f_view[1, 0] = -333.5
        self.assertAlmostEqual(float(base_t[1, 3].item()), -333.5, places=5)

        # FP8 (float8_e4m3fn & float8_e5m2) zero-copy DLPack bidirectional
        for f_dt, t_dt in [(fire.float8_e4m3fn, torch.float8_e4m3fn), (fire.float8_e5m2, torch.float8_e5m2)]:
            raw_t = torch.tensor([0.0, -0.5, 1.5, 12.0, 240.0, -448.0], dtype=torch.float32).to(t_dt)
            f_imp = fire.from_dlpack(raw_t)
            self.assertEqual(f_imp.dtype, f_dt)
            self.assertEqual(f_imp.data_ptr(), raw_t.data_ptr())
            self.assertEqual(f_imp.to_torch().view(torch.uint8).tolist(), raw_t.view(torch.uint8).tolist())

            f_own = fire.from_torch(raw_t)
            t_exp = torch.from_dlpack(f_own)
            self.assertEqual(t_exp.dtype, t_dt)
            self.assertEqual(t_exp.data_ptr(), f_own.data_ptr())
            self.assertEqual(t_exp.view(torch.uint8).tolist(), raw_t.view(torch.uint8).tolist())

    def test_numpy_zero_copy_bidirectional_views_and_gc_safety(self) -> None:
        # 1. NumPy -> Fire zero-copy across dtypes + bidirectional mutation
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        ft = fire.from_numpy(arr)
        self.assertEqual(ft.data_ptr(), int(arr.ctypes.data))
        self.assertEqual(ft.shape, (3, 4))
        self.assertEqual(ft.dtype, "f32")
        arr[0, 2] = 77.5
        self.assertAlmostEqual(float(ft[0, 2].item()), 77.5, places=6)
        ft[2, 1] = -19.25
        self.assertAlmostEqual(float(arr[2, 1]), -19.25, places=6)

        # Strided positive-step NumPy slice -> Fire zero-copy
        arr_big = np.arange(24, dtype=np.int64).reshape(4, 6)
        arr_slice = arr_big[1::2, 1:5:2]
        ft_slice = fire.from_numpy(arr_slice)
        self.assertEqual(ft_slice.data_ptr(), int(arr_slice.ctypes.data))
        self.assertEqual(ft_slice.tolist(), arr_slice.tolist())
        arr_slice[0, 1] = 999999
        self.assertEqual(int(ft_slice[0, 1].item()), 999999)

        # 2. Fire -> NumPy zero-copy + bidirectional mutation
        ft2 = fire.arange(12, dtype="f64").reshape([3, 4])
        np_view = ft2.numpy()
        self.assertEqual(int(np_view.ctypes.data), ft2.data_ptr())
        self.assertEqual(np_view.dtype, np.float64)
        np_view[1, 3] = 88.125
        self.assertAlmostEqual(float(ft2[1, 3].item()), 88.125, places=9)
        ft2[0, 0] = -3.5
        self.assertAlmostEqual(float(np_view[0, 0]), -3.5, places=9)

        # 3. GC / lifetime safety in both directions
        tmp_np = np.linspace(-5.0, 5.0, 16, dtype=np.float32).reshape(4, 4)
        expected_vals = tmp_np.copy()
        ft_from_np = fire.from_numpy(tmp_np)
        del tmp_np
        gc.collect()
        np.testing.assert_allclose(ft_from_np.numpy(), expected_vals, rtol=0, atol=0)

        tmp_ft = fire.arange(16, dtype="i32").reshape([4, 4])
        np_from_ft = tmp_ft.numpy()
        del tmp_ft
        gc.collect()
        np.testing.assert_array_equal(np_from_ft, np.arange(16, dtype=np.int32).reshape(4, 4))

        # 4. Validation errors (negative stride NumPy & requires_grad Tensor.numpy)
        with self.assertRaises(FireError):
            fire.from_numpy(np.arange(6, dtype=np.float32)[::-1])
        grad_t = fire.tensor([1.0, 2.0], requires_grad=True)
        with self.assertRaises(FireError):
            grad_t.numpy()

    # ------------------------------------------------------------------
    # Group 1A: Scans, Transforms, Diagonal Views, Trace, Einsum
    # ------------------------------------------------------------------

    def test_group1_scans_transforms_views_and_einsum_parity(self) -> None:
        # cumsum forward + backward
        x_t = det_sin([3, 4], 401, 1.3).requires_grad_(True)
        x_f = fire.from_torch(x_t.detach(), requires_grad=True)
        o_t, o_f = torch.cumsum(x_t, dim=1), fire.cumsum(x_f, dim=1)
        self._close(o_f, o_t, 1e-5)
        w = det_sin(o_t.shape, 77)
        (o_t * w).sum().backward()
        w_loss(o_f, w).backward()
        self._close(x_f.grad, x_t.grad, 1e-5)

        # cumprod with 0, 1, and 2 zeros along dim (zero-safe backward, no NaN/Inf!)
        cp_cases = [
            torch.tensor([[1.2, -0.5, 0.8, 1.5], [0.7, 1.1, -0.4, 0.9]], dtype=torch.float32),
            torch.tensor([[1.5, 0.0, 2.0, -3.0], [2.0, -1.0, 0.0, 4.0]], dtype=torch.float32),
            torch.tensor([[1.2, 0.0, 2.5, 0.0, 3.0], [0.0, 1.5, 0.0, 2.0, -1.0]], dtype=torch.float32),
        ]
        for idx, base in enumerate(cp_cases):
            ct = base.clone().requires_grad_(True)
            cf = fire.from_torch(base, requires_grad=True)
            ot, of = torch.cumprod(ct, dim=1), fire.cumprod(cf, dim=1)
            self._close(of, ot, 1e-5)
            cw = det_sin(ot.shape, 77 + idx)
            (ot * cw).sum().backward()
            w_loss(of, cw).backward()
            self.assertFalse(bool(torch.isnan(cf.grad.to_torch()).any()))
            self.assertFalse(bool(torch.isinf(cf.grad.to_torch()).any()))
            self._close(cf.grad, ct.grad, 1e-4)

        # roll (multi-dim and dims=None) + backward
        for shifts, dims in [((1, -2), (0, 1)), (3, None)]:
            rt = det_sin([3, 4], 404, 1.0).requires_grad_(True)
            rf = fire.from_torch(rt.detach(), requires_grad=True)
            ot, of = torch.roll(rt, shifts=shifts, dims=dims), fire.roll(rf, shifts=shifts, dims=dims)
            self._close(of, ot, 1e-6)
            rw = det_sin(ot.shape, 77)
            (ot * rw).sum().backward()
            w_loss(of, rw).backward()
            self._close(rf.grad, rt.grad, 1e-6)

        # flip + backward + duplicate dim rejection
        ft_t = det_sin([2, 3, 4], 406, 1.0).requires_grad_(True)
        ft_f = fire.from_torch(ft_t.detach(), requires_grad=True)
        ot, of = torch.flip(ft_t, dims=[0, 2]), fire.flip(ft_f, dims=[0, 2])
        self._close(of, ot, 1e-6)
        fw = det_sin(ot.shape, 77)
        (ot * fw).sum().backward()
        w_loss(of, fw).backward()
        self._close(ft_f.grad, ft_t.grad, 1e-6)
        with self.assertRaises(FireError):
            fire.flip(ft_f.detach(), dims=[1, 1])

        # repeat & tile + backward
        rep_t = det_sin([2, 3], 407, 1.0).requires_grad_(True)
        rep_f = fire.from_torch(rep_t.detach(), requires_grad=True)
        ot, of = rep_t.repeat(2, 1, 3), fire.repeat(rep_f, 2, 1, 3)
        self._close(of, ot, 1e-6)
        rw = det_sin(ot.shape, 77)
        (ot * rw).sum().backward()
        w_loss(of, rw).backward()
        self._close(rep_f.grad, rep_t.grad, 1e-5)

        tile_t = det_sin([2, 3], 408, 1.0).requires_grad_(True)
        tile_f = fire.from_torch(tile_t.detach(), requires_grad=True)
        ot, of = torch.tile(tile_t, (2, 2)), fire.tile(tile_f, (2, 2))
        self._close(of, ot, 1e-6)
        tw = det_sin(ot.shape, 77)
        (ot * tw).sum().backward()
        w_loss(of, tw).backward()
        self._close(tile_f.grad, tile_t.grad, 1e-5)

        # unbind & movedim
        ub_t = det_sin([3, 4, 2], 409, 1.0)
        ub_f = fire.from_torch(ub_t)
        for sf, st in zip(fire.unbind(ub_f, dim=1), torch.unbind(ub_t, dim=1)):
            self._close(sf, st, 1e-6)

        md_t = det_sin([2, 3, 4, 5], 410, 1.0).requires_grad_(True)
        md_f = fire.from_torch(md_t.detach(), requires_grad=True)
        ot, of = torch.movedim(md_t, (0, 2), (3, 1)), fire.movedim(md_f, (0, 2), (3, 1))
        self._close(of, ot, 1e-6)
        self.assertEqual(of.strides, tuple(ot.stride()))
        mw = det_sin(ot.shape, 77)
        (ot * mw).sum().backward()
        w_loss(of, mw).backward()
        self._close(md_f.grad, md_t.grad, 1e-6)

        # diag (1D->2D & 2D->1D), zero-copy diagonal view, trace
        for shape, offset in [([4], 1), ([4, 5], -1)]:
            dt = det_sin(shape, 411, 1.0).requires_grad_(True)
            df = fire.from_torch(dt.detach(), requires_grad=True)
            ot, of = torch.diag(dt, diagonal=offset), fire.diag(df, diagonal=offset)
            self._close(of, ot, 1e-6)
            dw = det_sin(ot.shape, 77)
            (ot * dw).sum().backward()
            w_loss(of, dw).backward()
            self._close(df.grad, dt.grad, 1e-6)

        dg_t = det_sin([2, 4, 5], 413, 1.0).requires_grad_(True)
        dg_f = fire.from_torch(dg_t.detach(), requires_grad=True)
        ot, of = torch.diagonal(dg_t, offset=1, dim1=1, dim2=2), fire.diagonal(dg_f, offset=1, dim1=1, dim2=2)
        self.assertEqual(of.strides, tuple(ot.stride()))
        self.assertEqual(of.data_ptr(), dg_f.data_ptr() + 4)  # offset=1 along dim2 (stride=1 f32 = 4 bytes)
        self._close(of, ot, 1e-6)
        dw = det_sin(ot.shape, 77)
        (ot * dw).sum().backward()
        w_loss(of, dw).backward()
        self._close(dg_f.grad, dg_t.grad, 1e-6)

        tr_t = det_sin([4, 4], 414, 1.0).requires_grad_(True)
        tr_f = fire.from_torch(tr_t.detach(), requires_grad=True)
        ot, of = torch.trace(tr_t), fire.trace(tr_f)
        self._close(of, ot, 1e-5)
        ot.backward()
        of.backward()
        self._close(tr_f.grad, tr_t.grad, 1e-6)

        # General einsum (attention, ellipsis trace, 3-operand chain, outer, implicit) + backward
        einsum_cases = [
            ("bhid,bhjd->bhij", [[2, 3, 4, 5], [2, 3, 6, 5]]),
            ("...ii->...", [[2, 3, 4, 4]]),
            ("ij,jk,kl->il", [[3, 4], [4, 5], [5, 2]]),
            ("i,j->ij", [[4], [5]]),
            ("ij,jk", [[3, 4], [4, 5]]),
        ]
        for eq, shapes in einsum_cases:
            t_ops = [det_sin(sh, 415 + i, 0.7).requires_grad_(True) for i, sh in enumerate(shapes)]
            f_ops = [fire.from_torch(t.detach(), requires_grad=True) for t in t_ops]
            ot = torch.einsum(eq, *t_ops)
            of = fire.einsum(eq, *f_ops)
            self._close(of, ot, 1e-4)
            ew = det_sin(ot.shape, 77)
            (ot * ew).sum().backward()
            w_loss(of, ew).backward()
            for f_op, t_op in zip(f_ops, t_ops):
                self._close(f_op.grad, t_op.grad, 1e-4)

    # ------------------------------------------------------------------
    # Group 1B: Extended Math (14 Unary, atan2, fmod/remainder, lerp, nan_to_num) & Set Ops
    # ------------------------------------------------------------------

    def test_group1_extended_math_and_set_ops_parity(self) -> None:
        unary_specs = [
            ("asin", torch.asin, fire.asin, 0.8),
            ("acos", torch.acos, fire.acos, 0.8),
            ("atan", torch.atan, fire.atan, 1.5),
            ("sinh", torch.sinh, fire.sinh, 1.2),
            ("cosh", torch.cosh, fire.cosh, 1.2),
            ("erf", torch.erf, fire.erf, 1.5),
            ("erfc", torch.erfc, fire.erfc, 1.5),
            ("expm1", torch.expm1, fire.expm1, 1.2),
            ("log1p", torch.log1p, fire.log1p, 0.7),
            ("floor", torch.floor, fire.floor, 2.5),
            ("ceil", torch.ceil, fire.ceil, 2.5),
            ("round", torch.round, fire.round, 2.5),
            ("trunc", torch.trunc, fire.trunc, 2.5),
            ("sign", torch.sign, fire.sign, 2.5),
        ]
        zero_grad_ops = {"floor", "ceil", "round", "trunc", "sign"}
        for idx, (name, t_fn, f_fn, scale) in enumerate(unary_specs):
            xt = det_sin([2, 4], 420 + idx, scale).requires_grad_(True)
            xf = fire.from_torch(xt.detach(), requires_grad=True)
            ot, of = t_fn(xt), f_fn(xf)
            self._close(of, ot, 1e-4)
            w = det_sin(ot.shape, 77)
            (ot * w).sum().backward()
            w_loss(of, w).backward()
            if name in zero_grad_ops:
                torch.testing.assert_close(xf.grad.to_torch(), torch.zeros_like(xt))
            else:
                self._close(xf.grad, xt.grad, 1e-4)

        # atan2 + backward
        yt = det_sin([3, 3], 435, 1.4).requires_grad_(True)
        xt = det_sin([3, 3], 436, 1.4).requires_grad_(True)
        yf, xf = fire.from_torch(yt.detach(), requires_grad=True), fire.from_torch(xt.detach(), requires_grad=True)
        ot, of = torch.atan2(yt, xt), fire.atan2(yf, xf)
        self._close(of, ot, 1e-4)
        w = det_sin(ot.shape, 77)
        (ot * w).sum().backward()
        w_loss(of, w).backward()
        self._close(yf.grad, yt.grad, 1e-4)
        self._close(xf.grad, xt.grad, 1e-4)

        # fmod & remainder (signed pairs) + backward
        a_base = torch.tensor([[-5.5, -3.2, 2.7], [4.1, -0.9, 6.3]], dtype=torch.float32)
        b_base = torch.tensor([[2.0, -1.5, -1.2], [-2.5, 0.4, 2.0]], dtype=torch.float32)
        for t_fn, f_fn in [(torch.fmod, fire.fmod), (torch.remainder, fire.remainder)]:
            at, bt = a_base.clone().requires_grad_(True), b_base.clone()
            af, bf = fire.from_torch(a_base, requires_grad=True), fire.from_torch(b_base)
            ot, of = t_fn(at, bt), f_fn(af, bf)
            self._close(of, ot, 1e-5)
            w = det_sin(ot.shape, 77)
            (ot * w).sum().backward()
            w_loss(of, w).backward()
            self._close(af.grad, at.grad, 1e-5)

        # lerp (scalar & tensor weight + in-place lerp_) + backward
        st_t, en_t = det_sin([2, 4], 439, 1.2).requires_grad_(True), det_sin([2, 4], 440, 1.2).requires_grad_(True)
        st_f, en_f = fire.from_torch(st_t.detach(), requires_grad=True), fire.from_torch(en_t.detach(), requires_grad=True)
        ot, of = torch.lerp(st_t, en_t, 0.35), fire.lerp(st_f, en_f, 0.35)
        self._close(of, ot, 1e-5)
        w = det_sin(ot.shape, 77)
        (ot * w).sum().backward()
        w_loss(of, w).backward()
        self._close(st_f.grad, st_t.grad, 1e-5)
        self._close(en_f.grad, en_t.grad, 1e-5)

        st_t2 = det_sin([2, 4], 441, 1.2).requires_grad_(True)
        en_t2 = det_sin([2, 4], 442, 1.2).requires_grad_(True)
        wt_t2 = det_sin([1, 4], 443, 0.4).abs().requires_grad_(True)
        st_f2 = fire.from_torch(st_t2.detach(), requires_grad=True)
        en_f2 = fire.from_torch(en_t2.detach(), requires_grad=True)
        wt_f2 = fire.from_torch(wt_t2.detach(), requires_grad=True)
        ot2, of2 = torch.lerp(st_t2, en_t2, wt_t2), fire.lerp(st_f2, en_f2, wt_f2)
        self._close(of2, ot2, 1e-5)
        (ot2 * w).sum().backward()
        w_loss(of2, w).backward()
        self._close(st_f2.grad, st_t2.grad, 1e-5)
        self._close(en_f2.grad, en_t2.grad, 1e-5)
        self._close(wt_f2.grad, wt_t2.grad, 1e-5)

        ip_f = fire.from_torch(st_t2.detach())
        ip_f.lerp_(fire.from_torch(en_t2.detach()), 0.25)
        self._close(ip_f, torch.lerp(st_t2.detach(), en_t2.detach(), 0.25), 1e-5)

        # nan_to_num
        sp_t = torch.tensor([float("nan"), float("inf"), float("-inf"), -1.25, 0.0, 3.5], dtype=torch.float32)
        sp_f = fire.from_torch(sp_t)
        self._close(fire.nan_to_num(sp_f, nan=-1.0, posinf=99.0, neginf=-99.0),
                    torch.nan_to_num(sp_t, nan=-1.0, posinf=99.0, neginf=-99.0), 1e-6)
        self._close(fire.nan_to_num(sp_f), torch.nan_to_num(sp_t), 1e-6)

        # one_hot, nonzero, unique, bincount
        idx_t = torch.tensor([[0, 2, 1], [3, 0, 2]], dtype=torch.long)
        idx_f = fire.tensor([[0, 2, 1], [3, 0, 2]], dtype="i32")
        self._close(fire.one_hot(idx_f, num_classes=5), F.one_hot(idx_t, num_classes=5).to(torch.int64), 0.0)
        self._close(fire.one_hot(idx_f, num_classes=-1), F.one_hot(idx_t, num_classes=-1).to(torch.int64), 0.0)
        with self.assertRaises(FireError):
            fire.one_hot(fire.tensor([-1, 0], dtype="i32"), num_classes=3)

        nz_t = torch.tensor([[0.0, 1.5, 0.0], [2.0, 0.0, -3.0]], dtype=torch.float32)
        nz_f = fire.from_torch(nz_t)
        self.assertEqual(fire.nonzero(nz_f).tolist(), torch.nonzero(nz_t).tolist())
        t_tup = torch.nonzero(nz_t, as_tuple=True)
        f_tup = fire.nonzero(nz_f, as_tuple=True)
        self.assertEqual(len(f_tup), len(t_tup))
        for ft_i, tt_i in zip(f_tup, t_tup):
            self.assertEqual(ft_i.tolist(), tt_i.tolist())

        u_t = torch.tensor([3, 1, 2, 1, 3, 3, 0], dtype=torch.int32)
        u_f = fire.from_torch(u_t)
        fv, finv, fcnt = fire.unique(u_f, sorted=True, return_inverse=True, return_counts=True)
        tv, tinv, tcnt = torch.unique(u_t, sorted=True, return_inverse=True, return_counts=True)
        self.assertEqual(fv.tolist(), tv.tolist())
        self.assertEqual(finv.tolist(), tinv.tolist())
        self.assertEqual(fcnt.tolist(), tcnt.tolist())

        bc_t = torch.tensor([0, 2, 2, 1, 0, 2], dtype=torch.int32)
        bc_w = torch.tensor([0.5, 1.0, 2.5, -1.0, 3.0, 0.25], dtype=torch.float32)
        self.assertEqual(fire.bincount(fire.from_torch(bc_t), minlength=5).tolist(),
                         torch.bincount(bc_t, minlength=5).tolist())
        self._close(
            fire.bincount(fire.from_torch(bc_t), weights=fire.from_torch(bc_w), minlength=5),
            torch.bincount(bc_t, weights=bc_w, minlength=5).float(),
            1e-5,
        )
        with self.assertRaises(FireError):
            fire.bincount(fire.tensor([0, -2, 1], dtype="i32"))

    # ------------------------------------------------------------------
    # Group 1C: Scatter, take_along_dim, index_add/copy/fill, Multi-Tensor Indexing
    # ------------------------------------------------------------------

    def test_group1_scatter_and_advanced_indexing_parity(self) -> None:
        # scatter (tensor & scalar) + scatter_add + backward
        x_t = det_sin([3, 5], 444, 0.8).requires_grad_(True)
        src_t = det_sin([3, 2], 445, 1.1).requires_grad_(True)
        idx_t = torch.tensor([[4, 1], [0, 3], [2, 0]], dtype=torch.long)
        x_f, src_f = fire.from_torch(x_t.detach(), requires_grad=True), fire.from_torch(src_t.detach(), requires_grad=True)
        idx_f = fire.from_torch(idx_t.to(torch.int32))
        ot, of = x_t.scatter(1, idx_t, src_t), fire.scatter(x_f, 1, idx_f, src_f)
        self._close(of, ot, 1e-5)
        w = det_sin(ot.shape, 77)
        (ot * w).sum().backward()
        w_loss(of, w).backward()
        self._close(x_f.grad, x_t.grad, 1e-5)
        self._close(src_f.grad, src_t.grad, 1e-5)

        # scatter scalar
        xs_t = det_sin([3, 4], 446, 0.8).requires_grad_(True)
        xs_f = fire.from_torch(xs_t.detach(), requires_grad=True)
        sidx_t = torch.tensor([[1, 3], [0, 2], [2, 1]], dtype=torch.long)
        sidx_f = fire.from_torch(sidx_t.to(torch.int32))
        ot, of = xs_t.scatter(1, sidx_t, -2.5), fire.scatter(xs_f, 1, sidx_f, -2.5)
        self._close(of, ot, 1e-5)
        w2 = det_sin(ot.shape, 77)
        (ot * w2).sum().backward()
        w_loss(of, w2).backward()
        self._close(xs_f.grad, xs_t.grad, 1e-5)

        # scatter_add with colliding indices
        sa_x_t = det_sin([3, 4], 447, 0.6).requires_grad_(True)
        sa_s_t = det_sin([3, 3], 448, 0.9).requires_grad_(True)
        sa_i_t = torch.tensor([[0, 2, 0], [1, 1, 3], [3, 0, 3]], dtype=torch.long)
        sa_x_f = fire.from_torch(sa_x_t.detach(), requires_grad=True)
        sa_s_f = fire.from_torch(sa_s_t.detach(), requires_grad=True)
        sa_i_f = fire.from_torch(sa_i_t.to(torch.int32))
        ot, of = sa_x_t.scatter_add(1, sa_i_t, sa_s_t), fire.scatter_add(sa_x_f, 1, sa_i_f, sa_s_f)
        self._close(of, ot, 1e-5)
        (ot * w2).sum().backward()
        w_loss(of, w2).backward()
        self._close(sa_x_f.grad, sa_x_t.grad, 1e-5)
        self._close(sa_s_f.grad, sa_s_t.grad, 1e-5)

        # take_along_dim + backward
        ta_t = det_sin([3, 5], 449, 1.0).requires_grad_(True)
        ta_i_t = torch.tensor([[4, 0, 2], [1, 3, 1], [0, 4, 3]], dtype=torch.long)
        ta_f = fire.from_torch(ta_t.detach(), requires_grad=True)
        ta_i_f = fire.from_torch(ta_i_t.to(torch.int32))
        ot, of = torch.take_along_dim(ta_t, ta_i_t, dim=1), fire.take_along_dim(ta_f, ta_i_f, dim=1)
        self._close(of, ot, 1e-5)
        w3 = det_sin(ot.shape, 77)
        (ot * w3).sum().backward()
        w_loss(of, w3).backward()
        self._close(ta_f.grad, ta_t.grad, 1e-5)

        # index_add (with alpha), index_copy, index_fill + backward
        ia_x_t = det_sin([4, 3], 450, 0.7).requires_grad_(True)
        ia_s_t = det_sin([3, 3], 451, 0.8).requires_grad_(True)
        ia_i_t = torch.tensor([2, 0, 2], dtype=torch.long)
        ia_x_f = fire.from_torch(ia_x_t.detach(), requires_grad=True)
        ia_s_f = fire.from_torch(ia_s_t.detach(), requires_grad=True)
        ia_i_f = fire.from_torch(ia_i_t.to(torch.int32))
        ot, of = ia_x_t.index_add(0, ia_i_t, ia_s_t, alpha=0.5), fire.index_add(ia_x_f, 0, ia_i_f, ia_s_f, alpha=0.5)
        self._close(of, ot, 1e-5)
        w4 = det_sin(ot.shape, 77)
        (ot * w4).sum().backward()
        w_loss(of, w4).backward()
        self._close(ia_x_f.grad, ia_x_t.grad, 1e-5)
        self._close(ia_s_f.grad, ia_s_t.grad, 1e-5)

        ic_x_t = det_sin([4, 3], 452, 0.7).requires_grad_(True)
        ic_s_t = det_sin([2, 3], 453, 0.9).requires_grad_(True)
        ic_i_t = torch.tensor([3, 1], dtype=torch.long)
        ic_x_f = fire.from_torch(ic_x_t.detach(), requires_grad=True)
        ic_s_f = fire.from_torch(ic_s_t.detach(), requires_grad=True)
        ic_i_f = fire.from_torch(ic_i_t.to(torch.int32))
        ot, of = ic_x_t.index_copy(0, ic_i_t, ic_s_t), fire.index_copy(ic_x_f, 0, ic_i_f, ic_s_f)
        self._close(of, ot, 1e-5)
        (ot * w4).sum().backward()
        w_loss(of, w4).backward()
        self._close(ic_x_f.grad, ic_x_t.grad, 1e-5)
        self._close(ic_s_f.grad, ic_s_t.grad, 1e-5)

        if_x_t = det_sin([4, 3], 454, 0.7).requires_grad_(True)
        if_x_f = fire.from_torch(if_x_t.detach(), requires_grad=True)
        ot, of = if_x_t.index_fill(0, ic_i_t, -9.25), fire.index_fill(if_x_f, 0, ic_i_f, -9.25)
        self._close(of, ot, 1e-5)
        (ot * w4).sum().backward()
        w_loss(of, w4).backward()
        self._close(if_x_f.grad, if_x_t.grad, 1e-5)

        # Multi-tensor fancy indexing t[row_idx, col_idx] + t[row_idx, col_idx] = v + index_put(accumulate=True)
        mt_t = det_sin([4, 5, 2], 455, 1.0).requires_grad_(True)
        mt_f = fire.from_torch(mt_t.detach(), requires_grad=True)
        row_t = torch.tensor([[0, 2], [3, -1]], dtype=torch.long)
        col_t = torch.tensor([[1, -2], [0, 4]], dtype=torch.long)
        row_f = fire.from_torch(row_t.to(torch.int32))
        col_f = fire.from_torch(col_t.to(torch.int32))
        ot, of = mt_t[row_t, col_t], mt_f[row_f, col_f]
        self._close(of, ot, 1e-5)
        w5 = det_sin(ot.shape, 77)
        (ot * w5).sum().backward()
        w_loss(of, w5).backward()
        self._close(mt_f.grad, mt_t.grad, 1e-5)

        # In-place multi-tensor assignment t[row_idx, col_idx] = v
        assign_t = det_sin([4, 5], 456, 1.0)
        assign_f = fire.from_torch(assign_t)
        vals_t = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32)
        r1_t, c1_t = torch.tensor([0, 2, -1], dtype=torch.long), torch.tensor([1, 4, 0], dtype=torch.long)
        assign_t[r1_t, c1_t] = vals_t
        assign_f[fire.from_torch(r1_t.to(torch.int32)), fire.from_torch(c1_t.to(torch.int32))] = fire.from_torch(vals_t)
        self._close(assign_f, assign_t, 1e-6)

        # Functional index_put(accumulate=True) + backward
        ip_x_t = det_sin([4, 4], 457, 0.5).requires_grad_(True)
        ip_v_t = torch.tensor([1.5, -2.0, 3.25], dtype=torch.float32, requires_grad=True)
        ip_r_t = torch.tensor([1, 1, 3], dtype=torch.long)
        ip_c_t = torch.tensor([2, 2, 0], dtype=torch.long)
        ip_x_f = fire.from_torch(ip_x_t.detach(), requires_grad=True)
        ip_v_f = fire.from_torch(ip_v_t.detach(), requires_grad=True)
        ot = ip_x_t.index_put((ip_r_t, ip_c_t), ip_v_t, accumulate=True)
        of = fire.index_put(ip_x_f, (fire.from_torch(ip_r_t.to(torch.int32)), fire.from_torch(ip_c_t.to(torch.int32))), ip_v_f, accumulate=True)
        self._close(of, ot, 1e-5)
        w6 = det_sin(ot.shape, 77)
        (ot * w6).sum().backward()
        w_loss(of, w6).backward()
        self._close(ip_x_f.grad, ip_x_t.grad, 1e-5)
        self._close(ip_v_f.grad, ip_v_t.grad, 1e-5)

    # ------------------------------------------------------------------
    # Group 2: Higher-Order Autograd, Tensor Hooks, Custom Function, Module Hooks
    # ------------------------------------------------------------------

    def test_group2_higher_order_autograd_hooks_and_custom_function(self) -> None:
        # 1. Higher-order grad(create_graph=True): cubic, sin^2, and quadratic matmul
        x_t = det_sin([4], 450, 1.1).requires_grad_(True)
        x_f = fire.from_torch(x_t.detach(), requires_grad=True)
        wg = det_sin([4], 77)
        wg_f = fire.from_torch(wg)

        # y = sum(x^3)
        y_t = (x_t * x_t * x_t).sum()
        y_f = (x_f * x_f * x_f).sum()
        (g1_t,) = torch.autograd.grad(y_t, x_t, create_graph=True)
        (g1_f,) = fire.autograd.grad(y_f, x_f, create_graph=True)
        self.assertTrue(g1_f.requires_grad)
        self._close(g1_f, g1_t, 1e-5)
        (g2_t,) = torch.autograd.grad((g1_t * wg).sum(), x_t)
        (g2_f,) = fire.autograd.grad((g1_f * wg_f).sum(), x_f)
        self._close(g2_f, g2_t, 1e-4)

        # y = sum(sin(x)^2)
        s_t = det_sin([4], 451, 1.0).requires_grad_(True)
        s_f = fire.from_torch(s_t.detach(), requires_grad=True)
        (sg1_t,) = torch.autograd.grad(torch.sin(s_t).square().sum(), s_t, create_graph=True)
        (sg1_f,) = fire.autograd.grad(fire.sin(s_f).square().sum(), s_f, create_graph=True)
        self._close(sg1_f, sg1_t, 1e-5)
        (sg2_t,) = torch.autograd.grad((sg1_t * wg).sum(), s_t)
        (sg2_f,) = fire.autograd.grad((sg1_f * wg_f).sum(), s_f)
        self._close(sg2_f, sg2_t, 1e-4)

        # y = sum((x @ w)^2)
        qx_t = det_sin([2, 3], 452, 0.8).requires_grad_(True)
        qw_t = det_sin([3, 4], 453, 0.7)
        qx_f = fire.from_torch(qx_t.detach(), requires_grad=True)
        qw_f = fire.from_torch(qw_t)
        qwg = det_sin([2, 3], 77)
        (qg1_t,) = torch.autograd.grad((qx_t @ qw_t).square().sum(), qx_t, create_graph=True)
        (qg1_f,) = fire.autograd.grad((qx_f @ qw_f).square().sum(), qx_f, create_graph=True)
        self._close(qg1_f, qg1_t, 1e-4)
        (qg2_t,) = torch.autograd.grad((qg1_t * qwg).sum(), qx_t)
        (qg2_f,) = fire.autograd.grad((qg1_f * fire.from_torch(qwg)).sum(), qx_f)
        self._close(qg2_f, qg2_t, 1e-4)

        # 2. Tensor.register_hook + RemovableHandle.remove()
        hx_t = det_sin([2, 3], 454, 1.0).requires_grad_(True)
        hx_f = fire.from_torch(hx_t.detach(), requires_grad=True)
        seen_calls: list[int] = []
        hx_t.register_hook(lambda g: g * 0.25)
        h_keep = hx_f.register_hook(lambda g: (seen_calls.append(1), g * 0.25)[1])
        h_drop = hx_f.register_hook(lambda g: g + 100.0)
        h_drop.remove()
        h_drop.remove()  # idempotent
        (hx_t * hx_t * 1.5).sum().backward()
        (hx_f * hx_f * 1.5).sum().backward()
        self.assertEqual(len(seen_calls), 1)
        self._close(hx_f.grad, hx_t.grad, 1e-5)
        h_keep.remove()

        # 3. Custom fire.autograd.Function (save_for_backward + .apply)
        class ScaleSquareAddTorch(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, scale: float, bias: float):
                ctx.save_for_backward(x)
                ctx.scale = scale
                return x * x * scale + bias

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * (2.0 * ctx.scale * x), None, None

        class ScaleSquareAddFire(fire.autograd.Function):
            @staticmethod
            def forward(ctx, x, scale: float, bias: float):
                ctx.save_for_backward(x)
                ctx.scale = scale
                return x * x * scale + bias

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * (2.0 * ctx.scale * x), None, None

        cx_t = det_sin([2, 4], 455, 1.1).requires_grad_(True)
        cx_f = fire.from_torch(cx_t.detach(), requires_grad=True)
        ot = ScaleSquareAddTorch.apply(cx_t, 1.75, -0.3)
        of = ScaleSquareAddFire.apply(cx_f, 1.75, -0.3)
        self._close(of, ot, 1e-5)
        cw = det_sin(ot.shape, 77)
        (ot * cw).sum().backward()
        w_loss(of, cw).backward()
        self._close(cx_f.grad, cx_t.grad, 1e-5)

        # 4. Module hooks (forward_pre_hook, forward_hook, full_backward_hook)
        mx_t = det_sin([3, 4], 456, 0.9).requires_grad_(True)
        mw_t = det_sin([5, 4], 457, 0.6).requires_grad_(True)
        mb_t = det_sin([5], 458, 0.2).requires_grad_(True)
        lin_t = torch.nn.Linear(4, 5)
        with torch.no_grad():
            lin_t.weight.copy_(mw_t)
            lin_t.bias.copy_(mb_t)
        lin_t.register_forward_pre_hook(lambda _m, inp: (inp[0] * 1.5,))
        lin_t.register_forward_hook(lambda _m, _inp, out: out + 0.4)
        lin_t.register_full_backward_hook(lambda _m, gi, _go: (gi[0] * 0.5,))

        mx_f = fire.from_torch(mx_t.detach(), requires_grad=True)
        lin_f = fire.nn.Linear.from_tensors(
            fire.from_torch(mw_t.detach(), requires_grad=True),
            fire.from_torch(mb_t.detach(), requires_grad=True),
        )
        hp1 = lin_f.register_forward_pre_hook(lambda _m, inp: (inp[0] * 1.5,))
        hp2 = lin_f.register_forward_hook(lambda _m, _inp, out: out + 0.4)
        hp3 = lin_f.register_full_backward_hook(lambda _m, gi, _go: (gi[0] * 0.5,))

        ot, of = lin_t(mx_t), lin_f(mx_f)
        self._close(of, ot, 1e-5)
        mw = det_sin(ot.shape, 77)
        (ot * mw).sum().backward()
        w_loss(of, mw).backward()
        self._close(mx_f.grad, mx_t.grad, 1e-4)
        self._close(lin_f.weight.grad, lin_t.weight.grad, 1e-4)
        self._close(lin_f.bias.grad, lin_t.bias.grad, 1e-4)
        hp1.remove()
        hp2.remove()
        hp3.remove()

    # ------------------------------------------------------------------
    # Group 3: FP8 Bit-Exact, _scaled_mm, Float8Linear, finfo/iinfo, empty_like
    # ------------------------------------------------------------------

    def test_group3_fp8_scaled_mm_float8_linear_finfo_and_empty_like(self) -> None:
        # 1. Bit-exact FP8 roundtrip (all 256 raw bit patterns + special edge values)
        all_bytes = bytes(range(256))
        for f_dt, t_dt in [(fire.float8_e4m3fn, torch.float8_e4m3fn), (fire.float8_e5m2, torch.float8_e5m2)]:
            t_all = torch.frombuffer(bytearray(all_bytes), dtype=t_dt)
            f_all = fire.from_bytes(all_bytes, [256], dtype=f_dt)
            t_dec = t_all.float()
            f_dec = f_all.to(dtype="f32").to_torch()
            torch.testing.assert_close(f_dec, t_dec, equal_nan=True, rtol=0, atol=0)

            probe_vals = [
                0.0, -0.0, 1e-7, 0.001953125, 0.125, 1.0, 1.5, 448.0, 500.0,
                -448.0, -500.0, 57344.0, 65504.0, float("inf"), float("-inf"), float("nan"),
            ]
            t_enc = torch.tensor(probe_vals, dtype=torch.float32).to(t_dt)
            f_enc = fire.tensor(probe_vals, dtype="f32").to(dtype=f_dt)
            self.assertEqual(f_enc.to_torch().view(torch.uint8).tolist(), t_enc.view(torch.uint8).tolist())

        # 2. fire._scaled_mm parity against exact FP8 dequantized GEMM
        a_f32 = det_sin([4, 6], 460, 1.5)
        b_f32 = det_sin([6, 5], 461, 1.5)
        bias_f32 = det_sin([5], 462, 0.3)
        a_fp8_t = a_f32.to(torch.float8_e4m3fn)
        b_fp8_t = b_f32.to(torch.float8_e4m3fn)
        a_fp8_f = fire.from_torch(a_fp8_t)
        b_fp8_f = fire.from_torch(b_fp8_t).t().contiguous().t()  # column-major B
        out_f = fire._scaled_mm(a_fp8_f, b_fp8_f, scale_a=0.5, scale_b=0.25, bias=fire.from_torch(bias_f32), out_dtype="f32")
        ref_t = torch.matmul(a_fp8_t.float(), b_fp8_t.float()) * (0.5 * 0.25) + bias_f32
        self._close(out_f, ref_t, 1e-4)

        # 3. Float8Linear forward/backward parity + convert_to_float8_training
        x_t = det_sin([4, 6], 464, 0.9).requires_grad_(True)
        w_t = det_sin([5, 6], 465, 0.7).requires_grad_(True)
        b_t = det_sin([5], 466, 0.2).requires_grad_(True)
        ref_out = _RefFloat8Matmul.apply(x_t, w_t) + b_t
        w_loss_t = det_sin(ref_out.shape, 77)
        (ref_out * w_loss_t).sum().backward()

        x_f = fire.from_torch(x_t.detach(), requires_grad=True)
        w_f = fire.from_torch(w_t.detach(), requires_grad=True)
        b_f = fire.from_torch(b_t.detach(), requires_grad=True)
        fp8_lin = fire.nn.Float8Linear.from_tensors(w_f, b_f)
        f_out = fp8_lin(x_f)
        w_loss(f_out, w_loss_t).backward()
        self._close(f_out, ref_out, 1e-3)
        self._close(x_f.grad, x_t.grad, 1e-3)
        self._close(w_f.grad, w_t.grad, 1e-3)
        self._close(b_f.grad, b_t.grad, 1e-3)

        # convert_to_float8_training preserves parameter storage & respects module_filter_fn
        class TwoLayerNet(fire.nn.Module):
            def __init__(self) -> None:
                self.fc1 = fire.nn.Linear(16, 16, bias=True, seed=1)
                self.head = fire.nn.Linear(16, 10, bias=False, seed=2)

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return self.head(self.fc1(x))

        net = TwoLayerNet()
        orig_w_ptr = net.fc1.weight.data_ptr()
        cfg = fire.nn.Float8LinearConfig.from_recipe_name("tensorwise")
        fire.nn.convert_to_float8_training(
            net, config=cfg, module_filter_fn=lambda m, name: name != "head"
        )
        self.assertIsInstance(net.fc1, fire.nn.Float8Linear)
        self.assertIsInstance(net.head, fire.nn.Linear)
        self.assertEqual(net.fc1.weight.data_ptr(), orig_w_ptr)

        # Safetensors FP8 roundtrip via Python SDK
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = Path(tmpdir) / "fp8_weights.safetensors"
            fire.safetensors.save_file({"w_e4m3": a_fp8_f, "w_e5m2": fire.from_torch(b_f32.to(torch.float8_e5m2))}, st_path)
            loaded = fire.safetensors.load_file(st_path)
            self.assertEqual(loaded["w_e4m3"].dtype, "f8e4m3fn")
            self.assertEqual(loaded["w_e5m2"].dtype, "f8e5m2")
            self.assertEqual(loaded["w_e4m3"].to_torch().view(torch.uint8).tolist(), a_fp8_t.view(torch.uint8).tolist())

        # 4. finfo / iinfo parity & bool rejection
        for f_dt, t_dt in [
            ("f32", torch.float32), ("f64", torch.float64), ("f16", torch.float16),
            ("bf16", torch.bfloat16), ("f8e4m3fn", torch.float8_e4m3fn), ("f8e5m2", torch.float8_e5m2),
        ]:
            fi, ti = fire.finfo(f_dt), torch.finfo(t_dt)
            self.assertEqual(fi.bits, ti.bits)
            self.assertAlmostEqual(fi.eps, ti.eps, delta=abs(ti.eps) * 1e-6 + 1e-12)
            self.assertAlmostEqual(fi.max, ti.max, delta=abs(ti.max) * 1e-6 + 1e-12)
            self.assertAlmostEqual(fi.min, ti.min, delta=abs(ti.min) * 1e-6 + 1e-12)
            self.assertAlmostEqual(fi.tiny, ti.tiny, delta=abs(ti.tiny) * 1e-6 + 1e-40)
            self.assertAlmostEqual(fi.smallest_normal, ti.smallest_normal, delta=abs(ti.smallest_normal) * 1e-6 + 1e-40)
            self.assertAlmostEqual(fi.resolution, ti.resolution, delta=abs(ti.resolution) * 1e-6 + 1e-12)

        for f_dt, t_dt in [("i32", torch.int32), ("i64", torch.int64), ("i8", torch.int8), ("u8", torch.uint8)]:
            ii, ti = fire.iinfo(f_dt), torch.iinfo(t_dt)
            self.assertEqual((ii.bits, ii.min, ii.max), (ti.bits, ti.min, ti.max))

        with self.assertRaises(FireError):
            fire.finfo("bool")
        with self.assertRaises(FireError):
            fire.iinfo("bool")

        # 5. empty_like
        src_el = fire.zeros([2, 3, 4], dtype="f32")
        el_same = fire.empty_like(src_el)
        self.assertEqual((el_same.shape, el_same.strides, el_same.dtype, el_same.numel), ((2, 3, 4), (12, 4, 1), "f32", 24))
        el_fp8 = fire.empty_like(src_el, dtype="f8e4m3fn")
        self.assertEqual((el_fp8.shape, el_fp8.dtype, el_fp8.numel), ((2, 3, 4), "f8e4m3fn", 24))

    # ------------------------------------------------------------------
    # Group 5 & 6: Distributed (inproc & tcp, DDP, DistributedMuonAdamW) & Foreach
    # ------------------------------------------------------------------

    def test_group6_foreach_ops_vs_pytorch_and_atomic_validation(self) -> None:
        a_t = [det_sin([2, 3], 470, 1.0), det_sin([4], 471, 1.0)]
        b_t = [det_sin([2, 3], 472, 0.8), det_sin([4], 473, 0.8)]
        w_t = [det_sin([2, 3], 474, 0.4).abs(), det_sin([4], 475, 0.4).abs()]
        a_f = [fire.from_torch(t) for t in a_t]
        b_f = [fire.from_torch(t) for t in b_t]
        w_f = [fire.from_torch(t) for t in w_t]

        # Out-of-place binary & scalar foreach ops
        for f_out, t_out in zip(fire._foreach_add(a_f, 1.25), torch._foreach_add(a_t, 1.25)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_mul(a_f, -0.75), torch._foreach_mul(a_t, -0.75)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_add(a_f, b_f, alpha=0.5), torch._foreach_add(a_t, b_t, alpha=0.5)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_sub(a_f, b_f, alpha=0.5), torch._foreach_sub(a_t, b_t, alpha=0.5)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_mul(a_f, b_f), torch._foreach_mul(a_t, b_t)):
            self._close(f_out, t_out, 1e-5)
        b_safe_t = [t.abs() + 0.5 for t in b_t]
        b_safe_f = [fire.from_torch(t) for t in b_safe_t]
        for f_out, t_out in zip(fire._foreach_div(a_f, b_safe_f), torch._foreach_div(a_t, b_safe_t)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_lerp(a_f, b_f, 0.3), torch._foreach_lerp(a_t, b_t, 0.3)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_lerp(a_f, b_f, w_f), torch._foreach_lerp(a_t, b_t, w_t)):
            self._close(f_out, t_out, 1e-5)

        # Unary & norm foreach ops
        pos_t = [t.abs() + 0.25 for t in a_t]
        pos_f = [fire.from_torch(t) for t in pos_t]
        for f_out, t_out in zip(fire._foreach_neg(a_f), torch._foreach_neg(a_t)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_abs(a_f), torch._foreach_abs(a_t)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_sqrt(pos_f), torch._foreach_sqrt(pos_t)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_reciprocal(pos_f), torch._foreach_reciprocal(pos_t)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_clamp_min(a_f, -0.2), torch._foreach_clamp_min(a_t, -0.2)):
            self._close(f_out, t_out, 1e-5)
        for f_out, t_out in zip(fire._foreach_clamp_max(a_f, 0.2), torch._foreach_clamp_max(a_t, 0.2)):
            self._close(f_out, t_out, 1e-5)
        for ord_val in (2.0, 1.0, float("inf")):
            for f_out, t_out in zip(fire._foreach_norm(a_f, ord=ord_val), torch._foreach_norm(a_t, ord=ord_val)):
                self._close(f_out, t_out, 1e-4)

        # In-place copy_, add_, zero_ + atomic pre-validation (zero partial mutation on error)
        mut_f = [fire.from_torch(t) for t in a_t]
        mut_t = [t.clone() for t in a_t]
        fire._foreach_add_(mut_f, b_f, alpha=-0.25)
        torch._foreach_add_(mut_t, b_t, alpha=-0.25)
        for f_out, t_out in zip(mut_f, mut_t):
            self._close(f_out, t_out, 1e-5)

        snap0 = mut_f[0].tolist()
        bad_b = [b_f[0], fire.zeros([99], dtype="f32")]
        with self.assertRaises(FireError):
            fire._foreach_add_(mut_f, bad_b)
        self.assertEqual(mut_f[0].tolist(), snap0)  # first tensor untouched on second-element shape error!

        fire._foreach_copy_(mut_f, b_f)
        for f_out, t_out in zip(mut_f, b_t):
            self._close(f_out, t_out, 1e-6)
        fire._foreach_zero_(mut_f)
        for f_out in mut_f:
            torch.testing.assert_close(f_out.to_torch(), torch.zeros(f_out.shape))

    def test_group5_distributed_inproc_and_tcp_collectives(self) -> None:
        dist = fire.distributed
        self.assertTrue(dist.is_available())

        # 1. In-process 3-rank collectives (all_reduce SUM/AVG/MIN/MAX/PRODUCT, broadcast, all_gather, reduce_scatter, barrier)
        groups = dist.init_inproc_groups(3)
        rank_inputs = [det_sin([2, 3], 480 + r, 1.2) for r in range(3)]
        results: dict[int, dict[str, torch.Tensor]] = {}
        errors: list[BaseException] = []

        def worker_inproc(r: int) -> None:
            try:
                pg = groups[r]
                with dist.use_group(pg):
                    self.assertEqual(dist.get_rank(), r)
                    self.assertEqual(dist.get_world_size(), 3)
                    t_sum = fire.from_torch(rank_inputs[r])
                    work = dist.all_reduce(t_sum, op=dist.ReduceOp.SUM, async_op=True)
                    assert work is not None and work.wait()

                    t_avg = fire.from_torch(rank_inputs[r])
                    dist.all_reduce(t_avg, op=dist.ReduceOp.AVG)

                    t_bcast = fire.from_torch(rank_inputs[r])
                    dist.broadcast(t_bcast, src=1)

                    ag_out = fire.zeros([6, 3], dtype="f32")
                    dist.all_gather_into_tensor(ag_out, fire.from_torch(rank_inputs[r]))

                    rs_in = fire.from_torch(torch.cat(rank_inputs, dim=0))  # [6, 3]
                    rs_out = fire.zeros([2, 3], dtype="f32")
                    dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM)

                    dist.barrier()
                    results[r] = {
                        "sum": t_sum.to_torch(),
                        "avg": t_avg.to_torch(),
                        "bcast": t_bcast.to_torch(),
                        "ag": ag_out.to_torch(),
                        "rs": rs_out.to_torch(),
                    }
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker_inproc, args=(r,)) for r in range(3)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15.0)
        for pg in groups:
            dist.destroy_process_group(pg)
        if errors:
            raise errors[0]

        exp_sum = sum(rank_inputs)
        exp_avg = exp_sum / 3.0
        exp_ag = torch.cat(rank_inputs, dim=0)
        for r in range(3):
            torch.testing.assert_close(results[r]["sum"], exp_sum, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(results[r]["avg"], exp_avg, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(results[r]["bcast"], rank_inputs[1], rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(results[r]["ag"], exp_ag, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(results[r]["rs"], rank_inputs[r] * 3.0, rtol=1e-5, atol=1e-5)

        # 2. Real loopback TCP 2-rank collective via init_process_group("tcp")
        port = pick_free_tcp_port()
        tcp_in = [det_sin([4], 490 + r, 1.0) for r in range(2)]
        tcp_out: dict[int, torch.Tensor] = {}
        tcp_errs: list[BaseException] = []

        def worker_tcp(r: int) -> None:
            pg = None
            try:
                pg = dist.init_process_group(
                    "tcp", rank=r, world_size=2, master_addr="127.0.0.1", master_port=port
                )
                t = fire.from_torch(tcp_in[r])
                dist.all_reduce(t, op=dist.ReduceOp.AVG, group=pg)
                tcp_out[r] = t.to_torch()
            except BaseException as exc:
                tcp_errs.append(exc)
            finally:
                if pg is not None:
                    dist.destroy_process_group(pg)

        t_tcp = [threading.Thread(target=worker_tcp, args=(r,)) for r in range(2)]
        for th in t_tcp:
            th.start()
        for th in t_tcp:
            th.join(timeout=15.0)
        if tcp_errs:
            raise tcp_errs[0]
        exp_tcp = (tcp_in[0] + tcp_in[1]) / 2.0
        for r in range(2):
            torch.testing.assert_close(tcp_out[r], exp_tcp, rtol=1e-5, atol=1e-5)

    def test_group5_ddp_and_distributed_muon_adamw_parity(self) -> None:
        dist = fire.distributed

        # 1. DDP 2-rank step matches single-rank global batch PyTorch training
        w1_init = det_sin([6, 4], 492, 0.5)
        b1_init = det_sin([6], 493, 0.1)
        w2_init = det_sin([3, 6], 494, 0.5)
        x_ranks = [det_sin([2, 4], 495 + r, 0.8) for r in range(2)]
        t_ranks = [torch.tensor([0, 2], dtype=torch.long), torch.tensor([1, 0], dtype=torch.long)]

        # Single-rank PyTorch reference on concatenated global batch [4, 4]
        pw1 = w1_init.clone().requires_grad_(True)
        pb1 = b1_init.clone().requires_grad_(True)
        pw2 = w2_init.clone().requires_grad_(True)
        pt_opt = torch.optim.AdamW([pw1, pb1, pw2], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        logits_ref = F.silu(F.linear(torch.cat(x_ranks, dim=0), pw1, pb1)) @ pw2.t()
        F.cross_entropy(logits_ref, torch.cat(t_ranks, dim=0)).backward()
        pt_opt.step()

        class TwoLayerMlp(fire.nn.Module):
            def __init__(self, w1: fire.Tensor, b1: fire.Tensor, w2: fire.Tensor) -> None:
                self.fc1 = fire.nn.Linear.from_tensors(w1, b1)
                self.fc2 = fire.nn.Linear.from_tensors(w2, None)

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return self.fc2(fire.silu(self.fc1(x)))

        groups = dist.init_inproc_groups(2)
        ddp_weights: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        ddp_errs: list[BaseException] = []

        def worker_ddp(r: int) -> None:
            try:
                mlp = TwoLayerMlp(
                    fire.from_torch(w1_init, requires_grad=True),
                    fire.from_torch(b1_init, requires_grad=True),
                    fire.from_torch(w2_init, requires_grad=True),
                )
                ddp = dist.DistributedDataParallel(mlp, process_group=groups[r])
                opt = fire.optim.AdamW(ddp.parameters(), lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
                loss = fire.cross_entropy(ddp(fire.from_torch(x_ranks[r])), fire.from_torch(t_ranks[r].to(torch.int32)))
                loss.backward()
                opt.step()
                ddp_weights[r] = (
                    mlp.fc1.weight.to_torch(),
                    mlp.fc1.bias.to_torch(),
                    mlp.fc2.weight.to_torch(),
                )
            except BaseException as exc:
                ddp_errs.append(exc)

        ths = [threading.Thread(target=worker_ddp, args=(r,)) for r in range(2)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(timeout=15.0)
        for pg in groups:
            dist.destroy_process_group(pg)
        if ddp_errs:
            raise ddp_errs[0]

        for r in range(2):
            torch.testing.assert_close(ddp_weights[r][0], pw1.detach(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(ddp_weights[r][1], pb1.detach(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(ddp_weights[r][2], pw2.detach(), rtol=1e-4, atol=1e-4)

        # 2. ZeRO-2 DistributedMuonAdamW matches single-rank Muon + AdamW
        m_init = [det_sin([4, 4], 500, 0.5), det_sin([4, 4], 501, 0.5)]
        a_init = [det_sin([4], 502, 0.4), det_sin([4], 503, 0.4)]
        mg_ranks = [[det_sin([4, 4], 510 + r * 2 + i, 0.3) for i in range(2)] for r in range(2)]
        ag_ranks = [[det_sin([4], 520 + r * 2 + i, 0.3) for i in range(2)] for r in range(2)]

        # Single-rank Fire reference with averaged gradients over 2 steps
        ref_m = [fire.from_torch(t, requires_grad=True) for t in m_init]
        ref_a = [fire.from_torch(t, requires_grad=True) for t in a_init]
        ref_muon = fire.optim.Muon(ref_m, lr=0.02, weight_decay=0.01, momentum=0.95, nesterov=True, ns_steps=5, eps=1e-7)
        ref_adam = fire.optim.AdamW(ref_a, lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        for _ in range(2):
            ref_muon.zero_grad()
            ref_adam.zero_grad()
            for i in range(2):
                avg_mg = (mg_ranks[0][i] + mg_ranks[1][i]) * 0.5
                avg_ag = (ag_ranks[0][i] + ag_ranks[1][i]) * 0.5
                w_loss(ref_m[i], avg_mg).backward()
                w_loss(ref_a[i], avg_ag).backward()
            ref_muon.step()
            ref_adam.step()

        groups2 = dist.init_inproc_groups(2)
        dist_res: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        dist_errs: list[BaseException] = []

        def worker_sharded(r: int) -> None:
            try:
                mp = [fire.from_torch(t, requires_grad=True) for t in m_init]
                ap = [fire.from_torch(t, requires_grad=True) for t in a_init]
                opt = dist.DistributedMuonAdamW(
                    mp, ap, group=groups2[r], muon_lr=0.02, adam_lr=0.01,
                    muon_weight_decay=0.01, adam_weight_decay=0.01,
                )
                for _ in range(2):
                    opt.zero_grad()
                    for i in range(2):
                        w_loss(mp[i], mg_ranks[r][i]).backward()
                        w_loss(ap[i], ag_ranks[r][i]).backward()
                    opt.step()
                dist_res[r] = ([p.to_torch() for p in mp], [p.to_torch() for p in ap])
            except BaseException as exc:
                dist_errs.append(exc)

        ths2 = [threading.Thread(target=worker_sharded, args=(r,)) for r in range(2)]
        for th in ths2:
            th.start()
        for th in ths2:
            th.join(timeout=15.0)
        for pg in groups2:
            dist.destroy_process_group(pg)
        if dist_errs:
            raise dist_errs[0]

        for r in range(2):
            for i in range(2):
                torch.testing.assert_close(dist_res[r][0][i], ref_m[i].to_torch(), rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(dist_res[r][1][i], ref_a[i].to_torch(), rtol=1e-4, atol=1e-4)

        # ROCm device query sanity checks (must never crash regardless of hardware)
        self.assertIsInstance(fire.rocm_is_available(), bool)
        self.assertIsInstance(fire.rocm_device_count(), int)
        self.assertGreaterEqual(fire.rocm_device_count(), 0)

    # ------------------------------------------------------------------
    # Structural & FFI Hygiene Guards
    # ------------------------------------------------------------------

    def test_structural_python_module_line_budget_and_ffi_symbol_parity(self) -> None:
        # 1. Every `python/fire/*.py` module must be strictly < 450 lines.
        fire_pkg_dir = PYTHON_ROOT / "fire"
        py_files = sorted(fire_pkg_dir.glob("*.py"))
        self.assertGreater(len(py_files), 0)
        oversized: list[tuple[str, int]] = []
        for path in py_files:
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count >= 450:
                oversized.append((path.name, line_count))
        self.assertEqual(
            oversized,
            [],
            f"python/fire/*.py files exceeding 450-line budget: {oversized}",
        )

        # 2. Every `fire_*` symbol bound in `_ffi.py` or `_ffi_hp.py` must be exported by `crates/fire-ffi/src/*.rs`.
        sym_re = re.compile(r"^fire_[a-z][a-z0-9_]*$")
        bound_symbols: set[str] = set()
        for ffi_file in (fire_pkg_dir / "_ffi.py", fire_pkg_dir / "_ffi_hp.py"):
            tree = ast.parse(ffi_file.read_text(encoding="utf-8"), filename=str(ffi_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if sym_re.match(node.value) and node.value != "fire_ffi":
                        bound_symbols.add(node.value)
                elif isinstance(node, ast.Attribute) and sym_re.match(node.attr):
                    bound_symbols.add(node.attr)
        self.assertGreater(len(bound_symbols), 50)

        ffi_src_dir = REPO_ROOT / "crates" / "fire-ffi" / "src"
        export_re = re.compile(r'\bpub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(fire_[a-zA-Z0-9_]+)\b')
        exported_symbols: set[str] = set()
        for rs_file in sorted(ffi_src_dir.rglob("*.rs")):
            exported_symbols.update(export_re.findall(rs_file.read_text(encoding="utf-8")))

        missing = sorted(bound_symbols - exported_symbols)
        self.assertEqual(
            missing,
            [],
            f"FFI symbols bound in _ffi.py/_ffi_hp.py missing from crates/fire-ffi/src/*.rs: {missing}",
        )

    # ------------------------------------------------------------------
    # Auditor C Remediation Regression Suite
    # ------------------------------------------------------------------

    def test_remediation_dlpack_readonly_disjoint_slices_and_no_double_free(self) -> None:
        from fire import _ffi, dlpack

        # 1. Read-only NumPy array: zero-copy reads succeed, all in-place writes raise INVALID_ARGUMENT
        ro_np = np.array([1.5, -2.5, 3.0, 4.25], dtype=np.float32)
        ro_np.flags.writeable = False
        f_ro = fire.from_numpy(ro_np)
        self.assertEqual(f_ro.data_ptr(), int(ro_np.ctypes.data))
        self.assertEqual(f_ro.tolist(), [1.5, -2.5, 3.0, 4.25])
        self.assertEqual((f_ro * 2.0).tolist(), [3.0, -5.0, 6.0, 8.5])
        for op in (
            lambda: f_ro.fill_(0.0),
            lambda: f_ro.zero_(),
            lambda: f_ro.copy_(fire.ones([4], dtype="f32")),
            lambda: f_ro.add_(fire.ones([4], dtype="f32")),
        ):
            with self.assertRaises(FireError) as ctx:
                op()
            self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        self.assertEqual(ro_np.tolist(), [1.5, -2.5, 3.0, 4.25])

        # 2. Read-only DLPack v1.0 (DLPACK_FLAG_BITMASK_READ_ONLY = 1 << 0): read OK, write rejected
        backing = (ctypes.c_float * 4)(10.0, 20.0, 30.0, 40.0)
        shape_c = (ctypes.c_int64 * 1)(4)
        strides_c = (ctypes.c_int64 * 1)(1)
        ro_deleter_calls = [0]

        @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        def _ro_del(_ptr: int) -> None:
            ro_deleter_calls[0] += 1

        managed_ro = dlpack.DLManagedTensorVersioned(
            version=dlpack.DLPackVersion(1, 0),
            manager_ctx=None,
            deleter=ctypes.cast(_ro_del, ctypes.c_void_p).value,
            flags=1 << 0,
            dl_tensor=dlpack.DLTensor(
                data=ctypes.addressof(backing),
                device=dlpack.DLDevice(1, 0),
                ndim=1,
                dtype=dlpack.DLDataType(2, 32, 1),
                shape=shape_c,
                strides=strides_c,
                byte_offset=0,
            ),
        )
        h_ro = _ffi.check_handle(
            _ffi.get_lib().fire_tensor_from_dlpack(ctypes.byref(managed_ro), 1)
        )
        f_dl_ro = fire.Tensor(h_ro)
        self.assertEqual(f_dl_ro.data_ptr(), ctypes.addressof(backing))
        self.assertEqual(f_dl_ro.tolist(), [10.0, 20.0, 30.0, 40.0])
        with self.assertRaises(FireError) as ctx:
            f_dl_ro.fill_(99.0)
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")
        del f_dl_ro
        gc.collect()
        self.assertEqual(ro_deleter_calls[0], 1)

        # 3. Disjoint DLPack slices (byte_offset > 0) copy without aliasing UB
        base_t = torch.arange(8, dtype=torch.float32)
        slice_a = fire.from_dlpack(base_t[0:4])
        slice_b = fire.from_dlpack(base_t[4:8])
        self.assertEqual(slice_a.data_ptr(), base_t[0:4].data_ptr())
        self.assertEqual(slice_b.data_ptr(), base_t[4:8].data_ptr())
        self.assertEqual(slice_b.data_ptr() - slice_a.data_ptr(), 16)
        slice_a.copy_(slice_b)
        self.assertEqual(base_t.tolist(), [4.0, 5.0, 6.0, 7.0, 4.0, 5.0, 6.0, 7.0])

        # 4. Versioned DLPack copy=True sets DLPACK_FLAG_BITMASK_IS_COPIED (1 << 1)
        cap_copied = slice_a.__dlpack__(max_version=(1, 0), copy=True)
        ptr_copied = dlpack._PyCapsule_GetPointer(cap_copied, dlpack._DLPACK_VER_NAME)
        flags_val = ctypes.cast(ptr_copied, ctypes.POINTER(dlpack.DLManagedTensorVersioned)).contents.flags
        self.assertNotEqual(flags_val & (1 << 1), 0)
        del cap_copied

        # 5. Error paths NEVER double-free caller deleter (DLPack & external CPU)
        err_del_calls = [0]

        @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        def _err_del(_ptr: int) -> None:
            err_del_calls[0] += 1

        bad_managed = dlpack.DLManagedTensorVersioned(
            version=dlpack.DLPackVersion(1, 0),
            manager_ctx=None,
            deleter=ctypes.cast(_err_del, ctypes.c_void_p).value,
            flags=0,
            dl_tensor=dlpack.DLTensor(
                data=ctypes.addressof(backing),
                device=dlpack.DLDevice(99, 0),  # unsupported device -> error
                ndim=1,
                dtype=dlpack.DLDataType(2, 32, 1),
                shape=shape_c,
                strides=strides_c,
                byte_offset=0,
            ),
        )
        self.assertEqual(_ffi.get_lib().fire_tensor_from_dlpack(ctypes.byref(bad_managed), 1), 0)
        self.assertEqual(err_del_calls[0], 0)

        # Also test fire_tensor_from_external_cpu_ro error path (too-small byte_len)
        sh_arr, rk = _ffi.shape_array([4])
        rc_h = _ffi.get_lib().fire_tensor_from_external_cpu_ro(
            ctypes.c_void_p(ctypes.addressof(backing)),
            4,  # too small for 4x f32 (16 bytes)
            sh_arr,
            None,
            rk,
            _ffi.parse_dtype("f32"),
            0,
            ctypes.c_void_p(1234),
            ctypes.cast(_err_del, ctypes.c_void_p),
        )
        self.assertEqual(rc_h, 0)
        self.assertEqual(err_del_calls[0], 0)

    def test_remediation_multi_output_function_module_hooks_and_hook_exceptions(self) -> None:
        # 1. Multi-output fire.autograd.Function executes backward EXACTLY ONCE & passes None for unused outputs
        bwd_calls: list[tuple[bool, bool]] = []

        class SplitScaleFn(fire.autograd.Function):
            @staticmethod
            def forward(ctx, x: fire.Tensor):
                ctx.save_for_backward(x)
                return x * 2.0, x * 3.0

            @staticmethod
            def backward(ctx, g1: fire.Tensor | None, g2: fire.Tensor | None):
                bwd_calls.append((g1 is not None, g2 is not None))
                dx = None
                if g1 is not None:
                    dx = g1 * 2.0
                if g2 is not None:
                    dx = g2 * 3.0 if dx is None else dx + g2 * 3.0
                return dx

        x_both = fire.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y1, y2 = SplitScaleFn.apply(x_both)
        (y1.sum() + y2.sum() * 4.0).backward()
        self.assertEqual(bwd_calls, [(True, True)])
        torch.testing.assert_close(x_both.grad.to_torch(), torch.tensor([14.0, 14.0, 14.0]))

        # Unused second output must pass None (not fabricated zeros!)
        bwd_calls.clear()
        x_one = fire.tensor([1.0, 2.0, 3.0], requires_grad=True)
        z1, _z2 = SplitScaleFn.apply(x_one)
        z1.sum().backward()
        self.assertEqual(bwd_calls, [(True, False)])
        torch.testing.assert_close(x_one.grad.to_torch(), torch.tensor([2.0, 2.0, 2.0]))

        # 2. Multi-input & multi-output Module.register_full_backward_hook: single call + forward order
        class TwoInTwoOut(fire.nn.Module):
            def forward(self, a: fire.Tensor, b: fire.Tensor) -> tuple[fire.Tensor, fire.Tensor]:
                return (a * 2.0 + b, a - b * 3.0)

        mod = TwoInTwoOut()
        order: list[int] = []
        seen_io: list[tuple[int, int]] = []
        h1 = mod.register_full_backward_hook(
            lambda _m, gi, go: (order.append(1), seen_io.append((len(gi), len(go))), (gi[0] * 10.0, gi[1]))[2]
        )
        h2 = mod.register_full_backward_hook(
            lambda _m, gi, go: (order.append(2), (gi[0] + 1.0, gi[1]))[1]
        )
        a_f = fire.tensor([1.0, -2.0], requires_grad=True)
        b_f = fire.tensor([3.0, 4.0], requires_grad=True)
        o1, o2 = mod(a_f, b_f)
        (o1.sum() + o2.sum() * 2.0).backward()
        self.assertEqual(order, [1, 2])
        self.assertEqual(seen_io, [(2, 2)])
        # raw grad_a = 2 + 2 = 4 -> h1 (*10) = 40 -> h2 (+1) = 41
        torch.testing.assert_close(a_f.grad.to_torch(), torch.tensor([41.0, 41.0]))
        # raw grad_b = 1 + 2*(-3) = -5
        torch.testing.assert_close(b_f.grad.to_torch(), torch.tensor([-5.0, -5.0]))
        h1.remove()
        h2.remove()

        # 3. full_backward_hook still fires when all inputs have requires_grad=False (output requires_grad=True)
        lin = fire.nn.Linear(3, 2, bias=True, seed=7)
        no_grad_seen: list[tuple[tuple[fire.Tensor | None, ...], tuple[fire.Tensor | None, ...]]] = []
        h_ng = lin.register_full_backward_hook(lambda _m, gi, go: no_grad_seen.append((gi, go)))
        x_ng = fire.tensor([[1.0, 2.0, 3.0]], requires_grad=False)
        out_ng = lin(x_ng)
        out_ng.sum().backward()
        self.assertEqual(len(no_grad_seen), 1)
        self.assertEqual(no_grad_seen[0][0], (None,))
        self.assertIsNotNone(no_grad_seen[0][1][0])
        torch.testing.assert_close(no_grad_seen[0][1][0].to_torch(), torch.ones(1, 2))
        self.assertIsNotNone(lin.weight.grad)
        h_ng.remove()

        # 4. Tensor hook exception aborts backward IMMEDIATELY (subsequent hook must NOT run)
        x_exc = fire.tensor([2.0, 3.0], requires_grad=True)
        later_ran = [False]

        def _boom(_g: fire.Tensor) -> fire.Tensor:
            raise ValueError("hook-abort-sentinel")

        def _after(g: fire.Tensor) -> fire.Tensor:
            later_ran[0] = True
            return g

        he1 = x_exc.register_hook(_boom)
        he2 = x_exc.register_hook(_after)
        with self.assertRaisesRegex(ValueError, "hook-abort-sentinel"):
            (x_exc * x_exc).sum().backward()
        self.assertFalse(later_ran[0])
        he1.remove()
        he2.remove()

        # 5. Nested autograd.grad() inside a hook preserves outer exception cleanly
        x_nest = fire.tensor([1.0, 2.0], requires_grad=True)
        u = fire.tensor([3.0], requires_grad=True)
        u_loss = (u * u).sum()
        v = fire.tensor([2.0], requires_grad=True)
        v_loss = (v * v).sum()

        def _nested_then_fail(_g: fire.Tensor) -> fire.Tensor:
            (du,) = fire.autograd.grad(u_loss, u)
            self.assertAlmostEqual(float(du.item()), 6.0, places=5)
            # Inner hook exception caught locally must NOT clobber the outer exception frame
            hv = v.register_hook(lambda _gv: (_ for _ in ()).throw(KeyError("inner-caught")))
            try:
                with self.assertRaises(KeyError):
                    fire.autograd.grad(v_loss, v)
            finally:
                hv.remove()
            raise RuntimeError("outer-preserved")

        hn = x_nest.register_hook(_nested_then_fail)
        with self.assertRaisesRegex(RuntimeError, "outer-preserved"):
            (x_nest * 2.0).sum().backward()
        hn.remove()

    def test_remediation_indexing_broadcast_2d_list_bool_mask_and_fp8_to(self) -> None:
        # 1. Broadcasted t[:, i, j] = v across scalar, (3,), (2, 3), and (2, 2, 3)
        idx_i_t = torch.tensor([[0], [2]], dtype=torch.long)
        idx_j_t = torch.tensor([[1, 3, 0]], dtype=torch.long)
        idx_i_f = fire.from_torch(idx_i_t.to(torch.int32))
        idx_j_f = fire.from_torch(idx_j_t.to(torch.int32))
        for val_t in (
            torch.tensor(7.5),
            torch.tensor([1.0, 2.0, 3.0]),
            det_sin([2, 3], 601, 2.0),
            det_sin([2, 2, 3], 602, 2.0),
        ):
            base_t = det_sin([2, 3, 4], 600, 1.0)
            base_f = fire.from_torch(base_t)
            base_t[:, idx_i_t, idx_j_t] = val_t
            base_f[:, idx_i_f, idx_j_f] = fire.from_torch(val_t)
            self._close(base_f, base_t, 1e-6)

        # Non-contiguous t[i, :, j] = v with broadcasted v
        nc_t = det_sin([3, 2, 4], 603, 1.0)
        nc_f = fire.from_torch(nc_t)
        v_nc = det_sin([2, 3, 1], 604, 1.5)
        nc_t[idx_i_t, :, idx_j_t] = v_nc
        nc_f[idx_i_f, :, idx_j_f] = fire.from_torch(v_nc)
        self._close(nc_f, nc_t, 1e-6)

        # 2. 2D nested Python list fancy indexing (__getitem__ and __setitem__)
        m_t = det_sin([3, 4], 605, 1.0)
        m_f = fire.from_torch(m_t)
        idx2d_t = torch.tensor([[0, 2], [1, 0]], dtype=torch.long)
        self._close(m_f[[[0, 2], [1, 0]]], m_t[idx2d_t], 1e-6)
        m_t[idx2d_t] = torch.tensor(9.25)
        m_f[[[0, 2], [1, 0]]] = 9.25
        self._close(m_f, m_t, 1e-6)

        # 3. 1D bool mask length mismatch in multi-axis indexing raises SHAPE_MISMATCH
        bm_f = fire.zeros([3, 4], dtype="f32")
        bad_mask = fire.tensor([True, False], dtype="bool")
        with self.assertRaises(FireError) as ctx:
            _ = bm_f[bad_mask, 0]
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(FireError) as ctx:
            _ = bm_f[[True, False], 0]
        self.assertEqual(ctx.exception.code, "SHAPE_MISMATCH")

        # 4. Float8Linear.to() and weight/bias reassignment keep native handle in sync
        fp8 = fire.nn.Float8Linear(4, 3, bias=True, seed=11)
        fp8.to(dtype="bf16")
        x_bf16 = fire.tensor([[1.0, -0.5, 0.25, 2.0]], dtype="bf16", requires_grad=True)
        out_bf16 = fp8(x_bf16)
        self.assertEqual(out_bf16.dtype, "bf16")
        out_bf16.sum().backward()
        self.assertIsNotNone(fp8.weight.grad)
        self.assertEqual(fp8.weight.grad.dtype, "bf16")

        new_w = fire.ones([3, 4], dtype="f32", requires_grad=True)
        new_b = fire.full([3], 0.5, dtype="f32", requires_grad=True)
        fp8.weight = new_w
        fp8.bias = new_b
        out_new = fp8(fire.ones([2, 4], dtype="f32"))
        self._close(out_new, torch.full((2, 3), 4.5), 1e-2)
        out_new.sum().backward()
        self.assertIsNotNone(new_w.grad)
        self.assertIsNotNone(new_b.grad)

    def test_remediation_distributed_async_work_partial_none_grads_and_muon_state_bytes(self) -> None:
        dist = fire.distributed

        # 1. Input validation on init_process_group before ctypes
        with self.assertRaises(FireError):
            dist.init_process_group("tcp", rank=-1, world_size=2, master_port=29500)
        with self.assertRaises(FireError):
            dist.init_process_group("tcp", rank=0, world_size=0, master_port=29500)
        with self.assertRaises(FireError):
            dist.init_process_group("tcp", rank=0, world_size=2, master_port=70000)

        # 2. Real async_op=True Work handles (all_reduce, broadcast, all_gather_into_tensor, reduce_scatter_tensor)
        groups = dist.init_inproc_groups(2)
        async_out: dict[int, tuple[bool, torch.Tensor, torch.Tensor]] = {}
        async_errs: list[BaseException] = []

        def worker_async(r: int) -> None:
            try:
                pg = groups[r]
                t_ar = fire.tensor([float(r + 1), float(r + 10)], dtype="f32")
                w_ar = dist.all_reduce(t_ar, op=dist.ReduceOp.SUM, group=pg, async_op=True)
                assert w_ar is not None and w_ar._handle != 0
                w_ar.get_future().wait()
                self.assertTrue(w_ar.is_completed())

                t_bc = fire.tensor([float(r * 5 + 3), -1.0], dtype="f32")
                w_bc = dist.broadcast(t_bc, src=1, group=pg, async_op=True)
                assert w_bc is not None and w_bc._handle != 0
                w_bc.wait()
                async_out[r] = (w_bc.is_completed(), t_ar.to_torch(), t_bc.to_torch())
            except BaseException as exc:
                async_errs.append(exc)

        ths = [threading.Thread(target=worker_async, args=(r,)) for r in range(2)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(timeout=10.0)
        for pg in groups:
            dist.destroy_process_group(pg)
        if async_errs:
            raise async_errs[0]
        for r in range(2):
            self.assertTrue(async_out[r][0])
            torch.testing.assert_close(async_out[r][1], torch.tensor([3.0, 21.0]))
            torch.testing.assert_close(async_out[r][2], torch.tensor([8.0, -1.0]))

        # 3. Python DDP partial None grads (no deadlock!) & zero hook/reference leak on drop
        class BranchNet(fire.nn.Module):
            def __init__(self) -> None:
                self.fc_a = fire.nn.Linear(2, 2, bias=False, seed=1)
                self.fc_b = fire.nn.Linear(2, 2, bias=False, seed=2)

            def forward(self, x: fire.Tensor, use_a: bool) -> fire.Tensor:
                return self.fc_a(x) if use_a else self.fc_b(x)

        g_ddp = dist.init_inproc_groups(2)
        ddp_grads: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        ddp_errs: list[BaseException] = []
        dead_refs: list[weakref.ReferenceType[Any]] = []

        def worker_ddp_partial(r: int) -> None:
            try:
                net = BranchNet()
                ddp = dist.DistributedDataParallel(net, process_group=g_ddp[r])
                if r == 0:
                    dead_refs.append(weakref.ref(ddp))
                x = fire.tensor([[1.0, 2.0]], dtype="f32")
                # Rank 0 uses ONLY fc_a (fc_b.weight.grad is None); rank 1 uses ONLY fc_b!
                loss = ddp(x, r == 0).sum()
                loss.backward()
                assert net.fc_a.weight.grad is not None and net.fc_b.weight.grad is not None
                ddp_grads[r] = (net.fc_a.weight.grad.to_torch(), net.fc_b.weight.grad.to_torch())
                del ddp
            except BaseException as exc:
                ddp_errs.append(exc)

        ths_d = [threading.Thread(target=worker_ddp_partial, args=(r,)) for r in range(2)]
        for th in ths_d:
            th.start()
        for th in ths_d:
            th.join(timeout=10.0)
        for pg in g_ddp:
            dist.destroy_process_group(pg)
        if ddp_errs:
            raise ddp_errs[0]
        gc.collect()
        self.assertIsNone(dead_refs[0]())  # DDP collected cleanly with zero ref cycle
        # Both ranks get identical averaged grads = ([[1, 2], [1, 2]] + 0) / 2 = [[0.5, 1.0], [0.5, 1.0]]
        expected_half = torch.tensor([[0.5, 1.0], [0.5, 1.0]])
        for r in range(2):
            torch.testing.assert_close(ddp_grads[r][0], expected_half, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(ddp_grads[r][1], expected_half, rtol=1e-5, atol=1e-5)

        # 4. DistributedMuonAdamW partial None grads & state_bytes includes Muon state_bytes
        g_opt = dist.init_inproc_groups(2)
        opt_out: dict[int, tuple[list[torch.Tensor], int, int]] = {}
        opt_errs: list[BaseException] = []

        def worker_opt_partial(r: int) -> None:
            try:
                mp = [fire.ones([4, 4], dtype="f32", requires_grad=True) for _ in range(2)]
                ap = [fire.ones([4], dtype="f32", requires_grad=True) for _ in range(2)]
                opt = dist.DistributedMuonAdamW(mp, ap, group=g_opt[r])
                # Rank 0 only sets grads on index 0; rank 1 sets grads on index 0 and 1!
                mp[0].grad = fire.full([4, 4], float(r + 1), dtype="f32")
                ap[0].grad = fire.full([4], float(r + 1), dtype="f32")
                if r == 1:
                    mp[1].grad = fire.full([4, 4], 2.0, dtype="f32")
                    ap[1].grad = fire.full([4], 2.0, dtype="f32")
                opt.step()
                adam_only = 0 if opt._adam_opt is None else opt._adam_opt.state_bytes
                opt_out[r] = ([p.to_torch() for p in (*mp, *ap)], opt.state_bytes, adam_only)
            except BaseException as exc:
                opt_errs.append(exc)

        ths_o = [threading.Thread(target=worker_opt_partial, args=(r,)) for r in range(2)]
        for th in ths_o:
            th.start()
        for th in ths_o:
            th.join(timeout=10.0)
        for pg in g_opt:
            dist.destroy_process_group(pg)
        if opt_errs:
            raise opt_errs[0]
        for i in range(4):
            torch.testing.assert_close(opt_out[0][0][i], opt_out[1][0][i], rtol=1e-5, atol=1e-5)
        for r in range(2):
            total_sb, adam_sb = opt_out[r][1], opt_out[r][2]
            self.assertGreater(total_sb, adam_sb)  # Muon momentum buffer bytes (4*4*4 = 64) included!
            self.assertEqual(total_sb - adam_sb, 4 * 4 * 4)

    def test_remediation_r3_readonly_reexport_foreach_div_and_async_barrier(self) -> None:
        from fire import dlpack

        dist = fire.distributed

        # 1. Read-only NumPy -> Fire -> .numpy() / __dlpack__(v1.0+) / legacy to_dlpack
        ro = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
        ro.flags.writeable = False
        t_ro = fire.from_numpy(ro)

        v = t_ro.numpy()
        self.assertEqual(int(v.ctypes.data), t_ro.data_ptr())
        self.assertFalse(v.flags.writeable)
        with self.assertRaises(ValueError):
            v[0] = 99.0
        self.assertEqual(ro.tolist(), [2.0, 4.0, 6.0, 8.0])

        # View of a read-only tensor also preserves read-only protection on .numpy()
        v_slice = t_ro.narrow(0, 1, 2).numpy()
        self.assertFalse(v_slice.flags.writeable)
        with self.assertRaises(ValueError):
            v_slice[0] = 77.0

        # Versioned DLPack v1.0+ capsule must carry DLPACK_FLAG_BITMASK_READ_ONLY (1 << 0)
        cap_v1 = t_ro.__dlpack__(max_version=(1, 0))
        ptr_v1 = dlpack._PyCapsule_GetPointer(cap_v1, dlpack._DLPACK_VER_NAME)
        flags_v1 = ctypes.cast(ptr_v1, ctypes.POINTER(dlpack.DLManagedTensorVersioned)).contents.flags
        self.assertNotEqual(flags_v1 & (1 << 0), 0)

        # Round-tripping the read-only versioned DLPack capsule preserves read-only .numpy() & writes
        t_roundtrip = fire.from_dlpack(cap_v1)
        v_rt = t_roundtrip.numpy()
        self.assertFalse(v_rt.flags.writeable)
        with self.assertRaises(ValueError):
            v_rt[0] = 55.0
        with self.assertRaises(FireError) as ctx_rt:
            t_roundtrip.fill_(1.0)
        self.assertEqual(ctx_rt.exception.code, "INVALID_ARGUMENT")

        # copy=True on versioned DLPack produces a writable copy (IS_COPIED set, READ_ONLY cleared)
        cap_copy = t_ro.__dlpack__(max_version=(1, 0), copy=True)
        ptr_copy = dlpack._PyCapsule_GetPointer(cap_copy, dlpack._DLPACK_VER_NAME)
        flags_copy = ctypes.cast(ptr_copy, ctypes.POINTER(dlpack.DLManagedTensorVersioned)).contents.flags
        self.assertNotEqual(flags_copy & (1 << 1), 0)
        self.assertEqual(flags_copy & (1 << 0), 0)
        del cap_copy

        # Legacy DLPack v0.8 cannot represent read-only and must raise INVALID_ARGUMENT
        with self.assertRaises(FireError) as ctx_legacy:
            fire.to_dlpack(t_ro)
        self.assertEqual(ctx_legacy.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(FireError) as ctx_legacy_dunder:
            t_ro.__dlpack__()
        self.assertEqual(ctx_legacy_dunder.exception.code, "INVALID_ARGUMENT")

        # 2. _foreach_div_ rejects leaf-requiring-grad AND atomically rejects read-only tensor list
        leaf = fire.tensor([2.0, 4.0, 6.0], dtype="f32", requires_grad=True)
        with self.assertRaises(FireError) as ctx_leaf:
            fire._foreach_div_([leaf], 2.0)
        self.assertEqual(ctx_leaf.exception.code, "INVALID_ARGUMENT")
        self.assertEqual(leaf.detach().tolist(), [2.0, 4.0, 6.0])

        writable_t0 = fire.tensor([2.0, 4.0, 6.0, 8.0], dtype="f32")
        with self.assertRaises(FireError) as ctx_ro_list:
            fire._foreach_div_([writable_t0, t_ro], 2.0)
        self.assertEqual(ctx_ro_list.exception.code, "INVALID_ARGUMENT")
        self.assertEqual(writable_t0.tolist(), [2.0, 4.0, 6.0, 8.0])  # atomic: untouched!

        # Valid out-of-place & in-place scalar _foreach_div still match PyTorch
        (out_w, out_ro) = fire._foreach_div([writable_t0, t_ro], 2.0)
        self.assertEqual(out_w.tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(out_ro.tolist(), [1.0, 2.0, 3.0, 4.0])
        fire._foreach_div_([writable_t0], 2.0)
        self.assertEqual(writable_t0.tolist(), [1.0, 2.0, 3.0, 4.0])

        # 3. Real async barrier(group=pg, async_op=True) returns native Work handle across 2 threads
        for init_fn in (dist.init_inproc_groups, dist.init_tcp_ephemeral_groups):
            groups = init_fn(2)
            bar_res: dict[int, tuple[int, bool]] = {}
            bar_errs: list[BaseException] = []

            def worker_bar(r: int) -> None:
                try:
                    w = dist.barrier(group=groups[r], async_op=True)
                    assert w is not None and w._handle != 0
                    h_val = w._handle
                    self.assertTrue(w.wait())
                    self.assertTrue(w.is_completed())
                    bar_res[r] = (h_val, w.is_completed())
                except BaseException as exc:
                    bar_errs.append(exc)

            ths = [threading.Thread(target=worker_bar, args=(r,)) for r in range(2)]
            for th in ths:
                th.start()
            for th in ths:
                th.join(timeout=10.0)
            for pg in groups:
                dist.destroy_process_group(pg)
            if bar_errs:
                raise bar_errs[0]
            for r in range(2):
                self.assertNotEqual(bar_res[r][0], 0)
                self.assertTrue(bar_res[r][1])


if __name__ == "__main__":
    unittest.main()
