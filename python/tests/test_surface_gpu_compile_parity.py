"""Comprehensive Wave 12 Surface, GPU & Compile (Groups 27-30) live PyTorch parity and structural gate tests."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import struct
import sys
import unittest
import warnings

import torch
import torch.autograd.functional as TAF
import torch.distributions as TD
import torch.distributions.transforms as TT
import torch.nn as tnn
import torch.nn.functional as TF
import torch.nn.init as tinit
import torch.nn.utils.fusion as tfusion
import torch.utils.data as tud

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402
import fire.autograd.functional as FAF  # noqa: E402
import fire.backends.mps as fmps  # noqa: E402
import fire.cuda as fcuda  # noqa: E402
import fire.igpu as figpu  # noqa: E402
import fire.nn.functional as FF  # noqa: E402
import fire.nn.init as finit  # noqa: E402
import fire.optim.lr_scheduler as flrs  # noqa: E402
import fire.rocm as frocm  # noqa: E402
from fire.utils.data import (  # noqa: E402
    ConcatDataset,
    DataLoader,
    Subset,
    TensorDataset,
    default_collate,
    random_split,
)


def det_sin(
    shape: list[int] | tuple[int, ...],
    seed: float,
    scale: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=dtype).reshape(list(shape))


def det_complex(
    shape: list[int] | tuple[int, ...],
    seed: float,
    scale: float = 1.0,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    real_dt = torch.float64 if dtype == torch.complex128 else torch.float32
    numel = 1
    for d in shape:
        numel *= d
    re_vals = [
        (math.sin((i + 1) * 0.37 + seed * 1.13) + 0.6 * math.cos(((i + 1) ** 2) * 0.23 + seed)) * scale
        for i in range(numel)
    ]
    im_vals = [
        (math.sin((i + 1) * 0.53 + (seed + 17.3) * 1.13) + 0.6 * math.sin(((i + 1) ** 2) * 0.19 + seed)) * scale
        for i in range(numel)
    ]
    return torch.complex(
        torch.tensor(re_vals, dtype=real_dt).reshape(list(shape)),
        torch.tensor(im_vals, dtype=real_dt).reshape(list(shape)),
    )


def w_loss_t(out: torch.Tensor) -> torch.Tensor:
    if out.ndim == 0:
        return out
    w = det_sin(out.shape, 77.0, 1.0, dtype=out.dtype)
    return (out * w).sum()


def w_loss_f(out: fire.Tensor) -> fire.Tensor:
    if out.ndim == 0:
        return out
    dt = torch.float64 if out.dtype == "f64" else torch.float32
    w = det_sin(out.shape, 77.0, 1.0, dtype=dt)
    return fire.sum(out * fire.from_torch(w, device=out.device))


def w_loss_complex_t(out: torch.Tensor) -> torch.Tensor:
    r_dt = torch.float64 if out.dtype == torch.complex128 else torch.float32
    w_re = det_sin(out.shape, 77.0, 1.0, dtype=r_dt)
    w_im = det_sin(out.shape, 83.0, 1.0, dtype=r_dt)
    return (out.real * w_re + out.imag * w_im).sum()


def w_loss_complex_f(out: fire.Tensor) -> fire.Tensor:
    r_dt = torch.float64 if out.dtype == "c128" else torch.float32
    w_re = fire.from_torch(det_sin(out.shape, 77.0, 1.0, dtype=r_dt), device=out.device)
    w_im = fire.from_torch(det_sin(out.shape, 83.0, 1.0, dtype=r_dt), device=out.device)
    return fire.sum(fire.real(out) * w_re + fire.imag(out) * w_im)


def copy_param(dst: fire.Tensor, src: torch.Tensor) -> None:
    with fire.no_grad():
        dst.copy_(fire.from_torch(src.detach().clone()))


class FireSurfaceGpuCompileParityTest(unittest.TestCase):
    """Side-by-side live PyTorch parity across Wave 12 Groups 27-30 and structural FFI/size gates."""

    def _close(
        self,
        actual: fire.Tensor,
        expected: torch.Tensor,
        tol: float = 1e-4,
        *,
        equal_nan: bool = False,
        check_dtype: bool = True,
    ) -> None:
        torch.testing.assert_close(
            actual.to_torch(),
            expected.detach().cpu(),
            rtol=tol,
            atol=tol,
            equal_nan=equal_nan,
            check_dtype=check_dtype,
        )

    def _check_unary_fwd_bwd(
        self,
        fn_f,
        fn_t,
        x_t: torch.Tensor,
        *,
        tol: float = 1e-4,
        grad_tol: float | None = None,
        check_grad: bool = True,
    ) -> None:
        g_tol = tol if grad_tol is None else grad_tol
        xt = x_t.detach().clone().requires_grad_(check_grad)
        yt = fn_t(xt)
        xf = fire.from_torch(x_t.detach(), requires_grad=check_grad)
        yf = fn_f(xf)
        self._close(yf, yt, tol=tol, equal_nan=True)
        if check_grad:
            if x_t.is_complex():
                w_loss_complex_t(yt).backward()
                w_loss_complex_f(yf).backward()
            else:
                w_loss_t(yt).backward()
                w_loss_f(yf).backward()
            self.assertIsNotNone(xf.grad)
            self._close(xf.grad, xt.grad, tol=g_tol, equal_nan=True)

    # ------------------------------------------------------------------
    # 1. Group 27: Drop-In Types, Parameter/Buffer, nn.init & Submodules
    # ------------------------------------------------------------------

    def test_group27_types_parameter_buffer_init_and_submodules_parity(self) -> None:
        # 1. fire.dtype (str subclass) & all 20 PyTorch dtype constants/aliases + fire.dtype class (21)
        x = fire.zeros([2, 3], dtype=fire.float32)
        self.assertEqual(x.dtype, "f32")
        self.assertEqual(x.dtype, fire.float32)
        self.assertIsInstance(x.dtype, str)
        self.assertIsInstance(x.dtype, fire.dtype)
        self.assertIsInstance(x.dtype, (str, fire.dtype))

        dtype_table = [
            ("float32", "f32", torch.float32),
            ("float", "f32", torch.float),
            ("float64", "f64", torch.float64),
            ("double", "f64", torch.double),
            ("float16", "f16", torch.float16),
            ("half", "f16", torch.half),
            ("bfloat16", "bf16", torch.bfloat16),
            ("int64", "i64", torch.int64),
            ("long", "i64", torch.long),
            ("int32", "i32", torch.int32),
            ("int", "i32", torch.int),
            ("int8", "i8", torch.int8),
            ("uint8", "u8", torch.uint8),
            ("bool", "bool", torch.bool),
            ("complex64", "c64", torch.complex64),
            ("cfloat", "c64", torch.cfloat),
            ("complex128", "c128", torch.complex128),
            ("cdouble", "c128", torch.cdouble),
            ("float8_e4m3fn", "f8e4m3fn", torch.float8_e4m3fn),
            ("float8_e5m2", "f8e5m2", torch.float8_e5m2),
        ]
        self.assertEqual(len(dtype_table), 20)
        for attr_name, canon_str, t_dt in dtype_table:
            with self.subTest(dtype_attr=attr_name):
                f_dt = getattr(fire, attr_name)
                self.assertIsInstance(f_dt, fire.dtype)
                self.assertIsInstance(f_dt, str)
                self.assertEqual(f_dt, canon_str)
                self.assertEqual(f_dt.is_floating_point, t_dt.is_floating_point)
                self.assertEqual(f_dt.is_complex, t_dt.is_complex)
                self.assertEqual(f_dt.is_signed, t_dt.is_signed)
                self.assertEqual(f_dt.itemsize, t_dt.itemsize)
                t_sample = fire.zeros([2], dtype=f_dt)
                self.assertEqual(t_sample.dtype, f_dt)
                self.assertEqual(t_sample.dtype, canon_str)

        self.assertEqual(fire.float, fire.float32)
        self.assertEqual(fire.double, fire.float64)
        self.assertEqual(fire.half, fire.float16)
        self.assertEqual(fire.long, fire.int64)
        self.assertEqual(fire.int, fire.int32)
        self.assertEqual(fire.cfloat, fire.complex64)
        self.assertEqual(fire.cdouble, fire.complex128)

        # 2. fire.device (str subclass)
        d_cuda_pair = fire.device("cuda", 0)
        d_cuda_str = fire.device("cuda:0")
        d_cpu = fire.device("cpu")
        d_igpu = fire.device("igpu")
        d_rocm = fire.device("rocm", 1)
        d_meta = fire.device("meta")
        d_ord = fire.device(0)

        for d, exp_str, exp_type, exp_idx in [
            (d_cuda_pair, "cuda:0", "cuda", 0),
            (d_cuda_str, "cuda:0", "cuda", 0),
            (d_cpu, "cpu", "cpu", None),
            (d_igpu, "igpu", "igpu", None),
            (d_rocm, "rocm:1", "rocm", 1),
            (d_meta, "meta", "meta", None),
            (d_ord, "cuda:0", "cuda", 0),
        ]:
            self.assertIsInstance(d, fire.device)
            self.assertIsInstance(d, str)
            self.assertEqual(d, exp_str)
            self.assertEqual(d.type, exp_type)
            self.assertEqual(d.index, exp_idx)

        for spec in ("cpu", "meta", ("cuda", 0), "cuda:0"):
            fd = fire.device(*spec) if isinstance(spec, tuple) else fire.device(spec)
            td = torch.device(*spec) if isinstance(spec, tuple) else torch.device(spec)
            self.assertEqual(fd.type, td.type)
            self.assertEqual(fd.index, td.index)

        self.assertEqual(x.device, "cpu")
        self.assertEqual(x.device, d_cpu)
        self.assertIsInstance(x.device, (str, fire.device))

        # 3. fire.Size (tuple subclass)
        self.assertIsInstance(x.shape, fire.Size)
        self.assertIsInstance(x.shape, tuple)
        self.assertEqual(x.shape, (2, 3))
        self.assertEqual(x.size(), (2, 3))
        self.assertIsInstance(x.size(), fire.Size)
        self.assertEqual(x.size(0), 2)
        self.assertEqual(x.size(-1), 3)
        self.assertEqual(x.size().numel(), 6)
        self.assertEqual(x.shape.numel(), torch.Size([2, 3]).numel())
        self.assertEqual(fire.Size([]).numel(), torch.Size([]).numel())
        self.assertEqual(fire.Size([2, 0, 3]).numel(), torch.Size([2, 0, 3]).numel())

        # 4. fire.nn.Parameter & fire.nn.Buffer integrated with fire.nn.Module
        w_init = det_sin([3, 4], 11.0, 0.7)
        frozen_init = det_sin([3], 12.0, 0.5)
        buf_init = torch.tensor([1.5, -0.5, 2.0], dtype=torch.float32)

        class _FireMod(fire.nn.Module):
            def __init__(self) -> None:
                self.w = fire.nn.Parameter(fire.from_torch(w_init))
                self.frozen = fire.nn.Parameter(fire.from_torch(frozen_init), requires_grad=False)
                self.scale = fire.nn.Buffer(fire.from_torch(buf_init))
                self.scratch = fire.nn.Buffer(fire.zeros([3]), persistent=False)

            def forward(self, inp: fire.Tensor) -> fire.Tensor:
                return (inp @ self.w.transpose(0, 1)) * self.scale + self.frozen

        class _TorchMod(tnn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = tnn.Parameter(w_init.clone())
                self.frozen = tnn.Parameter(frozen_init.clone(), requires_grad=False)
                self.scale = tnn.Buffer(buf_init.clone())
                self.scratch = tnn.Buffer(torch.zeros(3), persistent=False)

            def forward(self, inp: torch.Tensor) -> torch.Tensor:
                return (inp @ self.w.transpose(0, 1)) * self.scale + self.frozen

        fm, tm = _FireMod(), _TorchMod()
        self.assertIsInstance(fm.w, fire.Tensor)
        self.assertTrue(fm.w.requires_grad)
        self.assertFalse(fm.frozen.requires_grad)
        self.assertFalse(fm.scale.requires_grad)

        f_pnames = [n for n, _ in fm.named_parameters()]
        t_pnames = [n for n, _ in tm.named_parameters()]
        self.assertEqual(f_pnames, t_pnames)
        f_bnames = [n for n, _ in fm.named_buffers()]
        t_bnames = [n for n, _ in tm.named_buffers()]
        self.assertEqual(f_bnames, t_bnames)
        self.assertIn("scratch", f_bnames)
        self.assertNotIn("scratch", fm.state_dict())
        self.assertEqual(set(fm.state_dict().keys()), set(tm.state_dict().keys()))

        inp_t = det_sin([2, 4], 13.0, 0.9)
        yf = fm(fire.from_torch(inp_t))
        yt = tm(inp_t)
        self._close(yf, yt, tol=1e-5)
        w_loss_f(yf).backward()
        w_loss_t(yt).backward()
        self._close(fm.w.grad, tm.w.grad, tol=1e-5)
        self.assertIsNone(fm.frozen.grad)

        fm2 = _FireMod()
        with fire.no_grad():
            fm2.w.zero_()
            fm2.scale.zero_()
        fm2.load_state_dict(fm.state_dict())
        self._close(fm2(fire.from_torch(inp_t)), yt, tol=1e-5)

        fm2.to(dtype=fire.float64)
        self.assertEqual(fm2.w.dtype, fire.float64)
        self.assertEqual(fm2.scale.dtype, fire.float64)
        self.assertEqual([n for n, _ in fm2.named_parameters()], t_pnames)
        self.assertEqual([n for n, _ in fm2.named_buffers()], t_bnames)

        # 5. All 16 fire.nn.init initializers verified against torch.nn.init
        self.assertIs(finit, sys.modules["fire.nn.init"])
        self.assertIs(finit, fire.nn.init)

        # 5a. calculate_fan_in_and_fan_out & calculate_gain
        for sh in ([16, 8], [16, 8, 3], [32, 16, 3, 5], [8, 4, 2, 3, 4]):
            self.assertEqual(
                finit.calculate_fan_in_and_fan_out(fire.empty(sh)),
                tinit._calculate_fan_in_and_fan_out(torch.empty(sh)),
            )
        for nonlin, param in [
            ("linear", None),
            ("conv1d", None),
            ("conv2d", None),
            ("conv3d", None),
            ("conv_transpose1d", None),
            ("conv_transpose2d", None),
            ("conv_transpose3d", None),
            ("sigmoid", None),
            ("tanh", None),
            ("relu", None),
            ("leaky_relu", None),
            ("leaky_relu", 0.2),
            ("selu", None),
        ]:
            self.assertAlmostEqual(
                finit.calculate_gain(nonlin, param),
                tinit.calculate_gain(nonlin, param),
                places=6,
            )

        # 5b. Deterministic in-place initializers: zeros_, ones_, constant_, eye_, dirac_
        leaf_rg = fire.ones([3, 4], dtype=fire.float32, requires_grad=True)
        self.assertIs(finit.zeros_(leaf_rg), leaf_rg)
        self._close(leaf_rg, tinit.zeros_(torch.empty(3, 4)), tol=1e-7)
        self.assertIs(finit.ones_(leaf_rg), leaf_rg)
        self._close(leaf_rg, tinit.ones_(torch.empty(3, 4)), tol=1e-7)
        self.assertIs(finit.constant_(leaf_rg, -2.75), leaf_rg)
        self._close(leaf_rg, tinit.constant_(torch.empty(3, 4), -2.75), tol=1e-7)

        for sh in ([4, 4], [3, 5], [5, 3]):
            fe = fire.zeros(sh)
            te = torch.zeros(sh)
            finit.eye_(fe)
            tinit.eye_(te)
            self._close(fe, te, tol=1e-7)

        for sh, grp in (([4, 2, 5], 1), ([4, 2, 3, 3], 1), ([4, 2, 3, 3], 2), ([2, 2, 3, 3, 3], 1)):
            fd = fire.zeros(sh)
            td = torch.zeros(sh)
            finit.dirac_(fd, groups=grp)
            tinit.dirac_(td, groups=grp)
            self._close(fd, td, tol=1e-7)

        # 5c. Stochastic & orthogonal initializers: uniform_, normal_, xavier_*, kaiming_*, trunc_normal_, orthogonal_, sparse_
        u_t = fire.empty([4000], dtype=fire.float32)
        finit.uniform_(u_t, -2.0, 4.0, seed=101)
        u_pt = u_t.to_torch()
        self.assertGreaterEqual(float(u_pt.min().item()), -2.0 - 1e-6)
        self.assertLessEqual(float(u_pt.max().item()), 4.0 + 1e-6)
        self.assertAlmostEqual(float(u_pt.mean().item()), 1.0, delta=0.15)

        n_t = fire.empty([5000], dtype=fire.float32)
        finit.normal_(n_t, mean=1.5, std=0.5, seed=102)
        n_pt = n_t.to_torch()
        self.assertAlmostEqual(float(n_pt.mean().item()), 1.5, delta=0.08)
        self.assertAlmostEqual(float(n_pt.std().item()), 0.5, delta=0.08)

        xu = fire.empty([64, 64], dtype=fire.float32)
        finit.xavier_uniform_(xu, gain=1.5, seed=103)
        xu_bound = 1.5 * math.sqrt(6.0 / (64 + 64))
        xu_pt = xu.to_torch()
        self.assertLessEqual(float(xu_pt.abs().max().item()), xu_bound + 1e-5)
        self.assertAlmostEqual(float(xu_pt.std().item()), 1.5 * math.sqrt(2.0 / 128.0), delta=0.04)

        xn = fire.empty([64, 64], dtype=fire.float32)
        finit.xavier_normal_(xn, gain=1.2, seed=104)
        self.assertAlmostEqual(float(xn.to_torch().std().item()), 1.2 * math.sqrt(2.0 / 128.0), delta=0.04)

        ku = fire.empty([64, 32], dtype=fire.float32)
        finit.kaiming_uniform_(ku, a=0.2, mode="fan_in", nonlinearity="leaky_relu", seed=105)
        k_gain = tinit.calculate_gain("leaky_relu", 0.2)
        ku_bound = math.sqrt(3.0) * (k_gain / math.sqrt(32.0))
        self.assertLessEqual(float(ku.to_torch().abs().max().item()), ku_bound + 1e-5)

        kn = fire.empty([64, 32], dtype=fire.float32)
        finit.kaiming_normal_(kn, a=0.0, mode="fan_out", nonlinearity="relu", seed=106)
        self.assertAlmostEqual(float(kn.to_torch().std().item()), math.sqrt(2.0 / 64.0), delta=0.04)

        tn = fire.empty([3000], dtype=fire.float32)
        finit.trunc_normal_(tn, mean=0.5, std=1.0, a=-1.0, b=2.0, seed=107)
        tn_pt = tn.to_torch()
        self.assertTrue(bool(torch.isfinite(tn_pt).all().item()))
        self.assertGreaterEqual(float(tn_pt.min().item()), -1.0 - 1e-5)
        self.assertLessEqual(float(tn_pt.max().item()), 2.0 + 1e-5)

        for sh, gain in (([8, 4], 1.0), ([5, 5], 1.5), ([4, 8], 2.0), ([4, 2, 3, 3], 1.25)):
            om = fire.empty(sh, dtype=fire.float32)
            finit.orthogonal_(om, gain=gain, seed=108)
            mat = om.to_torch().reshape(sh[0], -1)
            rows, cols = mat.shape
            gram = mat @ mat.T if rows <= cols else mat.T @ mat
            torch.testing.assert_close(
                gram, (gain * gain) * torch.eye(min(rows, cols)), rtol=1e-4, atol=1e-4
            )

        sp = fire.empty([20, 10], dtype=fire.float32)
        finit.sparse_(sp, sparsity=0.4, std=0.2, seed=109)
        sp_pt = sp.to_torch()
        self.assertTrue(bool(torch.isfinite(sp_pt).all().item()))
        expected_zeros_per_col = int(math.ceil(0.4 * 20))
        for c in range(10):
            self.assertEqual(int((sp_pt[:, c] == 0.0).sum().item()), expected_zeros_per_col)

        # 6. Standard submodule imports: fire.utils.data, F, lr_scheduler, AF, cuda/rocm/igpu/backends.mps
        self.assertIs(FF, fire.nn.functional)
        self.assertIs(flrs, sys.modules["fire.optim.lr_scheduler"])
        self.assertIs(FAF, fire.autograd.functional)
        self.assertIs(fcuda, sys.modules["fire.cuda"])
        self.assertIs(frocm, sys.modules["fire.rocm"])
        self.assertIs(figpu, sys.modules["fire.igpu"])
        self.assertIs(fmps, sys.modules["fire.backends.mps"])
        self.assertFalse(fmps.is_available())
        self.assertEqual(fcuda.kernel_catalog_count(), 80)
        self.assertEqual(frocm.kernel_catalog_count(), 80)
        self.assertIsInstance(fcuda.is_available(), bool)
        self.assertIsInstance(frocm.is_available(), bool)
        self.assertIsInstance(figpu.is_available(), bool)
        self.assertGreaterEqual(fcuda.device_count(), 0)
        self.assertGreaterEqual(frocm.device_count(), 0)
        self.assertGreaterEqual(fcuda.memory_allocated(), 0)
        self.assertGreaterEqual(frocm.memory_allocated(), 0)

        # fire.utils.data parity vs torch.utils.data
        ds_x_t = det_sin([8, 3], 15.0, 1.0)
        ds_y_t = torch.arange(8, dtype=torch.int64)
        ds_f = TensorDataset(fire.from_torch(ds_x_t), fire.from_torch(ds_y_t))
        ds_t = tud.TensorDataset(ds_x_t, ds_y_t)
        sub_f = Subset(ds_f, [1, 3, 5, 7])
        sub_t = tud.Subset(ds_t, [1, 3, 5, 7])
        self.assertEqual(len(sub_f), len(sub_t))
        cat_f = ConcatDataset([sub_f, Subset(ds_f, [0, 2])])
        cat_t = tud.ConcatDataset([sub_t, tud.Subset(ds_t, [0, 2])])
        self.assertEqual(len(cat_f), len(cat_t))
        for (bx_f, by_f), (bx_t, by_t) in zip(
            DataLoader(cat_f, batch_size=3, shuffle=False),
            tud.DataLoader(cat_t, batch_size=3, shuffle=False),
        ):
            self._close(bx_f, bx_t, tol=1e-6)
            self._close(by_f, by_t, tol=1e-6)

        parts = random_split(ds_f, [3, 5], generator=fire.Generator(7))
        self.assertEqual([len(p) for p in parts], [3, 5])
        seen_idx = sorted(int(parts[0][i][1].item()) for i in range(3)) + sorted(
            int(parts[1][i][1].item()) for i in range(5)
        )
        self.assertEqual(sorted(seen_idx), list(range(8)))

        coll_f = default_collate(
            [{"x": fire.tensor([1.0, 2.0]), "k": 10}, {"x": fire.tensor([3.0, 4.0]), "k": 20}]
        )
        coll_t = tud.default_collate(
            [{"x": torch.tensor([1.0, 2.0]), "k": 10}, {"x": torch.tensor([3.0, 4.0]), "k": 20}]
        )
        self._close(coll_f["x"], coll_t["x"], tol=1e-6)
        self._close(coll_f["k"], coll_t["k"], tol=1e-6)

    # ------------------------------------------------------------------
    # 2A. Group 28: Inverse Hyperbolics, Reductions & Array Ops
    # ------------------------------------------------------------------

    def test_group28a_math_reductions_and_array_ops_parity(self) -> None:
        # 1. acosh/arccosh, asinh/arcsinh, atanh/arctanh (real f32 + complex64, fwd + bwd)
        x_acosh = 1.35 + det_sin([2, 3], 21.0, 0.6).abs()
        x_asinh = det_sin([2, 3], 22.0, 1.8)
        x_atanh = det_sin([2, 3], 23.0, 0.75)

        for fn_f, fn_t, x_t in [
            (fire.acosh, torch.acosh, x_acosh),
            (fire.arccosh, torch.arccosh, x_acosh),
            (lambda a: a.acosh(), lambda a: a.acosh(), x_acosh),
            (fire.asinh, torch.asinh, x_asinh),
            (fire.arcsinh, torch.arcsinh, x_asinh),
            (lambda a: a.asinh(), lambda a: a.asinh(), x_asinh),
            (fire.atanh, torch.atanh, x_atanh),
            (fire.arctanh, torch.arctanh, x_atanh),
            (lambda a: a.atanh(), lambda a: a.atanh(), x_atanh),
        ]:
            self._check_unary_fwd_bwd(fn_f, fn_t, x_t, tol=1e-4)

        zc_acosh = det_complex([2, 3], 24.0, 0.5) + torch.complex(torch.full((2, 3), 2.0), torch.zeros(2, 3))
        zc_asinh = det_complex([2, 3], 25.0, 0.8)
        zc_atanh = det_complex([2, 3], 26.0, 0.4)
        for fn_f, fn_t, z_t in [
            (fire.acosh, torch.acosh, zc_acosh),
            (fire.asinh, torch.asinh, zc_asinh),
            (fire.atanh, torch.atanh, zc_atanh),
        ]:
            self._check_unary_fwd_bwd(fn_f, fn_t, z_t, tol=1e-4)

        # 2. logsumexp (1D, 2D single-dim, 3D multi-dim, large-offset stability, fwd + bwd)
        self._check_unary_fwd_bwd(
            lambda a: fire.logsumexp(a, dim=0),
            lambda a: torch.logsumexp(a, dim=0),
            det_sin([6], 27.0, 2.0) + 40.0,
            tol=1e-4,
        )
        x3 = det_sin([2, 3, 4], 28.0, 1.5)
        for dims, kd in (((1,), False), ((0, 2), True), ((-1,), True)):
            self._check_unary_fwd_bwd(
                lambda a, d=dims, k=kd: fire.logsumexp(a, dim=d, keepdim=k),
                lambda a, d=dims, k=kd: torch.logsumexp(a, dim=d, keepdim=k),
                x3,
                tol=1e-4,
            )

        # 3. amax / amin / aminmax (multi-dim + tie-splitting backward!)
        ties = torch.tensor(
            [[3.0, 1.0, 3.0, 1.0], [2.0, 2.0, 2.0, 0.5]], dtype=torch.float32
        )
        for dims, kd in ((1, False), (1, True), (None, False)):
            self._check_unary_fwd_bwd(
                lambda a, d=dims, k=kd: fire.amax(a, dim=d, keepdim=k) if d is not None else fire.amax(a),
                lambda a, d=dims, k=kd: torch.amax(a, dim=d, keepdim=k) if d is not None else torch.amax(a),
                ties,
                tol=1e-5,
            )
            self._check_unary_fwd_bwd(
                lambda a, d=dims, k=kd: fire.amin(a, dim=d, keepdim=k) if d is not None else fire.amin(a),
                lambda a, d=dims, k=kd: torch.amin(a, dim=d, keepdim=k) if d is not None else torch.amin(a),
                ties,
                tol=1e-5,
            )
        self._check_unary_fwd_bwd(
            lambda a: fire.amax(a, dim=(0, 2), keepdim=False),
            lambda a: torch.amax(a, dim=(0, 2), keepdim=False),
            x3,
            tol=1e-5,
        )
        self._check_unary_fwd_bwd(
            lambda a: fire.amin(a, dim=(1, 2), keepdim=True),
            lambda a: torch.amin(a, dim=(1, 2), keepdim=True),
            x3,
            tol=1e-5,
        )

        for dim_opt, kd in ((1, False), (1, True), (None, False)):
            xt = ties.clone().requires_grad_(True)
            xf = fire.from_torch(ties, requires_grad=True)
            rt = torch.aminmax(xt, dim=dim_opt, keepdim=kd) if dim_opt is not None else torch.aminmax(xt)
            rf = fire.aminmax(xf, dim=dim_opt, keepdim=kd) if dim_opt is not None else fire.aminmax(xf)
            self._close(rf.min, rt.min, tol=1e-5)
            self._close(rf.max, rt.max, tol=1e-5)
            (w_loss_t(rt.min) + 0.5 * w_loss_t(rt.max)).backward()
            (w_loss_f(rf.min) + 0.5 * w_loss_f(rf.max)).backward()
            self._close(xf.grad, xt.grad, tol=1e-5)

        # 4. prod: 0 zeros, 1 zero, and 2 zeros backward (dim & global)
        prod_mat = torch.tensor(
            [
                [1.5, -2.0, 0.5, 3.0],
                [2.0, 0.0, -3.0, 4.0],
                [0.0, 5.0, 0.0, -2.0],
            ],
            dtype=torch.float32,
        )
        for kd in (False, True):
            self._check_unary_fwd_bwd(
                lambda a, k=kd: fire.prod(a, dim=1, keepdim=k),
                lambda a, k=kd: torch.prod(a, dim=1, keepdim=k),
                prod_mat,
                tol=1e-4,
            )
        for row_idx in range(3):
            row = prod_mat[row_idx]
            self._check_unary_fwd_bwd(fire.prod, torch.prod, row, tol=1e-4)

        # 5. count_nonzero, argwhere, fliplr, flipud, broadcast_to, broadcast_shapes
        nz_t = torch.tensor([[0.0, 1.5, 0.0], [-2.0, 0.0, 3.0]], dtype=torch.float32)
        nz_f = fire.from_torch(nz_t)
        self._close(fire.count_nonzero(nz_f), torch.count_nonzero(nz_t), tol=1e-6)
        self._close(fire.count_nonzero(nz_f, dim=0), torch.count_nonzero(nz_t, dim=0), tol=1e-6)
        self._close(fire.count_nonzero(nz_f, dim=1), torch.count_nonzero(nz_t, dim=1), tol=1e-6)
        self._close(fire.argwhere(nz_f), torch.argwhere(nz_t), tol=1e-6)

        self._check_unary_fwd_bwd(fire.fliplr, torch.fliplr, det_sin([2, 4, 3], 29.0, 1.0), tol=1e-6)
        self._check_unary_fwd_bwd(fire.flipud, torch.flipud, det_sin([3, 4], 30.0, 1.0), tol=1e-6)
        self._check_unary_fwd_bwd(
            lambda a: fire.broadcast_to(a, (2, 3, 4)),
            lambda a: torch.broadcast_to(a, (2, 3, 4)),
            det_sin([1, 3, 1], 31.0, 1.0),
            tol=1e-5,
        )
        self.assertEqual(
            tuple(fire.broadcast_shapes((2, 1, 4), (3, 1), (1,))),
            tuple(torch.broadcast_shapes((2, 1, 4), (3, 1), (1,))),
        )
        with self.assertRaises(FireError):
            fire.broadcast_shapes((2, 3), (2, 4))

    # ------------------------------------------------------------------
    # 2B. Group 28: Fused Arithmetic, BLAS, Cross, Calculus & Linalg
    # ------------------------------------------------------------------

    def test_group28b_algebra_calculus_and_linalg_ops_parity(self) -> None:
        # 1. addcmul & addcdiv (broadcasted fwd + bwd for all 3 inputs)
        inp_t = det_sin([2, 1, 4], 40.0, 0.8)
        t1_t = det_sin([1, 3, 4], 41.0, 0.9)
        t2_t = 1.5 + det_sin([2, 3, 1], 42.0, 0.4).abs()
        for name, fn_f, fn_t, val in [
            ("addcmul", fire.addcmul, torch.addcmul, -0.75),
            ("addcdiv", fire.addcdiv, torch.addcdiv, 1.25),
        ]:
            with self.subTest(op=name):
                ai, a1, a2 = (
                    inp_t.clone().requires_grad_(True),
                    t1_t.clone().requires_grad_(True),
                    t2_t.clone().requires_grad_(True),
                )
                bi, b1, b2 = (
                    fire.from_torch(inp_t, requires_grad=True),
                    fire.from_torch(t1_t, requires_grad=True),
                    fire.from_torch(t2_t, requires_grad=True),
                )
                ot = fn_t(ai, a1, a2, value=val)
                of = fn_f(bi, b1, b2, value=val)
                self._close(of, ot, tol=1e-4)
                w_loss_t(ot).backward()
                w_loss_f(of).backward()
                self._close(bi.grad, ai.grad, tol=1e-4)
                self._close(b1.grad, a1.grad, tol=1e-4)
                self._close(b2.grad, a2.grad, tol=1e-4)

        # 2. addmv (standard + beta=0 NaN guard)
        mv_in = det_sin([3], 43.0, 0.9)
        mv_mat = det_sin([3, 4], 44.0, 0.8)
        mv_vec = det_sin([4], 45.0, 0.7)
        for label, inp_src, beta, alpha in [
            ("std", mv_in, 0.7, 1.3),
            ("beta0_nan", torch.full((3,), float("nan"), dtype=torch.float32), 0.0, 1.5),
        ]:
            with self.subTest(addmv=label):
                ai, am, av = (
                    inp_src.clone().requires_grad_(True),
                    mv_mat.clone().requires_grad_(True),
                    mv_vec.clone().requires_grad_(True),
                )
                bi, bm, bv = (
                    fire.from_torch(inp_src, requires_grad=True),
                    fire.from_torch(mv_mat, requires_grad=True),
                    fire.from_torch(mv_vec, requires_grad=True),
                )
                ot = torch.addmv(ai, am, av, beta=beta, alpha=alpha)
                of = fire.addmv(bi, bm, bv, beta=beta, alpha=alpha)
                self._close(of, ot, tol=1e-4)
                w_loss_t(ot).backward()
                w_loss_f(of).backward()
                self._close(bi.grad, ai.grad, tol=1e-4)
                self._close(bm.grad, am.grad, tol=1e-4)
                self._close(bv.grad, av.grad, tol=1e-4)

        # 3. addbmm (standard + beta=0 NaN guard)
        bm_in = det_sin([2, 3], 46.0, 0.6)
        bm_1 = det_sin([4, 2, 5], 47.0, 0.7)
        bm_2 = det_sin([4, 5, 3], 48.0, 0.8)
        for label, inp_src, beta, alpha in [
            ("std", bm_in, 0.5, 1.2),
            ("beta0_nan", torch.full((2, 3), float("nan"), dtype=torch.float32), 0.0, 0.8),
        ]:
            with self.subTest(addbmm=label):
                ai, a1, a2 = (
                    inp_src.clone().requires_grad_(True),
                    bm_1.clone().requires_grad_(True),
                    bm_2.clone().requires_grad_(True),
                )
                bi, b1, b2 = (
                    fire.from_torch(inp_src, requires_grad=True),
                    fire.from_torch(bm_1, requires_grad=True),
                    fire.from_torch(bm_2, requires_grad=True),
                )
                ot = torch.addbmm(ai, a1, a2, beta=beta, alpha=alpha)
                of = fire.addbmm(bi, b1, b2, beta=beta, alpha=alpha)
                self._close(of, ot, tol=1e-4)
                w_loss_t(ot).backward()
                w_loss_f(of).backward()
                self._close(bi.grad, ai.grad, tol=1e-4)
                self._close(b1.grad, a1.grad, tol=1e-4)
                self._close(b2.grad, a2.grad, tol=1e-4)

        # 4. cross & fire.linalg.cross (real f32 + complex64, fwd + bwd)
        ca_t, cb_t = det_sin([2, 3, 4], 49.0, 0.9), det_sin([2, 3, 4], 50.0, 0.8)
        for fn_f in (fire.cross, fire.linalg.cross):
            at, bt = ca_t.clone().requires_grad_(True), cb_t.clone().requires_grad_(True)
            af, bf = fire.from_torch(ca_t, requires_grad=True), fire.from_torch(cb_t, requires_grad=True)
            ot = torch.linalg.cross(at, bt, dim=1)
            of = fn_f(af, bf, dim=1)
            self._close(of, ot, tol=1e-4)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(af.grad, at.grad, tol=1e-4)
            self._close(bf.grad, bt.grad, tol=1e-4)

        zca_t, zcb_t = det_complex([2, 3], 51.0, 0.7), det_complex([2, 3], 52.0, 0.6)
        zat, zbt = zca_t.clone().requires_grad_(True), zcb_t.clone().requires_grad_(True)
        zaf, zbf = fire.from_torch(zca_t, requires_grad=True), fire.from_torch(zcb_t, requires_grad=True)
        zot = torch.linalg.cross(zat, zbt, dim=-1)
        zof = fire.linalg.cross(zaf, zbf, dim=-1)
        self._close(zof, zot, tol=1e-4)
        w_loss_complex_t(zot).backward()
        w_loss_complex_f(zof).backward()
        self._close(zaf.grad, zat.grad, tol=1e-4)
        self._close(zbf.grad, zbt.grad, tol=1e-4)

        # 5. combinations (with & without replacement)
        cvec_t = torch.tensor([1.0, 2.5, -3.0, 4.0], dtype=torch.float32)
        cvec_f = fire.from_torch(cvec_t)
        for r, rep in ((2, False), (2, True), (3, False), (3, True)):
            self._close(
                fire.combinations(cvec_f, r=r, with_replacement=rep),
                torch.combinations(cvec_t, r=r, with_replacement=rep),
                tol=1e-6,
            )

        # 6. gradient (edge_order=1 and 2, uniform & per-axis spacing, dim subset)
        g2d_t = det_sin([4, 5], 53.0, 1.2)
        g2d_f = fire.from_torch(g2d_t)
        for eo in (1, 2):
            outs_f = fire.gradient(g2d_f, spacing=(0.5, 2.0), edge_order=eo)
            outs_t = torch.gradient(g2d_t, spacing=(0.5, 2.0), edge_order=eo)
            self.assertEqual(len(outs_f), len(outs_t))
            for of_i, ot_i in zip(outs_f, outs_t):
                self._close(of_i, ot_i, tol=1e-4)
            outs_dim_f = fire.gradient(g2d_f, spacing=0.25, dim=1, edge_order=eo)
            outs_dim_t = torch.gradient(g2d_t, spacing=0.25, dim=1, edge_order=eo)
            self._close(outs_dim_f[0], outs_dim_t[0], tol=1e-4)

        # 7. histogramdd (counts + density, interior points away from bin boundaries)
        pts_t = torch.tensor(
            [
                [0.12, -0.78], [0.18, -0.22], [0.45, 0.15], [0.52, 0.72],
                [0.82, -0.65], [0.88, 0.35], [0.41, -0.11], [0.77, 0.85],
            ],
            dtype=torch.float32,
        )
        pts_f = fire.from_torch(pts_t)
        for dens in (False, True):
            hf, ef = fire.histogramdd(pts_f, bins=[3, 4], range=[0.0, 1.0, -1.0, 1.0], density=dens)
            ht, et = torch.histogramdd(pts_t, bins=[3, 4], range=[0.0, 1.0, -1.0, 1.0], density=dens)
            self._close(hf, ht, tol=1e-4)
            self.assertEqual(len(ef), len(et))
            for e_fi, e_ti in zip(ef, et):
                self._close(e_fi, e_ti, tol=1e-5)

        # 8. cholesky_inverse (lower & upper + backward)
        m_raw = det_sin([2, 3, 3], 54.0, 0.5)
        spd = m_raw @ m_raw.mT + 2.0 * torch.eye(3).unsqueeze(0)
        chol_l = torch.linalg.cholesky(spd)
        chol_u = chol_l.mT.contiguous()
        for upper, fac in ((False, chol_l), (True, chol_u)):
            self._check_unary_fwd_bwd(
                lambda a, u=upper: fire.cholesky_inverse(a, upper=u),
                lambda a, u=upper: torch.cholesky_inverse(a, upper=u),
                fac,
                tol=1e-4,
            )

        # 9. lu_unpack (full & partial flags, unbatched + batched)
        # Note: Python `fire.lu_unpack` intentionally returns `None` for skipped outputs
        # (`unpack_pivots=False` -> `P is None`; `unpack_data=False` -> `L is None, U is None`),
        # whereas the `/eval` JSON surface normalizes skipped outputs to `{"shape": [0], "values": []}`
        # matching PyTorch ATen's 0-element `[0]` sentinel tensors.
        for lu_src in (
            det_sin([4, 4], 55.0, 0.9) + 2.0 * torch.eye(4),
            det_sin([2, 3, 3], 56.0, 0.9) + 2.0 * torch.eye(3).unsqueeze(0),
        ):
            lu_d_t, lu_p_t = torch.linalg.lu_factor(lu_src)
            lu_d_f, lu_p_f = fire.from_torch(lu_d_t), fire.from_torch(lu_p_t)
            pf, lf, uf = fire.lu_unpack(lu_d_f, lu_p_f, unpack_data=True, unpack_pivots=True)
            pt, lt, ut = torch.lu_unpack(lu_d_t, lu_p_t, unpack_data=True, unpack_pivots=True)
            self._close(pf, pt, tol=1e-5)
            self._close(lf, lt, tol=1e-5)
            self._close(uf, ut, tol=1e-5)
            self._close(pf @ lf @ uf, lu_src, tol=1e-4)

            p_none, l2, u2 = fire.lu_unpack(lu_d_f, lu_p_f, unpack_data=True, unpack_pivots=False)
            self.assertIsNone(p_none)
            self._close(l2, lt, tol=1e-5)
            self._close(u2, ut, tol=1e-5)

            p3, l_none, u_none = fire.lu_unpack(lu_d_f, lu_p_f, unpack_data=False, unpack_pivots=True)
            self._close(p3, pt, tol=1e-5)
            self.assertIsNone(l_none)
            self.assertIsNone(u_none)

        # 10. fire.linalg.polar (square [3, 3] and tall [5, 3], fwd + bwd; `.U`, `.H`, and `.P` alias)
        pol_sq = torch.eye(3) * 2.5 + det_sin([3, 3], 57.0, 0.4)
        pol_tall = torch.eye(5, 3) * 2.5 + det_sin([5, 3], 58.0, 0.35)
        for label, a_t in (("square", pol_sq), ("tall", pol_tall)):
            with self.subTest(polar=label):
                at = a_t.clone().requires_grad_(True)
                af = fire.from_torch(a_t, requires_grad=True)
                res_t = torch.linalg.polar(at)
                res_f = fire.linalg.polar(af)
                ut, pt = res_t
                uf, pf = res_f
                self._close(res_f.U, res_t.U, tol=1e-4)
                self._close(res_f.H, res_t.H, tol=1e-4)
                self._close(res_f.P, res_t.H, tol=1e-4)
                self._close(uf, ut, tol=1e-4)
                self._close(pf, pt, tol=1e-4)
                self._close(uf @ pf, a_t, tol=1e-4)
                self._close(uf.transpose(-2, -1) @ uf, torch.eye(a_t.shape[1]), tol=1e-4)
                (w_loss_t(ut) + 0.5 * w_loss_t(pt)).backward()
                (w_loss_f(uf) + 0.5 * w_loss_f(pf)).backward()
                self._close(af.grad, at.grad, tol=1e-3)

    # ------------------------------------------------------------------
    # 2C. Group 28: In-Place *_ Ops, Autograd Version Tracking & Tensor Aliases
    # ------------------------------------------------------------------

    def test_group28c_inplace_ops_version_tracking_and_tensor_aliases_parity(self) -> None:
        # 1. In-place binary & scalar ops (add_, sub_, mul_, div_, pow_)
        x0 = torch.tensor([[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]], dtype=torch.float32)
        y0 = torch.tensor([[0.5, 1.0, 2.0]], dtype=torch.float32)  # broadcast into target
        for op_name, fn_f, fn_t in [
            ("add_t", lambda a: a.add_(fire.from_torch(y0), alpha=2.0), lambda a: a.add_(y0, alpha=2.0)),
            ("add_s", lambda a: a.add_(1.25), lambda a: a.add_(1.25)),
            ("sub_t", lambda a: a.sub_(fire.from_torch(y0), alpha=0.5), lambda a: a.sub_(y0, alpha=0.5)),
            ("sub_s", lambda a: a.sub_(0.75), lambda a: a.sub_(0.75)),
            ("mul_t", lambda a: a.mul_(fire.from_torch(y0)), lambda a: a.mul_(y0)),
            ("mul_s", lambda a: a.mul_(2.0), lambda a: a.mul_(2.0)),
            ("div_t", lambda a: a.div_(fire.from_torch(y0)), lambda a: a.div_(y0)),
            ("div_s", lambda a: a.div_(2.0), lambda a: a.div_(2.0)),
            ("pow_t", lambda a: a.pow_(fire.from_torch(y0)), lambda a: a.pow_(y0)),
            ("pow_s", lambda a: a.pow_(2.0), lambda a: a.pow_(2.0)),
        ]:
            with self.subTest(inplace_bin=op_name):
                af, at = fire.from_torch(x0), x0.clone()
                ret = fn_f(af)
                self.assertIs(ret, af)
                fn_t(at)
                self._close(af, at, tol=1e-4)

        with self.assertRaises(FireError):
            fire.zeros([1, 3]).add_(fire.ones([2, 3]))

        # 2. In-place clamp_ / clamp_min_ / clamp_max_ / clip_
        xc = det_sin([2, 4], 60.0, 2.0)
        for label, fn_f, fn_t in [
            ("clamp_", lambda a: a.clamp_(-0.5, 0.5), lambda a: a.clamp_(-0.5, 0.5)),
            ("clamp_min_", lambda a: a.clamp_min_(0.0), lambda a: a.clamp_min_(0.0)),
            ("clamp_max_", lambda a: a.clamp_max_(0.25), lambda a: a.clamp_max_(0.25)),
            ("clip_", lambda a: a.clip_(-0.3, 0.3), lambda a: a.clip_(-0.3, 0.3)),
        ]:
            with self.subTest(inplace_clamp=label):
                af, at = fire.from_torch(xc), xc.clone()
                self.assertIs(fn_f(af), af)
                fn_t(at)
                self._close(af, at, tol=1e-5)

        # 3. In-place unary *_ ops
        u_gen = det_sin([2, 3], 61.0, 0.9)
        u_pos = 1.4 + det_sin([2, 3], 62.0, 0.4).abs()
        u_unit = det_sin([2, 3], 63.0, 0.7)
        unary_cases = [
            ("abs_", u_gen, lambda a: a.abs_()),
            ("neg_", u_gen, lambda a: a.neg_()),
            ("exp_", u_gen, lambda a: a.exp_()),
            ("sin_", u_gen, lambda a: a.sin_()),
            ("cos_", u_gen, lambda a: a.cos_()),
            ("tanh_", u_gen, lambda a: a.tanh_()),
            ("sigmoid_", u_gen, lambda a: a.sigmoid_()),
            ("relu_", u_gen, lambda a: a.relu_()),
            ("silu_", u_gen, lambda a: TF.silu(a, inplace=True)),
            ("gelu_", u_gen, lambda a: a.copy_(TF.gelu(a))),
            ("floor_", u_gen, lambda a: a.floor_()),
            ("ceil_", u_gen, lambda a: a.ceil_()),
            ("round_", u_gen, lambda a: a.round_()),
            ("trunc_", u_gen, lambda a: a.trunc_()),
            ("square_", u_gen, lambda a: a.square_()),
            ("erf_", u_gen, lambda a: a.erf_()),
            ("erfc_", u_gen, lambda a: a.erfc_()),
            ("expm1_", u_gen, lambda a: a.expm1_()),
            ("atan_", u_gen, lambda a: a.atan_()),
            ("sinh_", u_gen, lambda a: a.sinh_()),
            ("cosh_", u_gen, lambda a: a.cosh_()),
            ("asinh_", u_gen, lambda a: a.asinh_()),
            ("sign_", u_gen, lambda a: a.sign_()),
            ("log_", u_pos, lambda a: a.log_()),
            ("sqrt_", u_pos, lambda a: a.sqrt_()),
            ("rsqrt_", u_pos, lambda a: a.rsqrt_()),
            ("reciprocal_", u_pos, lambda a: a.reciprocal_()),
            ("log1p_", u_pos, lambda a: a.log1p_()),
            ("acosh_", u_pos, lambda a: a.acosh_()),
            ("asin_", u_unit, lambda a: a.asin_()),
            ("acos_", u_unit, lambda a: a.acos_()),
            ("atanh_", u_unit, lambda a: a.atanh_()),
        ]
        for op_name, src, fn_t in unary_cases:
            with self.subTest(inplace_unary=op_name):
                af, at = fire.from_torch(src), src.clone()
                ret = getattr(af, op_name)()
                self.assertIs(ret, af)
                fn_t(at)
                self._close(af, at, tol=1e-4)

        # 4. addcmul_, addcdiv_, fill_diagonal_ (wrap & nowrap), index_put_ (overwrite & accumulate)
        t1 = det_sin([2, 3], 64.0, 0.8)
        t2 = 1.2 + det_sin([2, 3], 65.0, 0.3).abs()
        af1, at1 = fire.from_torch(x0), x0.clone()
        self.assertIs(af1.addcmul_(fire.from_torch(t1), fire.from_torch(t2), value=0.75), af1)
        at1.addcmul_(t1, t2, value=0.75)
        self._close(af1, at1, tol=1e-4)

        af2, at2 = fire.from_torch(x0), x0.clone()
        self.assertIs(af2.addcdiv_(fire.from_torch(t1), fire.from_torch(t2), value=-0.5), af2)
        at2.addcdiv_(t1, t2, value=-0.5)
        self._close(af2, at2, tol=1e-4)

        for sh, wrap in (([4, 4], False), ([5, 3], False), ([5, 3], True), ([2, 2, 2], False)):
            af, at = fire.zeros(sh), torch.zeros(sh)
            self.assertIs(af.fill_diagonal_(9.5, wrap=wrap), af)
            at.fill_diagonal_(9.5, wrap=wrap)
            self._close(af, at, tol=1e-6)

        idx0 = torch.tensor([0, 1, 0], dtype=torch.int64)
        idx1 = torch.tensor([1, 2, 1], dtype=torch.int64)
        vals = torch.tensor([2.0, 5.0, 3.0], dtype=torch.float32)
        for acc in (False, True):
            af, at = fire.ones([2, 3]), torch.ones(2, 3)
            self.assertIs(
                af.index_put_((fire.from_torch(idx0), fire.from_torch(idx1)), fire.from_torch(vals), accumulate=acc),
                af,
            )
            at.index_put_((idx0, idx1), vals, accumulate=acc)
            self._close(af, at, tol=1e-6)

        with self.assertRaises(FireError):
            fire.zeros([2, 2]).index_put_((fire.tensor([5], dtype=fire.int64),), fire.ones([1, 2]))

        # 5. Stochastic in-place fills
        sb = fire.empty([2000], dtype=fire.float32)
        self.assertIs(sb.bernoulli_(0.3), sb)
        sb_pt = sb.to_torch()
        self.assertTrue(bool(((sb_pt == 0.0) | (sb_pt == 1.0)).all().item()))
        self.assertAlmostEqual(float(sb_pt.mean().item()), 0.3, delta=0.06)

        se = fire.empty([2000], dtype=fire.float32)
        self.assertIs(se.exponential_(2.0), se)
        se_pt = se.to_torch()
        self.assertTrue(bool((se_pt > 0.0).all().item()))
        self.assertAlmostEqual(float(se_pt.mean().item()), 0.5, delta=0.08)

        sc = fire.empty([2000], dtype=fire.float32)
        self.assertIs(sc.cauchy_(1.0, 0.5), sc)
        sc_pt = sc.to_torch()
        self.assertTrue(bool(torch.isfinite(sc_pt).all().item()))
        self.assertAlmostEqual(float(sc_pt.median().item()), 1.0, delta=0.15)

        sln = fire.empty([2000], dtype=fire.float32)
        self.assertIs(sln.log_normal_(0.0, 0.5), sln)
        sln_pt = sln.to_torch()
        self.assertTrue(bool((sln_pt > 0.0).all().item()))
        self.assertAlmostEqual(float(sln_pt.log().mean().item()), 0.0, delta=0.08)

        sg = fire.empty([2000], dtype=fire.float32)
        self.assertIs(sg.geometric_(0.4), sg)
        sg_pt = sg.to_torch()
        self.assertTrue(bool((sg_pt >= 1.0).all().item()))
        self.assertAlmostEqual(float(sg_pt.mean().item()), 2.5, delta=0.25)

        sr = fire.empty([500], dtype=fire.int64)
        self.assertIs(sr.random_(3, 10), sr)
        sr_pt = sr.to_torch()
        self.assertGreaterEqual(int(sr_pt.min().item()), 3)
        self.assertLess(int(sr_pt.max().item()), 10)

        # 6. Autograd leaf requires_grad=True rejection, non-leaf version bump, detach_
        leaf = fire.tensor([1.0, 2.0, 3.0], dtype=fire.float32, requires_grad=True)
        self.assertTrue(leaf.is_leaf)
        self.assertIsNone(leaf.grad_fn)
        with self.assertRaises(FireError):
            leaf.add_(1.0)

        non_leaf = leaf * 2.0
        self.assertFalse(non_leaf.is_leaf)
        self.assertIsNotNone(non_leaf.grad_fn)
        v0 = non_leaf.storage_version
        non_leaf.add_(1.0)
        self.assertGreater(non_leaf.storage_version, v0)
        self._close(non_leaf, torch.tensor([3.0, 5.0, 7.0]), tol=1e-6)

        v_leaf0 = leaf.storage_version
        with fire.no_grad():
            leaf.add_(1.0)
        self.assertGreater(leaf.storage_version, v_leaf0)

        det_target = leaf * 3.0
        self.assertTrue(det_target.requires_grad)
        self.assertIs(det_target.detach_(), det_target)
        self.assertFalse(det_target.requires_grad)
        self.assertTrue(det_target.is_leaf)
        self.assertIsNone(det_target.grad_fn)

        # 7. Missing Tensor.* methods & top-level aliases
        base = fire.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=fire.float32, requires_grad=True)
        self.assertEqual(base.dim(), 2)
        self.assertEqual(base.numel, 6)
        self.assertEqual(base.numel(), 6)
        self.assertEqual(base.nelement(), 6)
        self.assertEqual(base.element_size(), 4)
        self.assertEqual(base.nbytes, 24)
        self.assertTrue(base.is_cpu)
        self.assertFalse(base.data.requires_grad)
        self._close(base.data, torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), tol=1e-6)
        upd_t = fire.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]], dtype=fire.float32)
        base.data = upd_t
        self._close(base.data, torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]), tol=1e-6)
        base.data = fire.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=fire.float32)

        # In-place arithmetic dunders (+=, -=, *=, /=)
        dund_f = fire.tensor([2.0, 4.0, 6.0], dtype=fire.float32)
        dund_f += 2.0
        dund_f *= 0.5
        self._close(dund_f, torch.tensor([2.0, 3.0, 4.0]), tol=1e-6)

        self._close(base.new_zeros((2, 2)), torch.zeros(2, 2), tol=1e-6)
        self._close(base.new_ones((2, 2)), torch.ones(2, 2), tol=1e-6)
        self.assertEqual(base.new_empty((3, 2)).shape, (3, 2))
        self._close(base.new_full((2, 2), 7.5), torch.full((2, 2), 7.5), tol=1e-6)
        self._close(base.new_tensor([[1, 2], [3, 4]]), torch.tensor([[1.0, 2.0], [3.0, 4.0]]), tol=1e-6)

        other_sh = fire.zeros([2, 3])
        row_f = fire.tensor([[1.0, 2.0, 3.0]])
        self._close(row_f.expand_as(other_sh), torch.tensor([[1.0, 2.0, 3.0]]).expand_as(torch.zeros(2, 3)), tol=1e-6)
        flat_f = fire.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self._close(flat_f.reshape_as(other_sh), torch.arange(1.0, 7.0).reshape(2, 3), tol=1e-6)
        self._close(flat_f.view_as(other_sh), torch.arange(1.0, 7.0).view(2, 3), tol=1e-6)

        self.assertIsInstance(base.type(), str)
        self.assertEqual(base.type(fire.float64).dtype, fire.float64)
        self.assertEqual(base.type_as(fire.zeros([1], dtype=fire.int64)).dtype, fire.int64)
        self.assertEqual(base.float().dtype, fire.float32)
        self.assertEqual(base.double().dtype, fire.float64)
        self.assertEqual(base.half().dtype, fire.float16)
        self.assertEqual(base.bfloat16().dtype, fire.bfloat16)
        self.assertEqual(base.long().dtype, fire.int64)
        self.assertEqual(base.int().dtype, fire.int32)
        self.assertEqual(base.bool().dtype, fire.bool)

        z2_t = det_complex([2, 3], 66.0, 0.8)
        z3_t = det_complex([2, 3, 4], 67.0, 0.8)
        self._close(fire.from_torch(z2_t).H, z2_t.H, tol=1e-6)
        self._close(fire.from_torch(z3_t).mH, z3_t.mH, tol=1e-6)

        # Top-level constructors, predicates & comparison/math aliases
        self._close(fire.as_tensor([1.0, 2.0, 3.0]), torch.as_tensor([1.0, 2.0, 3.0]), tol=1e-6)
        self._close(fire.asarray([4.0, 5.0]), torch.asarray([4.0, 5.0]), tol=1e-6)
        raw_buf = bytearray(struct.pack("<4f", 1.5, -2.5, 3.25, 4.0))
        self._close(
            fire.frombuffer(raw_buf, dtype=fire.float32),
            torch.frombuffer(raw_buf, dtype=torch.float32),
            tol=1e-6,
        )
        self.assertTrue(fire.is_tensor(base))
        self.assertFalse(fire.is_tensor([1, 2, 3]))
        self.assertTrue(fire.is_nonzero(fire.tensor([1.0])))
        self.assertFalse(fire.is_nonzero(fire.tensor([0.0])))
        self.assertTrue(fire.is_same_size(base, other_sh))
        self.assertFalse(fire.is_same_size(base, flat_f))

        a_t = torch.tensor([7.0, -5.0, 3.0, 2.0], dtype=torch.float32)
        b_t = torch.tensor([2.0, 2.0, 3.0, 5.0], dtype=torch.float32)
        a_f, b_f = fire.from_torch(a_t), fire.from_torch(b_t)
        self._close(fire.concat([a_f, b_f], dim=0), torch.concat([a_t, b_t], dim=0), tol=1e-6)
        self._close(fire.clip(a_f, -2.0, 4.0), torch.clip(a_t, -2.0, 4.0), tol=1e-6)
        self._close(fire.divide(a_f, b_f), torch.divide(a_t, b_t), tol=1e-6)
        self._close(fire.floor_divide(a_f, b_f), torch.floor_divide(a_t, b_t), tol=1e-6)
        self._close(fire.true_divide(a_f, b_f), torch.true_divide(a_t, b_t), tol=1e-6)
        self._close(fire.greater(a_f, b_f), torch.greater(a_t, b_t), tol=1e-6)
        self._close(fire.greater_equal(a_f, b_f), torch.greater_equal(a_t, b_t), tol=1e-6)
        self._close(fire.less(a_f, b_f), torch.less(a_t, b_t), tol=1e-6)
        self._close(fire.less_equal(a_f, b_f), torch.less_equal(a_t, b_t), tol=1e-6)
        self._close(fire.not_equal(a_f, b_f), torch.not_equal(a_t, b_t), tol=1e-6)

    # ------------------------------------------------------------------
    # 3A. Group 29: nn.utils Fusion/Norms/skip_init & Lazy* Modules
    # ------------------------------------------------------------------

    def test_group29a_nn_utils_fusion_and_lazy_modules_parity(self) -> None:
        # 1. parameters_to_vector & vector_to_parameters
        ps_t = [det_sin([2, 3], 70.0), det_sin([4], 71.0), det_sin([2, 2], 72.0)]
        ps_f = [fire.from_torch(p) for p in ps_t]
        vf = fire.nn.utils.parameters_to_vector(ps_f)
        vt = tnn.utils.parameters_to_vector(ps_t)
        self._close(vf, vt, tol=1e-6)
        dst_t = [torch.zeros_like(p) for p in ps_t]
        dst_f = [fire.zeros_like(p) for p in ps_f]
        tnn.utils.vector_to_parameters(vt * 2.0 + 0.5, dst_t)
        fire.nn.utils.vector_to_parameters(vf * 2.0 + 0.5, dst_f)
        for df, dt in zip(dst_f, dst_t):
            self._close(df, dt, tol=1e-5)

        # 2. fuse_conv_bn_weights & fuse_conv_bn_eval (1D, 2D, 3D)
        for dims, conv_f_cls, bn_f_cls, conv_t_cls, bn_t_cls, x_sh in [
            (1, fire.nn.Conv1d, fire.nn.BatchNorm1d, tnn.Conv1d, tnn.BatchNorm1d, [2, 2, 6]),
            (2, fire.nn.Conv2d, fire.nn.BatchNorm2d, tnn.Conv2d, tnn.BatchNorm2d, [2, 2, 5, 5]),
            (3, fire.nn.Conv3d, fire.nn.BatchNorm3d, tnn.Conv3d, tnn.BatchNorm3d, [1, 2, 4, 4, 4]),
        ]:
            with self.subTest(fuse_conv_bn_dims=dims):
                cf, bnf = conv_f_cls(2, 3, kernel_size=2), bn_f_cls(3)
                ct, bnt = conv_t_cls(2, 3, kernel_size=2), bn_t_cls(3)
                with torch.no_grad():
                    ct.weight.copy_(det_sin(ct.weight.shape, 73.0 + dims, 0.5))
                    ct.bias.copy_(det_sin([3], 74.0 + dims, 0.3))
                    bnt.weight.copy_(1.0 + det_sin([3], 75.0 + dims, 0.2))
                    bnt.bias.copy_(det_sin([3], 76.0 + dims, 0.2))
                    bnt.running_mean.copy_(det_sin([3], 77.0 + dims, 0.4))
                    bnt.running_var.copy_(0.5 + det_sin([3], 78.0 + dims, 0.3).abs())
                copy_param(cf.weight, ct.weight)
                copy_param(cf.bias, ct.bias)
                copy_param(bnf.weight, bnt.weight)
                copy_param(bnf.bias, bnt.bias)
                copy_param(bnf.running_mean, bnt.running_mean)
                copy_param(bnf.running_var, bnt.running_var)
                cf.eval()
                bnf.eval()
                ct.eval()
                bnt.eval()

                fw_f, fb_f = fire.nn.utils.fuse_conv_bn_weights(
                    cf.weight, cf.bias, bnf.running_mean, bnf.running_var, bnf.eps, bnf.weight, bnf.bias
                )
                fw_t, fb_t = tfusion.fuse_conv_bn_weights(
                    ct.weight, ct.bias, bnt.running_mean, bnt.running_var, bnt.eps, bnt.weight, bnt.bias
                )
                self._close(fw_f, fw_t, tol=1e-5)
                self._close(fb_f, fb_t, tol=1e-5)

                fused_f = fire.nn.utils.fuse_conv_bn_eval(cf, bnf)
                fused_t = tfusion.fuse_conv_bn_eval(ct, bnt)
                xin_t = det_sin(x_sh, 79.0 + dims, 0.9)
                xin_f = fire.from_torch(xin_t)
                self._close(fused_f(xin_f), fused_t(xin_t), tol=1e-4)
                self._close(fused_f(xin_f), bnt(ct(xin_t)), tol=1e-4)

        # 3. fuse_linear_bn_weights & fuse_linear_bn_eval
        lf, lbn_f = fire.nn.Linear(5, 4), fire.nn.BatchNorm1d(4)
        lt, lbn_t = tnn.Linear(5, 4), tnn.BatchNorm1d(4)
        with torch.no_grad():
            lt.weight.copy_(det_sin([4, 5], 80.0, 0.6))
            lt.bias.copy_(det_sin([4], 81.0, 0.2))
            lbn_t.weight.copy_(1.0 + det_sin([4], 82.0, 0.2))
            lbn_t.bias.copy_(det_sin([4], 83.0, 0.2))
            lbn_t.running_mean.copy_(det_sin([4], 84.0, 0.3))
            lbn_t.running_var.copy_(0.6 + det_sin([4], 85.0, 0.25).abs())
        copy_param(lf.weight, lt.weight)
        copy_param(lf.bias, lt.bias)
        copy_param(lbn_f.weight, lbn_t.weight)
        copy_param(lbn_f.bias, lbn_t.bias)
        copy_param(lbn_f.running_mean, lbn_t.running_mean)
        copy_param(lbn_f.running_var, lbn_t.running_var)
        lf.eval()
        lbn_f.eval()
        lt.eval()
        lbn_t.eval()

        flw_f, flb_f = fire.nn.utils.fuse_linear_bn_weights(
            lf.weight, lf.bias, lbn_f.running_mean, lbn_f.running_var, lbn_f.eps, lbn_f.weight, lbn_f.bias
        )
        flw_t, flb_t = tfusion.fuse_linear_bn_weights(
            lt.weight, lt.bias, lbn_t.running_mean, lbn_t.running_var, lbn_t.eps, lbn_t.weight, lbn_t.bias
        )
        self._close(flw_f, flw_t, tol=1e-5)
        self._close(flb_f, flb_t, tol=1e-5)

        fused_lin_f = fire.nn.utils.fuse_linear_bn_eval(lf, lbn_f)
        fused_lin_t = tfusion.fuse_linear_bn_eval(lt, lbn_t)
        lx_t = det_sin([3, 5], 86.0, 1.0)
        self._close(fused_lin_f(fire.from_torch(lx_t)), fused_lin_t(lx_t), tol=1e-4)

        # 4. remove_weight_norm, remove_spectral_norm & skip_init
        x_lin_t = det_sin([2, 4], 87.0, 1.0)
        x_lin_f = fire.from_torch(x_lin_t)
        lin_wn = fire.nn.Linear(4, 3)
        copy_param(lin_wn.weight, det_sin([3, 4], 88.0, 0.7))
        copy_param(lin_wn.bias, det_sin([3], 89.0, 0.2))
        wn_mod = fire.nn.utils.weight_norm(lin_wn, dim=0)
        y_wn_before = wn_mod(x_lin_f).to_torch()
        plain_wn = fire.nn.utils.remove_weight_norm(wn_mod)
        self._close(plain_wn(x_lin_f), y_wn_before, tol=1e-5)

        lin_sn = fire.nn.Linear(4, 3)
        copy_param(lin_sn.weight, det_sin([3, 4], 90.0, 0.7))
        copy_param(lin_sn.bias, det_sin([3], 91.0, 0.2))
        sn_mod = fire.nn.utils.spectral_norm(lin_sn, n_power_iterations=2)
        sn_mod.eval()
        y_sn_before = sn_mod(x_lin_f).to_torch()
        plain_sn = fire.nn.utils.remove_spectral_norm(sn_mod)
        self._close(plain_sn(x_lin_f), y_sn_before, tol=1e-5)

        sk = fire.nn.utils.skip_init(fire.nn.Linear, 4, 3)
        self.assertIsInstance(sk, fire.nn.Linear)
        self.assertEqual(sk.weight.shape, (3, 4))
        self.assertEqual(sk.bias.shape, (3,))
        self.assertEqual(sk.weight.device, "cpu")

        # 5. LazyConvTranspose1d..3d & LazyInstanceNorm1d..3d (fwd + bwd + recursive load_state_dict)
        for dims, f_cls, t_cls, x_sh, out_c, kw in [
            (1, fire.nn.LazyConvTranspose1d, tnn.LazyConvTranspose1d, [1, 2, 5], 3, {"kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1}),
            (2, fire.nn.LazyConvTranspose2d, tnn.LazyConvTranspose2d, [1, 2, 4, 4], 3, {"kernel_size": 3, "stride": 2, "padding": 1, "output_padding": 1}),
            (3, fire.nn.LazyConvTranspose3d, tnn.LazyConvTranspose3d, [1, 2, 3, 3, 3], 2, {"kernel_size": 2, "stride": 1}),
        ]:
            with self.subTest(lazy_conv_t=dims):
                x_t = det_sin(x_sh, 92.0 + dims, 0.8)
                mf, mt = f_cls(out_c, **kw), t_cls(out_c, **kw)
                _ = mf(fire.from_torch(x_t))
                _ = mt(x_t)
                self.assertEqual(mf.in_channels, 2)
                copy_param(mf.weight, mt.weight)
                copy_param(mf.bias, mt.bias)
                xt, xf = x_t.clone().requires_grad_(True), fire.from_torch(x_t, requires_grad=True)
                ot, of = mt(xt), mf(xf)
                self._close(of, ot, tol=1e-4)
                w_loss_t(ot).backward()
                w_loss_f(of).backward()
                self._close(xf.grad, xt.grad, tol=1e-4)

        for dims, f_cls, t_cls, x_sh in [
            (1, fire.nn.LazyInstanceNorm1d, tnn.LazyInstanceNorm1d, [2, 3, 6]),
            (2, fire.nn.LazyInstanceNorm2d, tnn.LazyInstanceNorm2d, [2, 3, 4, 4]),
            (3, fire.nn.LazyInstanceNorm3d, tnn.LazyInstanceNorm3d, [2, 3, 3, 3, 3]),
        ]:
            with self.subTest(lazy_in=dims):
                x_t = det_sin(x_sh, 95.0 + dims, 1.0)
                mf, mt = f_cls(affine=True, track_running_stats=False), t_cls(affine=True, track_running_stats=False)
                _ = mf(fire.from_torch(x_t))
                _ = mt(x_t)
                self.assertEqual(mf.num_features, 3)
                with torch.no_grad():
                    mt.weight.copy_(1.0 + det_sin([3], 98.0 + dims, 0.3))
                    mt.bias.copy_(det_sin([3], 99.0 + dims, 0.25))
                copy_param(mf.weight, mt.weight)
                copy_param(mf.bias, mt.bias)
                xt, xf = x_t.clone().requires_grad_(True), fire.from_torch(x_t, requires_grad=True)
                ot, of = mt(xt), mf(xf)
                self._close(of, ot, tol=1e-4)
                w_loss_t(ot).backward()
                w_loss_f(of).backward()
                self._close(xf.grad, xt.grad, tol=1e-4)

        # Recursive load_state_dict auto-materialization across nested LazyConvTranspose* & LazyInstanceNorm*
        class _LazyWave12Net(fire.nn.Module):
            def __init__(self) -> None:
                self.up2 = fire.nn.LazyConvTranspose2d(3, kernel_size=2, stride=1)
                self.in2 = fire.nn.LazyInstanceNorm2d(affine=True)
                self.sub1 = fire.nn.Sequential(
                    fire.nn.LazyConvTranspose1d(2, kernel_size=2),
                    fire.nn.LazyInstanceNorm1d(affine=True),
                )
                self.sub3 = fire.nn.Sequential(
                    fire.nn.LazyConvTranspose3d(2, kernel_size=2),
                    fire.nn.LazyInstanceNorm3d(affine=True),
                )

            def forward(self, x2: fire.Tensor, x1: fire.Tensor, x3: fire.Tensor) -> tuple[fire.Tensor, fire.Tensor, fire.Tensor]:
                return (self.in2(self.up2(x2)), self.sub1(x1), self.sub3(x3))

        src_net, dst_net = _LazyWave12Net(), _LazyWave12Net()
        lx2 = fire.from_torch(det_sin([2, 2, 4, 4], 101.0, 0.9))
        lx1 = fire.from_torch(det_sin([2, 3, 5], 102.0, 0.9))
        lx3 = fire.from_torch(det_sin([2, 2, 3, 3, 3], 103.0, 0.9))
        ref_o2, ref_o1, ref_o3 = src_net(lx2, lx1, lx3)
        dst_net.load_state_dict(src_net.state_dict())
        got_o2, got_o1, got_o3 = dst_net(lx2, lx1, lx3)
        self._close(got_o2, ref_o2.to_torch(), tol=1e-5)
        self._close(got_o1, ref_o1.to_torch(), tol=1e-5)
        self._close(got_o3, ref_o3.to_torch(), tol=1e-5)

    # ------------------------------------------------------------------
    # 3B. Group 29: gradgradcheck, detect_anomaly, enable_grad & autograd.functional
    # ------------------------------------------------------------------

    def test_group29b_autograd_gradgradcheck_anomaly_and_functional_parity(self) -> None:
        # 1. fire.autograd.gradgradcheck (F64) + 1st/2nd-order gradient parity vs torch
        x64_t = det_sin([2, 3], 110.0, 0.8, dtype=torch.float64)
        t1_64 = det_sin([2, 3], 111.0, 0.7, dtype=torch.float64)
        t2_64 = det_sin([2, 3], 112.0, 0.6, dtype=torch.float64)

        gg_cases = [
            ("asinh", fire.asinh, torch.asinh, (x64_t,)),
            ("logsumexp", lambda a: fire.logsumexp(a, dim=-1), lambda a: torch.logsumexp(a, dim=-1), (x64_t,)),
            ("sin_sq", lambda a: fire.sin(a * a), lambda a: torch.sin(a * a), (x64_t,)),
            (
                "addcmul",
                lambda a, b, c: fire.addcmul(a, b, c, value=1.5),
                lambda a, b, c: torch.addcmul(a, b, c, value=1.5),
                (x64_t, t1_64, t2_64),
            ),
        ]
        for label, fn_f, fn_t, inps_t in gg_cases:
            with self.subTest(gradgradcheck=label):
                f_inps = tuple(fire.from_torch(t, requires_grad=True) for t in inps_t)
                t_inps = tuple(t.clone().requires_grad_(True) for t in inps_t)
                self.assertTrue(fire.autograd.gradgradcheck(fn_f, f_inps, eps=1e-6, atol=1e-4, rtol=1e-3))
                self.assertTrue(torch.autograd.gradgradcheck(fn_t, t_inps, eps=1e-6, atol=1e-4, rtol=1e-3))

                g1_f = fire.autograd.grad(fn_f(*f_inps).sum(), f_inps, create_graph=True)
                g1_t = torch.autograd.grad(fn_t(*t_inps).sum(), t_inps, create_graph=True)
                for gf, gt in zip(g1_f, g1_t):
                    self._close(gf, gt, tol=1e-6)
                g2_loss_f = sum((g * g).sum() for g in g1_f if g.requires_grad)
                g2_loss_t = sum((g * g).sum() for g in g1_t if g.requires_grad)
                g2_f = fire.autograd.grad(g2_loss_f, f_inps, allow_unused=True)
                g2_t = torch.autograd.grad(g2_loss_t, t_inps, allow_unused=True)
                for gf, gt in zip(g2_f, g2_t):
                    if gt is None:
                        self.assertIsNone(gf)
                    else:
                        self._close(gf, gt, tol=1e-5)

        # 2. detect_anomaly: catches NaN backward, passes clean backward
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaises((FireError, RuntimeError)):
                with fire.autograd.detect_anomaly():
                    x_nan = fire.tensor([0.0, 1.0], dtype=fire.float32, requires_grad=True)
                    (x_nan / x_nan).sum().backward()

            with fire.autograd.detect_anomaly():
                x_ok = fire.tensor([1.0, 2.0], dtype=fire.float32, requires_grad=True)
                (x_ok * x_ok).sum().backward()
                self._close(x_ok.grad, torch.tensor([2.0, 4.0]), tol=1e-6)

        # 3. enable_grad nested inside no_grad
        x_eg = fire.tensor([1.0, 2.0], dtype=fire.float32, requires_grad=True)
        self.assertTrue(fire.is_grad_enabled())
        with fire.no_grad():
            self.assertFalse(fire.is_grad_enabled())
            y_ng = x_eg * 2.0
            self.assertFalse(y_ng.requires_grad)
            with fire.enable_grad():
                self.assertTrue(fire.is_grad_enabled())
                y_en = x_eg * 3.0
                self.assertTrue(y_en.requires_grad)
                y_en.sum().backward()
            self.assertFalse(fire.is_grad_enabled())
        self.assertTrue(fire.is_grad_enabled())
        self._close(x_eg.grad, torch.tensor([3.0, 3.0]), tol=1e-6)

        # 4. fire.autograd.functional.{vjp, jvp, jacobian, hessian, vhp, hvp} vs torch.autograd.functional
        def _vec_t(t: torch.Tensor) -> torch.Tensor:
            return torch.stack([
                t[0] * t[0] + t[1] * t[2],
                torch.sin(t[1]) + t[2] * t[2],
                t[0] * t[2] - t[1],
            ])

        def _vec_f(t: fire.Tensor) -> fire.Tensor:
            return fire.stack([
                t[0] * t[0] + t[1] * t[2],
                fire.sin(t[1]) + t[2] * t[2],
                t[0] * t[2] - t[1],
            ])

        def _sc_t(t: torch.Tensor) -> torch.Tensor:
            return (t * t * t).sum() + 0.5 * (t[:-1] * t[1:]).sum()

        def _sc_f(t: fire.Tensor) -> fire.Tensor:
            return (t * t * t).sum() + 0.5 * (t[:-1] * t[1:]).sum()

        xv_t = torch.tensor([1.2, -0.7, 0.9], dtype=torch.float32)
        vv_t = torch.tensor([0.5, -1.1, 0.8], dtype=torch.float32)
        xv_f, vv_f = fire.from_torch(xv_t), fire.from_torch(vv_t)

        out_vjp_f, dvjp_f = FAF.vjp(_vec_f, xv_f, vv_f)
        out_vjp_t, dvjp_t = TAF.vjp(_vec_t, xv_t, vv_t)
        self._close(out_vjp_f, out_vjp_t, tol=1e-5)
        self._close(dvjp_f, dvjp_t, tol=1e-4)

        out_jvp_f, djvp_f = FAF.jvp(_vec_f, xv_f, vv_f)
        out_jvp_t, djvp_t = TAF.jvp(_vec_t, xv_t, vv_t)
        self._close(out_jvp_f, out_jvp_t, tol=1e-5)
        self._close(djvp_f, djvp_t, tol=1e-4)

        self._close(FAF.jacobian(_vec_f, xv_f), TAF.jacobian(_vec_t, xv_t), tol=1e-4)

        xs_t = torch.tensor([0.8, -1.1, 0.6, 1.3], dtype=torch.float32)
        vs_t = torch.tensor([0.4, -0.9, 1.2, -0.5], dtype=torch.float32)
        xs_f, vs_f = fire.from_torch(xs_t), fire.from_torch(vs_t)

        self._close(FAF.hessian(_sc_f, xs_f), TAF.hessian(_sc_t, xs_t), tol=1e-4)

        ovhp_f, dvhp_f = FAF.vhp(_sc_f, xs_f, vs_f)
        ovhp_t, dvhp_t = TAF.vhp(_sc_t, xs_t, vs_t)
        self._close(ovhp_f, ovhp_t, tol=1e-4)
        self._close(dvhp_f, dvhp_t, tol=1e-4)

        ohvp_f, dhvp_f = FAF.hvp(_sc_f, xs_f, vs_f)
        ohvp_t, dhvp_t = TAF.hvp(_sc_t, xs_t, vs_t)
        self._close(ohvp_f, ohvp_t, tol=1e-4)
        self._close(dhvp_f, dhvp_t, tol=1e-4)

    # ------------------------------------------------------------------
    # 3C. Group 29: 6 Transforms & 9 Extended Distributions Tails
    # ------------------------------------------------------------------

    def test_group29c_distributions_transforms_and_tails_parity(self) -> None:
        fd = fire.distributions
        ft = fire.distributions.transforms

        # 1. All 6 Wave 12 transforms vs torch.distributions.transforms
        # 1a. SoftmaxTransform (non-bijective)
        x_sm_t = det_sin([2, 4], 120.0, 1.1)
        tr_sm_f, tr_sm_t = ft.SoftmaxTransform(), TT.SoftmaxTransform()
        self.assertFalse(tr_sm_f.bijective)
        y_sm_f, y_sm_t = tr_sm_f(fire.from_torch(x_sm_t)), tr_sm_t(x_sm_t)
        self._close(y_sm_f, y_sm_t, tol=1e-5)
        self._close(tr_sm_f.inv(y_sm_f), tr_sm_t.inv(y_sm_t), tol=1e-4)
        with self.assertRaises((NotImplementedError, FireError)):
            tr_sm_f.log_abs_det_jacobian(fire.from_torch(x_sm_t), y_sm_f)

        # 1b. CorrCholeskyTransform (unbatched [3] -> [3, 3] & batched [2, 6] -> [2, 4, 4])
        for sh in ([3], [2, 6]):
            x_cc_t = det_sin(sh, 121.0 + len(sh), 0.7)
            x_cc_f = fire.from_torch(x_cc_t)
            tr_cc_f, tr_cc_t = ft.CorrCholeskyTransform(), TT.CorrCholeskyTransform()
            y_cc_f, y_cc_t = tr_cc_f(x_cc_f), tr_cc_t(x_cc_t)
            self._close(y_cc_f, y_cc_t, tol=1e-4)
            self._close(tr_cc_f.inv(y_cc_f), tr_cc_t.inv(y_cc_t), tol=1e-4)
            self._close(tr_cc_f.log_abs_det_jacobian(x_cc_f, y_cc_f), tr_cc_t.log_abs_det_jacobian(x_cc_t, y_cc_t), tol=1e-4)

        # 1c. CatTransform
        x_cat_t = det_sin([2, 4], 122.0, 0.8)
        x_cat_f = fire.from_torch(x_cat_t)
        tr_cat_f = ft.CatTransform(
            [ft.ExpTransform(), ft.AffineTransform(fire.tensor(1.0, dtype=fire.float32), fire.tensor(2.0, dtype=fire.float32))],
            dim=-1,
            lengths=[2, 2],
        )
        tr_cat_t = TT.CatTransform([TT.ExpTransform(), TT.AffineTransform(1.0, 2.0)], dim=-1, lengths=[2, 2])
        y_cat_f, y_cat_t = tr_cat_f(x_cat_f), tr_cat_t(x_cat_t)
        self._close(y_cat_f, y_cat_t, tol=1e-5)
        self._close(tr_cat_f.inv(y_cat_f), tr_cat_t.inv(y_cat_t), tol=1e-4)
        self._close(tr_cat_f.log_abs_det_jacobian(x_cat_f, y_cat_f), tr_cat_t.log_abs_det_jacobian(x_cat_t, y_cat_t), tol=1e-4)

        # 1d. StackTransform
        x_st_t = det_sin([2, 3, 2], 123.0, 0.8)
        x_st_f = fire.from_torch(x_st_t)
        tr_st_f = ft.StackTransform([ft.ExpTransform(), ft.SigmoidTransform()], dim=-1)
        tr_st_t = TT.StackTransform([TT.ExpTransform(), TT.SigmoidTransform()], dim=-1)
        y_st_f, y_st_t = tr_st_f(x_st_f), tr_st_t(x_st_t)
        self._close(y_st_f, y_st_t, tol=1e-5)
        self._close(tr_st_f.inv(y_st_f), tr_st_t.inv(y_st_t), tol=1e-4)
        self._close(tr_st_f.log_abs_det_jacobian(x_st_f, y_st_f), tr_st_t.log_abs_det_jacobian(x_st_t, y_st_t), tol=1e-4)

        # 1e. CumulativeDistributionTransform
        x_cdf_t = det_sin([2, 3], 124.0, 0.9)
        x_cdf_f = fire.from_torch(x_cdf_t)
        tr_cdf_f = ft.CumulativeDistributionTransform(fd.Normal(fire.tensor(0.3), fire.tensor(1.2)))
        tr_cdf_t = TT.CumulativeDistributionTransform(TD.Normal(torch.tensor(0.3), torch.tensor(1.2)))
        y_cdf_f, y_cdf_t = tr_cdf_f(x_cdf_f), tr_cdf_t(x_cdf_t)
        self._close(y_cdf_f, y_cdf_t, tol=1e-4)
        self._close(tr_cdf_f.inv(y_cdf_f), tr_cdf_t.inv(y_cdf_t), tol=1e-4)
        self._close(tr_cdf_f.log_abs_det_jacobian(x_cdf_f, y_cdf_f), tr_cdf_t.log_abs_det_jacobian(x_cdf_t, y_cdf_t), tol=1e-4)

        # 1f. IndependentTransform
        x_ind_t = det_sin([2, 3], 125.0, 0.7)
        x_ind_f = fire.from_torch(x_ind_t)
        tr_ind_f = ft.IndependentTransform(ft.ExpTransform(), 1)
        tr_ind_t = TT.IndependentTransform(TT.ExpTransform(), 1)
        y_ind_f, y_ind_t = tr_ind_f(x_ind_f), tr_ind_t(x_ind_t)
        self._close(y_ind_f, y_ind_t, tol=1e-5)
        self._close(tr_ind_f.inv(y_ind_f), tr_ind_t.inv(y_ind_t), tol=1e-5)
        self._close(tr_ind_f.log_abs_det_jacobian(x_ind_f, y_ind_f), tr_ind_t.log_abs_det_jacobian(x_ind_t, y_ind_t), tol=1e-5)

        # 2. All 9 Wave 12 distributions vs torch.distributions
        # 2a. LowRankMultivariateNormal
        loc_t = torch.tensor([0.5, -0.2, 0.1], dtype=torch.float32)
        fac_t = torch.tensor([[0.6, -0.2], [-0.4, 0.5], [0.3, 0.4]], dtype=torch.float32)
        diag_t = torch.tensor([0.5, 0.8, 0.6], dtype=torch.float32)
        val_mvn_t = torch.tensor([0.2, 0.1, -0.3], dtype=torch.float32)
        d_f = fd.LowRankMultivariateNormal(fire.from_torch(loc_t), fire.from_torch(fac_t), fire.from_torch(diag_t))
        d_t = TD.LowRankMultivariateNormal(loc_t, fac_t, diag_t)
        self._close(d_f.log_prob(fire.from_torch(val_mvn_t)), d_t.log_prob(val_mvn_t), tol=1e-4)
        self._close(d_f.mean, d_t.mean, tol=1e-5)
        self._close(d_f.variance, d_t.variance, tol=1e-5)
        self._close(d_f.entropy(), d_t.entropy(), tol=1e-4)
        self.assertEqual(d_f.rsample((4,)).shape, (4, 3))

        # 2b. LKJCholesky
        lkj_l_t = TT.CorrCholeskyTransform()(torch.tensor([0.35, -0.25, 0.45], dtype=torch.float32))
        lkj_f = fd.LKJCholesky(3, 2.0)
        lkj_t = TD.LKJCholesky(3, 2.0)
        self._close(lkj_f.log_prob(fire.from_torch(lkj_l_t)), lkj_t.log_prob(lkj_l_t), tol=1e-4)
        self.assertEqual(lkj_f.sample((3,)).shape, (3, 3, 3))

        # 2c. LogisticNormal
        ln_loc_t = torch.tensor([0.2, -0.4], dtype=torch.float32)
        ln_sc_t = torch.tensor([0.8, 1.1], dtype=torch.float32)
        ln_val_t = torch.tensor([0.25, 0.45, 0.30], dtype=torch.float32)
        ln_f = fd.LogisticNormal(fire.from_torch(ln_loc_t), fire.from_torch(ln_sc_t))
        ln_t = TD.LogisticNormal(ln_loc_t, ln_sc_t)
        self._close(ln_f.log_prob(fire.from_torch(ln_val_t)), ln_t.log_prob(ln_val_t), tol=1e-4)
        ln_s = ln_f.rsample((3,))
        self.assertEqual(ln_s.shape, (3, 3))
        self._close(ln_s.sum(dim=-1), torch.ones(3), tol=1e-4)

        # 2d. Kumaraswamy
        k1_t = torch.tensor([2.0, 3.5], dtype=torch.float32)
        k0_t = torch.tensor([3.0, 1.5], dtype=torch.float32)
        kv_t = torch.tensor([0.4, 0.7], dtype=torch.float32)
        kum_f, kum_t = fd.Kumaraswamy(fire.from_torch(k1_t), fire.from_torch(k0_t)), TD.Kumaraswamy(k1_t, k0_t)
        self._close(kum_f.log_prob(fire.from_torch(kv_t)), kum_t.log_prob(kv_t), tol=1e-4)
        self._close(kum_f.mean, kum_t.mean, tol=1e-4)
        self._close(kum_f.variance, kum_t.variance, tol=1e-4)
        self._close(kum_f.entropy(), kum_t.entropy(), tol=1e-4)
        self.assertEqual(kum_f.rsample((3,)).shape, (3, 2))

        # 2e. InverseGamma
        ig_c_t = torch.tensor([3.5, 5.0], dtype=torch.float32)
        ig_r_t = torch.tensor([2.0, 1.5], dtype=torch.float32)
        ig_v_t = torch.tensor([0.8, 0.5], dtype=torch.float32)
        ig_f = fd.InverseGamma(fire.from_torch(ig_c_t), fire.from_torch(ig_r_t))
        ig_t = TD.InverseGamma(ig_c_t, ig_r_t)
        self._close(ig_f.log_prob(fire.from_torch(ig_v_t)), ig_t.log_prob(ig_v_t), tol=1e-4)
        self._close(ig_f.mean, ig_t.mean, tol=1e-4)
        self._close(ig_f.variance, ig_t.variance, tol=1e-4)
        self._close(ig_f.entropy(), ig_t.entropy(), tol=1e-4)
        self.assertEqual(ig_f.rsample((3,)).shape, (3, 2))

        # 2f. FisherSnedecor
        fs1_t = torch.tensor([4.0, 6.0], dtype=torch.float32)
        fs2_t = torch.tensor([8.0, 10.0], dtype=torch.float32)
        fsv_t = torch.tensor([1.2, 0.7], dtype=torch.float32)
        fs_f = fd.FisherSnedecor(fire.from_torch(fs1_t), fire.from_torch(fs2_t))
        fs_t = TD.FisherSnedecor(fs1_t, fs2_t)
        self._close(fs_f.log_prob(fire.from_torch(fsv_t)), fs_t.log_prob(fsv_t), tol=1e-4)
        self._close(fs_f.mean, fs_t.mean, tol=1e-4)
        self._close(fs_f.variance, fs_t.variance, tol=1e-4)
        with self.assertRaises((NotImplementedError, FireError)):
            fs_f.entropy()
        self.assertEqual(fs_f.rsample((3,)).shape, (3, 2))

        # 2g. GeneralizedPareto
        gp_loc_t = torch.tensor([0.0, 1.0], dtype=torch.float32)
        gp_sc_t = torch.tensor([1.5, 2.0], dtype=torch.float32)
        gp_c_t = torch.tensor([0.2, -0.15], dtype=torch.float32)
        gp_v_t = torch.tensor([0.9, 2.3], dtype=torch.float32)
        gp_f = fd.GeneralizedPareto(fire.from_torch(gp_loc_t), fire.from_torch(gp_sc_t), fire.from_torch(gp_c_t))
        gp_t = TD.GeneralizedPareto(gp_loc_t, gp_sc_t, gp_c_t)
        self._close(gp_f.log_prob(fire.from_torch(gp_v_t)), gp_t.log_prob(gp_v_t), tol=1e-4)
        self._close(gp_f.mean, gp_t.mean, tol=1e-4)
        self._close(gp_f.variance, gp_t.variance, tol=1e-4)
        self._close(gp_f.entropy(), gp_t.entropy(), tol=1e-4)
        self.assertEqual(gp_f.rsample((3,)).shape, (3, 2))

        # 2h. ContinuousBernoulli (standard + Taylor unstable region near 0.5)
        cb_p_t = torch.tensor([0.2, 0.4995, 0.5, 0.5005, 0.8], dtype=torch.float32)
        cb_v_t = torch.tensor([0.3, 0.4, 0.6, 0.7, 0.2], dtype=torch.float32)
        cb_f = fd.ContinuousBernoulli(probs=fire.from_torch(cb_p_t))
        cb_t = TD.ContinuousBernoulli(probs=cb_p_t)
        self._close(cb_f.log_prob(fire.from_torch(cb_v_t)), cb_t.log_prob(cb_v_t), tol=1e-4)
        self._close(cb_f.mean, cb_t.mean, tol=1e-4)
        self._close(cb_f.variance, cb_t.variance, tol=1e-4)
        self._close(cb_f.entropy(), cb_t.entropy(), tol=1e-4)
        self.assertEqual(cb_f.rsample((3,)).shape, (3, 5))

        # 2i. OneHotCategoricalStraightThrough (including straight-through rsample gradient parity!)
        oh_p_t = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float32, requires_grad=True)
        oh_p_f = fire.from_torch(oh_p_t.detach(), requires_grad=True)
        oh_v_t = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
        oh_f = fd.OneHotCategoricalStraightThrough(probs=oh_p_f)
        oh_t = TD.OneHotCategoricalStraightThrough(probs=oh_p_t)
        self._close(oh_f.log_prob(fire.from_torch(oh_v_t)), oh_t.log_prob(oh_v_t), tol=1e-5)
        self._close(oh_f.mean, oh_t.mean, tol=1e-5)
        self._close(oh_f.variance, oh_t.variance, tol=1e-5)
        self._close(oh_f.entropy(), oh_t.entropy(), tol=1e-5)

        rs_f = oh_f.rsample((4,))
        rs_t = oh_t.rsample((4,))
        self.assertEqual(rs_f.shape, (4, 3))
        self._close(rs_f.sum(dim=-1), torch.ones(4), tol=1e-5)
        w_oh = det_sin([4, 3], 126.0, 1.0)
        (rs_f * fire.from_torch(w_oh)).sum().backward()
        (rs_t * w_oh).sum().backward()
        self._close(oh_p_f.grad, oh_p_t.grad, tol=1e-4)

    # ------------------------------------------------------------------
    # 4. Group 30: 68 CUDA/ROCm Catalogs & All 15 New Wave 12 IrOps (Forward + AOT Backward)
    # ------------------------------------------------------------------

    def test_group30_gpu_catalogs_and_compile_wave12_irops_parity(self) -> None:
        # 1. Exact 68-kernel discrete GPU catalogs (CUDA & ROCm)
        self.assertEqual(fcuda.kernel_catalog_count(), 80)
        self.assertEqual(frocm.kernel_catalog_count(), 80)
        cuda_names = fire.cuda_kernel_names()
        rocm_names = fire.rocm_kernel_names()
        self.assertEqual(len(cuda_names), 80)
        self.assertEqual(len(rocm_names), 80)
        self.assertEqual(len(set(cuda_names)), 80)
        self.assertEqual(len(set(rocm_names)), 80)

        # Helper to verify both Graph.compile (forward) AND Graph.compile_training (AOT backward)
        def _verify_graph_fwd_and_aot_bwd(
            name: str,
            inputs_t: list[torch.Tensor],
            build_graph,
            run_torch,
            *,
            tol: float = 1e-4,
        ) -> None:
            with self.subTest(compile_irop=name):
                # Reference PyTorch forward & backward with MSE loss
                t_inps = [t.detach().clone().requires_grad_(True) for t in inputs_t]
                out_t = run_torch(*t_inps)
                tgt_t = det_sin(out_t.shape, 140.0 + len(name), 0.5)
                loss_t = TF.mse_loss(out_t, tgt_t)
                loss_t.backward()

                # Fire Graph forward
                g_fwd = fire.compile.GraphBuilder()
                ids_fwd = [g_fwd.input(list(t.shape), "f32") for t in inputs_t]
                out_id_fwd = build_graph(g_fwd, ids_fwd)
                cg = g_fwd.compile(out_id_fwd, device="cpu")
                f_inps = [fire.from_torch(t) for t in inputs_t]
                out_f = cg(*f_inps)
                self._close(out_f, out_t, tol=tol)

                # Fire Graph AOT forward + backward via compile_training
                g_bwd = fire.compile.GraphBuilder()
                ids_bwd = [g_bwd.input(list(t.shape), "f32") for t in inputs_t]
                vtgt = g_bwd.input(list(tgt_t.shape), "f32")
                out_id_bwd = build_graph(g_bwd, ids_bwd)
                vloss = g_bwd.mse_loss(out_id_bwd, vtgt)
                jt = g_bwd.compile_training(vloss, list(range(len(inputs_t))), device="cpu")
                loss_f, grads_f = jt.run_step(*f_inps, fire.from_torch(tgt_t))
                self._close(loss_f, loss_t, tol=tol)
                self.assertEqual(len(grads_f), len(inputs_t))
                for gf, it in zip(grads_f, t_inps):
                    self.assertIsNotNone(gf)
                    self._close(gf, it.grad, tol=tol)

        # 2. All 15 individual Wave 12 IrOps (forward + AOT backward)
        x234 = det_sin([2, 3, 4], 150.0, 0.9)
        x253 = det_sin([2, 5, 3], 151.0, 0.9)
        x214 = det_sin([2, 1, 4], 152.0, 0.9)
        a23 = det_sin([2, 3], 153.0, 0.8)
        b23 = det_sin([2, 3], 154.0, 0.7)
        c23 = det_sin([2, 3], 155.0, 0.6)

        _verify_graph_fwd_and_aot_bwd("permute", [x234], lambda g, i: g.permute(i[0], [0, 2, 1]), lambda x: x.permute(0, 2, 1))
        _verify_graph_fwd_and_aot_bwd("slice", [x253], lambda g, i: g.slice(i[0], 1, 1, 5, 2), lambda x: x[:, 1:5:2, :])
        _verify_graph_fwd_and_aot_bwd("select", [x234], lambda g, i: g.select(i[0], 1, 2), lambda x: x.select(1, 2))
        _verify_graph_fwd_and_aot_bwd("unsqueeze", [a23], lambda g, i: g.unsqueeze(i[0], 1), lambda x: x.unsqueeze(1))
        _verify_graph_fwd_and_aot_bwd("squeeze", [x214], lambda g, i: g.squeeze(i[0], 1), lambda x: x.squeeze(1))
        _verify_graph_fwd_and_aot_bwd("cat", [a23, b23], lambda g, i: g.cat([i[0], i[1]], dim=1), lambda a, b: torch.cat([a, b], dim=1))
        _verify_graph_fwd_and_aot_bwd("stack", [a23, b23], lambda g, i: g.stack([i[0], i[1]], dim=1), lambda a, b: torch.stack([a, b], dim=1))
        _verify_graph_fwd_and_aot_bwd("log_softmax", [x234], lambda g, i: g.log_softmax(i[0], dim=2), lambda x: TF.log_softmax(x, dim=2))
        _verify_graph_fwd_and_aot_bwd("logsumexp", [x234], lambda g, i: g.logsumexp(i[0], [2], keepdim=True), lambda x: torch.logsumexp(x, dim=[2], keepdim=True))
        _verify_graph_fwd_and_aot_bwd("amax", [x234], lambda g, i: g.amax(i[0], [1], keepdim=False), lambda x: torch.amax(x, dim=[1], keepdim=False))
        _verify_graph_fwd_and_aot_bwd("amin", [x234], lambda g, i: g.amin(i[0], [2], keepdim=True), lambda x: torch.amin(x, dim=[2], keepdim=True))

        c3_x = det_sin([1, 2, 4, 4, 4], 156.0, 0.7)
        c3_w = det_sin([2, 2, 2, 2, 2], 157.0, 0.4)
        c3_b = det_sin([2], 158.0, 0.2)
        _verify_graph_fwd_and_aot_bwd(
            "conv3d",
            [c3_x, c3_w, c3_b],
            lambda g, i: g.conv3d(i[0], i[1], i[2], stride=1, padding=0),
            lambda x, w, b: TF.conv3d(x, w, b, stride=1, padding=0),
        )

        img4 = det_sin([1, 2, 3, 3], 159.0, 0.9)
        _verify_graph_fwd_and_aot_bwd(
            "interpolate",
            [img4],
            lambda g, i: g.interpolate(i[0], (5, 5), mode="bilinear", align_corners=False),
            lambda x: TF.interpolate(x, size=(5, 5), mode="bilinear", align_corners=False),
        )

        gs_in = det_sin([1, 2, 4, 4], 160.0, 0.9)
        gs_grid = det_sin([1, 3, 3, 2], 161.0, 0.75)
        _verify_graph_fwd_and_aot_bwd(
            "grid_sample",
            [gs_in, gs_grid],
            lambda g, i: g.grid_sample(i[0], i[1], mode="bilinear", padding_mode="zeros", align_corners=False),
            lambda x, gr: TF.grid_sample(x, gr, mode="bilinear", padding_mode="zeros", align_corners=False),
        )

        _verify_graph_fwd_and_aot_bwd(
            "addcmul",
            [a23, b23, c23],
            lambda g, i: g.addcmul(i[0], i[1], i[2], value=0.5),
            lambda a, b, c: torch.addcmul(a, b, c, value=0.5),
        )

        # 3. @fire.compile decorator end-to-end tracing across all 15 new Wave 12 IrOps (composed graphs + cache hit)
        @fire.compile
        def _compiled_permute_cat_lse_addcmul(a, b, c, d):
            a_p = a.permute(0, 2, 1)
            cat_ab = fire.cat([a_p, b], dim=1)
            lse = fire.logsumexp(cat_ab, dim=[2], keepdim=True)
            return fire.addcmul(c, lse, d, value=0.5)

        p_a = det_sin([2, 3, 2], 162.0, 0.8)
        p_b = det_sin([2, 2, 3], 163.0, 0.7)
        p_c = det_sin([2, 4, 1], 164.0, 0.5)
        p_d = det_sin([2, 4, 1], 165.0, 0.6)
        ref_comp1 = torch.addcmul(
            p_c,
            torch.logsumexp(torch.cat([p_a.permute(0, 2, 1), p_b], dim=1), dim=[2], keepdim=True),
            p_d,
            value=0.5,
        )
        got_comp1 = _compiled_permute_cat_lse_addcmul(
            fire.from_torch(p_a), fire.from_torch(p_b), fire.from_torch(p_c), fire.from_torch(p_d)
        )
        self._close(got_comp1, ref_comp1, tol=1e-4)
        # Second call hits shape-keyed cache cleanly
        self.assertEqual(len(_compiled_permute_cat_lse_addcmul.compiled_graphs), 1)
        self._close(
            _compiled_permute_cat_lse_addcmul(
                fire.from_torch(p_a), fire.from_torch(p_b), fire.from_torch(p_c), fire.from_torch(p_d)
            ),
            ref_comp1,
            tol=1e-4,
        )

        @fire.compile
        def _compiled_conv3d_amax(x, w, b):
            return fire.amax(FF.conv3d(x, w, b, stride=1, padding=0), dim=[2, 3], keepdim=False)

        self._close(
            _compiled_conv3d_amax(fire.from_torch(c3_x), fire.from_torch(c3_w), fire.from_torch(c3_b)),
            torch.amax(TF.conv3d(c3_x, c3_w, c3_b, stride=1, padding=0), dim=[2, 3], keepdim=False),
            tol=1e-4,
        )

        @fire.compile
        def _compiled_interp_grid(x, gr):
            up = FF.interpolate(x, size=(4, 4), mode="bilinear", align_corners=False)
            return FF.grid_sample(up, gr, mode="bilinear", padding_mode="zeros", align_corners=False)

        self._close(
            _compiled_interp_grid(fire.from_torch(img4), fire.from_torch(gs_grid)),
            TF.grid_sample(
                TF.interpolate(img4, size=(4, 4), mode="bilinear", align_corners=False),
                gs_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            ),
            tol=1e-4,
        )

        @fire.compile
        def _compiled_stack_lsm_amin(a, b):
            st = fire.stack([a, b], dim=1)
            return fire.amin(FF.log_softmax(st, dim=-1), dim=[1], keepdim=False)

        self._close(
            _compiled_stack_lsm_amin(fire.from_torch(a23), fire.from_torch(b23)),
            torch.amin(TF.log_softmax(torch.stack([a23, b23], dim=1), dim=-1), dim=[1], keepdim=False),
            tol=1e-4,
        )

        @fire.compile
        def _compiled_slice_select_unsq_sq(x):
            sl = x[:, 1:5:2, :]
            return sl.select(1, 0).unsqueeze(1).squeeze(1)

        self._close(
            _compiled_slice_select_unsq_sq(fire.from_torch(x253)),
            x253[:, 1:5:2, :].select(1, 0).unsqueeze(1).squeeze(1),
            tol=1e-6,
        )

    # ------------------------------------------------------------------
    # 5. Structural Invariants: Bidirectional FFI Parity & <450-Line Budget
    # ------------------------------------------------------------------

    def test_wave12_structural_ffi_parity_and_file_budget(self) -> None:
        fire_pkg_dir = PYTHON_ROOT / "fire"

        # 1. Every python/fire/*.py file strictly < 450 lines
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
            f"python/fire/*.py files exceeding strict <450-line budget: {oversized}",
        )

        # 2. Exact 1-to-1 bidirectional FFI symbol parity (>= 841 = 737 prior + 104 Wave 12)
        sym_re = re.compile(r"^fire_[a-z][a-z0-9_]*$")
        bound_symbols: set[str] = set()
        for ffi_file in sorted(fire_pkg_dir.glob("_ffi*.py")):
            tree = ast.parse(ffi_file.read_text(encoding="utf-8"), filename=str(ffi_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if sym_re.match(node.value) and node.value != "fire_ffi":
                        bound_symbols.add(node.value)
                elif isinstance(node, ast.Attribute) and sym_re.match(node.attr):
                    bound_symbols.add(node.attr)
        self.assertGreaterEqual(len(bound_symbols), 841)

        ffi_src_dir = REPO_ROOT / "crates" / "fire-ffi" / "src"
        direct_export_re = re.compile(r'\bpub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(fire_[a-zA-Z0-9_]+)\b')
        macro_block_re = re.compile(r"define_optimizer_lifecycle_ffi!\s*\{([^}]*)\}", re.DOTALL)
        macro_field_re = re.compile(r"\b(?:step|zero_grad|set_lr|free)\s*:\s*(fire_[a-zA-Z0-9_]+)\b")

        exported_symbols: set[str] = set()
        for rs_file in sorted(ffi_src_dir.rglob("*.rs")):
            src = rs_file.read_text(encoding="utf-8")
            exported_symbols.update(direct_export_re.findall(src))
            for block in macro_block_re.findall(src):
                exported_symbols.update(macro_field_re.findall(block))

        self.assertGreaterEqual(len(exported_symbols), 841)
        missing_in_rust = sorted(bound_symbols - exported_symbols)
        unbound_in_python = sorted(exported_symbols - bound_symbols)
        self.assertEqual(
            missing_in_rust,
            [],
            f"FFI symbols bound in Python missing from crates/fire-ffi/src/*.rs: {missing_in_rust}",
        )
        self.assertEqual(
            unbound_in_python,
            [],
            f"FFI symbols exported in crates/fire-ffi/src/*.rs missing from Python bindings: {unbound_in_python}",
        )
        self.assertEqual(bound_symbols, exported_symbols)

    # ------------------------------------------------------------------
    # 6. Round 1 Remediation Regression Tests (Live PyTorch Parity)
    # ------------------------------------------------------------------

    def test_wave12_round1_remediation_regressions(self) -> None:
        # 1. Nested set_grad_enabled(False) + no_grad() + enable_grad() exact state transitions
        self.assertTrue(fire.is_grad_enabled())
        try:
            fire.set_grad_enabled(False)
            self.assertFalse(fire.is_grad_enabled())
            with fire.no_grad():
                self.assertFalse(fire.is_grad_enabled())
                with fire.enable_grad():
                    self.assertTrue(fire.is_grad_enabled())
                    x_in = fire.tensor([2.0, 3.0], dtype=fire.float32, requires_grad=True)
                    y_in = (x_in * x_in).sum()
                    self.assertTrue(y_in.requires_grad)
                    y_in.backward()
                    self._close(x_in.grad, torch.tensor([4.0, 6.0]), tol=1e-6)
                self.assertFalse(fire.is_grad_enabled())
            self.assertFalse(fire.is_grad_enabled())
            with fire.set_grad_enabled(True):
                self.assertTrue(fire.is_grad_enabled())
                with fire.no_grad():
                    self.assertFalse(fire.is_grad_enabled())
                self.assertTrue(fire.is_grad_enabled())
            self.assertFalse(fire.is_grad_enabled())
        finally:
            fire.set_grad_enabled(True)
        self.assertTrue(fire.is_grad_enabled())

        # 2. nn.init.uniform_ / normal_ with shared Generator: independent consecutive tensors & no mutation on error
        g_u = fire.Generator(2026)
        u_a = fire.empty([16], dtype=fire.float32)
        u_b = fire.empty([16], dtype=fire.float32)
        finit.uniform_(u_a, -1.0, 1.0, generator=g_u)
        finit.uniform_(u_b, -1.0, 1.0, generator=g_u)
        u_a_pt, u_b_pt = u_a.to_torch(), u_b.to_torch()
        self.assertFalse(bool(torch.equal(u_a_pt, u_b_pt)))
        self.assertFalse(bool(torch.equal(u_b_pt[:-1], u_a_pt[1:])))
        st_u_before = g_u.get_state()
        with self.assertRaises(FireError):
            finit.uniform_(u_a, 5.0, 1.0, generator=g_u)
        self.assertEqual(g_u.get_state(), st_u_before)

        g_n = fire.Generator(2027)
        n_a = fire.empty([16], dtype=fire.float32)
        n_b = fire.empty([16], dtype=fire.float32)
        finit.normal_(n_a, 0.0, 1.0, generator=g_n)
        finit.normal_(n_b, 0.0, 1.0, generator=g_n)
        n_a_pt, n_b_pt = n_a.to_torch(), n_b.to_torch()
        self.assertFalse(bool(torch.equal(n_a_pt, n_b_pt)))
        self.assertFalse(bool(torch.equal(n_b_pt[:-1], n_a_pt[1:])))
        st_n_before = g_n.get_state()
        with self.assertRaises(FireError):
            finit.normal_(n_a, 0.0, -1.0, generator=g_n)
        self.assertEqual(g_n.get_state(), st_n_before)

        # 3. Kumaraswamy & ContinuousBernoulli scalar Python float args (no dangling handle UAF)
        fd = fire.distributions
        kum_f = fd.Kumaraswamy(2.0, 3.0)
        kum_t = TD.Kumaraswamy(2.0, 3.0)
        self._close(kum_f.log_prob(0.4), kum_t.log_prob(torch.tensor(0.4)), tol=1e-4)
        self._close(kum_f.cdf(0.4), kum_t.cdf(torch.tensor(0.4)), tol=1e-4)

        cb_f = fd.ContinuousBernoulli(probs=0.3)
        cb_t = TD.ContinuousBernoulli(probs=0.3)
        self._close(cb_f.cdf(0.5), cb_t.cdf(torch.tensor(0.5)), tol=1e-4)
        self._close(cb_f.log_prob(0.5), cb_t.log_prob(torch.tensor(0.5)), tol=1e-4)

        # 4. fire.count_nonzero(x, dim=(0, 1)) multi-dim parity vs torch.count_nonzero
        nz3_t = torch.tensor(
            [
                [[0.0, 1.5, 0.0, -2.0], [3.0, 0.0, 0.0, 4.0]],
                [[0.0, 0.0, 5.0, 0.0], [-1.0, 2.0, 0.0, 0.0]],
                [[7.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        nz3_f = fire.from_torch(nz3_t)
        for dims in ((0, 1), (1, 2), (0, 2), (0, 1, 2), (-3, -2)):
            with self.subTest(count_nonzero_dim=dims):
                self._close(
                    fire.count_nonzero(nz3_f, dim=dims),
                    torch.count_nonzero(nz3_t, dim=dims),
                    tol=0.0,
                )

        # 5. fire.frombuffer(bytearray(...), dtype=fire.float32) zero-copy shared mutation parity
        buf_f = bytearray(struct.pack("<4f", 1.5, -2.5, 3.25, 4.0))
        buf_t = bytearray(struct.pack("<4f", 1.5, -2.5, 3.25, 4.0))
        tf_fb = fire.frombuffer(buf_f, dtype=fire.float32)
        tt_fb = torch.frombuffer(buf_t, dtype=torch.float32)
        self._close(tf_fb, tt_fb, tol=1e-6)
        buf_f[4:8] = struct.pack("<f", 9.5)
        buf_t[4:8] = struct.pack("<f", 9.5)
        self._close(tf_fb, tt_fb, tol=1e-6)
        tf_fb.add_(1.0)
        tt_fb.add_(1.0)
        self._close(tf_fb, tt_fb, tol=1e-6)
        self.assertEqual(bytes(buf_f), bytes(buf_t))

        # 6. random_(10) 1-arg `to` overload staying in [0, 10) and div_(2.0, rounding_mode="floor")
        r1 = fire.zeros((16,), dtype="i64").random_(10)
        r1_pt = r1.to_torch()
        self.assertEqual(r1_pt.shape, (16,))
        self.assertGreaterEqual(int(r1_pt.min().item()), 0)
        self.assertLess(int(r1_pt.max().item()), 10)

        div_src = torch.tensor([7.0, -7.0, 5.5, -5.5, 0.0], dtype=torch.float32)
        for rmode in ("floor", "trunc"):
            with self.subTest(div_rounding_mode=rmode):
                df, dt = fire.from_torch(div_src), div_src.clone()
                self.assertIs(df.div_(2.0, rounding_mode=rmode), df)
                dt.div_(2.0, rounding_mode=rmode)
                self._close(df, dt, tol=1e-6)

        # 7. fire.autograd.functional.{vjp, jacobian} inside with fire.no_grad(): matching PyTorch (non-zero!)
        def _af_vec_t(t: torch.Tensor) -> torch.Tensor:
            return torch.stack([t[0] * t[0] + t[1] * t[2], torch.sin(t[1]) + t[2] * t[2], t[0] * t[2] - t[1]])

        def _af_vec_f(t: fire.Tensor) -> fire.Tensor:
            return fire.stack([t[0] * t[0] + t[1] * t[2], fire.sin(t[1]) + t[2] * t[2], t[0] * t[2] - t[1]])

        x_af_t = torch.tensor([1.2, -0.7, 0.9], dtype=torch.float32)
        v_af_t = torch.tensor([0.5, -1.1, 0.8], dtype=torch.float32)
        x_af_f, v_af_f = fire.from_torch(x_af_t), fire.from_torch(v_af_t)

        with torch.no_grad():
            t_out_vjp, t_vjp = TAF.vjp(_af_vec_t, x_af_t, v_af_t)
            t_jac = TAF.jacobian(_af_vec_t, x_af_t)
        with fire.no_grad():
            f_out_vjp, f_vjp = FAF.vjp(_af_vec_f, x_af_f, v_af_f)
            f_jac = FAF.jacobian(_af_vec_f, x_af_f)
            self.assertFalse(fire.is_grad_enabled())
        self.assertTrue(fire.is_grad_enabled())
        self.assertGreater(float(f_vjp.to_torch().abs().sum().item()), 0.1)
        self.assertGreater(float(f_jac.to_torch().abs().sum().item()), 0.1)
        self._close(f_out_vjp, t_out_vjp, tol=1e-5)
        self._close(f_vjp, t_vjp, tol=1e-4)
        self._close(f_jac, t_jac, tol=1e-4)

        # 8. LazyConvTranspose2d / LazyInstanceNorm2d unbatched parity, skip_init(..., device="cpu"),
        #    model.to("cpu", fire.float64), default_collate([1, 2.5]) & ragged sequence RuntimeError
        x_ct2_unb_t = det_sin([2, 4, 4], 170.0, 0.8)
        lct2_f = fire.nn.LazyConvTranspose2d(3, kernel_size=3, stride=2, padding=1, output_padding=1)
        lct2_t = tnn.LazyConvTranspose2d(3, kernel_size=3, stride=2, padding=1, output_padding=1)
        _ = lct2_f(fire.from_torch(x_ct2_unb_t))
        _ = lct2_t(x_ct2_unb_t)
        self.assertEqual(lct2_f.in_channels, 2)
        copy_param(lct2_f.weight, lct2_t.weight)
        copy_param(lct2_f.bias, lct2_t.bias)
        self._close(lct2_f(fire.from_torch(x_ct2_unb_t)), lct2_t(x_ct2_unb_t), tol=1e-4)

        x_in2_unb_t = det_sin([3, 4, 4], 171.0, 1.0)
        lin2_f = fire.nn.LazyInstanceNorm2d(affine=True, track_running_stats=False)
        # Compare against eager torch.nn.InstanceNorm2d(3) on unbatched [C, H, W] (PyTorch's
        # LazyInstanceNorm2d materializes from input.shape[1] and fails on unbatched 3D C!=H).
        lin2_t = tnn.InstanceNorm2d(3, affine=True, track_running_stats=False)
        _ = lin2_f(fire.from_torch(x_in2_unb_t))
        self.assertEqual(lin2_f.num_features, 3)
        with torch.no_grad():
            lin2_t.weight.copy_(1.0 + det_sin([3], 172.0, 0.25))
            lin2_t.bias.copy_(det_sin([3], 173.0, 0.2))
        copy_param(lin2_f.weight, lin2_t.weight)
        copy_param(lin2_f.bias, lin2_t.bias)
        self._close(lin2_f(fire.from_torch(x_in2_unb_t)), lin2_t(x_in2_unb_t), tol=1e-4)

        sk_cpu = fire.nn.utils.skip_init(fire.nn.Linear, 4, 3, device="cpu")
        self.assertIsInstance(sk_cpu, fire.nn.Linear)
        self.assertEqual(sk_cpu.weight.shape, (3, 4))
        self.assertEqual(sk_cpu.weight.device, "cpu")
        self.assertEqual(sk_cpu.bias.device, "cpu")

        m_to = fire.nn.Sequential(fire.nn.Linear(4, 3), fire.nn.Linear(3, 2))
        self.assertIs(m_to.to("cpu", fire.float64), m_to)
        for _, param in m_to.named_parameters():
            self.assertEqual(param.device, "cpu")
            self.assertEqual(param.dtype, fire.float64)

        col_mixed_f = default_collate([1, 2.5])
        col_mixed_t = tud.default_collate([1, 2.5])
        self.assertTrue(col_mixed_f.dtype.is_floating_point)
        self._close(col_mixed_f, col_mixed_t, tol=1e-6, check_dtype=False)
        with self.assertRaises(RuntimeError):
            default_collate([[1, 2], [3, 4, 5]])

        # 9. TracedTensor broadcasted matmul (1,2,3) @ (4,3,5) + @fire.compile cross-graph rejection
        #    + Graph.relu followed by Graph.log_softmax(dim=-1)
        @fire.compile
        def _compiled_bcast_matmul(a, b):
            m = a @ b
            self.assertEqual(m.shape, (4, 2, 5))
            return m.log_softmax(dim=-1)

        bm_a_t = det_sin([1, 2, 3], 180.0, 0.9)
        bm_b_t = det_sin([4, 3, 5], 181.0, 0.8)
        self._close(
            _compiled_bcast_matmul(fire.from_torch(bm_a_t), fire.from_torch(bm_b_t)),
            TF.log_softmax(bm_a_t @ bm_b_t, dim=-1),
            tol=1e-4,
        )

        g_other = fire.compile.Graph()
        foreign_nid = g_other.input((2, 3), "f32")
        foreign_traced = fire.compile.TracedTensor(g_other, foreign_nid, (2, 3), "f32", "cpu")

        @fire.compile
        def _bad_cross_graph(_x):
            return foreign_traced

        with self.assertRaises(FireError):
            _bad_cross_graph(fire.zeros([2, 3], dtype=fire.float32))

        g_rl = fire.compile.Graph()
        x_rl_id = g_rl.input([2, 3, 4], "f32")
        r_rl_id = g_rl.relu(x_rl_id)
        ls_rl_id = g_rl.log_softmax(r_rl_id, dim=-1)
        cg_rl = g_rl.compile(ls_rl_id, device="cpu")
        x_rl_t = det_sin([2, 3, 4], 182.0, 1.1)
        self._close(
            cg_rl(fire.from_torch(x_rl_t)),
            TF.log_softmax(TF.relu(x_rl_t), dim=-1),
            tol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
