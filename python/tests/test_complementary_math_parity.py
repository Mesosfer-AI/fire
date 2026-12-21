"""Comprehensive Wave 10 Complementary Math, Special, Signal, Complex Linalg & Masked PyTorch parity tests."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
import unittest
import warnings

import torch

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402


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
    re = torch.tensor(re_vals, dtype=real_dt).reshape(list(shape))
    im = torch.tensor(im_vals, dtype=real_dt).reshape(list(shape))
    return torch.complex(re, im)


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


def sort_complex_1d(t: torch.Tensor) -> torch.Tensor:
    vals = sorted(t.detach().cpu().tolist(), key=lambda z: (round(z.real, 3), round(z.imag, 3)))
    return torch.tensor(vals, dtype=t.dtype)


class FireComplementaryMathParityTest(unittest.TestCase):
    """Side-by-side live PyTorch 2.14.1 parity across Wave 10 surfaces, iGPU, and FFI structural gates."""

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
            w_loss_t(yt).backward()
            w_loss_f(yf).backward()
            self.assertIsNotNone(xf.grad)
            self._close(xf.grad, xt.grad, tol=g_tol, equal_nan=True)

    # ------------------------------------------------------------------
    # 1. Special Unary & Parameterized Math Parity
    # ------------------------------------------------------------------

    def test_special_unary_and_parameterized_parity(self) -> None:
        x_all = torch.tensor([-2.5, -0.75, 0.0, 0.4, 1.3, 3.2], dtype=torch.float32)
        x_pos = torch.tensor([0.15, 0.5, 1.25, 2.75, 5.5], dtype=torch.float32)
        x_prob = torch.tensor([0.08, 0.25, 0.5, 0.78, 0.94], dtype=torch.float32)
        x_prob_wide = torch.tensor([-0.05, 0.004, 0.25, 0.5, 0.85, 0.996, 1.1], dtype=torch.float32)
        x_unit = torch.tensor([-0.85, -0.3, 0.0, 0.42, 0.88], dtype=torch.float32)
        x_tail = torch.tensor([-20.0, -8.0, -2.0, 0.0, 2.0, 6.0], dtype=torch.float32)
        x_mg = torch.tensor([1.35, 2.0, 3.25, 5.5], dtype=torch.float32)

        # Differentiable unary ops with PyTorch backward parity
        diff_cases = [
            ("entr", fire.special.entr, torch.special.entr, x_pos, 1e-4, 1e-4),
            ("logit_none", lambda z: fire.special.logit(z, eps=None), lambda z: torch.special.logit(z, eps=None), x_prob, 1e-4, 1e-4),
            ("logit_eps", lambda z: fire.special.logit(z, eps=0.01), lambda z: torch.special.logit(z, eps=0.01), x_prob_wide, 1e-4, 1e-4),
            ("expit", fire.special.expit, torch.special.expit, x_all, 1e-5, 1e-5),
            ("exp2", fire.special.exp2, torch.special.exp2, x_all, 1e-4, 1e-4),
            ("erfcx", fire.special.erfcx, torch.special.erfcx, torch.tensor([-1.5, -0.4, 0.0, 1.2, 4.5], dtype=torch.float32), 1e-4, 2e-4),
            ("ndtr", fire.special.ndtr, torch.special.ndtr, x_all, 1e-5, 1e-5),
            ("log_ndtr", fire.special.log_ndtr, torch.special.log_ndtr, x_tail, 1e-4, 1e-4),
            ("sinc", fire.special.sinc, torch.special.sinc, torch.tensor([-2.3, -1.0, -0.25, 0.0, 0.5, 1.75], dtype=torch.float32), 1e-4, 1e-4),
            ("i0", fire.special.i0, torch.special.i0, torch.tensor([-4.5, -1.2, 0.0, 1.2, 4.5], dtype=torch.float32), 1e-4, 2e-4),
            ("i0e", fire.special.i0e, torch.special.i0e, torch.tensor([-6.0, -1.2, 0.0, 1.2, 6.0], dtype=torch.float32), 1e-4, 1e-4),
            ("i1", fire.special.i1, torch.special.i1, torch.tensor([-4.5, -1.2, 0.0, 1.2, 4.5], dtype=torch.float32), 1e-4, 2e-4),
            ("i1e", fire.special.i1e, torch.special.i1e, torch.tensor([-6.0, -1.2, 0.0, 1.2, 6.0], dtype=torch.float32), 1e-4, 1e-4),
            ("polygamma_0", lambda z: fire.special.polygamma(0, z), lambda z: torch.special.polygamma(0, z), x_pos, 1e-4, 1e-4),
            ("polygamma_1", lambda z: fire.special.polygamma(1, z), lambda z: torch.special.polygamma(1, z), x_pos, 1e-4, 2e-4),
            ("polygamma_2", lambda z: fire.special.polygamma(2, z), lambda z: torch.special.polygamma(2, z), x_pos, 1e-4, 5e-4),
            ("multigammaln_3", lambda z: fire.special.multigammaln(z, 3), lambda z: torch.special.multigammaln(z, 3), x_mg, 1e-4, 1e-4),
            ("lgamma", fire.special.lgamma, torch.lgamma, x_pos, 1e-4, 1e-4),
            ("gammaln", fire.special.gammaln, torch.special.gammaln, x_pos, 1e-4, 1e-4),
            ("digamma", fire.special.digamma, torch.special.digamma, x_pos, 1e-4, 1e-4),
            ("psi", fire.special.psi, torch.special.psi, x_pos, 1e-4, 1e-4),
            ("erf", fire.special.erf, torch.special.erf, x_all, 1e-5, 1e-5),
            ("erfc", fire.special.erfc, torch.special.erfc, x_all, 1e-5, 1e-5),
            ("erfinv", fire.special.erfinv, torch.special.erfinv, x_unit, 1e-4, 2e-4),
            ("ndtri", fire.special.ndtri, torch.special.ndtri, x_prob, 1e-4, 2e-4),
        ]
        for label, fn_f, fn_t, inp, tol, g_tol in diff_cases:
            with self.subTest(op=label):
                self._check_unary_fwd_bwd(fn_f, fn_t, inp, tol=tol, grad_tol=g_tol, check_grad=True)

        # Explicitly check log_ndtr(-20.0) stays finite (no underflow to -inf) and matches PyTorch in f64
        x_neg20 = torch.tensor([-20.0, -30.0], dtype=torch.float64, requires_grad=True)
        y_neg20_t = torch.special.log_ndtr(x_neg20)
        y_neg20_t.sum().backward()
        x_neg20_f = fire.from_torch(x_neg20.detach(), requires_grad=True)
        y_neg20_f = fire.special.log_ndtr(x_neg20_f)
        fire.sum(y_neg20_f).backward()
        self.assertTrue(all(math.isfinite(v) for v in y_neg20_f.tolist()))
        self._close(y_neg20_f, y_neg20_t, tol=1e-6)
        self._close(x_neg20_f.grad, x_neg20.grad, tol=1e-6)

        # Bessel J0/J1/Y0/Y1: PyTorch 2.14.1 forward parity + finite-difference verification of Fire backward
        x_j = torch.tensor([-4.5, -1.2, 0.0, 0.75, 2.5, 6.2], dtype=torch.float64)
        x_y = torch.tensor([0.35, 1.1, 2.75, 6.0], dtype=torch.float64)
        bessel_cases = [
            ("bessel_j0", fire.special.bessel_j0, torch.special.bessel_j0, x_j),
            ("bessel_j1", fire.special.bessel_j1, torch.special.bessel_j1, x_j),
            ("bessel_y0", fire.special.bessel_y0, torch.special.bessel_y0, x_y),
            ("bessel_y1", fire.special.bessel_y1, torch.special.bessel_y1, x_y),
        ]
        eps_fd = 1e-6
        for label, fn_f, fn_t, inp in bessel_cases:
            with self.subTest(op=label):
                self._check_unary_fwd_bwd(fn_f, fn_t, inp.to(torch.float32), tol=1e-4, check_grad=False)
                self._check_unary_fwd_bwd(fn_f, fn_t, inp, tol=1e-6, check_grad=False)
                # Verify Fire's own backward matches central finite differences on f64
                xf = fire.from_torch(inp, requires_grad=True)
                fire.sum(fn_f(xf)).backward()
                self.assertIsNotNone(xf.grad)
                fd = (fn_t(inp + eps_fd) - fn_t(inp - eps_fd)) / (2.0 * eps_fd)
                self._close(xf.grad, fd, tol=1e-5)

        # Non-finite edge checks
        entr_edges = fire.special.entr(fire.tensor([-1.0, 0.0, float("nan")], dtype="f32")).tolist()
        self.assertEqual(entr_edges[0], float("-inf"))
        self.assertEqual(entr_edges[1], 0.0)
        self.assertTrue(math.isnan(entr_edges[2]))

        y0_edge = fire.special.bessel_y0(fire.tensor([0.0, -1.0], dtype="f32")).tolist()
        self.assertEqual(y0_edge[0], float("-inf"))
        self.assertTrue(math.isnan(y0_edge[1]))
        y1_edge = fire.special.bessel_y1(fire.tensor([0.0], dtype="f32")).tolist()
        self.assertEqual(y1_edge[0], float("-inf"))

        # Attached Tensor methods & top-level fire.* aliases
        self._close(fire.from_torch(x_prob).logit(eps=0.01), torch.special.logit(x_prob, eps=0.01), tol=1e-4)
        self._close(fire.from_torch(x_all).expit(), torch.special.expit(x_all), tol=1e-5)
        self._close(fire.from_torch(x_all).exp2(), torch.special.exp2(x_all), tol=1e-4)
        self._close(fire.from_torch(x_pos).lgamma(), torch.lgamma(x_pos), tol=1e-4)
        self._close(fire.from_torch(x_pos).digamma(), torch.special.digamma(x_pos), tol=1e-4)
        self._close(fire.from_torch(x_unit).erfinv(), torch.special.erfinv(x_unit), tol=1e-4)
        self._close(fire.i0(fire.from_torch(x_all)), torch.i0(x_all), tol=1e-4)

        # Invalid parameter errors
        with self.assertRaises(FireError):
            fire.special.multigammaln(fire.from_torch(x_mg), 0)
        with self.assertRaises(FireError):
            fire.special.polygamma(-1, fire.from_torch(x_pos))

    # ------------------------------------------------------------------
    # 2. Special Binary & Orthogonal Polynomials Parity
    # ------------------------------------------------------------------

    def test_special_binary_and_ortho_polynomials_parity(self) -> None:
        # xlogy: tensor-tensor (broadcasting) + backward
        x_t = torch.tensor([[-1.5], [0.0], [2.25]], dtype=torch.float32)
        y_t = torch.tensor([[0.25, 1.0, 2.5, 4.0]], dtype=torch.float32)
        xt = x_t.clone().requires_grad_(True)
        yt = y_t.clone().requires_grad_(True)
        out_t = torch.special.xlogy(xt, yt)
        w_loss_t(out_t).backward()
        xf = fire.from_torch(x_t, requires_grad=True)
        yf = fire.from_torch(y_t, requires_grad=True)
        out_f = fire.special.xlogy(xf, yf)
        w_loss_f(out_f).backward()
        self._close(out_f, out_t, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)
        self._close(yf.grad, yt.grad, tol=1e-4)

        # xlogy(0, 0) -> value=0, dx=0, dy=NaN (exact PyTorch parity)
        ax_t = torch.tensor([0.0, 2.0], dtype=torch.float32, requires_grad=True)
        ay_t = torch.tensor([0.0, 3.0], dtype=torch.float32, requires_grad=True)
        zo_t = torch.special.xlogy(ax_t, ay_t)
        zo_t.sum().backward()
        ax_f = fire.from_torch(ax_t.detach(), requires_grad=True)
        ay_f = fire.from_torch(ay_t.detach(), requires_grad=True)
        zo_f = fire.special.xlogy(ax_f, ay_f)
        fire.sum(zo_f).backward()
        self._close(zo_f, zo_t, tol=1e-5)
        self.assertEqual(zo_f.tolist()[0], 0.0)
        self.assertEqual(ax_f.grad.tolist()[0], 0.0)
        self.assertTrue(math.isnan(ay_f.grad.tolist()[0]))
        self._close(ax_f.grad, ax_t.grad, tol=1e-5, equal_nan=True)
        self._close(ay_f.grad, ay_t.grad, tol=1e-5, equal_nan=True)

        # xlogy scalar overloads + Tensor method
        self._close(fire.special.xlogy(fire.from_torch(x_t), 2.5), torch.special.xlogy(x_t, 2.5), tol=1e-4)
        self._close(fire.special.xlogy(2.5, fire.from_torch(y_t)), torch.special.xlogy(2.5, y_t), tol=1e-4)
        self._close(fire.from_torch(x_t).xlogy(fire.from_torch(y_t)), torch.special.xlogy(x_t, y_t), tol=1e-4)

        # xlog1py: tensor-tensor + backward
        y1_t = torch.tensor([[-0.6, 0.0, 0.75, 2.5]], dtype=torch.float32)
        xt1 = x_t.clone().requires_grad_(True)
        yt1 = y1_t.clone().requires_grad_(True)
        out1_t = torch.special.xlog1py(xt1, yt1)
        w_loss_t(out1_t).backward()
        xf1 = fire.from_torch(x_t, requires_grad=True)
        yf1 = fire.from_torch(y1_t, requires_grad=True)
        out1_f = fire.special.xlog1py(xf1, yf1)
        w_loss_f(out1_f).backward()
        self._close(out1_f, out1_t, tol=1e-4)
        self._close(xf1.grad, xt1.grad, tol=1e-4)
        self._close(yf1.grad, yt1.grad, tol=1e-4)

        # xlog1py(0, 0) -> value=0, dx=0, dy=0 (exact PyTorch parity)
        bx_t = torch.tensor([0.0, 2.0], dtype=torch.float32, requires_grad=True)
        by_t = torch.tensor([0.0, 3.0], dtype=torch.float32, requires_grad=True)
        z1_t = torch.special.xlog1py(bx_t, by_t)
        z1_t.sum().backward()
        bx_f = fire.from_torch(bx_t.detach(), requires_grad=True)
        by_f = fire.from_torch(by_t.detach(), requires_grad=True)
        z1_f = fire.special.xlog1py(bx_f, by_f)
        fire.sum(z1_f).backward()
        self._close(z1_f, z1_t, tol=1e-5)
        self.assertEqual(z1_f.tolist()[0], 0.0)
        self.assertEqual(bx_f.grad.tolist()[0], 0.0)
        self.assertEqual(by_f.grad.tolist()[0], 0.0)
        self._close(bx_f.grad, bx_t.grad, tol=1e-5)
        self._close(by_f.grad, by_t.grad, tol=1e-5)

        # xlog1py scalar overloads + Tensor method
        self._close(fire.special.xlog1py(fire.from_torch(x_t), 1.5), torch.special.xlog1py(x_t, 1.5), tol=1e-4)
        self._close(fire.special.xlog1py(1.5, fire.from_torch(y1_t)), torch.special.xlog1py(1.5, y1_t), tol=1e-4)
        self._close(fire.from_torch(x_t).xlog1py(fire.from_torch(y1_t)), torch.special.xlog1py(x_t, y1_t), tol=1e-4)

        # gammainc & gammaincc: forward (incl. x=0 and regimes), d/dx grad, a.requires_grad error
        ga_t = torch.tensor([0.5, 1.0, 2.5, 5.0, 8.0], dtype=torch.float32)
        gx_t = torch.tensor([0.2, 1.0, 2.0, 4.5, 10.0], dtype=torch.float32)
        gx_zero_t = torch.tensor([0.0, 0.5, 3.0, 6.0, 12.0], dtype=torch.float32)
        for name, fn_f, fn_t in [
            ("gammainc", fire.special.gammainc, torch.special.gammainc),
            ("gammaincc", fire.special.gammaincc, torch.special.gammaincc),
        ]:
            with self.subTest(op=name):
                self._close(fn_f(fire.from_torch(ga_t), fire.from_torch(gx_zero_t)), fn_t(ga_t, gx_zero_t), tol=1e-4)
                self._close(fn_f(fire.from_torch(ga_t), 2.0), fn_t(ga_t, torch.tensor(2.0)), tol=1e-4)
                # d/dx backward parity
                gxr_t = gx_t.clone().requires_grad_(True)
                out_g_t = fn_t(ga_t, gxr_t)
                w_loss_t(out_g_t).backward()
                gxr_f = fire.from_torch(gx_t, requires_grad=True)
                out_g_f = fn_f(fire.from_torch(ga_t), gxr_f)
                w_loss_f(out_g_f).backward()
                self._close(out_g_f, out_g_t, tol=1e-4)
                self._close(gxr_f.grad, gxr_t.grad, tol=2e-4)
                # a.requires_grad=True must raise FireError
                with self.assertRaises(FireError):
                    y_err = fn_f(fire.from_torch(ga_t, requires_grad=True), fire.from_torch(gx_t))
                    fire.sum(y_err).backward()

        # zeta: forward parity (tensor + scalar), q.requires_grad backward parity, & x.requires_grad error
        zx_t = torch.tensor([1.5, 2.0, 3.0, 4.5], dtype=torch.float32)
        zq_t = torch.tensor([0.5, 1.0, 2.25, 4.0], dtype=torch.float32)
        self._close(fire.special.zeta(fire.from_torch(zx_t), fire.from_torch(zq_t)), torch.special.zeta(zx_t, zq_t), tol=1e-4)
        self._close(fire.special.zeta(fire.from_torch(zx_t), 1.0), torch.special.zeta(zx_t, 1.0), tol=1e-4)
        self._close(fire.special.zeta(2.0, fire.from_torch(zq_t)), torch.special.zeta(2.0, zq_t), tol=1e-4)
        zq_rg_t = zq_t.clone().requires_grad_(True)
        w_loss_t(torch.special.zeta(zx_t, zq_rg_t)).backward()
        zq_rg_f = fire.from_torch(zq_t, requires_grad=True)
        w_loss_f(fire.special.zeta(fire.from_torch(zx_t), zq_rg_f)).backward()
        self._close(zq_rg_f.grad, zq_rg_t.grad, tol=1e-4)
        with self.assertRaises(FireError):
            z_err = fire.special.zeta(fire.from_torch(zx_t, requires_grad=True), fire.from_torch(zq_t))
            fire.sum(z_err).backward()

        # All 6 orthogonal polynomials: int n, 1D Tensor n, and 2D broadcast Tensor n
        xo_t = torch.tensor([-0.85, -0.3, 0.0, 0.45, 0.9], dtype=torch.float32)
        xo_col_t = torch.tensor([[-0.7], [0.25], [0.8]], dtype=torch.float32)
        n_1d_t = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
        n_row_t = torch.tensor([[0, 1, 2, 4]], dtype=torch.int64)
        ortho_ops = [
            ("chebyshev_t", fire.special.chebyshev_polynomial_t, torch.special.chebyshev_polynomial_t),
            ("chebyshev_u", fire.special.chebyshev_polynomial_u, torch.special.chebyshev_polynomial_u),
            ("hermite_h", fire.special.hermite_polynomial_h, torch.special.hermite_polynomial_h),
            ("hermite_he", fire.special.hermite_polynomial_he, torch.special.hermite_polynomial_he),
            ("laguerre_l", fire.special.laguerre_polynomial_l, torch.special.laguerre_polynomial_l),
            ("legendre_p", fire.special.legendre_polynomial_p, torch.special.legendre_polynomial_p),
        ]
        for label, fn_f, fn_t in ortho_ops:
            with self.subTest(ortho=label):
                for deg in (-1, 0, 1, 2, 3, 5):
                    self._close(fn_f(fire.from_torch(xo_t), deg), fn_t(xo_t, deg), tol=1e-4)
                self._close(fn_f(fire.from_torch(xo_t), fire.from_torch(n_1d_t)), fn_t(xo_t, n_1d_t), tol=1e-4)
                self._close(fn_f(fire.from_torch(xo_col_t), fire.from_torch(n_row_t)), fn_t(xo_col_t, n_row_t), tol=1e-4)
                self._close(fn_f(0.6, fire.from_torch(n_1d_t)), fn_t(torch.tensor(0.6), n_1d_t), tol=1e-4)

    # ------------------------------------------------------------------
    # 3. Signal Windows Parity
    # ------------------------------------------------------------------

    def test_signal_windows_parity(self) -> None:
        fw = fire.signal.windows
        tw = torch.signal.windows

        for m in (0, 1, 5, 6, 11):
            for sym in (True, False):
                with self.subTest(M=m, sym=sym):
                    self._close(fw.kaiser(m, beta=12.0, sym=sym), tw.kaiser(m, beta=12.0, sym=sym), tol=1e-4)
                    self._close(fw.kaiser(m, beta=4.5, sym=sym, dtype="f64"), tw.kaiser(m, beta=4.5, sym=sym, dtype=torch.float64), tol=1e-6)
                    self._close(fw.gaussian(m, std=1.5, sym=sym), tw.gaussian(m, std=1.5, sym=sym), tol=1e-5)
                    self._close(fw.cosine(m, sym=sym), tw.cosine(m, sym=sym), tol=1e-5)
                    self._close(fw.exponential(m, tau=2.0, sym=sym), tw.exponential(m, tau=2.0, sym=sym), tol=1e-5)
                    if not sym and m >= 5:
                        self._close(
                            fw.exponential(m, center=1.5, tau=2.5, sym=False),
                            tw.exponential(m, center=1.5, tau=2.5, sym=False),
                            tol=1e-5,
                        )

        # Top-level fire.kaiser_window (periodic=True/False)
        for m in (0, 1, 5, 6):
            for periodic in (True, False):
                self._close(
                    fire.kaiser_window(m, periodic=periodic, beta=7.5),
                    torch.kaiser_window(m, periodic=periodic, beta=7.5),
                    tol=1e-4,
                )

        # Convenience classic windows on fire.signal.windows
        for sym in (True, False):
            self._close(fw.hann(6, sym=sym), tw.hann(6, sym=sym), tol=1e-5)
            self._close(fw.hamming(6, sym=sym), tw.hamming(6, sym=sym), tol=1e-5)
            self._close(fw.blackman(6, sym=sym), tw.blackman(6, sym=sym), tol=1e-5)
            self._close(fw.bartlett(6, sym=sym), tw.bartlett(6, sym=sym), tol=1e-5)

        # Invalid argument errors
        with self.assertRaises(FireError):
            fw.exponential(6, center=2.0, sym=True)
        with self.assertRaises(FireError):
            fw.gaussian(6, std=0.0)
        with self.assertRaises(FireError):
            fw.gaussian(6, std=-1.5)
        with self.assertRaises(FireError):
            fw.exponential(6, tau=0.0)
        with self.assertRaises(FireError):
            fw.exponential(6, tau=-2.0)
        with self.assertRaises(FireError):
            fw.kaiser(6, beta=-0.5)
        with self.assertRaises(FireError):
            fw.kaiser(-1)

    # ------------------------------------------------------------------
    # 4. cdist, tensordot, einsum + einsum_path, Search, Histograms, Sets & Grids
    # ------------------------------------------------------------------

    def test_cdist_tensordot_einsum_opt_search_hist_grid_parity(self) -> None:
        # 1. cdist: p=0, 1, 2, 3, inf on 2D and batched 3D + grads
        x1_2d = det_sin([4, 3], 1.0, 1.1)
        x2_2d = det_sin([5, 3], 9.0, 1.3) + 0.35
        x1_3d = det_sin([2, 4, 3], 2.0, 1.0)
        x2_3d = det_sin([2, 5, 3], 11.0, 1.2) + 0.4

        for p_val in (0.0, 1.0, 2.0, 3.0, float("inf")):
            for label, a_t, b_t in [("2d", x1_2d, x2_2d), ("3d", x1_3d, x2_3d)]:
                with self.subTest(op="cdist", p=p_val, shape=label):
                    if p_val == 0.0:
                        # Include an exact matching row pair to test p=0 Hamming distance
                        a_h = a_t.clone()
                        b_h = b_t.clone()
                        if a_h.ndim == 2:
                            b_h[0] = a_h[0]
                        else:
                            b_h[0, 0] = a_h[0, 0]
                        out_t = torch.cdist(a_h, b_h, p=0.0)
                        out_f = fire.cdist(fire.from_torch(a_h), fire.from_torch(b_h), p=0.0)
                        self._close(out_f, out_t, tol=1e-4)
                    else:
                        at = a_t.clone().requires_grad_(True)
                        bt = b_t.clone().requires_grad_(True)
                        out_t = torch.cdist(at, bt, p=p_val, compute_mode="donot_use_mm_for_euclid_dist")
                        w_loss_t(out_t).backward()
                        af = fire.from_torch(a_t, requires_grad=True)
                        bf = fire.from_torch(b_t, requires_grad=True)
                        out_f = fire.cdist(af, bf, p=p_val)
                        w_loss_f(out_f).backward()
                        self._close(out_f, out_t, tol=1e-4)
                        self._close(af.grad, at.grad, tol=2e-4)
                        self._close(bf.grad, bt.grad, tol=2e-4)

        # 2. tensordot: int dims (0, 1, 2) & tuple axes + grads
        td_a = det_sin([2, 3, 4], 15.0, 0.8)
        td_b = det_sin([3, 4, 5], 16.0, 0.8)
        for dims in (0, 1, 2):
            b_arg = td_b if dims == 2 else (det_sin([4, 5], 17.0, 0.8) if dims == 1 else det_sin([2, 2], 18.0, 0.8))
            at = td_a.clone().requires_grad_(True)
            bt = b_arg.clone().requires_grad_(True)
            out_t = torch.tensordot(at, bt, dims=dims)
            w_loss_t(out_t).backward()
            af = fire.from_torch(td_a, requires_grad=True)
            bf = fire.from_torch(b_arg, requires_grad=True)
            out_f = fire.tensordot(af, bf, dims=dims)
            w_loss_f(out_f).backward()
            self._close(out_f, out_t, tol=1e-4)
            self._close(af.grad, at.grad, tol=1e-4)
            self._close(bf.grad, bt.grad, tol=1e-4)

        td_c = det_sin([4, 5, 2], 19.0, 0.7)
        at = td_a.clone().requires_grad_(True)
        ct = td_c.clone().requires_grad_(True)
        out_t = torch.tensordot(at, ct, dims=([2, 0], [0, 2]))
        w_loss_t(out_t).backward()
        af = fire.from_torch(td_a, requires_grad=True)
        cf = fire.from_torch(td_c, requires_grad=True)
        out_f = fire.tensordot(af, cf, dims=([2, 0], [0, 2]))
        w_loss_f(out_f).backward()
        self._close(out_f, out_t, tol=1e-4)
        self._close(af.grad, at.grad, tol=1e-4)
        self._close(cf.grad, ct.grad, tol=1e-4)

        # 3. einsum + einsum_path optimization on [2, 64] x [64, 64] x [64, 2]
        ea = det_sin([2, 64], 21.0, 0.3)
        eb = det_sin([64, 64], 22.0, 0.2)
        ec = det_sin([64, 2], 23.0, 0.3)
        ea_f = fire.from_torch(ea, requires_grad=True)
        eb_f = fire.from_torch(eb, requires_grad=True)
        ec_f = fire.from_torch(ec, requires_grad=True)
        path = fire.einsum_path("ij,jk,kl->il", ea_f, eb_f, ec_f)
        self.assertLess(path["optimized_flops"], path["naive_flops"])
        self.assertEqual(len(path["pairs"]), 2)

        ea_t = ea.clone().requires_grad_(True)
        eb_t = eb.clone().requires_grad_(True)
        ec_t = ec.clone().requires_grad_(True)
        ein_t = torch.einsum("ij,jk,kl->il", ea_t, eb_t, ec_t)
        w_loss_t(ein_t).backward()
        ein_f = fire.einsum("ij,jk,kl->il", ea_f, eb_f, ec_f)
        w_loss_f(ein_f).backward()
        self._close(ein_f, ein_t, tol=1e-3)
        self._close(ea_f.grad, ea_t.grad, tol=1e-3)
        self._close(eb_f.grad, eb_t.grad, tol=1e-3)
        self._close(ec_f.grad, ec_t.grad, tol=1e-3)

        # 4. searchsorted (1D & 2D, left/right, out_int32, scalar) & bucketize
        seq_1d = torch.tensor([1.0, 3.0, 3.0, 5.0, 7.0], dtype=torch.float32)
        vals_1d = torch.tensor([[0.5, 1.0, 3.0, 4.0, 7.0, 9.0]], dtype=torch.float32)
        seq_2d = torch.tensor([[1.0, 2.0, 4.0, 8.0], [0.0, 3.0, 3.0, 6.0]], dtype=torch.float32)
        vals_2d = torch.tensor([[0.0, 2.0, 5.0], [3.0, 6.0, 9.0]], dtype=torch.float32)

        for side in ("left", "right"):
            for out_i32 in (False, True):
                res_1d_f = fire.searchsorted(fire.from_torch(seq_1d), fire.from_torch(vals_1d), side=side, out_int32=out_i32)
                res_1d_t = torch.searchsorted(seq_1d, vals_1d, side=side, out_int32=out_i32)
                self.assertEqual(res_1d_f.dtype, "i32" if out_i32 else "i64")
                self._close(res_1d_f, res_1d_t, tol=0.0)

                res_2d_f = fire.searchsorted(fire.from_torch(seq_2d), fire.from_torch(vals_2d), side=side, out_int32=out_i32)
                res_2d_t = torch.searchsorted(seq_2d, vals_2d, side=side, out_int32=out_i32)
                self._close(res_2d_f, res_2d_t, tol=0.0)

                buck_f = fire.bucketize(fire.from_torch(vals_1d), fire.from_torch(seq_1d), right=(side == "right"), out_int32=out_i32)
                buck_t = torch.bucketize(vals_1d, seq_1d, right=(side == "right"), out_int32=out_i32)
                self._close(buck_f, buck_t, tol=0.0)

        self._close(fire.searchsorted(fire.from_torch(seq_1d), 3.0, side="right"), torch.searchsorted(seq_1d, 3.0, side="right"), tol=0.0)
        # Exact float scalar comparison against i64 sequence + bool sequence + bucketize scalar
        seq_i64 = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        self._close(fire.searchsorted(fire.from_torch(seq_i64), 2.5), torch.searchsorted(seq_i64, 2.5), tol=0.0)
        self._close(fire.bucketize(1.5, fire.from_torch(seq_i64)), torch.bucketize(1.5, seq_i64), tol=0.0)
        seq_bool = torch.tensor([False, True], dtype=torch.bool)
        for sv in (-0.5, 1.5, -1, 2):
            self._close(fire.searchsorted(fire.from_torch(seq_bool), sv), torch.searchsorted(seq_bool, sv), tol=0.0)
            self._close(fire.bucketize(sv, fire.from_torch(seq_bool)), torch.bucketize(sv, seq_bool), tol=0.0)
        with self.assertRaises(FireError):
            fire.searchsorted(fire.from_torch(seq_1d), fire.from_torch(vals_1d), side="left", right=True)
        with self.assertRaises(FireError):
            fire.tensordot(fire.from_torch(td_a), fire.from_torch(td_b), dims=1.5)  # type: ignore[arg-type]

        # 5. histc & histogram (uniform, explicit edges, weight, density)
        h_in = torch.tensor([-1.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.5], dtype=torch.float32)
        h_wt = torch.tensor([1.0, 2.0, 0.5, 1.5, 3.0, 1.0, 2.5, 0.5, 1.0, 2.0], dtype=torch.float32)
        self._close(fire.histc(fire.from_torch(h_in), bins=5, min=0.0, max=0.0), torch.histc(h_in, bins=5, min=0.0, max=0.0), tol=1e-5)
        self._close(fire.histc(fire.from_torch(h_in), bins=6, min=0.0, max=3.0), torch.histc(h_in, bins=6, min=0.0, max=3.0), tol=1e-5)

        h1_f = fire.histogram(fire.from_torch(h_in), bins=5)
        h1_t = torch.histogram(h_in, bins=5)
        self._close(h1_f.hist, h1_t.hist, tol=1e-5)
        self._close(h1_f.bin_edges, h1_t.bin_edges, tol=1e-5)

        h2_f = fire.histogram(fire.from_torch(h_in), bins=4, range=(0.0, 3.0), weight=fire.from_torch(h_wt), density=True)
        h2_t = torch.histogram(h_in, bins=4, range=(0.0, 3.0), weight=h_wt, density=True)
        self._close(h2_f.hist, h2_t.hist, tol=1e-4)
        self._close(h2_f.bin_edges, h2_t.bin_edges, tol=1e-5)

        edges = torch.tensor([-2.0, 0.0, 1.0, 3.0, 5.0], dtype=torch.float32)
        h3_f = fire.histogram(fire.from_torch(h_in), bins=fire.from_torch(edges), weight=fire.from_torch(h_wt), density=True)
        h3_t = torch.histogram(h_in, bins=edges, weight=h_wt, density=True)
        self._close(h3_f.hist, h3_t.hist, tol=1e-4)
        self._close(h3_f.bin_edges, h3_t.bin_edges, tol=1e-5)

        # 6. isin (invert=False/True + attached method)
        el = torch.tensor([[1, 2, 3], [4, 5, 1]], dtype=torch.int64)
        te = torch.tensor([1, 3, 5], dtype=torch.int64)
        for inv in (False, True):
            self._close(fire.isin(fire.from_torch(el), fire.from_torch(te), invert=inv), torch.isin(el, te, invert=inv), tol=0.0)
            self._close(fire.from_torch(el).isin(fire.from_torch(te), assume_unique=True, invert=inv), torch.isin(el, te, assume_unique=True, invert=inv), tol=0.0)

        # 7. meshgrid (ij / xy), cartesian_prod, block_diag (+ grads), vander
        g1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        g2 = torch.tensor([4.0, 5.0], dtype=torch.float32)
        g3 = torch.tensor([6.0, 7.0, 8.0, 9.0], dtype=torch.float32)
        for idx_mode in ("ij", "xy"):
            mf = fire.meshgrid(fire.from_torch(g1), fire.from_torch(g2), fire.from_torch(g3), indexing=idx_mode)
            mt = torch.meshgrid(g1, g2, g3, indexing=idx_mode)
            self.assertEqual(len(mf), len(mt))
            for a_f, a_t in zip(mf, mt):
                self._close(a_f, a_t, tol=0.0)

        self._close(
            fire.cartesian_prod(fire.from_torch(g1), fire.from_torch(g2), fire.from_torch(g3)),
            torch.cartesian_prod(g1, g2, g3),
            tol=0.0,
        )

        bd0 = torch.tensor(2.5, dtype=torch.float32)
        bd1 = det_sin([3], 31.0, 1.0)
        bd2 = det_sin([2, 2], 32.0, 1.0)
        bd_t_in = [bd0.clone().requires_grad_(True), bd1.clone().requires_grad_(True), bd2.clone().requires_grad_(True)]
        bd_out_t = torch.block_diag(*bd_t_in)
        w_loss_t(bd_out_t).backward()
        bd_f_in = [fire.from_torch(t.detach(), requires_grad=True) for t in bd_t_in]
        bd_out_f = fire.block_diag(*bd_f_in)
        w_loss_f(bd_out_f).backward()
        self._close(bd_out_f, bd_out_t, tol=1e-5)
        for fi, ti in zip(bd_f_in, bd_t_in):
            self._close(fi.grad, ti.grad, tol=1e-5)

        vx = torch.tensor([1.0, 2.0, -3.0, 0.5], dtype=torch.float32)
        for inc in (False, True):
            self._close(fire.vander(fire.from_torch(vx), increasing=inc), torch.vander(vx, increasing=inc), tol=1e-4)
            self._close(fire.vander(fire.from_torch(vx), N=3, increasing=inc), torch.vander(vx, N=3, increasing=inc), tol=1e-4)

    # ------------------------------------------------------------------
    # 5. Scans, Calculus, Float Manip, GCD/LCM, Bitwise & Layout Helpers Parity
    # ------------------------------------------------------------------

    def test_scan_calculus_float_manip_gcd_bitwise_layout_parity(self) -> None:
        # 1. cummax & cummin (ties, NaN, I64 indices, grads, attached methods)
        cm_ties = torch.tensor([[1.0, 3.0, 3.0, 2.0, 3.0], [5.0, 2.0, 2.0, 4.0, 2.0]], dtype=torch.float32)
        cm_nan = torch.tensor([[1.0, float("nan"), 5.0, 2.0], [3.0, 1.0, float("nan"), 0.5]], dtype=torch.float32)
        for op_name, fn_f, fn_t in [
            ("cummax", fire.cummax, torch.cummax),
            ("cummin", fire.cummin, torch.cummin),
        ]:
            with self.subTest(op=op_name):
                # Tie-breaking + grads along dim=1 and dim=0
                for d in (0, 1):
                    xt = cm_ties.clone().requires_grad_(True)
                    rt = fn_t(xt, dim=d)
                    w_loss_t(rt.values).backward()
                    xf = fire.from_torch(cm_ties, requires_grad=True)
                    rf = fn_f(xf, dim=d)
                    w_loss_f(rf.values).backward()
                    self.assertEqual(rf.indices.dtype, "i64")
                    self._close(rf.values, rt.values, tol=1e-5)
                    self._close(rf.indices, rt.indices, tol=0.0)
                    self._close(xf.grad, xt.grad, tol=1e-5)
                # NaN propagation parity
                r_nan_t = fn_t(cm_nan, dim=1)
                r_nan_f = getattr(fire.from_torch(cm_nan), op_name)(1)
                self._close(r_nan_f.values, r_nan_t.values, tol=1e-5, equal_nan=True)
                self._close(r_nan_f.indices, r_nan_t.indices, tol=0.0)

        # 2. logcumsumexp (+ grads & numerical stability)
        lce_x = torch.tensor([[100.0, 101.0, 99.5, 102.0], [-5.0, -1.0, 0.5, -2.0]], dtype=torch.float32)
        for d in (0, 1):
            xt = lce_x.clone().requires_grad_(True)
            yt = torch.logcumsumexp(xt, dim=d)
            w_loss_t(yt).backward()
            xf = fire.from_torch(lce_x, requires_grad=True)
            yf = xf.logcumsumexp(d) if d == 1 else fire.logcumsumexp(xf, dim=d)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=1e-4)
            self._close(xf.grad, xt.grad, tol=1e-4)

        # 3. diff (n=0, 1, 2, prepend/append + grads + attached method)
        dx_t = det_sin([3, 5], 40.0, 1.2)
        prep_t = det_sin([3, 2], 41.0, 0.9)
        app_t = det_sin([3, 1], 42.0, 0.7)
        # n=0 identity + grad
        xt0 = dx_t.clone().requires_grad_(True)
        yt0 = torch.diff(xt0, n=0, dim=-1)
        w_loss_t(yt0).backward()
        xf0 = fire.from_torch(dx_t, requires_grad=True)
        yf0 = fire.diff(xf0, n=0, dim=-1)
        w_loss_f(yf0).backward()
        self._close(yf0, yt0, tol=1e-5)
        self._close(xf0.grad, xt0.grad, tol=1e-5)

        for n_ord in (1, 2):
            xt = dx_t.clone().requires_grad_(True)
            pt = prep_t.clone().requires_grad_(True)
            at = app_t.clone().requires_grad_(True)
            yt = torch.diff(xt, n=n_ord, dim=-1, prepend=pt, append=at)
            w_loss_t(yt).backward()
            xf = fire.from_torch(dx_t, requires_grad=True)
            pf = fire.from_torch(prep_t, requires_grad=True)
            af = fire.from_torch(app_t, requires_grad=True)
            yf = xf.diff(n=n_ord, dim=-1, prepend=pf, append=af) if n_ord == 1 else fire.diff(xf, n=n_ord, dim=-1, prepend=pf, append=af)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=1e-4)
            self._close(xf.grad, xt.grad, tol=1e-4)
            self._close(pf.grad, pt.grad, tol=1e-4)
            self._close(af.grad, at.grad, tol=1e-4)

        # Also check prepend-only, append-only, and dim=0
        self._close(
            fire.diff(fire.from_torch(dx_t), n=1, dim=-1, prepend=fire.from_torch(prep_t)),
            torch.diff(dx_t, n=1, dim=-1, prepend=prep_t),
            tol=1e-5,
        )
        self._close(
            fire.diff(fire.from_torch(dx_t), n=1, dim=-1, append=fire.from_torch(app_t)),
            torch.diff(dx_t, n=1, dim=-1, append=app_t),
            tol=1e-5,
        )
        self._close(fire.diff(fire.from_torch(dx_t), n=1, dim=0), torch.diff(dx_t, n=1, dim=0), tol=1e-5)

        # 4. trapezoid & cumulative_trapezoid (dx & explicit x + grads on y and x)
        ty_t = det_sin([3, 5], 43.0, 1.1)
        tx_1d = torch.tensor([0.0, 0.3, 1.1, 2.4, 4.0], dtype=torch.float32)
        tx_2d = tx_1d.unsqueeze(0) + torch.tensor([[0.0], [0.2], [0.5]], dtype=torch.float32)
        for name, fn_f, fn_t in [
            ("trapezoid", fire.trapezoid, torch.trapezoid),
            ("cumulative_trapezoid", fire.cumulative_trapezoid, torch.cumulative_trapezoid),
        ]:
            with self.subTest(op=name):
                # Uniform dx
                yt_in = ty_t.clone().requires_grad_(True)
                ot = fn_t(yt_in, dx=0.35, dim=-1)
                w_loss_t(ot).backward()
                yf_in = fire.from_torch(ty_t, requires_grad=True)
                of = fn_f(yf_in, dx=0.35, dim=-1)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-4)
                self._close(yf_in.grad, yt_in.grad, tol=1e-4)

                # Explicit x (1D broadcast & 2D)
                for x_coord in (tx_1d, tx_2d):
                    yt_in = ty_t.clone().requires_grad_(True)
                    xt_in = x_coord.clone().requires_grad_(True)
                    ot = fn_t(yt_in, xt_in, dim=-1)
                    w_loss_t(ot).backward()
                    yf_in = fire.from_torch(ty_t, requires_grad=True)
                    xf_in = fire.from_torch(x_coord, requires_grad=True)
                    of = fn_f(yf_in, xf_in, dim=-1)
                    w_loss_f(of).backward()
                    self._close(of, ot, tol=1e-4)
                    self._close(yf_in.grad, yt_in.grad, tol=1e-4)
                    self._close(xf_in.grad, xt_in.grad, tol=1e-4)

        # 5. hypot (incl. (0, 0) NaN grad parity!), copysign (+ grads & scalar), nextafter, heaviside, frexp, ldexp
        ha_t = torch.tensor([0.0, 3.0, -4.0], dtype=torch.float32, requires_grad=True)
        hb_t = torch.tensor([0.0, 4.0, 3.0], dtype=torch.float32, requires_grad=True)
        hy_t = torch.hypot(ha_t, hb_t)
        hy_t.sum().backward()
        ha_f = fire.from_torch(ha_t.detach(), requires_grad=True)
        hb_f = fire.from_torch(hb_t.detach(), requires_grad=True)
        hy_f = ha_f.hypot(hb_f)
        fire.sum(hy_f).backward()
        self._close(hy_f, hy_t, tol=1e-5)
        self.assertTrue(math.isnan(ha_f.grad.tolist()[0]))
        self.assertTrue(math.isnan(hb_f.grad.tolist()[0]))
        self._close(ha_f.grad, ha_t.grad, tol=1e-5, equal_nan=True)
        self._close(hb_f.grad, hb_t.grad, tol=1e-5, equal_nan=True)

        cs_a = torch.tensor([-2.5, 1.5, -0.5, 3.0], dtype=torch.float32)
        cs_b = torch.tensor([1.0, -2.0, -3.0, 4.0], dtype=torch.float32)
        cs_at = cs_a.clone().requires_grad_(True)
        cs_bt = cs_b.clone().requires_grad_(True)
        cs_yt = torch.copysign(cs_at, cs_bt)
        w_loss_t(cs_yt).backward()
        cs_af = fire.from_torch(cs_a, requires_grad=True)
        cs_bf = fire.from_torch(cs_b, requires_grad=True)
        cs_yf = fire.copysign(cs_af, cs_bf)
        w_loss_f(cs_yf).backward()
        self._close(cs_yf, cs_yt, tol=1e-5)
        self._close(cs_af.grad, cs_at.grad, tol=1e-5)
        self._close(cs_bf.grad, cs_bt.grad, tol=1e-5)
        self._close(fire.from_torch(cs_a).copysign(-1.0), torch.copysign(cs_a, -1.0), tol=0.0)

        na_a = torch.tensor([-1.0, 0.0, 0.0, 1.0, 2.5], dtype=torch.float32)
        na_b = torch.tensor([0.0, 1.0, -1.0, 1.0, float("inf")], dtype=torch.float32)
        self._close(fire.from_torch(na_a).nextafter(fire.from_torch(na_b)), torch.nextafter(na_a, na_b), tol=0.0)

        hv_x = torch.tensor([-2.0, 0.0, 3.5, -0.0], dtype=torch.float32)
        hv_v = torch.tensor([0.5, 0.75, 0.25, 0.9], dtype=torch.float32)
        self._close(fire.from_torch(hv_x).heaviside(fire.from_torch(hv_v)), torch.heaviside(hv_x, hv_v), tol=0.0)

        fx_in = torch.tensor([-8.0, -0.75, 0.0, 0.5, 3.25, 1024.0], dtype=torch.float32)
        fx_f = fire.from_torch(fx_in).frexp()
        fx_t = torch.frexp(fx_in)
        self.assertEqual(fx_f.exponent.dtype, "i32")
        self._close(fx_f.mantissa, fx_t.mantissa, tol=0.0)
        self._close(fx_f.exponent, fx_t.exponent, tol=0.0)

        ld_mt = fx_t.mantissa.clone().requires_grad_(True)
        ld_yt = torch.ldexp(ld_mt, fx_t.exponent)
        w_loss_t(ld_yt).backward()
        ld_mf = fire.from_torch(fx_t.mantissa, requires_grad=True)
        ld_yf = ld_mf.ldexp(fx_f.exponent)
        w_loss_f(ld_yf).backward()
        self._close(ld_yf, fx_in, tol=0.0)
        self._close(ld_mf.grad, ld_mt.grad, tol=1e-4)

        # 6. gcd & lcm (i32 & i64 + scalar + attached)
        for dt_t in (torch.int32, torch.int64):
            ga = torch.tensor([12, -18, 0, 21, -35], dtype=dt_t)
            gb = torch.tensor([8, 24, 5, 0, -14], dtype=dt_t)
            self._close(fire.gcd(fire.from_torch(ga), fire.from_torch(gb)), torch.gcd(ga, gb), tol=0.0)
            self._close(fire.lcm(fire.from_torch(ga), fire.from_torch(gb)), torch.lcm(ga, gb), tol=0.0)
            self._close(fire.from_torch(ga).gcd(fire.from_torch(gb)), torch.gcd(ga, gb), tol=0.0)
            self._close(fire.from_torch(ga).lcm(6), torch.lcm(ga, torch.tensor(6, dtype=dt_t)), tol=0.0)

        # 7. All bitwise ops & Python dunders (&, |, ^, ~, <<, >>) on I32, U8, I8, Bool + scalar operands
        int_bw_cases = [
            (torch.int32, [15, -12, 255, 0, 1024], [51, 7, 170, 3, 15], [1, 2, 0, 3, 4], 13),
            (torch.uint8, [15, 240, 170, 0, 85], [51, 15, 204, 255, 102], [1, 2, 0, 3, 1], 15),
            (torch.int8, [15, -12, 63, 0, -64], [51, 7, -86, 3, 15], [1, 2, 0, 3, 1], 7),
        ]
        for dt_t, va, vb, vs, sc in int_bw_cases:
            with self.subTest(bitwise_dtype=str(dt_t)):
                at = torch.tensor(va, dtype=dt_t)
                bt = torch.tensor(vb, dtype=dt_t)
                st = torch.tensor(vs, dtype=dt_t)
                af, bf, sf = fire.from_torch(at), fire.from_torch(bt), fire.from_torch(st)
                # Tensor-Tensor dunders, functions, and methods
                self._close(af & bf, at & bt, tol=0.0)
                self._close(af | bf, at | bt, tol=0.0)
                self._close(af ^ bf, at ^ bt, tol=0.0)
                self._close(~af, ~at, tol=0.0)
                self._close(af << sf, at << st, tol=0.0)
                self._close(af >> sf, at >> st, tol=0.0)
                self._close(fire.bitwise_and(af, bf), torch.bitwise_and(at, bt), tol=0.0)
                self._close(fire.bitwise_or(af, bf), torch.bitwise_or(at, bt), tol=0.0)
                self._close(fire.bitwise_xor(af, bf), torch.bitwise_xor(at, bt), tol=0.0)
                self._close(fire.bitwise_not(af), torch.bitwise_not(at), tol=0.0)
                self._close(af.bitwise_left_shift(sf), torch.bitwise_left_shift(at, st), tol=0.0)
                self._close(af.bitwise_right_shift(sf), torch.bitwise_right_shift(at, st), tol=0.0)
                # Scalar RHS & reverse LHS dunders
                self._close(af & sc, at & sc, tol=0.0)
                self._close(sc & af, sc & at, tol=0.0)
                self._close(af | sc, at | sc, tol=0.0)
                self._close(sc | af, sc | at, tol=0.0)
                self._close(af ^ sc, at ^ sc, tol=0.0)
                self._close(sc ^ af, sc ^ at, tol=0.0)
                self._close(af << 1, at << 1, tol=0.0)
                self._close(af >> 1, at >> 1, tol=0.0)
                self._close(16 >> sf, torch.bitwise_right_shift(torch.tensor(16, dtype=dt_t), st), tol=0.0)
                self._close(3 << sf, torch.bitwise_left_shift(torch.tensor(3, dtype=dt_t), st), tol=0.0)

        ba_t = torch.tensor([True, True, False, False], dtype=torch.bool)
        bb_t = torch.tensor([True, False, True, False], dtype=torch.bool)
        ba_f, bb_f = fire.from_torch(ba_t), fire.from_torch(bb_t)
        self._close(ba_f & bb_f, ba_t & bb_t, tol=0.0)
        self._close(ba_f | bb_f, ba_t | bb_t, tol=0.0)
        self._close(ba_f ^ bb_f, ba_t ^ bb_t, tol=0.0)
        self._close(~ba_f, ~ba_t, tol=0.0)
        self._close(ba_f & True, ba_t & True, tol=0.0)
        self._close(False | ba_f, False | ba_t, tol=0.0)
        self._close(True ^ ba_f, True ^ ba_t, tol=0.0)
        # Bool tensor with non-bool int scalar promotes to integer like PyTorch
        self._close(ba_f & 3, ba_t & 3, tol=0.0)
        self._close(3 ^ ba_f, 3 ^ ba_t, tol=0.0)
        # Narrow integer tensors preserve dtype via wrapping cast (exact PyTorch category promotion)
        u8_t = torch.tensor([1, 3, 5], dtype=torch.uint8)
        i8_t = torch.tensor([-1, 1, 5], dtype=torch.int8)
        i32_t = torch.tensor([-1, 1, 5], dtype=torch.int32)
        u8_f, i8_f, i32_f = fire.from_torch(u8_t), fire.from_torch(i8_t), fire.from_torch(i32_t)
        self._close(u8_f & ~1, u8_t & ~1, tol=0.0)
        self._close(u8_f | -1, u8_t | -1, tol=0.0)
        self._close(u8_f | 256, u8_t | 256, tol=0.0)
        self._close(256 >> u8_f, 256 >> u8_t, tol=0.0)
        self._close(u8_f << 256, u8_t << 256, tol=0.0)
        self._close(i8_f & 0xFF, i8_t & 0xFF, tol=0.0)
        self._close(i8_f | 200, i8_t | 200, tol=0.0)
        self._close(i32_f & 0x80000000, i32_t & 0x80000000, tol=0.0)
        self._close(i32_f & 0xFFFFFFFF, i32_t & 0xFFFFFFFF, tol=0.0)

        # 8. Layout helpers: hstack, vstack/row_stack, dstack, column_stack, tensor_split, rot90, broadcast_tensors
        v1 = det_sin([3], 50.0, 1.0)
        v2 = det_sin([3], 51.0, 1.0)
        m1 = det_sin([2, 3], 52.0, 1.0)
        m2 = det_sin([2, 3], 53.0, 1.0)
        for name, fn_f, fn_t, pair in [
            ("hstack_1d", fire.hstack, torch.hstack, (v1, v2)),
            ("hstack_2d", fire.hstack, torch.hstack, (m1, m2)),
            ("vstack_1d", fire.vstack, torch.vstack, (v1, v2)),
            ("row_stack_2d", fire.row_stack, torch.row_stack, (m1, m2)),
            ("dstack_2d", fire.dstack, torch.dstack, (m1, m2)),
            ("column_stack_1d", fire.column_stack, torch.column_stack, (v1, v2)),
            ("column_stack_2d", fire.column_stack, torch.column_stack, (m1, m2)),
        ]:
            with self.subTest(layout=name):
                a_t = pair[0].clone().requires_grad_(True)
                b_t = pair[1].clone().requires_grad_(True)
                ot = fn_t([a_t, b_t])
                w_loss_t(ot).backward()
                a_f = fire.from_torch(pair[0], requires_grad=True)
                b_f = fire.from_torch(pair[1], requires_grad=True)
                of = fn_f([a_f, b_f])
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-5)
                self._close(a_f.grad, a_t.grad, tol=1e-5)
                self._close(b_f.grad, b_t.grad, tol=1e-5)

        sp_in = det_sin([7, 5], 54.0, 1.0)
        for spec, dim in [(3, 0), (4, 1), ([2, 5], 0), (torch.tensor([1, 4], dtype=torch.int64), 1)]:
            sp_t = torch.tensor_split(sp_in, spec, dim=dim)
            f_spec = fire.from_torch(spec) if isinstance(spec, torch.Tensor) else spec
            sp_f = fire.from_torch(sp_in).tensor_split(f_spec, dim=dim)
            self.assertEqual(len(sp_f), len(sp_t))
            for cf, ct in zip(sp_f, sp_t):
                self._close(cf, ct, tol=0.0)
        # More sections than dim size -> trailing empty chunks
        empty_sp_t = torch.tensor_split(det_sin([2], 55.0, 1.0), 4, dim=0)
        empty_sp_f = fire.tensor_split(fire.from_torch(det_sin([2], 55.0, 1.0)), 4, dim=0)
        self.assertEqual([c.shape for c in empty_sp_f], [tuple(c.shape) for c in empty_sp_t])
        with self.assertRaises(FireError):
            fire.tensor_split(fire.from_torch(sp_in), [1.5], dim=0)  # type: ignore[list-item]

        r_in = det_sin([2, 3, 4], 56.0, 1.0)
        for k in (1, -1, 2):
            rt_in = r_in.clone().requires_grad_(True)
            ry_t = torch.rot90(rt_in, k=k, dims=(1, 2))
            w_loss_t(ry_t).backward()
            rf_in = fire.from_torch(r_in, requires_grad=True)
            ry_f = rf_in.rot90(k=k, dims=(1, 2))
            w_loss_f(ry_f).backward()
            self._close(ry_f, ry_t, tol=1e-5)
            self._close(rf_in.grad, rt_in.grad, tol=1e-5)

        bt1 = det_sin([3, 1, 4], 57.0, 1.0)
        bt2 = det_sin([1, 2, 1], 58.0, 1.0)
        bt3 = det_sin([4], 59.0, 1.0)
        b_ins_t = [t.clone().requires_grad_(True) for t in (bt1, bt2, bt3)]
        b_outs_t = torch.broadcast_tensors(*b_ins_t)
        sum(w_loss_t(o) for o in b_outs_t).backward()
        b_ins_f = [fire.from_torch(t, requires_grad=True) for t in (bt1, bt2, bt3)]
        b_outs_f = fire.broadcast_tensors(*b_ins_f)
        loss_bf = w_loss_f(b_outs_f[0]) + w_loss_f(b_outs_f[1]) + w_loss_f(b_outs_f[2])
        loss_bf.backward()
        for of, ot, if_, it_ in zip(b_outs_f, b_outs_t, b_ins_f, b_ins_t):
            self._close(of, ot, tol=1e-5)
            self._close(if_.grad, it_.grad, tol=1e-5)

    # ------------------------------------------------------------------
    # 6. Complex Linear Algebra & General Eigendecomposition Parity
    # ------------------------------------------------------------------

    def test_complex_linalg_and_general_eig_parity(self) -> None:
        # 1. General eig & eigvals: 2x2 rotation [[0,-1],[1,0]], 3x3 real, 3x3 complex
        rot2_f32 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float32)
        rot2_f64 = rot2_f32.to(torch.float64)
        real3 = torch.tensor(
            [[1.0, 2.0, -1.0], [0.5, -1.5, 2.0], [1.5, 0.25, 0.75]],
            dtype=torch.float32,
        )
        cplx3_64 = torch.tensor(
            [
                [2.0 + 1.0j, 0.5 - 0.8j, -0.3 + 0.4j],
                [0.4 + 0.6j, -1.2 + 0.9j, 0.7 - 0.5j],
                [-0.6 - 0.2j, 0.8 + 0.3j, 1.5 - 1.1j],
            ],
            dtype=torch.complex64,
        )
        cplx3_128 = cplx3_64.to(torch.complex128)

        eig_cases = [
            ("rot2_f32", rot2_f32, "c64", 1e-4),
            ("rot2_f64", rot2_f64, "c128", 1e-6),
            ("real3_f32", real3, "c64", 1e-4),
            ("cplx3_c64", cplx3_64, "c64", 1e-4),
            ("cplx3_c128", cplx3_128, "c128", 1e-6),
        ]
        for label, a_t, exp_cdt, tol in eig_cases:
            with self.subTest(eig=label):
                a_f = fire.from_torch(a_t)
                res_f = fire.linalg.eig(a_f)
                w_only_f = fire.linalg.eigvals(a_f)
                self.assertEqual(res_f.eigenvalues.dtype, exp_cdt)
                self.assertEqual(res_f.eigenvectors.dtype, exp_cdt)
                self.assertEqual(w_only_f.dtype, exp_cdt)

                w_t = torch.linalg.eigvals(a_t)
                w_f_t = res_f.eigenvalues.to_torch()
                v_f_t = res_f.eigenvectors.to_torch()
                torch.testing.assert_close(sort_complex_1d(w_f_t), sort_complex_1d(w_t), rtol=tol, atol=tol)
                torch.testing.assert_close(sort_complex_1d(w_only_f.to_torch()), sort_complex_1d(w_t), rtol=tol, atol=tol)

                # Verify ||A V - V diag(W)|| < 1e-4
                a_c = a_t.to(dtype=w_f_t.dtype)
                resid = torch.linalg.matrix_norm(a_c @ v_f_t - v_f_t @ torch.diag(w_f_t)).item()
                self.assertLess(resid, 1e-4)

        # 2. Full Complex64 & Complex128 linear algebra suite with strict return dtype verification
        for c_dt, r_dt, c_str, r_str, tol in [
            (torch.complex64, torch.float32, "c64", "f32", 2e-4),
            (torch.complex128, torch.float64, "c128", "f64", 1e-6),
        ]:
            with self.subTest(complex_dtype=c_str):
                a_t = det_complex([3, 3], 61.0, 0.7, dtype=c_dt) + 3.0 * torch.eye(3, dtype=c_dt)
                b_t = det_complex([3, 2], 62.0, 0.8, dtype=c_dt)
                b_row_t = det_complex([2, 3], 63.0, 0.8, dtype=c_dt)
                rect_t = det_complex([5, 3], 64.0, 0.9, dtype=c_dt)
                rect_b_t = det_complex([5, 2], 65.0, 0.9, dtype=c_dt)
                h_t = a_t @ a_t.conj().T + 2.0 * torch.eye(3, dtype=c_dt)
                a_f = fire.from_torch(a_t)
                b_f = fire.from_torch(b_t)
                b_row_f = fire.from_torch(b_row_t)
                rect_f = fire.from_torch(rect_t)
                rect_b_f = fire.from_torch(rect_b_t)
                h_f = fire.from_torch(h_t)

                # matmul
                mm_f = fire.matmul(a_f, b_f)
                self.assertEqual(mm_f.dtype, c_str)
                self._close(mm_f, a_t @ b_t, tol=tol)

                # cholesky (lower & upper)
                for upper in (False, True):
                    ch_f = fire.linalg.cholesky(h_f, upper=upper)
                    self.assertEqual(ch_f.dtype, c_str)
                    self._close(ch_f, torch.linalg.cholesky(h_t, upper=upper), tol=tol)

                # lu, lu_factor, lu_solve
                lu_f = fire.linalg.lu(a_f)
                self.assertEqual((lu_f.P.dtype, lu_f.L.dtype, lu_f.U.dtype), (c_str, c_str, c_str))
                p_t, l_t, u_t = lu_f.P.to_torch(), lu_f.L.to_torch(), lu_f.U.to_torch()
                torch.testing.assert_close(p_t @ l_t @ u_t, a_t, rtol=tol, atol=tol)

                luf_f = fire.linalg.lu_factor(a_f)
                self.assertEqual(luf_f.LU.dtype, c_str)
                for left, adj in [(True, False), (True, True), (False, False)]:
                    rhs_f = b_f if left else b_row_f
                    rhs_t = b_t if left else b_row_t
                    luf_t = torch.linalg.lu_factor(a_t)
                    sol_f = fire.linalg.lu_solve(luf_f.LU, luf_f.pivots, rhs_f, left=left, adjoint=adj)
                    sol_t = torch.linalg.lu_solve(luf_t.LU, luf_t.pivots, rhs_t, left=left, adjoint=adj)
                    self.assertEqual(sol_f.dtype, c_str)
                    self._close(sol_f, sol_t, tol=tol)

                # solve (left=True & False)
                sv_l = fire.linalg.solve(a_f, b_f, left=True)
                self.assertEqual(sv_l.dtype, c_str)
                self._close(sv_l, torch.linalg.solve(a_t, b_t, left=True), tol=tol)
                sv_r = fire.linalg.solve(a_f, b_row_f, left=False)
                self.assertEqual(sv_r.dtype, c_str)
                self._close(sv_r, torch.linalg.solve(a_t, b_row_t, left=False), tol=tol)

                # solve_triangular
                tri_u = torch.triu(a_t)
                tri_l = torch.tril(a_t)
                st_u = fire.linalg.solve_triangular(fire.from_torch(tri_u), b_f, upper=True)
                self.assertEqual(st_u.dtype, c_str)
                self._close(st_u, torch.linalg.solve_triangular(tri_u, b_t, upper=True), tol=tol)
                st_lu = fire.linalg.solve_triangular(fire.from_torch(tri_l), b_f, upper=False, unitriangular=True)
                self.assertEqual(st_lu.dtype, c_str)
                self._close(st_lu, torch.linalg.solve_triangular(tri_l, b_t, upper=False, unitriangular=True), tol=tol)

                # inv & inv_ex
                inv_f = fire.linalg.inv(a_f)
                self.assertEqual(inv_f.dtype, c_str)
                self._close(inv_f, torch.linalg.inv(a_t), tol=tol)
                invex_f = fire.linalg.inv_ex(a_f)
                self.assertEqual(invex_f.inverse.dtype, c_str)
                self.assertEqual(int(invex_f.info.item()), 0)
                self._close(invex_f.inverse, torch.linalg.inv(a_t), tol=tol)
                sing_f = fire.from_torch(torch.zeros((2, 2), dtype=c_dt))
                sing_ex = fire.linalg.inv_ex(sing_f, check_errors=False)
                self.assertGreater(int(sing_ex.info.item()), 0)

                # pinv
                pinv_f = fire.linalg.pinv(rect_f)
                self.assertEqual(pinv_f.dtype, c_str)
                self._close(pinv_f, torch.linalg.pinv(rect_t), tol=tol)

                # qr
                for mode in ("reduced", "complete"):
                    qr_f = fire.linalg.qr(rect_f, mode=mode)
                    self.assertEqual((qr_f.Q.dtype, qr_f.R.dtype), (c_str, c_str))
                    q_t, r_t = qr_f.Q.to_torch(), qr_f.R.to_torch()
                    torch.testing.assert_close(q_t @ r_t, rect_t, rtol=tol, atol=tol)
                    eye_q = torch.eye(q_t.shape[1], dtype=c_dt)
                    torch.testing.assert_close(q_t.conj().T @ q_t, eye_q, rtol=tol, atol=tol)

                # svd & svdvals (S must be real f32/f64; U, Vh complex)
                for full_m in (False, True):
                    svd_f = fire.linalg.svd(rect_f, full_matrices=full_m)
                    self.assertEqual(svd_f.U.dtype, c_str)
                    self.assertEqual(svd_f.S.dtype, r_str)
                    self.assertEqual(svd_f.Vh.dtype, c_str)
                    self._close(svd_f.S, torch.linalg.svdvals(rect_t), tol=tol)
                    u_t, s_t, vh_t = svd_f.U.to_torch(), svd_f.S.to_torch(), svd_f.Vh.to_torch()
                    k = s_t.shape[0]
                    torch.testing.assert_close(
                        u_t[:, :k] @ torch.diag(s_t.to(c_dt)) @ vh_t[:k, :],
                        rect_t,
                        rtol=tol,
                        atol=tol,
                    )
                sv_f = fire.linalg.svdvals(rect_f)
                self.assertEqual(sv_f.dtype, r_str)
                self._close(sv_f, torch.linalg.svdvals(rect_t), tol=tol)

                # eigh & eigvalsh (eigenvalues real f32/f64; eigenvectors complex)
                eh_f = fire.linalg.eigh(h_f)
                self.assertEqual(eh_f.eigenvalues.dtype, r_str)
                self.assertEqual(eh_f.eigenvectors.dtype, c_str)
                self._close(eh_f.eigenvalues, torch.linalg.eigvalsh(h_t), tol=tol)
                v_eh = eh_f.eigenvectors.to_torch()
                w_eh = eh_f.eigenvalues.to_torch().to(c_dt)
                torch.testing.assert_close(v_eh @ torch.diag(w_eh) @ v_eh.conj().T, h_t, rtol=tol, atol=tol)
                evh_f = fire.linalg.eigvalsh(h_f)
                self.assertEqual(evh_f.dtype, r_str)
                self._close(evh_f, torch.linalg.eigvalsh(h_t), tol=tol)

                # det & slogdet (sign complex, logabsdet REAL)
                det_f = fire.linalg.det(a_f)
                self.assertEqual(det_f.dtype, c_str)
                self._close(det_f, torch.linalg.det(a_t), tol=tol * 5)
                sd_f = fire.linalg.slogdet(a_f)
                sd_t = torch.linalg.slogdet(a_t)
                self.assertEqual(sd_f.sign.dtype, c_str)
                self.assertEqual(sd_f.logabsdet.dtype, r_str)
                self._close(sd_f.sign, sd_t.sign, tol=tol)
                self._close(sd_f.logabsdet, sd_t.logabsdet, tol=tol)

                # matrix_norm (REAL)
                for ord_v in ("fro", 1, 2, "nuc", float("inf")):
                    mn_f = fire.linalg.matrix_norm(a_f, ord=ord_v)
                    self.assertEqual(mn_f.dtype, r_str)
                    self._close(mn_f, torch.linalg.matrix_norm(a_t, ord=ord_v), tol=tol)

                # cond (REAL)
                for p_v in (None, 2, "fro", 1, float("inf")):
                    cd_f = fire.linalg.cond(a_f, p=p_v)
                    self.assertEqual(cd_f.dtype, r_str)
                    self._close(cd_f, torch.linalg.cond(a_t, p=p_v), tol=tol * 5)

                # lstsq (solution complex, singular_values REAL)
                ls_f = fire.linalg.lstsq(rect_f, rect_b_f)
                ls_t = torch.linalg.lstsq(rect_t, rect_b_t)
                self.assertEqual(ls_f.solution.dtype, c_str)
                self.assertEqual(ls_f.singular_values.dtype, r_str)
                self._close(ls_f.solution, ls_t.solution, tol=tol)
                self._close(ls_f.singular_values, torch.linalg.svdvals(rect_t), tol=tol)

    # ------------------------------------------------------------------
    # 7. MaskedTensor & All 17 Functional fire.masked Ops + NaN Grad Isolation
    # ------------------------------------------------------------------

    def test_masked_tensor_and_reductions_parity(self) -> None:
        fm = fire.masked

        # 1. MaskedTensor construction, arithmetic, mask intersection & reductions
        d1_t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        m1_t = torch.tensor([[True, False, True], [False, False, False]], dtype=torch.bool)
        d2_t = torch.tensor([[2.0, 10.0, 4.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
        m2_t = torch.tensor([[True, True, False], [True, False, False]], dtype=torch.bool)

        mt1 = fm.masked_tensor(fire.from_torch(d1_t), fire.from_torch(m1_t), requires_grad=True)
        mt2 = fm.as_masked_tensor(fire.from_torch(d2_t), fire.from_torch(m2_t))
        self.assertTrue(fm.is_masked_tensor(mt1))
        self.assertFalse(fm.is_masked_tensor(fire.from_torch(d1_t)))
        self.assertTrue(mt1.requires_grad)

        mt_add = mt1 + mt2
        self.assertTrue(fm.is_masked_tensor(mt_add))
        self._close(mt_add.get_mask(), m1_t & m2_t, tol=0.0)
        self._close(mt_add.to_tensor(0.0), torch.where(m1_t & m2_t, d1_t + d2_t, torch.zeros_like(d1_t)), tol=1e-5)

        # Named arithmetic methods, reverse scalar div fill-value safety, and masked_tensor leaf clone/detach
        self._close(mt1.add(mt2).to_tensor(0.0), mt_add.to_tensor(0.0).to_torch(), tol=1e-5)
        self._close(mt1.sub(mt2).to_tensor(0.0), (mt1 - mt2).to_tensor(0.0).to_torch(), tol=1e-5)
        self._close(mt1.mul(mt2).to_tensor(0.0), (mt1 * mt2).to_tensor(0.0).to_torch(), tol=1e-5)
        self._close(mt1.div(mt2).to_tensor(0.0), (mt1 / mt2).to_tensor(0.0).to_torch(), tol=1e-5)
        z_src = fire.from_torch(torch.tensor([2.0, 0.0], dtype=torch.float32), requires_grad=False)
        z_mask = fire.from_torch(torch.tensor([True, False], dtype=torch.bool))
        mt_z = fm.masked_tensor(z_src, z_mask, requires_grad=True)
        self.assertFalse(z_src.requires_grad)
        self.assertTrue(mt_z.requires_grad)
        rdiv = 10.0 / mt_z
        self._close(rdiv.to_tensor(0.0), torch.tensor([5.0, 0.0], dtype=torch.float32), tol=1e-5)
        fire.sum(rdiv.to_tensor(0.0)).backward()
        self.assertIsNotNone(mt_z.get_data().grad)
        self.assertFalse(bool(torch.isnan(mt_z.get_data().grad.to_torch()).any().item()))
        z_rg = fire.from_torch(torch.tensor([2.0, 0.0], dtype=torch.float32), requires_grad=True)
        mt_det = fm.masked_tensor(z_rg, z_mask, requires_grad=False)
        self.assertTrue(z_rg.requires_grad)
        self.assertFalse(mt_det.requires_grad)

        mt_sum = mt1.sum(dim=1)
        self.assertTrue(fm.is_masked_tensor(mt_sum))
        self._close(mt_sum.get_mask(), m1_t.any(dim=1), tol=0.0)
        self._close(mt_sum.get_data(), torch.masked.sum(d1_t, dim=1, mask=m1_t), tol=1e-5)

        # Cannot pass both MaskedTensor and explicit mask
        with self.assertRaises(FireError):
            fm.sum(mt1, dim=1, mask=fire.from_torch(m1_t))

        # 2. All 17 functional ops vs torch.masked.* (including an all-False row!)
        x_t = torch.tensor(
            [[1.2, -0.5, 2.8, 0.4], [0.5, 1.5, -2.0, 3.0], [4.0, 5.0, 6.0, 7.0]],
            dtype=torch.float32,
        )
        mask_t = torch.tensor(
            [[True, False, True, True], [False, True, True, False], [False, False, False, False]],
            dtype=torch.bool,
        )
        x_f = fire.from_torch(x_t)
        mask_f = fire.from_torch(mask_t)
        mt_all = fm.MaskedTensor(x_f, mask_f)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ops_17 = [
                ("sum", lambda inp, m: fm.sum(inp, dim=1, mask=m), lambda: torch.masked.sum(x_t, dim=1, mask=mask_t)),
                ("prod", lambda inp, m: fm.prod(inp, dim=1, mask=m), lambda: torch.masked.prod(x_t, dim=1, mask=mask_t)),
                ("mean", lambda inp, m: fm.mean(inp, dim=1, mask=m), lambda: torch.masked.mean(x_t, dim=1, mask=mask_t)),
                ("var", lambda inp, m: fm.var(inp, dim=1, mask=m), lambda: torch.masked.var(x_t, dim=1, mask=mask_t)),
                ("std", lambda inp, m: fm.std(inp, dim=1, mask=m), lambda: torch.masked.std(x_t, dim=1, mask=mask_t)),
                ("amax", lambda inp, m: fm.amax(inp, dim=1, mask=m), lambda: torch.masked.amax(x_t, dim=1, mask=mask_t)),
                ("amin", lambda inp, m: fm.amin(inp, dim=1, mask=m), lambda: torch.masked.amin(x_t, dim=1, mask=mask_t)),
                ("argmax", lambda inp, m: fm.argmax(inp, dim=1, mask=m), lambda: torch.masked.argmax(x_t, dim=1, mask=mask_t)),
                ("argmin", lambda inp, m: fm.argmin(inp, dim=1, mask=m), lambda: torch.masked.argmin(x_t, dim=1, mask=mask_t)),
                ("norm", lambda inp, m: fm.norm(inp, 2.0, dim=1, mask=m), lambda: torch.masked.norm(x_t, 2.0, dim=1, mask=mask_t)),
                ("logsumexp", lambda inp, m: fm.logsumexp(inp, dim=1, mask=m), lambda: torch.masked.logsumexp(x_t, dim=1, mask=mask_t)),
                ("softmax", lambda inp, m: fm.softmax(inp, dim=1, mask=m), lambda: torch.masked.softmax(x_t, dim=1, mask=mask_t)),
                ("log_softmax", lambda inp, m: fm.log_softmax(inp, dim=1, mask=m), lambda: torch.masked.log_softmax(x_t, dim=1, mask=mask_t)),
                ("softmin", lambda inp, m: fm.softmin(inp, dim=1, mask=m), lambda: torch.masked.softmin(x_t, dim=1, mask=mask_t)),
                ("normalize", lambda inp, m: fm.normalize(inp, 2.0, dim=1, mask=m), lambda: torch.masked.normalize(x_t, 2.0, dim=1, mask=mask_t)),
                ("cumsum", lambda inp, m: fm.cumsum(inp, dim=1, mask=m), lambda: torch.masked.cumsum(x_t, dim=1, mask=mask_t)),
                ("cumprod", lambda inp, m: fm.cumprod(inp, dim=1, mask=m), lambda: torch.masked.cumprod(x_t, dim=1, mask=mask_t)),
            ]
            for name, fn_f, fn_t in ops_17:
                with self.subTest(masked_op=name):
                    yt = fn_t()
                    yf_explicit = fn_f(x_f, mask_f)
                    yf_mt = fn_f(mt_all, None)
                    if name in ("argmax", "argmin"):
                        self.assertEqual(yf_explicit.dtype, "i32")
                        torch.testing.assert_close(yf_explicit.to_torch().to(torch.int64), yt.to(torch.int64), rtol=0.0, atol=0.0)
                        torch.testing.assert_close(yf_mt.to_torch().to(torch.int64), yt.to(torch.int64), rtol=0.0, atol=0.0)
                    else:
                        self._close(yf_explicit, yt, tol=1e-4, equal_nan=True)
                        self._close(yf_mt, yt, tol=1e-4, equal_nan=True)

        # Explicit all-False row sanity assertions (NaN / -inf / +inf)
        self.assertTrue(math.isnan(fm.mean(x_f, dim=1, mask=mask_f).tolist()[2]))
        self.assertEqual(fm.amax(x_f, dim=1, mask=mask_f).tolist()[2], float("-inf"))
        self.assertEqual(fm.amin(x_f, dim=1, mask=mask_f).tolist()[2], float("inf"))
        self.assertEqual(fm.logsumexp(x_f, dim=1, mask=mask_f).tolist()[2], float("-inf"))

        # 3. Masked NaN gradient isolation (ZERO NaN grad leak when masked-out element is float('nan')!)
        xg_clean = torch.tensor([[1.2, 0.8, 2.4, 0.6], [0.9, 1.7, 2.1, 1.3]], dtype=torch.float32)
        mg_t = torch.tensor([[True, False, True, True], [False, True, True, True]], dtype=torch.bool)
        xg_nan = xg_clean.clone()
        xg_nan[~mg_t] = float("nan")
        mg_f = fire.from_torch(mg_t)

        # Reference gradients computed on clean inputs (with 0-masked weights for dim-preserving ops)
        grad_ops = [
            ("sum", lambda a: fm.sum(a, dim=1, mask=mg_f), lambda a: torch.masked.sum(a, dim=1, mask=mg_t)),
            ("prod", lambda a: fm.prod(a, dim=1, mask=mg_f), lambda a: torch.masked.prod(a, dim=1, mask=mg_t)),
            ("mean", lambda a: fm.mean(a, dim=1, mask=mg_f), lambda a: torch.masked.mean(a, dim=1, mask=mg_t)),
            ("var", lambda a: fm.var(a, dim=1, mask=mg_f), lambda a: torch.masked.var(a, dim=1, mask=mg_t)),
            ("std", lambda a: fm.std(a, dim=1, mask=mg_f), lambda a: torch.masked.std(a, dim=1, mask=mg_t)),
            ("amax", lambda a: fm.amax(a, dim=1, mask=mg_f), lambda a: torch.masked.amax(a, dim=1, mask=mg_t)),
            ("amin", lambda a: fm.amin(a, dim=1, mask=mg_f), lambda a: torch.masked.amin(a, dim=1, mask=mg_t)),
            ("norm", lambda a: fm.norm(a, 2.0, dim=1, mask=mg_f), lambda a: torch.masked.norm(a, 2.0, dim=1, mask=mg_t)),
            ("logsumexp", lambda a: fm.logsumexp(a, dim=1, mask=mg_f), lambda a: torch.masked.logsumexp(a, dim=1, mask=mg_t)),
            ("softmax", lambda a: fm.softmax(a, dim=1, mask=mg_f), lambda a: torch.masked.softmax(a, dim=1, mask=mg_t)),
            ("softmin", lambda a: fm.softmin(a, dim=1, mask=mg_f), lambda a: torch.masked.softmin(a, dim=1, mask=mg_t)),
            ("normalize", lambda a: fm.normalize(a, 2.0, dim=1, mask=mg_f), lambda a: torch.masked.normalize(a, 2.0, dim=1, mask=mg_t)),
            ("cumsum", lambda a: fm.cumsum(a, dim=1, mask=mg_f), lambda a: torch.masked.cumsum(a, dim=1, mask=mg_t)),
            ("cumprod", lambda a: fm.cumprod(a, dim=1, mask=mg_f), lambda a: torch.masked.cumprod(a, dim=1, mask=mg_t)),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name, fn_f, fn_t in grad_ops:
                with self.subTest(nan_grad_isolation=name):
                    # Clean PyTorch reference
                    xt = xg_clean.clone().requires_grad_(True)
                    yt = fn_t(xt)
                    w_loss_t(yt).backward()
                    # NaN-contaminated Fire input
                    xf = fire.from_torch(xg_nan, requires_grad=True)
                    yf = fn_f(xf)
                    w_loss_f(yf).backward()
                    self.assertIsNotNone(xf.grad)
                    g_f = xf.grad.to_torch()
                    self.assertFalse(bool(torch.isnan(g_f).any().item()), f"NaN gradient leaked in masked.{name}!")
                    torch.testing.assert_close(g_f[~mg_t], torch.zeros_like(g_f[~mg_t]), rtol=0.0, atol=0.0)
                    torch.testing.assert_close(g_f[mg_t], xt.grad[mg_t], rtol=1e-4, atol=1e-4)

        # log_softmax NaN grad isolation (select only valid entries for finite scalar loss, since masked log_softmax is -inf)
        x_ls_f = fire.from_torch(xg_nan, requires_grad=True)
        y_ls_f = fm.log_softmax(x_ls_f, dim=1, mask=mg_f)
        w_ls = det_sin(xg_clean.shape, 77.0, 1.0) * mg_t.to(torch.float32)
        fire.sum(fire.where(mg_f, y_ls_f, fire.zeros_like(y_ls_f)) * fire.from_torch(w_ls)).backward()
        g_ls = x_ls_f.grad.to_torch()
        self.assertFalse(bool(torch.isnan(g_ls).any().item()))
        torch.testing.assert_close(g_ls[~mg_t], torch.zeros_like(g_ls[~mg_t]), rtol=0.0, atol=0.0)

        # MaskedTensor elementwise arithmetic NaN grad isolation
        x_mt_f = fire.from_torch(xg_nan, requires_grad=True)
        mt_nan = fm.as_masked_tensor(x_mt_f, mg_f)
        mt_out = (mt_nan.exp() + mt_nan.log()).sum(dim=1)
        w_loss_f(mt_out.get_data()).backward()
        g_mt = x_mt_f.grad.to_torch()
        self.assertFalse(bool(torch.isnan(g_mt).any().item()))
        torch.testing.assert_close(g_mt[~mg_t], torch.zeros_like(g_mt[~mg_t]), rtol=0.0, atol=0.0)

    # ------------------------------------------------------------------
    # 8. Live OpenCL iGPU Zero-Fallback Python Surface Parity
    # ------------------------------------------------------------------

    def test_igpu_zero_fallback_python_surface(self) -> None:
        if not fire.igpu_is_available():
            self.skipTest("OpenCL iGPU not available")

        x_cpu_t = torch.tensor([0.2, 0.5, 1.5, 2.5], dtype=torch.float32)
        y_cpu_t = torch.tensor([0.3, 1.2, 0.8, 1.7], dtype=torch.float32)
        a2_t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]], dtype=torch.float32)
        b2_t = torch.tensor([[0.5, 1.5, 2.5], [3.0, 2.0, 1.0]], dtype=torch.float32)
        seq_t = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)
        vals_t = torch.tensor([-0.5, 1.0, 2.5, 4.0], dtype=torch.float32)
        bi1_t = torch.tensor([15, 240, 170, 85], dtype=torch.int32)
        bi2_t = torch.tensor([51, 15, 204, 102], dtype=torch.int32)
        mask_t = torch.tensor([[True, False, True], [True, True, False]], dtype=torch.bool)

        x_c, x_g = fire.from_torch(x_cpu_t), fire.from_torch(x_cpu_t, device="igpu")
        y_c, y_g = fire.from_torch(y_cpu_t), fire.from_torch(y_cpu_t, device="igpu")
        a2_c, a2_g = fire.from_torch(a2_t), fire.from_torch(a2_t, device="igpu")
        b2_c, b2_g = fire.from_torch(b2_t), fire.from_torch(b2_t, device="igpu")
        seq_c, seq_g = fire.from_torch(seq_t), fire.from_torch(seq_t, device="igpu")
        vals_c, vals_g = fire.from_torch(vals_t), fire.from_torch(vals_t, device="igpu")
        bi1_c, bi1_g = fire.from_torch(bi1_t), fire.from_torch(bi1_t, device="igpu")
        bi2_c, bi2_g = fire.from_torch(bi2_t), fire.from_torch(bi2_t, device="igpu")
        mask_c, mask_g = fire.from_torch(mask_t), fire.from_torch(mask_t, device="igpu")

        igpu_cases = [
            ("special.entr", lambda: fire.special.entr(x_c), lambda: fire.special.entr(x_g), 1e-4),
            ("special.expit", lambda: fire.special.expit(x_c), lambda: fire.special.expit(x_g), 1e-4),
            ("special.xlogy", lambda: fire.special.xlogy(x_c, y_c), lambda: fire.special.xlogy(x_g, y_g), 1e-4),
            (
                "signal.windows.kaiser",
                lambda: fire.signal.windows.kaiser(12, beta=6.0, device="cpu"),
                lambda: fire.signal.windows.kaiser(12, beta=6.0, device="igpu"),
                1e-4,
            ),
            (
                "signal.windows.gaussian",
                lambda: fire.signal.windows.gaussian(12, std=2.0, device="cpu"),
                lambda: fire.signal.windows.gaussian(12, std=2.0, device="igpu"),
                1e-4,
            ),
            ("cdist", lambda: fire.cdist(a2_c, b2_c, p=2.0), lambda: fire.cdist(a2_g, b2_g, p=2.0), 1e-4),
            ("searchsorted", lambda: fire.searchsorted(seq_c, vals_c), lambda: fire.searchsorted(seq_g, vals_g), 0.0),
            ("cummax", lambda: fire.cummax(a2_c, dim=1).values, lambda: fire.cummax(a2_g, dim=1).values, 1e-5),
            ("logcumsumexp", lambda: fire.logcumsumexp(a2_c, dim=1), lambda: fire.logcumsumexp(a2_g, dim=1), 1e-4),
            ("hypot", lambda: fire.hypot(x_c, y_c), lambda: fire.hypot(x_g, y_g), 1e-4),
            ("bitwise_and", lambda: fire.bitwise_and(bi1_c, bi2_c), lambda: fire.bitwise_and(bi1_g, bi2_g), 0.0),
            (
                "masked.softmax",
                lambda: fire.masked.softmax(a2_c, dim=1, mask=mask_c),
                lambda: fire.masked.softmax(a2_g, dim=1, mask=mask_g),
                1e-4,
            ),
        ]

        fire.reset_execution_stats()
        for name, cpu_fn, igpu_fn, tol in igpu_cases:
            with self.subTest(igpu_op=name):
                ref_t = cpu_fn().to_torch()
                before = fire.execution_stats()
                out_g = igpu_fn()
                fire.synchronize("igpu")
                after = fire.execution_stats()
                self.assertEqual(out_g.device, "igpu")
                self.assertEqual(
                    after["cpu_fallback_ops"] - before["cpu_fallback_ops"],
                    0,
                    f"Unexpected CPU fallback on iGPU op '{name}'",
                )
                self.assertGreater(
                    after["igpu_ops"] - before["igpu_ops"],
                    0,
                    f"Expected native iGPU kernel execution for '{name}'",
                )
                self._close(out_g.to("cpu"), ref_t, tol=tol)

    # ------------------------------------------------------------------
    # 9. Discrete GPU Catalogs & Wave 10 Structural / FFI Parity Gate
    # ------------------------------------------------------------------

    def test_discrete_gpu_catalogs_and_wave10_structural_ffi_parity(self) -> None:
        # 1. Discrete GPU (CUDA & ROCm) kernel catalog counts & ROCm driver query
        cuda_kernels = fire.cuda_kernel_names()
        rocm_kernels = fire.rocm_kernel_names()
        self.assertGreaterEqual(len(cuda_kernels), 38)
        self.assertGreaterEqual(len(rocm_kernels), 38)
        self.assertEqual(len(cuda_kernels), len(set(cuda_kernels)))
        self.assertEqual(len(rocm_kernels), len(set(rocm_kernels)))
        self.assertTrue(all(isinstance(k, str) and len(k) > 0 for k in cuda_kernels))
        self.assertTrue(all(isinstance(k, str) and len(k) > 0 for k in rocm_kernels))

        rocm_ver = fire.rocm_driver_version()
        self.assertTrue(rocm_ver is None or (isinstance(rocm_ver, int) and not isinstance(rocm_ver, bool)))

        # 2. Canonical sys.modules registrations for Wave 10 namespaces
        self.assertIs(fire.special, sys.modules["fire.special"])
        self.assertIs(fire.signal, sys.modules["fire.signal"])
        self.assertIs(fire.signal.windows, sys.modules["fire.signal.windows"])
        self.assertIs(fire.masked, sys.modules["fire.masked"])

        # 3. Every python/fire/*.py file strictly < 450 lines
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
            f"python/fire/*.py files exceeding strict <450-line budget: {oversized}",
        )

        # 4. Exact 1-to-1 bidirectional parity (>= 608 symbols) between all fire_* symbols
        #    bound in python/fire/_ffi*.py and exported in crates/fire-ffi/src/*.rs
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
        self.assertGreaterEqual(len(bound_symbols), 608)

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

        self.assertGreaterEqual(len(exported_symbols), 608)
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


if __name__ == "__main__":
    unittest.main()
