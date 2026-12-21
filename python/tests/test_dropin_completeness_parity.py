"""Comprehensive Wave 11 Drop-In Completeness live PyTorch 2.14.1 parity, iGPU zero-fallback, and FFI gate tests."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest
import warnings

import torch
import torch.distributions as TD
import torch.distributions.constraints as TC
import torch.distributions.transforms as TT
import torch.nn as tnn
import torch.nn.functional as TF
import torch.optim as toptim
import torch.optim.lr_scheduler as tlrs

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402
import fire.nn.functional as FF  # noqa: E402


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


def copy_param(dst: fire.Tensor, src: torch.Tensor) -> None:
    with fire.no_grad():
        dst.copy_(fire.from_torch(src.detach().clone()))


class FireDropInCompletenessParityTest(unittest.TestCase):
    """Side-by-side live PyTorch 2.14.1 parity across Wave 11 Groups 23-26, iGPU, and FFI gates."""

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
    # 1. Group 23: Serialization, Global Runtime/RNG State, Factories & Predicates
    # ------------------------------------------------------------------

    def test_group23_serialization_runtime_factories_and_predicates_parity(self) -> None:
        # 1. fire.save / fire.load: nested dicts/lists/tuples/tensors/NaN/Inf/OptimizerStateDict + plain .safetensors
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "wave11_bundle.pt"
            plain_path = Path(tmpdir) / "plain.safetensors"

            w_f = fire.from_torch(det_sin([3, 4], 1.0, 0.9))
            idx_f = fire.tensor([10, 20, 30], dtype="i64")
            c_f = fire.from_torch(det_complex([2, 2], 2.0, 0.7, dtype=torch.complex64))
            m_f = fire.from_torch(det_sin([3, 4], 3.0, 0.2))
            u_f = fire.from_torch(det_sin([3, 4], 4.0, 0.3).abs())
            opt_state = {
                "step": 3,
                "tensors": {"g0.p0.exp_avg": m_f, "g0.p0.exp_inf": u_f},
                "scalars": {"g0.lr": 0.002, "g0.p0.step": 3.0},
            }
            payload = {
                "epoch": 17,
                "lr": 1e-3,
                "nan_val": float("nan"),
                "pos_inf": float("inf"),
                "neg_inf": float("-inf"),
                "flag": True,
                "empty": None,
                "note": "wave11-dropin",
                "nested_list": [1, -2.5, "ok", False, None, w_f],
                "nested_tuple": (7, "tup", idx_f),
                "masked_item": fire.masked.masked_tensor(
                    fire.tensor([1.0, 2.0, 3.0]), fire.tensor([True, False, True], dtype="bool")
                ),
                "model_state": {"weight": w_f, "indices": idx_f, "complex": c_f},
                "optimizer_state_dict": opt_state,
            }
            fire.save(payload, bundle_path)
            loaded = fire.load(bundle_path, map_location="cpu")

            self.assertEqual(loaded["epoch"], 17)
            self.assertAlmostEqual(loaded["lr"], 1e-3, places=12)
            self.assertTrue(math.isnan(loaded["nan_val"]))
            self.assertEqual(loaded["pos_inf"], float("inf"))
            self.assertEqual(loaded["neg_inf"], float("-inf"))
            self.assertIs(loaded["flag"], True)
            self.assertIsNone(loaded["empty"])
            self.assertEqual(loaded["note"], "wave11-dropin")
            self.assertEqual(loaded["nested_list"][:5], [1, -2.5, "ok", False, None])
            self._close(loaded["nested_list"][5], w_f.to_torch(), tol=0.0)
            self.assertIsInstance(loaded["nested_tuple"], tuple)
            self.assertEqual(loaded["nested_tuple"][:2], (7, "tup"))
            self._close(loaded["nested_tuple"][2], idx_f.to_torch(), tol=0.0)
            self.assertTrue(fire.masked.is_masked_tensor(loaded["masked_item"]))
            self._close(loaded["masked_item"].get_data(), torch.tensor([1.0, 2.0, 3.0]), tol=0.0)
            self._close(loaded["masked_item"].get_mask(), torch.tensor([True, False, True]), tol=0.0)
            self.assertEqual(loaded["model_state"]["weight"].device, "cpu")
            self._close(loaded["model_state"]["weight"], w_f.to_torch(), tol=0.0)
            self._close(loaded["model_state"]["indices"], idx_f.to_torch(), tol=0.0)
            self._close(loaded["model_state"]["complex"], c_f.to_torch(), tol=0.0)
            self.assertEqual(loaded["optimizer_state_dict"]["step"], 3)
            self.assertAlmostEqual(loaded["optimizer_state_dict"]["scalars"]["g0.lr"], 0.002, places=12)
            self._close(loaded["optimizer_state_dict"]["tensors"]["g0.p0.exp_avg"], m_f.to_torch(), tol=0.0)
            self._close(loaded["optimizer_state_dict"]["tensors"]["g0.p0.exp_inf"], u_f.to_torch(), tol=0.0)

            # Plain .safetensors file loads directly via fire.load(..., map_location="cpu")
            fire.safetensors.save_file({"w": w_f, "idx": idx_f}, plain_path)
            loaded_plain = fire.load(plain_path, map_location="cpu")
            self.assertEqual(set(loaded_plain.keys()), {"w", "idx"})
            self._close(loaded_plain["w"], w_f.to_torch(), tol=0.0)
            self._close(loaded_plain["idx"], idx_f.to_torch(), tol=0.0)

        # 2. Global RNG state: manual_seed, seed, initial_seed, get_rng_state, set_rng_state
        saved_rng = fire.get_rng_state()
        try:
            self.assertEqual(saved_rng.dtype, "u8")
            self.assertEqual(saved_rng.shape, (16,))

            ret_seed = fire.manual_seed(202611)
            self.assertEqual(int(ret_seed), 202611)
            self.assertEqual(fire.initial_seed(), 202611)
            snap = fire.get_rng_state()
            r1 = fire.randn([3, 4])
            p1 = fire.randperm(12)

            # Advance & reseed with manual_seed(202611) -> exact same sequence
            _ = fire.randn([2, 2])
            fire.manual_seed(202611)
            r1_repeat = fire.randn([3, 4])
            p1_repeat = fire.randperm(12)
            self.assertTrue(fire.equal(r1, r1_repeat))
            self.assertTrue(fire.equal(p1, p1_repeat))

            # fire.seed() produces a fresh seed reflected in initial_seed()
            s_rand1 = fire.seed()
            self.assertEqual(fire.initial_seed(), int(s_rand1))
            s_rand2 = fire.seed()
            self.assertEqual(fire.initial_seed(), int(s_rand2))
            self.assertNotEqual(int(s_rand1), int(s_rand2))

            # Restoring snap reproduces exact r1 & p1 stream
            fire.set_rng_state(snap)
            self.assertEqual(fire.initial_seed(), 202611)
            self.assertTrue(fire.equal(fire.randn([3, 4]), r1))
            self.assertTrue(fire.equal(fire.randperm(12), p1))

            with self.assertRaises(FireError):
                fire.set_rng_state(fire.zeros([8], dtype="u8"))
        finally:
            fire.set_rng_state(saved_rng)

        # 3. Default dtype, default device, num_threads, float32_matmul_precision (always restore!)
        orig_dtype = fire.get_default_dtype()
        orig_device = fire.get_default_device()
        orig_threads = fire.get_num_threads()
        orig_prec = fire.get_float32_matmul_precision()
        try:
            fire.set_default_dtype("f64")
            self.assertEqual(fire.get_default_dtype(), "f64")
            self.assertEqual(fire.zeros([2, 3]).dtype, "f64")
            with self.assertRaises(FireError):
                fire.set_default_dtype("i64")

            fire.set_default_device("meta")
            self.assertEqual(fire.get_default_device(), "meta")
            self.assertEqual(fire.zeros([2, 3]).device, "meta")

            fire.set_default_dtype("f32")
            fire.set_default_device("cpu")
            self.assertEqual(fire.get_default_dtype(), "f32")
            self.assertEqual(fire.get_default_device(), "cpu")

            fire.set_num_threads(2)
            self.assertEqual(fire.get_num_threads(), 2)
            with self.assertRaises(FireError):
                fire.set_num_threads(0)

            for prec in ("high", "medium", "highest"):
                fire.set_float32_matmul_precision(prec)
                self.assertEqual(fire.get_float32_matmul_precision(), prec)
            with self.assertRaises(FireError):
                fire.set_float32_matmul_precision("invalid_mode")
        finally:
            fire.set_default_dtype("f32" if orig_dtype is None else orig_dtype)
            fire.set_default_device("cpu" if orig_device is None else orig_device)
            fire.set_num_threads(max(1, int(orig_threads)))
            fire.set_float32_matmul_precision(orig_prec)

        # 4. Factories & matrix-index helpers
        self._close(fire.eye(4), torch.eye(4), tol=0.0)
        self._close(fire.eye(3, 5), torch.eye(3, 5), tol=0.0)
        self._close(fire.eye(0, 3), torch.eye(0, 3), tol=0.0)
        self._close(fire.eye(3, dtype="f64"), torch.eye(3, dtype=torch.float64), tol=0.0)

        perm = fire.randperm(10)
        self.assertEqual(perm.shape, (10,))
        self.assertEqual(perm.dtype, "i64")
        self.assertEqual(sorted(perm.tolist()), list(range(10)))
        self.assertEqual(fire.randperm(0).shape, (0,))

        ref_t = det_sin([3, 4], 5.0)
        ref_f = fire.from_torch(ref_t)
        rl = fire.rand_like(ref_f)
        self.assertEqual((rl.shape, rl.dtype), ((3, 4), "f32"))
        self.assertTrue(all(0.0 <= v < 1.0 for row in rl.tolist() for v in row))
        rnl = fire.randn_like(ref_f, dtype="f64")
        self.assertEqual((rnl.shape, rnl.dtype), ((3, 4), "f64"))
        ril = fire.randint_like(fire.zeros([3, 4], dtype="i64"), low=2, high=9)
        self.assertEqual((ril.shape, ril.dtype), ((3, 4), "i64"))
        self.assertTrue(all(2 <= v < 9 for row in ril.tolist() for v in row))

        self._close(fire.logspace(-2.0, 2.0, steps=9, base=10.0), torch.logspace(-2.0, 2.0, steps=9, base=10.0), tol=1e-4)
        self._close(fire.logspace(0.0, 4.0, steps=5, base=2.0), torch.logspace(0.0, 4.0, steps=5, base=2.0), tol=1e-4)
        self._close(fire.logspace(1.0, 3.0, steps=1, base=10.0), torch.logspace(1.0, 3.0, steps=1, base=10.0), tol=1e-4)

        for off in (-1, 0, 1, 2):
            self._close(fire.tril_indices(4, 5, offset=off), torch.tril_indices(4, 5, offset=off), tol=0.0)
            self._close(fire.triu_indices(4, 5, offset=off), torch.triu_indices(4, 5, offset=off), tol=0.0)

        # diag_embed & diagflat (+ grads)
        de_in = det_sin([2, 3], 6.0, 1.1)
        de_t = de_in.clone().requires_grad_(True)
        de_out_t = torch.diag_embed(de_t, offset=1, dim1=-2, dim2=-1)
        w_loss_t(de_out_t).backward()
        de_f = fire.from_torch(de_in, requires_grad=True)
        de_out_f = fire.diag_embed(de_f, offset=1, dim1=-2, dim2=-1)
        w_loss_f(de_out_f).backward()
        self._close(de_out_f, de_out_t, tol=1e-5)
        self._close(de_f.grad, de_t.grad, tol=1e-5)

        df_t = de_in.clone().requires_grad_(True)
        df_out_t = torch.diagflat(df_t, offset=-1)
        w_loss_t(df_out_t).backward()
        df_f = fire.from_torch(de_in, requires_grad=True)
        df_out_f = fire.diagflat(df_f, offset=-1)
        w_loss_f(df_out_f).backward()
        self._close(df_out_f, df_out_t, tol=1e-5)
        self._close(df_f.grad, df_t.grad, tol=1e-5)

        # unravel_index (1D and 2D indices)
        for u_idx in (torch.tensor([0, 5, 11, 23], dtype=torch.int64), torch.tensor([[1, 7], [14, 22]], dtype=torch.int64)):
            u_t = torch.unravel_index(u_idx, (2, 3, 4))
            u_f = fire.unravel_index(fire.from_torch(u_idx), (2, 3, 4))
            self.assertEqual(len(u_f), len(u_t))
            for cf, ct in zip(u_f, u_t):
                self._close(cf, ct, tol=0.0)

        # 5. Predicates & comparisons: isclose, allclose, equal, isfinite, isposinf, isneginf, signbit, sgn, logical_xor
        pa_t = torch.tensor([1.0, 2.0 + 1e-6, float("nan"), float("inf"), float("-inf")], dtype=torch.float32)
        pb_t = torch.tensor([1.0, 2.0, float("nan"), float("inf"), float("inf")], dtype=torch.float32)
        pa_f, pb_f = fire.from_torch(pa_t), fire.from_torch(pb_t)
        for eq_nan in (False, True):
            self._close(fire.isclose(pa_f, pb_f, rtol=1e-5, atol=1e-6, equal_nan=eq_nan), torch.isclose(pa_t, pb_t, rtol=1e-5, atol=1e-6, equal_nan=eq_nan), tol=0.0)
            self.assertEqual(
                fire.allclose(pa_f, pb_f, rtol=1e-5, atol=1e-6, equal_nan=eq_nan),
                torch.allclose(pa_t, pb_t, rtol=1e-5, atol=1e-6, equal_nan=eq_nan),
            )
        self.assertTrue(fire.allclose(fire.tensor([1.0, float("nan")]), fire.tensor([1.0 + 1e-7, float("nan")]), equal_nan=True))
        self.assertTrue(fire.equal(fire.tensor([1.0, 2.0]), fire.tensor([1.0, 2.0])))
        self.assertFalse(fire.equal(fire.tensor([1.0, float("nan")]), fire.tensor([1.0, float("nan")])))
        self.assertFalse(fire.equal(fire.tensor([1.0, 2.0]), fire.tensor([[1.0, 2.0]])))

        sp_t = torch.tensor([-float("inf"), -2.5, -0.0, 0.0, 3.0, float("inf"), float("nan")], dtype=torch.float32)
        sp_f = fire.from_torch(sp_t)
        self._close(fire.isfinite(sp_f), torch.isfinite(sp_t), tol=0.0)
        self._close(fire.isposinf(sp_f), torch.isposinf(sp_t), tol=0.0)
        self._close(fire.isneginf(sp_f), torch.isneginf(sp_t), tol=0.0)
        self._close(fire.signbit(sp_f), torch.signbit(sp_t), tol=0.0)

        sgn_r = torch.tensor([-3.0, 0.0, 4.5], dtype=torch.float32)
        sgn_i = torch.tensor([-5, 0, 9], dtype=torch.int64)
        sgn_c = torch.tensor([0.0 + 0.0j, 3.0 + 4.0j, -1.0 + 2.0j], dtype=torch.complex64)
        self._close(fire.sgn(fire.from_torch(sgn_r)), torch.sgn(sgn_r), tol=1e-5)
        self._close(fire.sgn(fire.from_torch(sgn_i)), torch.sgn(sgn_i), tol=0.0)
        self._close(fire.sgn(fire.from_torch(sgn_c)), torch.sgn(sgn_c), tol=1e-5)

        lx_a = torch.tensor([[True, False, True], [False, False, True]], dtype=torch.bool)
        lx_b = torch.tensor([[True, True, False]], dtype=torch.bool)
        self._close(fire.logical_xor(fire.from_torch(lx_a), fire.from_torch(lx_b)), torch.logical_xor(lx_a, lx_b), tol=0.0)
        lx_i1 = torch.tensor([0, 1, -2, 0], dtype=torch.int32)
        lx_i2 = torch.tensor([0, 0, 5, 3], dtype=torch.int32)
        self._close(fire.logical_xor(fire.from_torch(lx_i1), fire.from_torch(lx_i2)), torch.logical_xor(lx_i1, lx_i2), tol=0.0)

    # ------------------------------------------------------------------
    # 2. Group 24A: Stats, Quantiles, NaN Reductions, Math & Views
    # ------------------------------------------------------------------

    def test_group24a_stats_nan_reduce_math_and_views_parity(self) -> None:
        # 1. median & nanmedian (global + dim + keepdim + grad)
        x_t = torch.tensor([[3.5, -1.2, 4.0, 0.5, 2.2], [7.0, 1.0, -3.0, 5.5, 2.5]], dtype=torch.float32)
        xt = x_t.clone().requires_grad_(True)
        mt_all = torch.median(xt)
        mt_all.backward()
        xf = fire.from_torch(x_t, requires_grad=True)
        mf_all = fire.median(xf)
        mf_all.backward()
        self._close(mf_all, mt_all, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)

        for kd in (False, True):
            xt = x_t.clone().requires_grad_(True)
            rt = torch.median(xt, dim=1, keepdim=kd)
            w_loss_t(rt.values).backward()
            xf = fire.from_torch(x_t, requires_grad=True)
            rf = fire.median(xf, dim=1, keepdim=kd)
            w_loss_f(rf.values).backward()
            self._close(rf.values, rt.values, tol=1e-5)
            self._close(rf.indices, rt.indices, tol=0.0)
            self._close(xf.grad, xt.grad, tol=1e-5)

        x_nan = torch.tensor(
            [[3.0, float("nan"), 1.0, 5.0, 2.0], [float("nan"), 4.0, 8.0, float("nan"), 6.0]],
            dtype=torch.float32,
        )
        self._close(fire.nanmedian(fire.from_torch(x_nan)), torch.nanmedian(x_nan), tol=1e-5)
        xt = x_nan.clone().requires_grad_(True)
        nt = torch.nanmedian(xt, dim=1, keepdim=False)
        w_loss_t(nt.values).backward()
        xf = fire.from_torch(x_nan, requires_grad=True)
        nf = fire.nanmedian(xf, dim=1, keepdim=False)
        w_loss_f(nf.values).backward()
        self._close(nf.values, nt.values, tol=1e-5)
        self._close(nf.indices, nt.indices, tol=0.0)
        self._close(xf.grad, xt.grad, tol=1e-5)

        # 2. quantile & nanquantile across ALL 5 interpolation modes + scalar & 1D q + grad
        q_vec = torch.tensor([0.15, 0.5, 0.85], dtype=torch.float32)
        for interp in ("linear", "lower", "higher", "midpoint", "nearest"):
            with self.subTest(quantile_interp=interp):
                # Scalar q with grad
                xt = x_t.clone().requires_grad_(True)
                yt = torch.quantile(xt, 0.35, dim=1, keepdim=True, interpolation=interp)
                w_loss_t(yt).backward()
                xf = fire.from_torch(x_t, requires_grad=True)
                yf = fire.quantile(xf, 0.35, dim=1, keepdim=True, interpolation=interp)
                w_loss_f(yf).backward()
                self._close(yf, yt, tol=1e-4)
                self._close(xf.grad, xt.grad, tol=1e-4)

                # 1D q tensor + global dim=None
                self._close(
                    fire.quantile(fire.from_torch(x_t), fire.from_torch(q_vec), dim=1, interpolation=interp),
                    torch.quantile(x_t, q_vec, dim=1, interpolation=interp),
                    tol=1e-4,
                )
                self._close(
                    fire.quantile(fire.from_torch(x_t), 0.6, dim=None, interpolation=interp),
                    torch.quantile(x_t, 0.6, dim=None, interpolation=interp),
                    tol=1e-4,
                )
                # nanquantile
                xt_n = x_nan.clone().requires_grad_(True)
                yt_n = torch.nanquantile(xt_n, q_vec, dim=1, interpolation=interp)
                w_loss_t(yt_n).backward()
                xf_n = fire.from_torch(x_nan, requires_grad=True)
                yf_n = fire.nanquantile(xf_n, fire.from_torch(q_vec), dim=1, interpolation=interp)
                w_loss_f(yf_n).backward()
                self._close(yf_n, yt_n, tol=1e-4)
                self._close(xf_n.grad, xt_n.grad, tol=1e-4)

        # 3. mode (including ties!) & kthvalue (1-indexed + grad)
        mode_in = torch.tensor([[2.0, 1.0, 2.0, 1.0], [3.0, 3.0, 1.0, 2.0]], dtype=torch.float32)
        mt = mode_in.clone().requires_grad_(True)
        mr_t = torch.mode(mt, dim=1)
        w_loss_t(mr_t.values).backward()
        mf = fire.from_torch(mode_in, requires_grad=True)
        mr_f = fire.mode(mf, dim=1)
        w_loss_f(mr_f.values).backward()
        self._close(mr_f.values, mr_t.values, tol=1e-5)
        self._close(mr_f.indices, mr_t.indices, tol=0.0)
        self._close(mf.grad, mt.grad, tol=1e-5)

        for k_val in (1, 3, 5):
            kt = x_t.clone().requires_grad_(True)
            kr_t = torch.kthvalue(kt, k_val, dim=1, keepdim=(k_val == 3))
            w_loss_t(kr_t.values).backward()
            kf = fire.from_torch(x_t, requires_grad=True)
            kr_f = fire.kthvalue(kf, k_val, dim=1, keepdim=(k_val == 3))
            w_loss_f(kr_f.values).backward()
            self._close(kr_f.values, kr_t.values, tol=1e-5)
            self._close(kr_f.indices, kr_t.indices, tol=0.0)
            self._close(kf.grad, kt.grad, tol=1e-5)

        # 4. nansum, nanmean (incl. all-NaN row + grad), cov, corrcoef, std_mean, var_mean
        x_nan3 = torch.tensor(
            [[1.0, float("nan"), 3.0], [float("nan"), float("nan"), float("nan")], [2.0, 4.0, 6.0]],
            dtype=torch.float32,
        )
        for name, fn_f, fn_t in [
            ("nansum", fire.nansum, torch.nansum),
            ("nanmean", fire.nanmean, torch.nanmean),
        ]:
            with self.subTest(nan_op=name):
                self._close(fn_f(fire.from_torch(x_nan3)), fn_t(x_nan3), tol=1e-5)
                self._close(fn_f(fire.from_torch(x_nan3), dim=1, keepdim=True), fn_t(x_nan3, dim=1, keepdim=True), tol=1e-5, equal_nan=True)
                xt = x_nan.clone().requires_grad_(True)
                yt = fn_t(xt, dim=1)
                w_loss_t(yt).backward()
                xf = fire.from_torch(x_nan, requires_grad=True)
                yf = fn_f(xf, dim=1)
                w_loss_f(yf).backward()
                self._close(yf, yt, tol=1e-5)
                self._close(xf.grad, xt.grad, tol=1e-5)

        cov_x = det_sin([3, 6], 12.0, 1.5)
        fweights = torch.tensor([1, 2, 1, 3, 2, 1], dtype=torch.int64)
        aweights = torch.tensor([0.5, 1.0, 1.5, 2.0, 0.75, 1.25], dtype=torch.float32)
        for corr in (0, 1):
            xt = cov_x.clone().requires_grad_(True)
            yt = torch.cov(xt, correction=corr)
            w_loss_t(yt).backward()
            xf = fire.from_torch(cov_x, requires_grad=True)
            yf = fire.cov(xf, correction=corr)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=1e-4)
            self._close(xf.grad, xt.grad, tol=1e-4)
        self._close(
            fire.cov(fire.from_torch(cov_x), correction=1, fweights=fire.from_torch(fweights), aweights=fire.from_torch(aweights)),
            torch.cov(cov_x, correction=1, fweights=fweights, aweights=aweights),
            tol=1e-4,
        )

        xt = cov_x.clone().requires_grad_(True)
        yt = torch.corrcoef(xt)
        w_loss_t(yt).backward()
        xf = fire.from_torch(cov_x, requires_grad=True)
        yf = fire.corrcoef(xf)
        w_loss_f(yf).backward()
        self._close(yf, yt, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)

        for name, fn_f, fn_t in [
            ("std_mean", fire.std_mean, torch.std_mean),
            ("var_mean", fire.var_mean, torch.var_mean),
        ]:
            for corr in (0, 1):
                xt = cov_x.clone().requires_grad_(True)
                s_t, m_t = fn_t(xt, dim=1, correction=corr, keepdim=True)
                (w_loss_t(s_t) + w_loss_t(m_t)).backward()
                xf = fire.from_torch(cov_x, requires_grad=True)
                s_f, m_f = fn_f(xf, dim=1, correction=corr, keepdim=True)
                (w_loss_f(s_f) + w_loss_f(m_f)).backward()
                self._close(s_f, s_t, tol=1e-4)
                self._close(m_f, m_t, tol=1e-4)
                self._close(xf.grad, xt.grad, tol=1e-4)

        # 5. Elementary & power math: log2, log10, logaddexp, logaddexp2, deg2rad, rad2deg, frac, fmax, fmin, float_power
        x_pos = torch.tensor([0.25, 1.0, 2.5, 8.0, 16.5], dtype=torch.float32)
        x_any = torch.tensor([-3.75, -0.4, 0.25, 1.8, 4.6], dtype=torch.float32)
        for label, fn_f, fn_t, inp in [
            ("log2", fire.log2, torch.log2, x_pos),
            ("log10", fire.log10, torch.log10, x_pos),
            ("deg2rad", fire.deg2rad, torch.deg2rad, x_any),
            ("rad2deg", fire.rad2deg, torch.rad2deg, x_any),
            ("frac", fire.frac, torch.frac, x_any),
        ]:
            with self.subTest(elem_op=label):
                self._check_unary_fwd_bwd(fn_f, fn_t, inp, tol=1e-4, check_grad=True)

        ba = torch.tensor([[-50.0, 1.5, 80.0], [2.0, -3.0, 0.0]], dtype=torch.float32)
        bb = torch.tensor([[-49.0, -2.0, 81.5]], dtype=torch.float32)
        for label, fn_f, fn_t in [
            ("logaddexp", fire.logaddexp, torch.logaddexp),
            ("logaddexp2", fire.logaddexp2, torch.logaddexp2),
        ]:
            with self.subTest(bin_op=label):
                at, bt = ba.clone().requires_grad_(True), bb.clone().requires_grad_(True)
                ot = fn_t(at, bt)
                w_loss_t(ot).backward()
                af, bf = fire.from_torch(ba, requires_grad=True), fire.from_torch(bb, requires_grad=True)
                of = fn_f(af, bf)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-4)
                self._close(af.grad, at.grad, tol=1e-4)
                self._close(bf.grad, bt.grad, tol=1e-4)

        fn_a = torch.tensor([1.0, float("nan"), 4.0, -2.0, float("nan")], dtype=torch.float32)
        fn_b = torch.tensor([2.5, 3.0, float("nan"), -5.0, float("nan")], dtype=torch.float32)
        for label, fn_f, fn_t in [("fmax", fire.fmax, torch.fmax), ("fmin", fire.fmin, torch.fmin)]:
            self._close(fn_f(fire.from_torch(fn_a), fire.from_torch(fn_b)), fn_t(fn_a, fn_b), tol=1e-5, equal_nan=True)
            ca, cb = torch.tensor([1.0, 4.0, -2.0]), torch.tensor([2.5, 1.5, -5.0])
            at, bt = ca.clone().requires_grad_(True), cb.clone().requires_grad_(True)
            w_loss_t(fn_t(at, bt)).backward()
            af, bf = fire.from_torch(ca, requires_grad=True), fire.from_torch(cb, requires_grad=True)
            w_loss_f(fn_f(af, bf)).backward()
            self._close(af.grad, at.grad, tol=1e-5)
            self._close(bf.grad, bt.grad, tol=1e-5)

        fp_b = torch.tensor([1.5, 2.0, 3.5], dtype=torch.float32)
        fp_e = torch.tensor([0.5, 2.0, -1.0], dtype=torch.float32)
        fpt = fp_b.clone().requires_grad_(True)
        fpe = fp_e.clone().requires_grad_(True)
        fp_ot = torch.float_power(fpt, fpe)
        w_loss_t(fp_ot).backward()
        fpf = fire.from_torch(fp_b, requires_grad=True)
        fpe_f = fire.from_torch(fp_e, requires_grad=True)
        fp_of = fire.float_power(fpf, fpe_f)
        self.assertEqual(fp_of.dtype, "f64")
        w_loss_f(fp_of).backward()
        self._close(fp_of, fp_ot, tol=1e-5)
        self._close(fpf.grad, fpt.grad, tol=1e-4)
        self._close(fpe_f.grad, fpe.grad, tol=1e-4)
        self._close(fire.float_power(fire.from_torch(fp_b), 2.5), torch.float_power(fp_b, 2.5), tol=1e-5)

        # 6. hsplit, vsplit, dsplit, atleast_1d/2d/3d, ravel, as_strided (+ grad!)
        s1d = det_sin([6], 15.0)
        s2d = det_sin([4, 6], 16.0)
        s3d = det_sin([2, 4, 6], 17.0)
        for name, fn_f, fn_t, inp, specs in [
            ("hsplit_1d", fire.hsplit, torch.hsplit, s1d, (3, [2, 5])),
            ("hsplit_2d", fire.hsplit, torch.hsplit, s2d, (3, [1, 4])),
            ("vsplit_2d", fire.vsplit, torch.vsplit, s2d, (2, [1, 3])),
            ("dsplit_3d", fire.dsplit, torch.dsplit, s3d, (3, [2, 4])),
        ]:
            for spec in specs:
                out_t = fn_t(inp, spec)
                out_f = fn_f(fire.from_torch(inp), spec)
                self.assertEqual(len(out_f), len(out_t))
                for cf, ct in zip(out_f, out_t):
                    self._close(cf, ct, tol=0.0)

        t0 = torch.tensor(2.5, dtype=torch.float32)
        t1 = det_sin([3], 18.0)
        t2 = det_sin([2, 3], 19.0)
        for fn_f, fn_t in [
            (fire.atleast_1d, torch.atleast_1d),
            (fire.atleast_2d, torch.atleast_2d),
            (fire.atleast_3d, torch.atleast_3d),
        ]:
            for inp in (t0, t1, t2):
                self._close(fn_f(fire.from_torch(inp)), fn_t(inp), tol=0.0)
            multi_t = fn_t(t0, t1, t2)
            multi_f = fn_f(fire.from_torch(t0), fire.from_torch(t1), fire.from_torch(t2))
            for cf, ct in zip(multi_f, multi_t):
                self._close(cf, ct, tol=0.0)

        rv_t = s2d.clone().requires_grad_(True)
        rv_out_t = torch.ravel(rv_t.transpose(0, 1))
        w_loss_t(rv_out_t).backward()
        rv_f = fire.from_torch(s2d, requires_grad=True)
        rv_out_f = fire.ravel(rv_f.transpose(0, 1))
        w_loss_f(rv_out_f).backward()
        self._close(rv_out_f, rv_out_t, tol=1e-5)
        self._close(rv_f.grad, rv_t.grad, tol=1e-5)

        # as_strided overlapping view + backward gradient accumulation
        as_base = det_sin([8], 20.0, 1.2)
        at = as_base.clone().requires_grad_(True)
        ay_t = torch.as_strided(at, (4, 3), (1, 1), storage_offset=1)
        w_loss_t(ay_t).backward()
        af = fire.from_torch(as_base, requires_grad=True)
        ay_f = fire.as_strided(af, (4, 3), (1, 1), storage_offset=1)
        w_loss_f(ay_f).backward()
        self._close(ay_f, ay_t, tol=1e-5)
        self._close(af.grad, at.grad, tol=1e-5)

    # ------------------------------------------------------------------
    # 3. Group 24B: scatter_reduce, index_reduce, segment_reduce, Indexing & BLAS
    # ------------------------------------------------------------------

    def test_group24b_scatter_segment_indexing_and_blas_parity(self) -> None:
        # 1. scatter_reduce: ALL 5 modes x include_self=True/False + tie backward!
        sr_inp = torch.tensor([[1.5, -0.5, 2.0, 0.8], [0.4, 2.2, -1.0, 1.2]], dtype=torch.float32)
        sr_src = torch.tensor([[0.7, 1.2, -0.4, 2.5, 1.1], [1.8, -0.6, 2.2, 0.5, 0.9]], dtype=torch.float32)
        sr_idx = torch.tensor([[0, 2, 0, 3, 2], [1, 1, 0, 3, 0]], dtype=torch.int64)
        for mode in ("sum", "prod", "mean", "amax", "amin"):
            for inc_self in (True, False):
                with self.subTest(scatter_reduce=mode, include_self=inc_self):
                    it = sr_inp.clone().requires_grad_(True)
                    st = sr_src.clone().requires_grad_(True)
                    ot = torch.scatter_reduce(it, 1, sr_idx, st, reduce=mode, include_self=inc_self)
                    w_loss_t(ot).backward()
                    if_ = fire.from_torch(sr_inp, requires_grad=True)
                    sf_ = fire.from_torch(sr_src, requires_grad=True)
                    of = fire.scatter_reduce(if_, 1, fire.from_torch(sr_idx), sf_, reduce=mode, include_self=inc_self)
                    w_loss_f(of).backward()
                    self._close(of, ot, tol=1e-4)
                    self._close(if_.grad, it.grad, tol=1e-4)
                    self._close(sf_.grad, st.grad, tol=1e-4)

        # Explicit scatter_reduce amax/amin tie backward (src-src tie & self-src tie)
        for mode in ("amax", "amin"):
            val_tie = 3.0 if mode == "amax" else -3.0
            t_in = torch.tensor([1.0, val_tie], dtype=torch.float32)
            t_src = torch.tensor([val_tie, val_tie, val_tie], dtype=torch.float32)
            t_idx = torch.tensor([0, 0, 1], dtype=torch.int64)
            it, st = t_in.clone().requires_grad_(True), t_src.clone().requires_grad_(True)
            torch.scatter_reduce(it, 0, t_idx, st, reduce=mode, include_self=True).sum().backward()
            if_, sf_ = fire.from_torch(t_in, requires_grad=True), fire.from_torch(t_src, requires_grad=True)
            fire.sum(fire.scatter_reduce(if_, 0, fire.from_torch(t_idx), sf_, reduce=mode, include_self=True)).backward()
            self._close(if_.grad, it.grad, tol=1e-5)
            self._close(sf_.grad, st.grad, tol=1e-5)

        # 2. index_reduce: all 4 PyTorch modes x include_self=True/False + backward
        ir_inp = det_sin([4, 3], 25.0, 1.1)
        ir_src = det_sin([5, 3], 26.0, 1.2)
        ir_idx = torch.tensor([0, 2, 0, 3, 2], dtype=torch.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for mode in ("prod", "mean", "amax", "amin"):
                for inc_self in (True, False):
                    with self.subTest(index_reduce=mode, include_self=inc_self):
                        it = ir_inp.clone().requires_grad_(True)
                        st = ir_src.clone().requires_grad_(True)
                        ot = torch.index_reduce(it, 0, ir_idx, st, mode, include_self=inc_self)
                        w_loss_t(ot).backward()
                        if_ = fire.from_torch(ir_inp, requires_grad=True)
                        sf_ = fire.from_torch(ir_src, requires_grad=True)
                        of = fire.index_reduce(if_, 0, fire.from_torch(ir_idx), sf_, mode, include_self=inc_self)
                        w_loss_f(of).backward()
                        self._close(of, ot, tol=1e-4)
                        self._close(if_.grad, it.grad, tol=1e-4)
                        self._close(sf_.grad, st.grad, tol=1e-4)

        # 3. segment_reduce: lengths & offsets, all 5 modes, empty segment, max tie backward!
        seg_x = det_sin([6, 3], 27.0, 1.1)
        seg_lens = torch.tensor([2, 1, 3], dtype=torch.int64)
        seg_offs = torch.tensor([0, 2, 3, 6], dtype=torch.int64)
        for mode in ("sum", "prod", "mean", "max", "min"):
            with self.subTest(segment_reduce=mode):
                # lengths=
                xt = seg_x.clone().requires_grad_(True)
                ot = torch.segment_reduce(xt, mode, lengths=seg_lens, axis=0)
                w_loss_t(ot).backward()
                xf = fire.from_torch(seg_x, requires_grad=True)
                of = fire.segment_reduce(xf, mode, lengths=fire.from_torch(seg_lens), axis=0)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-4)
                self._close(xf.grad, xt.grad, tol=1e-4)
                # offsets=
                ot2 = torch.segment_reduce(seg_x, mode, offsets=seg_offs, axis=0)
                of2 = fire.segment_reduce(fire.from_torch(seg_x), mode, offsets=fire.from_torch(seg_offs), axis=0)
                self._close(of2, ot2, tol=1e-4)

        # Empty segment with initial value
        emp_x = torch.tensor([1.0, 2.5, 4.0, -1.5], dtype=torch.float32)
        emp_lens = torch.tensor([2, 0, 2], dtype=torch.int64)
        self._close(
            fire.segment_reduce(fire.from_torch(emp_x), "sum", lengths=fire.from_torch(emp_lens), initial=0.0),
            torch.segment_reduce(emp_x, "sum", lengths=emp_lens, initial=0.0),
            tol=1e-5,
        )
        self._close(
            fire.segment_reduce(fire.from_torch(emp_x), "max", lengths=fire.from_torch(emp_lens), initial=-10.0),
            torch.segment_reduce(emp_x, "max", lengths=emp_lens, initial=-10.0),
            tol=1e-5,
        )

        # Max tie backward split parity
        tie_x = torch.tensor([3.0, 3.0, 1.0, 4.0], dtype=torch.float32)
        tie_lens = torch.tensor([2, 2], dtype=torch.int64)
        xt = tie_x.clone().requires_grad_(True)
        torch.segment_reduce(xt, "max", lengths=tie_lens).sum().backward()
        xf = fire.from_torch(tie_x, requires_grad=True)
        fire.sum(fire.segment_reduce(xf, "max", lengths=fire.from_torch(tie_lens))).backward()
        self._close(xf.grad, xt.grad, tol=1e-5)

        # 4. take, put, put_, masked_scatter, unique_consecutive, select/slice/diagonal_scatter
        tk_x = det_sin([3, 4], 28.0)
        tk_idx = torch.tensor([[0, 5, -1], [2, 11, -3]], dtype=torch.int64)
        xt = tk_x.clone().requires_grad_(True)
        ot = torch.take(xt, tk_idx)
        w_loss_t(ot).backward()
        xf = fire.from_torch(tk_x, requires_grad=True)
        of = fire.take(xf, fire.from_torch(tk_idx))
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)

        put_idx = torch.tensor([1, 5, 1, 9], dtype=torch.int64)
        put_src = torch.tensor([0.5, -1.0, 2.0, 3.5], dtype=torch.float32)
        for acc in (False, True):
            idx_u = torch.tensor([1, 5, 7, 9], dtype=torch.int64) if not acc else put_idx
            xt, st = tk_x.clone().requires_grad_(True), put_src.clone().requires_grad_(True)
            ot = torch.put(xt, idx_u, st, accumulate=acc)
            w_loss_t(ot).backward()
            xf, sf = fire.from_torch(tk_x, requires_grad=True), fire.from_torch(put_src, requires_grad=True)
            of = fire.put(xf, fire.from_torch(idx_u), sf, accumulate=acc)
            w_loss_f(of).backward()
            self._close(of, ot, tol=1e-5)
            self._close(xf.grad, xt.grad, tol=1e-5)
            self._close(sf.grad, st.grad, tol=1e-5)

            # In-place put_
            ip_t = tk_x.clone()
            ip_t.put_(idx_u, put_src, accumulate=acc)
            ip_f = fire.from_torch(tk_x)
            ip_f.put_(fire.from_torch(idx_u), fire.from_torch(put_src), accumulate=acc)
            self._close(ip_f, ip_t, tol=1e-5)

        ms_mask = torch.tensor(
            [[True, False, True, False], [False, True, False, True], [True, True, False, False]], dtype=torch.bool
        )
        ms_src = det_sin([8], 29.0, 1.5)
        xt, st = tk_x.clone().requires_grad_(True), ms_src.clone().requires_grad_(True)
        ot = torch.masked_scatter(xt, ms_mask, st)
        w_loss_t(ot).backward()
        xf, sf = fire.from_torch(tk_x, requires_grad=True), fire.from_torch(ms_src, requires_grad=True)
        of = fire.masked_scatter(xf, fire.from_torch(ms_mask), sf)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)
        self._close(sf.grad, st.grad, tol=1e-5)

        # unique_consecutive (1D & 2D with dim)
        uc1 = torch.tensor([1, 1, 2, 2, 2, 1, 3, 3], dtype=torch.int64)
        u_t, inv_t, cnt_t = torch.unique_consecutive(uc1, return_inverse=True, return_counts=True)
        u_f, inv_f, cnt_f = fire.unique_consecutive(fire.from_torch(uc1), return_inverse=True, return_counts=True)
        self._close(u_f, u_t, tol=0.0)
        self._close(inv_f, inv_t, tol=0.0)
        self._close(cnt_f, cnt_t, tol=0.0)

        uc2 = torch.tensor([[1, 2], [1, 2], [3, 4], [1, 2]], dtype=torch.int64)
        u2_t, inv2_t, cnt2_t = torch.unique_consecutive(uc2, return_inverse=True, return_counts=True, dim=0)
        u2_f, inv2_f, cnt2_f = fire.unique_consecutive(fire.from_torch(uc2), return_inverse=True, return_counts=True, dim=0)
        self._close(u2_f, u2_t, tol=0.0)
        self._close(inv2_f, inv2_t, tol=0.0)
        self._close(cnt2_f, cnt2_t, tol=0.0)

        # select_scatter, slice_scatter, diagonal_scatter (+ grads)
        vs_in = det_sin([3, 5], 30.0)
        sel_src = det_sin([3], 31.0)
        xt, st = vs_in.clone().requires_grad_(True), sel_src.clone().requires_grad_(True)
        ot = torch.select_scatter(xt, st, dim=1, index=2)
        w_loss_t(ot).backward()
        xf, sf = fire.from_torch(vs_in, requires_grad=True), fire.from_torch(sel_src, requires_grad=True)
        of = fire.select_scatter(xf, sf, dim=1, index=2)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)
        self._close(sf.grad, st.grad, tol=1e-5)

        slc_src = det_sin([3, 2], 32.0)
        xt, st = vs_in.clone().requires_grad_(True), slc_src.clone().requires_grad_(True)
        ot = torch.slice_scatter(xt, st, dim=1, start=1, end=5, step=2)
        w_loss_t(ot).backward()
        xf, sf = fire.from_torch(vs_in, requires_grad=True), fire.from_torch(slc_src, requires_grad=True)
        of = fire.slice_scatter(xf, sf, dim=1, start=1, end=5, step=2)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)
        self._close(sf.grad, st.grad, tol=1e-5)

        dg_src = det_sin([3], 33.0)
        xt, st = vs_in.clone().requires_grad_(True), dg_src.clone().requires_grad_(True)
        ot = torch.diagonal_scatter(xt, st, offset=1, dim1=0, dim2=1)
        w_loss_t(ot).backward()
        xf, sf = fire.from_torch(vs_in, requires_grad=True), fire.from_torch(dg_src, requires_grad=True)
        of = fire.diagonal_scatter(xf, sf, offset=1, dim1=0, dim2=1)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)
        self._close(sf.grad, st.grad, tol=1e-5)

        # 5. BLAS & pdist: bmm, baddbmm, mm, mv, dot, vdot (complex conjugation!), inner, addr, pdist (+ grad)
        bm_a, bm_b = det_sin([2, 3, 4], 34.0, 0.7), det_sin([2, 4, 5], 35.0, 0.7)
        bm_bias = det_sin([2, 3, 5], 36.0, 0.5)
        at, bt, ct = bm_a.clone().requires_grad_(True), bm_b.clone().requires_grad_(True), bm_bias.clone().requires_grad_(True)
        ot = torch.baddbmm(ct, at, bt, beta=0.4, alpha=1.3)
        w_loss_t(ot).backward()
        af, bf, cf = (fire.from_torch(t, requires_grad=True) for t in (bm_a, bm_b, bm_bias))
        of = fire.baddbmm(cf, af, bf, beta=0.4, alpha=1.3)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-4)
        self._close(af.grad, at.grad, tol=1e-4)
        self._close(bf.grad, bt.grad, tol=1e-4)
        self._close(cf.grad, ct.grad, tol=1e-4)
        self._close(fire.bmm(fire.from_torch(bm_a), fire.from_torch(bm_b)), torch.bmm(bm_a, bm_b), tol=1e-4)

        m_a, m_b = det_sin([3, 4], 37.0, 0.8), det_sin([4, 2], 38.0, 0.8)
        v1, v2 = det_sin([4], 39.0, 0.9), det_sin([4], 40.0, 0.9)
        self._close(fire.mm(fire.from_torch(m_a), fire.from_torch(m_b)), torch.mm(m_a, m_b), tol=1e-4)
        self._close(fire.mv(fire.from_torch(m_a), fire.from_torch(v1)), torch.mv(m_a, v1), tol=1e-4)
        self._close(fire.dot(fire.from_torch(v1), fire.from_torch(v2)), torch.dot(v1, v2), tol=1e-4)

        # vdot complex conjugation parity (conj(u) . v)
        for c_dt in (torch.complex64, torch.complex128):
            cu = det_complex([5], 41.0, 0.8, dtype=c_dt)
            cv = det_complex([5], 42.0, 0.8, dtype=c_dt)
            self._close(fire.vdot(fire.from_torch(cu), fire.from_torch(cv)), torch.vdot(cu, cv), tol=1e-4)
        self._close(fire.vdot(fire.from_torch(v1), fire.from_torch(v2)), torch.vdot(v1, v2), tol=1e-4)

        in_a, in_b = det_sin([2, 3, 4], 43.0, 0.7), det_sin([5, 4], 44.0, 0.7)
        at, bt = in_a.clone().requires_grad_(True), in_b.clone().requires_grad_(True)
        ot = torch.inner(at, bt)
        w_loss_t(ot).backward()
        af, bf = fire.from_torch(in_a, requires_grad=True), fire.from_torch(in_b, requires_grad=True)
        of = fire.inner(af, bf)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-4)
        self._close(af.grad, at.grad, tol=1e-4)
        self._close(bf.grad, bt.grad, tol=1e-4)

        ad_m, ad_u, ad_v = det_sin([3, 4], 45.0, 0.5), det_sin([3], 46.0, 0.8), det_sin([4], 47.0, 0.8)
        mt, ut, vt = ad_m.clone().requires_grad_(True), ad_u.clone().requires_grad_(True), ad_v.clone().requires_grad_(True)
        ot = torch.addr(mt, ut, vt, beta=0.5, alpha=1.7)
        w_loss_t(ot).backward()
        mf, uf, vf = (fire.from_torch(t, requires_grad=True) for t in (ad_m, ad_u, ad_v))
        of = fire.addr(mf, uf, vf, beta=0.5, alpha=1.7)
        w_loss_f(of).backward()
        self._close(of, ot, tol=1e-4)
        self._close(mf.grad, mt.grad, tol=1e-4)
        self._close(uf.grad, ut.grad, tol=1e-4)
        self._close(vf.grad, vt.grad, tol=1e-4)

        pd_x = det_sin([5, 4], 48.0, 1.3)
        for p_val in (0.0, 1.0, 2.0, 3.0, float("inf")):
            if p_val == 0.0:
                self._close(fire.pdist(fire.from_torch(pd_x), p=0.0), torch.pdist(pd_x, p=0.0), tol=1e-4)
            else:
                xt = pd_x.clone().requires_grad_(True)
                ot = torch.pdist(xt, p=p_val)
                w_loss_t(ot).backward()
                xf = fire.from_torch(pd_x, requires_grad=True)
                of = fire.pdist(xf, p=p_val)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-4)
                self._close(xf.grad, xt.grad, tol=2e-4)

    # ------------------------------------------------------------------
    # 4. Group 26A: Linear Algebra Extensions Parity
    # ------------------------------------------------------------------

    def test_group26a_linalg_extensions_parity(self) -> None:
        self.assertTrue(issubclass(fire.linalg.LinAlgError, FireError))
        self.assertTrue(issubclass(fire.linalg.LinAlgError, RuntimeError))

        a64 = torch.tensor(
            [[1.8, 0.3, -0.4], [-0.2, 1.5, 0.5], [0.4, -0.3, 1.7]], dtype=torch.float64
        )
        a32 = a64.to(torch.float32)
        spd64 = a64 @ a64.t() + 2.0 * torch.eye(3, dtype=torch.float64)
        sym_indef = torch.tensor(
            [[0.0, 1.5, -0.5], [1.5, 0.2, 0.8], [-0.5, 0.8, -1.2]], dtype=torch.float64
        )
        b64 = det_sin([3, 2], 50.0, 0.9, dtype=torch.float64)

        # 1. matrix_exp (+ grad on f64 & f32 + complex64)
        for mat_t, tol in [(a64, 1e-8), (a32, 1e-4)]:
            at = mat_t.clone().requires_grad_(True)
            yt = torch.linalg.matrix_exp(at)
            w_loss_t(yt).backward()
            af = fire.from_torch(mat_t, requires_grad=True)
            yf = fire.linalg.matrix_exp(af)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=tol)
            self._close(af.grad, at.grad, tol=tol * 10)
        ac64 = det_complex([3, 3], 51.0, 0.4, dtype=torch.complex64)
        self._close(fire.linalg.matrix_exp(fire.from_torch(ac64)), torch.linalg.matrix_exp(ac64), tol=1e-4)

        # 2. matrix_power, matrix_rank, multi_dot, vecdot, norm, diagonal, matmul, vander
        for n_pow in (-2, -1, 0, 1, 3):
            at = a64.clone().requires_grad_(True)
            yt = torch.linalg.matrix_power(at, n_pow)
            w_loss_t(yt).backward()
            af = fire.from_torch(a64, requires_grad=True)
            yf = fire.linalg.matrix_power(af, n_pow)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=1e-7)
            self._close(af.grad, at.grad, tol=1e-6)

        rank_def = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.5, 1.0, 1.5]], dtype=torch.float64)
        self._close(fire.linalg.matrix_rank(fire.from_torch(a64)), torch.linalg.matrix_rank(a64), tol=0.0)
        self._close(fire.linalg.matrix_rank(fire.from_torch(rank_def)), torch.linalg.matrix_rank(rank_def), tol=0.0)
        self._close(fire.linalg.matrix_rank(fire.from_torch(spd64), hermitian=True), torch.linalg.matrix_rank(spd64, hermitian=True), tol=0.0)

        md_mats = [det_sin([2, 5], 52.0, 0.6), det_sin([5, 4], 53.0, 0.6), det_sin([4, 3], 54.0, 0.6)]
        md_t = [m.clone().requires_grad_(True) for m in md_mats]
        md_ot = torch.linalg.multi_dot(md_t)
        w_loss_t(md_ot).backward()
        md_f = [fire.from_torch(m, requires_grad=True) for m in md_mats]
        md_of = fire.linalg.multi_dot(md_f)
        w_loss_f(md_of).backward()
        self._close(md_of, md_ot, tol=1e-4)
        for mf, mt in zip(md_f, md_t):
            self._close(mf.grad, mt.grad, tol=1e-4)

        vx_c, vy_c = det_complex([2, 4], 55.0, 0.7), det_complex([2, 4], 56.0, 0.7)
        self._close(fire.linalg.vecdot(fire.from_torch(vx_c), fire.from_torch(vy_c), dim=-1), torch.linalg.vecdot(vx_c, vy_c, dim=-1), tol=1e-4)
        vx_r, vy_r = det_sin([2, 4], 57.0, 0.8), det_sin([2, 4], 58.0, 0.8)
        self._close(fire.linalg.vecdot(fire.from_torch(vx_r), fire.from_torch(vy_r), dim=-1), torch.linalg.vecdot(vx_r, vy_r, dim=-1), tol=1e-4)

        self._close(fire.linalg.norm(fire.from_torch(a64)), torch.linalg.norm(a64), tol=1e-8)
        self._close(fire.linalg.norm(fire.from_torch(a64), ord="fro", dim=(-2, -1)), torch.linalg.norm(a64, ord="fro", dim=(-2, -1)), tol=1e-8)
        self._close(fire.linalg.norm(fire.from_torch(vx_r), ord=2, dim=-1), torch.linalg.norm(vx_r, ord=2, dim=-1), tol=1e-4)
        self._close(fire.linalg.diagonal(fire.from_torch(a64), offset=1), torch.linalg.diagonal(a64, offset=1), tol=0.0)
        self._close(fire.linalg.matmul(fire.from_torch(a64), fire.from_torch(b64)), torch.linalg.matmul(a64, b64), tol=1e-8)
        v_in = torch.tensor([1.0, 2.0, -3.0, 0.5], dtype=torch.float32)
        self._close(fire.linalg.vander(fire.from_torch(v_in), N=3), torch.linalg.vander(v_in, N=3), tol=1e-4)

        # 3. geqrf, householder_product, ormqr
        rect64 = det_sin([5, 3], 59.0, 0.9, dtype=torch.float64)
        a_qr_f, tau_f = fire.geqrf(fire.from_torch(rect64))
        q_hp_f = fire.linalg.householder_product(a_qr_f, tau_f)
        q_hp_t = q_hp_f.to_torch()
        r_part = torch.triu(a_qr_f.to_torch()[:3, :])
        torch.testing.assert_close(q_hp_t @ r_part, rect64, rtol=1e-8, atol=1e-8)
        torch.testing.assert_close(q_hp_t.t() @ q_hp_t, torch.eye(3, dtype=torch.float64), rtol=1e-8, atol=1e-8)

        other_l = det_sin([5, 2], 60.0, 0.7, dtype=torch.float64)
        a_qr_t, tau_t = torch.geqrf(rect64)
        # Verify ormqr matches Q_full @ other / Q_full^T @ other using Fire's own reflectors
        om_f = fire.ormqr(a_qr_f, tau_f, fire.from_torch(other_l), left=True, transpose=False)
        om_ft = fire.ormqr(a_qr_f, tau_f, om_f, left=True, transpose=True)
        self._close(om_ft, other_l, tol=1e-8)
        self._close(
            fire.ormqr(fire.from_torch(a_qr_t), fire.from_torch(tau_t), fire.from_torch(other_l), left=True, transpose=False),
            torch.ormqr(a_qr_t, tau_t, other_l, left=True, transpose=False),
            tol=1e-8,
        )

        # 4. ldl_factor, ldl_factor_ex, ldl_solve (symmetric indefinite + complex Hermitian + singular info)
        ld_f, piv_f = fire.linalg.ldl_factor(fire.from_torch(sym_indef), hermitian=False)
        sol_ldl_f = fire.linalg.ldl_solve(ld_f, piv_f, fire.from_torch(b64), hermitian=False)
        self._close(sol_ldl_f, torch.linalg.solve(sym_indef, b64), tol=1e-7)

        ld_ex_f, piv_ex_f, info_ex_f = fire.linalg.ldl_factor_ex(fire.from_torch(sym_indef), hermitian=False)
        self.assertEqual(int(info_ex_f.item()), 0)
        self._close(fire.linalg.ldl_solve(ld_ex_f, piv_ex_f, fire.from_torch(b64), hermitian=False), torch.linalg.solve(sym_indef, b64), tol=1e-7)

        h_c = det_complex([3, 3], 61.0, 0.6, dtype=torch.complex128)
        herm_c = h_c + h_c.conj().T + 3.0 * torch.eye(3, dtype=torch.complex128)
        b_c = det_complex([3, 2], 62.0, 0.6, dtype=torch.complex128)
        ld_h, piv_h = fire.linalg.ldl_factor(fire.from_torch(herm_c), hermitian=True)
        self._close(fire.linalg.ldl_solve(ld_h, piv_h, fire.from_torch(b_c), hermitian=True), torch.linalg.solve(herm_c, b_c), tol=1e-7)

        # 5. cholesky_ex, cholesky_solve, lu_factor_ex, solve_ex
        for upper in (False, True):
            c_l_f, c_info_f = fire.linalg.cholesky_ex(fire.from_torch(spd64), upper=upper)
            self.assertEqual(int(c_info_f.item()), 0)
            c_l_t = torch.linalg.cholesky(spd64, upper=upper)
            self._close(c_l_f, c_l_t, tol=1e-8)

            bt = b64.clone().requires_grad_(True)
            ut = c_l_t.clone().requires_grad_(True)
            cs_t = torch.cholesky_solve(bt, ut, upper=upper)
            w_loss_t(cs_t).backward()
            bf = fire.from_torch(b64, requires_grad=True)
            uf = fire.from_torch(c_l_t, requires_grad=True)
            cs_f = fire.cholesky_solve(bf, uf, upper=upper)
            w_loss_f(cs_f).backward()
            self._close(cs_f, cs_t, tol=1e-8)
            self._close(bf.grad, bt.grad, tol=1e-6)
            # Active triangle matches PyTorch 1-to-1; Fire also zeroes the unused triangle (passing finite-diff gradcheck)
            if upper:
                self._close(uf.grad.triu(), ut.grad.triu(), tol=1e-6)
                self._close(uf.grad.tril(-1), torch.zeros_like(ut.grad), tol=1e-12)
            else:
                self._close(uf.grad.tril(), ut.grad.tril(), tol=1e-6)
                self._close(uf.grad.triu(1), torch.zeros_like(ut.grad), tol=1e-12)
            # End-to-end SPD -> cholesky -> cholesky_solve full gradient matches PyTorch identically
            st = spd64.clone().requires_grad_(True)
            w_loss_t(torch.cholesky_solve(b64, torch.linalg.cholesky(st, upper=upper), upper=upper)).backward()
            sf = fire.from_torch(spd64, requires_grad=True)
            w_loss_f(fire.cholesky_solve(fire.from_torch(b64), fire.linalg.cholesky(sf, upper=upper), upper=upper)).backward()
            self._close(sf.grad, st.grad, tol=1e-6)

        _, non_spd_info = fire.linalg.cholesky_ex(fire.from_torch(-spd64))
        self.assertGreater(int(non_spd_info.item()), 0)
        with self.assertRaises(fire.linalg.LinAlgError):
            fire.linalg.cholesky_ex(fire.from_torch(-spd64), check_errors=True)

        lu_ex, piv_lu, info_lu = fire.linalg.lu_factor_ex(fire.from_torch(a64))
        self.assertEqual(int(info_lu.item()), 0)
        self._close(fire.linalg.lu_solve(lu_ex, piv_lu, fire.from_torch(b64)), torch.linalg.solve(a64, b64), tol=1e-8)
        _, _, info_lu_sing = fire.linalg.lu_factor_ex(fire.from_torch(torch.zeros((3, 3), dtype=torch.float64)))
        self.assertGreater(int(info_lu_sing.item()), 0)

        sv_ex_f, sv_info_f = fire.linalg.solve_ex(fire.from_torch(a64), fire.from_torch(b64), left=True)
        self.assertEqual(int(sv_info_f.item()), 0)
        self._close(sv_ex_f, torch.linalg.solve(a64, b64), tol=1e-8)
        _, sv_sing_info = fire.linalg.solve_ex(fire.from_torch(torch.zeros((3, 3), dtype=torch.float64)), fire.from_torch(b64))
        self.assertGreater(int(sv_sing_info.item()), 0)
        with self.assertRaises(fire.linalg.LinAlgError):
            fire.linalg.solve_ex(fire.from_torch(torch.zeros((3, 3), dtype=torch.float64)), fire.from_torch(b64), check_errors=True)

        # 6. tensorsolve & tensorinv
        ts_a = torch.eye(2 * 3, dtype=torch.float64).reshape(2, 3, 2, 3) + 0.1 * det_sin([2, 3, 2, 3], 63.0, 1.0, dtype=torch.float64)
        ts_b = det_sin([2, 3], 64.0, 1.0, dtype=torch.float64)
        self._close(fire.linalg.tensorsolve(fire.from_torch(ts_a), fire.from_torch(ts_b)), torch.linalg.tensorsolve(ts_a, ts_b), tol=1e-7)
        self._close(fire.linalg.tensorinv(fire.from_torch(ts_a), ind=2), torch.linalg.tensorinv(ts_a, ind=2), tol=1e-7)

        # 7. svd_lowrank, pca_lowrank, lobpcg
        lr_u = det_sin([10, 3], 65.0, 1.0, dtype=torch.float64)
        lr_v = det_sin([8, 3], 66.0, 1.0, dtype=torch.float64)
        lr_a = lr_u @ lr_v.t()
        u_lr, s_lr, v_lr = fire.svd_lowrank(fire.from_torch(lr_a), q=4, niter=4)
        rec_lr = u_lr.to_torch() @ torch.diag(s_lr.to_torch()) @ v_lr.to_torch().t()
        torch.testing.assert_close(rec_lr, lr_a, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(s_lr.to_torch()[:3], torch.linalg.svdvals(lr_a)[:3], rtol=1e-4, atol=1e-4)

        pc_a = lr_a + torch.linspace(0.1, 0.8, 8, dtype=torch.float64).unsqueeze(0)
        u_pc, s_pc, v_pc = fire.pca_lowrank(fire.from_torch(pc_a), q=3, center=True, niter=4)
        pc_centered = pc_a - pc_a.mean(dim=0, keepdim=True)
        rec_pc = u_pc.to_torch() @ torch.diag(s_pc.to_torch()) @ v_pc.to_torch().t()
        torch.testing.assert_close(rec_pc, pc_centered, rtol=1e-4, atol=1e-4)

        sym6 = det_sin([6, 6], 67.0, 0.7, dtype=torch.float64)
        sym6 = sym6 @ sym6.t() + torch.diag(torch.tensor([1.0, 2.5, 4.0, 6.0, 9.0, 14.0], dtype=torch.float64))
        ev_all = torch.linalg.eigvalsh(sym6)
        for largest, exp_e in [(True, ev_all[-2:].flip(0)), (False, ev_all[:2])]:
            e_f, x_f = fire.lobpcg(fire.from_torch(sym6), k=2, largest=largest)
            e_t = torch.sort(e_f.to_torch(), descending=largest).values
            torch.testing.assert_close(e_t, exp_e, rtol=1e-3, atol=1e-3)
            resid = torch.linalg.matrix_norm(sym6 @ x_f.to_torch() - x_f.to_torch() @ torch.diag(e_f.to_torch())).item()
            self.assertLess(resid, 1e-2)

    # ------------------------------------------------------------------
    # 5. Group 26A: Special Tails, Hermitian FFT2/N, Signal Windows & Masked Tails
    # ------------------------------------------------------------------

    def test_group26a_special_fft_windows_and_masked_parity(self) -> None:
        # 1. Special unary Bessel/Airy tails: forward vs PyTorch (f32 & f64) + f64 finite-diff grad check
        x_pos64 = torch.tensor([0.35, 1.0, 2.25, 4.5], dtype=torch.float64)
        x_any64 = torch.tensor([-3.0, -0.8, 0.25, 1.75, 3.5], dtype=torch.float64)
        sp_cases = [
            ("modified_bessel_i0", fire.special.modified_bessel_i0, torch.special.modified_bessel_i0, x_any64),
            ("modified_bessel_i1", fire.special.modified_bessel_i1, torch.special.modified_bessel_i1, x_any64),
            ("modified_bessel_k0", fire.special.modified_bessel_k0, torch.special.modified_bessel_k0, x_pos64),
            ("modified_bessel_k1", fire.special.modified_bessel_k1, torch.special.modified_bessel_k1, x_pos64),
            ("scaled_modified_bessel_k0", fire.special.scaled_modified_bessel_k0, torch.special.scaled_modified_bessel_k0, x_pos64),
            ("scaled_modified_bessel_k1", fire.special.scaled_modified_bessel_k1, torch.special.scaled_modified_bessel_k1, x_pos64),
            ("spherical_bessel_j0", fire.special.spherical_bessel_j0, torch.special.spherical_bessel_j0, x_any64),
            ("airy_ai", fire.special.airy_ai, torch.special.airy_ai, x_any64),
        ]
        eps_fd = 1e-6
        for label, fn_f, fn_t, inp64 in sp_cases:
            with self.subTest(special_tail=label):
                self._close(fn_f(fire.from_torch(inp64.to(torch.float32))), fn_t(inp64.to(torch.float32)), tol=1e-4)
                xf = fire.from_torch(inp64, requires_grad=True)
                yf = fn_f(xf)
                self._close(yf, fn_t(inp64), tol=1e-6)
                fire.sum(yf).backward()
                fd = (fn_t(inp64 + eps_fd) - fn_t(inp64 - eps_fd)) / (2.0 * eps_fd)
                self._close(xf.grad, fd, tol=1e-4)

        # 2. Chebyshev V, W & Shifted T, U, V, W (scalar & broadcast tensor degrees + f64 FD grad)
        x_ch = torch.tensor([-0.75, -0.2, 0.35, 0.85], dtype=torch.float64)
        n_vec = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        cheb_cases = [
            ("chebyshev_v", fire.special.chebyshev_polynomial_v, torch.special.chebyshev_polynomial_v),
            ("chebyshev_w", fire.special.chebyshev_polynomial_w, torch.special.chebyshev_polynomial_w),
            ("shifted_t", fire.special.shifted_chebyshev_polynomial_t, torch.special.shifted_chebyshev_polynomial_t),
            ("shifted_u", fire.special.shifted_chebyshev_polynomial_u, torch.special.shifted_chebyshev_polynomial_u),
            ("shifted_v", fire.special.shifted_chebyshev_polynomial_v, torch.special.shifted_chebyshev_polynomial_v),
            ("shifted_w", fire.special.shifted_chebyshev_polynomial_w, torch.special.shifted_chebyshev_polynomial_w),
        ]
        for label, fn_f, fn_t in cheb_cases:
            with self.subTest(chebyshev=label):
                for deg in (0, 1, 2, 4):
                    self._close(fn_f(fire.from_torch(x_ch.to(torch.float32)), deg), fn_t(x_ch.to(torch.float32), deg), tol=1e-4)
                xf = fire.from_torch(x_ch, requires_grad=True)
                yf = fn_f(xf, fire.from_torch(n_vec))
                self._close(yf, fn_t(x_ch, n_vec), tol=1e-6)
                fire.sum(yf).backward()
                fd = (fn_t(x_ch + eps_fd, n_vec) - fn_t(x_ch - eps_fd, n_vec)) / (2.0 * eps_fd)
                self._close(xf.grad, fd, tol=1e-4)

        # 3. Hermitian 2D & ND FFT tails: hfft2, ihfft2, hfftn, ihfftn
        x2_r = det_sin([4, 6], 70.0, 1.0, dtype=torch.float32)
        x3_r = det_sin([2, 3, 6], 71.0, 1.0, dtype=torch.float32)
        for norm in ("backward", "ortho", "forward"):
            with self.subTest(fft_norm=norm):
                ih2_t = torch.fft.ihfft2(x2_r, norm=norm)
                ih2_f = fire.fft.ihfft2(fire.from_torch(x2_r), norm=norm)
                self._close(ih2_f, ih2_t, tol=1e-4)
                self._close(fire.fft.hfft2(ih2_f, s=(4, 6), norm=norm), torch.fft.hfft2(ih2_t, s=(4, 6), norm=norm), tol=1e-4)

                ihn_t = torch.fft.ihfftn(x3_r, norm=norm)
                ihn_f = fire.fft.ihfftn(fire.from_torch(x3_r), norm=norm)
                self._close(ihn_f, ihn_t, tol=1e-4)
                self._close(fire.fft.hfftn(ihn_f, s=(2, 3, 6), norm=norm), torch.fft.hfftn(ihn_t, s=(2, 3, 6), norm=norm), tol=1e-4)

        # 4. Signal windows tails: nuttall, general_cosine, general_hamming
        fw, tw = fire.signal.windows, torch.signal.windows
        for m in (0, 1, 5, 6, 11):
            for sym in (True, False):
                with self.subTest(window_M=m, sym=sym):
                    self._close(fw.nuttall(m, sym=sym), tw.nuttall(m, sym=sym), tol=1e-5)
                    self._close(fw.general_cosine(m, a=[0.42, 0.5, 0.08], sym=sym), tw.general_cosine(m, a=[0.42, 0.5, 0.08], sym=sym), tol=1e-5)
                    self._close(fw.general_hamming(m, alpha=0.54, sym=sym), tw.general_hamming(m, alpha=0.54, sym=sym), tol=1e-5)
                    self._close(fw.nuttall(m, sym=sym, dtype="f64"), tw.nuttall(m, sym=sym, dtype=torch.float64), tol=1e-10)

        # 5. fire.masked tails: median & logaddexp (with NaN-in-masked-slot zero-leak backward isolation!)
        fm = fire.masked
        mx_clean = torch.tensor([[10.0, 99.0, 2.0, 6.0], [1.0, 5.0, 3.0, 7.0]], dtype=torch.float32)
        mm_valid_t = torch.tensor([[True, False, True, True], [True, True, False, True]], dtype=torch.bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._close(
                fm.median(fire.from_torch(mx_clean), dim=1, mask=fire.from_torch(mm_valid_t)),
                torch.masked.median(mx_clean, dim=1, mask=mm_valid_t),
                tol=1e-5,
            )

        # All-False row + NaN-in-masked-slot zero-leak backward isolation
        mm_t = torch.tensor([[True, False, True, True], [False, False, False, False]], dtype=torch.bool)
        mx_nan = mx_clean.clone()
        mx_nan[~mm_t] = float("nan")
        mm_f = fire.from_torch(mm_t)

        xf_med = fire.from_torch(mx_nan, requires_grad=True)
        res_med = fm.median(xf_med, dim=1, mask=mm_f)
        med_data = res_med.get_data() if fm.is_masked_tensor(res_med) else res_med
        self.assertAlmostEqual(float(med_data.tolist()[0]), 6.0, places=5)
        self.assertAlmostEqual(float(med_data.tolist()[1]), 0.0, places=5)
        fire.sum(med_data).backward()
        g_med = xf_med.grad.to_torch()
        self.assertFalse(bool(torch.isnan(g_med).any().item()))
        torch.testing.assert_close(g_med[~mm_t], torch.zeros_like(g_med[~mm_t]), rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            g_med[0], torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32), rtol=0.0, atol=0.0
        )

        # masked.logaddexp with MaskedTensor, plain Tensor + masks, & NaN isolation
        la_a = torch.tensor([1.0, float("nan"), float("-inf"), 2.0], dtype=torch.float32)
        la_ma = torch.tensor([True, False, True, True], dtype=torch.bool)
        la_b = torch.tensor([2.0, 3.0, float("-inf"), float("nan")], dtype=torch.float32)
        la_mb = torch.tensor([True, True, True, False], dtype=torch.bool)
        af_la = fire.from_torch(la_a, requires_grad=True)
        bf_la = fire.from_torch(la_b, requires_grad=True)
        mt_a = fm.as_masked_tensor(af_la, fire.from_torch(la_ma))
        mt_b = fm.as_masked_tensor(bf_la, fire.from_torch(la_mb))
        res_la = fm.logaddexp(mt_a, mt_b)
        self.assertTrue(fm.is_masked_tensor(res_la))
        la_data = res_la.get_data()
        la_both = la_ma & la_mb
        self._close(res_la.get_mask(), la_both, tol=0.0)
        exp0 = math.log(math.exp(1.0) + math.exp(2.0))
        self.assertAlmostEqual(float(la_data.tolist()[0]), exp0, places=5)
        self.assertEqual(float(la_data.tolist()[2]), float("-inf"))
        fire.sum(fire.where(fire.tensor([True, False, False, False], dtype="bool"), la_data, fire.zeros_like(la_data))).backward()
        self.assertFalse(bool(torch.isnan(af_la.grad.to_torch()).any().item()))
        self.assertFalse(bool(torch.isnan(bf_la.grad.to_torch()).any().item()))
        # Plain Tensor call with explicit input_mask / other_mask returns a Tensor
        plain_la = fm.logaddexp(
            fire.from_torch(la_a), fire.from_torch(la_b),
            input_mask=fire.from_torch(la_ma), other_mask=fire.from_torch(la_mb),
        )
        self.assertIsInstance(plain_la, fire.Tensor)
        self.assertAlmostEqual(float(plain_la.tolist()[0]), exp0, places=5)

    # ------------------------------------------------------------------
    # 6. Group 26B: nn Module Wrappers, Lazy, 3D Pad, Pool/Unpool, Losses & Functional
    # ------------------------------------------------------------------

    def test_group26b_nn_modules_lazy_pad_pool_losses_and_functional_parity(self) -> None:
        # 1. Activation module wrappers & functional equivalents
        x_act = det_sin([2, 3, 4, 4], 80.0, 2.5)
        act_cases = [
            ("ReLU", fire.nn.ReLU(), tnn.ReLU()),
            ("GELU", fire.nn.GELU(), tnn.GELU()),
            ("SiLU", fire.nn.SiLU(), tnn.SiLU()),
            ("Sigmoid", fire.nn.Sigmoid(), tnn.Sigmoid()),
            ("Tanh", fire.nn.Tanh(), tnn.Tanh()),
            ("Softmax", fire.nn.Softmax(dim=-1), tnn.Softmax(dim=-1)),
            ("Softmax2d", fire.nn.Softmax2d(), tnn.Softmax2d()),
            ("LogSoftmax", fire.nn.LogSoftmax(dim=-1), tnn.LogSoftmax(dim=-1)),
            ("Softmin", fire.nn.Softmin(dim=-1), tnn.Softmin(dim=-1)),
            ("ReLU6", fire.nn.ReLU6(), tnn.ReLU6()),
            ("Hardshrink", fire.nn.Hardshrink(0.6), tnn.Hardshrink(0.6)),
            ("Softshrink", fire.nn.Softshrink(0.6), tnn.Softshrink(0.6)),
            ("Tanhshrink", fire.nn.Tanhshrink(), tnn.Tanhshrink()),
            ("Threshold", fire.nn.Threshold(0.3, -1.0), tnn.Threshold(0.3, -1.0)),
        ]
        for label, mf, mt in act_cases:
            with self.subTest(nn_act=label):
                xt = x_act.clone().requires_grad_(True)
                ot = mt(xt)
                w_loss_t(ot).backward()
                xf = fire.from_torch(x_act, requires_grad=True)
                of = mf(xf)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-4)
                self._close(xf.grad, xt.grad, tol=1e-4)

        # RReLU (eval mode deterministic parity + train mode bounds)
        rr_f = fire.nn.RReLU(0.1, 0.3)
        rr_t = tnn.RReLU(0.1, 0.3)
        rr_f.eval()
        rr_t.eval()
        self._close(rr_f(fire.from_torch(x_act)), rr_t(x_act), tol=1e-5)
        rr_f.train()
        rr_tr = rr_f(fire.from_torch(x_act)).to_torch()
        self.assertEqual(rr_tr.shape, x_act.shape)
        self.assertTrue(bool(torch.isfinite(rr_tr).all().item()))

        # Functional equivalents
        self._close(FF.relu6(fire.from_torch(x_act)), TF.relu6(x_act), tol=1e-5)
        self._close(FF.rrelu(fire.from_torch(x_act), 0.1, 0.3, training=False), TF.rrelu(x_act, 0.1, 0.3, training=False), tol=1e-5)
        self._close(FF.hardshrink(fire.from_torch(x_act), 0.5), TF.hardshrink(x_act, 0.5), tol=1e-5)
        self._close(FF.softshrink(fire.from_torch(x_act), 0.5), TF.softshrink(x_act, 0.5), tol=1e-5)
        self._close(FF.tanhshrink(fire.from_torch(x_act)), TF.tanhshrink(x_act), tol=1e-5)
        self._close(FF.threshold(fire.from_torch(x_act), 0.2, 0.0), TF.threshold(x_act, 0.2, 0.0), tol=1e-5)
        self._close(FF.softmin(fire.from_torch(x_act), dim=1), TF.softmin(x_act, dim=1), tol=1e-5)
        self._close(FF.normalize(fire.from_torch(x_act), p=2.0, dim=1), TF.normalize(x_act, p=2.0, dim=1), tol=1e-4)

        lx_t = det_sin([3, 5], 81.0, 0.8)
        lw_t = det_sin([4, 5], 82.0, 0.6)
        lb_t = det_sin([4], 83.0, 0.2)
        self._close(FF.linear(fire.from_torch(lx_t), fire.from_torch(lw_t), fire.from_torch(lb_t)), TF.linear(lx_t, lw_t, lb_t), tol=1e-4)

        # Functional dropout family & batch_norm
        x3_t = det_sin([2, 3, 4], 84.0, 1.0)
        x5_t = det_sin([2, 3, 3, 3, 3], 85.0, 1.0)
        self._close(FF.dropout(fire.from_torch(x_act), p=0.5, training=False), x_act, tol=0.0)
        self._close(FF.dropout1d(fire.from_torch(x3_t), p=0.5, training=False), x3_t, tol=0.0)
        self._close(FF.dropout2d(fire.from_torch(x_act), p=0.5, training=False), x_act, tol=0.0)
        self._close(FF.dropout3d(fire.from_torch(x5_t), p=0.5, training=False), x5_t, tol=0.0)
        self._close(FF.alpha_dropout(fire.from_torch(x_act), p=0.3, training=False), x_act, tol=0.0)
        self.assertEqual(FF.dropout2d(fire.from_torch(x_act), p=0.5, training=True).shape, tuple(x_act.shape))
        self.assertEqual(FF.alpha_dropout(fire.from_torch(x_act), p=0.3, training=True).shape, tuple(x_act.shape))

        bn_rm, bn_rv = torch.zeros(3), torch.ones(3)
        bn_w, bn_b = torch.ones(3), torch.zeros(3)
        self._close(
            FF.batch_norm(fire.from_torch(x_act), fire.from_torch(bn_rm.clone()), fire.from_torch(bn_rv.clone()), fire.from_torch(bn_w), fire.from_torch(bn_b), training=False),
            TF.batch_norm(x_act, bn_rm.clone(), bn_rv.clone(), bn_w, bn_b, training=False),
            tol=1e-4,
        )

        # AvgPool2d, MaxPool2d, CrossEntropyLoss wrappers
        self._close(fire.nn.AvgPool2d(2, stride=2)(fire.from_torch(x_act)), tnn.AvgPool2d(2, stride=2)(x_act), tol=1e-5)
        mp_v_f, mp_i_f = fire.nn.MaxPool2d(2, stride=2, return_indices=True)(fire.from_torch(x_act))
        mp_v_t, mp_i_t = tnn.MaxPool2d(2, stride=2, return_indices=True)(x_act)
        self._close(mp_v_f, mp_v_t, tol=1e-5)
        self.assertEqual(mp_i_f.tolist(), mp_i_t.tolist())

        ce_logits = det_sin([4, 5], 86.0, 1.2)
        ce_tgt = torch.tensor([0, 2, -100, 4], dtype=torch.int64)
        self._close(
            fire.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)(fire.from_torch(ce_logits), fire.from_torch(ce_tgt.to(torch.int32))),
            tnn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)(ce_logits, ce_tgt),
            tol=1e-4,
        )

        # 2. ParameterList & ParameterDict inside a Module
        class _ContainerMod(fire.nn.Module):
            def __init__(self) -> None:
                self.plist = fire.nn.ParameterList([fire.ones([2], requires_grad=True)])
                self.plist.append(fire.zeros([3], requires_grad=True))
                self.pdict = fire.nn.ParameterDict({"a": fire.ones([2, 2], requires_grad=True)})
                self.pdict["b"] = fire.zeros([4], requires_grad=True)

        cm = _ContainerMod()
        self.assertEqual(len(cm.plist), 2)
        self.assertEqual(len(cm.pdict), 2)
        self.assertIn("a", cm.pdict)
        pnames = {k for k, _ in cm.named_parameters()}
        self.assertEqual(pnames, {"plist.0", "plist.1", "pdict.a", "pdict.b"})
        sd = cm.state_dict()
        self.assertEqual(set(sd.keys()), pnames)
        cm.to(dtype="f64")
        self.assertTrue(all(p.dtype == "f64" for p in cm.parameters()))

        # 3. Lazy modules: LazyLinear, LazyConv1d..3d, LazyBatchNorm1d..3d
        lazy_lin = fire.nn.LazyLinear(5)
        self.assertFalse(lazy_lin.is_initialized)
        self.assertEqual(lazy_lin.parameters(), [])
        y_ll = lazy_lin(fire.from_torch(det_sin([2, 4], 87.0)))
        self.assertTrue(lazy_lin.is_initialized)
        self.assertEqual(lazy_lin.in_features, 4)
        self.assertEqual(y_ll.shape, (2, 5))
        self.assertEqual(len(lazy_lin.parameters()), 2)

        for name, mod, inp_shape, exp_c in [
            ("LazyConv1d", fire.nn.LazyConv1d(6, 3, padding=1), [2, 3, 8], 3),
            ("LazyConv2d", fire.nn.LazyConv2d(6, 3, padding=1), [2, 3, 6, 6], 3),
            ("LazyConv3d", fire.nn.LazyConv3d(4, 3, padding=1), [1, 2, 4, 4, 4], 2),
        ]:
            with self.subTest(lazy=name):
                self.assertFalse(mod.is_initialized)
                xf = fire.from_torch(det_sin(inp_shape, 88.0, 0.5), requires_grad=True)
                yf = mod(xf)
                self.assertTrue(mod.is_initialized)
                self.assertEqual(mod.in_channels, exp_c)
                fire.sum(yf).backward()
                self.assertIsNotNone(xf.grad)

        for name, mod, inp_shape, exp_f in [
            ("LazyBatchNorm1d", fire.nn.LazyBatchNorm1d(), [3, 4, 5], 4),
            ("LazyBatchNorm2d", fire.nn.LazyBatchNorm2d(), [2, 3, 4, 4], 3),
            ("LazyBatchNorm3d", fire.nn.LazyBatchNorm3d(), [2, 3, 3, 3, 3], 3),
        ]:
            with self.subTest(lazy=name):
                self.assertFalse(mod.is_initialized)
                xf = fire.from_torch(det_sin(inp_shape, 89.0, 0.8), requires_grad=True)
                yf = mod(xf)
                self.assertTrue(mod.is_initialized)
                self.assertEqual(mod.num_features, exp_f)
                self.assertEqual(yf.shape, tuple(inp_shape))
                fire.sum(yf).backward()
                self.assertIsNotNone(xf.grad)

        # 4. 1D/2D/3D Padding modules
        p1_x = det_sin([2, 3, 5], 90.0)
        p2_x = det_sin([1, 2, 4, 5], 91.0)
        p3_x = det_sin([1, 2, 3, 4, 4], 92.0)
        pad_cases = [
            ("ZeroPad1d", fire.nn.ZeroPad1d((1, 2)), tnn.ZeroPad1d((1, 2)), p1_x),
            ("ZeroPad2d", fire.nn.ZeroPad2d((1, 2, 1, 0)), tnn.ZeroPad2d((1, 2, 1, 0)), p2_x),
            ("ZeroPad3d", fire.nn.ZeroPad3d((1, 1, 0, 1, 1, 0)), tnn.ZeroPad3d((1, 1, 0, 1, 1, 0)), p3_x),
            ("ConstantPad1d", fire.nn.ConstantPad1d(2, -0.5), tnn.ConstantPad1d(2, -0.5), p1_x),
            ("ConstantPad2d", fire.nn.ConstantPad2d(1, 0.75), tnn.ConstantPad2d(1, 0.75), p2_x),
            ("ConstantPad3d", fire.nn.ConstantPad3d(1, 0.25), tnn.ConstantPad3d(1, 0.25), p3_x),
            ("ReflectionPad3d", fire.nn.ReflectionPad3d(1), tnn.ReflectionPad3d(1), p3_x),
            ("ReplicationPad3d", fire.nn.ReplicationPad3d(1), tnn.ReplicationPad3d(1), p3_x),
            ("CircularPad3d", fire.nn.CircularPad3d(1), tnn.CircularPad3d(1), p3_x),
        ]
        for label, mf, mt, inp in pad_cases:
            with self.subTest(pad=label):
                xt = inp.clone().requires_grad_(True)
                ot = mt(xt)
                w_loss_t(ot).backward()
                xf = fire.from_torch(inp, requires_grad=True)
                of = mf(xf)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-5)
                self._close(xf.grad, xt.grad, tol=1e-5)

        # 5. LPPool1d..3d, FractionalMaxPool2d/3d, MaxUnpool1d/3d
        lp1_x = det_sin([2, 2, 6], 93.0, 1.0) + 1.5
        lp2_x = det_sin([1, 2, 6, 6], 94.0, 1.0) + 1.5
        lp3_x = det_sin([1, 2, 4, 4, 4], 95.0, 1.0) + 1.5
        for label, mf, mt, ff_fn, tf_fn, inp in [
            ("LPPool1d", fire.nn.LPPool1d(2.0, 2, stride=2), tnn.LPPool1d(2.0, 2, stride=2), FF.lp_pool1d, TF.lp_pool1d, lp1_x),
            ("LPPool2d", fire.nn.LPPool2d(2.0, 2, stride=2), tnn.LPPool2d(2.0, 2, stride=2), FF.lp_pool2d, TF.lp_pool2d, lp2_x),
            ("LPPool3d", fire.nn.LPPool3d(2.0, 2, stride=2), tnn.LPPool3d(2.0, 2, stride=2), FF.lp_pool3d, TF.lp_pool3d, lp3_x),
        ]:
            with self.subTest(pool=label):
                xt = inp.clone().requires_grad_(True)
                ot = mt(xt)
                w_loss_t(ot).backward()
                xf = fire.from_torch(inp, requires_grad=True)
                of = mf(xf)
                w_loss_f(of).backward()
                self._close(of, ot, tol=1e-4)
                self._close(xf.grad, xt.grad, tol=1e-4)
                self._close(ff_fn(fire.from_torch(inp), 2.0, 2, stride=2), tf_fn(inp, 2.0, 2, stride=2), tol=1e-4)

        # FractionalMaxPool2d/3d with deterministic _random_samples (+ return_indices + grad)
        fmp2_x = det_sin([1, 2, 7, 7], 96.0, 1.5)
        rs2 = torch.full((1, 2, 2), 0.35, dtype=torch.float32)
        xt = fmp2_x.clone().requires_grad_(True)
        yt2, it2 = tnn.FractionalMaxPool2d(2, output_size=(3, 4), return_indices=True, _random_samples=rs2)(xt)
        w_loss_t(yt2).backward()
        xf = fire.from_torch(fmp2_x, requires_grad=True)
        yf2, if2 = fire.nn.FractionalMaxPool2d(2, output_size=(3, 4), return_indices=True, _random_samples=fire.from_torch(rs2))(xf)
        w_loss_f(yf2).backward()
        self._close(yf2, yt2, tol=1e-5)
        self._close(if2, it2, tol=0.0)
        self._close(xf.grad, xt.grad, tol=1e-5)

        fmp3_x = det_sin([1, 2, 6, 6, 6], 97.0, 1.5)
        rs3 = torch.full((1, 2, 3), 0.4, dtype=torch.float32)
        xt = fmp3_x.clone().requires_grad_(True)
        yt3, it3 = tnn.FractionalMaxPool3d(2, output_size=(3, 3, 3), return_indices=True, _random_samples=rs3)(xt)
        w_loss_t(yt3).backward()
        xf = fire.from_torch(fmp3_x, requires_grad=True)
        yf3, if3 = fire.nn.FractionalMaxPool3d(2, output_size=(3, 3, 3), return_indices=True, _random_samples=fire.from_torch(rs3))(xf)
        w_loss_f(yf3).backward()
        self._close(yf3, yt3, tol=1e-5)
        self._close(if3, it3, tol=0.0)
        self._close(xf.grad, xt.grad, tol=1e-5)

        # MaxUnpool1d & MaxUnpool3d (+ functional + grad)
        mu1_in = det_sin([2, 2, 6], 98.0, 1.4)
        p1_v, p1_i = TF.max_pool1d(mu1_in, 2, stride=2, return_indices=True)
        vt = p1_v.detach().clone().requires_grad_(True)
        ut1 = tnn.MaxUnpool1d(2, stride=2)(vt, p1_i)
        w_loss_t(ut1).backward()
        vf = fire.from_torch(p1_v.detach(), requires_grad=True)
        uf1 = fire.nn.MaxUnpool1d(2, stride=2)(vf, fire.from_torch(p1_i))
        w_loss_f(uf1).backward()
        self._close(uf1, ut1, tol=1e-5)
        self._close(vf.grad, vt.grad, tol=1e-5)
        self._close(FF.max_unpool1d(fire.from_torch(p1_v.detach()), fire.from_torch(p1_i), 2, stride=2), ut1.detach(), tol=1e-5)

        mu3_in = det_sin([1, 2, 4, 4, 4], 99.0, 1.4)
        p3_v, p3_i = TF.max_pool3d(mu3_in, 2, stride=2, return_indices=True)
        vt = p3_v.detach().clone().requires_grad_(True)
        ut3 = tnn.MaxUnpool3d(2, stride=2)(vt, p3_i)
        w_loss_t(ut3).backward()
        vf = fire.from_torch(p3_v.detach(), requires_grad=True)
        uf3 = fire.nn.MaxUnpool3d(2, stride=2)(vf, fire.from_torch(p3_i))
        w_loss_f(uf3).backward()
        self._close(uf3, ut3, tol=1e-5)
        self._close(vf.grad, vt.grad, tol=1e-5)
        self._close(FF.max_unpool3d(fire.from_torch(p3_v.detach()), fire.from_torch(p3_i), 2, stride=2), ut3.detach(), tol=1e-5)

        # 6. Margin losses: MultiMarginLoss, MultiLabelMarginLoss, MultiLabelSoftMarginLoss, SoftMarginLoss, TripletMarginWithDistanceLoss
        mm_x = det_sin([3, 4], 100.0, 1.2)
        mm_tgt = torch.tensor([1, 3, 0], dtype=torch.int64)
        mm_w = torch.tensor([1.0, 1.5, 0.8, 1.2], dtype=torch.float32)
        for p_ord in (1, 2):
            xt = mm_x.clone().requires_grad_(True)
            ot = tnn.MultiMarginLoss(p=p_ord, margin=0.8, weight=mm_w)(xt, mm_tgt)
            ot.backward()
            xf = fire.from_torch(mm_x, requires_grad=True)
            of = fire.nn.MultiMarginLoss(p=p_ord, margin=0.8, weight=fire.from_torch(mm_w))(xf, fire.from_torch(mm_tgt))
            of.backward()
            self._close(of, ot, tol=1e-4)
            self._close(xf.grad, xt.grad, tol=1e-4)

        mlm_tgt = torch.tensor([[3, 0, -1, 1], [2, -1, 0, 0], [1, 2, 0, -1]], dtype=torch.int64)
        xt = mm_x.clone().requires_grad_(True)
        ot = tnn.MultiLabelMarginLoss()(xt, mlm_tgt)
        ot.backward()
        xf = fire.from_torch(mm_x, requires_grad=True)
        of = fire.nn.MultiLabelMarginLoss()(xf, fire.from_torch(mlm_tgt))
        of.backward()
        self._close(of, ot, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)

        mlsm_tgt = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]], dtype=torch.float32)
        xt = mm_x.clone().requires_grad_(True)
        ot = tnn.MultiLabelSoftMarginLoss(weight=mm_w)(xt, mlsm_tgt)
        ot.backward()
        xf = fire.from_torch(mm_x, requires_grad=True)
        of = fire.nn.MultiLabelSoftMarginLoss(weight=fire.from_torch(mm_w))(xf, fire.from_torch(mlsm_tgt))
        of.backward()
        self._close(of, ot, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)

        sm_tgt = torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0], [1.0, 1.0, -1.0, -1.0]], dtype=torch.float32)
        xt = mm_x.clone().requires_grad_(True)
        ot = tnn.SoftMarginLoss()(xt, sm_tgt)
        ot.backward()
        xf = fire.from_torch(mm_x, requires_grad=True)
        of = fire.nn.SoftMarginLoss()(xf, fire.from_torch(sm_tgt))
        of.backward()
        self._close(of, ot, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)

        anc = det_sin([3, 4], 101.0, 1.0)
        pos = det_sin([3, 4], 102.0, 1.0)
        neg = det_sin([3, 4], 103.0, 1.0)
        for use_custom in (False, True):
            at, pt, nt = anc.clone().requires_grad_(True), pos.clone().requires_grad_(True), neg.clone().requires_grad_(True)
            dist_t = (lambda a, b: (a - b).abs().sum(dim=-1)) if use_custom else None
            dist_f = (lambda a, b: fire.sum(fire.abs(a - b), dim=-1)) if use_custom else None
            ot = tnn.TripletMarginWithDistanceLoss(distance_function=dist_t, margin=1.2, swap=True)(at, pt, nt)
            ot.backward()
            af, pf, nf = (fire.from_torch(t, requires_grad=True) for t in (anc, pos, neg))
            of = fire.nn.TripletMarginWithDistanceLoss(distance_function=dist_f, margin=1.2, swap=True)(af, pf, nf)
            of.backward()
            self._close(of, ot, tol=1e-4)
            self._close(af.grad, at.grad, tol=1e-4)
            self._close(pf.grad, pt.grad, tol=1e-4)
            self._close(nf.grad, nt.grad, tol=1e-4)

    # ------------------------------------------------------------------
    # 7. Group 26B: Optimizers (Adamax, ASGD, Rprop, SparseAdam) & LR Schedulers
    # ------------------------------------------------------------------

    def test_group26b_optimizers_and_lr_schedulers_parity(self) -> None:
        # 1. Adamax, ASGD, Rprop multi-step exact parity vs PyTorch
        w0 = det_sin([3, 4], 110.0, 1.0)
        grads = [det_sin([3, 4], 111.0 + s, 0.6) for s in range(4)]
        # Include sign flips & exact zeros in step 2 for Rprop coverage
        grads[2] = torch.tensor(
            [[-0.4, 0.5, 0.0, -0.3], [0.2, -0.7, 0.6, 0.0], [-0.5, -0.2, 0.8, 0.1]], dtype=torch.float32
        )

        opt_pairs = [
            (
                "Adamax",
                lambda p: toptim.Adamax(p, lr=2e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.05),
                lambda p: fire.optim.Adamax(p, lr=2e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.05),
            ),
            (
                "ASGD",
                lambda p: toptim.ASGD(p, lr=5e-2, lambd=1e-3, alpha=0.75, t0=2.0, weight_decay=0.01),
                lambda p: fire.optim.ASGD(p, lr=5e-2, lambd=1e-3, alpha=0.75, t0=2.0, weight_decay=0.01),
            ),
            (
                "Rprop",
                lambda p: toptim.Rprop(p, lr=5e-2, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0)),
                lambda p: fire.optim.Rprop(p, lr=5e-2, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0)),
            ),
        ]
        for label, mk_t, mk_f in opt_pairs:
            with self.subTest(optimizer=label):
                pt = w0.clone().requires_grad_(True)
                pf = fire.from_torch(w0, requires_grad=True)
                ot, of = mk_t([pt]), mk_f([pf])
                for g in grads:
                    pt.grad = g.clone()
                    pf.grad = fire.from_torch(g)
                    ot.step()
                    of.step()
                self._close(pf, pt, tol=1e-4)

        # 2. SparseAdam: active rows match exact Adam updates; zero-grad rows stay completely untouched
        sa_w0 = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float32)
        pf_sa = fire.from_torch(sa_w0, requires_grad=True)
        opt_sa = fire.optim.SparseAdam([pf_sa], lr=0.1, betas=(0.9, 0.999), eps=1e-8)

        # Step 1: only row 0 active
        g1 = torch.tensor([[0.5, -0.5], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
        pf_sa.grad = fire.from_torch(g1)
        opt_sa.step()
        v1 = pf_sa.to_torch()
        torch.testing.assert_close(v1[1:], sa_w0[1:], rtol=0.0, atol=0.0)
        torch.testing.assert_close(v1[0], torch.tensor([0.9, 2.1]), rtol=1e-5, atol=1e-5)

        # Step 2: row 0 zero grad, row 2 active -> row 0 & row 1 must stay frozen
        g2 = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, -2.0]], dtype=torch.float32)
        pf_sa.grad = fire.from_torch(g2)
        opt_sa.step()
        v2 = pf_sa.to_torch()
        torch.testing.assert_close(v2[0], v1[0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(v2[1], sa_w0[1], rtol=0.0, atol=0.0)
        self.assertLess(float(v2[2, 0].item()), 5.0)
        self.assertGreater(float(v2[2, 1].item()), 6.0)

        # 3. LR Schedulers parity vs torch.optim.lr_scheduler
        def make_sgd_pair(lr: float = 0.1):
            pt = torch.tensor([1.0], requires_grad=True)
            pf = fire.tensor([1.0], requires_grad=True)
            return toptim.SGD([pt], lr=lr), fire.optim.SGD([pf], lr=lr)

        sched_cases = [
            (
                "ConstantLR",
                lambda o: tlrs.ConstantLR(o, factor=0.5, total_iters=3),
                lambda o: fire.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=3),
                6,
            ),
            (
                "MultiplicativeLR",
                lambda o: tlrs.MultiplicativeLR(o, lr_lambda=lambda e: 0.9),
                lambda o: fire.optim.lr_scheduler.MultiplicativeLR(o, lr_lambda=lambda e: 0.9),
                6,
            ),
            (
                "CosineAnnealingWarmRestarts",
                lambda o: tlrs.CosineAnnealingWarmRestarts(o, T_0=3, T_mult=2, eta_min=0.01),
                lambda o: fire.optim.lr_scheduler.CosineAnnealingWarmRestarts(o, T_0=3, T_mult=2, eta_min=0.01),
                9,
            ),
            (
                "CyclicLR_triangular",
                lambda o: tlrs.CyclicLR(o, base_lr=0.01, max_lr=0.1, step_size_up=2, step_size_down=2, mode="triangular", cycle_momentum=False),
                lambda o: fire.optim.lr_scheduler.CyclicLR(o, base_lr=0.01, max_lr=0.1, step_size_up=2, step_size_down=2, mode="triangular"),
                8,
            ),
            (
                "CyclicLR_triangular2",
                lambda o: tlrs.CyclicLR(o, base_lr=0.01, max_lr=0.1, step_size_up=2, step_size_down=2, mode="triangular2", cycle_momentum=False),
                lambda o: fire.optim.lr_scheduler.CyclicLR(o, base_lr=0.01, max_lr=0.1, step_size_up=2, step_size_down=2, mode="triangular2"),
                8,
            ),
            (
                "CyclicLR_exp_range",
                lambda o: tlrs.CyclicLR(o, base_lr=0.01, max_lr=0.1, step_size_up=2, step_size_down=2, mode="exp_range", gamma=0.9, cycle_momentum=False),
                lambda o: fire.optim.lr_scheduler.CyclicLR(o, base_lr=0.01, max_lr=0.1, step_size_up=2, step_size_down=2, mode="exp_range", gamma=0.9),
                8,
            ),
            (
                "ChainedScheduler",
                lambda o: tlrs.ChainedScheduler([tlrs.ConstantLR(o, factor=0.5, total_iters=2), tlrs.ExponentialLR(o, gamma=0.8)]),
                lambda o: fire.optim.lr_scheduler.ChainedScheduler([fire.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=2), fire.optim.lr_scheduler.ExponentialLR(o, gamma=0.8)]),
                6,
            ),
            (
                "SequentialLR",
                lambda o: tlrs.SequentialLR(o, [tlrs.ConstantLR(o, factor=0.5, total_iters=2), tlrs.ExponentialLR(o, gamma=0.8)], milestones=[2]),
                lambda o: fire.optim.lr_scheduler.SequentialLR(o, [fire.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=2), fire.optim.lr_scheduler.ExponentialLR(o, gamma=0.8)], milestones=[2]),
                6,
            ),
        ]
        for label, mk_st, mk_sf, n_steps in sched_cases:
            with self.subTest(scheduler=label):
                ot, of = make_sgd_pair(0.1)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    st, sf = mk_st(ot), mk_sf(of)
                    for _ in range(n_steps):
                        self.assertAlmostEqual(sf.get_last_lr()[0], st.get_last_lr()[0], places=6)
                        ot.step()
                        of.step()
                        st.step()
                        sf.step()
                    self.assertAlmostEqual(sf.get_last_lr()[0], st.get_last_lr()[0], places=6)

        # Scheduler state_dict / load_state_dict resume verification
        _, of1 = make_sgd_pair(0.1)
        _, of2 = make_sgd_pair(0.1)
        s1 = fire.optim.lr_scheduler.CosineAnnealingWarmRestarts(of1, T_0=3, T_mult=2, eta_min=0.01)
        s2 = fire.optim.lr_scheduler.CosineAnnealingWarmRestarts(of2, T_0=3, T_mult=2, eta_min=0.01)
        for _ in range(4):
            s1.step()
        s2.load_state_dict(s1.state_dict())
        for _ in range(4):
            s1.step()
            s2.step()
            self.assertAlmostEqual(s2.get_last_lr()[0], s1.get_last_lr()[0], places=10)

    # ------------------------------------------------------------------
    # 8. Group 26B: Distributions, Transforms, Constraints & Sparse Extensions
    # ------------------------------------------------------------------

    def test_group26b_distributions_transforms_constraints_and_sparse_parity(self) -> None:
        D_f = fire.distributions
        T_f = D_f.transforms
        C_f = D_f.constraints

        # 1. Transforms parity: forward, inverse, log_abs_det_jacobian
        x_u = torch.tensor([-1.2, -0.3, 0.4, 1.5], dtype=torch.float32)
        x_pos = torch.tensor([0.5, 1.2, 2.5, 4.0], dtype=torch.float32)
        id_f = T_f.IdentityTransform() if hasattr(T_f, "IdentityTransform") else T_f.identity_transform
        self._close(id_f(fire.from_torch(x_u)), TT.identity_transform(x_u), tol=0.0)
        self._close(id_f.inv(fire.from_torch(x_u)), x_u, tol=0.0)
        self._close(id_f.log_abs_det_jacobian(fire.from_torch(x_u), fire.from_torch(x_u)), torch.zeros_like(x_u), tol=0.0)

        tf_pairs = [
            ("Affine", T_f.AffineTransform(fire.tensor(1.5), fire.tensor(2.0)), TT.AffineTransform(1.5, 2.0), x_u, True),
            ("Exp", T_f.ExpTransform(), TT.ExpTransform(), x_u, True),
            ("Power", T_f.PowerTransform(fire.tensor(2.0)), TT.PowerTransform(2.0), x_pos, True),
            ("Sigmoid", T_f.SigmoidTransform(), TT.SigmoidTransform(), x_u, True),
            ("Tanh", T_f.TanhTransform(), TT.TanhTransform(), x_u, True),
            ("Softplus", T_f.SoftplusTransform(), TT.SoftplusTransform(), x_u, True),
            ("Abs", T_f.AbsTransform(), TT.AbsTransform(), x_u, False),
            ("Reshape", T_f.ReshapeTransform((2, 2), (4,)), TT.ReshapeTransform((2, 2), (4,)), x_u.reshape(2, 2), True),
            ("StickBreaking", T_f.StickBreakingTransform(), TT.StickBreakingTransform(), torch.tensor([[0.2, -0.5], [1.0, 0.3]]), True),
            (
                "Compose",
                T_f.ComposeTransform([T_f.ExpTransform(), T_f.AffineTransform(fire.tensor(1.0), fire.tensor(2.0))]),
                TT.ComposeTransform([TT.ExpTransform(), TT.AffineTransform(1.0, 2.0)]),
                x_u,
                True,
            ),
        ]
        for label, tf_f, tf_t, inp, is_bij in tf_pairs:
            with self.subTest(transform=label):
                xf = fire.from_torch(inp)
                yf, yt = tf_f(xf), tf_t(inp)
                self._close(yf, yt, tol=1e-4)
                if is_bij:
                    self._close(tf_f.inv(yf), tf_t.inv(yt), tol=1e-4)
                    self._close(tf_f.log_abs_det_jacobian(xf, yf), tf_t.log_abs_det_jacobian(inp, yt), tol=1e-4)

        l_in = torch.tensor([[0.2, 0.0, 0.0], [0.5, -0.3, 0.0], [-0.4, 0.7, 0.1]], dtype=torch.float32)
        lc_f, lc_t = T_f.LowerCholeskyTransform(), TT.LowerCholeskyTransform()
        lc_yf, lc_yt = lc_f(fire.from_torch(l_in)), lc_t(l_in)
        self._close(lc_yf, lc_yt, tol=1e-4)
        self._close(lc_f.inv(lc_yf), lc_t.inv(lc_yt), tol=1e-4)
        # PyTorch's LowerCholeskyTransform.log_abs_det_jacobian raises NotImplementedError; verify analytical sum(diag(x))
        self._close(
            lc_f.log_abs_det_jacobian(fire.from_torch(l_in), lc_yf),
            l_in.diagonal(0, -2, -1).sum(-1),
            tol=1e-4,
        )

        # 2. Constraints + biject_to / transform_to + TransformedDistribution
        c_vals = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.5, float("nan")], dtype=torch.float32)
        c_vals_f = fire.from_torch(c_vals)
        for cname, cf, ct in [
            ("real", C_f.real, TC.real),
            ("positive", C_f.positive, TC.positive),
            ("greater_than", C_f.greater_than(0.5), TC.greater_than(0.5)),
            ("greater_than_eq", C_f.greater_than_eq(0.5), TC.greater_than_eq(0.5)),
            ("less_than", C_f.less_than(1.0), TC.less_than(1.0)),
            ("unit_interval", C_f.unit_interval, TC.unit_interval),
            ("interval", C_f.interval(-1.0, 0.5), TC.interval(-1.0, 0.5)),
            ("integer_interval", C_f.integer_interval(0, 2), TC.integer_interval(0, 2)),
            ("nonnegative_integer", C_f.nonnegative_integer, TC.nonnegative_integer),
            ("boolean", C_f.boolean, TC.boolean),
        ]:
            with self.subTest(constraint=cname):
                self._close(cf.check(c_vals_f), ct.check(c_vals), tol=0.0)

        simp_v = torch.tensor([[0.2, 0.3, 0.5], [0.5, -0.1, 0.6]], dtype=torch.float32)
        self._close(C_f.simplex.check(fire.from_torch(simp_v)), TC.simplex.check(simp_v), tol=0.0)
        spd_m = torch.tensor([[2.0, 0.5], [0.5, 2.0]], dtype=torch.float32)
        chol_m = torch.linalg.cholesky(spd_m)
        self._close(C_f.lower_cholesky.check(fire.from_torch(chol_m)), TC.lower_cholesky.check(chol_m), tol=0.0)
        self._close(C_f.positive_definite.check(fire.from_torch(spd_m)), TC.positive_definite.check(spd_m), tol=0.0)

        for cname, cf in [
            ("real", C_f.real),
            ("positive", C_f.positive),
            ("greater_than", C_f.greater_than(1.0)),
            ("unit_interval", C_f.unit_interval),
            ("interval", C_f.interval(-2.0, 3.0)),
        ]:
            bij = D_f.biject_to(cf)
            tr = D_f.transform_to(cf)
            y_b = bij(fire.from_torch(x_u))
            y_t = tr(fire.from_torch(x_u))
            self.assertTrue(all(cf.check(y_b).tolist()))
            self.assertTrue(all(cf.check(y_t).tolist()))
            self._close(bij.inv(y_b), x_u, tol=1e-4, check_dtype=False)

        td_f = D_f.TransformedDistribution(
            D_f.Normal(fire.tensor([0.2, -0.3]), fire.tensor([0.8, 1.1])),
            [T_f.ExpTransform(), T_f.AffineTransform(fire.tensor(1.0), fire.tensor(2.0))],
        )
        td_t = TD.TransformedDistribution(
            TD.Normal(torch.tensor([0.2, -0.3]), torch.tensor([0.8, 1.1])),
            [TT.ExpTransform(), TT.AffineTransform(1.0, 2.0)],
        )
        td_v = torch.tensor([3.0, 4.0], dtype=torch.float32)
        self._close(td_f.log_prob(fire.from_torch(td_v)), td_t.log_prob(td_v), tol=1e-4)
        self.assertEqual(td_f.rsample((3,)).shape, (3, 2))

        # 3. All 22 extended distributions live PyTorch parity
        wish_l = torch.tensor([[1.2, 0.0], [0.3, 0.9]], dtype=torch.float32)
        wish_v = torch.tensor([[2.0, 0.4], [0.4, 1.5]], dtype=torch.float32)
        lkj_v = torch.linalg.cholesky(
            torch.tensor([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]], dtype=torch.float32)
        )
        dist_cases = [
            ("LogNormal", D_f.LogNormal(fire.tensor([0.2, -0.3]), fire.tensor([0.5, 0.8])), TD.LogNormal(torch.tensor([0.2, -0.3]), torch.tensor([0.5, 0.8])), torch.tensor([1.5, 0.8]), True, True, True),
            ("LogisticNormal", D_f.LogisticNormal(fire.tensor([0.1, -0.2]), fire.tensor([0.5, 0.7])), TD.LogisticNormal(torch.tensor([0.1, -0.2]), torch.tensor([0.5, 0.7])), torch.tensor([0.2, 0.3, 0.5]), False, False, False),
            ("StudentT", D_f.StudentT(fire.tensor([4.0, 6.0]), fire.tensor([0.5, -0.2]), fire.tensor([1.2, 0.9])), TD.StudentT(torch.tensor([4.0, 6.0]), torch.tensor([0.5, -0.2]), torch.tensor([1.2, 0.9])), torch.tensor([1.0, 0.2]), True, True, True),
            ("Chi2", D_f.Chi2(fire.tensor([3.0, 5.0])), TD.Chi2(torch.tensor([3.0, 5.0])), torch.tensor([2.0, 4.0]), True, True, True),
            ("Cauchy", D_f.Cauchy(fire.tensor([0.5, -0.5]), fire.tensor([1.5, 0.8])), TD.Cauchy(torch.tensor([0.5, -0.5]), torch.tensor([1.5, 0.8])), torch.tensor([1.0, 0.0]), False, False, True),
            ("HalfNormal", D_f.HalfNormal(fire.tensor([1.5, 0.8])), TD.HalfNormal(torch.tensor([1.5, 0.8])), torch.tensor([1.0, 0.5]), True, True, True),
            ("HalfCauchy", D_f.HalfCauchy(fire.tensor([1.5, 0.8])), TD.HalfCauchy(torch.tensor([1.5, 0.8])), torch.tensor([1.0, 0.5]), False, False, True),
            ("Pareto", D_f.Pareto(fire.tensor([1.5, 2.0]), fire.tensor([3.0, 4.0])), TD.Pareto(torch.tensor([1.5, 2.0]), torch.tensor([3.0, 4.0])), torch.tensor([2.5, 3.0]), True, True, True),
            ("Weibull", D_f.Weibull(fire.tensor([1.5, 2.0]), fire.tensor([2.0, 3.0])), TD.Weibull(torch.tensor([1.5, 2.0]), torch.tensor([2.0, 3.0])), torch.tensor([1.2, 1.8]), True, True, True),
            ("VonMises", D_f.VonMises(fire.tensor([0.5, -0.4]), fire.tensor([2.0, 3.5])), TD.VonMises(torch.tensor([0.5, -0.4]), torch.tensor([2.0, 3.5])), torch.tensor([0.3, -0.1]), True, True, False),
            ("Poisson", D_f.Poisson(fire.tensor([3.5, 1.5])), TD.Poisson(torch.tensor([3.5, 1.5])), torch.tensor([4.0, 1.0]), True, True, False),
            ("Geometric", D_f.Geometric(probs=fire.tensor([0.3, 0.6])), TD.Geometric(probs=torch.tensor([0.3, 0.6])), torch.tensor([2.0, 1.0]), True, True, True),
            ("Binomial", D_f.Binomial(total_count=5, probs=fire.tensor([0.4, 0.7])), TD.Binomial(total_count=5, probs=torch.tensor([0.4, 0.7])), torch.tensor([2.0, 3.0]), True, True, False),
            ("NegativeBinomial", D_f.NegativeBinomial(total_count=4, probs=fire.tensor([0.4, 0.6])), TD.NegativeBinomial(total_count=4, probs=torch.tensor([0.4, 0.6])), torch.tensor([3.0, 2.0]), True, True, False),
            ("Multinomial", D_f.Multinomial(total_count=5, probs=fire.tensor([0.2, 0.3, 0.5])), TD.Multinomial(total_count=5, probs=torch.tensor([0.2, 0.3, 0.5])), torch.tensor([1.0, 2.0, 2.0]), True, True, False),
            ("Wishart", D_f.Wishart(fire.tensor(5.0), scale_tril=fire.from_torch(wish_l)), TD.Wishart(torch.tensor(5.0), scale_tril=wish_l), wish_v, True, True, True),
            ("LKJCholesky", D_f.LKJCholesky(3, fire.tensor(2.0)), TD.LKJCholesky(3, torch.tensor(2.0)), lkj_v, False, False, False),
            ("Independent", D_f.Independent(D_f.Normal(fire.zeros([2, 3]), fire.ones([2, 3])), 1), TD.Independent(TD.Normal(torch.zeros(2, 3), torch.ones(2, 3)), 1), det_sin([2, 3], 120.0), True, True, True),
            (
                "MixtureSameFamily",
                D_f.MixtureSameFamily(D_f.Categorical(probs=fire.tensor([0.3, 0.7])), D_f.Normal(fire.tensor([-1.0, 2.0]), fire.tensor([0.5, 1.2]))),
                TD.MixtureSameFamily(TD.Categorical(probs=torch.tensor([0.3, 0.7])), TD.Normal(torch.tensor([-1.0, 2.0]), torch.tensor([0.5, 1.2]))),
                torch.tensor([0.5]),
                True, True, False,
            ),
            ("OneHotCategorical", D_f.OneHotCategorical(probs=fire.tensor([0.2, 0.3, 0.5])), TD.OneHotCategorical(probs=torch.tensor([0.2, 0.3, 0.5])), torch.tensor([0.0, 1.0, 0.0]), True, True, True),
            ("RelaxedBernoulli", D_f.RelaxedBernoulli(fire.tensor(0.5), probs=fire.tensor([0.4, 0.7])), TD.RelaxedBernoulli(torch.tensor(0.5), probs=torch.tensor([0.4, 0.7])), torch.tensor([0.3, 0.6]), False, False, False),
            ("RelaxedOneHotCategorical", D_f.RelaxedOneHotCategorical(fire.tensor(0.5), probs=fire.tensor([0.2, 0.3, 0.5])), TD.RelaxedOneHotCategorical(torch.tensor(0.5), probs=torch.tensor([0.2, 0.3, 0.5])), torch.tensor([0.2, 0.3, 0.5]), False, False, False),
        ]
        for label, df, dt, val_t, chk_mean, chk_var, chk_ent in dist_cases:
            with self.subTest(distribution=label):
                self._close(df.log_prob(fire.from_torch(val_t)), dt.log_prob(val_t), tol=1e-3)
                if chk_mean:
                    self._close(df.mean, dt.mean, tol=1e-3)
                if chk_var:
                    self._close(df.variance, dt.variance, tol=1e-3)
                if chk_ent:
                    self._close(df.entropy(), dt.entropy(), tol=1e-3)
                samp = df.sample((2,))
                self.assertEqual(samp.shape[0], 2)

        # 4. fire.sparse: SparseCscTensor, sparse_csc_tensor, spdiags, spsolve (+ grad), mm, addmm, sum, softmax, log_softmax
        ccol_t = torch.tensor([0, 2, 3, 5], dtype=torch.int64)
        row_t = torch.tensor([0, 2, 1, 0, 2], dtype=torch.int64)
        csc_vals_t = torch.tensor([4.0, 1.0, 3.0, -0.5, 5.0], dtype=torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            csc_t = torch.sparse_csc_tensor(ccol_t, row_t, csc_vals_t, size=(3, 3))
        csc_f = fire.sparse.sparse_csc_tensor(
            fire.from_torch(ccol_t), fire.from_torch(row_t), fire.from_torch(csc_vals_t), (3, 3)
        )
        self.assertIsInstance(csc_f, fire.sparse.SparseCscTensor)
        self.assertEqual(csc_f.nnz, 5)
        self.assertEqual(csc_f.shape, (3, 3))
        self._close(csc_f.to_dense(), csc_t.to_dense(), tol=1e-6)
        self._close(csc_f.to_coo().to_dense(), csc_t.to_dense(), tol=1e-6)
        self._close(csc_f.to_csr().to_dense(), csc_t.to_dense(), tol=1e-6)

        # spdiags
        diags_t = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)
        offs_t = torch.tensor([0, 1], dtype=torch.int64)
        self._close(
            fire.sparse.spdiags(fire.from_torch(diags_t), fire.from_torch(offs_t), (4, 4)).to_dense(),
            torch.sparse.spdiags(diags_t, offs_t, (4, 4)).to_dense(),
            tol=1e-6,
        )

        # spsolve (CSR & CSC, 1D & 2D RHS + implicit-differentiation autograd parity vs dense solve)
        a_dense_t = csc_t.to_dense().clone()
        b_2d_t = det_sin([3, 2], 125.0, 1.0)
        b_1d_t = det_sin([3], 126.0, 1.0)
        # 2D solve with grad on values and b
        v_req_t = csc_vals_t.clone().requires_grad_(True)
        b_req_t = b_2d_t.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a_req_dense = torch.sparse_csc_tensor(ccol_t, row_t, v_req_t, size=(3, 3)).to_dense()
        x_ref_t = torch.linalg.solve(a_req_dense, b_req_t)
        w_loss_t(x_ref_t).backward()

        v_req_f = fire.from_torch(csc_vals_t, requires_grad=True)
        b_req_f = fire.from_torch(b_2d_t, requires_grad=True)
        csc_req_f = fire.sparse.sparse_csc_tensor(fire.from_torch(ccol_t), fire.from_torch(row_t), v_req_f, (3, 3))
        x_sol_f = fire.sparse.spsolve(csc_req_f, b_req_f)
        w_loss_f(x_sol_f).backward()
        self._close(x_sol_f, x_ref_t, tol=1e-4)
        self._close(b_req_f.grad, b_req_t.grad, tol=1e-4)
        self._close(v_req_f.grad, v_req_t.grad, tol=1e-4)

        # CSR 1D spsolve
        self._close(
            fire.sparse.spsolve(csc_f.to_csr(), fire.from_torch(b_1d_t)),
            torch.linalg.solve(a_dense_t, b_1d_t),
            tol=1e-4,
        )

        # sparse.mm, sparse.addmm, sparse.sum, sparse.softmax, sparse.log_softmax
        coo_idx = torch.tensor([[0, 0, 1, 2, 2], [0, 2, 1, 0, 2]], dtype=torch.int64)
        coo_val = torch.tensor([1.0, 2.0, 3.0, 0.5, -1.5], dtype=torch.float32)
        coo_t = torch.sparse_coo_tensor(coo_idx, coo_val, (3, 3)).coalesce()
        coo_f = fire.sparse.sparse_coo_tensor(fire.from_torch(coo_idx), fire.from_torch(coo_val), (3, 3)).coalesce()

        self._close(fire.sparse.mm(coo_f, fire.from_torch(b_2d_t)), torch.sparse.mm(coo_t, b_2d_t), tol=1e-4)
        bias_sp = det_sin([3, 2], 127.0, 0.5)
        self._close(
            fire.sparse.addmm(fire.from_torch(bias_sp), coo_f, fire.from_torch(b_2d_t), beta=0.5, alpha=1.5),
            torch.sparse.addmm(bias_sp, coo_t, b_2d_t, beta=0.5, alpha=1.5),
            tol=1e-4,
        )
        self._close(fire.sparse.sum(coo_f), torch.sparse.sum(coo_t), tol=1e-5)
        self._close(fire.sparse.sum(coo_f, dim=0), torch.sparse.sum(coo_t, dim=0).to_dense(), tol=1e-5)
        self._close(fire.sparse.sum(coo_f, dim=1), torch.sparse.sum(coo_t, dim=1).to_dense(), tol=1e-5)
        self._close(fire.sparse.softmax(coo_f, dim=1).to_dense(), torch.sparse.softmax(coo_t, dim=1).to_dense(), tol=1e-4)
        self._close(fire.sparse.log_softmax(coo_f, dim=1).values(), torch.sparse.log_softmax(coo_t, dim=1).values(), tol=1e-4)

    # ------------------------------------------------------------------
    # 9. Live OpenCL iGPU Zero-Fallback Wave 11 Python Surface Parity
    # ------------------------------------------------------------------

    def test_igpu_zero_fallback_wave11_python_surface(self) -> None:
        if not fire.igpu_is_available():
            self.skipTest("OpenCL iGPU not available")

        x_pred_t = torch.tensor([-float("inf"), -0.0, 0.0, 1.5, float("inf"), float("nan")], dtype=torch.float32)
        b1_t = torch.tensor([True, False, True, False], dtype=torch.bool)
        b2_t = torch.tensor([True, True, False, False], dtype=torch.bool)
        a_close_t = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        b_close_t = torch.tensor([1.0 + 1e-6, 2.5, 3.0, 4.0 + 1e-6], dtype=torch.float32)
        mat_t = torch.tensor([[3.0, 1.0, 2.0, 1.0, 5.0], [4.0, 2.0, 6.0, 2.0, 1.0]], dtype=torch.float32)
        nan_t = torch.tensor([[3.0, float("nan"), 1.0, 5.0], [2.0, 4.0, float("nan"), 6.0]], dtype=torch.float32)
        sr_in_t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        sr_src_t = torch.tensor([[0.5, 1.5, 2.5, 3.5], [1.0, 2.0, 0.5, 4.0]], dtype=torch.float32)
        sr_idx_t = torch.tensor([[0, 2, 0, 1], [1, 1, 2, 0]], dtype=torch.int64)
        seg_x_t = torch.tensor([1.0, 3.0, 2.0, 5.0, 4.0, 6.0], dtype=torch.float32)
        seg_l_t = torch.tensor([2, 1, 3], dtype=torch.int64)
        sp_x_t = torch.tensor([0.5, 1.25, 2.5, 4.0], dtype=torch.float32)
        ch_x_t = torch.tensor([-0.6, 0.1, 0.4, 0.85], dtype=torch.float32)
        ch_n_t = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

        def pair(t: torch.Tensor) -> tuple[fire.Tensor, fire.Tensor]:
            return fire.from_torch(t, device="cpu"), fire.from_torch(t, device="igpu")

        xp_c, xp_g = pair(x_pred_t)
        b1_c, b1_g = pair(b1_t)
        b2_c, b2_g = pair(b2_t)
        ac_c, ac_g = pair(a_close_t)
        bc_c, bc_g = pair(b_close_t)
        m_c, m_g = pair(mat_t)
        n_c, n_g = pair(nan_t)
        sri_c, sri_g = pair(sr_in_t)
        srs_c, srs_g = pair(sr_src_t)
        srx_c, srx_g = pair(sr_idx_t)
        sgx_c, sgx_g = pair(seg_x_t)
        sgl_c, sgl_g = pair(seg_l_t)
        spx_c, spx_g = pair(sp_x_t)
        chx_c, chx_g = pair(ch_x_t)
        chn_c, chn_g = pair(ch_n_t)

        igpu_cases = [
            ("isfinite", lambda: fire.isfinite(xp_c), lambda: fire.isfinite(xp_g), 0.0),
            ("isposinf", lambda: fire.isposinf(xp_c), lambda: fire.isposinf(xp_g), 0.0),
            ("isneginf", lambda: fire.isneginf(xp_c), lambda: fire.isneginf(xp_g), 0.0),
            ("signbit", lambda: fire.signbit(xp_c), lambda: fire.signbit(xp_g), 0.0),
            ("logical_xor", lambda: fire.logical_xor(b1_c, b2_c), lambda: fire.logical_xor(b1_g, b2_g), 0.0),
            ("isclose", lambda: fire.isclose(ac_c, bc_c), lambda: fire.isclose(ac_g, bc_g), 0.0),
            ("median_dim", lambda: fire.median(m_c, dim=1).values, lambda: fire.median(m_g, dim=1).values, 1e-5),
            ("nanmedian_dim", lambda: fire.nanmedian(n_c, dim=1).values, lambda: fire.nanmedian(n_g, dim=1).values, 1e-5),
            ("kthvalue", lambda: fire.kthvalue(m_c, 2, dim=1).values, lambda: fire.kthvalue(m_g, 2, dim=1).values, 1e-5),
            ("mode", lambda: fire.mode(m_c, dim=1).values, lambda: fire.mode(m_g, dim=1).values, 1e-5),
            ("quantile", lambda: fire.quantile(m_c, 0.35, dim=1), lambda: fire.quantile(m_g, 0.35, dim=1), 1e-4),
            ("nanquantile", lambda: fire.nanquantile(n_c, 0.5, dim=1), lambda: fire.nanquantile(n_g, 0.5, dim=1), 1e-4),
            ("nansum", lambda: fire.nansum(n_c, dim=1), lambda: fire.nansum(n_g, dim=1), 1e-4),
            ("nanmean", lambda: fire.nanmean(n_c, dim=1), lambda: fire.nanmean(n_g, dim=1), 1e-4),
            ("scatter_reduce_sum", lambda: fire.scatter_reduce(sri_c, 1, srx_c, srs_c, reduce="sum"), lambda: fire.scatter_reduce(sri_g, 1, srx_g, srs_g, reduce="sum"), 1e-4),
            ("scatter_reduce_amax", lambda: fire.scatter_reduce(sri_c, 1, srx_c, srs_c, reduce="amax"), lambda: fire.scatter_reduce(sri_g, 1, srx_g, srs_g, reduce="amax"), 1e-4),
            ("segment_reduce_max", lambda: fire.segment_reduce(sgx_c, "max", lengths=sgl_c), lambda: fire.segment_reduce(sgx_g, "max", lengths=sgl_g), 1e-4),
            ("segment_reduce_sum", lambda: fire.segment_reduce(sgx_c, "sum", lengths=sgl_c), lambda: fire.segment_reduce(sgx_g, "sum", lengths=sgl_g), 1e-4),
            ("special.modified_bessel_i0", lambda: fire.special.modified_bessel_i0(spx_c), lambda: fire.special.modified_bessel_i0(spx_g), 1e-4),
            ("special.modified_bessel_k0", lambda: fire.special.modified_bessel_k0(spx_c), lambda: fire.special.modified_bessel_k0(spx_g), 1e-4),
            ("special.scaled_modified_bessel_k0", lambda: fire.special.scaled_modified_bessel_k0(spx_c), lambda: fire.special.scaled_modified_bessel_k0(spx_g), 1e-4),
            ("special.spherical_bessel_j0", lambda: fire.special.spherical_bessel_j0(spx_c), lambda: fire.special.spherical_bessel_j0(spx_g), 1e-4),
            ("special.airy_ai", lambda: fire.special.airy_ai(spx_c), lambda: fire.special.airy_ai(spx_g), 1e-4),
            ("special.chebyshev_v", lambda: fire.special.chebyshev_polynomial_v(chx_c, chn_c), lambda: fire.special.chebyshev_polynomial_v(chx_g, chn_g), 1e-4),
            ("special.shifted_chebyshev_t", lambda: fire.special.shifted_chebyshev_polynomial_t(chx_c, chn_c), lambda: fire.special.shifted_chebyshev_polynomial_t(chx_g, chn_g), 1e-4),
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

        # Verify iGPU scatter_reduce & segment_reduce backward execute with zero CPU fallback
        sri_rg = fire.from_torch(sr_in_t, device="igpu", requires_grad=True)
        srs_rg = fire.from_torch(sr_src_t, device="igpu", requires_grad=True)
        before_bwd = fire.execution_stats()
        fire.sum(fire.scatter_reduce(sri_rg, 1, srx_g, srs_rg, reduce="amax")).backward()
        sgx_rg = fire.from_torch(seg_x_t, device="igpu", requires_grad=True)
        fire.sum(fire.segment_reduce(sgx_rg, "max", lengths=sgl_g)).backward()
        fire.synchronize("igpu")
        after_bwd = fire.execution_stats()
        self.assertEqual(after_bwd["cpu_fallback_ops"] - before_bwd["cpu_fallback_ops"], 0)
        self.assertGreater(after_bwd["igpu_ops"] - before_bwd["igpu_ops"], 0)

    # ------------------------------------------------------------------
    # 10. Wave 11 Structural, Namespace, Execution Stats & FFI Parity Gate
    # ------------------------------------------------------------------

    def test_wave11_structural_namespaces_stats_and_ffi_parity(self) -> None:
        # 1. Canonical sys.modules registrations across Wave 11 & core namespaces
        self.assertIs(fire.distributions, sys.modules["fire.distributions"])
        self.assertIs(fire.distributions.transforms, sys.modules["fire.distributions.transforms"])
        self.assertIs(fire.distributions.constraints, sys.modules["fire.distributions.constraints"])
        self.assertIs(fire.distributions.constraint_registry, sys.modules["fire.distributions.constraint_registry"])
        self.assertIs(fire.linalg, sys.modules["fire.linalg"])
        self.assertIs(fire.special, sys.modules["fire.special"])
        self.assertIs(fire.fft, sys.modules["fire.fft"])
        self.assertIs(fire.signal, sys.modules["fire.signal"])
        self.assertIs(fire.signal.windows, sys.modules["fire.signal.windows"])
        self.assertIs(fire.masked, sys.modules["fire.masked"])
        self.assertIs(fire.sparse, sys.modules["fire.sparse"])
        self.assertIs(fire.nn, sys.modules["fire.nn"])
        self.assertIs(fire.nn.functional, sys.modules["fire.nn.functional"])
        self.assertIs(fire.optim, sys.modules["fire.optim"])
        self.assertIs(fire.optim.lr_scheduler, sys.modules["fire.optim.lr_scheduler"])

        # 2. execution_stats() exposes cuda_ops & rocm_ops integer counters
        stats = fire.execution_stats()
        for key in ("cpu_ops", "igpu_ops", "cpu_fallback_ops", "cuda_ops", "rocm_ops"):
            self.assertIn(key, stats, f"execution_stats() missing key '{key}'")
            val = stats[key]
            self.assertTrue(isinstance(val, int) and not isinstance(val, bool) and val >= 0)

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

        # 4. Exact 1-to-1 bidirectional parity (>= 737 symbols = 608 prior + 129 Wave 11)
        #    between all fire_* symbols bound in python/fire/_ffi*.py and exported in crates/fire-ffi/src/*.rs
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
        self.assertGreaterEqual(len(bound_symbols), 737)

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

        self.assertGreaterEqual(len(exported_symbols), 737)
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

    def test_11_wave11_audit_remediations_parity(self) -> None:
        # 1. C1: F.max_unpool1d/3d invalid output_size length rejected cleanly (no FFI OOB)
        x3 = fire.tensor([[[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]]], dtype="f32")
        vals3, idx3 = fire.nn.functional.max_pool3d(x3, 2, return_indices=True)
        with self.assertRaises(fire.FireError):
            fire.nn.functional.max_unpool3d(vals3, idx3, 2, output_size=(2, 2))
        with self.assertRaises(fire.FireError):
            fire.nn.functional.max_unpool3d(vals3, idx3, 2, output_size=(2,))

        # 2. M1: nn.CrossEntropyLoss respects weight vs live PyTorch 2.14.1
        logits_l = [[1.0, 2.0, 0.5], [-0.5, 0.2, 1.5]]
        target_l = [0, 2]
        w_l = [1.0, 2.0, 5.0]
        f_ce = fire.nn.CrossEntropyLoss(weight=fire.tensor(w_l, dtype="f32"))(
            fire.tensor(logits_l, dtype="f32"), fire.tensor(target_l, dtype="i64")
        )
        t_ce = torch.nn.CrossEntropyLoss(weight=torch.tensor(w_l))(
            torch.tensor(logits_l), torch.tensor(target_l)
        )
        self.assertAlmostEqual(float(f_ce.item()), float(t_ce.item()), places=5)

        # 3. M2: AvgPool2d ceil_mode & MaxPool2d dilation/ceil_mode vs PyTorch
        t5 = torch.arange(1, 26, dtype=torch.float32).reshape(1, 1, 5, 5)
        f5 = fire.tensor(t5.tolist(), dtype="f32")
        for f_mod, t_mod in [
            (fire.nn.AvgPool2d(2, stride=2, ceil_mode=True), torch.nn.AvgPool2d(2, stride=2, ceil_mode=True)),
            (fire.nn.MaxPool2d(2, stride=2, ceil_mode=True), torch.nn.MaxPool2d(2, stride=2, ceil_mode=True)),
            (fire.nn.MaxPool2d(2, stride=1, dilation=2), torch.nn.MaxPool2d(2, stride=1, dilation=2)),
        ]:
            fo = f_mod(f5)
            to = t_mod(t5)
            self.assertEqual(tuple(fo.shape), tuple(to.shape))
            self._close(fo, to, tol=1e-5)

        # 4. M3: LazyBatchNorm2d(track_running_stats=False) & F.batch_norm(4D, None, None)
        t4 = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]], [[[5.0, 6.0], [7.0, 8.0]]]])
        f4 = fire.tensor(t4.tolist(), dtype="f32")
        lbn = fire.nn.LazyBatchNorm2d(track_running_stats=False)
        fo_tr = lbn(f4)
        to_tr = torch.nn.functional.batch_norm(t4, None, None, torch.ones(1), torch.zeros(1), training=True)
        self._close(fo_tr, to_tr, tol=1e-5)
        lbn.eval()
        fo_ev = lbn(f4)
        self._close(fo_ev, to_tr, tol=1e-5)
        fo_fn = fire.nn.functional.batch_norm(f4, None, None, training=True)
        self._close(fo_fn, to_tr, tol=1e-5)

        # 5. M4: LR schedulers (ChainedScheduler, MultiplicativeLR pure get_lr, SequentialLR+CyclicLR, CyclicLR cycle_momentum)
        p_f = fire.tensor([1.0, 2.0], dtype="f32", requires_grad=True)
        o_f = fire.optim.SGD([p_f], lr=0.1, momentum=0.9)
        s_chain_f = fire.optim.lr_scheduler.ChainedScheduler(
            [
                fire.optim.lr_scheduler.ConstantLR(o_f, factor=0.5, total_iters=2),
                fire.optim.lr_scheduler.CosineAnnealingLR(o_f, T_max=4, eta_min=0.02),
            ]
        )
        p_t = torch.tensor([1.0, 2.0], requires_grad=True)
        o_t = torch.optim.SGD([p_t], lr=0.1, momentum=0.9)
        s_chain_t = torch.optim.lr_scheduler.ChainedScheduler(
            [
                torch.optim.lr_scheduler.ConstantLR(o_t, factor=0.5, total_iters=2),
                torch.optim.lr_scheduler.CosineAnnealingLR(o_t, T_max=4, eta_min=0.02),
            ]
        )
        for _ in range(5):
            self.assertAlmostEqual(s_chain_f.get_last_lr()[0], s_chain_t.get_last_lr()[0], places=6)
            s_chain_f.step()
            s_chain_t.step()

        p_m = fire.tensor([1.0], dtype="f32", requires_grad=True)
        o_m = fire.optim.SGD([p_m], lr=0.1)
        s_mul = fire.optim.lr_scheduler.MultiplicativeLR(o_m, lr_lambda=lambda e: 0.9)
        s_mul.step()
        lr1 = s_mul.get_lr()[0]
        lr2 = s_mul.get_lr()[0]
        self.assertAlmostEqual(lr1, 0.09, places=7)
        self.assertAlmostEqual(lr2, 0.09, places=7)
        s_mul.step()
        self.assertAlmostEqual(s_mul.get_last_lr()[0], 0.081, places=7)

        p_sq = fire.tensor([1.0], dtype="f32", requires_grad=True)
        o_sq = fire.optim.SGD([p_sq], lr=0.1, momentum=0.9)
        s_seq = fire.optim.lr_scheduler.SequentialLR(
            o_sq,
            [
                fire.optim.lr_scheduler.ConstantLR(o_sq, factor=0.5, total_iters=2),
                fire.optim.lr_scheduler.CyclicLR(
                    o_sq, base_lr=0.02, max_lr=0.1, step_size_up=2, cycle_momentum=True
                ),
            ],
            milestones=[2],
        )
        seq_lrs = []
        for _ in range(5):
            seq_lrs.append(round(s_seq.get_last_lr()[0], 6))
            s_seq.step()
        self.assertEqual(seq_lrs, [0.05, 0.05, 0.02, 0.06, 0.1])

        p_cy = fire.tensor([1.0], dtype="f32", requires_grad=True)
        o_cy = fire.optim.SGD([p_cy], lr=0.1, momentum=0.9)
        s_cy = fire.optim.lr_scheduler.CyclicLR(
            o_cy, base_lr=0.02, max_lr=0.1, step_size_up=2,
            cycle_momentum=True, base_momentum=0.8, max_momentum=0.9,
        )
        s_cy.step()
        self.assertAlmostEqual(float(o_cy.param_groups[0]["momentum"]), 0.85, places=6)
        self.assertIn("scale_mode", s_cy.state_dict())

        # 6. M6: MixtureSameFamily Python fallback with event_dim >= 1
        mix_f = fire.distributions.Categorical(logits=fire.tensor([0.2, 0.8], dtype="f32"))
        comp_f = fire.distributions.Independent(
            fire.distributions.Normal(
                fire.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype="f32"),
                fire.tensor([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]], dtype="f32"),
            ),
            1,
        )
        msf_f = fire.distributions.MixtureSameFamily(mix_f, comp_f)
        mix_t = torch.distributions.Categorical(logits=torch.tensor([0.2, 0.8]))
        comp_t = torch.distributions.Independent(
            torch.distributions.Normal(
                torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
                torch.tensor([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]),
            ),
            1,
        )
        msf_t = torch.distributions.MixtureSameFamily(mix_t, comp_t)
        val_l = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(
            float(msf_f.log_prob(fire.tensor(val_l, dtype="f32")).item()),
            float(msf_t.log_prob(torch.tensor(val_l)).item()),
            places=4,
        )
        self.assertEqual(tuple(msf_f.sample((4,)).shape), (4, 3))

        # 7. M7: TransformedDistribution Python fallback event_dim & no_grad sample()
        td_f = fire.distributions.TransformedDistribution(
            fire.distributions.StudentT(
                fire.tensor([4.0, 5.0], dtype="f32"),
                fire.tensor([0.1, -0.2], dtype="f32"),
                fire.tensor([0.5, 0.8], dtype="f32"),
            ),
            [fire.distributions.StickBreakingTransform()],
        )
        td_t = torch.distributions.TransformedDistribution(
            torch.distributions.StudentT(
                torch.tensor([4.0, 5.0]), torch.tensor([0.1, -0.2]), torch.tensor([0.5, 0.8])
            ),
            [torch.distributions.StickBreakingTransform()],
        )
        lp_f = td_f.log_prob(fire.tensor([0.2, 0.3, 0.5], dtype="f32"))
        lp_t = td_t.log_prob(torch.tensor([0.2, 0.3, 0.5]))
        self.assertEqual(tuple(lp_f.shape), tuple(lp_t.shape))
        self.assertAlmostEqual(float(lp_f.item()), float(lp_t.item()), places=4)
        loc_rg = fire.tensor([0.1, -0.2], dtype="f32", requires_grad=True)
        td_rg = fire.distributions.TransformedDistribution(
            fire.distributions.StudentT(fire.tensor([4.0, 5.0], dtype="f32"), 0.0, 1.0),
            [fire.distributions.AffineTransform(loc_rg, 1.0)],
        )
        self.assertFalse(td_rg.sample((2,)).requires_grad)

        # 8. M9: sparse to_csc preserves explicit zeros, softmax dtype, negative size rejection
        coo_z = fire.sparse_coo_tensor(
            fire.tensor([[0, 1], [0, 1]], dtype="i64"),
            fire.tensor([1.0, 0.0], dtype="f32"),
            size=(2, 2),
        )
        csc_z = coo_z.to_csc()
        self.assertEqual(csc_z.nnz, 2)
        sm64 = fire.sparse.softmax(coo_z, dim=1, dtype="f64")
        self.assertEqual(sm64.dtype, "f64")
        with self.assertRaises(fire.FireError):
            fire.sparse_csc_tensor(
                fire.tensor([0], dtype="i64"),
                fire.tensor([], dtype="i64"),
                fire.tensor([], dtype="f32"),
                size=(-1, 0),
            )

        # 9. M11: Uninitialized LazyLinear load_state_dict & optimizer maximize/state_dict
        src_lin = fire.nn.Linear(4, 3)
        lazy_lin = fire.nn.LazyLinear(3)
        lazy_lin.load_state_dict(src_lin.state_dict())
        x_in = fire.tensor([[1.0, -2.0, 0.5, 0.25]], dtype="f32")
        self._close(lazy_lin(x_in), src_lin(x_in).to_torch(), tol=1e-6)

        p_max = fire.tensor([1.0, -1.0], dtype="f32", requires_grad=True)
        opt_max = fire.optim.Adamax([p_max], lr=0.1, maximize=True)
        (p_max * fire.tensor([2.0, -3.0], dtype="f32")).sum().backward()
        opt_max.step()
        self.assertGreater(p_max.tolist()[0], 1.0)
        self.assertLess(p_max.tolist()[1], -1.0)
        sd_opt = opt_max.state_dict()
        self.assertIn("param_groups", sd_opt)
        opt_max.load_state_dict(sd_opt)

        # 10. Minors: GELU tanh, Cauchy.variance=+inf, transform_to(positive_definite), inv_ex LinAlgError
        xg = fire.tensor([-1.5, 0.0, 1.5], dtype="f32")
        self._close(
            fire.nn.GELU(approximate="tanh")(xg),
            torch.nn.GELU(approximate="tanh")(torch.tensor([-1.5, 0.0, 1.5])),
            tol=1e-5,
        )
        self.assertTrue(math.isinf(float(fire.distributions.Cauchy(0.0, 1.0).variance.item())))
        pd_tr = fire.distributions.transform_to(fire.distributions.constraints.positive_definite)
        self.assertEqual(tuple(pd_tr(fire.tensor([[0.2, 0.0], [0.5, 0.3]], dtype="f32")).shape), (2, 2))
        with self.assertRaises(fire.linalg.LinAlgError):
            fire.linalg.inv_ex(fire.tensor([[1.0, 2.0], [2.0, 4.0]], dtype="f32"), check_errors=True)

        # 11. A11-C2 Major #1: CyclicLR(cycle_momentum=True) native Rust momentum/beta1 sync on SGD & AdamW
        init_vals = [1.5, -0.75, 0.25, -1.25]
        grad_seq = [
            [0.8, -0.4, 0.3, -0.6],
            [-0.5, 1.1, -0.7, 0.4],
            [0.9, 0.2, -0.8, 0.7],
            [-0.3, -0.9, 0.6, -0.2],
        ]
        for opt_name, mk_f, mk_t in [
            (
                "SGD",
                lambda p: fire.optim.SGD([p], lr=0.1, momentum=0.9),
                lambda p: torch.optim.SGD([p], lr=0.1, momentum=0.9),
            ),
            (
                "AdamW",
                lambda p: fire.optim.AdamW([p], lr=0.1, betas=(0.9, 0.999), weight_decay=0.01),
                lambda p: torch.optim.AdamW([p], lr=0.1, betas=(0.9, 0.999), weight_decay=0.01),
            ),
        ]:
            with self.subTest(cyclic_momentum_opt=opt_name):
                pf = fire.tensor(init_vals, dtype="f32", requires_grad=True)
                pt = torch.tensor(init_vals, dtype=torch.float32, requires_grad=True)
                of, ot = mk_f(pf), mk_t(pt)
                sf = fire.optim.lr_scheduler.CyclicLR(
                    of, base_lr=0.02, max_lr=0.1, step_size_up=2,
                    cycle_momentum=True, base_momentum=0.6, max_momentum=0.95,
                )
                st = torch.optim.lr_scheduler.CyclicLR(
                    ot, base_lr=0.02, max_lr=0.1, step_size_up=2,
                    cycle_momentum=True, base_momentum=0.6, max_momentum=0.95,
                )
                for g_vals in grad_seq:
                    of.zero_grad()
                    ot.zero_grad()
                    (pf * fire.tensor(g_vals, dtype="f32")).sum().backward()
                    (pt * torch.tensor(g_vals, dtype=torch.float32)).sum().backward()
                    of.step()
                    ot.step()
                    sf.step()
                    st.step()
                self._close(pf, pt, tol=1e-5)

        # 12. A11-C2 Major #2: MultiStepLR & PolynomialLR chainability + SequentialLR([CyclicLR, StepLR])
        chain_cases = [
            (
                "Const+MultiStep",
                lambda o: fire.optim.lr_scheduler.ChainedScheduler([
                    fire.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=2),
                    fire.optim.lr_scheduler.MultiStepLR(o, milestones=[1, 3], gamma=0.5),
                ]),
                lambda o: torch.optim.lr_scheduler.ChainedScheduler([
                    torch.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=2),
                    torch.optim.lr_scheduler.MultiStepLR(o, milestones=[1, 3], gamma=0.5),
                ]),
                5,
            ),
            (
                "Const+Poly",
                lambda o: fire.optim.lr_scheduler.ChainedScheduler([
                    fire.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=2),
                    fire.optim.lr_scheduler.PolynomialLR(o, total_iters=4, power=2.0),
                ]),
                lambda o: torch.optim.lr_scheduler.ChainedScheduler([
                    torch.optim.lr_scheduler.ConstantLR(o, factor=0.5, total_iters=2),
                    torch.optim.lr_scheduler.PolynomialLR(o, total_iters=4, power=2.0),
                ]),
                6,
            ),
            (
                "MultiStep+Poly",
                lambda o: fire.optim.lr_scheduler.ChainedScheduler([
                    fire.optim.lr_scheduler.MultiStepLR(o, milestones=[2, 2, 4], gamma=0.5),
                    fire.optim.lr_scheduler.PolynomialLR(o, total_iters=5, power=1.0),
                ]),
                lambda o: torch.optim.lr_scheduler.ChainedScheduler([
                    torch.optim.lr_scheduler.MultiStepLR(o, milestones=[2, 2, 4], gamma=0.5),
                    torch.optim.lr_scheduler.PolynomialLR(o, total_iters=5, power=1.0),
                ]),
                7,
            ),
            (
                "Seq(Cyclic,Step)",
                lambda o: fire.optim.lr_scheduler.SequentialLR(
                    o,
                    [
                        fire.optim.lr_scheduler.CyclicLR(o, base_lr=0.02, max_lr=0.1, step_size_up=2, cycle_momentum=True),
                        fire.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5),
                    ],
                    milestones=[3],
                ),
                lambda o: torch.optim.lr_scheduler.SequentialLR(
                    o,
                    [
                        torch.optim.lr_scheduler.CyclicLR(o, base_lr=0.02, max_lr=0.1, step_size_up=2, cycle_momentum=True),
                        torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5),
                    ],
                    milestones=[3],
                ),
                7,
            ),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for label, mk_sf, mk_st, n_steps in chain_cases:
                with self.subTest(scheduler_chain=label):
                    of = fire.optim.SGD([fire.tensor([1.0], dtype="f32", requires_grad=True)], lr=0.1, momentum=0.9)
                    ot = torch.optim.SGD([torch.tensor([1.0], requires_grad=True)], lr=0.1, momentum=0.9)
                    sf, st = mk_sf(of), mk_st(ot)
                    for _ in range(n_steps):
                        self.assertAlmostEqual(sf.get_last_lr()[0], st.get_last_lr()[0], places=6)
                        sf.step()
                        st.step()

        # 13. A11-C2 Major #3: TransformedDistribution Python fallback interior broadcast independent sampling
        td_st_f = fire.distributions.TransformedDistribution(
            fire.distributions.StudentT(fire.tensor([5.0]), fire.tensor([0.0]), fire.tensor([1.0])),
            [fire.distributions.AffineTransform(fire.tensor([0.0, 0.0, 0.0]), fire.tensor([1.0, 1.0, 1.0]))],
        )
        s_st = td_st_f.sample((5,))
        self.assertEqual(tuple(s_st.shape), (5, 3))
        st_rows = s_st.tolist()
        self.assertTrue(any(abs(r[0] - r[1]) > 1e-6 or abs(r[1] - r[2]) > 1e-6 for r in st_rows))

        loc_ind_rg = fire.zeros([1, 3, 4], dtype="f32", requires_grad=True)
        td_ind_f = fire.distributions.TransformedDistribution(
            fire.distributions.Independent(fire.distributions.Normal(fire.zeros([2, 1, 4]), fire.ones([2, 1, 4])), 1),
            [fire.distributions.AffineTransform(loc_ind_rg, fire.ones([1, 3, 4]), event_dim=1)],
        )
        td_ind_t = TD.TransformedDistribution(
            TD.Independent(TD.Normal(torch.zeros(2, 1, 4), torch.ones(2, 1, 4)), 1),
            [TT.AffineTransform(torch.zeros(1, 3, 4), torch.ones(1, 3, 4), event_dim=1)],
        )
        s_ind = td_ind_f.sample((2,))
        self.assertEqual(tuple(s_ind.shape), tuple(td_ind_t.sample((2,)).shape))
        self.assertEqual(tuple(s_ind.shape), (2, 2, 3, 4))
        self.assertFalse(s_ind.requires_grad)
        ind_data = s_ind.tolist()
        self.assertTrue(
            any(abs(ind_data[0][0][0][k] - ind_data[0][0][1][k]) > 1e-6 for k in range(4))
        )
        rs_ind = td_ind_f.rsample((2,))
        self.assertEqual(tuple(rs_ind.shape), (2, 2, 3, 4))
        self.assertTrue(rs_ind.requires_grad)
        rs_ind.sum().backward()
        self.assertIsNotNone(loc_ind_rg.grad)

        # 14. A11-C2 Major #4: Module.load_state_dict() recursively materializes uninitialized Lazy* submodules
        src_seq = fire.nn.Sequential(fire.nn.Linear(4, 3), fire.nn.ReLU(), fire.nn.Linear(3, 2))
        dst_seq = fire.nn.Sequential(fire.nn.LazyLinear(3), fire.nn.ReLU(), fire.nn.LazyLinear(2))
        dst_seq.load_state_dict(src_seq.state_dict())
        x_seq = fire.tensor([[1.0, -0.5, 0.25, 2.0]], dtype="f32")
        self._close(dst_seq(x_seq), src_seq(x_seq).to_torch(), tol=1e-6)

        class _LazyConvNet(fire.nn.Module):
            def __init__(self) -> None:
                self.conv = fire.nn.LazyConv2d(3, kernel_size=3, padding=1)
                self.bn = fire.nn.LazyBatchNorm2d()
                self.head = fire.nn.Sequential(fire.nn.LazyLinear(2))

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                h = self.bn(self.conv(x)).mean(dim=(2, 3))
                return self.head(h)

        src_net, dst_net = _LazyConvNet(), _LazyConvNet()
        x_img = fire.from_torch(det_sin([2, 2, 4, 4], 91.0, 1.0))
        _ = src_net(x_img)
        src_net.eval()
        dst_net.load_state_dict(src_net.state_dict())
        dst_net.eval()
        self._close(dst_net(x_img), src_net(x_img).to_torch(), tol=1e-5)

        # 15. A11-C2 Bonus Minors #3 & #4: PositiveDefiniteTransform top-level export & F.cross_entropy(weight=...)
        self.assertTrue(hasattr(fire.distributions, "PositiveDefiniteTransform"))
        self.assertIn("PositiveDefiniteTransform", fire.distributions.__all__)
        self.assertIs(fire.distributions.PositiveDefiniteTransform, fire.distributions.transforms.PositiveDefiniteTransform)

        ce_logits_t = torch.tensor([[1.2, -0.4, 0.7], [-0.8, 0.5, 1.9], [0.3, 0.1, -0.2]], dtype=torch.float32)
        ce_target_t = torch.tensor([0, 2, 1], dtype=torch.int64)
        ce_weight_t = torch.tensor([1.0, 2.5, 0.5], dtype=torch.float32)
        for red in ("mean", "sum", "none"):
            lt = ce_logits_t.clone().requires_grad_(True)
            lf = fire.from_torch(ce_logits_t, requires_grad=True)
            out_t = TF.cross_entropy(lt, ce_target_t, weight=ce_weight_t, ignore_index=1, reduction=red, label_smoothing=0.1)
            out_f = FF.cross_entropy(lf, fire.from_torch(ce_target_t), weight=fire.from_torch(ce_weight_t), ignore_index=1, reduction=red, label_smoothing=0.1)
            self._close(out_f, out_t, tol=1e-5)
            w_loss_t(out_t).backward()
            w_loss_f(out_f).backward()
            self._close(lf.grad, lt.grad, tol=1e-5)


if __name__ == "__main__":
    unittest.main()
