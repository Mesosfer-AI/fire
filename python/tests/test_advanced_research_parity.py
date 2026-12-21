"""Comprehensive Wave 9 Advanced Research / LLM / Vision (Groups 15-18) live PyTorch parity & structural gate tests."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import torch
import torch.ao.quantization  # noqa: F401
import torch.nn.functional as F
import torch.nn.utils.prune  # noqa: F401
import torch.nn.utils.rnn  # noqa: F401

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402
import fire.nn.functional as FF  # noqa: E402


NF4_CODEBOOK: list[float] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]


def det_sin(shape: list[int] | tuple[int, ...], seed: float, scale: float = 1.0) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=torch.float32).reshape(list(shape))


def w_loss_t(out: torch.Tensor) -> torch.Tensor:
    if out.ndim == 0:
        return out
    return (out * det_sin(out.shape, 77.0, 1.0).to(dtype=out.dtype)).sum()


def w_loss_f(out: fire.Tensor) -> fire.Tensor:
    if out.ndim == 0:
        return out
    dt = torch.float64 if out.dtype == "f64" else torch.float32
    w = det_sin(out.shape, 77.0, 1.0).to(dtype=dt)
    return fire.sum(out * fire.from_torch(w, device=out.device))


def copy_param(dst: fire.Tensor, src: torch.Tensor) -> None:
    with fire.no_grad():
        dst.copy_(fire.from_torch(src.detach().clone()))


def ref_int4_dequant(weight: torch.Tensor, group_size: int, symmetric: bool) -> torch.Tensor:
    out_f, in_f = weight.shape
    w_g = weight.detach().to(torch.float32).reshape(out_f, in_f // group_size, group_size)
    if symmetric:
        absmax = w_g.abs().amax(dim=-1, keepdim=True)
        scales = torch.where(absmax > 0.0, absmax / 7.0, torch.ones_like(absmax))
        q = torch.round(w_g / scales).clamp(-7.0, 7.0)
        return (q * scales).reshape(out_f, in_f)
    min_v = w_g.amin(dim=-1, keepdim=True)
    max_v = w_g.amax(dim=-1, keepdim=True)
    span = max_v - min_v
    scales = torch.where(span > 0.0, span / 15.0, torch.ones_like(span))
    zp = torch.where(span > 0.0, torch.round(-min_v / scales).clamp(0.0, 15.0), torch.zeros_like(span))
    q = torch.round(w_g / scales + zp).clamp(0.0, 15.0)
    return ((q - zp) * scales).reshape(out_f, in_f)


def ref_nf4_dequant(
    weight: torch.Tensor, block_size: int, double_quant: bool, dq_block_size: int = 4
) -> torch.Tensor:
    codebook = torch.tensor(NF4_CODEBOOK, dtype=torch.float32)
    flat = weight.detach().to(torch.float32).reshape(-1)
    blocks = flat.reshape(-1, block_size)
    absmax = blocks.abs().amax(dim=-1)
    safe_abs = torch.where(absmax > 0.0, absmax, torch.ones_like(absmax))
    norm = blocks / safe_abs.unsqueeze(-1)
    dists = (norm.unsqueeze(-1) - codebook.reshape(1, 1, 16)).abs()
    idx = dists.argmin(dim=-1)
    if double_quant:
        sb = absmax.reshape(-1, dq_block_size)
        s2 = sb.amax(dim=-1, keepdim=True)
        s2_safe = torch.where(s2 > 0.0, s2 / 255.0, torch.ones_like(s2))
        q_s = torch.round(sb / s2_safe).clamp(0.0, 255.0)
        absmax_hat = (q_s * s2_safe).reshape(-1)
    else:
        absmax_hat = absmax
    return (codebook[idx] * absmax_hat.unsqueeze(-1)).reshape(weight.shape)


class FireAdvancedResearchParityTest(unittest.TestCase):
    """Side-by-side live PyTorch 2.14.1 parity across Wave 9 Groups 15-18 plus structural gates."""

    def _close(self, actual: fire.Tensor, expected: torch.Tensor, tol: float = 1e-4) -> None:
        torch.testing.assert_close(actual.to_torch(), expected.detach().cpu(), rtol=tol, atol=tol)

    # ------------------------------------------------------------------
    # Group 15: fire.func Composable Function Transforms
    # ------------------------------------------------------------------

    def test_func_jvp_vjp_grad_and_value_parity(self) -> None:
        # 1. jvp on poly_sin
        x_t = det_sin([3, 4], 1.0, 1.1)
        v_t = det_sin([3, 4], 2.0, 0.7)
        x_f = fire.from_torch(x_t)
        v_f = fire.from_torch(v_t)

        def poly_sin_t(a: torch.Tensor) -> torch.Tensor:
            return (a * a * a) * torch.sin(a) + 2.0 * a

        def poly_sin_f(a: fire.Tensor) -> fire.Tensor:
            return (a * a * a) * fire.sin(a) + 2.0 * a

        p_t, t_t = torch.func.jvp(poly_sin_t, (x_t,), (v_t,))
        p_f, t_f = fire.func.jvp(poly_sin_f, (x_f,), (v_f,))
        self._close(p_f, p_t, tol=1e-4)
        self._close(t_f, t_t, tol=1e-4)

        # 2. jvp on multi-input mlp_silu
        w_t = det_sin([5, 4], 3.0, 0.6)
        b_t = det_sin([5], 4.0, 0.5)
        vw_t = det_sin([5, 4], 5.0, 0.3)
        vb_t = det_sin([5], 6.0, 0.2)
        w_f, b_f = fire.from_torch(w_t), fire.from_torch(b_t)
        vw_f, vb_f = fire.from_torch(vw_t), fire.from_torch(vb_t)

        def mlp_t(a: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return F.silu(a @ w.T + b)

        def mlp_f(a: fire.Tensor, w: fire.Tensor, b: fire.Tensor) -> fire.Tensor:
            return fire.silu(a @ w.transpose(0, 1) + b)

        mp_t, mt_t = torch.func.jvp(mlp_t, (x_t, w_t, b_t), (v_t, vw_t, vb_t))
        mp_f, mt_f = fire.func.jvp(mlp_f, (x_f, w_f, b_f), (v_f, vw_f, vb_f))
        self._close(mp_f, mp_t, tol=1e-4)
        self._close(mt_f, mt_t, tol=1e-4)

        # 3. vjp without mutating caller .grad
        cot_t = det_sin([3, 5], 7.0, 0.9)
        cot_f = fire.from_torch(cot_t)
        x_leaf = fire.from_torch(x_t, requires_grad=True)
        w_leaf = fire.from_torch(w_t, requires_grad=True)
        b_leaf = fire.from_torch(b_t, requires_grad=True)

        vp_t, vjp_fn_t = torch.func.vjp(mlp_t, x_t, w_t, b_t)
        gx_t, gw_t, gb_t = vjp_fn_t(cot_t)
        vp_f, vjp_fn_f = fire.func.vjp(mlp_f, x_leaf, w_leaf, b_leaf)
        gx_f, gw_f, gb_f = vjp_fn_f(cot_f)
        self._close(vp_f, vp_t, tol=1e-4)
        self._close(gx_f, gx_t, tol=1e-4)
        self._close(gw_f, gw_t, tol=1e-4)
        self._close(gb_f, gb_t, tol=1e-4)
        self.assertIsNone(x_leaf.grad)
        self.assertIsNone(w_leaf.grad)
        self.assertIsNone(b_leaf.grad)

        # 4. grad and grad_and_value (multi-argnums + has_aux)
        def scalar_obj_t(a: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = F.silu(a @ w.T)
            return (h * h).sum(), h.detach()

        def scalar_obj_f(a: fire.Tensor, w: fire.Tensor) -> tuple[fire.Tensor, fire.Tensor]:
            h = fire.silu(a @ w.transpose(0, 1))
            return fire.sum(h * h), h.detach()

        (g_a_t, g_w_t), (val_t, aux_t) = torch.func.grad_and_value(
            scalar_obj_t, argnums=(0, 1), has_aux=True
        )(x_t, w_t)
        (g_a_f, g_w_f), (val_f, aux_f) = fire.func.grad_and_value(
            scalar_obj_f, argnums=(0, 1), has_aux=True
        )(x_f, w_f)
        self._close(val_f, val_t, tol=1e-4)
        self._close(aux_f, aux_t, tol=1e-4)
        self._close(g_a_f, g_a_t, tol=1e-4)
        self._close(g_w_f, g_w_t, tol=1e-4)

        g0_t = torch.func.grad(lambda a, w: (F.silu(a @ w.T) ** 2).sum())(x_t, w_t)
        g0_f = fire.func.grad(lambda a, w: fire.sum(fire.silu(a @ w.transpose(0, 1)) ** 2))(x_f, w_f)
        self._close(g0_f, g0_t, tol=1e-4)

        # 5. Non-scalar grad error
        with self.assertRaises(FireError) as ctx:
            fire.func.grad(lambda a: a * 2.0)(x_f)
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    def test_func_vmap_per_sample_grad_jac_hessian_ensemble_parity(self) -> None:
        # 1. vmap + nested vmap
        a_t = det_sin([4, 3], 10.0, 0.8)
        b_t = det_sin([3, 2], 11.0, 0.7)
        vm_t = torch.func.vmap(lambda x, w: torch.tanh(x @ w), in_dims=(0, None), out_dims=1)(a_t, b_t)
        vm_f = fire.func.vmap(lambda x, w: fire.tanh(x @ w), in_dims=(0, None), out_dims=1)(
            fire.from_torch(a_t), fire.from_torch(b_t)
        )
        self._close(vm_f, vm_t, tol=1e-4)

        grid_t = det_sin([2, 3, 4], 12.0, 0.6)
        nested_t = torch.func.vmap(torch.func.vmap(lambda v: (v * v).sum()))(grid_t)
        nested_f = fire.func.vmap(fire.func.vmap(lambda v: fire.sum(v * v)))(fire.from_torch(grid_t))
        self._close(nested_f, nested_t, tol=1e-4)

        # 2. vmap(grad) per-sample gradients
        xs_t = det_sin([5, 4], 13.0, 0.9)
        ys_t = det_sin([5, 3], 14.0, 0.8)
        w_t = det_sin([3, 4], 15.0, 0.5)
        b_t = det_sin([3], 16.0, 0.3)

        def sample_mse_t(w: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            pred = x @ w.T + b
            return ((pred - y) ** 2).mean()

        def sample_mse_f(w: fire.Tensor, b: fire.Tensor, x: fire.Tensor, y: fire.Tensor) -> fire.Tensor:
            pred = x @ w.transpose(0, 1) + b
            return fire.mean((pred - y) ** 2)

        ps_gw_t, ps_gb_t = torch.func.vmap(
            torch.func.grad(sample_mse_t, argnums=(0, 1)), in_dims=(None, None, 0, 0)
        )(w_t, b_t, xs_t, ys_t)
        ps_gw_f, ps_gb_f = fire.func.vmap(
            fire.func.grad(sample_mse_f, argnums=(0, 1)), in_dims=(None, None, 0, 0)
        )(fire.from_torch(w_t), fire.from_torch(b_t), fire.from_torch(xs_t), fire.from_torch(ys_t))
        self.assertEqual(ps_gw_f.shape, (5, 3, 4))
        self._close(ps_gw_f, ps_gw_t, tol=1e-4)
        self._close(ps_gb_f, ps_gb_t, tol=1e-4)

        # 3. jacrev == jacfwd & hessian
        xj_t = det_sin([4], 17.0, 0.8)
        wj_t = det_sin([3, 4], 18.0, 0.6)
        xj_f, wj_f = fire.from_torch(xj_t), fire.from_torch(wj_t)

        def vec_fn_t(x: torch.Tensor) -> torch.Tensor:
            return torch.tanh(wj_t @ x) + 0.5 * (x[:3] * x[:3])

        def vec_fn_f(x: fire.Tensor) -> fire.Tensor:
            return fire.tanh(wj_f @ x) + 0.5 * (x.narrow(0, 0, 3) * x.narrow(0, 0, 3))

        jr_t = torch.func.jacrev(vec_fn_t)(xj_t)
        jf_t = torch.func.jacfwd(vec_fn_t)(xj_t)
        jr_f = fire.func.jacrev(vec_fn_f)(xj_f)
        jf_f = fire.func.jacfwd(vec_fn_f)(xj_f)
        self._close(jr_f, jr_t, tol=1e-4)
        self._close(jf_f, jf_t, tol=1e-4)
        self._close(jr_f, jf_f.to_torch(), tol=1e-4)

        h_t = torch.func.hessian(lambda x: (torch.sin(x) * x * x).sum())(xj_t)
        h_f = fire.func.hessian(lambda x: fire.sum(fire.sin(x) * x * x))(xj_f)
        self._close(h_f, h_t, tol=1e-4)
        self._close(h_f, h_f.transpose(0, 1).to_torch(), tol=1e-5)

        # 4. stack_module_state + vmap(functional_call) ensemble
        k_models = 3
        t_models = [torch.nn.Linear(4, 2) for _ in range(k_models)]
        f_models = [fire.nn.Linear(4, 2) for _ in range(k_models)]
        for idx in range(k_models):
            wk = det_sin([2, 4], 20.0 + idx, 0.7)
            bk = det_sin([2], 30.0 + idx, 0.4)
            with torch.no_grad():
                t_models[idx].weight.copy_(wk)
                t_models[idx].bias.copy_(bk)
            copy_param(f_models[idx].weight, wk)
            copy_param(f_models[idx].bias, bk)

        base_f = fire.nn.Linear(4, 2)
        base_w0 = base_f.weight.to_torch().clone()
        base_b0 = base_f.bias.to_torch().clone()
        base_t = torch.nn.Linear(4, 2)

        t_params, t_bufs = torch.func.stack_module_state(t_models)
        f_params, f_bufs = fire.func.stack_module_state(f_models)
        ex_t = det_sin([2, 4], 40.0, 0.9)
        ex_f = fire.from_torch(ex_t)

        ens_t = torch.func.vmap(
            lambda p, b, x: torch.func.functional_call(base_t, (p, b), (x,)),
            in_dims=(0, 0, None),
        )(t_params, t_bufs, ex_t)
        ens_f = fire.func.vmap(
            lambda p, b, x: fire.func.functional_call(base_f, (p, b), (x,)),
            in_dims=(0, 0, None),
        )(f_params, f_bufs, ex_f)
        self._close(ens_f, ens_t, tol=1e-4)
        torch.testing.assert_close(base_f.weight.to_torch(), base_w0, rtol=0.0, atol=0.0)
        torch.testing.assert_close(base_f.bias.to_torch(), base_b0, rtol=0.0, atol=0.0)

    # ------------------------------------------------------------------
    # Group 16: Low-Bit Quantization (INT4 / NF4), PTQ/QAT & PEFT (LoRA / DoRA)
    # ------------------------------------------------------------------

    def test_quantization_int4_nf4_parity(self) -> None:
        fq = fire.quantization
        faq = fire.ao.quantization
        self.assertIs(faq.Int4Linear, fq.Int4Linear)
        self.assertIs(faq.Nf4Linear, fq.Nf4Linear)
        self.assertIs(faq.FakeQuantize, fq.FakeQuantize)
        self.assertIs(faq.LoRALinear, fq.LoRALinear)
        self.assertIs(faq.DoRALinear, fq.DoRALinear)

        x_t = det_sin([3, 8], 50.0, 0.9)
        w_t = det_sin([4, 8], 51.0, 0.8)
        b_t = det_sin([4], 52.0, 0.3)

        # INT4 symmetric & asymmetric
        for symmetric in (True, False):
            lin = fire.nn.Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t))
            q4 = fq.Int4Linear.quantize_from_linear(lin, group_size=4, symmetric=symmetric)
            self.assertLess(q4.weight_bytes(), w_t.numel() * 4)

            w_hat_t = ref_int4_dequant(w_t, group_size=4, symmetric=symmetric)
            self._close(q4.dequantize_weight(), w_hat_t, tol=1e-4)

            x_req_t = x_t.clone().requires_grad_(True)
            out_t = F.linear(x_req_t, w_hat_t, b_t)
            w_loss_t(out_t).backward()

            x_req_f = fire.from_torch(x_t, requires_grad=True)
            out_f = q4(x_req_f)
            w_loss_f(out_f).backward()
            self._close(out_f, out_t, tol=1e-4)
            self._close(x_req_f.grad, x_req_t.grad, tol=1e-4)

        with self.assertRaises(FireError):
            fq.Int4Linear.from_tensors(fire.from_torch(w_t), group_size=3, symmetric=True)

        # NF4 single & double quantization
        wb_single = 0
        for dq in (False, True):
            nf4 = fq.Nf4Linear.from_tensors(
                fire.from_torch(w_t), fire.from_torch(b_t), block_size=4, double_quant=dq, dq_block_size=4
            )
            self.assertLess(nf4.weight_bytes(), w_t.numel() * 4)
            if not dq:
                wb_single = nf4.weight_bytes()
            else:
                self.assertLess(nf4.weight_bytes(), wb_single)

            w_hat_t = ref_nf4_dequant(w_t, block_size=4, double_quant=dq, dq_block_size=4)
            self._close(nf4.dequantize_weight(), w_hat_t, tol=1e-4)

            x_req_t = x_t.clone().requires_grad_(True)
            out_t = F.linear(x_req_t, w_hat_t, b_t)
            w_loss_t(out_t).backward()

            x_req_f = fire.from_torch(x_t, requires_grad=True)
            out_f = nf4(x_req_f)
            w_loss_f(out_f).backward()
            self._close(out_f, out_t, tol=1e-4)
            self._close(x_req_f.grad, x_req_t.grad, tol=1e-4)

    def test_fake_quantize_observers_and_dynamic_quantized_linear_parity(self) -> None:
        fq = fire.quantization

        # 1. Per-tensor fake quantize + STE grad
        x_t = det_sin([3, 5], 60.0, 2.5)
        x_req_t = x_t.clone().requires_grad_(True)
        out_t = torch.fake_quantize_per_tensor_affine(x_req_t, 0.05, 10, -128, 127)
        w_loss_t(out_t).backward()

        x_req_f = fire.from_torch(x_t, requires_grad=True)
        out_f = fq.fake_quantize_per_tensor_affine(x_req_f, 0.05, 10, -128, 127)
        w_loss_f(out_f).backward()
        self._close(out_f, out_t, tol=1e-4)
        self._close(x_req_f.grad, x_req_t.grad, tol=1e-4)

        # 2. Per-channel fake quantize + STE grad (axis=1)
        xc_t = det_sin([2, 3, 4], 61.0, 2.0)
        scales_t = torch.tensor([0.04, 0.08, 0.05], dtype=torch.float32)
        zps_t = torch.tensor([0, 5, -3], dtype=torch.int32)
        xc_req_t = xc_t.clone().requires_grad_(True)
        oc_t = torch.fake_quantize_per_channel_affine(xc_req_t, scales_t, zps_t, 1, -128, 127)
        w_loss_t(oc_t).backward()

        xc_req_f = fire.from_torch(xc_t, requires_grad=True)
        oc_f = fq.fake_quantize_per_channel_affine(
            xc_req_f, fire.from_torch(scales_t), fire.from_torch(zps_t), 1, -128, 127
        )
        w_loss_f(oc_f).backward()
        self._close(oc_f, oc_t, tol=1e-4)
        self._close(xc_req_f.grad, xc_req_t.grad, tol=1e-4)

        # 3. MinMaxObserver (affine & symmetric) vs torch.ao.quantization.MinMaxObserver
        for sym, qmin, qmax, t_qs, dt in (
            (False, 0, 255, torch.per_tensor_affine, torch.quint8),
            (True, -127, 127, torch.per_tensor_symmetric, torch.qint8),
        ):
            t_obs = torch.ao.quantization.MinMaxObserver(
                dtype=dt, qscheme=t_qs, quant_min=qmin, quant_max=qmax, eps=1e-7
            )
            f_obs = fq.MinMaxObserver(quant_min=qmin, quant_max=qmax, symmetric=sym, eps=1e-7)
            t_obs(x_t)
            f_obs(fire.from_torch(x_t))
            ts, tz = t_obs.calculate_qparams()
            fs, fz = f_obs.calculate_qparams()
            self.assertAlmostEqual(fs, float(ts.item()), places=5)
            self.assertEqual(fz, int(tz.item()))

        # 4. MovingAverageMinMaxObserver across 3 batches
        t_ma = torch.ao.quantization.MovingAverageMinMaxObserver(
            averaging_constant=0.25, dtype=torch.quint8, qscheme=torch.per_tensor_affine,
            quant_min=0, quant_max=255, eps=1e-7,
        )
        f_ma = fq.MovingAverageMinMaxObserver(
            averaging_constant=0.25, quant_min=0, quant_max=255, symmetric=False, eps=1e-7
        )
        for step in range(3):
            batch_t = det_sin([4, 4], 62.0 + step, 1.5 + 0.4 * step)
            t_ma(batch_t)
            f_ma(fire.from_torch(batch_t))
        ts_ma, tz_ma = t_ma.calculate_qparams()
        fs_ma, fz_ma = f_ma.calculate_qparams()
        self.assertAlmostEqual(fs_ma, float(ts_ma.item()), places=4)
        self.assertLessEqual(abs(fz_ma - int(tz_ma.item())), 1)

        # 5. PerChannelMinMaxObserver (ch_axis=0 symmetric)
        t_pc = torch.ao.quantization.PerChannelMinMaxObserver(
            ch_axis=0, dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
            quant_min=-127, quant_max=127, eps=1e-7,
        )
        f_pc = fq.PerChannelMinMaxObserver(ch_axis=0, quant_min=-127, quant_max=127, symmetric=True, eps=1e-7)
        w_pc_t = det_sin([4, 6], 65.0, 1.8)
        t_pc(w_pc_t)
        f_pc(fire.from_torch(w_pc_t))
        ts_pc, tz_pc = t_pc.calculate_qparams()
        fs_pc, fz_pc = f_pc.calculate_qparams()
        self._close(fs_pc, ts_pc.to(torch.float32), tol=1e-4)
        torch.testing.assert_close(fz_pc.to_torch().to(torch.int64), tz_pc.to(torch.int64), rtol=0, atol=0)

        # 6. HistogramObserver on outlier-heavy tensor
        vals = [math.sin((i + 1) * 0.23) * 0.5 for i in range(512)]
        vals[0] = 18.0
        vals[1] = -16.0
        outl_t = torch.tensor(vals, dtype=torch.float32)
        outl_f = fire.from_torch(outl_t)
        h_obs = fq.HistogramObserver(bins=256, quant_min=0, quant_max=255, symmetric=False)
        h_obs(outl_f)
        hs, hz = h_obs.calculate_qparams()
        self.assertTrue(math.isfinite(hs) and hs > 0.0)
        self.assertGreaterEqual(hz, 0)
        self.assertLessEqual(hz, 255)
        mm_obs = fq.MinMaxObserver(quant_min=0, quant_max=255, symmetric=False)
        mm_obs(outl_f)
        ms, mz = mm_obs.calculate_qparams()
        mse_hist = float(((fq.fake_quantize_per_tensor_affine(outl_f, hs, hz, 0, 255).to_torch() - outl_t) ** 2).mean())
        mse_mm = float(((fq.fake_quantize_per_tensor_affine(outl_f, ms, mz, 0, 255).to_torch() - outl_t) ** 2).mean())
        self.assertLess(mse_hist, mse_mm)

        # 7. FakeQuantize module lifecycle + STE backward
        fq_mod = fq.FakeQuantize(quant_min=0, quant_max=255, qscheme=fq.per_tensor_affine)
        cal_in = fire.from_torch(x_t, requires_grad=True)
        cal_out = fq_mod(cal_in)
        w_loss_f(cal_out).backward()
        ref_t = torch.fake_quantize_per_tensor_affine(
            x_t.clone().requires_grad_(True), float(fq_mod.scale), int(fq_mod.zero_point), 0, 255
        )
        self._close(cal_out, ref_t, tol=1e-4)
        self.assertIsNotNone(cal_in.grad)
        fq_mod.disable_observer()
        frozen_scale = float(fq_mod.scale)
        _ = fq_mod(fire.from_torch(x_t * 10.0))
        self.assertEqual(float(fq_mod.scale), frozen_scale)
        fq_mod.disable_fake_quant()
        self._close(fq_mod(fire.from_torch(x_t)), x_t, tol=0.0)
        fq_mod.enable_fake_quant()

        # 8. DynamicQuantizedLinear
        lin_w_t = det_sin([6, 8], 68.0, 0.7)
        lin_b_t = det_sin([6], 69.0, 0.2)
        lin_x_t = det_sin([3, 8], 70.0, 0.8)
        fp_lin = fire.nn.Linear.from_tensors(fire.from_torch(lin_w_t), fire.from_torch(lin_b_t))
        dyn = fq.DynamicQuantizedLinear.from_linear(fp_lin)
        self.assertLess(dyn.weight_bytes(), lin_w_t.numel() * 4)
        dyn_out = dyn(fire.from_torch(lin_x_t))
        ref_fp_out = F.linear(lin_x_t, lin_w_t, lin_b_t)
        self._close(dyn_out, ref_fp_out, tol=5e-2)

    def test_peft_lora_all_bases_and_dora_parity(self) -> None:
        fq = fire.quantization
        x_t = det_sin([3, 8], 80.0, 0.8)
        w_t = det_sin([6, 8], 81.0, 0.7)
        b_t = det_sin([6], 82.0, 0.3)
        la_t = det_sin([2, 8], 83.0, 0.4)
        lb_t = det_sin([6, 2], 84.0, 0.4)
        alpha = 4.0
        scale = alpha / 2.0

        # 1. LoRALinear on FP Linear + merge/unmerge
        base_fp = fire.nn.Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t))
        lora_fp = fq.LoRALinear.from_tensors(
            base_fp,
            fire.from_torch(la_t, requires_grad=True),
            fire.from_torch(lb_t, requires_grad=True),
            alpha=alpha,
        )
        x_rt = x_t.clone().requires_grad_(True)
        la_rt = la_t.clone().requires_grad_(True)
        lb_rt = lb_t.clone().requires_grad_(True)
        y_t = F.linear(x_rt, w_t, b_t) + ((x_rt @ la_rt.T) @ lb_rt.T) * scale
        w_loss_t(y_t).backward()

        x_rf = fire.from_torch(x_t, requires_grad=True)
        y_f = lora_fp(x_rf)
        w_loss_f(y_f).backward()
        self._close(y_f, y_t, tol=1e-4)
        self._close(x_rf.grad, x_rt.grad, tol=1e-4)
        self._close(lora_fp.lora_a.grad, la_rt.grad, tol=1e-4)
        self._close(lora_fp.lora_b.grad, lb_rt.grad, tol=1e-4)

        lora_fp.merge()
        self.assertTrue(lora_fp.is_merged)
        self._close(lora_fp(fire.from_torch(x_t)), y_t, tol=1e-4)
        with self.assertRaises(FireError):
            lora_fp.merge()
        lora_fp.unmerge()
        self.assertFalse(lora_fp.is_merged)
        self._close(lora_fp(fire.from_torch(x_t)), y_t, tol=1e-4)

        # 2. LoRALinear on Int8Linear, Int4Linear, Nf4Linear
        quant_bases = [
            (
                fire.nn.Int8Linear.quantize(fire.from_torch(w_t), fire.from_torch(b_t)),
                None,
            ),
            (
                fq.Int4Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t), group_size=4, symmetric=True),
                ref_int4_dequant(w_t, group_size=4, symmetric=True),
            ),
            (
                fq.Nf4Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t), block_size=4, double_quant=False),
                ref_nf4_dequant(w_t, block_size=4, double_quant=False),
            ),
        ]
        for q_base, w_hat_t in quant_bases:
            la_f = fire.from_torch(la_t, requires_grad=True)
            lb_f = fire.from_torch(lb_t, requires_grad=True)
            qlora = fq.LoRALinear.from_tensors(q_base, la_f, lb_f, alpha=alpha)
            xq_f = fire.from_torch(x_t, requires_grad=True)
            yq_f = qlora(xq_f)
            w_loss_f(yq_f).backward()
            self.assertIsNotNone(xq_f.grad)
            self.assertIsNotNone(qlora.lora_a.grad)
            self.assertIsNotNone(qlora.lora_b.grad)
            if w_hat_t is not None:
                xq_t = x_t.clone().requires_grad_(True)
                la_qt = la_t.clone().requires_grad_(True)
                lb_qt = lb_t.clone().requires_grad_(True)
                yq_t = F.linear(xq_t, w_hat_t, b_t) + ((xq_t @ la_qt.T) @ lb_qt.T) * scale
                w_loss_t(yq_t).backward()
                self._close(yq_f, yq_t, tol=1e-4)
                self._close(xq_f.grad, xq_t.grad, tol=1e-4)
                self._close(qlora.lora_a.grad, la_qt.grad, tol=1e-4)
                self._close(qlora.lora_b.grad, lb_qt.grad, tol=1e-4)
            with self.assertRaises(FireError):
                qlora.merge()

        # 3. DoRALinear forward & all 4 gradients
        mag_t = det_sin([6], 85.0, 0.5).abs() + 0.5
        x_dt = x_t.clone().requires_grad_(True)
        la_dt = la_t.clone().requires_grad_(True)
        lb_dt = lb_t.clone().requires_grad_(True)
        m_dt = mag_t.clone().requires_grad_(True)
        w_dir = w_t + (lb_dt @ la_dt) * scale
        w_eff = m_dt.unsqueeze(1) * (w_dir / w_dir.norm(dim=1, keepdim=True).clamp(min=1e-12))
        yd_t = F.linear(x_dt, w_eff, b_t)
        w_loss_t(yd_t).backward()

        dora = fq.DoRALinear.from_tensors(
            fire.from_torch(w_t),
            fire.from_torch(b_t),
            fire.from_torch(la_t, requires_grad=True),
            fire.from_torch(lb_t, requires_grad=True),
            fire.from_torch(mag_t, requires_grad=True),
            alpha=alpha,
        )
        x_df = fire.from_torch(x_t, requires_grad=True)
        yd_f = dora(x_df)
        w_loss_f(yd_f).backward()
        self._close(yd_f, yd_t, tol=1e-4)
        self._close(x_df.grad, x_dt.grad, tol=1e-4)
        self._close(dora.lora_a.grad, la_dt.grad, tol=1e-4)
        self._close(dora.lora_b.grad, lb_dt.grad, tol=1e-4)
        self._close(dora.magnitude.grad, m_dt.grad, tol=1e-4)

    # ------------------------------------------------------------------
    # Group 17: Large-Scale Distributed (FSDP, DTensor/TP/SP, Pipeline, SyncBN, Sharded Ckpt)
    # ------------------------------------------------------------------

    def test_fsdp_zero3_and_zero2_training_parity(self) -> None:
        dist = fire.distributed
        w1_t = det_sin([6, 4], 90.0, 0.6)
        b1_t = det_sin([6], 91.0, 0.2)
        w2_t = det_sin([3, 6], 92.0, 0.6)
        b2_t = det_sin([3], 93.0, 0.2)
        x_ranks_t = [det_sin([2, 4], 94.0 + r, 0.9) for r in range(2)]
        y_ranks_t = [det_sin([2, 3], 96.0 + r, 0.8) for r in range(2)]

        # Single-rank PyTorch reference
        ref_fc1 = torch.nn.Linear(4, 6)
        ref_fc2 = torch.nn.Linear(6, 3)
        with torch.no_grad():
            ref_fc1.weight.copy_(w1_t)
            ref_fc1.bias.copy_(b1_t)
            ref_fc2.weight.copy_(w2_t)
            ref_fc2.bias.copy_(b2_t)
        ref_opt = torch.optim.AdamW(list(ref_fc1.parameters()) + list(ref_fc2.parameters()), lr=1e-2, weight_decay=0.01)
        x_all = torch.cat(x_ranks_t, dim=0)
        y_all = torch.cat(y_ranks_t, dim=0)
        ref_loss = 0.0
        for _ in range(3):
            ref_opt.zero_grad()
            loss = F.mse_loss(ref_fc2(F.relu(ref_fc1(x_all))), y_all, reduction="mean")
            loss.backward()
            ref_opt.step()
            ref_loss = float(loss.item())

        class TwoLayerMlp(fire.nn.Module):
            def __init__(self) -> None:
                self.fc1 = fire.nn.Linear.from_tensors(
                    fire.from_torch(w1_t, requires_grad=True), fire.from_torch(b1_t, requires_grad=True)
                )
                self.fc2 = fire.nn.Linear.from_tensors(
                    fire.from_torch(w2_t, requires_grad=True), fire.from_torch(b2_t, requires_grad=True)
                )

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return self.fc2(fire.relu(self.fc1(x)))

        for strategy in (dist.ShardingStrategy.FULL_SHARD, dist.ShardingStrategy.SHARD_GRAD_OP):
            pgs = dist.init_inproc_groups(2)

            def run_rank(r: int) -> tuple[float, bool, dict[str, torch.Tensor]]:
                fsdp = dist.FullyShardedDataParallel(
                    TwoLayerMlp(), process_group=pgs[r], sharding_strategy=strategy, sync_module_states=True
                )
                shard_smaller = fsdp.sharded_param_bytes < fsdp.full_param_bytes
                opt = fire.optim.AdamW(fsdp.parameters(), lr=1e-2, weight_decay=0.01)
                xr = fire.from_torch(x_ranks_t[r])
                yr = fire.from_torch(y_ranks_t[r])
                last_loss = 0.0
                for _ in range(3):
                    fsdp.zero_grad()
                    loss_f = FF.mse_loss(fsdp(xr), yr, reduction="mean")
                    loss_f.backward()
                    opt.step()
                    last_loss = float(loss_f.item())
                full_sd = {k: v.to_torch() for k, v in fsdp.full_state_dict().items()}
                return (last_loss, shard_smaller, full_sd)

            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(run_rank, [0, 1]))

            avg_loss = 0.5 * (results[0][0] + results[1][0])
            self.assertAlmostEqual(avg_loss, ref_loss, places=4)
            if strategy == dist.ShardingStrategy.FULL_SHARD:
                self.assertTrue(results[0][1] and results[1][1])
            for r in range(2):
                torch.testing.assert_close(results[r][2]["fc1.weight"], ref_fc1.weight.detach(), rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(results[r][2]["fc2.weight"], ref_fc2.weight.detach(), rtol=1e-4, atol=1e-4)

    def test_device_mesh_1d_2d_and_dtensor_parity(self) -> None:
        dist = fire.distributed

        # 1D DeviceMesh + DTensor redistribute roundtrip
        pgs_1d = dist.init_inproc_groups(2)
        full_1d_t = det_sin([4, 6], 100.0, 1.0)

        def run_1d(r: int) -> tuple[tuple[int, ...], torch.Tensor]:
            mesh = dist.DeviceMesh.from_1d(pgs_1d[r], name="tp")
            dt = dist.distribute_tensor(fire.from_torch(full_1d_t), mesh, dist.Shard(0))
            local_sh = dt.to_local().shape
            dt_col = dt.redistribute(mesh, dist.Shard(1))
            self.assertEqual(dt_col.to_local().shape, (4, 3))
            return (local_sh, dt_col.full_tensor().to_torch())

        with ThreadPoolExecutor(max_workers=2) as pool:
            res_1d = list(pool.map(run_1d, [0, 1]))
        for sh, rec in res_1d:
            self.assertEqual(sh, (2, 6))
            torch.testing.assert_close(rec, full_1d_t, rtol=1e-5, atol=1e-5)

        # 2D DeviceMesh (2x2) + 2D DTensor Shard/Replicate/Partial
        meshes_2d = dist.DeviceMesh.init_inproc_2d(2, 2, mesh_dim_names=("dp", "tp"))
        full_2d_t = det_sin([4, 8], 101.0, 1.0)

        def run_2d(idx: int) -> tuple[tuple[int, ...], int, tuple[int, ...], torch.Tensor, torch.Tensor]:
            mesh = meshes_2d[idx]
            self.assertEqual(mesh.shape, (2, 2))
            self.assertEqual(mesh["dp"].shape, (2,))
            self.assertEqual(mesh["tp"].shape, (2,))
            dt = dist.DTensor.distribute_tensor(fire.from_torch(full_2d_t), mesh, (dist.Shard(0), dist.Shard(1)))
            rec = dt.full_tensor().to_torch()
            part = dist.DTensor.from_local(
                fire.from_torch(full_2d_t * 0.25), mesh, (dist.Partial(dist.ReduceOp.SUM), dist.Partial(dist.ReduceOp.SUM))
            )
            red = part.redistribute(mesh, (dist.Replicate(), dist.Replicate())).to_local().to_torch()
            return (mesh.get_coordinate(), mesh.get_rank(), dt.to_local().shape, rec, red)

        with ThreadPoolExecutor(max_workers=4) as pool:
            res_2d = list(pool.map(run_2d, [0, 1, 2, 3]))
        for idx, (coord, rank, local_sh, rec, red) in enumerate(res_2d):
            self.assertEqual(coord, (idx // 2, idx % 2))
            self.assertEqual(rank, idx)
            self.assertEqual(local_sh, (2, 4))
            torch.testing.assert_close(rec, full_2d_t, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(red, full_2d_t, rtol=1e-5, atol=1e-5)

    def test_tp_mlp_and_sequence_parallel_norms_parity(self) -> None:
        dist = fire.distributed

        # 1. Megatron TP MLP (ColwiseParallelLinear -> GeLU -> RowwiseParallelLinear)
        x_t = det_sin([3, 4], 110.0, 0.9)
        wc_t = det_sin([8, 4], 111.0, 0.5)
        bc_t = det_sin([8], 112.0, 0.3)
        wr_t = det_sin([4, 8], 113.0, 0.5)
        br_t = det_sin([4], 114.0, 0.2)

        x_rt = x_t.clone().requires_grad_(True)
        wc_rt = wc_t.clone().requires_grad_(True)
        bc_rt = bc_t.clone().requires_grad_(True)
        wr_rt = wr_t.clone().requires_grad_(True)
        br_rt = br_t.clone().requires_grad_(True)
        out_t = F.linear(F.gelu(F.linear(x_rt, wc_rt, bc_rt)), wr_rt, br_rt)
        w_loss_t(out_t).backward()

        pgs = dist.init_inproc_groups(2)

        def run_tp(r: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            col = dist.ColwiseParallelLinear.from_full_tensors(
                fire.from_torch(wc_t), fire.from_torch(bc_t), group=pgs[r]
            )
            row = dist.RowwiseParallelLinear.from_full_tensors(
                fire.from_torch(wr_t), fire.from_torch(br_t), group=pgs[r]
            )
            xr = fire.from_torch(x_t, requires_grad=True)
            yr = row(fire.gelu(col(xr)))
            w_loss_f(yr).backward()
            return (
                yr.to_torch(),
                xr.grad.to_torch(),
                col.full_grad_weight().to_torch(),
                row.full_grad_weight().to_torch(),
                row.bias.grad.to_torch(),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            tp_res = list(pool.map(run_tp, [0, 1]))
        for yr, gxr, gwc, gwr, gbr in tp_res:
            torch.testing.assert_close(yr, out_t.detach(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(gxr, x_rt.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(gwc, wc_rt.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(gwr, wr_rt.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(gbr, br_rt.grad, rtol=1e-4, atol=1e-4)

        with self.assertRaises(FireError):
            dist.ColwiseParallelLinear(4, 7, group=pgs[0])

        # 2. SequenceParallelRMSNorm & SequenceParallelLayerNorm
        xs_t = det_sin([2, 6, 4], 115.0, 0.9)
        wn_t = det_sin([4], 116.0, 0.8) + 1.0
        bn_t = det_sin([4], 117.0, 0.3)
        loss_w_full = det_sin([2, 6, 4], 77.0, 1.0)

        # RMSNorm reference
        xs_rms_t = xs_t.clone().requires_grad_(True)
        wn_rms_t = wn_t.clone().requires_grad_(True)
        rms_t = F.rms_norm(xs_rms_t, [4], wn_rms_t, 1e-5)
        (rms_t * loss_w_full).sum().backward()

        # LayerNorm reference
        xs_ln_t = xs_t.clone().requires_grad_(True)
        wn_ln_t = wn_t.clone().requires_grad_(True)
        bn_ln_t = bn_t.clone().requires_grad_(True)
        ln_t = F.layer_norm(xs_ln_t, [4], wn_ln_t, bn_ln_t, 1e-5)
        (ln_t * loss_w_full).sum().backward()

        pgs_sp = dist.init_inproc_groups(2)

        def run_sp(r: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            sl = slice(r * 3, (r + 1) * 3)
            lw = fire.from_torch(loss_w_full[:, sl, :].contiguous())
            x_r = fire.from_torch(xs_t[:, sl, :].contiguous(), requires_grad=True)
            sp_rms = dist.SequenceParallelRMSNorm.from_weight(fire.from_torch(wn_t, requires_grad=True), eps=1e-5, group=pgs_sp[r])
            y_rms = sp_rms(x_r)
            fire.sum(y_rms * lw).backward()

            x_l = fire.from_torch(xs_t[:, sl, :].contiguous(), requires_grad=True)
            sp_ln = dist.SequenceParallelLayerNorm.from_tensors(
                fire.from_torch(wn_t, requires_grad=True), fire.from_torch(bn_t, requires_grad=True), eps=1e-5, group=pgs_sp[r]
            )
            y_ln = sp_ln(x_l)
            fire.sum(y_ln * lw).backward()
            return (
                y_rms.to_torch(), x_r.grad.to_torch(), sp_rms.weight.grad.to_torch(),
                y_ln.to_torch(), x_l.grad.to_torch(), sp_ln.weight.grad.to_torch(), sp_ln.bias.grad.to_torch(),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            sp_res = list(pool.map(run_sp, [0, 1]))
        torch.testing.assert_close(torch.cat([sp_res[0][0], sp_res[1][0]], dim=1), rms_t.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(torch.cat([sp_res[0][1], sp_res[1][1]], dim=1), xs_rms_t.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sp_res[0][2], wn_rms_t.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(torch.cat([sp_res[0][3], sp_res[1][3]], dim=1), ln_t.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(torch.cat([sp_res[0][4], sp_res[1][4]], dim=1), xs_ln_t.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sp_res[0][5], wn_ln_t.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(sp_res[0][6], bn_ln_t.grad, rtol=1e-4, atol=1e-4)

    def test_pipeline_gpipe_1f1b_syncbn_and_sharded_checkpoint_parity(self) -> None:
        dist = fire.distributed

        # 1. PipelineStage + ScheduleGPipe & Schedule1F1B (2 stages, 4 microbatches)
        x_t = det_sin([8, 4], 120.0, 0.9)
        y_t = det_sin([8, 3], 121.0, 0.8)
        w0_t = det_sin([6, 4], 122.0, 0.5)
        b0_t = det_sin([6], 123.0, 0.2)
        w1_t = det_sin([3, 6], 124.0, 0.5)
        b1_t = det_sin([3], 125.0, 0.2)

        w0_rt, b0_rt = w0_t.clone().requires_grad_(True), b0_t.clone().requires_grad_(True)
        w1_rt, b1_rt = w1_t.clone().requires_grad_(True), b1_t.clone().requires_grad_(True)
        ref_loss = F.mse_loss(F.linear(F.relu(F.linear(x_t, w0_rt, b0_rt)), w1_rt, b1_rt), y_t, reduction="mean")
        ref_loss.backward()

        class Stage0(fire.nn.Module):
            def __init__(self) -> None:
                self.lin = fire.nn.Linear.from_tensors(
                    fire.from_torch(w0_t, requires_grad=True), fire.from_torch(b0_t, requires_grad=True)
                )

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return fire.relu(self.lin(x))

        class Stage1(fire.nn.Module):
            def __init__(self) -> None:
                self.lin = fire.nn.Linear.from_tensors(
                    fire.from_torch(w1_t, requires_grad=True), fire.from_torch(b1_t, requires_grad=True)
                )

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return self.lin(x)

        for sched_cls in (dist.ScheduleGPipe, dist.Schedule1F1B):
            pgs = dist.init_inproc_groups(2)

            def run_stage(r: int) -> tuple[float | None, torch.Tensor, torch.Tensor]:
                mod = Stage0() if r == 0 else Stage1()
                stage = dist.PipelineStage(r, 2, mod, group=pgs[r])
                sched = sched_cls(stage, 4, loss_fn=lambda p, t: FF.mse_loss(p, t, reduction="mean"))
                out = sched.step(fire.from_torch(x_t) if r == 0 else None, target=fire.from_torch(y_t) if r == 1 else None)
                return (out.loss, mod.lin.weight.grad.to_torch(), mod.lin.bias.grad.to_torch())

            with ThreadPoolExecutor(max_workers=2) as pool:
                s_res = list(pool.map(run_stage, [0, 1]))
            self.assertIsNone(s_res[0][0])
            self.assertAlmostEqual(float(s_res[1][0]), float(ref_loss.item()), places=4)
            torch.testing.assert_close(s_res[0][1], w0_rt.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(s_res[0][2], b0_rt.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(s_res[1][1], w1_rt.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(s_res[1][2], b1_rt.grad, rtol=1e-4, atol=1e-4)

        # 2. SyncBatchNorm exposed on both fire.nn and fire.distributed (uneven rank batch sizes)
        self.assertIs(fire.nn.SyncBatchNorm, dist.SyncBatchNorm)
        x0_t = det_sin([2, 3, 2, 2], 126.0, 1.0)
        x1_t = det_sin([3, 3, 2, 2], 127.0, 1.0)
        x_cat_t = torch.cat([x0_t, x1_t], dim=0).requires_grad_(True)
        w_bn_t = det_sin([3], 128.0, 0.5) + 1.0
        b_bn_t = det_sin([3], 129.0, 0.3)
        w_bn_rt = w_bn_t.clone().requires_grad_(True)
        b_bn_rt = b_bn_t.clone().requires_grad_(True)
        rm_rt = torch.zeros(3)
        rv_rt = torch.ones(3)
        bn_lw = det_sin([5, 3, 2, 2], 77.0, 1.0)
        bn_out_t = F.batch_norm(x_cat_t, rm_rt, rv_rt, w_bn_rt, b_bn_rt, training=True, momentum=0.1, eps=1e-5)
        (bn_out_t * bn_lw).sum().backward()

        pgs_bn = dist.init_inproc_groups(2)
        bn_inputs = [x0_t, x1_t]
        bn_lws = [bn_lw[:2].contiguous(), bn_lw[2:].contiguous()]

        def run_sbn(r: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            sbn = fire.nn.SyncBatchNorm.from_tensors(
                fire.from_torch(w_bn_t, requires_grad=True),
                fire.from_torch(b_bn_t, requires_grad=True),
                fire.zeros([3]),
                fire.ones([3]),
                eps=1e-5,
                momentum=0.1,
                process_group=pgs_bn[r],
            )
            xr = fire.from_torch(bn_inputs[r], requires_grad=True)
            yr = sbn(xr)
            fire.sum(yr * fire.from_torch(bn_lws[r])).backward()
            return (
                yr.to_torch(), xr.grad.to_torch(), sbn.weight.grad.to_torch(), sbn.bias.grad.to_torch(),
                sbn.running_mean.to_torch(), sbn.running_var.to_torch(),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            bn_res = list(pool.map(run_sbn, [0, 1]))
        torch.testing.assert_close(torch.cat([bn_res[0][0], bn_res[1][0]], dim=0), bn_out_t.detach(), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(torch.cat([bn_res[0][1], bn_res[1][1]], dim=0), x_cat_t.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bn_res[0][2] + bn_res[1][2], w_bn_rt.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bn_res[0][3] + bn_res[1][3], b_bn_rt.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bn_res[0][4], rm_rt, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(bn_res[0][5], rv_rt, rtol=1e-4, atol=1e-4)

        # 3. Sharded checkpoint save / load / consolidate roundtrip
        ckpt_mod = fire.distributed.checkpoint
        self.assertIs(ckpt_mod.save_sharded_checkpoint, dist.save_sharded_checkpoint)
        w_a_t = det_sin([4, 3], 130.0, 1.0)
        w_b_t = det_sin([3, 4], 131.0, 1.0)
        pgs_ck = dist.init_inproc_groups(2)
        with tempfile.TemporaryDirectory(prefix="fire_py_sharded_ckpt_") as tmpdir:
            shard_dir = Path(tmpdir) / "shards"
            out_file = Path(tmpdir) / "consolidated.safetensors"

            def run_ckpt(r: int) -> dict[str, torch.Tensor]:
                local_sd = (
                    {"w_a": fire.from_torch(w_a_t)} if r == 0 else {"w_b": fire.from_torch(w_b_t)}
                )
                ckpt_mod.save_sharded_checkpoint(shard_dir, local_sd, group=pgs_ck[r])
                loaded = ckpt_mod.load_sharded_checkpoint(shard_dir, group=pgs_ck[r])
                return {k: v.to_torch() for k, v in loaded.items()}

            with ThreadPoolExecutor(max_workers=2) as pool:
                loaded_ranks = list(pool.map(run_ckpt, [0, 1]))
            torch.testing.assert_close(loaded_ranks[0]["w_a"], w_a_t, rtol=0.0, atol=0.0)
            torch.testing.assert_close(loaded_ranks[1]["w_b"], w_b_t, rtol=0.0, atol=0.0)

            consolidated = ckpt_mod.consolidate_sharded_checkpoint(shard_dir, out_file)
            self.assertTrue(out_file.exists())
            torch.testing.assert_close(consolidated["w_a"].to_torch(), w_a_t, rtol=0.0, atol=0.0)
            torch.testing.assert_close(consolidated["w_b"].to_torch(), w_b_t, rtol=0.0, atol=0.0)

    # ------------------------------------------------------------------
    # Group 18: Grid Sample, Metric/NLL Losses, 1D/3D Pool & Unpool,
    #           3D Norms, LRN, ChannelShuffle, Dropouts, Structural, RNN & Prune
    # ------------------------------------------------------------------

    def test_affine_grid_and_grid_sample_4d_5d_parity(self) -> None:
        # 1. 4D & 5D affine_grid (align_corners=False/True + grad_theta)
        theta2d_t = torch.tensor(
            [[[0.9, -0.15, 0.08], [0.12, 0.85, -0.05]], [[1.05, 0.05, -0.04], [-0.08, 0.92, 0.06]]],
            dtype=torch.float32,
        )
        for ac in (False, True):
            th_rt = theta2d_t.clone().requires_grad_(True)
            g_t = F.affine_grid(th_rt, [2, 3, 4, 5], align_corners=ac)
            w_loss_t(g_t).backward()

            th_rf = fire.from_torch(theta2d_t, requires_grad=True)
            g_f = FF.affine_grid(th_rf, [2, 3, 4, 5], align_corners=ac)
            w_loss_f(g_f).backward()
            self._close(g_f, g_t, tol=1e-4)
            self._close(th_rf.grad, th_rt.grad, tol=1e-4)

        theta3d_t = torch.tensor(
            [[[0.9, 0.05, -0.02, 0.04], [-0.04, 0.95, 0.03, -0.03], [0.02, -0.05, 0.88, 0.02]]],
            dtype=torch.float32,
        )
        for ac in (False, True):
            th_rt = theta3d_t.clone().requires_grad_(True)
            g_t = F.affine_grid(th_rt, [1, 2, 3, 4, 4], align_corners=ac)
            w_loss_t(g_t).backward()

            th_rf = fire.from_torch(theta3d_t, requires_grad=True)
            g_f = FF.affine_grid(th_rf, [1, 2, 3, 4, 4], align_corners=ac)
            w_loss_f(g_f).backward()
            self._close(g_f, g_t, tol=1e-4)
            self._close(th_rf.grad, th_rt.grad, tol=1e-4)

        # 2. 4D grid_sample (bilinear/nearest/bicubic x zeros/border/reflection x align_corners)
        img4_t = det_sin([2, 3, 4, 5], 140.0, 1.0)
        grid4_t = det_sin([2, 3, 4, 2], 141.0, 1.15)
        for mode, pad_mode, ac in (
            ("bilinear", "zeros", False),
            ("bilinear", "border", True),
            ("bilinear", "reflection", False),
            ("nearest", "zeros", False),
            ("nearest", "border", True),
            ("bicubic", "zeros", False),
            ("bicubic", "reflection", True),
        ):
            i_rt = img4_t.clone().requires_grad_(True)
            g_rt = grid4_t.clone().requires_grad_(True)
            o_t = F.grid_sample(i_rt, g_rt, mode=mode, padding_mode=pad_mode, align_corners=ac)
            w_loss_t(o_t).backward()

            i_rf = fire.from_torch(img4_t, requires_grad=True)
            g_rf = fire.from_torch(grid4_t, requires_grad=True)
            o_f = FF.grid_sample(i_rf, g_rf, mode=mode, padding_mode=pad_mode, align_corners=ac)
            w_loss_f(o_f).backward()
            self._close(o_f, o_t, tol=1e-4)
            self._close(i_rf.grad, i_rt.grad, tol=1e-4)
            self._close(g_rf.grad, g_rt.grad, tol=1e-4)

        # 3. 5D grid_sample (bilinear/nearest x zeros/border/reflection) + 5D bicubic error
        vol5_t = det_sin([1, 2, 3, 4, 4], 142.0, 1.0)
        grid5_t = det_sin([1, 2, 3, 3, 3], 143.0, 1.1)
        for mode, pad_mode, ac in (
            ("bilinear", "zeros", False),
            ("bilinear", "border", True),
            ("bilinear", "reflection", False),
            ("nearest", "zeros", True),
        ):
            v_rt = vol5_t.clone().requires_grad_(True)
            g_rt = grid5_t.clone().requires_grad_(True)
            o_t = F.grid_sample(v_rt, g_rt, mode=mode, padding_mode=pad_mode, align_corners=ac)
            w_loss_t(o_t).backward()

            v_rf = fire.from_torch(vol5_t, requires_grad=True)
            g_rf = fire.from_torch(grid5_t, requires_grad=True)
            o_f = FF.grid_sample(v_rf, g_rf, mode=mode, padding_mode=pad_mode, align_corners=ac)
            w_loss_f(o_f).backward()
            self._close(o_f, o_t, tol=1e-4)
            self._close(v_rf.grad, v_rt.grad, tol=1e-4)
            self._close(g_rf.grad, g_rt.grad, tol=1e-4)

        with self.assertRaises(FireError) as ctx:
            FF.grid_sample(fire.from_torch(vol5_t), fire.from_torch(grid5_t), mode="bicubic")
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    def test_metric_ranking_and_nll_losses_parity(self) -> None:
        a_t = det_sin([4, 5], 150.0, 1.0)
        p_t = det_sin([4, 5], 151.0, 1.0)
        n_t = det_sin([4, 5], 152.0, 1.0)

        # 1. cosine_similarity / CosineSimilarity
        a_rt, p_rt = a_t.clone().requires_grad_(True), p_t.clone().requires_grad_(True)
        cs_t = F.cosine_similarity(a_rt, p_rt, dim=1, eps=1e-8)
        w_loss_t(cs_t).backward()
        a_rf, p_rf = fire.from_torch(a_t, requires_grad=True), fire.from_torch(p_t, requires_grad=True)
        cs_f = FF.cosine_similarity(a_rf, p_rf, dim=1, eps=1e-8)
        w_loss_f(cs_f).backward()
        self._close(cs_f, cs_t, tol=1e-4)
        self._close(a_rf.grad, a_rt.grad, tol=1e-4)
        self._close(p_rf.grad, p_rt.grad, tol=1e-4)
        self._close(fire.nn.CosineSimilarity(dim=1, eps=1e-8)(fire.from_torch(a_t), fire.from_torch(p_t)), cs_t, tol=1e-4)

        # 2. pairwise_distance / PairwiseDistance
        for p_val, keepdim in ((2.0, False), (1.5, True)):
            a_rt, p_rt = a_t.clone().requires_grad_(True), p_t.clone().requires_grad_(True)
            pd_t = F.pairwise_distance(a_rt, p_rt, p=p_val, eps=1e-6, keepdim=keepdim)
            w_loss_t(pd_t).backward()
            a_rf, p_rf = fire.from_torch(a_t, requires_grad=True), fire.from_torch(p_t, requires_grad=True)
            pd_f = fire.nn.PairwiseDistance(p=p_val, eps=1e-6, keepdim=keepdim)(a_rf, p_rf)
            w_loss_f(pd_f).backward()
            self._close(pd_f, pd_t, tol=1e-4)
            self._close(a_rf.grad, a_rt.grad, tol=1e-4)
            self._close(p_rf.grad, p_rt.grad, tol=1e-4)

        # 3. triplet_margin_loss / TripletMarginLoss (swap=False & True)
        for swap, red in ((False, "mean"), (True, "sum")):
            a_rt, p_rt, n_rt = a_t.clone().requires_grad_(True), p_t.clone().requires_grad_(True), n_t.clone().requires_grad_(True)
            tm_t = F.triplet_margin_loss(a_rt, p_rt, n_rt, margin=1.0, p=2.0, eps=1e-6, swap=swap, reduction=red)
            tm_t.backward()
            a_rf = fire.from_torch(a_t, requires_grad=True)
            p_rf = fire.from_torch(p_t, requires_grad=True)
            n_rf = fire.from_torch(n_t, requires_grad=True)
            tm_f = fire.nn.TripletMarginLoss(margin=1.0, p=2.0, eps=1e-6, swap=swap, reduction=red)(a_rf, p_rf, n_rf)
            tm_f.backward()
            self._close(tm_f, tm_t, tol=1e-4)
            self._close(a_rf.grad, a_rt.grad, tol=1e-4)
            self._close(p_rf.grad, p_rt.grad, tol=1e-4)
            self._close(n_rf.grad, n_rt.grad, tol=1e-4)

        # 4. margin_ranking_loss / MarginRankingLoss
        x1_t = det_sin([6], 153.0, 1.0)
        x2_t = det_sin([6], 154.0, 1.0)
        y_sign_t = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
        x1_rt, x2_rt = x1_t.clone().requires_grad_(True), x2_t.clone().requires_grad_(True)
        mr_t = F.margin_ranking_loss(x1_rt, x2_rt, y_sign_t, margin=0.5, reduction="mean")
        mr_t.backward()
        x1_rf, x2_rf = fire.from_torch(x1_t, requires_grad=True), fire.from_torch(x2_t, requires_grad=True)
        mr_f = fire.nn.MarginRankingLoss(margin=0.5, reduction="mean")(x1_rf, x2_rf, fire.from_torch(y_sign_t))
        mr_f.backward()
        self._close(mr_f, mr_t, tol=1e-4)
        self._close(x1_rf.grad, x1_rt.grad, tol=1e-4)
        self._close(x2_rf.grad, x2_rt.grad, tol=1e-4)

        # 5. hinge_embedding_loss / HingeEmbeddingLoss
        x1_rt = x1_t.clone().requires_grad_(True)
        he_t = F.hinge_embedding_loss(x1_rt, y_sign_t, margin=1.2, reduction="mean")
        he_t.backward()
        x1_rf = fire.from_torch(x1_t, requires_grad=True)
        he_f = fire.nn.HingeEmbeddingLoss(margin=1.2, reduction="mean")(x1_rf, fire.from_torch(y_sign_t))
        he_f.backward()
        self._close(he_f, he_t, tol=1e-4)
        self._close(x1_rf.grad, x1_rt.grad, tol=1e-4)

        # 6. poisson_nll_loss / PoissonNLLLoss (log_input=True/False, full=True/False)
        tgt_pos_t = det_sin([3, 4], 155.0, 1.5).abs() + 0.2
        for log_in, full in ((True, False), (True, True), (False, True)):
            inp_t = det_sin([3, 4], 156.0, 0.8) if log_in else (det_sin([3, 4], 156.0, 0.8).abs() + 0.3)
            i_rt = inp_t.clone().requires_grad_(True)
            pl_t = F.poisson_nll_loss(i_rt, tgt_pos_t, log_input=log_in, full=full, eps=1e-8, reduction="mean")
            pl_t.backward()
            i_rf = fire.from_torch(inp_t, requires_grad=True)
            pl_f = fire.nn.PoissonNLLLoss(log_input=log_in, full=full, eps=1e-8, reduction="mean")(
                i_rf, fire.from_torch(tgt_pos_t)
            )
            pl_f.backward()
            self._close(pl_f, pl_t, tol=1e-4)
            self._close(i_rf.grad, i_rt.grad, tol=1e-4)

        # 7. gaussian_nll_loss / GaussianNLLLoss (full=False/True + negative var error)
        g_in_t = det_sin([3, 4], 157.0, 1.0)
        g_tgt_t = det_sin([3, 4], 158.0, 1.0)
        g_var_t = det_sin([3, 4], 159.0, 0.6).abs() + 0.2
        for full in (False, True):
            i_rt, v_rt = g_in_t.clone().requires_grad_(True), g_var_t.clone().requires_grad_(True)
            gl_t = F.gaussian_nll_loss(i_rt, g_tgt_t, v_rt, full=full, eps=1e-6, reduction="mean")
            gl_t.backward()
            i_rf, v_rf = fire.from_torch(g_in_t, requires_grad=True), fire.from_torch(g_var_t, requires_grad=True)
            gl_f = fire.nn.GaussianNLLLoss(full=full, eps=1e-6, reduction="mean")(i_rf, fire.from_torch(g_tgt_t), v_rf)
            gl_f.backward()
            self._close(gl_f, gl_t, tol=1e-4)
            self._close(i_rf.grad, i_rt.grad, tol=1e-4)
            self._close(v_rf.grad, v_rt.grad, tol=1e-4)

        with self.assertRaises(FireError) as ctx:
            FF.gaussian_nll_loss(
                fire.from_torch(g_in_t), fire.from_torch(g_tgt_t), fire.from_torch(-g_var_t)
            )
        self.assertEqual(ctx.exception.code, "INVALID_ARGUMENT")

    def test_pooling_1d_3d_and_max_unpool2d_parity(self) -> None:
        # 1D pooling (functional + modules)
        x1_t = det_sin([2, 3, 9], 160.0, 1.2)
        for name, t_fn, f_fn in (
            (
                "max_pool1d",
                lambda x: F.max_pool1d(x, kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False),
                lambda x: fire.nn.MaxPool1d(3, stride=2, padding=1)(x),
            ),
            (
                "avg_pool1d",
                lambda x: F.avg_pool1d(x, kernel_size=3, stride=2, padding=1, ceil_mode=False, count_include_pad=False),
                lambda x: fire.nn.AvgPool1d(3, stride=2, padding=1, count_include_pad=False)(x),
            ),
            (
                "adaptive_avg_pool1d",
                lambda x: F.adaptive_avg_pool1d(x, 4),
                lambda x: fire.nn.AdaptiveAvgPool1d(4)(x),
            ),
            (
                "adaptive_max_pool1d",
                lambda x: F.adaptive_max_pool1d(x, 4, return_indices=True)[0],
                lambda x: fire.nn.AdaptiveMaxPool1d(4, return_indices=True)(x)[0],
            ),
        ):
            xt = x1_t.clone().requires_grad_(True)
            yt = t_fn(xt)
            w_loss_t(yt).backward()
            xf = fire.from_torch(x1_t, requires_grad=True)
            yf = f_fn(xf)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=1e-4)
            self._close(xf.grad, xt.grad, tol=1e-4)

        # 3D pooling (functional + modules)
        x3_t = det_sin([1, 2, 4, 5, 5], 161.0, 1.1)
        for name, t_fn, f_fn in (
            (
                "max_pool3d",
                lambda x: F.max_pool3d(x, kernel_size=2, stride=2, padding=0, return_indices=True)[0],
                lambda x: fire.nn.MaxPool3d(2, stride=2, return_indices=True)(x)[0],
            ),
            (
                "avg_pool3d",
                lambda x: F.avg_pool3d(x, kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 1, 1), count_include_pad=False),
                lambda x: fire.nn.AvgPool3d((2, 2, 2), stride=(2, 2, 2), padding=(0, 1, 1), count_include_pad=False)(x),
            ),
            (
                "adaptive_avg_pool3d",
                lambda x: F.adaptive_avg_pool3d(x, (2, 3, 2)),
                lambda x: fire.nn.AdaptiveAvgPool3d((2, 3, 2))(x),
            ),
            (
                "adaptive_max_pool3d",
                lambda x: F.adaptive_max_pool3d(x, (2, 3, 2), return_indices=True)[0],
                lambda x: fire.nn.AdaptiveMaxPool3d((2, 3, 2), return_indices=True)(x)[0],
            ),
        ):
            xt = x3_t.clone().requires_grad_(True)
            yt = t_fn(xt)
            w_loss_t(yt).backward()
            xf = fire.from_torch(x3_t, requires_grad=True)
            yf = f_fn(xf)
            w_loss_f(yf).backward()
            self._close(yf, yt, tol=1e-4)
            self._close(xf.grad, xt.grad, tol=1e-4)

        # MaxUnpool2d (functional + module, chained after max_pool2d(return_indices=True))
        x2_t = det_sin([2, 2, 5, 5], 162.0, 1.3)
        xt = x2_t.clone().requires_grad_(True)
        pv_t, pi_t = F.max_pool2d(xt, kernel_size=2, stride=2, return_indices=True)
        unp_t = F.max_unpool2d(pv_t, pi_t, kernel_size=2, stride=2, output_size=xt.size())
        w_loss_t(unp_t).backward()

        xf = fire.from_torch(x2_t, requires_grad=True)
        pv_f, pi_f = FF.max_pool2d(xf, 2, 2, 0, return_indices=True)
        unp_f = fire.nn.MaxUnpool2d(2, stride=2)(pv_f, pi_f, output_size=xf.shape)
        w_loss_f(unp_f).backward()
        self._close(unp_f, unp_t, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)
        self._close(FF.max_unpool2d(pv_f, pi_f, 2, stride=2, output_size=xf.shape), unp_t, tol=1e-4)

    def test_norms_3d_lrn_shuffle_dropouts_and_structural_modules_parity(self) -> None:
        # 1. BatchNorm3d (train + eval + running stats + grads)
        x5_t = det_sin([2, 3, 2, 3, 3], 170.0, 1.1)
        w_t = det_sin([3], 171.0, 0.5) + 1.0
        b_t = det_sin([3], 172.0, 0.3)

        bn3_t = torch.nn.BatchNorm3d(3, eps=1e-5, momentum=0.1)
        bn3_f = fire.nn.BatchNorm3d(3, eps=1e-5, momentum=0.1)
        with torch.no_grad():
            bn3_t.weight.copy_(w_t)
            bn3_t.bias.copy_(b_t)
        copy_param(bn3_f.weight, w_t)
        copy_param(bn3_f.bias, b_t)

        xt = x5_t.clone().requires_grad_(True)
        yt = bn3_t(xt)
        w_loss_t(yt).backward()
        xf = fire.from_torch(x5_t, requires_grad=True)
        yf = bn3_f(xf)
        w_loss_f(yf).backward()
        self._close(yf, yt, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)
        self._close(bn3_f.weight.grad, bn3_t.weight.grad, tol=1e-4)
        self._close(bn3_f.bias.grad, bn3_t.bias.grad, tol=1e-4)
        self._close(bn3_f.running_mean, bn3_t.running_mean, tol=1e-4)
        self._close(bn3_f.running_var, bn3_t.running_var, tol=1e-4)

        bn3_t.eval()
        bn3_f.eval()
        self._close(bn3_f(fire.from_torch(x5_t)), bn3_t(x5_t), tol=1e-4)

        # 2. InstanceNorm3d (affine=True)
        in3_t = torch.nn.InstanceNorm3d(3, eps=1e-5, affine=True)
        in3_f = fire.nn.InstanceNorm3d(3, eps=1e-5, affine=True)
        with torch.no_grad():
            in3_t.weight.copy_(w_t)
            in3_t.bias.copy_(b_t)
        copy_param(in3_f.weight, w_t)
        copy_param(in3_f.bias, b_t)
        xt = x5_t.clone().requires_grad_(True)
        yt = in3_t(xt)
        w_loss_t(yt).backward()
        xf = fire.from_torch(x5_t, requires_grad=True)
        yf = in3_f(xf)
        w_loss_f(yf).backward()
        self._close(yf, yt, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)
        self._close(in3_f.weight.grad, in3_t.weight.grad, tol=1e-4)
        self._close(in3_f.bias.grad, in3_t.bias.grad, tol=1e-4)

        # 3. LocalResponseNorm
        x4_t = det_sin([2, 6, 3, 3], 173.0, 1.2)
        xt = x4_t.clone().requires_grad_(True)
        yt = torch.nn.LocalResponseNorm(size=3, alpha=1e-3, beta=0.75, k=1.5)(xt)
        w_loss_t(yt).backward()
        xf = fire.from_torch(x4_t, requires_grad=True)
        yf = fire.nn.LocalResponseNorm(size=3, alpha=1e-3, beta=0.75, k=1.5)(xf)
        w_loss_f(yf).backward()
        self._close(yf, yt, tol=1e-4)
        self._close(xf.grad, xt.grad, tol=1e-4)

        # 4. ChannelShuffle (+ invalid groups error)
        xt = x4_t.clone().requires_grad_(True)
        yt = torch.nn.ChannelShuffle(groups=3)(xt)
        w_loss_t(yt).backward()
        xf = fire.from_torch(x4_t, requires_grad=True)
        yf = fire.nn.ChannelShuffle(groups=3)(xf)
        w_loss_f(yf).backward()
        self._close(yf, yt, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)
        with self.assertRaises(FireError):
            FF.channel_shuffle(fire.from_torch(x4_t), 4)

        # 5. Dropout1d / Dropout2d / Dropout3d / AlphaDropout
        for mod, shape in (
            (fire.nn.Dropout1d(p=0.5, seed=7), [2, 8, 5]),
            (fire.nn.Dropout2d(p=0.5, seed=8), [2, 8, 3, 3]),
            (fire.nn.Dropout3d(p=0.5, seed=9), [2, 8, 2, 2, 2]),
        ):
            inp_t = torch.ones(shape, dtype=torch.float32)
            mod.eval()
            self._close(mod(fire.from_torch(inp_t)), inp_t, tol=0.0)
            mod.train()
            xf = fire.from_torch(inp_t, requires_grad=True)
            yf = mod(xf)
            w_loss_f(yf).backward()
            y_np = yf.to_torch()
            # Every channel slice is either all 0.0 or all 2.0 (1/(1-0.5))
            flat_ch = y_np.reshape(shape[0] * shape[1], -1)
            for row in flat_ch:
                self.assertTrue(bool(torch.allclose(row, torch.zeros_like(row)) or torch.allclose(row, torch.full_like(row, 2.0))))
            self.assertIsNotNone(xf.grad)

        ad = fire.nn.AlphaDropout(p=0.25, seed=11)
        ax_t = det_sin([8, 32], 174.0, 1.0)
        ad.eval()
        self._close(ad(fire.from_torch(ax_t)), ax_t, tol=0.0)
        ad.train()
        ax_f = fire.from_torch(ax_t, requires_grad=True)
        ay_f = ad(ax_f)
        w_loss_f(ay_f).backward()
        self.assertTrue(bool(torch.isfinite(ay_f.to_torch()).all()))
        self.assertTrue(bool(torch.isfinite(ax_f.grad.to_torch()).all()))

        # 6. Bilinear, Flatten, Unflatten, Identity
        bx1_t = det_sin([3, 4], 175.0, 0.9)
        bx2_t = det_sin([3, 5], 176.0, 0.8)
        bw_t = det_sin([6, 4, 5], 177.0, 0.4)
        bb_t = det_sin([6], 178.0, 0.3)

        b1_rt, b2_rt = bx1_t.clone().requires_grad_(True), bx2_t.clone().requires_grad_(True)
        bl_t = torch.nn.Bilinear(4, 5, 6)
        with torch.no_grad():
            bl_t.weight.copy_(bw_t)
            bl_t.bias.copy_(bb_t)
        bo_t = bl_t(b1_rt, b2_rt)
        w_loss_t(bo_t).backward()

        bl_f = fire.nn.Bilinear.from_tensors(
            fire.from_torch(bw_t, requires_grad=True), fire.from_torch(bb_t, requires_grad=True)
        )
        b1_rf, b2_rf = fire.from_torch(bx1_t, requires_grad=True), fire.from_torch(bx2_t, requires_grad=True)
        bo_f = bl_f(b1_rf, b2_rf)
        w_loss_f(bo_f).backward()
        self._close(bo_f, bo_t, tol=1e-4)
        self._close(b1_rf.grad, b1_rt.grad, tol=1e-4)
        self._close(b2_rf.grad, b2_rt.grad, tol=1e-4)
        self._close(bl_f.weight.grad, bl_t.weight.grad, tol=1e-4)
        self._close(bl_f.bias.grad, bl_t.bias.grad, tol=1e-4)

        fl_in_t = det_sin([2, 3, 4, 5], 179.0, 1.0)
        fl_t = torch.nn.Flatten(1, 2)(fl_in_t)
        fl_f = fire.nn.Flatten(1, 2)(fire.from_torch(fl_in_t))
        self._close(fl_f, fl_t, tol=0.0)
        unfl_t = torch.nn.Unflatten(1, (3, -1))(fl_t)
        unfl_f = fire.nn.Unflatten(1, (3, -1))(fl_f)
        self._close(unfl_f, unfl_t, tol=0.0)
        self._close(fire.nn.Identity(42, unused=True)(fire.from_torch(fl_in_t)), fl_in_t, tol=0.0)

    def test_packed_sequence_rnn_lstm_gru_and_prune_parity(self) -> None:
        rnn_u = fire.nn.utils.rnn
        prune_u = fire.nn.utils.prune

        # 1. pad_sequence / pack_padded_sequence / pad_packed_sequence
        seqs_t = [det_sin([2, 4], 180.0, 0.9), det_sin([4, 4], 181.0, 0.9), det_sin([3, 4], 182.0, 0.9)]
        lens = [2, 4, 3]
        for batch_first in (True, False):
            pad_t = torch.nn.utils.rnn.pad_sequence(seqs_t, batch_first=batch_first, padding_value=-1.0)
            pad_f = rnn_u.pad_sequence([fire.from_torch(s) for s in seqs_t], batch_first=batch_first, padding_value=-1.0)
            self._close(pad_f, pad_t, tol=1e-5)

            pk_t = torch.nn.utils.rnn.pack_padded_sequence(pad_t, lens, batch_first=batch_first, enforce_sorted=False)
            pk_f = rnn_u.pack_padded_sequence(pad_f, lens, batch_first=batch_first, enforce_sorted=False)
            self._close(pk_f.data, pk_t.data, tol=1e-5)
            self.assertEqual(pk_f.batch_sizes, [int(v) for v in pk_t.batch_sizes.tolist()])

            up_t, ul_t = torch.nn.utils.rnn.pad_packed_sequence(
                pk_t, batch_first=batch_first, padding_value=-1.0, total_length=5
            )
            up_f, ul_f = rnn_u.pad_packed_sequence(
                pk_f, batch_first=batch_first, padding_value=-1.0, total_length=5
            )
            self._close(up_f, up_t, tol=1e-5)
            self.assertEqual(ul_f, [int(v) for v in ul_t.tolist()])

        # 2. Packed RNN, LSTM, GRU forward & backward (unsorted + bidirectional)
        pad_bf_t = torch.nn.utils.rnn.pad_sequence(seqs_t, batch_first=True, padding_value=0.0)
        for cls_t, cls_f, is_lstm, bidir in (
            (torch.nn.RNN, fire.nn.RNN, False, False),
            (torch.nn.LSTM, fire.nn.LSTM, True, True),
            (torch.nn.GRU, fire.nn.GRU, False, False),
        ):
            mt = cls_t(4, 5, num_layers=1, batch_first=True, bidirectional=bidir)
            mf = cls_f(4, 5, num_layers=1, batch_first=True, bidirectional=bidir)
            for pname, p_t in mt.named_parameters():
                copy_param(getattr(mf, pname), p_t)

            x_rt = pad_bf_t.clone().requires_grad_(True)
            pk_t = torch.nn.utils.rnn.pack_padded_sequence(x_rt, lens, batch_first=True, enforce_sorted=False)
            out_pk_t, st_t = mt(pk_t)
            out_pad_t, _ = torch.nn.utils.rnn.pad_packed_sequence(out_pk_t, batch_first=True)
            h_t = st_t[0] if is_lstm else st_t
            loss_t = w_loss_t(out_pad_t) + (h_t * det_sin(h_t.shape, 78.0, 1.0)).sum()
            if is_lstm:
                loss_t = loss_t + (st_t[1] * det_sin(st_t[1].shape, 79.0, 1.0)).sum()
            loss_t.backward()

            x_rf = fire.from_torch(pad_bf_t, requires_grad=True)
            pk_f = rnn_u.pack_padded_sequence(x_rf, lens, batch_first=True, enforce_sorted=False)
            out_pk_f, st_f = mf(pk_f)
            out_pad_f, _ = rnn_u.pad_packed_sequence(out_pk_f, batch_first=True)
            h_f = st_f[0] if is_lstm else st_f
            loss_f = w_loss_f(out_pad_f) + fire.sum(h_f * fire.from_torch(det_sin(h_f.shape, 78.0, 1.0)))
            if is_lstm:
                loss_f = loss_f + fire.sum(st_f[1] * fire.from_torch(det_sin(st_f[1].shape, 79.0, 1.0)))
            loss_f.backward()

            self._close(out_pad_f, out_pad_t, tol=1e-4)
            self._close(h_f, h_t, tol=1e-4)
            if is_lstm:
                self._close(st_f[1], st_t[1], tol=1e-4)
            self._close(x_rf.grad, x_rt.grad, tol=1e-4)
            for pname, p_t in mt.named_parameters():
                self._close(getattr(mf, pname).grad, p_t.grad, tol=1e-4)

        # 3. Pruning: l1_unstructured, ln_structured, random_unstructured & remove
        w_pr_t = torch.tensor(
            [[0.10, -0.95, 0.45, -0.22], [0.85, -0.05, 0.62, -0.33], [-0.71, 0.18, -0.02, 0.54]],
            dtype=torch.float32,
        )
        b_pr_t = det_sin([3], 185.0, 0.2)
        x_pr_t = det_sin([2, 4], 186.0, 0.8)

        # l1_unstructured
        lin_t = torch.nn.Linear(4, 3)
        with torch.no_grad():
            lin_t.weight.copy_(w_pr_t)
            lin_t.bias.copy_(b_pr_t)
        torch.nn.utils.prune.l1_unstructured(lin_t, name="weight", amount=0.5)
        lin_f = fire.nn.Linear.from_tensors(
            fire.from_torch(w_pr_t, requires_grad=True), fire.from_torch(b_pr_t, requires_grad=True)
        )
        prune_u.l1_unstructured(lin_f, "weight", 0.5)
        self._close(lin_f.weight_mask, lin_t.weight_mask, tol=0.0)
        self._close(lin_f.weight, lin_t.weight, tol=1e-5)

        out_pt = lin_t(x_pr_t)
        w_loss_t(out_pt).backward()
        out_pf = lin_f(fire.from_torch(x_pr_t))
        w_loss_f(out_pf).backward()
        self._close(out_pf, out_pt, tol=1e-4)
        self._close(lin_f.weight_orig.grad, lin_t.weight_orig.grad, tol=1e-4)

        prune_u.remove(lin_f, "weight")
        self.assertFalse(hasattr(lin_f, "weight_orig"))
        self.assertFalse(hasattr(lin_f, "weight_mask"))
        self._close(lin_f.weight, lin_t.weight.detach(), tol=1e-5)

        # ln_structured (dim=0, n=2)
        lin_st_t = torch.nn.Linear(4, 3)
        with torch.no_grad():
            lin_st_t.weight.copy_(w_pr_t)
        torch.nn.utils.prune.ln_structured(lin_st_t, name="weight", amount=1, n=2, dim=0)
        lin_st_f = fire.nn.Linear.from_tensors(fire.from_torch(w_pr_t, requires_grad=True), None)
        prune_u.ln_structured(lin_st_f, "weight", 1, 2.0, 0)
        self._close(lin_st_f.weight_mask, lin_st_t.weight_mask, tol=0.0)
        self._close(lin_st_f.weight, lin_st_t.weight, tol=1e-5)
        prune_u.remove(lin_st_f, "weight")

        # random_unstructured (seeded deterministic sparsity)
        lin_r1 = fire.nn.Linear.from_tensors(fire.from_torch(w_pr_t, requires_grad=True), None)
        lin_r2 = fire.nn.Linear.from_tensors(fire.from_torch(w_pr_t, requires_grad=True), None)
        prune_u.random_unstructured(lin_r1, "weight", 0.5, seed=42)
        prune_u.random_unstructured(lin_r2, "weight", 0.5, seed=42)
        m1 = lin_r1.weight_mask.to_torch()
        self.assertEqual(int(m1.sum().item()), 6)
        torch.testing.assert_close(m1, lin_r2.weight_mask.to_torch(), rtol=0.0, atol=0.0)
        prune_u.remove(lin_r1, "weight")

    # ------------------------------------------------------------------
    # Wave 9 Structural Gate: <450-line budget + 1-to-1 bidirectional FFI parity
    #                         + canonical sys.modules registrations
    # ------------------------------------------------------------------

    def test_wave9_structural_line_budget_and_full_ffi_symbol_parity(self) -> None:
        fire_pkg_dir = PYTHON_ROOT / "fire"

        # 1. Every python/fire/*.py file must be strictly < 450 lines.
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

        # 2. Exact 1-to-1 bidirectional parity between ALL fire_* symbols bound across
        #    python/fire/_ffi*.py and ALL exported `pub [unsafe] extern "C" fn fire_*`
        #    across crates/fire-ffi/src/*.rs (including macro-expanded optimizer exports).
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
        self.assertGreaterEqual(len(bound_symbols), 560)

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

        # 3. Canonical sys.modules registrations for all Wave 9 namespaces.
        self.assertIs(fire.func, sys.modules["fire.func"])
        self.assertIs(fire.quantization, sys.modules["fire.quantization"])
        self.assertIs(fire.ao.quantization, sys.modules["fire.ao.quantization"])
        self.assertIs(fire.ao.quantization, fire.quantization)
        self.assertIs(fire.nn.utils.rnn, sys.modules["fire.nn.utils.rnn"])
        self.assertIs(fire.nn.utils.prune, sys.modules["fire.nn.utils.prune"])
        self.assertIs(fire.distributed.checkpoint, sys.modules["fire.distributed.checkpoint"])

    # ------------------------------------------------------------------
    # Wave 9 Remediation (A9-C) Regression Suite: All 5 Majors + 7 Minors
    # ------------------------------------------------------------------

    def test_a9c_fsdp_no_sync_exception_reshard_and_unused_param_parity(self) -> None:
        dist = fire.distributed
        w1_t = det_sin([4, 3], 200.0, 0.6)
        b1_t = det_sin([4], 201.0, 0.2)
        w2_t = det_sin([2, 4], 202.0, 0.6)
        b2_t = det_sin([2], 203.0, 0.2)
        x_mb = [[det_sin([2, 3], 204.0 + r * 2 + m, 0.8) for m in range(2)] for r in range(2)]
        y_mb = [[det_sin([2, 2], 210.0 + r * 2 + m, 0.7) for m in range(2)] for r in range(2)]

        # PyTorch reference: gradient accumulation across 2 microbatches over 2 ranks
        ref_fc1, ref_fc2 = torch.nn.Linear(3, 4), torch.nn.Linear(4, 2)
        with torch.no_grad():
            ref_fc1.weight.copy_(w1_t)
            ref_fc1.bias.copy_(b1_t)
            ref_fc2.weight.copy_(w2_t)
            ref_fc2.bias.copy_(b2_t)
        ref_fc1.zero_grad()
        ref_fc2.zero_grad()
        for m in range(2):
            xm = torch.cat([x_mb[0][m], x_mb[1][m]], dim=0)
            ym = torch.cat([y_mb[0][m], y_mb[1][m]], dim=0)
            (F.mse_loss(ref_fc2(F.relu(ref_fc1(xm))), ym, reduction="mean") * 0.5).backward()

        class AccMlp(fire.nn.Module):
            def __init__(self) -> None:
                self.fc1 = fire.nn.Linear.from_tensors(
                    fire.from_torch(w1_t, requires_grad=True), fire.from_torch(b1_t, requires_grad=True)
                )
                self.fc2 = fire.nn.Linear.from_tensors(
                    fire.from_torch(w2_t, requires_grad=True), fire.from_torch(b2_t, requires_grad=True)
                )

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return self.fc2(fire.relu(self.fc1(x)))

        pgs = dist.init_inproc_groups(2)

        def run_accum(r: int) -> dict[str, torch.Tensor]:
            fsdp = dist.FullyShardedDataParallel(AccMlp(), process_group=pgs[r], sharding_strategy="full_shard")
            opt = fire.optim.SGD(fsdp.parameters(), lr=0.1)
            fsdp.zero_grad()
            with fsdp.no_sync():
                l0 = FF.mse_loss(fsdp(fire.from_torch(x_mb[r][0])), fire.from_torch(y_mb[r][0]), reduction="mean") * 0.5
                l0.backward()
            l1 = FF.mse_loss(fsdp(fire.from_torch(x_mb[r][1])), fire.from_torch(y_mb[r][1]), reduction="mean") * 0.5
            l1.backward()
            opt.step()
            return {k: v.to_torch() for k, v in fsdp.full_state_dict().items()}

        with ThreadPoolExecutor(max_workers=2) as pool:
            res = list(pool.map(run_accum, [0, 1]))
        with torch.no_grad():
            ref_w1_after = ref_fc1.weight - 0.1 * ref_fc1.weight.grad
            ref_w2_after = ref_fc2.weight - 0.1 * ref_fc2.weight.grad
        for r in range(2):
            torch.testing.assert_close(res[r]["fc1.weight"], ref_w1_after, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(res[r]["fc2.weight"], ref_w2_after, rtol=1e-4, atol=1e-4)

        # Exception during FULL_SHARD forward reshards cleanly
        class FailingMod(fire.nn.Module):
            def __init__(self) -> None:
                self.lin = fire.nn.Linear.from_tensors(fire.from_torch(w1_t, requires_grad=True), None)

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                _ = x
                raise RuntimeError("boom")

        pg1 = dist.init_inproc_groups(1)[0]
        fsdp_err = dist.FullyShardedDataParallel(FailingMod(), process_group=pg1, sharding_strategy="full_shard")
        with self.assertRaises(RuntimeError):
            fsdp_err(fire.from_torch(x_mb[0][0]))
        self.assertFalse(fsdp_err._is_unsharded)

        # Asymmetric unused parameter across ranks completes without deadlock
        class BranchMod(fire.nn.Module):
            def __init__(self) -> None:
                self.a = fire.nn.Linear.from_tensors(fire.from_torch(w1_t, requires_grad=True), None)
                self.b = fire.nn.Linear.from_tensors(fire.from_torch(w1_t, requires_grad=True), None)

            def forward(self, x: fire.Tensor, use_b: bool) -> fire.Tensor:
                return self.b(x) if use_b else self.a(x)

        pgs_u = dist.init_inproc_groups(2)

        def run_unused(r: int) -> bool:
            fsdp_u = dist.FullyShardedDataParallel(BranchMod(), process_group=pgs_u[r], sharding_strategy="full_shard")
            out = fsdp_u(fire.from_torch(x_mb[r][0]), r == 1)
            fire.sum(out * out).backward()
            return all(p.grad is not None for p in fsdp_u.parameters())

        with ThreadPoolExecutor(max_workers=2) as pool:
            u_res = list(pool.map(run_unused, [0, 1]))
        self.assertEqual(u_res, [True, True])

    def test_a9c_pruning_state_dict_exclusion_and_iterative_parity(self) -> None:
        prune_u = fire.nn.utils.prune
        w8_t = torch.tensor([[0.1, -0.8, 0.3, -0.5], [0.9, -0.2, 0.6, -0.4]], dtype=torch.float32)
        b8_t = torch.tensor([0.1, -0.2], dtype=torch.float32)

        lin_t = torch.nn.Linear(4, 2)
        with torch.no_grad():
            lin_t.weight.copy_(w8_t)
            lin_t.bias.copy_(b8_t)
        lin_f = fire.nn.Linear.from_tensors(
            fire.from_torch(w8_t, requires_grad=True), fire.from_torch(b8_t, requires_grad=True)
        )

        # Iterative 0.5 + 0.5 pruning on 8-element weight -> mask.sum() == 2.0 matching PyTorch
        torch.nn.utils.prune.l1_unstructured(lin_t, "weight", 0.5)
        torch.nn.utils.prune.l1_unstructured(lin_t, "weight", 0.5)
        prune_u.l1_unstructured(lin_f, "weight", 0.5)
        prune_u.l1_unstructured(lin_f, "weight", 0.5)

        p_names = [n for n, _ in lin_f.named_parameters()]
        sd_keys = set(lin_f.state_dict().keys())
        self.assertIn("weight_orig", p_names)
        self.assertNotIn("weight", p_names)
        self.assertEqual(sd_keys, {"weight_orig", "weight_mask", "bias"})
        self.assertAlmostEqual(float(fire.sum(lin_f.weight_mask).item()), 2.0, places=5)
        self._close(lin_f.weight_mask, lin_t.weight_mask, tol=0.0)
        self._close(lin_f.weight, lin_t.weight, tol=1e-5)

        # Module.to() updates weight_orig, weight_mask, and recomputed weight
        lin_f.to("cpu")
        self.assertEqual(lin_f.weight.device, "cpu")
        if fire.igpu_is_available():
            lin_f.to("igpu")
            self.assertEqual(lin_f.weight.device, "igpu")
            self.assertEqual(lin_f.weight_orig.device, "igpu")
            self.assertEqual(lin_f.weight_mask.device, "igpu")
            lin_f.to("cpu")

        prune_u.remove(lin_f, "weight")
        self.assertIn("weight", [n for n, _ in lin_f.named_parameters()])
        self.assertEqual(set(lin_f.state_dict().keys()), {"weight", "bias"})

        # Iterative ln_structured (4 rows, 0.5 then 0.5 -> 1 active row) & random_unstructured (8 -> 4 -> 2)
        w4_t = torch.tensor(
            [[0.1, 0.1], [0.5, 0.5], [1.0, 1.0], [2.0, 2.0]], dtype=torch.float32
        )
        ls_t = torch.nn.Linear(2, 4, bias=False)
        with torch.no_grad():
            ls_t.weight.copy_(w4_t)
        torch.nn.utils.prune.ln_structured(ls_t, "weight", 0.5, n=2, dim=0)
        torch.nn.utils.prune.ln_structured(ls_t, "weight", 0.5, n=2, dim=0)
        ls_f = fire.nn.Linear.from_tensors(fire.from_torch(w4_t, requires_grad=True), None)
        prune_u.ln_structured(ls_f, "weight", 0.5, 2.0, 0)
        prune_u.ln_structured(ls_f, "weight", 0.5, 2.0, 0)
        self._close(ls_f.weight_mask, ls_t.weight_mask, tol=0.0)
        self.assertAlmostEqual(float(fire.sum(ls_f.weight_mask).item()), 2.0, places=5)

        lr_f = fire.nn.Linear.from_tensors(fire.from_torch(w8_t, requires_grad=True), None)
        prune_u.random_unstructured(lr_f, "weight", 0.5, seed=7)
        prune_u.random_unstructured(lr_f, "weight", 0.5, seed=9)
        self.assertAlmostEqual(float(fire.sum(lr_f.weight_mask).item()), 2.0, places=5)

    def test_a9c_quant_peft_inplace_to_and_validation(self) -> None:
        fq = fire.quantization
        x_t = det_sin([2, 8], 220.0, 0.8)
        w_t = det_sin([4, 8], 221.0, 0.7)
        b_t = det_sin([4], 222.0, 0.2)

        q4 = fq.Int4Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t), group_size=4)
        nf4 = fq.Nf4Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t), block_size=4)
        lora_fp = fq.LoRALinear(fire.nn.Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t)), rank=2, alpha=2.0)
        lora_q4 = fq.LoRALinear(fq.Int4Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t), group_size=4), rank=2, alpha=2.0)
        dora = fq.DoRALinear(fire.nn.Linear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t)), rank=2, alpha=2.0)
        dyn = fq.DynamicQuantizedLinear.from_tensors(fire.from_torch(w_t), fire.from_torch(b_t))

        layers = [q4, nf4, lora_fp, lora_q4, dora, dyn]
        cpu_refs = [m(fire.from_torch(x_t)).to_torch() for m in layers]
        seq = fire.nn.Sequential(*layers)
        self.assertIs(seq.to("cpu"), seq)
        for m, ref in zip(layers, cpu_refs):
            self.assertIs(m.to("cpu"), m)
            self._close(m(fire.from_torch(x_t)), ref, tol=1e-5)

        if fire.igpu_is_available():
            self.assertIs(seq.to("igpu"), seq)
            self.assertEqual(q4.device, "igpu")
            self.assertEqual(nf4.device, "igpu")
            self.assertEqual(lora_fp.lora_a.device, "igpu")
            self.assertEqual(lora_q4.base.device, "igpu")
            self.assertEqual(dora.weight.device, "igpu")
            self.assertEqual(dora.magnitude.device, "igpu")
            x_gpu = fire.from_torch(x_t, device="igpu")
            for m, ref in zip(layers, cpu_refs):
                y_gpu = m(x_gpu)
                self.assertEqual(y_gpu.device, "igpu")
                self._close(y_gpu.to("cpu"), ref, tol=2e-2)
            self.assertIs(seq.to("cpu"), seq)
            self.assertEqual(q4.device, "cpu")
            self.assertEqual(nf4.device, "cpu")

        # Minor 1, 3, 4 validations
        with self.assertRaises(FireError) as c1:
            fq.int4_dequant(fire.zeros([4, 4], dtype="u8"), fire.ones([4, 2]), None, 4, 8, -4)
        self.assertEqual(c1.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(FireError) as c2:
            fq.Nf4Linear.from_tensors(fire.from_torch(w_t), block_size=4, double_quant=False, dq_block_size=-1)
        self.assertEqual(c2.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(FireError) as c3:
            fq.LoRALinear.from_tensors(
                fire.nn.Linear.from_tensors(fire.from_torch(w_t), None),
                fire.zeros([0, 8]), fire.zeros([4, 0]),
            )
        self.assertEqual(c3.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(FireError) as c4:
            fq.DoRALinear.from_tensors(
                fire.from_torch(w_t), None, fire.zeros([0, 8]), fire.zeros([4, 0]), fire.ones([4]),
            )
        self.assertEqual(c4.exception.code, "INVALID_ARGUMENT")
        obs_pc = fq.PerChannelMinMaxObserver(ch_axis=0)
        obs_pc.observe(fire.zeros([4, 0]))  # empty tensor guard must not crash
        with self.assertRaises(FireError) as c5:
            fire.nn.Bilinear.from_tensors(fire.zeros([4, 4]))
        self.assertEqual(c5.exception.code, "SHAPE_MISMATCH")
        pg1 = fire.distributed.init_inproc_groups(1)[0]
        with self.assertRaises(FireError) as c6:
            fire.distributed.ColwiseParallelLinear.from_full_tensors(fire.zeros([4]), group=pg1)
        self.assertEqual(c6.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(FireError) as c7:
            fire.distributed.RowwiseParallelLinear.from_full_tensors(fire.zeros([4]), group=pg1)
        self.assertEqual(c7.exception.code, "SHAPE_MISMATCH")

    def test_a9c_func_native_nobias_vjp_const_hessian_multi_and_jvp_vmap(self) -> None:
        # 1. Major 4: native_grad_linear_mse(b=None) & native_vmap_per_sample_grad_linear_mse(b=None)
        x_t = det_sin([3, 4], 230.0, 0.8)
        y_t = det_sin([3, 2], 231.0, 0.7)
        w_t = det_sin([2, 4], 232.0, 0.5)
        w_rt = w_t.clone().requires_grad_(True)
        val_t = ((x_t @ w_rt.T - y_t) ** 2).mean()
        val_t.backward()
        val_f, gw_f, gb_f = fire.func.native_grad_linear_mse(
            fire.from_torch(x_t), fire.from_torch(y_t), fire.from_torch(w_t), None
        )
        self.assertIsNone(gb_f)
        self._close(val_f, val_t, tol=1e-4)
        self._close(gw_f, w_rt.grad, tol=1e-4)

        ps_gw_t = torch.func.vmap(
            torch.func.grad(lambda w, x, y: ((x @ w.T - y) ** 2).mean(), argnums=0),
            in_dims=(None, 0, 0),
        )(w_t, x_t, y_t)
        ps_gw_f, ps_gb_f = fire.func.native_vmap_per_sample_grad_linear_mse(
            fire.from_torch(x_t), fire.from_torch(y_t), fire.from_torch(w_t), None
        )
        self.assertIsNone(ps_gb_f)
        self._close(ps_gw_f, ps_gw_t, tol=1e-4)

        # 2. Major 5a: vjp on constant & mixed outputs
        xv_t = det_sin([3], 233.0, 0.9)
        xv_f = fire.from_torch(xv_t)
        _, vjp_const = fire.func.vjp(lambda a: fire.ones([2]), xv_f)
        (g_const,) = vjp_const(fire.ones([2]))
        self._close(g_const, torch.zeros_like(xv_t), tol=0.0)

        _, vjp_mix = fire.func.vjp(lambda a: (a * 3.0, fire.ones([2])), xv_f)
        (g_mix,) = vjp_mix((fire.ones([3]), fire.ones([2])))
        self._close(g_mix, torch.full_like(xv_t, 3.0), tol=1e-5)

        # 3. Major 5b: hessian with multi-argnums=(0, 1)
        xa_t = det_sin([2], 234.0, 0.7)
        xb_t = det_sin([3], 235.0, 0.7)

        def quad_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (a.unsqueeze(1) * b.unsqueeze(0)).sin().sum() + (a * a).sum() + (b * b * b).sum()

        def quad_f(a: fire.Tensor, b: fire.Tensor) -> fire.Tensor:
            return fire.sum(fire.sin(a.unsqueeze(1) * b.unsqueeze(0))) + fire.sum(a * a) + fire.sum(b * b * b)

        (h00_t, h01_t), (h10_t, h11_t) = torch.func.hessian(quad_t, argnums=(0, 1))(xa_t, xb_t)
        (h00_f, h01_f), (h10_f, h11_f) = fire.func.hessian(quad_f, argnums=(0, 1))(
            fire.from_torch(xa_t), fire.from_torch(xb_t)
        )
        self._close(h00_f, h00_t, tol=1e-4)
        self._close(h01_f, h01_t, tol=1e-4)
        self._close(h10_f, h10_t, tol=1e-4)
        self._close(h11_f, h11_t, tol=1e-4)

        # 4. Major 5c: jvp(vmap(f), ...)
        xs_t = det_sin([4, 3], 236.0, 0.8)
        vs_t = det_sin([4, 3], 237.0, 0.5)
        jp_t, jt_t = torch.func.jvp(
            torch.func.vmap(lambda row: torch.sin(row) + row * row), (xs_t,), (vs_t,)
        )
        jp_f, jt_f = fire.func.jvp(
            fire.func.vmap(lambda row: fire.sin(row) + row * row),
            (fire.from_torch(xs_t),),
            (fire.from_torch(vs_t),),
        )
        self._close(jp_f, jp_t, tol=1e-4)
        self._close(jt_f, jt_t, tol=1e-4)

    def test_a9c_pipeline_3stage_1f1b_dtensor_and_rnn_minors(self) -> None:
        dist = fire.distributed
        # 1. 3-stage 1F1B parity (exercises even/odd stage parity send/recv pairing)
        x_t = det_sin([8, 4], 240.0, 0.8)
        y_t = det_sin([8, 2], 241.0, 0.7)
        ws_t = [det_sin([4, 4], 242.0, 0.5), det_sin([4, 4], 243.0, 0.5), det_sin([2, 4], 244.0, 0.5)]
        ws_rt = [w.clone().requires_grad_(True) for w in ws_t]
        h = F.relu(F.linear(x_t, ws_rt[0]))
        h = F.relu(F.linear(h, ws_rt[1]))
        ref_loss = F.mse_loss(F.linear(h, ws_rt[2]), y_t, reduction="mean")
        ref_loss.backward()

        pgs = dist.init_inproc_groups(3)

        def run_s(r: int) -> tuple[float | None, torch.Tensor]:
            lin = fire.nn.Linear.from_tensors(fire.from_torch(ws_t[r], requires_grad=True), None)

            class Mod(fire.nn.Module):
                def __init__(self) -> None:
                    self.lin = lin

                def forward(self, z: fire.Tensor) -> fire.Tensor:
                    out = self.lin(z)
                    return out if r == 2 else fire.relu(out)

            st = dist.PipelineStage(r, 3, Mod(), group=pgs[r])
            sc = dist.Schedule1F1B(st, 4, loss_fn=lambda p, t: FF.mse_loss(p, t, reduction="mean"))
            res = sc.step(fire.from_torch(x_t) if r == 0 else None, target=fire.from_torch(y_t) if r == 2 else None)
            return (res.loss, lin.weight.grad.to_torch())

        with ThreadPoolExecutor(max_workers=3) as pool:
            p3_res = list(pool.map(run_s, [0, 1, 2]))
        self.assertAlmostEqual(float(p3_res[2][0]), float(ref_loss.item()), places=4)
        for r in range(3):
            torch.testing.assert_close(p3_res[r][1], ws_rt[r].grad, rtol=1e-4, atol=1e-4)

        # Pipeline input validation errors
        pg1 = dist.init_inproc_groups(1)[0]
        st1 = dist.PipelineStage(0, 1, fire.nn.Identity(), group=pg1)
        with self.assertRaises(FireError) as pe:
            dist.Schedule1F1B(st1, 4).step(fire.zeros([2, 3]), target=fire.zeros([2, 3]), loss_fn=lambda a, b: fire.sum(a - b))
        self.assertEqual(pe.exception.code, "INVALID_ARGUMENT")

        # DTensor Minor 5: invalid mesh_dim_names before FFI + mesh ndim mismatch + Partial->Partial
        with self.assertRaises(FireError) as me:
            dist.DeviceMesh.init_inproc_2d(2, 2, mesh_dim_names=("only_one",))
        self.assertEqual(me.exception.code, "INVALID_ARGUMENT")
        pgs2 = dist.init_inproc_groups(2)
        val_t = det_sin([2, 3], 245.0, 1.0)

        def run_part(r: int) -> torch.Tensor:
            m1 = dist.DeviceMesh.from_1d(pgs2[r], name="tp")
            dt = dist.DTensor.from_local(fire.from_torch(val_t * 0.5), m1, dist.Partial(dist.ReduceOp.SUM))
            dt_avg = dt.redistribute(m1, dist.Partial(dist.ReduceOp.AVG))
            return dt_avg.full_tensor().to_torch()

        with ThreadPoolExecutor(max_workers=2) as pool:
            pp_res = list(pool.map(run_part, [0, 1]))
        for out_t in pp_res:
            torch.testing.assert_close(out_t, val_t, rtol=1e-5, atol=1e-5)

        # PackedSequence negative total_length validation
        pk = fire.nn.utils.rnn.pack_padded_sequence(fire.zeros([2, 3, 2]), [3, 2], batch_first=True)
        with self.assertRaises(FireError) as re_err:
            fire.nn.utils.rnn.pad_packed_sequence(pk, batch_first=True, total_length=-1)
        self.assertEqual(re_err.exception.code, "INVALID_ARGUMENT")


if __name__ == "__main__":
    unittest.main()
