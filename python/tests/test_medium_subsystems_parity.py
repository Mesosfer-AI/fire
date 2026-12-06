"""Comprehensive Wave 8 Medium-Priority Subsystems (Groups 7-14) live PyTorch parity & structural gate tests."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402
import fire.nn.functional as FF  # noqa: E402


def det_sin(shape: list[int] | tuple[int, ...], seed: float, scale: float = 1.0) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=torch.float32).reshape(list(shape))


def det_sin_f64(shape: list[int] | tuple[int, ...], seed: float, scale: float = 1.0) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=torch.float64).reshape(list(shape))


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


class FireMediumSubsystemsParityTest(unittest.TestCase):
    """Side-by-side live PyTorch 2.14.1 parity across Wave 8 Groups 7-14 plus structural gates."""

    def _close(self, actual: fire.Tensor, expected: torch.Tensor, tol: float = 1e-4) -> None:
        torch.testing.assert_close(actual.to_torch(), expected.detach().cpu(), rtol=tol, atol=tol)

    # ------------------------------------------------------------------
    # Group 7: Losses (functional + nn modules)
    # ------------------------------------------------------------------

    def test_losses_functional_and_modules_parity(self) -> None:
        x_t = det_sin([3, 5], 10.0, 1.2)
        tgt_t = det_sin([3, 5], 11.0, 1.0)

        # Pointwise losses: MSE, L1, SmoothL1 (incl. beta=0), Huber
        cases = [
            (
                lambda x: F.mse_loss(x, tgt_t, reduction="mean"),
                lambda x: FF.mse_loss(x, fire.from_torch(tgt_t), reduction="mean"),
                fire.nn.MSELoss(reduction="mean"),
            ),
            (
                lambda x: F.l1_loss(x, tgt_t, reduction="sum"),
                lambda x: FF.l1_loss(x, fire.from_torch(tgt_t), reduction="sum"),
                fire.nn.L1Loss(reduction="sum"),
            ),
            (
                lambda x: F.smooth_l1_loss(x, tgt_t, reduction="mean", beta=0.5),
                lambda x: FF.smooth_l1_loss(x, fire.from_torch(tgt_t), reduction="mean", beta=0.5),
                fire.nn.SmoothL1Loss(reduction="mean", beta=0.5),
            ),
            (
                lambda x: F.smooth_l1_loss(x, tgt_t, reduction="mean", beta=0.0),
                lambda x: FF.smooth_l1_loss(x, fire.from_torch(tgt_t), reduction="mean", beta=0.0),
                fire.nn.SmoothL1Loss(reduction="mean", beta=0.0),
            ),
            (
                lambda x: F.huber_loss(x, tgt_t, reduction="mean", delta=0.75),
                lambda x: FF.huber_loss(x, fire.from_torch(tgt_t), reduction="mean", delta=0.75),
                fire.nn.HuberLoss(reduction="mean", delta=0.75),
            ),
        ]
        for fn_t, fn_f, mod_f in cases:
            xt = x_t.clone().requires_grad_(True)
            xf = fire.from_torch(x_t, requires_grad=True)
            ot, of = fn_t(xt), fn_f(xf)
            self._close(of, ot, 1e-5)
            self._close(mod_f(fire.from_torch(x_t), fire.from_torch(tgt_t)), ot, 1e-5)
            ot.backward()
            of.backward()
            self._close(xf.grad, xt.grad, 1e-5)

        with self.assertRaises(FireError) as ctx_beta:
            FF.smooth_l1_loss(fire.from_torch(x_t), fire.from_torch(tgt_t), beta=-0.25)
        self.assertEqual(ctx_beta.exception.code, "INVALID_ARGUMENT")

        # BCEWithLogitsLoss (with weight & pos_weight) & BCELoss
        bce_tgt = torch.sigmoid(tgt_t)
        w_t = torch.tensor([1.0, 2.0, 0.5, 1.5, 1.2], dtype=torch.float32)
        pw_t = torch.tensor([1.5, 0.8, 2.0, 1.0, 0.9], dtype=torch.float32)
        xt = x_t.clone().requires_grad_(True)
        xf = fire.from_torch(x_t, requires_grad=True)
        ot = F.binary_cross_entropy_with_logits(xt, bce_tgt, weight=w_t, pos_weight=pw_t, reduction="mean")
        of = fire.nn.BCEWithLogitsLoss(
            weight=fire.from_torch(w_t), pos_weight=fire.from_torch(pw_t), reduction="mean"
        )(xf, fire.from_torch(bce_tgt))
        self._close(of, ot, 1e-5)
        ot.backward()
        of.backward()
        self._close(xf.grad, xt.grad, 1e-5)

        p_t = torch.sigmoid(x_t).detach().clone().requires_grad_(True)
        p_f = fire.from_torch(p_t.detach(), requires_grad=True)
        ot = F.binary_cross_entropy(p_t, bce_tgt, weight=w_t, reduction="mean")
        of = fire.nn.BCELoss(weight=fire.from_torch(w_t), reduction="mean")(p_f, fire.from_torch(bce_tgt))
        self._close(of, ot, 1e-5)
        ot.backward()
        of.backward()
        self._close(p_f.grad, p_t.grad, 1e-5)

        # NLLLoss with class weight & ignore_index
        lp_t = F.log_softmax(det_sin([4, 5], 12.0, 1.0), dim=-1).detach().requires_grad_(True)
        lp_f = fire.from_torch(lp_t.detach(), requires_grad=True)
        nll_tgt_t = torch.tensor([0, 2, -100, 4], dtype=torch.long)
        nll_tgt_f = fire.from_torch(nll_tgt_t.to(torch.int32))
        ot = F.nll_loss(lp_t, nll_tgt_t, weight=w_t, ignore_index=-100, reduction="mean")
        of = fire.nn.NLLLoss(weight=fire.from_torch(w_t), ignore_index=-100, reduction="mean")(lp_f, nll_tgt_f)
        self._close(of, ot, 1e-5)
        ot.backward()
        of.backward()
        self._close(lp_f.grad, lp_t.grad, 1e-5)

        # KLDivLoss (batchmean & log_target=True)
        q_t = F.log_softmax(det_sin([3, 4], 13.0, 1.0), dim=-1).detach().requires_grad_(True)
        p_kl = F.softmax(det_sin([3, 4], 14.0, 1.0), dim=-1)
        q_f = fire.from_torch(q_t.detach(), requires_grad=True)
        ot = F.kl_div(q_t, p_kl, reduction="batchmean", log_target=False)
        of = fire.nn.KLDivLoss(reduction="batchmean", log_target=False)(q_f, fire.from_torch(p_kl))
        self._close(of, ot, 1e-5)
        ot.backward()
        of.backward()
        self._close(q_f.grad, q_t.grad, 1e-5)

        ot_lt = F.kl_div(q_t.detach(), p_kl.log(), reduction="mean", log_target=True)
        of_lt = FF.kl_div(fire.from_torch(q_t.detach()), fire.from_torch(p_kl.log()), reduction="mean", log_target=True)
        self._close(of_lt, ot_lt, 1e-5)

        # CosineEmbeddingLoss
        c1_t = det_sin([4, 6], 15.0, 1.0).requires_grad_(True)
        c2_t = det_sin([4, 6], 16.0, 1.0).requires_grad_(True)
        cy_t = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32)
        c1_f = fire.from_torch(c1_t.detach(), requires_grad=True)
        c2_f = fire.from_torch(c2_t.detach(), requires_grad=True)
        ot = F.cosine_embedding_loss(c1_t, c2_t, cy_t, margin=0.25, reduction="mean")
        of = fire.nn.CosineEmbeddingLoss(margin=0.25, reduction="mean")(c1_f, c2_f, fire.from_torch(cy_t))
        self._close(of, ot, 1e-5)
        ot.backward()
        of.backward()
        self._close(c1_f.grad, c1_t.grad, 1e-5)
        self._close(c2_f.grad, c2_t.grad, 1e-5)

        # CTCLoss
        ctc_lp_t = F.log_softmax(det_sin([6, 2, 4], 17.0, 1.0), dim=-1).detach().requires_grad_(True)
        ctc_lp_f = fire.from_torch(ctc_lp_t.detach(), requires_grad=True)
        ctc_tgts_t = torch.tensor([1, 2, 3, 1], dtype=torch.long)
        ctc_tgts_f = fire.from_torch(ctc_tgts_t.to(torch.int32))
        ot = F.ctc_loss(ctc_lp_t, ctc_tgts_t, torch.tensor([6, 5]), torch.tensor([2, 2]), blank=0, zero_infinity=True)
        of = fire.nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)(ctc_lp_f, ctc_tgts_f, [6, 5], [2, 2])
        self._close(of, ot, 1e-4)
        ot.backward()
        of.backward()
        self._close(ctc_lp_f.grad, ctc_lp_t.grad, 1e-4)

    # ------------------------------------------------------------------
    # Group 7: Extended Activations & Non-Constant Padding
    # ------------------------------------------------------------------

    def test_activations_and_non_constant_pad_parity(self) -> None:
        x_base = det_sin([2, 4, 6], 20.0, 1.5)
        act_pairs = [
            (lambda x: F.leaky_relu(x, 0.2), lambda x: fire.nn.LeakyReLU(0.2)(x)),
            (lambda x: F.elu(x, alpha=1.2), lambda x: fire.nn.ELU(alpha=1.2)(x)),
            (F.selu, lambda x: fire.nn.SELU()(x)),
            (lambda x: F.celu(x, alpha=0.8), lambda x: fire.nn.CELU(alpha=0.8)(x)),
            (F.mish, lambda x: fire.nn.Mish()(x)),
            (F.hardswish, lambda x: fire.nn.Hardswish()(x)),
            (F.hardsigmoid, lambda x: fire.nn.Hardsigmoid()(x)),
            (lambda x: F.hardtanh(x, -0.8, 0.9), lambda x: fire.nn.Hardtanh(-0.8, 0.9)(x)),
            (lambda x: F.softplus(x, beta=1.5, threshold=20.0), lambda x: fire.nn.Softplus(1.5, 20.0)(x)),
            (F.softsign, lambda x: fire.nn.Softsign()(x)),
            (F.logsigmoid, lambda x: fire.nn.LogSigmoid()(x)),
            (lambda x: F.glu(x, dim=-1), lambda x: fire.nn.GLU(dim=-1)(x)),
        ]
        for fn_t, fn_f in act_pairs:
            xt = x_base.clone().requires_grad_(True)
            xf = fire.from_torch(x_base, requires_grad=True)
            ot, of = fn_t(xt), fn_f(xf)
            self._close(of, ot, 1e-5)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(xf.grad, xt.grad, 1e-4)

        # PReLU (per-channel)
        pw_t = torch.tensor([0.1, 0.25, -0.15, 0.4], dtype=torch.float32).requires_grad_(True)
        xt = x_base.clone().requires_grad_(True)
        prelu_mod = fire.nn.PReLU(num_parameters=4)
        copy_param(prelu_mod.weight, pw_t)
        xf = fire.from_torch(x_base, requires_grad=True)
        ot = F.prelu(xt, pw_t)
        of = prelu_mod(xf)
        self._close(of, ot, 1e-5)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-5)
        self._close(prelu_mod.weight.grad, pw_t.grad, 1e-5)

        # Non-constant padding: reflect, replicate, circular (functional + modules)
        x4 = det_sin([1, 2, 4, 5], 21.0, 1.0)
        for mode, mod_cls in [
            ("reflect", fire.nn.ReflectionPad2d),
            ("replicate", fire.nn.ReplicationPad2d),
            ("circular", fire.nn.CircularPad2d),
        ]:
            xt = x4.clone().requires_grad_(True)
            xf = fire.from_torch(x4, requires_grad=True)
            ot = F.pad(xt, (1, 2, 1, 1), mode=mode)
            of = FF.pad(xf, (1, 2, 1, 1), mode=mode)
            self._close(of, ot, 1e-6)
            self._close(mod_cls((1, 2, 1, 1))(fire.from_torch(x4)), ot, 1e-6)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(xf.grad, xt.grad, 1e-5)

        with self.assertRaises(FireError) as ctx_pad:
            FF.pad(fire.from_torch(x4), (5, 0, 0, 0), mode="reflect")
        self.assertEqual(ctx_pad.exception.code, "INVALID_ARGUMENT")

    # ------------------------------------------------------------------
    # Group 8: Spatial Vision Ops & Modules
    # ------------------------------------------------------------------

    def test_spatial_vision_ops_and_modules_parity(self) -> None:
        # Conv3d
        x3 = det_sin([1, 2, 4, 4, 4], 30.0, 0.8)
        c3_t = torch.nn.Conv3d(2, 3, kernel_size=2, stride=1, padding=1)
        c3_f = fire.nn.Conv3d(2, 3, kernel_size=2, stride=1, padding=1)
        copy_param(c3_f.weight, c3_t.weight)
        copy_param(c3_f.bias, c3_t.bias)
        xt = x3.clone().requires_grad_(True)
        xf = fire.from_torch(x3, requires_grad=True)
        ot, of = c3_t(xt), c3_f(xf)
        self._close(of, ot, 1e-4)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-4)
        self._close(c3_f.weight.grad, c3_t.weight.grad, 1e-4)

        # ConvTranspose1d / 2d / 3d
        x1 = det_sin([1, 2, 5], 31.0, 0.8)
        ct1_t = torch.nn.ConvTranspose1d(2, 3, kernel_size=3, stride=2, padding=1, output_padding=1)
        ct1_f = fire.nn.ConvTranspose1d(2, 3, kernel_size=3, stride=2, padding=1, output_padding=1)
        copy_param(ct1_f.weight, ct1_t.weight)
        copy_param(ct1_f.bias, ct1_t.bias)
        xt, xf = x1.clone().requires_grad_(True), fire.from_torch(x1, requires_grad=True)
        ot, of = ct1_t(xt), ct1_f(xf)
        self._close(of, ot, 1e-4)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-4)

        x2 = det_sin([1, 2, 4, 4], 32.0, 0.8)
        ct2_t = torch.nn.ConvTranspose2d(2, 3, kernel_size=3, stride=2, padding=1, output_padding=1)
        ct2_f = fire.nn.ConvTranspose2d(2, 3, kernel_size=3, stride=2, padding=1, output_padding=1)
        copy_param(ct2_f.weight, ct2_t.weight)
        copy_param(ct2_f.bias, ct2_t.bias)
        xt, xf = x2.clone().requires_grad_(True), fire.from_torch(x2, requires_grad=True)
        ot, of = ct2_t(xt), ct2_f(xf)
        self._close(of, ot, 1e-4)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-4)

        ct3_t = torch.nn.ConvTranspose3d(2, 2, kernel_size=2, stride=1)
        ct3_f = fire.nn.ConvTranspose3d(2, 2, kernel_size=2, stride=1)
        copy_param(ct3_f.weight, ct3_t.weight)
        copy_param(ct3_f.bias, ct3_t.bias)
        self._close(ct3_f(fire.from_torch(x3)), ct3_t(x3), 1e-4)

        # AdaptiveAvgPool2d & AdaptiveMaxPool2d
        xp = det_sin([2, 3, 7, 5], 33.0, 1.0)
        xt, xf = xp.clone().requires_grad_(True), fire.from_torch(xp, requires_grad=True)
        ot = F.adaptive_avg_pool2d(xt, (3, 2))
        of = fire.nn.AdaptiveAvgPool2d((3, 2))(xf)
        self._close(of, ot, 1e-5)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-5)

        xt, xf = xp.clone().requires_grad_(True), fire.from_torch(xp, requires_grad=True)
        ot_v, ot_i = F.adaptive_max_pool2d(xt, (3, 2), return_indices=True)
        of_v, of_i = fire.nn.AdaptiveMaxPool2d((3, 2), return_indices=True)(xf)
        self._close(of_v, ot_v, 1e-5)
        self.assertEqual(of_i.to_torch().to(torch.long).tolist(), ot_i.tolist())

        # Upsample / interpolate across all 5 modes
        for inp, sz, mode, ac in [
            (det_sin([1, 2, 5], 34.0, 1.0), (8,), "linear", False),
            (x2, (7, 7), "nearest", None),
            (x2, (6, 7), "bilinear", True),
            (x2, (6, 6), "bicubic", False),
            (det_sin([1, 2, 3, 3, 3], 35.0, 1.0), (5, 5, 5), "trilinear", False),
        ]:
            xt, xf = inp.clone().requires_grad_(True), fire.from_torch(inp, requires_grad=True)
            ot = F.interpolate(xt, size=sz, mode=mode, align_corners=ac)
            of = fire.nn.Upsample(size=sz, mode=mode, align_corners=ac)(xf)
            self._close(of, ot, 1e-4)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(xf.grad, xt.grad, 1e-4)

        # Unfold & Fold
        xt, xf = x2.clone().requires_grad_(True), fire.from_torch(x2, requires_grad=True)
        ot_u = F.unfold(xt, kernel_size=3, padding=1, stride=1)
        of_u = fire.nn.Unfold(kernel_size=3, padding=1, stride=1)(xf)
        self._close(of_u, ot_u, 1e-5)
        ot_f = F.fold(ot_u, output_size=(4, 4), kernel_size=3, padding=1, stride=1)
        of_f = fire.nn.Fold(output_size=(4, 4), kernel_size=3, padding=1, stride=1)(of_u)
        self._close(of_f, ot_f, 1e-5)
        w_loss_t(ot_f).backward()
        w_loss_f(of_f).backward()
        self._close(xf.grad, xt.grad, 1e-4)

        # PixelShuffle / PixelUnshuffle
        x_ps = det_sin([2, 8, 3, 4], 36.0, 1.0)
        self._close(fire.nn.PixelShuffle(2)(fire.from_torch(x_ps)), F.pixel_shuffle(x_ps, 2), 1e-6)
        self._close(
            fire.nn.PixelUnshuffle(2)(fire.nn.PixelShuffle(2)(fire.from_torch(x_ps))), x_ps, 1e-6
        )

        # BatchNorm1d & InstanceNorm1d/2d
        x_bn = det_sin([3, 4, 5], 37.0, 1.0)
        bn_t = torch.nn.BatchNorm1d(4)
        bn_f = fire.nn.BatchNorm1d(4)
        xt, xf = x_bn.clone().requires_grad_(True), fire.from_torch(x_bn, requires_grad=True)
        ot, of = bn_t(xt), bn_f(xf)
        self._close(of, ot, 1e-4)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-4)

        in2_x = det_sin([2, 4, 5, 5], 38.0, 1.0)
        in2_t = torch.nn.InstanceNorm2d(4, affine=True)
        in2_f = fire.nn.InstanceNorm2d(4, affine=True)
        copy_param(in2_f.weight, in2_t.weight)
        copy_param(in2_f.bias, in2_t.bias)
        self._close(in2_f(fire.from_torch(in2_x)), in2_t(in2_x), 1e-4)
        in1_t = torch.nn.InstanceNorm1d(4, affine=False)
        in1_f = fire.nn.InstanceNorm1d(4, affine=False)
        self._close(in1_f(fire.from_torch(x_bn)), in1_t(x_bn), 1e-4)

        # EmbeddingBag (sum + per_sample_weights, mean, max)
        eb_w = det_sin([8, 4], 39.0, 0.7)
        eb_idx_t = torch.tensor([0, 3, 1, 5, 2, 7], dtype=torch.long)
        eb_off_t = torch.tensor([0, 2, 5], dtype=torch.long)
        eb_psw_t = torch.tensor([0.5, 1.5, 1.0, 0.25, 0.75, 2.0], dtype=torch.float32)
        eb_idx_f = fire.from_torch(eb_idx_t.to(torch.int32))
        eb_off_f = fire.from_torch(eb_off_t.to(torch.int32))
        eb_psw_f = fire.from_torch(eb_psw_t)
        wt = eb_w.clone().requires_grad_(True)
        eb_mod = fire.nn.EmbeddingBag.from_pretrained(fire.from_torch(eb_w), freeze=False, mode="sum")
        ot = F.embedding_bag(eb_idx_t, wt, eb_off_t, mode="sum", per_sample_weights=eb_psw_t)
        of = eb_mod(eb_idx_f, eb_off_f, per_sample_weights=eb_psw_f)
        self._close(of, ot, 1e-5)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(eb_mod.weight.grad, wt.grad, 1e-5)
        for mode in ("mean", "max"):
            self._close(
                FF.embedding_bag(eb_idx_f, fire.from_torch(eb_w), eb_off_f, mode=mode),
                F.embedding_bag(eb_idx_t, eb_w, eb_off_t, mode=mode),
                1e-5,
            )

    # ------------------------------------------------------------------
    # Group 9: RNN / LSTM / GRU, MultiheadAttention, Transformer, Weight/SpectralNorm
    # ------------------------------------------------------------------

    def test_rnn_transformer_and_parametrizations_parity(self) -> None:
        seq_x = det_sin([2, 4, 3], 40.0, 0.6)

        # Bidirectional RNN, LSTM, GRU exact parity
        for cls_t, cls_f, is_lstm in [
            (torch.nn.RNN, fire.nn.RNN, False),
            (torch.nn.LSTM, fire.nn.LSTM, True),
            (torch.nn.GRU, fire.nn.GRU, False),
        ]:
            mt = cls_t(3, 5, num_layers=1, batch_first=True, bidirectional=True)
            mf = cls_f(3, 5, num_layers=1, batch_first=True, bidirectional=True)
            for name, p_t in mt.named_parameters():
                copy_param(getattr(mf, name), p_t)
            xt = seq_x.clone().requires_grad_(True)
            xf = fire.from_torch(seq_x, requires_grad=True)
            if is_lstm:
                ot, (hnt, cnt) = mt(xt)
                of, (hnf, cnf) = mf(xf)
                self._close(cnf, cnt, 1e-4)
            else:
                ot, hnt = mt(xt)
                of, hnf = mf(xf)
            self._close(of, ot, 1e-4)
            self._close(hnf, hnt, 1e-4)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(xf.grad, xt.grad, 1e-4)

        # MultiheadAttention exact parity (causal)
        qkv = det_sin([2, 5, 8], 41.0, 0.5)
        mha_t = torch.nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=True)
        mha_f = fire.nn.MultiheadAttention(8, 2, dropout=0.0, batch_first=True)
        copy_param(mha_f.in_proj_weight, mha_t.in_proj_weight)
        copy_param(mha_f.in_proj_bias, mha_t.in_proj_bias)
        copy_param(mha_f.out_proj.weight, mha_t.out_proj.weight)
        copy_param(mha_f.out_proj.bias, mha_t.out_proj.bias)
        mask_t = torch.nn.Transformer.generate_square_subsequent_mask(5)
        mask_f = fire.nn.Transformer.generate_square_subsequent_mask(5)
        xt, xf = qkv.clone().requires_grad_(True), fire.from_torch(qkv, requires_grad=True)
        ot, wt = mha_t(xt, xt, xt, attn_mask=mask_t, need_weights=True, average_attn_weights=True)
        of, wf = mha_f(xf, xf, xf, attn_mask=mask_f, need_weights=True, average_attn_weights=True)
        self._close(of, ot, 1e-4)
        self._close(wf, wt, 1e-4)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-4)

        # TransformerEncoderLayer exact parity (both post-norm and pre-norm)
        for norm_first in (False, True):
            el_t = torch.nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True, norm_first=norm_first
            )
            el_f = fire.nn.TransformerEncoderLayer(
                d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, batch_first=True, norm_first=norm_first
            )
            el_t.eval()
            el_f.eval()
            for (k_t, p_t), (_, p_f) in zip(el_t.named_parameters(), el_f.named_parameters()):
                copy_param(p_f, p_t)
            xt, xf = qkv.clone().requires_grad_(True), fire.from_torch(qkv, requires_grad=True)
            ot, of = el_t(xt), el_f(xf)
            self._close(of, ot, 1e-4)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(xf.grad, xt.grad, 1e-3)

        # weight_norm & spectral_norm exact parity
        x_lin = det_sin([3, 6], 42.0, 0.8)
        w_lin = det_sin([4, 6], 43.0, 0.5)
        b_lin = det_sin([4], 44.0, 0.2)
        lin_f = fire.nn.Linear.from_tensors(
            fire.from_torch(w_lin, requires_grad=True), fire.from_torch(b_lin, requires_grad=True)
        )
        wn_f = fire.nn.utils.weight_norm(lin_f, dim=0)
        lin_t = torch.nn.Linear(6, 4)
        with torch.no_grad():
            lin_t.weight.copy_(w_lin)
            lin_t.bias.copy_(b_lin)
        wn_t = torch.nn.utils.parametrizations.weight_norm(lin_t, dim=0)
        xt, xf = x_lin.clone().requires_grad_(True), fire.from_torch(x_lin, requires_grad=True)
        ot, of = wn_t(xt), wn_f(xf)
        self._close(of, ot, 1e-5)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(xf.grad, xt.grad, 1e-5)

        # Spectral norm parity against explicit power iteration
        u0 = F.normalize(det_sin([4], 45.0, 1.0), dim=0)
        sn_f = fire.nn.utils.spectral_norm(lin_f, n_power_iterations=2, eps=1e-12)
        sn_f.set_u_v(fire.from_torch(u0), fire.from_torch(F.normalize(w_lin.t() @ u0, dim=0)))
        with torch.no_grad():
            u_cur = u0.clone()
            for _ in range(2):
                v_cur = F.normalize(w_lin.t() @ u_cur, dim=0, eps=1e-12)
                u_cur = F.normalize(w_lin @ v_cur, dim=0, eps=1e-12)
        w_ref = w_lin.clone().requires_grad_(True)
        b_ref = b_lin.clone().requires_grad_(True)
        xt = x_lin.clone().requires_grad_(True)
        sigma_ref = torch.dot(u_cur, w_ref @ v_cur)
        ot_sn = F.linear(xt, w_ref / sigma_ref, b_ref)
        xf = fire.from_torch(x_lin, requires_grad=True)
        of_sn = sn_f(xf)
        self._close(of_sn, ot_sn, 1e-4)
        w_loss_t(ot_sn).backward()
        w_loss_f(of_sn).backward()
        self._close(xf.grad, xt.grad, 1e-4)

    # ------------------------------------------------------------------
    # Group 10: Optimizers, LBFGS, EMA/SWA, LR Schedulers & clip_grad_value_
    # ------------------------------------------------------------------

    def test_optimizers_schedulers_and_grad_clip_parity(self) -> None:
        w0 = det_sin([3, 4], 50.0, 1.0)
        grads = [det_sin([3, 4], 51.0 + s, 0.5) for s in range(4)]

        opt_configs = [
            (
                lambda p: torch.optim.Adam(p, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-3, amsgrad=True),
                lambda p: fire.optim.Adam(p, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-3, amsgrad=True),
            ),
            (
                lambda p: torch.optim.RMSprop(p, lr=1e-2, alpha=0.95, eps=1e-8, momentum=0.2, centered=True),
                lambda p: fire.optim.RMSprop(p, lr=1e-2, alpha=0.95, eps=1e-8, momentum=0.2, centered=True),
            ),
            (
                lambda p: torch.optim.Adagrad(p, lr=5e-2, lr_decay=0.01, eps=1e-8),
                lambda p: fire.optim.Adagrad(p, lr=5e-2, lr_decay=0.01, eps=1e-8),
            ),
            (
                lambda p: torch.optim.Adadelta(p, lr=1.0, rho=0.9, eps=1e-6),
                lambda p: fire.optim.Adadelta(p, lr=1.0, rho=0.9, eps=1e-6),
            ),
            (
                lambda p: torch.optim.NAdam(p, lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
                lambda p: fire.optim.NAdam(p, lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
            ),
            (
                lambda p: torch.optim.RAdam(p, lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
                lambda p: fire.optim.RAdam(p, lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
            ),
            (
                lambda p: torch.optim.Adafactor(p, lr=2e-2, beta2_decay=-0.8, eps=(1e-30, 1e-3), d=1.0),
                lambda p: fire.optim.Adafactor(p, lr=2e-2, beta2_decay=-0.8, eps=(1e-30, 1e-3), d=1.0),
            ),
        ]
        for mk_t, mk_f in opt_configs:
            pt = w0.clone().requires_grad_(True)
            pf = fire.from_torch(w0, requires_grad=True)
            ot, of = mk_t([pt]), mk_f([pf])
            for g in grads:
                pt.grad = g.clone()
                pf.grad = fire.from_torch(g)
                ot.step()
                of.step()
            self._close(pf, pt, 1e-4)

        # LBFGS with Strong Wolfe line search
        x0 = torch.tensor([2.5, -1.5, 1.0, -3.0], dtype=torch.float32)
        tgt = torch.tensor([1.0, -0.5, 0.25, 1.5], dtype=torch.float32)
        sc = torch.tensor([1.0, 3.0, 5.0, 2.0], dtype=torch.float32)
        xt, xf = x0.clone().requires_grad_(True), fire.from_torch(x0, requires_grad=True)
        lt = torch.optim.LBFGS([xt], lr=1.0, max_iter=10, line_search_fn="strong_wolfe")
        lf = fire.optim.LBFGS([xf], lr=1.0, max_iter=10, line_search_fn="strong_wolfe")
        tgt_f, sc_f = fire.from_torch(tgt), fire.from_torch(sc)

        def cl_t():
            lt.zero_grad()
            loss = ((xt - tgt) ** 2 * sc).sum()
            loss.backward()
            return loss

        def cl_f():
            lf.zero_grad()
            diff = xf - tgt_f
            loss = fire.sum(diff * diff * sc_f)
            loss.backward()
            return loss

        lt.step(cl_t)
        lf.step(cl_f)
        self._close(xf, xt, 1e-3)

        # AveragedModel (EMA) side-by-side against torch.optim.swa_utils.AveragedModel
        m_t = torch.nn.Linear(3, 1, bias=False)
        with torch.no_grad():
            m_t.weight.copy_(torch.tensor([[1.0, 2.0, 3.0]]))
        ema_t = torch.optim.swa_utils.AveragedModel(
            m_t, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.8)
        )
        p_ema_0 = fire.tensor([1.0, 2.0, 3.0])
        ema = fire.optim.AveragedModel([p_ema_0], decay=0.8)
        ema_t.update_parameters(m_t)
        ema.update_parameters([p_ema_0])
        with torch.no_grad():
            m_t.weight.copy_(torch.tensor([[3.0, 4.0, 5.0]]))
        ema_t.update_parameters(m_t)
        ema.update_parameters([fire.tensor([3.0, 4.0, 5.0])])
        self._close(ema.averaged_parameters()[0], ema_t.module.weight.view(-1), 1e-5)
        self._close(ema.averaged_parameters()[0], torch.tensor([1.4, 2.4, 3.4]), 1e-5)

        # LR Schedulers side-by-side against torch.optim.lr_scheduler
        def make_sgd_pair(lr: float = 0.1):
            pt = torch.tensor([1.0], requires_grad=True)
            pf = fire.tensor([1.0], requires_grad=True)
            return torch.optim.SGD([pt], lr=lr), fire.optim.SGD([pf], lr=lr)

        ot, of = make_sgd_pair(0.1)
        st = torch.optim.lr_scheduler.OneCycleLR(ot, max_lr=0.1, total_steps=10, pct_start=0.3)
        sf = fire.optim.OneCycleLR(of, max_lr=0.1, total_steps=10, pct_start=0.3)
        for _ in range(9):
            self.assertAlmostEqual(sf.get_last_lr()[0], st.get_last_lr()[0], places=6)
            ot.step()
            of.step()
            st.step()
            sf.step()

        ot, of = make_sgd_pair(0.1)
        st = torch.optim.lr_scheduler.ReduceLROnPlateau(ot, mode="min", factor=0.5, patience=1)
        sf = fire.optim.ReduceLROnPlateau(of, mode="min", factor=0.5, patience=1)
        for m in [1.0, 1.0, 1.0, 0.9, 0.9, 0.9]:
            st.step(m)
            sf.step(m)
            self.assertAlmostEqual(sf.get_last_lr()[0], ot.param_groups[0]["lr"], places=7)

        for mk_st, mk_sf in [
            (
                lambda o: torch.optim.lr_scheduler.ExponentialLR(o, gamma=0.85),
                lambda o: fire.optim.ExponentialLR(o, gamma=0.85),
            ),
            (
                lambda o: torch.optim.lr_scheduler.PolynomialLR(o, total_iters=5, power=2.0),
                lambda o: fire.optim.PolynomialLR(o, total_iters=5, power=2.0),
            ),
            (
                lambda o: torch.optim.lr_scheduler.MultiStepLR(o, milestones=[2, 4], gamma=0.5),
                lambda o: fire.optim.MultiStepLR(o, milestones=[2, 4], gamma=0.5),
            ),
            (
                lambda o: torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lambda e: 1.0 / (1.0 + e)),
                lambda o: fire.optim.LambdaLR(o, lr_lambda=lambda e: 1.0 / (1.0 + e)),
            ),
        ]:
            ot, of = make_sgd_pair(0.1)
            st, sf = mk_st(ot), mk_sf(of)
            for _ in range(5):
                self.assertAlmostEqual(sf.get_last_lr()[0], st.get_last_lr()[0], places=6)
                ot.step()
                of.step()
                st.step()
                sf.step()

        # clip_grad_value_
        pt = w0.clone().requires_grad_(True)
        pf = fire.from_torch(w0, requires_grad=True)
        pt.grad = grads[0] * 10.0
        pf.grad = fire.from_torch(grads[0] * 10.0)
        torch.nn.utils.clip_grad_value_([pt], 0.3)
        fire.optim.clip_grad_value_([pf], 0.3)
        self._close(pf.grad, pt.grad, 1e-6)

    # ------------------------------------------------------------------
    # Group 11: Full Linear Algebra + Autograd Parity
    # ------------------------------------------------------------------

    def test_linalg_full_and_autograd_parity(self) -> None:
        a_t = torch.tensor(
            [[2.5, 0.3, -0.4, 0.2], [-0.2, 2.8, 0.5, -0.3], [0.4, -0.5, 2.2, 0.6], [-0.1, 0.3, -0.2, 2.9]],
            dtype=torch.float64,
        )
        b_t = det_sin_f64([4, 2], 60.0, 0.8)
        spd_t = a_t @ a_t.t() + 2.0 * torch.eye(4, dtype=torch.float64)
        rect_t = torch.tensor(
            [[1.2, -0.4, 0.7], [-0.5, 1.8, 0.3], [0.6, -0.9, 1.5], [0.8, 0.4, -1.1]],
            dtype=torch.float64,
        )

        a_f, b_f, spd_f, rect_f = (
            fire.from_torch(a_t),
            fire.from_torch(b_t),
            fire.from_torch(spd_t),
            fire.from_torch(rect_t),
        )

        # QR, SVD, svdvals
        qf, rf = fire.linalg.qr(a_f, mode="reduced")
        self._close(qf @ rf, a_t, 1e-10)
        uf, sf, vhf = fire.linalg.svd(rect_f, full_matrices=False)
        self._close(sf, torch.linalg.svdvals(rect_t), 1e-10)
        self._close(fire.linalg.svdvals(rect_f), torch.linalg.svdvals(rect_t), 1e-10)
        self._close(uf * sf.unsqueeze(0) @ vhf, rect_t, 1e-10)

        # Cholesky + autograd
        spdt = spd_t.clone().requires_grad_(True)
        spdf = fire.from_torch(spd_t, requires_grad=True)
        lt, lf = torch.linalg.cholesky(spdt), fire.linalg.cholesky(spdf)
        self._close(lf, lt, 1e-10)
        w_loss_t(lt).backward()
        w_loss_f(lf).backward()
        self._close(spdf.grad, spdt.grad, 1e-6)

        # LU, lu_factor, lu_solve, solve, solve_triangular
        pf_lu, lf_lu, uf_lu = fire.linalg.lu(a_f)
        self._close(pf_lu @ lf_lu @ uf_lu, a_t, 1e-10)
        lu_m, piv = fire.linalg.lu_factor(a_f)
        self._close(fire.linalg.lu_solve(lu_m, piv, b_f), torch.linalg.solve(a_t, b_t), 1e-10)

        at = a_t.clone().requires_grad_(True)
        af = fire.from_torch(a_t, requires_grad=True)
        st, sf = torch.linalg.solve(at, b_t), fire.linalg.solve(af, b_f)
        self._close(sf, st, 1e-10)
        w_loss_t(st).backward()
        w_loss_f(sf).backward()
        self._close(af.grad, at.grad, 1e-6)

        self._close(
            fire.linalg.solve_triangular(lf.detach(), b_f, upper=False),
            torch.linalg.solve_triangular(lt.detach(), b_t, upper=False),
            1e-10,
        )

        # inv, pinv, eigh, eigvalsh, det, slogdet, matrix_norm, cond, lstsq, kron, cross
        at = a_t.clone().requires_grad_(True)
        af = fire.from_torch(a_t, requires_grad=True)
        it, if_ = torch.linalg.inv(at), fire.linalg.inv(af)
        self._close(if_, it, 1e-10)
        w_loss_t(it).backward()
        w_loss_f(if_).backward()
        self._close(af.grad, at.grad, 1e-6)

        self._close(fire.linalg.pinv(rect_f), torch.linalg.pinv(rect_t), 1e-9)
        wf_e, vf_e = fire.linalg.eigh(spd_f, UPLO="L")
        wt_e = torch.linalg.eigvalsh(spd_t, UPLO="L")
        self._close(wf_e, wt_e, 1e-10)
        self._close(fire.linalg.eigvalsh(spd_f, UPLO="L"), wt_e, 1e-10)
        self._close((vf_e * wf_e.unsqueeze(0)) @ vf_e.transpose(0, 1), spd_t, 1e-9)

        self._close(fire.linalg.det(a_f), torch.linalg.det(a_t), 1e-9)
        sg_f, lad_f = fire.linalg.slogdet(a_f)
        sg_t, lad_t = torch.linalg.slogdet(a_t)
        self._close(sg_f, sg_t, 1e-10)
        self._close(lad_f, lad_t, 1e-9)

        for ord_val in ("fro", "nuc", 1, -1, 2, -2, float("inf"), float("-inf")):
            self._close(fire.linalg.matrix_norm(a_f, ord=ord_val), torch.linalg.matrix_norm(a_t, ord=ord_val), 1e-8)
        self._close(fire.linalg.cond(a_f), torch.linalg.cond(a_t), 1e-8)
        self._close(fire.linalg.lstsq(rect_f, b_f).solution, torch.linalg.lstsq(rect_t, b_t).solution, 1e-9)

        k1_t, k2_t = det_sin_f64([2, 2], 61.0), det_sin_f64([2, 3], 62.0)
        self._close(fire.linalg.kron(fire.from_torch(k1_t), fire.from_torch(k2_t)), torch.kron(k1_t, k2_t), 1e-10)
        cr1_t, cr2_t = det_sin_f64([2, 3], 63.0), det_sin_f64([2, 3], 64.0)
        self._close(
            fire.linalg.cross(fire.from_torch(cr1_t), fire.from_torch(cr2_t), dim=-1),
            torch.linalg.cross(cr1_t, cr2_t, dim=-1),
            1e-10,
        )

    # ------------------------------------------------------------------
    # Group 12: Expanded fire.compile.Graph (CNN AOT & Control Flow)
    # ------------------------------------------------------------------

    def test_compile_graph_cnn_and_control_flow_parity(self) -> None:
        x_t = det_sin([2, 2, 6, 6], 70.0, 0.8)
        cw_t = det_sin([3, 2, 3, 3], 71.0, 0.4)
        cb_t = det_sin([3], 72.0, 0.1)
        bw_t = torch.ones(3)
        bb_t = torch.zeros(3)
        bm_t = torch.zeros(3)
        bv_t = torch.ones(3)
        tgt_t = det_sin([2, 3, 3, 3], 73.0, 0.5)

        g = fire.compile.Graph()
        vx = g.input([2, 2, 6, 6], "f32")
        vcw = g.input([3, 2, 3, 3], "f32")
        vcb = g.input([3], "f32")
        vbw = g.input([3], "f32")
        vbb = g.input([3], "f32")
        vbm = g.input([3], "f32")
        vbv = g.input([3], "f32")
        vtgt = g.input([2, 3, 3, 3], "f32")
        h = g.conv2d(vx, vcw, vcb, stride=1, padding=1)
        h = g.batch_norm2d(h, vbw, vbb, vbm, vbv, training=False, momentum=0.1, eps=1e-5)
        h = g.leaky_relu(h, 0.1)
        h = g.max_pool2d(h, kernel_size=2, stride=2)
        h = g.clamp(h, min=-2.0, max=2.0)
        vloss = g.mse_loss(h, vtgt)
        compiled_train = g.compile_training(vloss, [0, 1, 2], device="cpu")
        f_loss, f_grads = compiled_train.run_step(
            fire.from_torch(x_t), fire.from_torch(cw_t), fire.from_torch(cb_t),
            fire.from_torch(bw_t), fire.from_torch(bb_t), fire.from_torch(bm_t),
            fire.from_torch(bv_t), fire.from_torch(tgt_t),
        )

        xt = x_t.clone().requires_grad_(True)
        cwt = cw_t.clone().requires_grad_(True)
        cbt = cb_t.clone().requires_grad_(True)
        yt = F.conv2d(xt, cwt, cbt, stride=1, padding=1)
        yt = F.batch_norm(yt, bm_t, bv_t, bw_t, bb_t, training=False, momentum=0.1, eps=1e-5)
        yt = F.leaky_relu(yt, 0.1)
        yt = F.max_pool2d(yt, 2, 2)
        yt = torch.clamp(yt, -2.0, 2.0)
        t_loss = F.mse_loss(yt, tgt_t)
        t_loss.backward()

        self._close(f_loss, t_loss, 1e-4)
        self._close(f_grads[0], xt.grad, 1e-4)
        self._close(f_grads[1], cwt.grad, 1e-4)
        self._close(f_grads[2], cbt.grad, 1e-4)

        # Control-flow & indexing graph: pad(reflect) -> where -> index_select -> softplus
        cx_t = det_sin([2, 4], 74.0, 1.0)
        co_t = det_sin([2, 6], 75.0, 0.8)
        cc_t = torch.tensor(
            [[True, False, True, True, False, True], [False, True, False, True, True, False]], dtype=torch.bool
        )
        ci_t = torch.tensor([5, 2, 0, 3], dtype=torch.long)

        g2 = fire.compile.Graph()
        bx = g2.input([2, 4], "f32")
        bc = g2.input([2, 6], "bool")
        bo = g2.input([2, 6], "f32")
        bi = g2.input([4], "i32")
        bp = g2.pad(bx, [1, 1], mode="reflect")
        bw = g2.where(bc, bp, bo)
        bg = g2.index_select(bw, 1, bi)
        bout = g2.softplus(bg, beta=1.0, threshold=20.0)
        cf_compiled = g2.compile(bout, device="cpu")
        f_cf = cf_compiled(
            fire.from_torch(cx_t), fire.from_torch(cc_t), fire.from_torch(co_t), fire.from_torch(ci_t.to(torch.int32))
        )
        t_cf = F.softplus(torch.where(cc_t, F.pad(cx_t, (1, 1), mode="reflect"), co_t).index_select(1, ci_t))
        self._close(f_cf, t_cf, 1e-5)

    # ------------------------------------------------------------------
    # Group 12: Distributions, KL Divergence, Gumbel-Softmax & rsample
    # ------------------------------------------------------------------

    def test_distributions_kl_gumbel_and_rsample_parity(self) -> None:
        D_t = torch.distributions
        D_f = fire.distributions

        pairs = [
            (
                D_t.Normal(torch.tensor([0.5, -1.0]), torch.tensor([1.2, 0.8])),
                D_f.Normal(fire.tensor([0.5, -1.0]), fire.tensor([1.2, 0.8])),
                torch.tensor([0.2, -0.5]),
            ),
            (
                D_t.Uniform(torch.tensor([-1.0, 0.0]), torch.tensor([2.0, 3.0])),
                D_f.Uniform(fire.tensor([-1.0, 0.0]), fire.tensor([2.0, 3.0])),
                torch.tensor([0.5, 1.5]),
            ),
            (
                D_t.Exponential(torch.tensor([1.5, 2.0])),
                D_f.Exponential(fire.tensor([1.5, 2.0])),
                torch.tensor([0.8, 1.2]),
            ),
            (
                D_t.Laplace(torch.tensor([0.2, -0.5]), torch.tensor([0.7, 1.1])),
                D_f.Laplace(fire.tensor([0.2, -0.5]), fire.tensor([0.7, 1.1])),
                torch.tensor([0.5, 0.1]),
            ),
            (
                D_t.Gumbel(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.5])),
                D_f.Gumbel(fire.tensor([0.0, 1.0]), fire.tensor([1.0, 0.5])),
                torch.tensor([0.4, 1.3]),
            ),
            (
                D_t.Gamma(torch.tensor([2.5, 4.0]), torch.tensor([1.0, 1.5])),
                D_f.Gamma(fire.tensor([2.5, 4.0]), fire.tensor([1.0, 1.5])),
                torch.tensor([1.2, 2.3]),
            ),
            (
                D_t.Beta(torch.tensor([2.0, 3.0]), torch.tensor([3.0, 2.0])),
                D_f.Beta(fire.tensor([2.0, 3.0]), fire.tensor([3.0, 2.0])),
                torch.tensor([0.35, 0.65]),
            ),
            (
                D_t.Categorical(logits=torch.tensor([0.5, -0.3, 1.2, 0.1])),
                D_f.Categorical(logits=fire.tensor([0.5, -0.3, 1.2, 0.1])),
                torch.tensor([0, 2]),
            ),
            (
                D_t.Bernoulli(logits=torch.tensor([0.4, -0.8, 1.1])),
                D_f.Bernoulli(logits=fire.tensor([0.4, -0.8, 1.1])),
                torch.tensor([1.0, 0.0, 1.0]),
            ),
            (
                D_t.Dirichlet(torch.tensor([1.5, 2.5, 3.0])),
                D_f.Dirichlet(fire.tensor([1.5, 2.5, 3.0])),
                torch.tensor([0.2, 0.3, 0.5]),
            ),
            (
                D_t.MultivariateNormal(
                    torch.tensor([0.2, -0.3, 0.5]),
                    scale_tril=torch.tensor([[1.2, 0.0, 0.0], [0.3, 0.9, 0.0], [-0.2, 0.4, 1.1]]),
                ),
                D_f.MultivariateNormal(
                    fire.tensor([0.2, -0.3, 0.5]),
                    scale_tril=fire.tensor([[1.2, 0.0, 0.0], [0.3, 0.9, 0.0], [-0.2, 0.4, 1.1]]),
                ),
                torch.tensor([0.1, 0.0, 0.4]),
            ),
        ]
        for dt, df, val in pairs:
            if not isinstance(dt, D_t.Categorical):
                self._close(df.mean, dt.mean, 1e-4)
                self._close(df.variance, dt.variance, 1e-4)
            self._close(df.entropy(), dt.entropy(), 1e-4)
            v_f = fire.from_torch(val.to(torch.int32) if isinstance(dt, D_t.Categorical) else val)
            self._close(df.log_prob(v_f), dt.log_prob(val), 1e-4)

        # Analytical KL divergence parity
        p_nt = D_t.Normal(torch.tensor([0.5, -1.0]), torch.tensor([1.2, 0.8]))
        q_nt = D_t.Normal(torch.tensor([-0.3, 0.4]), torch.tensor([1.5, 1.1]))
        p_nf = D_f.Normal(fire.tensor([0.5, -1.0]), fire.tensor([1.2, 0.8]))
        q_nf = D_f.Normal(fire.tensor([-0.3, 0.4]), fire.tensor([1.5, 1.1]))
        self._close(D_f.kl_divergence(p_nf, q_nf), D_t.kl_divergence(p_nt, q_nt), 1e-5)

        # rsample autograd flows to loc & scale
        loc_f = fire.tensor([0.5, -1.0], requires_grad=True)
        sc_f = fire.tensor([1.2, 0.8], requires_grad=True)
        rs = D_f.Normal(loc_f, sc_f).rsample((3,), generator=fire.Generator(7))
        self.assertEqual(rs.shape, (3, 2))
        fire.sum(rs).backward()
        self.assertIsNotNone(loc_f.grad)
        self.assertIsNotNone(sc_f.grad)

        # Gumbel-Softmax parity with deterministic Gumbel noise (soft & hard straight-through)
        logits_t = det_sin([2, 4], 80.0, 1.0)
        gumbels_t = det_sin([2, 4], 81.0, 0.5)
        for hard in (False, True):
            lt = logits_t.clone().requires_grad_(True)
            lf = fire.from_torch(logits_t, requires_grad=True)
            y_soft = F.softmax((lt + gumbels_t) / 0.7, dim=-1)
            if hard:
                idx = y_soft.max(-1, keepdim=True)[1]
                y_hard = torch.zeros_like(y_soft).scatter_(-1, idx, 1.0)
                ot = y_hard - y_soft.detach() + y_soft
            else:
                ot = y_soft
            of = D_f.gumbel_softmax(lf, tau=0.7, hard=hard, dim=-1, gumbels=fire.from_torch(gumbels_t))
            self._close(of, ot, 1e-5)
            w_loss_t(ot).backward()
            w_loss_f(of).backward()
            self._close(lf.grad, lt.grad, 1e-5)

    # ------------------------------------------------------------------
    # Group 13: Complex64/128 Zero-Copy Interop, Full FFT & Wirtinger Autograd
    # ------------------------------------------------------------------

    def test_complex_zero_copy_dlpack_fft_and_wirtinger_parity(self) -> None:
        # 1. Zero-copy from_numpy / .numpy() & DLPack for Complex64 & Complex128
        for np_dt, fire_dt, torch_dt in [
            (np.complex64, fire.complex64, torch.complex64),
            (np.complex128, fire.complex128, torch.complex128),
        ]:
            arr = np.array([[1.0 + 2.0j, -0.5 + 3.25j], [0.25 - 1.5j, 4.0 + 0.0j]], dtype=np_dt)
            ft = fire.from_numpy(arr)
            self.assertEqual(ft.dtype, fire_dt)
            self.assertEqual(ft.data_ptr(), int(arr.ctypes.data))
            view = ft.numpy()
            self.assertEqual(view.dtype, np_dt)
            self.assertEqual(int(view.ctypes.data), ft.data_ptr())
            np.testing.assert_array_equal(view, arr)

            # DLPack roundtrip Fire -> Torch -> Fire
            tt = torch.from_dlpack(ft)
            self.assertEqual(tt.dtype, torch_dt)
            self.assertEqual(int(tt.data_ptr()), ft.data_ptr())
            ft2 = fire.from_dlpack(tt)
            self.assertEqual(ft2.dtype, fire_dt)
            self.assertEqual(ft2.data_ptr(), int(tt.data_ptr()))

        # 2. Full fire.fft suite parity against torch.fft
        re = det_sin([2, 8], 90.0, 1.0)
        im = det_sin([2, 8], 91.0, 1.0)
        zc_t = torch.complex(re, im)
        zc_f = fire.complex(fire.from_torch(re), fire.from_torch(im))

        self._close(fire.fft.fft(zc_f, norm="ortho"), torch.fft.fft(zc_t, norm="ortho"), 1e-4)
        self._close(fire.fft.ifft(zc_f, norm="backward"), torch.fft.ifft(zc_t, norm="backward"), 1e-4)
        self._close(fire.fft.rfft(fire.from_torch(re)), torch.fft.rfft(re), 1e-4)
        self._close(
            fire.fft.irfft(fire.fft.rfft(fire.from_torch(re)), n=8),
            torch.fft.irfft(torch.fft.rfft(re), n=8),
            1e-4,
        )
        self._close(fire.fft.fft2(zc_f), torch.fft.fft2(zc_t), 1e-4)
        self._close(fire.fft.rfft2(fire.from_torch(re)), torch.fft.rfft2(re), 1e-4)
        self._close(
            fire.fft.irfft2(fire.fft.rfft2(fire.from_torch(re)), s=(2, 8)),
            torch.fft.irfft2(torch.fft.rfft2(re), s=(2, 8)),
            1e-4,
        )
        self._close(fire.fft.fftn(zc_f), torch.fft.fftn(zc_t), 1e-4)
        self._close(fire.fft.fftshift(fire.from_torch(re)), torch.fft.fftshift(re), 1e-6)
        self._close(fire.fft.ifftshift(fire.from_torch(re)), torch.fft.ifftshift(re), 1e-6)
        self._close(fire.fft.fftfreq(7, d=0.5), torch.fft.fftfreq(7, d=0.5), 1e-5)
        self._close(fire.fft.rfftfreq(7, d=0.5), torch.fft.rfftfreq(7, d=0.5), 1e-5)
        self._close(fire.hann_window(8), torch.hann_window(8), 1e-5)
        self._close(fire.hamming_window(8), torch.hamming_window(8), 1e-5)
        self._close(fire.blackman_window(8), torch.blackman_window(8), 1e-5)
        self._close(fire.bartlett_window(8), torch.bartlett_window(8), 1e-5)

        # STFT & iSTFT + Wirtinger backward parity
        sig_t = det_sin([16], 92.0, 1.0).requires_grad_(True)
        sig_f = fire.from_torch(sig_t.detach(), requires_grad=True)
        win_t = torch.hann_window(8)
        win_f = fire.hann_window(8)
        spec_t = torch.stft(sig_t, n_fft=8, hop_length=4, win_length=8, window=win_t, center=True, return_complex=True)
        spec_f = fire.stft(sig_f, n_fft=8, hop_length=4, win_length=8, window=win_f, center=True, return_complex=True)
        self._close(fire.real(spec_f), spec_t.real, 1e-4)
        self._close(fire.imag(spec_f), spec_t.imag, 1e-4)
        wr = det_sin(spec_t.shape, 77.0)
        wi = det_sin(spec_t.shape, 31.0)
        (spec_t.real * wr + spec_t.imag * wi).sum().backward()
        fire.sum(fire.real(spec_f) * fire.from_torch(wr) + fire.imag(spec_f) * fire.from_torch(wi)).backward()
        self._close(sig_f.grad, sig_t.grad, 1e-4)

        rec_t = torch.istft(spec_t.detach(), n_fft=8, hop_length=4, win_length=8, window=win_t, center=True, length=16)
        rec_f = fire.istft(spec_f.detach(), n_fft=8, hop_length=4, win_length=8, window=win_f, center=True, length=16)
        self._close(rec_f, rec_t, 1e-4)

        # Wirtinger backward parity on complex FFT
        zt = zc_t.clone().requires_grad_(True)
        zf = fire.from_torch(zc_t.detach(), requires_grad=True)
        ft_out, ff_out = torch.fft.fft(zt, norm="backward"), fire.fft.fft(zf, norm="backward")
        w2r, w2i = det_sin(ft_out.shape, 77.0), det_sin(ft_out.shape, 31.0)
        (ft_out.real * w2r + ft_out.imag * w2i).sum().backward()
        fire.sum(fire.real(ff_out) * fire.from_torch(w2r) + fire.imag(ff_out) * fire.from_torch(w2i)).backward()
        self._close(fire.real(zf.grad), zt.grad.real, 1e-4)
        self._close(fire.imag(zf.grad), zt.grad.imag, 1e-4)

    # ------------------------------------------------------------------
    # Group 14: Sparse COO/CSR SpMM, NestedTensor & Varlen SDPA
    # ------------------------------------------------------------------

    def test_sparse_and_nested_varlen_sdpa_parity(self) -> None:
        # Sparse COO coalesce & dense
        idx_t = torch.tensor([[1, 0, 1, 2], [2, 1, 2, 0]], dtype=torch.long)
        val_t = torch.tensor([1.5, -2.0, 0.5, 3.0], dtype=torch.float32)
        coo_t = torch.sparse_coo_tensor(idx_t, val_t, (3, 3)).coalesce()
        coo_f = fire.sparse.sparse_coo_tensor(
            fire.from_torch(idx_t.to(torch.int32)), fire.from_torch(val_t), (3, 3)
        ).coalesce()
        self.assertEqual(coo_f.nnz, coo_t._nnz())
        self._close(coo_f.to_dense(), coo_t.to_dense(), 1e-6)

        # Sparse CSR SpMM + sparse_addmm + backward parity
        crow_t = torch.tensor([0, 2, 3, 5], dtype=torch.int64)
        col_t = torch.tensor([0, 2, 1, 0, 3], dtype=torch.int64)
        vals_t = torch.tensor([1.0, -0.5, 2.0, 0.75, -1.25], dtype=torch.float32, requires_grad=True)
        b_t = det_sin([4, 3], 100.0, 1.0).requires_grad_(True)
        csr_t = torch.sparse_csr_tensor(crow_t, col_t, vals_t, size=(3, 4))
        ot = torch.matmul(csr_t.to_dense(), b_t)

        vals_f = fire.from_torch(vals_t.detach(), requires_grad=True)
        b_f = fire.from_torch(b_t.detach(), requires_grad=True)
        csr_f = fire.sparse.sparse_csr_tensor(
            fire.from_torch(crow_t.to(torch.int32)), fire.from_torch(col_t.to(torch.int32)), vals_f, (3, 4)
        )
        of = fire.sparse.spmm(csr_f, b_f)
        self._close(of, ot, 1e-5)
        w_loss_t(ot).backward()
        w_loss_f(of).backward()
        self._close(b_f.grad, b_t.grad, 1e-4)
        self._close(vals_f.grad, vals_t.grad, 1e-4)

        bias_t = det_sin([3, 3], 101.0, 0.5)
        self._close(
            fire.sparse.sparse_addmm(fire.from_torch(bias_t), csr_f, b_f.detach(), beta=0.5, alpha=1.5),
            0.5 * bias_t + 1.5 * ot.detach(),
            1e-5,
        )

        # NestedTensor to_padded_tensor + varlen_sdpa (`[T_i, H, D]` layout)
        s0, s1 = det_sin([2, 3], 102.0), det_sin([4, 3], 103.0)
        nt_f = fire.sparse.nested_tensor([fire.from_torch(s0), fire.from_torch(s1)])
        nt_t = torch.nested.nested_tensor([s0, s1])
        self._close(nt_f.to_padded_tensor(-1.0), nt_t.to_padded_tensor(-1.0), 1e-6)

        q_list = [det_sin([3, 2, 4], 104.0, 0.5), det_sin([5, 2, 4], 105.0, 0.5)]
        k_list = [det_sin([3, 2, 4], 106.0, 0.5), det_sin([5, 2, 4], 107.0, 0.5)]
        v_list = [det_sin([3, 2, 4], 108.0, 0.5), det_sin([5, 2, 4], 109.0, 0.5)]
        nq = fire.sparse.nested_tensor([fire.from_torch(q) for q in q_list])
        nk = fire.sparse.nested_tensor([fire.from_torch(k) for k in k_list])
        nv = fire.sparse.nested_tensor([fire.from_torch(v) for v in v_list])
        out_nt = fire.sparse.varlen_sdpa(nq, nk, nv, is_causal=True)
        for o_f, qt, kt, vt in zip(out_nt.unbind(), q_list, k_list, v_list):
            ref = F.scaled_dot_product_attention(
                qt.transpose(0, 1).unsqueeze(0),
                kt.transpose(0, 1).unsqueeze(0),
                vt.transpose(0, 1).unsqueeze(0),
                is_causal=True,
            ).squeeze(0).transpose(0, 1)
            self._close(o_f, ref, 1e-4)

    # ------------------------------------------------------------------
    # Group 14: Profiler, ExportedProgram & ONNX Wire Export
    # ------------------------------------------------------------------

    def test_profiler_export_and_onnx_parity(self) -> None:
        # 1. Profiler + record_function + Chrome Trace JSON
        with fire.profiler.profile() as prof:
            with fire.profiler.record_function("wave8_step"):
                _ = fire.matmul(fire.randn([2, 4], seed=1), fire.randn([4, 3], seed=2))
        trace = json.loads(prof.chrome_trace_json())
        self.assertIn("traceEvents", trace)
        self.assertTrue(any(ev.get("name") == "wave8_step" for ev in trace["traceEvents"]))
        self.assertGreater(len(prof.key_averages()), 0)

        # 2. ExportedProgram MLP + dynamic batch validation + save/load bundle + ONNX export/inspect
        x_dyn = det_sin([3, 4], 110.0, 1.0)
        x_oob = det_sin([9, 4], 111.0, 1.0)
        w1 = det_sin([6, 4], 112.0, 0.4)
        b1 = det_sin([6], 113.0, 0.1)
        w2 = det_sin([3, 6], 114.0, 0.4)
        b2 = det_sin([3], 115.0, 0.1)

        g = fire.compile.Graph()
        vx = g.input([2, 4], "f32")
        vw1 = g.input([4, 6], "f32")
        vb1 = g.input([6], "f32")
        vw2 = g.input([6, 3], "f32")
        vb2 = g.input([3], "f32")
        h = g.relu(g.add(g.matmul(vx, vw1), vb1))
        out_id = g.add(g.matmul(h, vw2), vb2)

        prog = fire.export.export_program(
            g,
            out_id,
            params=[
                ("w1_t", fire.from_torch(w1.t().contiguous())),
                ("b1", fire.from_torch(b1)),
                ("w2_t", fire.from_torch(w2.t().contiguous())),
                ("b2", fire.from_torch(b2)),
            ],
            user_input_specs=[fire.export.TensorSpec("x", [fire.export.Dim("B", 1, 8), 4], "f32")],
        )
        expected = F.linear(F.relu(F.linear(x_dyn, w1, b1)), w2, b2)
        y_dyn = prog(fire.from_torch(x_dyn))
        self._close(y_dyn, expected, 1e-5)

        with self.assertRaises(FireError) as ctx_oob:
            prog(fire.from_torch(x_oob))
        self.assertEqual(ctx_oob.exception.code, "INVALID_ARGUMENT")

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_dir = Path(tmpdir) / "mlp_bundle"
            prog.save(bundle_dir)
            reloaded = fire.export.load(bundle_dir)
            self._close(reloaded(fire.from_torch(x_dyn)), expected, 1e-5)

            onnx_bytes = fire.onnx.export_onnx(prog, opset=18)
            summary = fire.onnx.inspect_onnx(onnx_bytes)
            self.assertEqual(summary["ir_version"], 9)
            self.assertEqual(summary["opset_version"], 18)
            self.assertEqual(summary["num_initializers"], 4)
            self.assertTrue(any(op in ("MatMul", "Gemm") for op in summary["op_types"]))
            self.assertIn("Relu", summary["op_types"])

            onnx_path = Path(tmpdir) / "mlp.onnx"
            fire.onnx.export_onnx_file(prog, onnx_path, opset=18)
            self.assertEqual(fire.onnx.inspect_onnx(onnx_path)["num_initializers"], 4)

    # ------------------------------------------------------------------
    # Wave 8 Audit Remediation Regressions (M-C Major #1 + Minors #1,2,4,5,7)
    # ------------------------------------------------------------------

    def test_wave8_audit_remediation_regressions(self) -> None:
        # 1. M-C Major #1: SpectralNormLinear consecutive forward() calls in train() mode
        #    (SNGAN pattern) without VersionMismatch, matching torch parametrizations.spectral_norm.
        w_sn = det_sin([4, 6], 120.0, 0.5)
        b_sn = det_sin([4], 121.0, 0.2)
        x1_t = det_sin([3, 6], 122.0, 0.8)
        x2_t = det_sin([3, 6], 123.0, 0.8)
        u0 = F.normalize(det_sin([4], 124.0, 1.0), dim=0)
        for _ in range(30):
            v0 = F.normalize(w_sn.t() @ u0, dim=0, eps=1e-12)
            u0 = F.normalize(w_sn @ v0, dim=0, eps=1e-12)

        lin_t = torch.nn.Linear(6, 4)
        with torch.no_grad():
            lin_t.weight.copy_(w_sn)
            lin_t.bias.copy_(b_sn)
        sn_t = torch.nn.utils.parametrizations.spectral_norm(lin_t, n_power_iterations=1, eps=1e-12)
        with torch.no_grad():
            sn_t.parametrizations.weight[0]._u.copy_(u0)
            sn_t.parametrizations.weight[0]._v.copy_(v0)
        sn_t.train()

        lin_f = fire.nn.Linear.from_tensors(
            fire.from_torch(w_sn, requires_grad=True), fire.from_torch(b_sn, requires_grad=True)
        )
        sn_f = fire.nn.utils.spectral_norm(lin_f, n_power_iterations=1, eps=1e-12)
        sn_f.set_u_v(fire.from_torch(u0), fire.from_torch(v0))
        sn_f.train()

        xt1, xt2 = x1_t.clone().requires_grad_(True), x2_t.clone().requires_grad_(True)
        xf1, xf2 = fire.from_torch(x1_t, requires_grad=True), fire.from_torch(x2_t, requires_grad=True)
        yt1, yt2 = sn_t(xt1), sn_t(xt2)
        yf1, yf2 = sn_f(xf1), sn_f(xf2)
        self._close(yf1, yt1, 1e-4)
        self._close(yf2, yt2, 1e-4)
        (yt1 + yt2).sum().backward()
        fire.sum(yf1 + yf2).backward()
        self._close(xf1.grad, xt1.grad, 1e-4)
        self._close(xf2.grad, xt2.grad, 1e-4)
        self._close(sn_f.weight_orig.grad, sn_t.parametrizations.weight.original.grad, 1e-4)
        self._close(sn_f.bias.grad, sn_t.bias.grad, 1e-4)

        # 2. M-C Minor #5: MultiheadAttention returns post-dropout weights when need_weights=True.
        mha_d = fire.nn.MultiheadAttention(8, 2, dropout=0.5, batch_first=True, seed=7)
        mha_d.train()
        xq = fire.from_torch(det_sin([2, 6, 8], 125.0, 0.5))
        out_d, w_d = mha_d(xq, xq, xq, need_weights=True, average_attn_weights=False)
        self.assertIsNotNone(w_d)
        w_d_t = w_d.to_torch()
        self.assertTrue((w_d_t == 0.0).any().item(), "Expected dropped zero entries in post-dropout attn weights")
        with fire.no_grad():
            e = mha_d.embed_dim
            wv = mha_d.in_proj_weight.narrow(0, 2 * e, e)
            bv = mha_d.in_proj_bias.narrow(0, 2 * e, e)
            vp = (xq @ wv.transpose(0, 1) + bv).reshape(2, 6, 2, 4).transpose(1, 2)
            expected_out = mha_d.out_proj((w_d @ vp).transpose(1, 2).contiguous().reshape(2, 6, 8))
        self._close(out_d, expected_out.to_torch(), 1e-5)

        # 3. M-C Minor #1: Distribution scalar float/int inputs preserve f64 dtype/device.
        nt_f64 = torch.distributions.Normal(
            torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64)
        )
        nf_f64 = fire.distributions.Normal(
            fire.tensor(0.0, dtype="f64"), fire.tensor(1.0, dtype="f64")
        )
        val_f64 = torch.tensor(0.5, dtype=torch.float64)
        lp_f64 = nf_f64.log_prob(0.5)
        self.assertEqual(lp_f64.dtype, "f64")
        self._close(lp_f64, nt_f64.log_prob(val_f64), 1e-12)
        self._close(nf_f64.cdf(0.5), nt_f64.cdf(val_f64), 1e-12)
        self._close(nf_f64.icdf(0.5), nt_f64.icdf(val_f64), 1e-12)

        # 4. M-C Minor #2: LBFGS max_iter=0, history_size=0 (2 steps), and strong_wolfe max_eval cap.
        x_zero = fire.tensor([2.0, -1.0], requires_grad=True)
        opt_zero = fire.optim.LBFGS([x_zero], max_iter=0)

        def closure_zero() -> fire.Tensor:
            opt_zero.zero_grad()
            loss = fire.sum(x_zero * x_zero)
            loss.backward()
            return loss

        loss0 = opt_zero.step(closure_zero)
        self.assertAlmostEqual(float(loss0.item()), 5.0, places=5)

        x_h0 = fire.tensor([2.0, -1.0], requires_grad=True)
        opt_h0 = fire.optim.LBFGS([x_h0], lr=0.5, max_iter=2, history_size=0)

        def closure_h0() -> fire.Tensor:
            opt_h0.zero_grad()
            loss = fire.sum(x_h0 * x_h0)
            loss.backward()
            return loss

        l_before = float(opt_h0.step(closure_h0).item())
        l_after = float(opt_h0.step(closure_h0).item())
        self.assertLess(l_after, l_before)

        x_ls = fire.tensor([3.0, -2.0], requires_grad=True)
        opt_ls = fire.optim.LBFGS([x_ls], lr=1.0, max_iter=5, max_eval=3, line_search_fn="strong_wolfe")
        ls_calls = 0

        def closure_ls() -> fire.Tensor:
            nonlocal ls_calls
            ls_calls += 1
            opt_ls.zero_grad()
            loss = fire.sum(x_ls * x_ls * fire.tensor([1.0, 10.0]))
            loss.backward()
            return loss

        opt_ls.step(closure_ls)
        self.assertLessEqual(ls_calls, 4)

        # 5. M-C Minor #4: OneCycleLR clamped & monotonic at step == total_steps;
        #    ReduceLROnPlateau(threshold=1.5) improves on first finite metric.
        for strat in ("cos", "linear"):
            p_oc = fire.tensor([1.0], requires_grad=True)
            o_oc = fire.optim.SGD([p_oc], lr=0.1)
            s_oc = fire.optim.OneCycleLR(o_oc, max_lr=0.1, total_steps=10, pct_start=0.3, anneal_strategy=strat)
            lrs = [s_oc.get_last_lr()[0]]
            for _ in range(11):
                o_oc.step()
                s_oc.step()
                lrs.append(s_oc.get_last_lr()[0])
            # Decay phase starts at step 3; must be monotonic non-increasing and >= min_lr at step == 10 and 11.
            self.assertGreaterEqual(lrs[10], 0.0)
            self.assertAlmostEqual(lrs[10], s_oc.min_lrs[0], places=12)
            self.assertAlmostEqual(lrs[11], s_oc.min_lrs[0], places=12)
            for prev_lr, cur_lr in zip(lrs[3:11], lrs[4:12]):
                self.assertLessEqual(cur_lr, prev_lr + 1e-12)

        p_rp = fire.tensor([1.0], requires_grad=True)
        o_rp = fire.optim.SGD([p_rp], lr=0.1)
        s_rp = fire.optim.ReduceLROnPlateau(
            o_rp, mode="min", factor=0.5, patience=0, threshold=1.5, threshold_mode="rel"
        )
        s_rp.step(1.0)
        self.assertEqual(s_rp.best, 1.0)
        self.assertEqual(s_rp.num_bad_epochs, 0)
        self.assertAlmostEqual(s_rp.get_last_lr()[0], 0.1, places=12)

        # 6. M-C Minor #7: Canonical submodule identity in sys.modules.
        self.assertIs(fire.nn.utils, sys.modules["fire.nn.utils"])
        self.assertIs(fire.optim.lr_scheduler, sys.modules["fire.optim.lr_scheduler"])

    # ------------------------------------------------------------------
    # Wave 8 Structural Gate: <450-line budget + 1-to-1 bidirectional FFI parity
    # ------------------------------------------------------------------

    def test_wave8_structural_line_budget_and_full_ffi_symbol_parity(self) -> None:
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

        # 2. 1-to-1 bidirectional parity between ALL fire_* symbols bound in
        #    python/fire/{_ffi.py, _ffi_hp.py, _ffi_med.py} and ALL exported
        #    pub [unsafe] extern "C" fn fire_* across crates/fire-ffi/src/*.rs
        #    (including macro-expanded optimizer lifecycle exports).
        sym_re = re.compile(r"^fire_[a-z][a-z0-9_]*$")
        bound_symbols: set[str] = set()
        for ffi_name in ("_ffi.py", "_ffi_hp.py", "_ffi_med.py"):
            ffi_file = fire_pkg_dir / ffi_name
            tree = ast.parse(ffi_file.read_text(encoding="utf-8"), filename=str(ffi_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if sym_re.match(node.value) and node.value != "fire_ffi":
                        bound_symbols.add(node.value)
                elif isinstance(node, ast.Attribute) and sym_re.match(node.attr):
                    bound_symbols.add(node.attr)
        self.assertGreater(len(bound_symbols), 400)

        ffi_src_dir = REPO_ROOT / "crates" / "fire-ffi" / "src"
        direct_export_re = re.compile(r'\bpub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(fire_[a-zA-Z0-9_]+)\b')
        macro_block_re = re.compile(r"define_optimizer_lifecycle_ffi!\s*\{([^}]*)\}", re.DOTALL)
        macro_field_re = re.compile(r"\b(?:step|zero_grad|set_lr|free)\s*:\s*(fire_[a-zA-Z0-9_]+)\b")

        exported_symbols: set[str] = set()
        for rs_file in ffi_src_dir.glob("*.rs"):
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


if __name__ == "__main__":
    unittest.main()
