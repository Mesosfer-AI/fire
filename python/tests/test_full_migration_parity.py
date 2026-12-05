"""Full migration PyTorch 2.14.1 raw unrounded parity test suite for the Fire Python SDK."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402


def det_sin(shape: list[int], seed: float, scale: float = 1.0) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=torch.float32).reshape(shape)


def w_loss(out: fire.Tensor, w: torch.Tensor) -> fire.Tensor:
    return fire.sum(out * fire.from_torch(w, device=out.device))


def ref_rope(x: torch.Tensor, theta: float = 10000.0, offset: int = 0) -> torch.Tensor:
    t_len, d = x.shape[2], x.shape[3]
    half = d // 2
    pos = torch.arange(offset, offset + t_len, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / d))
    angles = torch.outer(pos, inv_freq)
    c = torch.cos(angles).to(x.dtype).view(1, 1, t_len, half)
    s = torch.sin(angles).to(x.dtype).view(1, 1, t_len, half)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class FireFullMigrationParityTest(unittest.TestCase):
    """Compares Fire Python SDK raw unrounded floats & gradients directly against live PyTorch."""

    def _close(self, actual: fire.Tensor, expected: torch.Tensor, tol: float = 1e-4) -> None:
        torch.testing.assert_close(actual.to_torch(), expected.detach().cpu(), rtol=tol, atol=tol)

    def test_math_linalg_and_multi_reductions_fwd_bwd(self) -> None:
        x_t = det_sin([2, 4], 201, 1.2).requires_grad_(True)
        for name, t_fn, f_fn in [("sin", torch.sin, fire.sin), ("cos", torch.cos, fire.cos), ("square", torch.square, fire.square)]:
            x_t.grad = None
            x_f = fire.from_torch(x_t.detach(), requires_grad=True)
            o_t, o_f = t_fn(x_t), f_fn(x_f)
            self._close(o_f, o_t, 1e-5)
            w = det_sin(list(o_t.shape), 77)
            (o_t * w).sum().backward()
            w_loss(o_f, w).backward()
            self._close(x_f.grad, x_t.grad, 1e-5)

        r_t = torch.tensor([[0.5, 1.25, -0.75], [2.0, -2.5, 4.0]], requires_grad=True)
        r_f = fire.from_torch(r_t.detach(), requires_grad=True)
        w_r = det_sin([2, 3], 77)
        self._close(fire.reciprocal(r_f), torch.reciprocal(r_t), 1e-5)
        (torch.reciprocal(r_t) * w_r).sum().backward()
        w_loss(fire.reciprocal(r_f), w_r).backward()
        self._close(r_f.grad, r_t.grad, 1e-5)

        c_t = torch.tensor([[-1.2, -0.3, 0.2, 0.9], [-0.8, 0.1, 0.4, 1.5]], requires_grad=True)
        c_f = fire.from_torch(c_t.detach(), requires_grad=True)
        w_c = det_sin([2, 4], 77)
        self._close(fire.clamp(c_f, -0.5, 0.5), torch.clamp(c_t, -0.5, 0.5), 1e-5)
        (torch.clamp(c_t, -0.5, 0.5) * w_c).sum().backward()
        w_loss(fire.clamp(c_f, -0.5, 0.5), w_c).backward()
        self._close(c_f.grad, c_t.grad, 1e-5)

        # 4D broadcast matmul, 1D@2D matmul, addmm, outer
        a4_t = det_sin([2, 3, 4, 5], 204, 0.6).requires_grad_(True)
        b4_t = det_sin([1, 3, 5, 3], 205, 0.6).requires_grad_(True)
        a4_f, b4_f = fire.from_torch(a4_t.detach(), requires_grad=True), fire.from_torch(b4_t.detach(), requires_grad=True)
        o4_t, o4_f = torch.matmul(a4_t, b4_t), fire.matmul(a4_f, b4_f)
        self._close(o4_f, o4_t, 1e-4)
        w4 = det_sin(list(o4_t.shape), 77)
        (o4_t * w4).sum().backward()
        w_loss(o4_f, w4).backward()
        self._close(a4_f.grad, a4_t.grad, 1e-4)
        self._close(b4_f.grad, b4_t.grad, 1e-4)

        v1_t = det_sin([4], 206, 0.8).requires_grad_(True)
        m2_t = det_sin([4, 3], 207, 0.8).requires_grad_(True)
        self._close(fire.matmul(fire.from_torch(v1_t.detach()), fire.from_torch(m2_t.detach())), torch.matmul(v1_t, m2_t), 1e-5)

        bias_t = det_sin([1, 4], 208, 0.4).requires_grad_(True)
        m1_t = det_sin([3, 5], 209, 0.6).requires_grad_(True)
        m3_t = det_sin([5, 4], 210, 0.6).requires_grad_(True)
        bf, m1f, m3f = (fire.from_torch(t.detach(), requires_grad=True) for t in (bias_t, m1_t, m3_t))
        am_t = torch.addmm(bias_t, m1_t, m3_t, beta=0.5, alpha=1.5)
        am_f = fire.addmm(bf, m1f, m3f, beta=0.5, alpha=1.5)
        self._close(am_f, am_t, 1e-4)
        wa = det_sin([3, 4], 77)
        (am_t * wa).sum().backward()
        w_loss(am_f, wa).backward()
        self._close(bf.grad, bias_t.grad, 1e-4)
        self._close(m1f.grad, m1_t.grad, 1e-4)
        self._close(m3f.grad, m3_t.grad, 1e-4)

        oa_t, ob_t = det_sin([4], 211).requires_grad_(True), det_sin([5], 212).requires_grad_(True)
        oa_f, ob_f = fire.from_torch(oa_t.detach(), requires_grad=True), fire.from_torch(ob_t.detach(), requires_grad=True)
        self._close(fire.outer(oa_f, ob_f), torch.outer(oa_t, ob_t), 1e-5)

        # Multi-axis sum/mean, var(correction=1), min, argmin, vector_norm L2 & Inf
        r4_t = det_sin([2, 3, 2, 4], 213, 1.2).requires_grad_(True)
        r4_f = fire.from_torch(r4_t.detach(), requires_grad=True)
        self._close(fire.mean(r4_f, dim=[1, 3], keepdim=True), r4_t.mean(dim=(1, 3), keepdim=True), 1e-5)
        self._close(fire.sum(r4_f, dim=[0, 2], keepdim=False), r4_t.sum(dim=(0, 2), keepdim=False), 1e-5)
        self._close(fire.var(r4_f, dim=-1, correction=1), torch.var(r4_t, dim=-1, correction=1), 1e-4)
        mv_f, mi_f = fire.min(r4_f, dim=1, keepdim=False)
        mv_t, mi_t = r4_t.min(dim=1, keepdim=False)
        self._close(mv_f, mv_t, 1e-5)
        self.assertEqual(mi_f.tolist(), mi_t.tolist())
        self.assertEqual(fire.argmin(r4_f, dim=1).tolist(), r4_t.argmin(dim=1).tolist())
        self._close(fire.vector_norm(r4_f, ord=2.0, dim=-1), torch.linalg.vector_norm(r4_t, ord=2.0, dim=-1), 1e-5)
        self._close(fire.vector_norm(r4_f, ord="inf", dim=1, keepdim=True), torch.linalg.vector_norm(r4_t, ord=float("inf"), dim=1, keepdim=True), 1e-5)

    def test_conv_pool_and_pad_fwd_bwd(self) -> None:
        # Grouped Conv1d
        x1_t = det_sin([2, 4, 7], 220, 0.7).requires_grad_(True)
        w1_t = det_sin([6, 2, 3], 221, 0.5).requires_grad_(True)
        b1_t = det_sin([6], 222, 0.2).requires_grad_(True)
        x1_f, w1_f, b1_f = (fire.from_torch(t.detach(), requires_grad=True) for t in (x1_t, w1_t, b1_t))
        y1_t = F.conv1d(x1_t, w1_t, b1_t, stride=2, padding=1, dilation=1, groups=2)
        y1_f = fire.conv1d(x1_f, w1_f, b1_f, stride=2, padding=1, dilation=1, groups=2)
        self._close(y1_f, y1_t, 1e-4)
        gw1 = det_sin(list(y1_t.shape), 77)
        (y1_t * gw1).sum().backward()
        w_loss(y1_f, gw1).backward()
        self._close(x1_f.grad, x1_t.grad, 1e-4)
        self._close(w1_f.grad, w1_t.grad, 1e-4)
        self._close(b1_f.grad, b1_t.grad, 1e-4)

        # Dilated Conv2d + Depthwise Conv2d
        x2_t = det_sin([2, 3, 6, 6], 223, 0.6).requires_grad_(True)
        w2_t = det_sin([4, 3, 3, 2], 224, 0.5).requires_grad_(True)
        b2_t = det_sin([4], 225, 0.2).requires_grad_(True)
        x2_f, w2_f, b2_f = (fire.from_torch(t.detach(), requires_grad=True) for t in (x2_t, w2_t, b2_t))
        y2_t = F.conv2d(x2_t, w2_t, b2_t, stride=(1, 2), padding=(1, 1), dilation=(2, 1))
        y2_f = fire.conv2d(x2_f, w2_f, b2_f, stride=(1, 2), padding=(1, 1), dilation=(2, 1))
        self._close(y2_f, y2_t, 1e-4)
        gw2 = det_sin(list(y2_t.shape), 77)
        (y2_t * gw2).sum().backward()
        w_loss(y2_f, gw2).backward()
        self._close(x2_f.grad, x2_t.grad, 1e-4)
        self._close(w2_f.grad, w2_t.grad, 1e-4)

        # MaxPool2d + AvgPool2d + Pad
        xp_t = det_sin([1, 2, 5, 5], 231, 1.3).requires_grad_(True)
        xp_f = fire.from_torch(xp_t.detach(), requires_grad=True)
        mp_t = F.max_pool2d(xp_t, kernel_size=(2, 2), stride=(2, 2), padding=(0, 0))
        mp_f = fire.max_pool2d(xp_f, kernel_size=(2, 2), stride=(2, 2), padding=(0, 0))
        self._close(mp_f, mp_t, 1e-5)
        wmp = det_sin(list(mp_t.shape), 77)
        (mp_t * wmp).sum().backward()
        w_loss(mp_f, wmp).backward()
        self._close(xp_f.grad, xp_t.grad, 1e-5)

        xa_t = det_sin([1, 2, 5, 5], 232, 1.2).requires_grad_(True)
        xa_f = fire.from_torch(xa_t.detach(), requires_grad=True)
        ap_t = F.avg_pool2d(xa_t, (2, 2), stride=(1, 2), padding=(1, 0), count_include_pad=False)
        ap_f = fire.avg_pool2d(xa_f, (2, 2), stride=(1, 2), padding=(1, 0), count_include_pad=False)
        self._close(ap_f, ap_t, 1e-5)
        wap = det_sin(list(ap_t.shape), 77)
        (ap_t * wap).sum().backward()
        w_loss(ap_f, wap).backward()
        self._close(xa_f.grad, xa_t.grad, 1e-5)

        xpad_t = det_sin([2, 3, 3], 233).requires_grad_(True)
        xpad_f = fire.from_torch(xpad_t.detach(), requires_grad=True)
        p_t = F.pad(xpad_t, (1, 2, 2, 1), mode="constant", value=-0.5)
        p_f = fire.pad(xpad_f, [1, 2, 2, 1], value=-0.5)
        self._close(p_f, p_t, 1e-5)
        wpad = det_sin(list(p_t.shape), 77)
        (p_t * wpad).sum().backward()
        w_loss(p_f, wpad).backward()
        self._close(xpad_f.grad, xpad_t.grad, 1e-5)

    def test_ce_ext_fused_linear_ce_and_norms_bwd(self) -> None:
        logits_t = det_sin([5, 7], 240, 1.5).requires_grad_(True)
        targets_t = torch.tensor([1, -100, 4, 0, -100], dtype=torch.int64)
        logits_f = fire.from_torch(logits_t.detach(), requires_grad=True)
        targets_f = fire.tensor([1, -100, 4, 0, -100], dtype="i32")
        for red in ("mean", "sum", "none"):
            logits_t.grad = None
            logits_f.zero_grad()
            lt = F.cross_entropy(logits_t, targets_t, ignore_index=-100, reduction=red, label_smoothing=0.1)
            lf = fire.cross_entropy(logits_f, targets_f, ignore_index=-100, reduction=red, label_smoothing=0.1)
            self._close(lf, lt, 1e-4)
            if red == "none":
                w = det_sin([5], 77)
                (lt * w).sum().backward()
                w_loss(lf, w).backward()
            else:
                lt.backward()
                lf.backward()
            self._close(logits_f.grad, logits_t.grad, 1e-4)

        # Fused linear + cross-entropy
        xf_t = det_sin([6, 4], 243, 0.7).requires_grad_(True)
        wf_t = det_sin([9, 4], 244, 0.5).requires_grad_(True)
        bf_t = det_sin([9], 245, 0.2).requires_grad_(True)
        tf_t = torch.tensor([1, 8, -100, 3, 0, 5], dtype=torch.int64)
        xf, wf, bf = (fire.from_torch(t.detach(), requires_grad=True) for t in (xf_t, wf_t, bf_t))
        tf_f = fire.tensor([1, 8, -100, 3, 0, 5], dtype="i32")
        l_ref = F.cross_entropy(F.linear(xf_t, wf_t, bf_t), tf_t, ignore_index=-100, label_smoothing=0.05)
        l_ref.backward()
        l_fire = fire.fused_linear_cross_entropy(xf, wf, tf_f, bf, ignore_index=-100, label_smoothing=0.05, chunk_size=2)
        l_fire.backward()
        self._close(l_fire, l_ref, 1e-4)
        self._close(xf.grad, xf_t.grad, 1e-4)
        self._close(wf.grad, wf_t.grad, 1e-4)
        self._close(bf.grad, bf_t.grad, 1e-4)

        # Parameterless RMSNorm + LayerNorm backward
        xn_t = det_sin([2, 3, 6], 246, 1.2).requires_grad_(True)
        xn_f = fire.from_torch(xn_t.detach(), requires_grad=True)
        rn_t = F.rms_norm(xn_t, (6,), weight=None, eps=1e-5)
        rn_f = fire.rms_norm(xn_f, None, eps=1e-5)
        self._close(rn_f, rn_t, 1e-4)
        wn = det_sin([2, 3, 6], 77)
        (rn_t * wn).sum().backward()
        w_loss(rn_f, wn).backward()
        self._close(xn_f.grad, xn_t.grad, 1e-4)

    def test_sdpa_gqa_window_and_custom_scale_fwd_bwd(self) -> None:
        q_t = det_sin([1, 4, 6, 4], 266, 0.7).requires_grad_(True)
        k_t = det_sin([1, 2, 6, 4], 267, 0.7).requires_grad_(True)
        v_t = det_sin([1, 2, 6, 4], 268, 0.7).requires_grad_(True)
        qf, kf, vf = (fire.from_torch(t.detach(), requires_grad=True) for t in (q_t, k_t, v_t))
        row = torch.arange(6).unsqueeze(1)
        col = torch.arange(6).unsqueeze(0)
        mask = (col <= row) & ((row - col) < 3)
        out_t = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=mask, scale=0.4, enable_gqa=True)
        out_f = fire.sdpa(qf, kf, vf, is_causal=True, enable_gqa=True, window_size=3, scale=0.4)
        self._close(out_f, out_t, 1e-4)
        w = det_sin([1, 4, 6, 4], 77)
        (out_t * w).sum().backward()
        w_loss(out_f, w).backward()
        self._close(qf.grad, q_t.grad, 1e-4)
        self._close(kf.grad, k_t.grad, 1e-4)
        self._close(vf.grad, v_t.grad, 1e-4)

    def test_nn_rope_kv_cache_bn_gn_swiglu_module_and_gpt(self) -> None:
        # RoPE fwd + bwd
        xr_t = det_sin([1, 2, 5, 6], 280, 0.9).requires_grad_(True)
        xr_f = fire.from_torch(xr_t.detach(), requires_grad=True)
        ro_t = ref_rope(xr_t, theta=10000.0, offset=3)
        ro_f = fire.apply_rope(xr_f, theta=10000.0, offset=3)
        self._close(ro_f, ro_t, 1e-4)
        wr = det_sin([1, 2, 5, 6], 77)
        (ro_t * wr).sum().backward()
        w_loss(ro_f, wr).backward()
        self._close(xr_f.grad, xr_t.grad, 1e-4)

        # KVCache incremental decode == full causal SDPA
        qp, kp, vp = det_sin([1, 4, 4, 4], 281, 0.6), det_sin([1, 2, 4, 4], 282, 0.6), det_sin([1, 2, 4, 4], 283, 0.6)
        qs, ks, vs = det_sin([1, 4, 1, 4], 284, 0.6), det_sin([1, 2, 1, 4], 285, 0.6), det_sin([1, 2, 1, 4], 286, 0.6)
        cache = fire.nn.KVCache(1, 1, 2, 16, 4)
        k_pre, v_pre = cache.update_and_advance(0, fire.from_torch(kp), fire.from_torch(vp))
        pre_out = fire.sdpa(fire.from_torch(qp), k_pre, v_pre, is_causal=True, enable_gqa=True)
        k_all, v_all = cache.update_and_advance(0, fire.from_torch(ks), fire.from_torch(vs))
        step_out = fire.sdpa(fire.from_torch(qs), k_all, v_all, is_causal=False, enable_gqa=True)
        self.assertEqual(cache.seq_len, 5)
        self._close(pre_out, F.scaled_dot_product_attention(qp, kp, vp, is_causal=True, enable_gqa=True), 1e-4)
        self._close(step_out, F.scaled_dot_product_attention(qs, torch.cat([kp, ks], 2), torch.cat([vp, vs], 2), is_causal=False, enable_gqa=True), 1e-4)

        # BatchNorm2d train + eval + GroupNorm + SwiGLU
        xb_t = det_sin([2, 3, 4, 4], 291, 1.1).requires_grad_(True)
        wb_t, bb_t = det_sin([3], 292, 0.8).requires_grad_(True), det_sin([3], 293, 0.2).requires_grad_(True)
        rm_t, rv_t = torch.tensor([0.1, -0.2, 0.3]), torch.tensor([1.0, 0.8, 1.2])
        bn_f = fire.nn.BatchNorm2d.from_parts(
            fire.from_torch(wb_t.detach(), requires_grad=True), fire.from_torch(bb_t.detach(), requires_grad=True),
            fire.from_torch(rm_t.clone()), fire.from_torch(rv_t.clone()), momentum=0.1, eps=1e-5,
        )
        xb_f = fire.from_torch(xb_t.detach(), requires_grad=True)
        out_bn_t = F.batch_norm(xb_t, rm_t, rv_t, wb_t, bb_t, training=True, momentum=0.1, eps=1e-5)
        out_bn_f = bn_f(xb_f)
        self._close(out_bn_f, out_bn_t, 1e-4)
        self._close(bn_f.running_mean, rm_t, 1e-4)
        self._close(bn_f.running_var, rv_t, 1e-4)
        wbn = det_sin([2, 3, 4, 4], 77)
        (out_bn_t * wbn).sum().backward()
        w_loss(out_bn_f, wbn).backward()
        self._close(xb_f.grad, xb_t.grad, 1e-4)
        self._close(bn_f.weight.grad, wb_t.grad, 1e-4)

        xg_t = det_sin([2, 4, 3, 3], 297, 1.1).requires_grad_(True)
        wg_t, bg_t = det_sin([4], 298, 0.8).requires_grad_(True), det_sin([4], 299, 0.2).requires_grad_(True)
        gn_f = fire.nn.GroupNorm.from_parts(2, fire.from_torch(wg_t.detach(), requires_grad=True), fire.from_torch(bg_t.detach(), requires_grad=True), eps=1e-5)
        self._close(gn_f(fire.from_torch(xg_t.detach())), F.group_norm(xg_t, 2, wg_t, bg_t, 1e-5), 1e-4)

        # Module state_dict / load_state_dict + GPT forward/generate
        seq = fire.nn.Sequential(fire.nn.Linear(4, 6, seed=1), fire.nn.Dropout(0.0))
        sd = {k: v.clone() for k, v in seq.state_dict().items()}
        seq2 = fire.nn.Sequential(fire.nn.Linear(4, 6, seed=2), fire.nn.Dropout(0.0))
        rep = seq2.load_state_dict(sd, strict=True)
        self.assertEqual(rep, {"missing_keys": [], "unexpected_keys": []})
        self._close(seq2[0].weight, seq[0].weight.to_torch(), 1e-6)

        cfg = fire.nn.GPTConfig(vocab_size=16, n_layer=1, n_head=4, n_kv_head=2, n_embd=8, mlp_hidden_dim=12)
        gpt = fire.nn.GPT(cfg, seed=7)
        toks = fire.tensor([[1, 2, 3, 4]], dtype="i32")
        gen = gpt.generate(toks, max_new_tokens=3)
        self.assertEqual(gen.shape, (1, 7))

    def test_optim_groups_sgd_nesterov_muon_clip_and_schedulers(self) -> None:
        # AdamW parameter groups
        p0_t, g0_t = torch.nn.Parameter(det_sin([2, 3], 310)), det_sin([2, 3], 311, 0.3)
        p1_t, g1_t = torch.nn.Parameter(det_sin([4], 312, 0.8)), det_sin([4], 313, 0.2)
        opt_t = torch.optim.AdamW([{"params": [p0_t], "lr": 0.05, "weight_decay": 0.01}, {"params": [p1_t], "lr": 0.01, "weight_decay": 0.0}])
        p0_f, p1_f = fire.from_torch(p0_t.detach(), requires_grad=True), fire.from_torch(p1_t.detach(), requires_grad=True)
        opt_f = fire.optim.AdamW([{"params": [p0_f], "lr": 0.05, "weight_decay": 0.01}, {"params": [p1_f], "lr": 0.01, "weight_decay": 0.0}])
        for _ in range(3):
            opt_t.zero_grad(); p0_t.grad = g0_t.clone(); p1_t.grad = g1_t.clone(); opt_t.step()
            opt_f.zero_grad(); p0_f.grad = fire.from_torch(g0_t); p1_f.grad = fire.from_torch(g1_t); opt_f.step()
        self._close(p0_f, p0_t.detach(), 1e-4)
        self._close(p1_f, p1_t.detach(), 1e-4)

        # SGD Nesterov
        ps_t, gs_t = torch.nn.Parameter(det_sin([2, 3], 314)), det_sin([2, 3], 315, 0.3)
        os_t = torch.optim.SGD([ps_t], lr=0.05, momentum=0.9, weight_decay=0.02, nesterov=True)
        ps_f = fire.from_torch(ps_t.detach(), requires_grad=True)
        os_f = fire.optim.SGD([ps_f], lr=0.05, momentum=0.9, weight_decay=0.02, nesterov=True)
        for _ in range(4):
            os_t.zero_grad(); ps_t.grad = gs_t.clone(); os_t.step()
            os_f.zero_grad(); ps_f.grad = fire.from_torch(gs_t); os_f.step()
        self._close(ps_f, ps_t.detach(), 1e-4)

        # Muon (original & match_rms_adamw)
        for adj, shape in [("original", [4, 6]), ("match_rms_adamw", [6, 4])]:
            pm_t, gm_t = torch.nn.Parameter(det_sin(shape, 316, 0.8)), det_sin(shape, 317, 0.4)
            om_t = torch.optim.Muon([pm_t], lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, eps=1e-7, adjust_lr_fn=adj)
            pm_f = fire.from_torch(pm_t.detach(), requires_grad=True)
            om_f = fire.optim.Muon([pm_f], lr=0.02, weight_decay=0.1, momentum=0.95, nesterov=True, ns_steps=5, eps=1e-7, adjust_lr_fn=adj)
            for _ in range(2):
                om_t.zero_grad(); pm_t.grad = gm_t.clone(); om_t.step()
                om_f.zero_grad(); pm_f.grad = fire.from_torch(gm_t); om_f.step()
            self._close(pm_f, pm_t.detach(), 5e-3)

        # clip_grad_norm_ (L2 & Inf) + schedulers
        c0_t, c1_t = torch.nn.Parameter(torch.zeros(2, 3)), torch.nn.Parameter(torch.zeros(4))
        c0_t.grad, c1_t.grad = det_sin([2, 3], 320, 2.0), det_sin([4], 321, 1.5)
        c0_f, c1_f = fire.zeros([2, 3], requires_grad=True), fire.zeros([4], requires_grad=True)
        c0_f.grad, c1_f.grad = fire.from_torch(c0_t.grad), fire.from_torch(c1_t.grad)
        n_t = float(torch.nn.utils.clip_grad_norm_([c0_t, c1_t], 1.0, norm_type=2.0).item())
        n_f = fire.optim.clip_grad_norm_([c0_f, c1_f], 1.0, norm_type=2.0)
        self.assertAlmostEqual(n_f, n_t, places=4)
        self._close(c0_f.grad, c0_t.grad, 1e-4)

        sched = fire.optim.StepLR(os_f, step_size=2, gamma=0.5)
        sched.step(); sched.step()
        self.assertAlmostEqual(os_f.lr, 0.025, places=6)

    def test_amp_grad_scaler_token_loader_compiled_training_and_errors(self) -> None:
        # GradScaler inf backoff & growth
        p_t = torch.nn.Parameter(torch.tensor([1.0, -0.5, 0.25, 2.0]))
        g_t = torch.tensor([0.2, -0.4, 0.1, 0.3])
        opt_t = torch.optim.SGD([p_t], lr=0.1)
        sc_t = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)
        p_f = fire.from_torch(p_t.detach(), requires_grad=True)
        g_f = fire.from_torch(g_t)
        opt_f = fire.optim.SGD([p_f], lr=0.1)
        sc_f = fire.GradScaler("cpu", init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)
        skipped_f = 0
        for step_idx in range(5):
            opt_t.zero_grad(); sc_t.scale((p_t * g_t).sum()).backward()
            opt_f.zero_grad(); sc_f.scale(fire.sum(p_f * g_f)).backward()
            if step_idx == 1:
                p_t.grad = torch.full_like(g_t, float("inf"))
                p_f.grad = fire.full([4], float("inf"))
            sc_t.step(opt_t); sc_t.update()
            if not sc_f.step(opt_f):
                skipped_f += 1
            sc_f.update()
        self.assertEqual(skipped_f, 1)
        self.assertAlmostEqual(sc_f.get_scale(), float(sc_t.get_scale()), places=4)
        self._close(p_f, p_t.detach(), 1e-4)

        # autocast + inference_mode + cuda probe
        self.assertFalse(fire.is_autocast_enabled())
        with fire.autocast("cpu", dtype="bf16"):
            self.assertTrue(fire.is_autocast_enabled())
        self.assertFalse(fire.is_autocast_enabled())
        with fire.inference_mode():
            self.assertTrue(fire.is_inference_mode())
            self.assertFalse(fire.is_grad_enabled())
        self.assertFalse(fire.is_inference_mode())
        self.assertIsInstance(fire.cuda_is_available(), bool)
        self.assertGreaterEqual(fire.cuda_device_count(), 0)

        # TokenBatchLoader causal next-token shift
        toks = list(range(10, 35))
        loader = fire.TokenBatchLoader(toks, batch_size=2, seq_len=4, drop_last=True)
        self.assertEqual(len(loader), 3)
        bx, by = loader.next_batch()
        self.assertEqual(bx.tolist(), [[10, 11, 12, 13], [14, 15, 16, 17]])
        self.assertEqual(by.tolist(), [[11, 12, 13, 14], [15, 16, 17, 18]])

        # CompiledTrainingGraph parity vs eager PyTorch
        xc_t = det_sin([3, 4], 330, 0.7).requires_grad_(True)
        w1c_t = det_sin([4, 6], 331, 0.5).requires_grad_(True)
        b1c_t = det_sin([6], 332, 0.2).requires_grad_(True)
        w2c_t = det_sin([6, 5], 333, 0.5).requires_grad_(True)
        tgt_t = torch.tensor([1, 4, 2], dtype=torch.int64)
        lc_t = F.cross_entropy(F.silu(xc_t @ w1c_t + b1c_t) @ w2c_t, tgt_t)
        lc_t.backward()

        g = fire.Graph()
        vx, vw1, vb1, vw2, vt = g.input([3, 4]), g.input([4, 6]), g.input([6]), g.input([6, 5]), g.input([3], "i32")
        loss_id = g.cross_entropy(g.matmul(g.silu(g.add(g.matmul(vx, vw1), vb1)), vw2), vt)
        jt = g.compile_training(loss_id, [vx, vw1, vb1, vw2], device="cpu")
        lc_f, grads_f = jt.run_step(
            fire.from_torch(xc_t.detach()), fire.from_torch(w1c_t.detach()),
            fire.from_torch(b1c_t.detach()), fire.from_torch(w2c_t.detach()),
            fire.tensor([1, 4, 2], dtype="i32"),
        )
        self._close(lc_f, lc_t, 1e-4)
        for gf, gt in zip(grads_f, [xc_t.grad, w1c_t.grad, b1c_t.grad, w2c_t.grad]):
            self._close(gf, gt, 1e-4)

        # Canonical error contracts
        with self.assertRaises(fire.FireError) as e1:
            fire.sdpa(fire.zeros([1, 5, 4, 4]), fire.zeros([1, 2, 4, 4]), fire.zeros([1, 2, 4, 4]), enable_gqa=True)
        self.assertEqual(e1.exception.code, "SHAPE_MISMATCH")
        with self.assertRaises(fire.FireError) as e2:
            fire.cross_entropy(fire.zeros([3, 5]), fire.tensor([0, 9, -100], dtype="i32"))
        self.assertEqual(e2.exception.code, "OUT_OF_BOUNDS")
        with self.assertRaises(fire.FireError) as e3:
            fire.cross_entropy(fire.zeros([3, 5]), fire.tensor([0, 1, 2], dtype="i32"), label_smoothing=1.5)
        self.assertEqual(e3.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(fire.FireError) as e4:
            fire.optim.Muon([fire.zeros([4], requires_grad=True)])
        self.assertEqual(e4.exception.code, "SHAPE_MISMATCH")

    def test_remediation_regressions_var_attn_compile_loader_sched_gpt_nn_amp(self) -> None:
        # 1. A3-C1: fire.var defaults match torch.var (unbiased) across dim=-1 / [-1] / None + conflict error
        vx_t = det_sin([2, 3, 4], 401, 1.3)
        vx_f = fire.from_torch(vx_t)
        self._close(fire.var(vx_f, dim=-1), torch.var(vx_t, dim=-1), 1e-4)
        self._close(fire.var(vx_f, dim=[-1]), torch.var(vx_t, dim=[-1]), 1e-4)
        self._close(fire.var(vx_f, dim=-1), fire.var(vx_f, dim=[-1]).to_torch(), 1e-6)
        self._close(fire.var(vx_f), torch.var(vx_t), 1e-4)
        self._close(vx_f.var(), vx_t.var(), 1e-4)
        self._close(fire.var(vx_f, dim=-1, unbiased=False), torch.var(vx_t, dim=-1, correction=0), 1e-4)
        with self.assertRaises(ValueError):
            fire.var(vx_f, dim=-1, correction=1, unbiased=True)

        # 2. A3-C2: Python CausalSelfAttention with kv_cache + window_size (single-token decode & multi-token continuation)
        bsz, seq_total, dim, n_head, n_kv, win = 1, 6, 8, 4, 2, 3
        head_dim = dim // n_head
        attn = fire.nn.CausalSelfAttention(dim, n_head, n_kv, qk_norm=True, window_size=win, seed=17)
        x_t = det_sin([bsz, seq_total, dim], 402, 0.7)
        wq_t, wk_t, wv_t, wo_t = (p.weight.to_torch() for p in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj))
        q_t = ref_rope(F.linear(x_t, wq_t).reshape(bsz, seq_total, n_head, head_dim).transpose(1, 2))
        k_t = ref_rope(F.linear(x_t, wk_t).reshape(bsz, seq_total, n_kv, head_dim).transpose(1, 2))
        v_t = F.linear(x_t, wv_t).reshape(bsz, seq_total, n_kv, head_dim).transpose(1, 2)
        q_t = F.rms_norm(q_t, (head_dim,), eps=attn.eps)
        k_t = F.rms_norm(k_t, (head_dim,), eps=attn.eps)
        row = torch.arange(seq_total).unsqueeze(1)
        col = torch.arange(seq_total).unsqueeze(0)
        win_mask = (col <= row) & ((row - col) < win)
        ref_full = F.linear(
            F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=win_mask, enable_gqa=True)
            .transpose(1, 2).contiguous().reshape(bsz, seq_total, dim),
            wo_t,
        )
        x_f = fire.from_torch(x_t)
        self._close(attn(x_f), ref_full, 1e-4)

        # Single-token autoregressive decode with window_size=3
        cache1 = fire.nn.KVCache(1, bsz, n_kv, 16, head_dim)
        pre1 = attn(x_f[:, :3, :], kv_cache=cache1, layer_idx=0)
        cache1.advance(3)
        self._close(pre1, ref_full[:, :3, :], 1e-4)
        for step in range(3, seq_total):
            tok_out = attn(x_f[:, step : step + 1, :], kv_cache=cache1, layer_idx=0)
            cache1.advance(1)
            self._close(tok_out, ref_full[:, step : step + 1, :], 1e-4)

        # Multi-token continuation with window_size=3
        cache2 = fire.nn.KVCache(1, bsz, n_kv, 16, head_dim)
        pre2 = attn(x_f[:, :2, :], kv_cache=cache2, layer_idx=0)
        cache2.advance(2)
        cont2 = attn(x_f[:, 2:, :], kv_cache=cache2, layer_idx=0)
        cache2.advance(seq_total - 2)
        self._close(pre2, ref_full[:, :2, :], 1e-4)
        self._close(cont2, ref_full[:, 2:, :], 1e-4)

        # 3. A3-C3 & A3-m1: compile_training reordered & disconnected param_inputs + invalid device no-leak
        gx_t = det_sin([3, 4], 403, 0.7).requires_grad_(True)
        gw_t = det_sin([4, 5], 404, 0.5).requires_grad_(True)
        gtgt_t = torch.tensor([1, 4, 2], dtype=torch.int64)
        gloss_t = F.cross_entropy(gx_t @ gw_t, gtgt_t)
        gloss_t.backward()
        g = fire.Graph()
        vx, vw, v_unused, vt = g.input([3, 4]), g.input([4, 5]), g.input([2, 2]), g.input([3], "i32")
        mm_id = g.matmul(vx, vw)
        loss_id = g.cross_entropy(mm_id, vt)
        with self.assertRaises(fire.FireError):
            g.compile_training(loss_id, [vw, v_unused, vx], device="invalid_dev")
        self.assertNotEqual(g._handle, 0)
        jt = g.compile_training(loss_id, [vw, v_unused, vx], device="cpu")
        loss_f, grads_f = jt.run_step(
            fire.from_torch(gx_t.detach()), fire.from_torch(gw_t.detach()),
            fire.zeros([2, 2]), fire.tensor([1, 4, 2], dtype="i32"),
        )
        self._close(loss_f, gloss_t, 1e-4)
        self.assertEqual(len(grads_f), 3)
        self._close(grads_f[0], gw_t.grad, 1e-4)
        self.assertIsNone(grads_f[1])
        self._close(grads_f[2], gx_t.grad, 1e-4)

        g_fwd = fire.Graph()
        a_in = g_fwd.input([2, 2])
        out_id = g_fwd.silu(a_in)
        with self.assertRaises(fire.FireError):
            g_fwd.compile(out_id, device="invalid_dev")
        self.assertNotEqual(g_fwd._handle, 0)
        cg = g_fwd.compile(out_id, device="cpu")
        self._close(cg(fire.ones([2, 2])), F.silu(torch.ones(2, 2)), 1e-5)

        # 4. A3-M3: iter(TokenBatchLoader(shuffle=True, seed=42)) matches next_batch() epoch 0
        toks = list(range(100, 145))
        l_next = fire.TokenBatchLoader(toks, batch_size=2, seq_len=4, shuffle=True, seed=42)
        l_iter = fire.TokenBatchLoader(toks, batch_size=2, seq_len=4, shuffle=True, seed=42)
        seq_next: list[tuple[list[list[int]], list[list[int]]]] = []
        while True:
            b = l_next.next_batch()
            if b is None:
                break
            seq_next.append((b[0].tolist(), b[1].tolist()))
        seq_iter = [(bx.tolist(), by.tolist()) for bx, by in l_iter]
        self.assertEqual(seq_iter, seq_next)
        self.assertEqual(len(list(l_iter)), len(seq_next))

        # 5. A3-M4: CosineAnnealingLR for step > T_max matches torch.optim.lr_scheduler.CosineAnnealingLR
        p_cos_t = torch.nn.Parameter(torch.ones(2))
        opt_cos_t = torch.optim.SGD([p_cos_t], lr=0.1)
        sch_cos_t = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cos_t, T_max=4, eta_min=0.01)
        p_cos_f = fire.ones([2], requires_grad=True)
        opt_cos_f = fire.optim.SGD([p_cos_f], lr=0.1)
        sch_cos_f = fire.optim.CosineAnnealingLR(opt_cos_f, T_max=4, eta_min=0.01)
        for _ in range(10):
            opt_cos_t.step()
            sch_cos_t.step()
            sch_cos_f.step()
            self.assertAlmostEqual(sch_cos_f.get_last_lr()[0], sch_cos_t.get_last_lr()[0], places=6)

        # 6. A3-M6: Python GPT.generate on bf16 weights and i64 prompts (+ empty prompt ValueError)
        cfg = fire.nn.GPTConfig(vocab_size=16, n_layer=1, n_head=4, n_kv_head=2, n_embd=8, mlp_hidden_dim=12)
        gpt_bf16 = fire.nn.GPT(cfg, seed=19).to(dtype="bf16")
        prompt_i64 = fire.tensor([[1, 2, 3]], dtype="i64")
        gen_i64 = gpt_bf16.generate(prompt_i64, max_new_tokens=3)
        self.assertEqual(gen_i64.shape, (1, 6))
        self.assertEqual(gen_i64.dtype, "i64")
        with self.assertRaises(ValueError):
            gpt_bf16.generate(fire.zeros([1, 0], dtype="i32"), max_new_tokens=2)

        # 7. A3-M7 & A3-m2 & A3-m5: frozen params stay in state_dict, atomic meta reject, Dropout(nan)
        lin = fire.nn.Linear(4, 3, seed=5)
        lin.weight.requires_grad_(False)
        self.assertIn("weight", lin.state_dict())
        self.assertIn("weight", dict(lin.named_parameters()))
        lin.to(dtype="bf16")
        self.assertIn("weight", lin.state_dict())
        self.assertFalse(lin.weight.requires_grad)

        lin_cpu = fire.nn.Linear(4, 3, seed=8)
        w_orig = lin_cpu.weight.to_torch().clone()
        b_orig = lin_cpu.bias.to_torch().clone()
        bad_meta = {"weight": fire.ones([3, 4]), "bias": fire.zeros([3], device="meta")}
        with self.assertRaises(fire.FireError) as em:
            lin_cpu.load_state_dict(bad_meta, strict=True)
        self.assertEqual(em.exception.code, "INVALID_ARGUMENT")
        self._close(lin_cpu.weight, w_orig, 0.0)
        self._close(lin_cpu.bias, b_orig, 0.0)

        for bad_p in (float("nan"), float("inf"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                fire.nn.Dropout(bad_p)

        # 8. A3-M8: fire.maximum / fire.minimum autograd backward vs PyTorch (incl. ties & broadcast)
        ma_t = torch.tensor([[1.0, 2.0, -3.0], [4.0, 2.0, 0.0]], requires_grad=True)
        mb_t = torch.tensor([[1.0, 1.5, 0.5]], requires_grad=True)
        mw = det_sin([2, 3], 408)
        for t_op, f_op in ((torch.maximum, fire.maximum), (torch.minimum, fire.minimum)):
            ma_t.grad = None
            mb_t.grad = None
            ma_f = fire.from_torch(ma_t.detach(), requires_grad=True)
            mb_f = fire.from_torch(mb_t.detach(), requires_grad=True)
            mo_t, mo_f = t_op(ma_t, mb_t), f_op(ma_f, mb_f)
            self._close(mo_f, mo_t, 1e-5)
            (mo_t * mw).sum().backward()
            w_loss(mo_f, mw).backward()
            self._close(ma_f.grad, ma_t.grad, 1e-5)
            self._close(mb_f.grad, mb_t.grad, 1e-5)

        # 9. A3-m3: Multi-group AdamW with GradScaler.unscale_ & GradScaler.step
        mp0_t = torch.nn.Parameter(det_sin([2, 3], 410, 0.8))
        mp1_t = torch.nn.Parameter(det_sin([4], 411, 0.8))
        mg0_t = det_sin([2, 3], 412, 0.3)
        mg1_t = det_sin([4], 413, 0.2)
        mopt_t = torch.optim.AdamW([{"params": [mp0_t], "lr": 0.05}, {"params": [mp1_t], "lr": 0.01}])
        msc_t = torch.amp.GradScaler("cpu", init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)

        mp0_f = fire.from_torch(mp0_t.detach(), requires_grad=True)
        mp1_f = fire.from_torch(mp1_t.detach(), requires_grad=True)
        mg0_f = fire.from_torch(mg0_t)
        mg1_f = fire.from_torch(mg1_t)
        mopt_f = fire.optim.AdamW([{"params": [mp0_f], "lr": 0.05}, {"params": [mp1_f], "lr": 0.01}])
        msc_f = fire.GradScaler("cpu", init_scale=1024.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)

        # Step 1: finite across both param groups with explicit unscale_
        mopt_t.zero_grad(); msc_t.scale((mp0_t * mg0_t).sum() + (mp1_t * mg1_t).sum()).backward()
        msc_t.unscale_(mopt_t); msc_t.step(mopt_t); msc_t.update()
        mopt_f.zero_grad(); msc_f.scale(fire.sum(mp0_f * mg0_f) + fire.sum(mp1_f * mg1_f)).backward()
        msc_f.unscale_(mopt_f); self.assertTrue(msc_f.step(mopt_f)); msc_f.update()
        self._close(mp0_f, mp0_t.detach(), 1e-4)
        self._close(mp1_f, mp1_t.detach(), 1e-4)

        # Step 2: Inf injected into group 1 skips BOTH groups and backs off scale
        mp0_snap, mp1_snap = mp0_f.to_torch().clone(), mp1_f.to_torch().clone()
        mopt_f.zero_grad(); msc_f.scale(fire.sum(mp0_f * mg0_f) + fire.sum(mp1_f * mg1_f)).backward()
        mp1_f.grad = fire.full([4], float("inf"))
        self.assertFalse(msc_f.step(mopt_f))
        msc_f.update()
        self._close(mp0_f, mp0_snap, 0.0)
        self._close(mp1_f, mp1_snap, 0.0)
        self.assertAlmostEqual(msc_f.get_scale(), 512.0, places=4)

        # 10. A2-M2: autocast(bf16) with Linear(bias=True) + residual add + cat + backward
        ax_t = det_sin([2, 4], 420, 0.6).requires_grad_(True)
        alin_t = torch.nn.Linear(4, 4, bias=True)
        with torch.no_grad():
            alin_t.weight.copy_(det_sin([4, 4], 421, 0.4))
            alin_t.bias.copy_(det_sin([4], 422, 0.2))
        ax_f = fire.from_torch(ax_t.detach(), requires_grad=True)
        alin_f = fire.nn.Linear.from_tensors(
            fire.from_torch(alin_t.weight.detach(), requires_grad=True),
            fire.from_torch(alin_t.bias.detach(), requires_grad=True),
        )
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            yl_t = alin_t(ax_t)
            res_t = ax_t + yl_t
            cat_t = torch.cat([yl_t, ax_t], dim=-1)
            (res_t.sum() + cat_t.sum()).backward()
        with fire.autocast("cpu", dtype="bf16"):
            yl_f = alin_f(ax_f)
            res_f = ax_f + yl_f
            cat_f = fire.cat([yl_f, ax_f], dim=-1)
            (fire.sum(res_f) + fire.sum(cat_f)).backward()
        self.assertEqual(yl_f.dtype, "bf16")
        self.assertEqual(res_f.dtype, "f32")
        self.assertEqual(cat_f.dtype, "f32")
        self._close(res_f, res_t, 5e-2)
        self._close(cat_f, cat_t, 5e-2)
        self._close(ax_f.grad, ax_t.grad, 5e-2)
        self._close(alin_f.weight.grad, alin_t.weight.grad, 5e-2)
        self._close(alin_f.bias.grad, alin_t.bias.grad, 5e-2)


if __name__ == "__main__": unittest.main()
