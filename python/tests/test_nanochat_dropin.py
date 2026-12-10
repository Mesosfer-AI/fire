"""Comprehensive unit tests for Slice W5: Native NanoChat Drop-In Compatibility & fused_linear_cross_entropy(bias=None)."""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import fire
import fire.nn as nn
import fire.nn.functional as F
from fire._ffi import FireError
from fire._func_dual import DualTensor
from fire.testing import assert_close


def _ref_sdpa(
    q: fire.Tensor,
    k: fire.Tensor,
    v: fire.Tensor,
    attn_mask: fire.Tensor | None = None,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> fire.Tensor:
    q_f, k_f, v_f = q.to(dtype="f32"), k.to(dtype="f32"), v.to(dtype="f32")
    if enable_gqa and q_f.shape[1] != k_f.shape[1]:
        rep = q_f.shape[1] // k_f.shape[1]
        k_f = k_f.repeat_interleave(rep, dim=1)
        v_f = v_f.repeat_interleave(rep, dim=1)
    s = (q_f.shape[-1] ** -0.5) if scale is None else float(scale)
    scores = (q_f @ k_f.transpose(-2, -1)) * s
    if attn_mask is not None:
        if str(attn_mask.dtype) == "bool":
            scores = scores.masked_fill(attn_mask.logical_not(), float("-inf"))
        else:
            scores = scores + attn_mask.to(dtype="f32")
    return (scores.softmax(dim=-1) @ v_f).to(dtype=q.dtype)


class TestVarargFactories(unittest.TestCase):
    def test_vararg_tuple_scalar_and_kwargs(self) -> None:
        for name in ("zeros", "ones", "empty", "randn", "rand"):
            fn = getattr(fire, name)
            self.assertEqual(tuple(fn((2, 3)).shape), (2, 3))
            self.assertEqual(tuple(fn(2, 3).shape), (2, 3))
            self.assertEqual(tuple(fn(5).shape), (5,))
            self.assertEqual(tuple(fn().shape), ())
            self.assertEqual(tuple(fn(()).shape), ())
            self.assertEqual(tuple(fn(2, 3, dtype=fire.float16).shape), (2, 3))
            self.assertEqual(str(fn(2, 3, dtype=fire.float16).dtype), "f16")
            self.assertEqual(tuple(fn(shape=(2, 4)).shape), (2, 4))
            self.assertEqual(tuple(fn(size=(3, 2)).shape), (3, 2))
            t_req = fn(2, 2, requires_grad=True)
            self.assertTrue(t_req.requires_grad)
            with self.assertRaises(TypeError):
                fn(shape=(2,), size=(2,))
            with self.assertRaises(TypeError):
                fn(2, size=(2,))

    def test_ops_and_factories_aliases(self) -> None:
        self.assertEqual(tuple(fire.ops.empty(2, 3).shape), (2, 3))
        self.assertEqual(tuple(fire.ops.empty().shape), ())
        self.assertEqual(tuple(fire.ops.rand(2, 4).shape), (2, 4))
        self.assertEqual(tuple(fire.factories.zeros(3, 2).shape), (3, 2))
        self.assertEqual(tuple(fire.factories.ones().shape), ())
        self.assertAlmostEqual(fire.ones().item(), 1.0, places=6)
        self.assertAlmostEqual(fire.zeros().item(), 0.0, places=6)


class TestModuleDictGetattr(unittest.TestCase):
    def test_attribute_access_and_errors(self) -> None:
        wte = nn.Embedding(16, 8)
        blocks = nn.ModuleList([nn.Linear(8, 8)])
        md = nn.ModuleDict({"wte": wte, "h": blocks})
        self.assertIs(md.wte, wte)
        self.assertIs(md.h, blocks)
        self.assertEqual(list(md.keys()), ["wte", "h"])
        self.assertGreater(len(list(md.parameters())), 0)
        buf = fire.ones(4)
        md.register_buffer("scale_buf", buf)
        self.assertIs(md.scale_buf, buf)
        proj = nn.Linear(8, 4)
        md["proj"] = proj
        self.assertIs(md.proj, proj)
        with self.assertRaises(AttributeError):
            _ = md.nonexistent_submodule


class TestRmsNormDualSignatureAndTrace(unittest.TestCase):
    def test_pytorch_and_fire_signatures(self) -> None:
        fire.manual_seed(7)
        x = fire.randn(2, 4, 8, requires_grad=True)
        w = fire.randn(8, requires_grad=True)
        # PyTorch signature: (x, normalized_shape, weight=None, eps=None)
        y_pt_now = F.rms_norm(x, (x.size(-1),))
        ref_now = x * (x.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
        self.assertLess((y_pt_now - ref_now).abs().amax().item(), 1e-5)

        y_pt_w = F.rms_norm(x, [8], w, None)
        ref_w = ref_now * w
        self.assertLess((y_pt_w - ref_w).abs().amax().item(), 1e-5)

        y_pt_int = F.rms_norm(x, 8, weight=w, eps=1e-5)
        y_fire = F.rms_norm(x, w, 1e-5)
        y_fire_default = F.rms_norm(x, w)
        self.assertLess((y_pt_int - y_fire).abs().amax().item(), 1e-6)
        self.assertLess((y_fire_default - y_fire).abs().amax().item(), 1e-6)

        # Fire signature with weight=None
        y_fire_now = F.rms_norm(x, None, 1e-6)
        self.assertLess((y_fire_now - ref_now).abs().amax().item(), 1e-5)

        # Multi-dim normalized_shape
        w2d = fire.randn(4, 8)
        y_2d = F.rms_norm(x, (4, 8), w2d, 1e-6)
        flat = x.reshape(2, 32)
        ref_2d = (flat * (flat.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt() * w2d.reshape(32)).reshape(2, 4, 8)
        self.assertLess((y_2d - ref_2d).abs().amax().item(), 1e-5)

        # Backward parity
        y_pt_w.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(w.grad)
        self.assertFalse(bool(x.grad.isnan().any().item()))
        self.assertFalse(bool(w.grad.isnan().any().item()))

        # Shape mismatch error
        with self.assertRaises(FireError):
            F.rms_norm(x, (7,))

    def test_dual_tensor_and_traced_compile(self) -> None:
        x = fire.randn(2, 4, 8)
        w = fire.randn(8)
        # DualTensor forward-mode AD remains intact
        dx = DualTensor(x, fire.ones(2, 4, 8))
        out_dual = F.rms_norm(dx, (8,), w)
        self.assertIsInstance(out_dual, DualTensor)
        self.assertEqual(tuple(out_dual.primal.shape), (2, 4, 8))

        # TracedTensor via @fire.compile with and without weight
        @fire.compile(dynamic=False, fullgraph=True)
        def norm_no_w(a: fire.Tensor) -> fire.Tensor:
            return F.rms_norm(a, (a.size(-1),))

        @fire.compile(dynamic=False)
        def norm_with_w(a: fire.Tensor, wt: fire.Tensor) -> fire.Tensor:
            return F.rms_norm(a, (a.size(-1),), wt)

        y1 = norm_no_w(x)
        self.assertEqual(len(norm_no_w.compiled_graphs), 1)
        self.assertLess((y1 - F.rms_norm(x, (8,))).abs().amax().item(), 1e-5)

        y2 = norm_with_w(x, w)
        self.assertEqual(len(norm_with_w.compiled_graphs), 1)
        self.assertLess((y2 - F.rms_norm(x, (8,), w)).abs().amax().item(), 1e-5)


class TestSdpaAttnMaskAndDropout(unittest.TestCase):
    def test_bool_mask_broadcast_shapes_and_sliding_window_gqa(self) -> None:
        fire.manual_seed(11)
        B, Hq, Hkv, Tq, Tk, D = 2, 4, 2, 5, 7, 8
        q = fire.randn(B, Hq, Tq, D, requires_grad=True)
        k = fire.randn(B, Hkv, Tk, D, requires_grad=True)
        v = fire.randn(B, Hkv, Tk, D, requires_grad=True)

        # NanoChat sliding-window causal bool mask using int ops & bool `&`
        window = 3
        row_idx = (Tk - Tq) + fire.arange(Tq).unsqueeze(1)
        col_idx = fire.arange(Tk).unsqueeze(0)
        mask_2d = (col_idx <= row_idx) & ((row_idx - col_idx) <= window)
        self.assertEqual(str(mask_2d.dtype), "bool")

        for mask in (
            mask_2d,
            mask_2d.unsqueeze(0).unsqueeze(0),
            mask_2d.unsqueeze(0).unsqueeze(0).expand(B, 1, Tq, Tk).contiguous(),
            mask_2d.unsqueeze(0).unsqueeze(0).expand(B, Hq, Tq, Tk).contiguous(),
        ):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
            ref = _ref_sdpa(q, k, v, attn_mask=mask, enable_gqa=True)
            self.assertEqual(tuple(out.shape), (B, Hq, Tq, D))
            self.assertLess((out - ref).abs().amax().item(), 1e-5)

        # Backward parity against reference
        q2, k2, v2 = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True)
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask_2d, enable_gqa=True).sum().backward()
        _ref_sdpa(q2, k2, v2, attn_mask=mask_2d, enable_gqa=True).sum().backward()
        self.assertLess((q.grad - q2.grad).abs().amax().item(), 1e-4)
        self.assertLess((k.grad - k2.grad).abs().amax().item(), 1e-4)
        self.assertLess((v.grad - v2.grad).abs().amax().item(), 1e-4)

    def test_float_additive_mask_scale_3d_dropout_and_validation(self) -> None:
        fire.manual_seed(13)
        B, H, T, D = 2, 2, 4, 6
        q = fire.randn(B, H, T, D, requires_grad=True)
        k = fire.randn(B, H, T, D, requires_grad=True)
        v = fire.randn(B, H, T, D, requires_grad=True)
        bias = fire.randn(B, 1, T, T, requires_grad=True)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=0.25)
        ref = _ref_sdpa(q, k, v, attn_mask=bias, scale=0.25)
        self.assertLess((out - ref).abs().amax().item(), 1e-5)
        out.sum().backward()
        self.assertIsNotNone(bias.grad)
        self.assertFalse(bool(bias.grad.isnan().any().item()))

        # 3D inputs [H, T, D] + bool mask cache hit & in-place mutation invalidation
        q3, k3, v3 = fire.randn(H, T, D), fire.randn(H, T, D), fire.randn(H, T, D)
        m3 = fire.tril(fire.ones(T, T)).to(dtype=fire.bool)
        out3 = F.scaled_dot_product_attention(q3, k3, v3, attn_mask=m3)
        out3_cached = F.scaled_dot_product_attention(q3, k3, v3, attn_mask=m3)
        self.assertEqual(tuple(out3.shape), (H, T, D))
        self.assertLess((out3 - out3_cached).abs().amax().item(), 1e-6)
        m3_mut = m3.clone()
        _ = F.scaled_dot_product_attention(q3, k3, v3, attn_mask=m3_mut)
        m3_mut.copy_(fire.ones(T, T).to(dtype=fire.bool))
        out3_full = F.scaled_dot_product_attention(q3, k3, v3, attn_mask=m3_mut)
        out3_unmasked = F.scaled_dot_product_attention(q3, k3, v3)
        self.assertLess((out3_full - out3_unmasked).abs().amax().item(), 1e-5)
        self.assertGreater((out3_full - out3).abs().amax().item(), 1e-3)

        # Legacy positional bool is_causal still supported
        out_leg = fire.sdpa(q.detach(), k.detach(), v.detach(), True)
        out_kw = F.scaled_dot_product_attention(q.detach(), k.detach(), v.detach(), is_causal=True)
        self.assertLess((out_leg - out_kw).abs().amax().item(), 1e-6)

        # dropout_p > 0 runs and differentiates; invalid dropout_p or attn_mask+is_causal raises
        q_d = fire.randn(B, H, T, D, requires_grad=True)
        out_drop = F.scaled_dot_product_attention(q_d, k.detach(), v.detach(), attn_mask=m3, dropout_p=0.25)
        self.assertEqual(tuple(out_drop.shape), (B, H, T, D))
        out_drop.sum().backward()
        self.assertIsNotNone(q_d.grad)

        with self.assertRaises(FireError):
            F.scaled_dot_product_attention(q.detach(), k.detach(), v.detach(), attn_mask=m3, is_causal=True)
        with self.assertRaises(FireError):
            F.scaled_dot_product_attention(q.detach(), k.detach(), v.detach(), dropout_p=-0.1)
        with self.assertRaises(FireError):
            F.scaled_dot_product_attention(q.detach(), k.detach(), v.detach(), dropout_p=1.5)


class TestCompileDecoratorKwargs(unittest.TestCase):
    def test_compile_kwargs_eager_fallback_and_foreign_graph_error(self) -> None:
        @fire.compile(dynamic=False, fullgraph=True, mode="default", backend="inductor", options={"a": 1})
        def traceable_fn(a: fire.Tensor, b: fire.Tensor) -> fire.Tensor:
            return (a + b).relu()

        x, y = fire.randn(2, 4), fire.randn(2, 4)
        out = traceable_fn(x, y)
        self.assertEqual(len(traceable_fn.compiled_graphs), 1)
        self.assertLess((out - (x + y).relu()).abs().amax().item(), 1e-6)

        # Direct call form + disable=True
        def raw_fn(a: fire.Tensor) -> fire.Tensor:
            return a.silu()

        self.assertIs(fire.compile(raw_fn, disable=True, dynamic=False), raw_fn)
        direct_c = fire.compile(raw_fn, dynamic=True, fullgraph=False)
        self.assertLess((direct_c(x) - x.silu()).abs().amax().item(), 1e-6)

        # Non-traceable in-place / void / non-Tensor-arg function (NanoChat fused optimizer style)
        @fire.compile(dynamic=False, fullgraph=True)
        def inplace_step(p: fire.Tensor, g: fire.Tensor, lr_t: fire.Tensor, steps: int) -> None:
            for _ in range(steps):
                p.add_(g, alpha=-lr_t)

        p = fire.ones(3)
        inplace_step(p, fire.ones(3), fire.tensor(0.25), 2)
        self.assertLess((p - fire.full((3,), 0.5)).abs().amax().item(), 1e-6)

        # Cross-graph TracedTensor MUST still raise FireError
        other_g = fire.compile.Graph()
        foreign = fire.compile_ext.TracedTensor(other_g, other_g.input((2, 4), "f32"), (2, 4), "f32", "cpu")

        @fire.compile
        def bad_foreign(_a: fire.Tensor) -> fire.Tensor:
            return foreign  # type: ignore[return-value]

        with self.assertRaises(FireError):
            bad_foreign(x)


class TestOptimizerBaseAndTensorHash(unittest.TestCase):
    def test_tensor_hash_preserves_elementwise_eq(self) -> None:
        a = fire.tensor([1.0, 2.0])
        b = fire.tensor([1.0, 2.0])
        d = {a: "first", b: "second"}
        self.assertEqual(d[a], "first")
        self.assertEqual(d[b], "second")
        self.assertEqual(len({a, b}), 2)
        eq = a == b
        self.assertIsInstance(eq, fire.Tensor)
        self.assertEqual(eq.tolist(), [True, True])

    def test_optimizer_lifecycle_and_state_dict(self) -> None:
        class SimpleSGD(fire.optim.Optimizer):
            def __init__(self, params, lr=0.1, momentum=0.9):
                super().__init__(params, {"lr": lr, "momentum": momentum})

            def step(self, closure=None):
                loss = closure() if closure is not None else None
                for group in self.param_groups:
                    lr, mom = group["lr"], group["momentum"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        st = self.state[p]
                        if "buf" not in st:
                            st["buf"] = p.grad.detach().clone()
                            st["step"] = 0
                        else:
                            st["buf"].mul_(mom).add_(p.grad)
                        st["step"] += 1
                        with fire.no_grad():
                            p.sub_(st["buf"], alpha=lr)
                return loss

        p1 = nn.Parameter(fire.tensor([2.0, 4.0]))
        p2 = nn.Parameter(fire.tensor([1.0, -1.0]))
        opt = SimpleSGD([{"params": [p1], "lr": 0.5}, {"params": [p2]}], lr=0.1, momentum=0.5)
        self.assertEqual(opt.param_groups[0]["lr"], 0.5)
        self.assertEqual(opt.param_groups[0]["momentum"], 0.5)
        self.assertEqual(opt.param_groups[1]["lr"], 0.1)

        with self.assertRaises(ValueError):
            opt.add_param_group({"params": [p1]})
        with self.assertRaises(TypeError):
            SimpleSGD(p1, lr=0.1)

        p1.grad = fire.tensor([1.0, 1.0])
        p2.grad = fire.tensor([2.0, -2.0])
        opt.step()
        self.assertEqual(opt.state[p1]["step"], 1)
        self.assertLess((p1.detach() - fire.tensor([1.5, 3.5])).abs().amax().item(), 1e-6)

        sd = opt.state_dict()
        opt.zero_grad(set_to_none=False)
        self.assertIsNotNone(p1.grad)
        self.assertEqual(p1.grad.tolist(), [0.0, 0.0])
        opt.zero_grad(set_to_none=True)
        self.assertIsNone(p1.grad)

        p1_new = nn.Parameter(fire.tensor([2.0, 4.0]))
        p2_new = nn.Parameter(fire.tensor([1.0, -1.0]))
        opt2 = SimpleSGD([{"params": [p1_new]}, {"params": [p2_new]}], lr=0.01, momentum=0.0)
        opt2.load_state_dict(sd)
        self.assertEqual(opt2.param_groups[0]["lr"], 0.5)
        self.assertEqual(opt2.state[p1_new]["step"], 1)
        self.assertEqual(opt2.state[p1_new]["buf"].tolist(), [1.0, 1.0])


class TestTensorBinaryBitwiseInplaceCoercion(unittest.TestCase):
    def test_mixed_precision_0d_and_1elem_f32_with_f16_bf16(self) -> None:
        for lp_dt in (fire.float16, fire.bfloat16):
            lam = fire.tensor([1.5, 0.5], dtype=fire.float32, requires_grad=True)
            x = fire.randn(2, 4, dtype=lp_dt, requires_grad=True)
            # 0-D f32 slice `lam[0]` * lp_dt activation
            y0 = lam[0] * x
            self.assertEqual(str(y0.dtype), str(lp_dt))
            # 1-element (1,) f32 * lp_dt activation
            y1 = lam[:1] * x
            self.assertEqual(str(y1.dtype), str(lp_dt))
            # Reversed order + add/sub/div
            self.assertEqual(str((x * lam[0]).dtype), str(lp_dt))
            self.assertEqual(str((x + lam[0]).dtype), str(lp_dt))
            self.assertEqual(str((x - lam[0]).dtype), str(lp_dt))
            self.assertEqual(str((x / lam[0]).dtype), str(lp_dt))
            y0.sum().backward()
            self.assertIsNotNone(lam.grad)
            self.assertIsNotNone(x.grad)
            self.assertEqual(str(lam.grad.dtype), "f32")
            self.assertAlmostEqual(lam.grad[0].item(), x.detach().to(dtype="f32").sum().item(), delta=5e-2)

        # General N-D float promotion
        self.assertEqual(str((fire.ones(2, 2, dtype=fire.float32) + fire.ones(2, 2, dtype=fire.float16)).dtype), "f32")
        self.assertEqual(str((fire.ones(2, 2, dtype=fire.float16) + fire.ones(2, 2, dtype=fire.bfloat16)).dtype), "f32")

    def test_bool_float_int_arithmetic_and_bitwise_routing(self) -> None:
        b = fire.tensor([True, False, True])
        r1 = 2.5 * b
        r2 = b * 2.5
        self.assertEqual(str(r1.dtype), "f32")
        self.assertEqual(r1.tolist(), [2.5, 0.0, 2.5])
        self.assertEqual(r2.tolist(), [2.5, 0.0, 2.5])

        # Bool logical routing for &, |, ~
        a = fire.tensor([True, True, False, False])
        c = fire.tensor([True, False, True, False])
        self.assertEqual((a & c).tolist(), [True, False, False, False])
        self.assertEqual((a | c).tolist(), [True, True, True, False])
        self.assertEqual((~a).tolist(), [False, False, True, True])
        self.assertEqual(str((a & c).dtype), "bool")

        # Integer bitwise ops preserved
        ia = fire.tensor([6, 3], dtype=fire.int64)
        ib = fire.tensor([3, 5], dtype=fire.int64)
        self.assertEqual((ia & ib).tolist(), [2, 1])
        self.assertEqual((ia | ib).tolist(), [7, 7])
        self.assertEqual((~ia).tolist(), [-7, -4])

        # Integer arithmetic (NanoChat mask index math)
        row = 2 + fire.arange(3).unsqueeze(1)
        col = fire.arange(5).unsqueeze(0)
        diff = row - col
        self.assertEqual(str(diff.dtype), "i64")
        self.assertEqual(diff.tolist()[0], [2, 1, 0, -1, -2])

    def test_inplace_0d_tensor_kwargs_and_cross_device(self) -> None:
        p = fire.tensor([2.0, 4.0])
        g = fire.tensor([1.0, 2.0])
        p.add_(g, alpha=fire.tensor(-0.5))
        self.assertEqual(p.tolist(), [1.5, 3.0])
        p.sub_(g, alpha=fire.tensor(0.5))
        self.assertEqual(p.tolist(), [1.0, 2.0])
        p.mul_(fire.tensor(3.0))
        self.assertEqual(p.tolist(), [3.0, 6.0])
        p.div_(fire.tensor(2.0))
        self.assertEqual(p.tolist(), [1.5, 3.0])
        p.lerp_(fire.tensor([5.5, 7.0]), fire.tensor(0.5))
        self.assertEqual(p.tolist(), [3.5, 5.0])
        p.lerp_(fire.tensor([1.5, 1.0]), weight=fire.tensor(0.5))
        self.assertEqual(p.tolist(), [2.5, 3.0])

        # Augmented assignments with 0-D tensor
        p += fire.tensor(0.5)
        p -= fire.tensor(1.0)
        p *= fire.tensor(2.0)
        p /= fire.tensor(4.0)
        self.assertEqual(p.tolist(), [1.0, 1.25])

        # Mixed-dtype in-place (f16 target + f32 0-D / end tensor)
        p16 = fire.tensor([2.0, 4.0], dtype=fire.float16)
        p16.lerp_(fire.tensor([6.0, 8.0], dtype=fire.float32), fire.tensor(0.5, dtype=fire.float32))
        self.assertEqual(str(p16.dtype), "f16")
        self.assertEqual(p16.tolist(), [4.0, 6.0])

        # Cross-device 0-D CPU scalar with meta tensor (and CUDA if present)
        meta_x = fire.empty(2, 3, device="meta")
        cpu_0d = fire.tensor(0.5)
        self.assertEqual(str((meta_x + cpu_0d).device), "meta")
        self.assertEqual(str((cpu_0d * meta_x).device), "meta")
        self.assertEqual(str((cpu_0d - meta_x).device), "meta")
        self.assertEqual(str((meta_x / cpu_0d).device), "meta")
        if fire.cuda.is_available():
            cu_x = fire.ones(2, 3, device="cuda")
            self.assertEqual(str((cu_x * cpu_0d).device), "cuda:0" if ":" in str(cu_x.device) else "cuda")
            cu_x.mul_(cpu_0d)
            cu_x.add_(cu_x, alpha=cpu_0d)
            cu_x.lerp_(fire.zeros(2, 3, device="cuda"), cpu_0d)


class TestFusedLinearCrossEntropyBiasNone(unittest.TestCase):
    def test_all_call_orders_and_grad_parity(self) -> None:
        fire.manual_seed(23)
        N, C, V = 6, 8, 12
        x0 = fire.randn(N, C)
        w0 = fire.randn(V, C)
        b0 = fire.randn(V)
        targets = fire.tensor([0, 3, 7, 11, 2, -100], dtype=fire.int64)

        ref_nobias = F.cross_entropy(F.linear(x0, w0, None), targets, ignore_index=-100)
        ref_bias = F.cross_entropy(F.linear(x0, w0, b0), targets, ignore_index=-100)

        # All bias=None calling conventions (including Colab's (x, w, None, targets)!)
        for res in (
            fire.ops.fused_linear_cross_entropy(x0, w0, None, targets),
            fire.ops.fused_linear_cross_entropy(x0, w0, targets, None),
            fire.ops.fused_linear_cross_entropy(x0, w0, targets),
            fire.ops.fused_linear_cross_entropy(x0, w0, targets=targets, bias=None),
            fire.fused_linear_cross_entropy(x0, w0, None, targets),
        ):
            self.assertAlmostEqual(res.item(), ref_nobias.item(), places=5)

        # Both bias-present calling conventions
        for res in (
            fire.ops.fused_linear_cross_entropy(x0, w0, targets, b0),
            fire.ops.fused_linear_cross_entropy(x0, w0, b0, targets),
        ):
            self.assertAlmostEqual(res.item(), ref_bias.item(), places=5)

        # Backward gradient parity with bias=None
        xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        xr, wr = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        fire.ops.fused_linear_cross_entropy(xf, wf, None, targets).backward()
        F.cross_entropy(F.linear(xr, wr, None), targets, ignore_index=-100).backward()
        self.assertLess((xf.grad - xr.grad).abs().amax().item(), 1e-5)
        self.assertLess((wf.grad - wr.grad).abs().amax().item(), 1e-5)

        # Missing targets raises FireError (not AttributeError)
        with self.assertRaises(FireError):
            fire.ops.fused_linear_cross_entropy(x0, w0, None, None)


class TestMuonNormCuda(unittest.TestCase):
    @unittest.skipUnless(fire.cuda.is_available(), "requires CUDA")
    def test_f32_norm_matches_separate_square_and_sum(self) -> None:
        fire.manual_seed(57)
        for rows, cols in ((768, 3072), (3072, 768)):
            # A leading slice preserves the d12 group layout and gives a nonzero storage offset.
            x = fire.randn(13, rows, cols, dtype=fire.float32, device="cuda")[1:]
            self.assertTrue(x.is_contiguous())
            self.assertEqual(x.storage_offset(), rows * cols)
            squared = x.square()
            for axes in (-1, (-2, -1), None):
                with self.subTest(rows=rows, cols=cols, axes=axes):
                    ref = squared.sum(dim=axes, keepdim=True).sqrt()
                    assert_close(x.norm(dim=axes, keepdim=True), ref, rtol=0.0, atol=0.0)
            del x, squared

        specials = fire.zeros(4, 65, dtype=fire.float32, device="cuda")
        specials[0, 0] = float("nan")
        specials[1, 0] = float("-inf")
        specials[2, 0] = -0.0
        for x in (specials, specials.mT, specials[:, :0]):
            ref = x.square().sum(dim=-1, keepdim=True).sqrt()
            assert_close(x.norm(dim=-1, keepdim=True), ref, rtol=0.0, atol=0.0, equal_nan=True)


class TestMiniNanoChatEndToEnd(unittest.TestCase):
    def test_mini_nanochat_and_mini_muon_step(self) -> None:
        fire.manual_seed(42)

        @fire.compile(dynamic=False, fullgraph=True)
        def mini_muon_update(p: fire.Tensor, g: fire.Tensor, buf: fire.Tensor, lr_t: fire.Tensor, mom_t: fire.Tensor, wd_t: fire.Tensor, ns_steps: int) -> None:
            buf.lerp_(g, 1 - mom_t)
            u = g.lerp_(buf, mom_t)
            if u.ndim == 2:
                x = u / (u.norm().clamp_min(1e-6))
                for _ in range(ns_steps):
                    a = x @ x.transpose(-2, -1) if x.shape[0] <= x.shape[1] else x.transpose(-2, -1) @ x
                    x = (1.5 * x - 0.5 * (a @ x)) if x.shape[0] <= x.shape[1] else (1.5 * x - 0.5 * (x @ a))
                u = x
            mask = (u * p) >= 0
            p.sub_(lr_t * u + lr_t * wd_t * p * mask)

        class MiniMuon(fire.optim.Optimizer):
            def __init__(self, params, lr=0.05, momentum=0.9, weight_decay=0.01, ns_steps=2):
                super().__init__(params, {"lr": lr, "momentum": momentum, "weight_decay": weight_decay, "ns_steps": ns_steps})

            def step(self, closure=None):
                loss = closure() if closure is not None else None
                with fire.no_grad():
                    for g in self.param_groups:
                        lr_t, mom_t, wd_t = fire.tensor(g["lr"]), fire.tensor(g["momentum"]), fire.tensor(g["weight_decay"])
                        for p in g["params"]:
                            if p.grad is None:
                                continue
                            st = self.state[p]
                            if "buf" not in st:
                                st["buf"] = fire.zeros(p.shape, dtype=p.dtype, device=p.device)
                            mini_muon_update(p, p.grad.detach().clone(), st["buf"], lr_t, mom_t, wd_t, g["ns_steps"])
                return loss

        class MiniBlock(nn.Module):
            def __init__(self, d: int, n_head: int, n_kv: int) -> None:
                super().__init__()
                self.n_head, self.n_kv, self.hd = n_head, n_kv, d // n_head
                self.c_q = nn.Linear(d, d, bias=False)
                self.c_k = nn.Linear(d, n_kv * self.hd, bias=False)
                self.c_v = nn.Linear(d, n_kv * self.hd, bias=False)
                self.c_proj = nn.Linear(d, d, bias=False)
                self.mlp_up = nn.Linear(d, 2 * d, bias=False)
                self.mlp_dn = nn.Linear(2 * d, d, bias=False)

            def forward(self, x: fire.Tensor, window: int) -> fire.Tensor:
                B, T, C = x.shape
                h = F.rms_norm(x, (x.size(-1),))
                q = F.rms_norm(self.c_q(h).reshape(B, T, self.n_head, self.hd), (self.hd,)).transpose(1, 2)
                k = F.rms_norm(self.c_k(h).reshape(B, T, self.n_kv, self.hd), (self.hd,)).transpose(1, 2)
                v = self.c_v(h).reshape(B, T, self.n_kv, self.hd).transpose(1, 2)
                r, c = fire.arange(T).unsqueeze(1), fire.arange(T).unsqueeze(0)
                mask = (c <= r) & ((r - c) <= window)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True).transpose(1, 2).reshape(B, T, C)
                x = x + self.c_proj(y)
                h2 = F.rms_norm(x, (x.size(-1),))
                return x + self.mlp_dn(self.mlp_up(h2).relu().square())

        class MiniNanoChat(nn.Module):
            def __init__(self, vocab: int = 32, d: int = 16, n_layer: int = 2) -> None:
                super().__init__()
                self.transformer = nn.ModuleDict({
                    "wte": nn.Embedding(vocab, d),
                    "h": nn.ModuleList([MiniBlock(d, n_head=4, n_kv=2) for _ in range(n_layer)]),
                })
                self.lm_head = nn.Linear(d, vocab, bias=False)
                self.resid_lambdas = nn.Parameter(fire.ones(n_layer))
                self.x0_lambdas = nn.Parameter(fire.zeros(n_layer))

            def forward(self, idx: fire.Tensor, targets: fire.Tensor) -> fire.Tensor:
                x = F.rms_norm(self.transformer.wte(idx), (16,))
                x0 = x
                for i, blk in enumerate(self.transformer.h):
                    x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
                    x = blk(x, window=3)
                x = F.rms_norm(x, (x.size(-1),))
                return fire.ops.fused_linear_cross_entropy(x.reshape(-1, x.size(-1)), self.lm_head.weight, None, targets.reshape(-1))

        model = MiniNanoChat()
        opt = MiniMuon(model.parameters(), lr=0.05)
        idx = fire.tensor([[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]], dtype=fire.int64)
        tgt = fire.tensor([[2, 3, 4, 5, 6, 7], [5, 4, 3, 2, 1, 0]], dtype=fire.int64)

        losses: list[float] = []
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = model(idx, tgt)
            val = loss.item()
            self.assertTrue(math.isfinite(val))
            losses.append(val)
            loss.backward()
            opt.step()
        self.assertLess(losses[-1], losses[0])
        self.assertEqual(len(opt.state_dict()["state"]), len(list(model.parameters())))


class TestLineCountBudget(unittest.TestCase):
    def test_python_fire_file_line_budgets(self) -> None:
        fire_dir = _ROOT / "fire"
        nc_lines = len((fire_dir / "_dropin_nanochat.py").read_text(encoding="utf-8").splitlines())
        self.assertLess(nc_lines, 300, f"_dropin_nanochat.py has {nc_lines} lines (must be < 300)")
        for py in sorted(fire_dir.glob("*.py")):
            n = len(py.read_text(encoding="utf-8").splitlines())
            self.assertLess(n, 450, f"{py.name} has {n} lines (must be < 450)")


if __name__ == "__main__":
    unittest.main()
