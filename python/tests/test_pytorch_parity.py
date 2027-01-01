"""Comprehensive PyTorch parity test suite for the Fire Python SDK (CPU + OpenCL iGPU)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402


def det_sin_torch(shape: list[int], seed: float, scale: float = 1.0) -> torch.Tensor:
    numel = 1
    for d in shape:
        numel *= d
    vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
    return torch.tensor(vals, dtype=torch.float32).reshape(shape)


class FirePyTorchParityTest(unittest.TestCase):
    """Ported PyTorch behavior, numerical parity, autograd, compiler, and contract tests."""

    def _assert_close(self, actual: fire.Tensor, expected: torch.Tensor, device: str = "cpu") -> None:
        tol = 5e-5 if device == "igpu" else 1e-5
        torch.testing.assert_close(actual.to_torch(), expected.detach().cpu(), rtol=tol, atol=tol)

    def test_view_ops_aliasing_offset_expand_and_version_safety(self) -> None:
        """Ported PyTorch test_view_ops: zero-copy strides, storage_offset, stride=0 expand, aliasing."""
        t_ref = det_sin_torch([4, 5], seed=41, scale=1.0)
        f_base = fire.from_torch(t_ref)
        v_ref = t_ref.narrow(0, 1, 3).narrow(1, 2, 3).transpose(0, 1)
        v_fire = f_base.narrow(0, 1, 3).narrow(1, 2, 3).transpose(0, 1)

        self.assertEqual(v_fire.shape, tuple(v_ref.shape))
        self.assertEqual(v_fire.strides, tuple(v_ref.stride()))
        self.assertEqual(v_fire.storage_offset, int(v_ref.storage_offset()))
        self.assertEqual(v_fire.storage_id, f_base.storage_id)
        self.assertEqual(v_fire.storage_numel, f_base.numel)
        self.assertTrue(v_fire.is_view)
        self.assertEqual(v_fire.is_contiguous, bool(v_ref.is_contiguous()))
        self._assert_close(v_fire, v_ref)

        # Stride=0 broadcast expand over narrowed slice
        e_ref = torch.tensor([[1.5], [-2.5], [3.25]], dtype=torch.float32)
        e_fire = fire.from_torch(e_ref)
        exp_ref = e_ref.narrow(0, 1, 2).expand(2, 4)
        exp_fire = e_fire.narrow(0, 1, 2).expand(2, 4)
        self.assertEqual(exp_fire.strides, tuple(exp_ref.stride()))
        self.assertEqual(exp_fire.strides[-1], 0)
        self.assertEqual(exp_fire.storage_id, e_fire.storage_id)
        self.assertEqual(exp_fire.storage_offset, 1)
        self._assert_close(exp_fire, exp_ref)

        # In-place mutation shares storage with alias and bumps storage_version
        ver_before = f_base.storage_version
        delta = fire.ones([4, 5])
        f_base.add_(delta, alpha=0.5)
        self.assertGreater(f_base.storage_version, ver_before)
        self.assertEqual(v_fire.storage_version, f_base.storage_version)
        self._assert_close(v_fire, v_ref + 0.5)

        # Autograd in-place version safety check
        x = fire.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        y = x * x
        loss = fire.sum(y, dim=0)
        with fire.no_grad():
            x.add_(fire.ones([4]), alpha=1.0)
        with self.assertRaises(fire.FireError) as ctx_ver:
            loss.backward()
        self.assertIn("VersionMismatch", str(ctx_ver.exception))

    def test_elementwise_and_broadcast_cpu_and_igpu(self) -> None:
        a_t = torch.tensor([[1.0, -2.0, 3.0], [4.0, -5.0, 6.0]], dtype=torch.float32)
        b_t = torch.tensor([[0.5, 1.5, -0.5]], dtype=torch.float32)
        act_t = torch.tensor([[-3.0, -1.5, -0.5, 0.0, 0.5], [1.0, 1.5, 2.5, -0.25, 3.0]], dtype=torch.float32)
        pos_t = torch.tensor([[0.25, 1.0, 4.0, 16.0]], dtype=torch.float32)

        devices = ["cpu", "igpu"] if fire.igpu_is_available() else ["cpu"]
        for dev in devices:
            fire.reset_execution_stats()
            a_f = fire.from_torch(a_t, device=dev)
            b_f = fire.from_torch(b_t, device=dev)
            self._assert_close(a_f + b_f, a_t + b_t, dev)
            self._assert_close(a_f - b_f, a_t - b_t, dev)
            self._assert_close(a_f * b_f, a_t * b_t, dev)
            self._assert_close(a_f / b_f, a_t / b_t, dev)

            act_f = fire.from_torch(act_t, device=dev)
            pos_f = fire.from_torch(pos_t, device=dev)
            self._assert_close(fire.silu(act_f), F.silu(act_t), dev)
            self._assert_close(fire.gelu(act_f), F.gelu(act_t, approximate="none"), dev)
            self._assert_close(fire.relu(act_f), F.relu(act_t), dev)
            self._assert_close(fire.exp(act_f), torch.exp(act_t), dev)
            self._assert_close(fire.tanh(act_f), torch.tanh(act_t), dev)
            self._assert_close(fire.sigmoid(act_f), torch.sigmoid(act_t), dev)
            self._assert_close(fire.sqrt(pos_f), torch.sqrt(pos_t), dev)
            self._assert_close(fire.rsqrt(pos_f), torch.rsqrt(pos_t), dev)
            if dev == "igpu":
                fire.synchronize("igpu")
                stats = fire.execution_stats()
                self.assertGreater(stats["igpu_ops"], 0)
                self.assertEqual(stats["cpu_fallback_ops"], 0)

    def test_reductions_and_softmax_cpu_and_igpu(self) -> None:
        x_t = det_sin_torch([2, 3, 5], seed=5, scale=1.75)
        sm_t = torch.tensor(
            [[-2.0, 0.5, 1.5, -0.5, 3.0], [10.0, 10.5, 9.5, 11.0, 8.0]], dtype=torch.float32
        )
        devices = ["cpu", "igpu"] if fire.igpu_is_available() else ["cpu"]
        for dev in devices:
            fire.reset_execution_stats()
            x_f = fire.from_torch(x_t, device=dev)
            sm_f = fire.from_torch(sm_t, device=dev)
            self._assert_close(fire.sum(x_f, dim=1, keepdim=True), x_t.sum(dim=1, keepdim=True), dev)
            self._assert_close(fire.mean(x_f, dim=-1, keepdim=False), x_t.mean(dim=-1, keepdim=False), dev)
            self._assert_close(
                fire.var(x_f, dim=1, keepdim=False), x_t.var(dim=1, keepdim=False), dev
            )
            self._assert_close(
                fire.var(x_f, dim=1, unbiased=False, keepdim=False),
                x_t.var(dim=1, unbiased=False, keepdim=False),
                dev,
            )
            self._assert_close(fire.max(x_f, dim=-1, keepdim=False)[0], x_t.max(dim=-1, keepdim=False).values, dev)
            self.assertEqual(fire.argmax(x_f, dim=-1).tolist(), x_t.argmax(dim=-1).tolist())
            self._assert_close(fire.softmax(sm_f, dim=-1), F.softmax(sm_t, dim=-1), dev)
            self._assert_close(fire.log_softmax(sm_f, dim=-1), F.log_softmax(sm_t, dim=-1), dev)
            if dev == "igpu":
                fire.synchronize("igpu")
                stats = fire.execution_stats()
                self.assertGreater(stats["igpu_ops"], 0)
                self.assertEqual(stats["cpu_fallback_ops"], 0)

    def test_matmul_prime_and_batched_cpu_and_igpu(self) -> None:
        a2_t = det_sin_torch([7, 13], seed=6, scale=0.6)
        b2_t = det_sin_torch([13, 5], seed=7, scale=0.6)
        a3_t = det_sin_torch([2, 4, 6], seed=8, scale=0.5)
        b3_t = det_sin_torch([2, 6, 3], seed=9, scale=0.5)

        devices = ["cpu", "igpu"] if fire.igpu_is_available() else ["cpu"]
        for dev in devices:
            fire.reset_execution_stats()
            out2 = fire.from_torch(a2_t, device=dev) @ fire.from_torch(b2_t, device=dev)
            out3 = fire.matmul(fire.from_torch(a3_t, device=dev), fire.from_torch(b3_t, device=dev))
            self._assert_close(out2, torch.matmul(a2_t, b2_t), dev)
            self._assert_close(out3, torch.matmul(a3_t, b3_t), dev)
            if dev == "igpu":
                fire.synchronize("igpu")
                stats = fire.execution_stats()
                self.assertGreater(stats["igpu_ops"], 0)
                self.assertEqual(stats["cpu_fallback_ops"], 0)

    def test_norms_cross_entropy_sdpa_and_embedding(self) -> None:
        x_t = det_sin_torch([2, 4, 6], seed=10, scale=1.2)
        w_t = det_sin_torch([6], seed=11, scale=0.8)
        b_t = det_sin_torch([6], seed=14, scale=0.2)
        rn_ref = x_t * torch.rsqrt(x_t.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w_t
        ln_ref = F.layer_norm(x_t, (6,), w_t, b_t, 1e-5)

        devices = ["cpu", "igpu"] if fire.igpu_is_available() else ["cpu"]
        for dev in devices:
            rn_out = fire.rms_norm(fire.from_torch(x_t, device=dev), fire.from_torch(w_t, device=dev), eps=1e-5)
            self._assert_close(rn_out, rn_ref, dev)
        self._assert_close(
            fire.layer_norm(fire.from_torch(x_t), fire.from_torch(w_t), fire.from_torch(b_t), eps=1e-5),
            ln_ref,
        )

        logits_t = det_sin_torch([4, 11], seed=15, scale=2.0)
        targets_t = torch.tensor([0, 5, 10, 3], dtype=torch.int64)
        loss_f = fire.cross_entropy(fire.from_torch(logits_t), fire.from_torch(targets_t))
        self._assert_close(loss_f, F.cross_entropy(logits_t, targets_t))

        q_t = det_sin_torch([1, 2, 6, 4], seed=16, scale=0.7)
        k_t = det_sin_torch([1, 2, 6, 4], seed=17, scale=0.7)
        v_t = det_sin_torch([1, 2, 6, 4], seed=18, scale=0.7)
        for is_causal in (True, False):
            sdpa_f = fire.scaled_dot_product_attention(
                fire.from_torch(q_t), fire.from_torch(k_t), fire.from_torch(v_t), is_causal=is_causal
            )
            sdpa_ref = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=is_causal)
            self._assert_close(sdpa_f, sdpa_ref)

        emb_w = det_sin_torch([8, 4], seed=22, scale=1.0)
        emb_idx = torch.tensor([[0, 7, 3], [2, 5, 1]], dtype=torch.int64)
        self._assert_close(
            fire.embedding(fire.from_torch(emb_w), fire.from_torch(emb_idx)), F.embedding(emb_idx, emb_w)
        )

    def test_autograd_mlp_and_no_grad(self) -> None:
        x_t = det_sin_torch([2, 4], seed=23, scale=0.6).requires_grad_(True)
        w1_t = det_sin_torch([6, 4], seed=24, scale=0.5).requires_grad_(True)
        b1_t = det_sin_torch([6], seed=25, scale=0.2).requires_grad_(True)
        nw_t = det_sin_torch([6], seed=26, scale=0.8).requires_grad_(True)
        w2_t = det_sin_torch([5, 6], seed=27, scale=0.5).requires_grad_(True)
        targets_t = torch.tensor([1, 4], dtype=torch.int64)

        h1_t = x_t @ w1_t.transpose(0, 1) + b1_t
        h2_t = F.silu(h1_t)
        h3_t = h2_t * torch.rsqrt(h2_t.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_t
        loss_t = F.cross_entropy(h3_t @ w2_t.transpose(0, 1), targets_t)
        loss_t.backward()

        x_f = fire.from_torch(x_t, requires_grad=True)
        w1_f = fire.from_torch(w1_t, requires_grad=True)
        b1_f = fire.from_torch(b1_t, requires_grad=True)
        nw_f = fire.from_torch(nw_t, requires_grad=True)
        w2_f = fire.from_torch(w2_t, requires_grad=True)
        targets_f = fire.from_torch(targets_t)

        lin1 = fire.nn.Linear.from_tensors(w1_f, b1_f)
        norm = fire.nn.RMSNorm.from_weight(nw_f, eps=1e-5)
        lin2 = fire.nn.Linear.from_tensors(w2_f, None)
        loss_f = fire.cross_entropy(lin2(norm(fire.silu(lin1(x_f)))), targets_f)
        loss_f.backward()

        self._assert_close(loss_f, loss_t)
        self._assert_close(x_f.grad, x_t.grad)
        self._assert_close(w1_f.grad, w1_t.grad)
        self._assert_close(b1_f.grad, b1_t.grad)
        self._assert_close(nw_f.grad, nw_t.grad)
        self._assert_close(w2_f.grad, w2_t.grad)

        # Nested no_grad verification
        self.assertTrue(fire.is_grad_enabled())
        with fire.no_grad():
            self.assertFalse(fire.is_grad_enabled())
            with fire.no_grad():
                out_ng = x_f + x_f
                self.assertFalse(out_ng.requires_grad)
            self.assertFalse(fire.is_grad_enabled())
        self.assertTrue(fire.is_grad_enabled())

    def test_adamw_multistep_parity_vs_torch(self) -> None:
        p_init = torch.tensor([[1.0, -0.5, 0.25], [2.0, -1.5, 0.75]], dtype=torch.float32)
        g_t = torch.tensor([[0.1, -0.2, 0.05], [-0.3, 0.4, -0.1]], dtype=torch.float32)

        p_t = torch.nn.Parameter(p_init.clone())
        opt_t = torch.optim.AdamW([p_t], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        for _ in range(5):
            opt_t.zero_grad(set_to_none=True)
            p_t.grad = g_t.clone()
            opt_t.step()

        p_f = fire.from_torch(p_init, requires_grad=True)
        g_f = fire.from_torch(g_t)
        opt_f = fire.optim.AdamW([p_f], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        for _ in range(5):
            opt_f.zero_grad()
            p_f.grad = g_f.contiguous()
            opt_f.step()

        self._assert_close(p_f, p_t.detach())

    def test_adamw8bit_and_int8_linear_memory_savings(self) -> None:
        p32 = fire.randn([64, 64], seed=101, requires_grad=True)
        p8 = fire.randn([64, 64], seed=101, requires_grad=True)
        grad = fire.randn([64, 64], seed=102)

        opt32 = fire.optim.AdamW([p32], lr=0.01)
        opt8 = fire.optim.AdamW8bit([p8], lr=0.01)
        p32.grad = grad.contiguous()
        p8.grad = grad.contiguous()
        opt32.step()
        opt8.step()

        self.assertGreater(opt32.state_bytes, 0)
        self.assertGreater(opt8.state_bytes, 0)
        self.assertLess(opt8.state_bytes, opt32.state_bytes // 2)
        torch.testing.assert_close(p8.to_torch(), p32.to_torch(), rtol=2e-2, atol=2e-2)

        fp_lin = fire.nn.Linear(128, 64, bias=True, seed=201)
        x = fire.randn([4, 128], seed=203)
        q_lin = fire.nn.Int8Linear.from_linear(fp_lin)
        fp32_weight_bytes = fp_lin.weight.numel * 4
        self.assertLess(q_lin.weight_bytes, fp32_weight_bytes // 2)
        y_q = q_lin(x).to_torch()
        y_fp = fp_lin(x).to_torch()
        cos_sim = F.cosine_similarity(y_q.reshape(1, -1), y_fp.reshape(1, -1)).item()
        self.assertGreater(cos_sim, 0.999)
        torch.testing.assert_close(y_q, y_fp, rtol=5e-2, atol=5e-2)

    def test_compile_fused_chain_cpu_and_igpu(self) -> None:
        x_t = det_sin_torch([3, 8], seed=30, scale=1.1)
        s_t = det_sin_torch([3, 8], seed=31, scale=0.7)
        b_t = det_sin_torch([3, 8], seed=32, scale=0.3)
        r_t = det_sin_torch([3, 8], seed=33, scale=0.5)
        nw_t = det_sin_torch([8], seed=34, scale=0.9)
        h_ref = F.silu(x_t * s_t + b_t) + r_t
        out_ref = h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_t

        def build_and_compile(dev: str) -> fire.CompiledGraph:
            g = fire.Graph()
            vx = g.input([3, 8])
            vs = g.input([3, 8])
            vb = g.input([3, 8])
            vr = g.input([3, 8])
            vnw = g.input([8])
            out_node = g.rms_norm(g.add(g.silu(g.add(g.mul(vx, vs), vb)), vr), vnw, eps=1e-5)
            return g.compile(out_node, device=dev)

        devices = ["cpu", "igpu"] if fire.igpu_is_available() else ["cpu"]
        for dev in devices:
            if dev == "igpu":
                fire.clear_kernel_cache()
            fire.reset_execution_stats()
            cg = build_and_compile(dev)
            rep = cg.report
            self.assertGreaterEqual(rep["fused_groups"], 1)
            self.assertIn("memory_plan", rep)
            out_f = cg(
                fire.from_torch(x_t, device=dev),
                fire.from_torch(s_t, device=dev),
                fire.from_torch(b_t, device=dev),
                fire.from_torch(r_t, device=dev),
                fire.from_torch(nw_t, device=dev),
            )
            self._assert_close(out_f, out_ref, dev)
            if dev == "igpu":
                fire.synchronize("igpu")
                stats = fire.execution_stats()
                self.assertGreater(stats["igpu_ops"], 0)
                self.assertEqual(stats["cpu_fallback_ops"], 0)
                # Warm cache hit on identical graph
                cg_warm = build_and_compile("igpu")
                self.assertTrue(cg_warm.report["kernel_cache_hit"])

    def test_safetensors_roundtrip(self) -> None:
        w = fire.from_torch(det_sin_torch([3, 4], seed=77, scale=1.5))
        idx = fire.tensor([0, 3, 2, 1], dtype="i32")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.safetensors"
            fire.safetensors.save_file({"weight": w, "indices": idx}, path)
            loaded = fire.safetensors.load_file(path, device="cpu")
            self.assertEqual(set(loaded.keys()), {"weight", "indices"})
            torch.testing.assert_close(loaded["weight"].to_torch(), w.to_torch(), rtol=0.0, atol=0.0)
            self.assertEqual(loaded["indices"].tolist(), idx.tolist())

    def test_invalid_input_error_contracts(self) -> None:
        with self.assertRaises(fire.FireError) as ctx_mm:
            _ = fire.zeros([2, 3]) @ fire.zeros([4, 2])
        self.assertEqual(ctx_mm.exception.code, "SHAPE_MISMATCH")

        with self.assertRaises(fire.FireError) as ctx_emb:
            _ = fire.embedding(fire.zeros([4, 3]), fire.tensor([1, 9], dtype="i32"))
        self.assertEqual(ctx_emb.exception.code, "OUT_OF_BOUNDS")

        with self.assertRaises(fire.FireError) as ctx_ce:
            _ = fire.cross_entropy(fire.zeros([2, 5]), fire.tensor([0, 5], dtype="i32"))
        self.assertEqual(ctx_ce.exception.code, "OUT_OF_BOUNDS")

        with self.assertRaises(fire.FireError) as ctx_narrow:
            _ = fire.zeros([3, 4]).narrow(0, 2, 5)
        self.assertEqual(ctx_narrow.exception.code, "OUT_OF_BOUNDS")

        with self.assertRaises(fire.FireError) as ctx_dim:
            _ = fire.sum(fire.zeros([2, 3]), dim=5)
        self.assertEqual(ctx_dim.exception.code, "INVALID_ARGUMENT")

        with self.assertRaises(fire.FireError) as ctx_cuda:
            _ = fire.zeros([2, 2], device="cuda")
        self.assertEqual(ctx_cuda.exception.code, "BACKEND_UNAVAILABLE")

        with self.assertRaises(fire.FireError) as ctx_rocm:
            _ = fire.zeros([2, 2], device="rocm")
        self.assertEqual(ctx_rocm.exception.code, "BACKEND_UNAVAILABLE")

        # Verify 3D batched Linear parity matching Rust fire-nn
        lin3 = fire.nn.Linear(8, 5, bias=True, seed=9)
        x3_t = det_sin_torch([2, 3, 8], seed=91, scale=0.7)
        y3_f = lin3(fire.from_torch(x3_t))
        y3_t = x3_t @ lin3.weight.to_torch().t() + lin3.bias.to_torch()
        self._assert_close(y3_f, y3_t)


if __name__ == "__main__":
    unittest.main()
