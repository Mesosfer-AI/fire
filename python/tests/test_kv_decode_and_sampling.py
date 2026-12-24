"""Parity and contract tests for `F.flash_attn_with_kvcache`, device-cursor `F.qk_rope_rms_norm`, `topk`, and `multinomial`."""

from __future__ import annotations

import math
import unittest

import fire
import fire.nn.functional as F


def _ref_kv_attention(
    q: fire.Tensor,
    k_cache: fire.Tensor,
    v_cache: fire.Tensor,
    cache_seqlens: list[int],
    *,
    has_new: bool,
    causal: bool = True,
    window_left: int = -1,
    scale: float | None = None,
) -> fire.Tensor:
    b_dim, t_q, h_q, d_dim = (int(x) for x in q.shape)
    h_kv = int(k_cache.shape[2])
    gqa = h_q // h_kv
    eff_scale = (1.0 / math.sqrt(d_dim)) if scale is None else float(scale)
    win_tokens = (window_left + 1) if (causal and window_left >= 0) else None
    batch_rows: list[fire.Tensor] = []
    for b, pos_b in enumerate(cache_seqlens):
        end_pos = (pos_b + t_q) if has_new else pos_b
        if end_pos == 0:
            batch_rows.append(fire.zeros((1, t_q, h_q, d_dim), dtype=q.dtype, device=q.device))
            continue
        qb = q[b : b + 1].float().transpose(1, 2)  # (1, H_q, T_q, D)
        kb = k_cache[b : b + 1, :end_pos].float().transpose(1, 2)  # (1, H_kv, end_pos, D)
        vb = v_cache[b : b + 1, :end_pos].float().transpose(1, 2)
        if gqa > 1:
            kb = kb.repeat_interleave(gqa, dim=1)
            vb = vb.repeat_interleave(gqa, dim=1)
        scores = (qb @ kb.transpose(-2, -1)) * eff_scale  # (1, H_q, T_q, end_pos)
        if causal:
            mask_rows: list[list[float]] = []
            for qi in range(t_q):
                key_end = min(pos_b + qi + 1, end_pos)
                start_k = 0 if win_tokens is None else max(0, key_end - win_tokens)
                row = [0.0 if (start_k <= kj < key_end) else -1e9 for kj in range(end_pos)]
                mask_rows.append(row)
            mask = fire.tensor(mask_rows, dtype=fire.float32, device=q.device).unsqueeze(0).unsqueeze(0)
            scores = scores + mask
        probs = F.softmax(scores, dim=-1)
        out = (probs @ vb).transpose(1, 2).to(dtype=q.dtype)
        batch_rows.append(out)
    return fire.cat(batch_rows, dim=0)


class TestKvDecodeAndSampling(unittest.TestCase):
    def test_flash_attn_with_kvcache_prefill_decode_window_gqa_and_continuation(self) -> None:
        g = fire.Generator().manual_seed(101)
        b_dim, t_max, h_q, h_kv, d_dim = 4, 24, 4, 2, 16
        k_cache = fire.zeros((b_dim, t_max, h_kv, d_dim), dtype=fire.float32)
        v_cache = fire.zeros((b_dim, t_max, h_kv, d_dim), dtype=fire.float32)

        # 1. Prefill T_q=6 at pos=0 with sliding window (left=3 => 4 keys) + GQA.
        q_pre = fire.randn((b_dim, 6, h_q, d_dim), generator=g)
        k_pre = fire.randn((b_dim, 6, h_kv, d_dim), generator=g)
        v_pre = fire.randn((b_dim, 6, h_kv, d_dim), generator=g)
        seqlens = fire.zeros((b_dim,), dtype=fire.int32)
        with fire.inference_mode():
            out_pre = F.flash_attn_with_kvcache(
                q_pre, k_cache, v_cache, k=k_pre, v=v_pre,
                cache_seqlens=seqlens, causal=True, window_size=(3, 0),
            )
        ref_pre = _ref_kv_attention(q_pre, k_cache, v_cache, [0] * b_dim, has_new=True, causal=True, window_left=3)
        self.assertLess(float((out_pre - ref_pre).abs().reshape(-1).max().item()), 1e-4)

        # 2. Multi-step T_q=1 decode with both window_size=3 and window_size=None + custom scale.
        seqlens.fill_(6)
        for step in range(4):
            q_d = fire.randn((b_dim, 1, h_q, d_dim), generator=g)
            k_d = fire.randn((b_dim, 1, h_kv, d_dim), generator=g)
            v_d = fire.randn((b_dim, 1, h_kv, d_dim), generator=g)
            win = 3 if step % 2 == 0 else None
            sc = 0.35 if step == 2 else None
            with fire.inference_mode():
                out_d = F.flash_attn_with_kvcache(
                    q_d, k_cache, v_cache, k=k_d, v=v_d,
                    cache_seqlens=seqlens, causal=True, window_size=win, scale=sc,
                )
            ref_d = _ref_kv_attention(
                q_d, k_cache, v_cache, [6 + step] * b_dim, has_new=True, causal=True,
                window_left=-1 if win is None else win, scale=sc,
            )
            self.assertLess(float((out_d - ref_d).abs().reshape(-1).max().item()), 1e-4)
            seqlens.add_(1)

        # 3. Multi-token chunked continuation (pos > 0, T_q = 3) with non-uniform batch positions.
        k_cache2 = fire.zeros((2, 16, h_kv, d_dim), dtype=fire.float32)
        v_cache2 = fire.zeros((2, 16, h_kv, d_dim), dtype=fire.float32)
        k_init = fire.randn((2, 6, h_kv, d_dim), generator=g)
        v_init = fire.randn((2, 6, h_kv, d_dim), generator=g)
        k_cache2[:, :6, :, :] = k_init
        v_cache2[:, :6, :, :] = v_init
        q_c = fire.randn((2, 3, h_q, d_dim), generator=g)
        k_c = fire.randn((2, 3, h_kv, d_dim), generator=g)
        v_c = fire.randn((2, 3, h_kv, d_dim), generator=g)
        non_uniform = fire.tensor([2, 5], dtype=fire.int32)
        with fire.inference_mode():
            out_c = F.flash_attn_with_kvcache(
                q_c, k_cache2, v_cache2, k=k_c, v=v_c,
                cache_seqlens=non_uniform, causal=True, window_size=(3, 0),
            )
        ref_c = _ref_kv_attention(q_c, k_cache2, v_cache2, [2, 5], has_new=True, causal=True, window_left=3)
        self.assertLess(float((out_c - ref_c).abs().reshape(-1).max().item()), 1e-4)

        # 4. Read-only cache lookup (k=None, v=None) at updated non-uniform positions [5, 8].
        pos_ro = fire.tensor([5, 8], dtype=fire.int32)
        q_ro = fire.randn((2, 1, h_q, d_dim), generator=g)
        with fire.inference_mode():
            out_ro = F.flash_attn_with_kvcache(
                q_ro, k_cache2, v_cache2, cache_seqlens=pos_ro, causal=True, window_size=(-1, 0),
            )
        ref_ro = _ref_kv_attention(q_ro, k_cache2, v_cache2, [5, 8], has_new=False, causal=True, window_left=-1)
        self.assertLess(float((out_ro - ref_ro).abs().reshape(-1).max().item()), 1e-4)

    def test_flash_attn_with_kvcache_validation_errors(self) -> None:
        q = fire.randn((2, 1, 2, 8))
        kc = fire.zeros((2, 8, 2, 8))
        vc = fire.zeros((2, 8, 2, 8))
        kn = fire.randn((2, 1, 2, 8))
        pos = fire.tensor([1, 2], dtype=fire.int32)

        with self.assertRaises(fire.FireError):
            F.flash_attn_with_kvcache(q, kc, vc, k=kn, v=None, cache_seqlens=pos)
        with self.assertRaises(fire.FireError):
            F.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=fire.tensor([1, 2], dtype=fire.int64))
        with self.assertRaises(fire.FireError):
            F.flash_attn_with_kvcache(q, kc, vc, k=kn, v=kn, cache_seqlens=fire.tensor([0, 8], dtype=fire.int32))
        q_req = fire.randn((2, 1, 2, 8), requires_grad=True)
        with self.assertRaises(fire.FireError):
            F.flash_attn_with_kvcache(q_req, kc, vc, cache_seqlens=pos)

    def test_qk_rope_rms_norm_device_cursor_parity_and_validation(self) -> None:
        g = fire.Generator().manual_seed(202)
        b_dim, t_dim, h_q, h_k, d_dim, t_rot = 3, 2, 4, 2, 16, 16
        q = fire.randn((b_dim, t_dim, h_q, d_dim), generator=g)
        k = fire.randn((b_dim, t_dim, h_k, d_dim), generator=g)
        cos4 = fire.randn((1, t_rot, 1, d_dim // 2), generator=g)
        sin4 = fire.randn((1, t_rot, 1, d_dim // 2), generator=g)
        pos_list = [0, 3, 7]
        seqlens = fire.tensor(pos_list, dtype=fire.int32)

        for rank, c_t, s_t in (
            (4, cos4, sin4),
            (3, cos4.squeeze(2), sin4.squeeze(2)),
            (2, cos4.squeeze(0).squeeze(1), sin4.squeeze(0).squeeze(1)),
        ):
            for conj in (False, True):
                with fire.inference_mode():
                    yq, yk = F.qk_rope_rms_norm(
                        q, k, c_t, s_t, eps=1e-6, scale_q=1.2, scale_k=0.8,
                        conj=conj, cache_seqlens=seqlens,
                    )
                q_refs, k_refs = [], []
                for b, p in enumerate(pos_list):
                    rq, rk = F.qk_rope_rms_norm(
                        q[b : b + 1], k[b : b + 1],
                        cos4[:, p : p + t_dim], sin4[:, p : p + t_dim],
                        eps=1e-6, scale_q=1.2, scale_k=0.8, conj=conj,
                    )
                    q_refs.append(rq)
                    k_refs.append(rk)
                self.assertLess(float((yq - fire.cat(q_refs, dim=0)).abs().reshape(-1).max().item()), 1e-5, f"rank={rank} conj={conj}")
                self.assertLess(float((yk - fire.cat(k_refs, dim=0)).abs().reshape(-1).max().item()), 1e-5, f"rank={rank} conj={conj}")

        # Autograd rejection & non-i32 rejection.
        q_req = fire.randn((b_dim, t_dim, h_q, d_dim), requires_grad=True)
        with self.assertRaises(fire.FireError):
            F.qk_rope_rms_norm(q_req, k, cos4, sin4, cache_seqlens=seqlens)
        with self.assertRaises(fire.FireError):
            F.qk_rope_rms_norm(q, k, cos4, sin4, cache_seqlens=fire.tensor(pos_list, dtype=fire.int64))

    def test_topk_and_multinomial_parity_edges(self) -> None:
        # Ties break by lowest index; NaN > +Inf; -0.0 == +0.0.
        x_tie = fire.tensor([2.0, -0.0, 0.0, 2.0, float("inf"), float("nan"), -5.0], dtype=fire.float32)
        vals_hi, idx_hi = fire.topk(x_tie, 5, dim=-1, largest=True, sorted=True)
        self.assertEqual(idx_hi.tolist(), [5, 4, 0, 3, 1])
        self.assertTrue(math.isnan(float(vals_hi[0].item())))
        self.assertEqual(float(vals_hi[1].item()), float("inf"))

        vals_lo, idx_lo = fire.topk(x_tie, 4, dim=-1, largest=False, sorted=True)
        self.assertEqual(idx_lo.tolist(), [6, 1, 2, 0])
        self.assertAlmostEqual(float(vals_lo[0].item()), -5.0, places=6)

        # Multinomial deterministic seed replay with & without replacement.
        probs = fire.tensor([[0.1, 0.0, 0.7, 0.2], [0.25, 0.25, 0.25, 0.25]], dtype=fire.float32)
        for replacement, n_samp in ((True, 4), (False, 3)):
            g1 = fire.Generator().manual_seed(777)
            g2 = fire.Generator().manual_seed(777)
            s1 = fire.multinomial(probs, num_samples=n_samp, replacement=replacement, generator=g1)
            s2 = fire.multinomial(probs, num_samples=n_samp, replacement=replacement, generator=g2)
            self.assertEqual(s1.tolist(), s2.tolist())
            row0 = s1[0].tolist()
            self.assertNotIn(1, row0)  # zero-probability category never sampled
            if not replacement:
                self.assertEqual(len(set(row0)), n_samp)

    def test_cuda_graph_alias_and_argmax_argmin_edges(self) -> None:
        self.assertIs(fire.cuda.cuda_graph, fire.cuda.graph)
        self.assertTrue(callable(fire.cuda.cuda_graph))
        self.assertTrue(hasattr(fire.cuda, "CUDAGraph"))

        rows = [
            [3.0, -2.0, 5.0, -2.0, 5.0],
            [-4.0, -4.0, -0.0, 0.0, -1.0],
            [1.0, float("inf"), float("nan"), -float("inf"), float("nan")],
            [float("nan"), 10.0, -10.0, float("nan"), 0.0],
        ]
        expected_max = [2, 2, 2, 0]
        expected_min = [1, 0, 2, 0]
        expected_max_kd = [[i] for i in expected_max]
        expected_min_kd = [[i] for i in expected_min]

        def _verify(x: fire.Tensor, *, check_zero_fallback: bool = False) -> None:
            if check_zero_fallback:
                fire.reset_execution_stats()
            max_flat = fire.argmax(x, dim=-1, keepdim=False)
            max_kd = fire.argmax(x, dim=-1, keepdim=True)
            min_flat = fire.argmin(x, dim=-1, keepdim=False)
            min_kd = fire.argmin(x, dim=-1, keepdim=True)
            if check_zero_fallback:
                self.assertEqual(fire.execution_stats()["cpu_fallback_ops"], 0)
            self.assertEqual(tuple(max_flat.shape), (4,))
            self.assertEqual(tuple(max_kd.shape), (4, 1))
            self.assertEqual(tuple(min_flat.shape), (4,))
            self.assertEqual(tuple(min_kd.shape), (4, 1))
            self.assertEqual(max_flat.cpu().tolist(), expected_max)
            self.assertEqual(max_kd.cpu().tolist(), expected_max_kd)
            self.assertEqual(min_flat.cpu().tolist(), expected_min)
            self.assertEqual(min_kd.cpu().tolist(), expected_min_kd)

        x_cpu = fire.tensor(rows, dtype=fire.float32)
        _verify(x_cpu)
        if fire.cuda_is_available():
            _verify(x_cpu.to("cuda"), check_zero_fallback=True)


if __name__ == "__main__":
    unittest.main()
