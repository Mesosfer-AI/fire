"""Comprehensive Wave 14 Attention, Sparse, Distributed, Compiler & GPU Introspection (Groups 35-38) parity tests."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import unittest
import warnings

import torch
import torch.distributions as TD
import torch.distributions.constraints as TDC
import torch.distributions.utils as TDU
import torch.nn as tnn
import torch.nn.attention as tattn
import torch.nn.attention.flex_attention as tflex
import torch.nn.functional as TF
import torch.quasirandom as tqr
import torch.special as tspecial

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402
import fire.compile as fcompile  # noqa: E402
import fire.cuda as fcuda  # noqa: E402
import fire.distributed as fdist  # noqa: E402
import fire.distributions as fdistributions  # noqa: E402
import fire.nn as fnn  # noqa: E402
import fire.nn.functional as FF  # noqa: E402
import fire.rocm as frocm  # noqa: E402
import fire.safetensors as fsafetensors  # noqa: E402
import fire.sparse as fsparse  # noqa: E402
import fire.special as fspecial  # noqa: E402
import fire.testing as ftesting  # noqa: E402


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


def det_distinct(
    shape: list[int] | tuple[int, ...],
    seed: float,
    scale: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generates deterministic values with strictly distinct entries (safe for argmax/topk/2:4 pruning)."""
    numel = 1
    for d in shape:
        numel *= d
    vals = [
        (math.sin((i + 1) * 0.41 + seed * 1.17) + (i + 1) * 0.0137) * scale
        for i in range(numel)
    ]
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


def _call_or_attr(obj, name: str):
    attr = getattr(obj, name)
    return attr() if callable(attr) else attr


def run_inproc_workers(world_size: int, fn) -> list:
    """Runs `fn(rank, pg)` across `world_size` threads on an InProc cluster and propagates errors."""
    groups = fdist.init_inproc_groups(world_size)
    results: list = [None] * world_size
    errors: list[BaseException | None] = [None] * world_size

    def _worker(r: int, pg: fdist.ProcessGroup) -> None:
        try:
            with fdist.use_group(pg):
                results[r] = fn(r, pg)
        except BaseException as exc:  # noqa: BLE001
            errors[r] = exc

    threads = [threading.Thread(target=_worker, args=(r, groups[r])) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)
        if t.is_alive():
            raise TimeoutError("InProc distributed worker timed out")
    for pg in groups:
        pg.destroy()
    for err in errors:
        if err is not None:
            raise err
    return results


def _ref_flex_attention_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_mod_fn=None,
    mask_bool: torch.Tensor | None = None,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable PyTorch reference for FlexAttention (PyTorch CPU FlexAttention lacks backward)."""
    _, hq, _, d = q.shape
    hkv = k.shape[1]
    if enable_gqa and hq != hkv:
        rep = hq // hkv
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
    else:
        k_exp, v_exp = k, v
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = torch.matmul(q, k_exp.transpose(-2, -1)) * sc
    if score_mod_fn is not None:
        scores = score_mod_fn(scores)
    if mask_bool is not None:
        scores = scores.masked_fill(~mask_bool, float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_exp)
    return (out, lse)


def _ref_rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE reference matching `fire-compile` `IrOp::RoPE`."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _torch_dtype_to_fire_str(dt: torch.dtype) -> str:
    return {
        torch.float32: "f32",
        torch.float64: "f64",
        torch.float16: "f16",
        torch.bfloat16: "bf16",
        torch.int64: "i64",
        torch.int32: "i32",
        torch.int16: "i16",
        torch.int8: "i8",
        torch.uint8: "u8",
        torch.bool: "bool",
    }[dt]


class FireAttentionSparseCompilerParityTest(unittest.TestCase):
    """Side-by-side live PyTorch 2.14.1 parity across Wave 14 Groups 35-38 and hygiene gates."""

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

    # ------------------------------------------------------------------
    # 1. Group 35A: MemoryFormat & Storage Mutators
    # ------------------------------------------------------------------

    def test_memory_format_and_storage_mutators_parity(self) -> None:
        # 1. MemoryFormat constants exist and are mutually distinct
        fmts = (fire.contiguous_format, fire.preserve_format, fire.channels_last, fire.channels_last_3d)
        self.assertEqual(len(set(fmts)), 4)

        # 2. 4D `to(memory_format=fire.channels_last)` exact strides & `is_contiguous` (including C==1 & H==W==1)
        for sh in ((2, 3, 4, 5), (2, 1, 4, 5), (2, 3, 1, 1), (4, 1, 1, 1)):
            with self.subTest(channels_last_4d=sh):
                t = det_sin(sh, 1.0 + sum(sh), 1.0)
                f = fire.from_torch(t)
                cl_t = t.to(memory_format=torch.channels_last)
                cl_f = f.to(memory_format=fire.channels_last)
                self.assertEqual(cl_f.shape, tuple(cl_t.shape))
                self.assertEqual(cl_f.strides, tuple(cl_t.stride()))
                self.assertEqual(
                    bool(cl_f.is_contiguous(memory_format=fire.channels_last)),
                    bool(cl_t.is_contiguous(memory_format=torch.channels_last)),
                )
                self.assertEqual(
                    bool(cl_f.is_contiguous(memory_format=fire.contiguous_format)),
                    bool(cl_t.is_contiguous(memory_format=torch.contiguous_format)),
                )
                self._close(cl_f, cl_t, tol=1e-6)

                # preserve_format preserves layout & contiguous_format restores NCHW strides
                pres_f = cl_f.to(memory_format=fire.preserve_format)
                self.assertEqual(pres_f.strides, cl_f.strides)
                self._close(pres_f, cl_t, tol=1e-6)
                back_t = cl_t.to(memory_format=torch.contiguous_format)
                back_f = cl_f.to(memory_format=fire.contiguous_format)
                self.assertEqual(back_f.strides, tuple(back_t.stride()))
                self._close(back_f, back_t, tol=1e-6)

        # Autograd through 4D channels_last conversion
        x4_t = det_sin([2, 3, 4, 5], 2.5, 1.0).requires_grad_(True)
        x4_f = fire.from_torch(x4_t.detach(), requires_grad=True)
        y4_t = x4_t.to(memory_format=torch.channels_last) * 1.75 - 0.5
        y4_f = x4_f.to(memory_format=fire.channels_last) * 1.75 - 0.5
        self._close(y4_f, y4_t, tol=1e-5)
        w_loss_t(y4_t).backward()
        w_loss_f(y4_f).backward()
        self._close(x4_f.grad, x4_t.grad, tol=1e-4)

        # 3. 5D `to(memory_format=fire.channels_last_3d)` exact strides & `is_contiguous`
        for sh5 in ((2, 3, 2, 4, 5), (2, 1, 2, 4, 5), (2, 3, 1, 1, 1)):
            with self.subTest(channels_last_5d=sh5):
                t5 = det_sin(sh5, 3.0 + sum(sh5), 1.0)
                f5 = fire.from_torch(t5)
                cl5_t = t5.to(memory_format=torch.channels_last_3d)
                cl5_f = f5.to(memory_format=fire.channels_last_3d)
                self.assertEqual(cl5_f.shape, tuple(cl5_t.shape))
                self.assertEqual(cl5_f.strides, tuple(cl5_t.stride()))
                self.assertEqual(
                    bool(cl5_f.is_contiguous(memory_format=fire.channels_last_3d)),
                    bool(cl5_t.is_contiguous(memory_format=torch.channels_last_3d)),
                )
                self.assertEqual(
                    bool(cl5_f.is_contiguous(memory_format=fire.contiguous_format)),
                    bool(cl5_t.is_contiguous(memory_format=torch.contiguous_format)),
                )
                self._close(cl5_f, cl5_t, tol=1e-6)

        # 4. `empty_strided`, `new_empty_strided`, `empty_permuted`
        es_t = torch.empty_strided((2, 3), (10, 2), dtype=torch.float32)
        es_f = fire.empty_strided((2, 3), (10, 2), dtype=fire.float32)
        self.assertEqual(es_f.shape, tuple(es_t.shape))
        self.assertEqual(es_f.strides, tuple(es_t.stride()))
        self.assertEqual(es_f.dtype, fire.float32)

        nes_base = fire.zeros((2, 2), dtype=fire.float64)
        nes_f = nes_base.new_empty_strided((2, 3), (8, 2))
        self.assertEqual(nes_f.shape, (2, 3))
        self.assertEqual(nes_f.strides, (8, 2))
        self.assertEqual(nes_f.dtype, fire.float64)
        self.assertEqual(nes_f.device, nes_base.device)

        ep_t = torch.empty_permuted((2, 3, 4, 5), (0, 2, 3, 1), dtype=torch.float32)
        ep_f = fire.empty_permuted((2, 3, 4, 5), (0, 2, 3, 1), dtype=fire.float32)
        self.assertEqual(ep_f.shape, tuple(ep_t.shape))
        self.assertEqual(ep_f.strides, tuple(ep_t.stride()))
        self.assertTrue(bool(ep_f.is_contiguous(memory_format=fire.channels_last)))

        # 5. `as_strided_` & `as_strided_scatter` (forward + backward + finite-diff gradcheck)
        vec12_t = torch.arange(12, dtype=torch.float32)
        as_t = vec12_t.clone()
        as_f = fire.from_torch(vec12_t)
        ret_as = as_f.as_strided_((2, 3), (4, 1), 2)
        as_t.as_strided_((2, 3), (4, 1), 2)
        self.assertIs(ret_as, as_f)
        self.assertEqual(as_f.shape, tuple(as_t.shape))
        self.assertEqual(as_f.strides, tuple(as_t.stride()))
        self.assertEqual(as_f.storage_offset, 2)
        self._close(as_f, as_t, tol=0.0)

        sc_base_raw = det_sin([12], 5.0, 1.0, dtype=torch.float64)
        sc_src_raw = det_sin([2, 2], 6.0, 1.2, dtype=torch.float64)
        sc_base_t = sc_base_raw.clone().requires_grad_(True)
        sc_src_t = sc_src_raw.clone().requires_grad_(True)
        sc_base_f = fire.from_torch(sc_base_raw, requires_grad=True)
        sc_src_f = fire.from_torch(sc_src_raw, requires_grad=True)
        sc_out_t_fwd = torch.as_strided_scatter(sc_base_raw, sc_src_raw, (2, 2), (3, 1), storage_offset=2)
        sc_out_t = sc_base_t.clone()
        sc_out_t.as_strided((2, 2), (3, 1), 2).copy_(sc_src_t)
        sc_out_f = fire.as_strided_scatter(sc_base_f, sc_src_f, (2, 2), (3, 1), 2)
        self._close(sc_out_f, sc_out_t_fwd, tol=1e-6)
        self._close(sc_out_f, sc_out_t, tol=1e-6)
        w_loss_t(sc_out_t).backward()
        w_loss_f(sc_out_f).backward()
        self._close(sc_base_f.grad, sc_base_t.grad, tol=1e-6)
        self._close(sc_src_f.grad, sc_src_t.grad, tol=1e-6)

        # Central finite-difference gradcheck on float64 `as_strided_scatter`
        eps = 1e-5
        w_sc = det_sin([12], 77.0, 1.0, dtype=torch.float64)
        w_sc_f = fire.from_torch(w_sc)
        num_grad_base = torch.zeros_like(sc_base_raw)
        for i in range(12):
            p = sc_base_raw.clone()
            m = sc_base_raw.clone()
            p[i] += eps
            m[i] -= eps
            lp = float(fire.sum(fire.as_strided_scatter(fire.from_torch(p), fire.from_torch(sc_src_raw), (2, 2), (3, 1), 2) * w_sc_f).item())
            lm = float(fire.sum(fire.as_strided_scatter(fire.from_torch(m), fire.from_torch(sc_src_raw), (2, 2), (3, 1), 2) * w_sc_f).item())
            num_grad_base[i] = (lp - lm) / (2.0 * eps)
        self._close(sc_base_f.grad, num_grad_base, tol=1e-5)

        num_grad_src = torch.zeros_like(sc_src_raw)
        for r in range(2):
            for c in range(2):
                p = sc_src_raw.clone()
                m = sc_src_raw.clone()
                p[r, c] += eps
                m[r, c] -= eps
                lp = float(fire.sum(fire.as_strided_scatter(fire.from_torch(sc_base_raw), fire.from_torch(p), (2, 2), (3, 1), 2) * w_sc_f).item())
                lm = float(fire.sum(fire.as_strided_scatter(fire.from_torch(sc_base_raw), fire.from_torch(m), (2, 2), (3, 1), 2) * w_sc_f).item())
                num_grad_src[r, c] = (lp - lm) / (2.0 * eps)
        self._close(sc_src_f.grad, num_grad_src, tol=1e-5)

        # 6. `resize_`, `resize_as_`, `set_`, `untyped_storage()`
        rz_init = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        rz_t = rz_init.clone()
        rz_f = fire.from_torch(rz_init)
        self.assertIs(rz_f.resize_((2, 3)), rz_f)
        rz_t.resize_((2, 3))
        self.assertEqual(rz_f.shape, (2, 3))
        self._close(rz_f, rz_t, tol=0.0)

        target_shape_f = fire.zeros((4, 2), dtype=fire.float32)
        self.assertIs(rz_f.resize_as_(target_shape_f), rz_f)
        self.assertEqual(rz_f.shape, (4, 2))

        src_set_t = torch.arange(8, dtype=torch.float32)
        src_set_f = fire.from_torch(src_set_t)
        dst_set_f = fire.empty((0,), dtype=fire.float32)
        dst_set_t = torch.empty(0, dtype=torch.float32)
        self.assertIs(dst_set_f.set_(src_set_f), dst_set_f)
        dst_set_t.set_(src_set_t)
        self.assertEqual(dst_set_f.shape, tuple(dst_set_t.shape))
        self._close(dst_set_f, dst_set_t, tol=0.0)

        dst_sub_f = fire.empty((0,), dtype=fire.float32)
        dst_sub_t = torch.empty(0, dtype=torch.float32)
        self.assertIs(dst_sub_f.set_(src_set_f, 1, (2, 2), (2, 1)), dst_sub_f)
        dst_sub_t.set_(src_set_t, 1, (2, 2), (2, 1))
        self.assertEqual(dst_sub_f.shape, tuple(dst_sub_t.shape))
        self.assertEqual(dst_sub_f.strides, tuple(dst_sub_t.stride()))
        self._close(dst_sub_f, dst_sub_t, tol=0.0)

        dst_u_f = fire.empty((0,), dtype=fire.float32)
        dst_u_t = torch.empty(0, dtype=torch.float32)
        self.assertIs(dst_u_f.set_(src_set_f.untyped_storage(), 1, (2, 2), (2, 1)), dst_u_f)
        dst_u_t.set_(src_set_t.untyped_storage(), 1, (2, 2), (2, 1))
        self.assertEqual(dst_u_f.shape, tuple(dst_u_t.shape))
        self.assertEqual(dst_u_f.strides, tuple(dst_u_t.stride()))
        self._close(dst_u_f, dst_u_t, tol=0.0)

        st_t = rz_init.untyped_storage()
        st_f = fire.from_torch(rz_init).untyped_storage()
        self.assertEqual(int(_call_or_attr(st_f, "nbytes")), int(st_t.nbytes()))
        self.assertGreater(int(_call_or_attr(st_f, "data_ptr")), 0)
        self.assertEqual(str(_call_or_attr(st_f, "device")), str(st_t.device))
        self.assertEqual(bool(_call_or_attr(st_f, "is_pinned")), bool(st_t.is_pinned()))
        self.assertEqual(bool(_call_or_attr(st_f, "is_shared")), bool(st_t.is_shared()))

    # ------------------------------------------------------------------
    # 2. Group 35B: FlexAttention, BlockMask & SDPBackend / sdpa_kernel
    # ------------------------------------------------------------------

    def test_flex_attention_and_sdp_backend_parity(self) -> None:
        from fire.nn.attention import SDPBackend, sdpa_kernel
        from fire.nn.attention.flex_attention import BlockMask, create_block_mask, create_mask, flex_attention

        # 1. `SDPBackend` & `sdpa_kernel` context manager parity
        self.assertEqual(SDPBackend.MATH.value, tattn.SDPBackend.MATH.value)
        q_sdpa_t = det_sin([2, 4, 6, 8], 10.0, 0.5)
        k_sdpa_t = det_sin([2, 4, 6, 8], 11.0, 0.5)
        v_sdpa_t = det_sin([2, 4, 6, 8], 12.0, 0.5)
        with tattn.sdpa_kernel([tattn.SDPBackend.MATH]):
            ref_sdpa = TF.scaled_dot_product_attention(q_sdpa_t, k_sdpa_t, v_sdpa_t, is_causal=True)
        with sdpa_kernel([SDPBackend.MATH]):
            got_sdpa = FF.scaled_dot_product_attention(
                fire.from_torch(q_sdpa_t), fire.from_torch(k_sdpa_t), fire.from_torch(v_sdpa_t), is_causal=True
            )
        self._close(got_sdpa, ref_sdpa, tol=1e-4)

        # 2. `create_mask` & `create_block_mask` (`BlockMask`) vs PyTorch
        def causal_mask_mod(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        mask_t = tflex.create_mask(causal_mask_mod, 2, 4, 8, 8)
        mask_f = create_mask(causal_mask_mod, 2, 4, 8, 8)
        self._close(mask_f, mask_t, tol=0.0)

        bm_t = tflex.create_block_mask(causal_mask_mod, 2, 4, 8, 8, BLOCK_SIZE=4)
        bm_f = create_block_mask(causal_mask_mod, 2, 4, 8, 8, BLOCK_SIZE=4)
        self.assertIsInstance(bm_f, BlockMask)
        self.assertEqual(bm_f.shape, (2, 4, 8, 8))
        self.assertGreater(float(bm_f.sparsity()), 0.0)
        self._close(bm_f.to_dense(), mask_t, tol=0.0)

        # 3. Fast C-ABI `score_mod_kind` across all 8 modes + GQA + `return_lse=True` (fwd + bwd)
        B, Hq, Hkv, T, D = 2, 4, 2, 8, 16
        q_base = det_sin([B, Hq, T, D], 13.0, 0.5)
        k_base = det_sin([B, Hq, T, D], 14.0, 0.5)
        v_base = det_sin([B, Hq, T, D], 15.0, 0.5)
        k_gqa_base = det_sin([B, Hkv, T, D], 16.0, 0.5)
        v_gqa_base = det_sin([B, Hkv, T, D], 17.0, 0.5)

        q_idx = torch.arange(T).view(1, 1, T, 1)
        kv_idx = torch.arange(T).view(1, 1, 1, T)
        causal_bool = (kv_idx <= q_idx).expand(B, Hq, T, T)
        win_bool = ((kv_idx <= q_idx) & ((q_idx - kv_idx) < 3)).expand(B, Hq, T, T)
        default_slopes = torch.tensor(
            [2.0 ** (-8.0 * (h + 1) / Hq) for h in range(Hq)], dtype=torch.float32
        ).view(1, Hq, 1, 1)
        custom_slopes_t = torch.tensor([0.5, 0.25, 0.125, 0.0625], dtype=torch.float32)
        doc_ids_t = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2], [0, 0, 1, 1, 1, 1, 2, 2]], dtype=torch.int64)
        doc_bool = (doc_ids_t[:, None, :, None] == doc_ids_t[:, None, None, :]).expand(B, Hq, T, T)
        bias_base = det_sin([1, Hq, T, T], 18.0, 0.25)

        fast_cases = [
            ("noop", dict(score_mod_kind="noop"), None, None, False, False),
            ("causal", dict(score_mod_kind="causal"), None, causal_bool, False, False),
            ("sliding_window", dict(score_mod_kind="sliding_window", window_size=3), None, win_bool, False, False),
            (
                "alibi_default",
                dict(score_mod_kind="alibi"),
                lambda s: s + default_slopes * (kv_idx - q_idx).to(s.dtype),
                None,
                False,
                False,
            ),
            (
                "alibi_custom",
                dict(score_mod_kind="alibi", alibi_slopes=fire.from_torch(custom_slopes_t)),
                lambda s: s + custom_slopes_t.view(1, Hq, 1, 1) * (kv_idx - q_idx).to(s.dtype),
                None,
                False,
                False,
            ),
            (
                "softcap",
                dict(score_mod_kind="softcap", softcap=5.0),
                lambda s: 5.0 * torch.tanh(s / 5.0),
                None,
                False,
                False,
            ),
            (
                "softcap_causal",
                dict(score_mod_kind="softcap_causal", softcap=5.0),
                lambda s: 5.0 * torch.tanh(s / 5.0),
                causal_bool,
                False,
                False,
            ),
            (
                "document_mask",
                dict(score_mod_kind="document_mask", doc_ids=fire.from_torch(doc_ids_t)),
                None,
                doc_bool,
                False,
                False,
            ),
            (
                "causal_gqa_block_mask",
                dict(score_mod_kind="noop", block_mask=bm_f),
                None,
                causal_bool,
                True,
                False,
            ),
        ]

        for label, extra_kw, ref_mod, ref_mask, use_gqa, _ in fast_cases:
            with self.subTest(flex_fast_mode=label):
                kb, vb = (k_gqa_base, v_gqa_base) if use_gqa else (k_base, v_base)
                qt = q_base.clone().requires_grad_(True)
                kt = kb.clone().requires_grad_(True)
                vt = vb.clone().requires_grad_(True)
                qf = fire.from_torch(q_base, requires_grad=True)
                kf = fire.from_torch(kb, requires_grad=True)
                vf = fire.from_torch(vb, requires_grad=True)

                out_t, lse_t = _ref_flex_attention_torch(
                    qt, kt, vt, score_mod_fn=ref_mod, mask_bool=ref_mask, enable_gqa=use_gqa
                )
                out_f, lse_f = flex_attention(
                    qf, kf, vf, enable_gqa=use_gqa, return_lse=True, **extra_kw
                )
                self._close(out_f, out_t, tol=1e-4)
                self._close(lse_f, lse_t, tol=1e-4)

                w_loss_t(out_t).backward()
                w_loss_f(out_f).backward()
                self._close(qf.grad, qt.grad, tol=1e-4)
                self._close(kf.grad, kt.grad, tol=1e-4)
                self._close(vf.grad, vt.grad, tol=1e-4)

        # Live PyTorch `flex_attention` forward parity check (PyTorch CPU supports fwd with requires_grad=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt_flex_out, pt_flex_lse = tflex.flex_attention(
                q_base, k_gqa_base, v_gqa_base, block_mask=bm_t, enable_gqa=True, return_lse=True
            )
        fire_bm_out, fire_bm_lse = flex_attention(
            fire.from_torch(q_base),
            fire.from_torch(k_gqa_base),
            fire.from_torch(v_gqa_base),
            block_mask=bm_f,
            enable_gqa=True,
            return_lse=True,
        )
        self._close(fire_bm_out, pt_flex_out, tol=1e-4)
        self._close(fire_bm_lse, pt_flex_lse, tol=1e-4)

        # `bias_tensor` mode with differentiable broadcast bias gradient
        qt_b = q_base.clone().requires_grad_(True)
        kt_b = k_base.clone().requires_grad_(True)
        vt_b = v_base.clone().requires_grad_(True)
        bt_b = bias_base.clone().requires_grad_(True)
        qf_b = fire.from_torch(q_base, requires_grad=True)
        kf_b = fire.from_torch(k_base, requires_grad=True)
        vf_b = fire.from_torch(v_base, requires_grad=True)
        bf_b = fire.from_torch(bias_base, requires_grad=True)
        out_bt, _ = _ref_flex_attention_torch(qt_b, kt_b, vt_b, score_mod_fn=lambda s: s + bt_b)
        out_bf = flex_attention(qf_b, kf_b, vf_b, score_mod_kind="bias_tensor", bias=bf_b)
        self._close(out_bf, out_bt, tol=1e-4)
        w_loss_t(out_bt).backward()
        w_loss_f(out_bf).backward()
        self._close(qf_b.grad, qt_b.grad, tol=1e-4)
        self._close(kf_b.grad, kt_b.grad, tol=1e-4)
        self._close(vf_b.grad, vt_b.grad, tol=1e-4)
        self._close(bf_b.grad, bt_b.grad, tol=1e-4)

        # 4. Arbitrary Python `score_mod` closure autograd vs PyTorch
        def py_score_mod_f(score, b, h, q_i, kv_i):
            delta = (kv_i - q_i).to(dtype=score.dtype) if hasattr(kv_i, "to") else float(kv_i - q_i)
            return 6.0 * fire.tanh(score / 6.0) + 0.04 * delta

        def py_score_mod_t(score, b, h, q_i, kv_i):
            return 6.0 * torch.tanh(score / 6.0) + 0.04 * (kv_i - q_i).to(score.dtype)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt_closure_fwd, pt_closure_lse = tflex.flex_attention(
                q_base, k_gqa_base, v_gqa_base, score_mod=py_score_mod_t, block_mask=bm_t, enable_gqa=True, return_lse=True
            )
        qt_c = q_base.clone().requires_grad_(True)
        kt_c = k_gqa_base.clone().requires_grad_(True)
        vt_c = v_gqa_base.clone().requires_grad_(True)
        qf_c = fire.from_torch(q_base, requires_grad=True)
        kf_c = fire.from_torch(k_gqa_base, requires_grad=True)
        vf_c = fire.from_torch(v_gqa_base, requires_grad=True)

        out_ct, lse_ct = _ref_flex_attention_torch(
            qt_c,
            kt_c,
            vt_c,
            score_mod_fn=lambda s: 6.0 * torch.tanh(s / 6.0) + 0.04 * (kv_idx - q_idx).to(s.dtype),
            mask_bool=causal_bool,
            enable_gqa=True,
        )
        out_cf, lse_cf = flex_attention(
            qf_c, kf_c, vf_c, score_mod=py_score_mod_f, block_mask=bm_f, enable_gqa=True, return_lse=True
        )
        self._close(out_cf, pt_closure_fwd, tol=1e-4)
        self._close(lse_cf, pt_closure_lse, tol=1e-4)
        self._close(out_cf, out_ct, tol=1e-4)
        self._close(lse_cf, lse_ct, tol=1e-4)
        w_loss_t(out_ct).backward()
        w_loss_f(out_cf).backward()
        self._close(qf_c.grad, qt_c.grad, tol=1e-4)
        self._close(kf_c.grad, kt_c.grad, tol=1e-4)
        self._close(vf_c.grad, vt_c.grad, tol=1e-4)

    # ------------------------------------------------------------------
    # 3. Group 35B: SobolEngine(1111), ConvTBC, FractionalMaxPool, RReLU, Threshold, Binomial, Poisson
    # ------------------------------------------------------------------

    def test_sobol_1111_conv_tbc_fractional_pool_rrelu_threshold_binomial_poisson(self) -> None:
        from fire.quasirandom import SobolEngine

        # 1. Bit-exact (`max_diff == 0.0`) SobolEngine parity at dim=5 and dim=1111
        for dim in (5, 1111):
            for f_dt, t_dt in ((fire.float32, torch.float32), (fire.float64, torch.float64)):
                with self.subTest(sobol_dim=dim, dtype=str(f_dt)):
                    sf = SobolEngine(dimension=dim, scramble=False)
                    st = tqr.SobolEngine(dimension=dim, scramble=False)
                    self.assertEqual(sf.dimension, dim)
                    self.assertEqual(sf.num_generated, 0)

                    p_f = sf.draw(12, dtype=f_dt)
                    p_t = st.draw(12, dtype=t_dt)
                    self.assertEqual(p_f.shape, (12, dim))
                    self.assertEqual(sf.num_generated, st.num_generated)
                    self.assertEqual(float((p_f.to_torch() - p_t).abs().max().item()), 0.0)

                    # fast_forward + draw
                    sf.fast_forward(17)
                    st.fast_forward(17)
                    self.assertEqual(sf.num_generated, st.num_generated)
                    ff_f = sf.draw(7, dtype=f_dt)
                    ff_t = st.draw(7, dtype=t_dt)
                    self.assertEqual(float((ff_f.to_torch() - ff_t).abs().max().item()), 0.0)

                    # reset + draw_base2
                    sf.reset()
                    st.reset()
                    self.assertEqual(sf.num_generated, 0)
                    b2_f1 = sf.draw_base2(3, dtype=f_dt)
                    b2_t1 = st.draw_base2(3, dtype=t_dt)
                    self.assertEqual(float((b2_f1.to_torch() - b2_t1).abs().max().item()), 0.0)
                    b2_f2 = sf.draw_base2(3, dtype=f_dt)
                    b2_t2 = st.draw_base2(3, dtype=t_dt)
                    self.assertEqual(float((b2_f2.to_torch() - b2_t2).abs().max().item()), 0.0)
                    self.assertEqual(sf.num_generated, 16)

        # Scrambled SobolEngine reproducibility across reset + non-power-of-2 draw_base2 rejection
        scr = SobolEngine(dimension=8, scramble=True, seed=1234)
        s_a = scr.draw(8, dtype=fire.float64)
        self.assertEqual(s_a.shape, (8, 8))
        self.assertGreaterEqual(float(s_a.to_torch().min().item()), 0.0)
        self.assertLess(float(s_a.to_torch().max().item()), 1.0)
        scr.reset()
        s_b = scr.draw(8, dtype=fire.float64)
        self.assertEqual(float((s_a.to_torch() - s_b.to_torch()).abs().max().item()), 0.0)

        bad_b2 = SobolEngine(dimension=4, scramble=False)
        _ = bad_b2.draw(3, dtype=fire.float32)
        with self.assertRaises((FireError, ValueError)):
            bad_b2.draw_base2(2, dtype=fire.float32)

        # 2. `conv_tbc` fwd+bwd vs `torch.conv_tbc`
        for pad in (0, 1):
            with self.subTest(conv_tbc_pad=pad):
                xt = det_sin([7, 2, 4], 20.0 + pad, 0.8).requires_grad_(True)
                wt = det_sin([3, 4, 5], 21.0 + pad, 0.6).requires_grad_(True)
                bt = det_sin([5], 22.0 + pad, 0.3).requires_grad_(True)
                xf = fire.from_torch(xt.detach(), requires_grad=True)
                wf = fire.from_torch(wt.detach(), requires_grad=True)
                bf = fire.from_torch(bt.detach(), requires_grad=True)
                yt = torch.conv_tbc(xt, wt, bt, pad=pad)
                yf = fire.conv_tbc(xf, wf, bf, pad=pad)
                self._close(yf, yt, tol=1e-4)
                w_loss_t(yt).backward()
                w_loss_f(yf).backward()
                self._close(xf.grad, xt.grad, tol=1e-4)
                self._close(wf.grad, wt.grad, tol=1e-4)
                self._close(bf.grad, bt.grad, tol=1e-4)

        # 3. `F.fractional_max_pool2d` & `F.fractional_max_pool3d` with explicit `_random_samples`
        x2_base = det_distinct([2, 3, 7, 8], 23.0, 1.0)
        rs2_t = torch.tensor(
            [[[0.15, 0.65], [0.45, 0.25], [0.80, 0.35]], [[0.30, 0.75], [0.55, 0.10], [0.20, 0.90]]],
            dtype=torch.float32,
        )
        x2_t = x2_base.clone().requires_grad_(True)
        x2_f = fire.from_torch(x2_base, requires_grad=True)
        y2_t, idx2_t = TF.fractional_max_pool2d(
            x2_t, (2, 2), output_size=(3, 4), return_indices=True, _random_samples=rs2_t
        )
        y2_f, idx2_f = FF.fractional_max_pool2d(
            x2_f, (2, 2), output_size=(3, 4), return_indices=True, _random_samples=fire.from_torch(rs2_t)
        )
        self._close(y2_f, y2_t, tol=1e-5)
        self._close(idx2_f, idx2_t, tol=0.0)
        w_loss_t(y2_t).backward()
        w_loss_f(y2_f).backward()
        self._close(x2_f.grad, x2_t.grad, tol=1e-5)

        y2_plain = FF.fractional_max_pool2d(
            fire.from_torch(x2_base), (2, 2), output_size=(3, 4), return_indices=False, _random_samples=fire.from_torch(rs2_t)
        )
        self._close(y2_plain, y2_t, tol=1e-5)

        x3_base = det_distinct([2, 2, 5, 6, 5], 24.0, 1.0)
        rs3_t = torch.tensor(
            [[[0.20, 0.50, 0.80], [0.65, 0.30, 0.15]], [[0.40, 0.70, 0.25], [0.10, 0.85, 0.55]]],
            dtype=torch.float32,
        )
        x3_t = x3_base.clone().requires_grad_(True)
        x3_f = fire.from_torch(x3_base, requires_grad=True)
        y3_t, idx3_t = TF.fractional_max_pool3d(
            x3_t, (2, 2, 2), output_size=(2, 3, 2), return_indices=True, _random_samples=rs3_t
        )
        y3_f, idx3_f = FF.fractional_max_pool3d(
            x3_f, (2, 2, 2), output_size=(2, 3, 2), return_indices=True, _random_samples=fire.from_torch(rs3_t)
        )
        self._close(y3_f, y3_t, tol=1e-5)
        self._close(idx3_f, idx3_t, tol=0.0)
        w_loss_t(y3_t).backward()
        w_loss_f(y3_f).backward()
        self._close(x3_f.grad, x3_t.grad, tol=1e-5)

        # 4. `F.rrelu` (eval exact + train bounds), `F.threshold`, `nn.FractionalMaxPool2d`, `nn.RReLU`, `nn.Threshold`
        act_base = torch.tensor([[-2.3, -0.45, 0.65, 1.85], [-1.1, 0.05, 0.55, -0.35]], dtype=torch.float32)
        rr_t = act_base.clone().requires_grad_(True)
        rr_f = fire.from_torch(act_base, requires_grad=True)
        rro_t = TF.rrelu(rr_t, lower=0.1, upper=0.3, training=False)
        rro_f = FF.rrelu(rr_f, lower=0.1, upper=0.3, training=False)
        self._close(rro_f, rro_t, tol=1e-5)
        w_loss_t(rro_t).backward()
        w_loss_f(rro_f).backward()
        self._close(rr_f.grad, rr_t.grad, tol=1e-5)

        rr_tr_f = fire.from_torch(act_base, requires_grad=True)
        rro_tr_f = FF.rrelu(rr_tr_f, lower=0.1, upper=0.3, training=True)
        rro_tr_pt = rro_tr_f.to_torch()
        pos_mask = act_base > 0
        self.assertTrue(bool(torch.allclose(rro_tr_pt[pos_mask], act_base[pos_mask])))
        neg_ratios = rro_tr_pt[~pos_mask] / act_base[~pos_mask]
        self.assertTrue(bool(((neg_ratios >= 0.1 - 1e-6) & (neg_ratios <= 0.3 + 1e-6)).all()))
        rro_tr_f.sum().backward()
        self.assertTrue(bool(torch.allclose(rr_tr_f.grad.to_torch()[pos_mask], torch.ones_like(act_base[pos_mask]))))

        th_t = act_base.clone().requires_grad_(True)
        th_f = fire.from_torch(act_base, requires_grad=True)
        tho_t = TF.threshold(th_t, 0.2, -1.5)
        tho_f = FF.threshold(th_f, 0.2, -1.5)
        self._close(tho_f, tho_t, tol=1e-6)
        w_loss_t(tho_t).backward()
        w_loss_f(tho_f).backward()
        self._close(th_f.grad, th_t.grad, tol=1e-6)

        fmp_mod_t = tnn.FractionalMaxPool2d((2, 2), output_size=(3, 4), _random_samples=rs2_t)
        fmp_mod_f = fnn.FractionalMaxPool2d((2, 2), output_size=(3, 4), _random_samples=fire.from_torch(rs2_t))
        self._close(fmp_mod_f(fire.from_torch(x2_base)), fmp_mod_t(x2_base), tol=1e-5)

        rrelu_mod_t = tnn.RReLU(0.125, 0.375).eval()
        rrelu_mod_f = fnn.RReLU(0.125, 0.375).eval()
        self._close(rrelu_mod_f(fire.from_torch(act_base)), rrelu_mod_t(act_base), tol=1e-5)

        th_mod_t = tnn.Threshold(0.2, -2.0)
        th_mod_f = fnn.Threshold(0.2, -2.0)
        self._close(th_mod_f(fire.from_torch(act_base)), th_mod_t(act_base), tol=1e-6)

        # 5. `fire.binomial` & `fire.poisson`
        b_cnt = fire.tensor([[10.0], [20.0]], dtype=fire.float32)
        b_p0 = fire.zeros((1, 3), dtype=fire.float32)
        b_p1 = fire.ones((1, 3), dtype=fire.float32)
        self._close(fire.binomial(b_cnt, b_p0), torch.zeros((2, 3), dtype=torch.float32), tol=0.0)
        self._close(fire.binomial(b_cnt, b_p1), torch.tensor([[10.0] * 3, [20.0] * 3]), tol=0.0)

        b_stat = fire.binomial(fire.full((2048,), 20.0), fire.full((2048,), 0.35)).to_torch()
        self.assertTrue(bool(((b_stat >= 0.0) & (b_stat <= 20.0)).all()))
        self.assertTrue(bool(torch.allclose(b_stat, b_stat.round())))
        self.assertAlmostEqual(float(b_stat.mean().item()), 7.0, delta=0.5)

        self._close(fire.poisson(fire.zeros((4, 3))), torch.zeros((4, 3)), tol=0.0)
        for rate, delta in ((3.5, 0.5), (25.0, 1.5)):
            p_stat = fire.poisson(fire.full((2048,), rate)).to_torch()
            self.assertTrue(bool((p_stat >= 0.0).all()))
            self.assertTrue(bool(torch.allclose(p_stat, p_stat.round())))
            self.assertAlmostEqual(float(p_stat.mean().item()), rate, delta=delta)

    # ------------------------------------------------------------------
    # 4. Group 35C: *_copy Ops, Cross-Aliases, Special, Distributions & 9 Submodules
    # ------------------------------------------------------------------

    def test_copy_ops_cross_aliases_special_distributions_and_9_submodules(self) -> None:
        # 1. All 11 `*_copy` ops: independent storage + exact forward & autograd backward vs PyTorch
        x2d = det_sin([3, 4], 30.0, 1.0)
        x3d = det_sin([2, 3, 4], 31.0, 1.0)
        x_sq = det_sin([2, 1, 3, 1], 32.0, 1.0)
        x_diag = det_sin([4, 4], 33.0, 1.0)
        x_1d = det_sin([10], 34.0, 1.0)

        single_copy_cases = [
            ("view_copy", x2d, lambda t: fire.view_copy(t, (4, 3)), lambda t: torch.view_copy(t, (4, 3))),
            ("permute_copy", x3d, lambda t: fire.permute_copy(t, (2, 0, 1)), lambda t: torch.permute_copy(t, (2, 0, 1))),
            ("transpose_copy", x3d, lambda t: fire.transpose_copy(t, 0, 2), lambda t: torch.transpose_copy(t, 0, 2)),
            ("squeeze_copy_dim", x_sq, lambda t: fire.squeeze_copy(t, 1), lambda t: torch.squeeze_copy(t, 1)),
            ("squeeze_copy_all", x_sq, lambda t: fire.squeeze_copy(t), lambda t: torch.squeeze_copy(t)),
            ("unsqueeze_copy", x2d, lambda t: fire.unsqueeze_copy(t, 1), lambda t: torch.unsqueeze_copy(t, 1)),
            ("slice_copy", x2d, lambda t: fire.slice_copy(t, 1, 1, 4, 2), lambda t: torch.slice_copy(t, 1, 1, 4, 2)),
            ("select_copy", x2d, lambda t: fire.select_copy(t, 0, 1), lambda t: torch.select_copy(t, 0, 1)),
            ("diagonal_copy", x_diag, lambda t: fire.diagonal_copy(t, offset=1, dim1=0, dim2=1), lambda t: torch.diagonal_copy(t, offset=1, dim1=0, dim2=1)),
            ("as_strided_copy", x_1d, lambda t: fire.as_strided_copy(t, (2, 3), (3, 1), 1), lambda t: torch.as_strided_copy(t, (2, 3), (3, 1), 1)),
        ]
        for cname, base_t, fn_f, fn_t in single_copy_cases:
            with self.subTest(copy_op=cname):
                # Storage independence
                src_mut = fire.from_torch(base_t)
                cp_mut = fn_f(src_mut)
                cp_mut.fill_(99.0)
                self._close(src_mut, base_t, tol=0.0)
                # Forward + autograd backward
                xt = base_t.clone().requires_grad_(True)
                xf = fire.from_torch(base_t, requires_grad=True)
                yt = fn_t(xt)
                yf = fn_f(xf)
                self._close(yf, yt, tol=1e-6)
                w_loss_t(yt).backward()
                w_loss_f(yf).backward()
                self._close(xf.grad, xt.grad, tol=1e-5)

        for cname, fn_f, fn_t in (
            ("unbind_copy", lambda t: fire.unbind_copy(t, 0), lambda t: torch.unbind_copy(t, 0)),
            ("split_copy_int", lambda t: fire.split_copy(t, 2, dim=1), lambda t: torch.split_copy(t, 2, dim=1)),
            ("split_copy_list", lambda t: fire.split_copy(t, [1, 2, 1], dim=1), lambda t: torch.split_with_sizes_copy(t, [1, 2, 1], dim=1)),
        ):
            with self.subTest(copy_op=cname):
                src_mut = fire.from_torch(x2d)
                parts_mut = fn_f(src_mut)
                parts_mut[0].fill_(77.0)
                self._close(src_mut, x2d, tol=0.0)

                xt = x2d.clone().requires_grad_(True)
                xf = fire.from_torch(x2d, requires_grad=True)
                pt_parts = fn_t(xt)
                f_parts = fn_f(xf)
                self.assertEqual(len(f_parts), len(pt_parts))
                for pf_p, pt_p in zip(f_parts, pt_parts):
                    self._close(pf_p, pt_p, tol=1e-6)
                sum(w_loss_t(p) for p in pt_parts).backward()
                sum(w_loss_f(p) for p in f_parts).backward()
                self._close(xf.grad, xt.grad, tol=1e-5)

        # 2. Top-level constants & cross-aliases vs PyTorch
        self.assertEqual(fire.pi, torch.pi)
        self.assertEqual(fire.e, torch.e)
        self.assertEqual(fire.inf, torch.inf)
        self.assertTrue(math.isnan(fire.nan))
        self.assertIsNone(fire.newaxis)

        for (fa, fb), (ta, tb) in (
            ((fire.int32, fire.float32), (torch.int32, torch.float32)),
            ((fire.float32, fire.int32), (torch.float32, torch.int32)),
            ((fire.float32, fire.float64), (torch.float32, torch.float64)),
            ((fire.complex64, fire.float32), (torch.complex64, torch.float32)),
            ((fire.float32, fire.complex64), (torch.float32, torch.complex64)),
            ((fire.bool, fire.int64), (torch.bool, torch.int64)),
        ):
            self.assertEqual(fire.can_cast(fa, fb), torch.can_cast(ta, tb))

        self.assertEqual(fire.result_type(fire.zeros((2,), dtype=fire.int32), fire.zeros((2,), dtype=fire.float32)), fire.float32)
        self.assertEqual(fire.result_type(fire.zeros((2,), dtype=fire.float32), fire.zeros((2,), dtype=fire.float64)), fire.float64)
        self.assertEqual(fire.result_type(fire.zeros((2,), dtype=fire.int16), fire.zeros((2,), dtype=fire.int64)), fire.int64)
        self.assertEqual(fire.result_type(fire.zeros((2,), dtype=fire.float32), fire.zeros((2,), dtype=fire.complex64)), fire.complex64)

        sc_f = fire.scalar_tensor(3.5, dtype=fire.float32)
        sc_t = torch.scalar_tensor(3.5, dtype=torch.float32)
        self.assertEqual(sc_f.shape, ())
        self._close(sc_f, sc_t, tol=0.0)

        mat_a = det_sin([3, 4], 35.0, 0.9)
        mat_b = det_sin([4, 2], 36.0, 0.8)
        mat_c = det_sin([2, 5], 37.0, 0.7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ft = mat_a.clone().requires_grad_(True)
            ff = fire.from_torch(mat_a, requires_grad=True)
            fn_t = torch.frobenius_norm(ft, dim=(0, 1))
            fn_f = fire.frobenius_norm(ff)
            self._close(fn_f, fn_t, tol=1e-4)
            self._close(fire.frobenius_norm(fire.from_torch(mat_a), dim=(0, 1)), fn_t, tol=1e-4)
            fn_t.backward()
            fn_f.backward()
            self._close(ff.grad, ft.grad, tol=1e-4)
            self._close(fire.frobenius_norm(fire.from_torch(mat_a), dim=1, keepdim=True), torch.frobenius_norm(mat_a, dim=1, keepdim=True), tol=1e-4)
            self._close(fire.nuclear_norm(fire.from_torch(mat_a)), torch.nuclear_norm(mat_a), tol=1e-4)

            cm_at, cm_bt, cm_ct = (m.clone().requires_grad_(True) for m in (mat_a, mat_b, mat_c))
            cm_af, cm_bf, cm_cf = (fire.from_torch(m, requires_grad=True) for m in (mat_a, mat_b, mat_c))
            cmo_t = torch.chain_matmul(cm_at, cm_bt, cm_ct)
            cmo_f = fire.chain_matmul(cm_af, cm_bf, cm_cf)
            self._close(cmo_f, cmo_t, tol=1e-4)
            w_loss_t(cmo_t).backward()
            w_loss_f(cmo_f).backward()
            self._close(cm_af.grad, cm_at.grad, tol=1e-4)
            self._close(cm_bf.grad, cm_bt.grad, tol=1e-4)
            self._close(cm_cf.grad, cm_ct.grad, tol=1e-4)

        da_base = det_sin([3, 4], 38.0, 1.0)
        db_base = det_sin([3, 4], 39.0, 1.0) + 0.5
        for p_norm in (1.0, 2.0):
            dat, dbt = da_base.clone().requires_grad_(True), db_base.clone().requires_grad_(True)
            daf, dbf = fire.from_torch(da_base, requires_grad=True), fire.from_torch(db_base, requires_grad=True)
            do_t = torch.dist(dat, dbt, p=p_norm)
            do_f = fire.dist(daf, dbf, p=p_norm)
            self._close(do_f, do_t, tol=1e-4)
            do_t.backward()
            do_f.backward()
            self._close(daf.grad, dat.grad, tol=1e-4)
            self._close(dbf.grad, dbt.grad, tol=1e-4)

        z_base = det_complex([2, 3, 4], 40.0, 0.9)
        zt = z_base.clone().requires_grad_(True)
        zf = fire.from_torch(z_base, requires_grad=True)
        adj_t = torch.adjoint(zt)
        adj_f = fire.adjoint(zf)
        self._close(adj_f, adj_t, tol=1e-5)
        w_loss_complex_t(adj_t).backward()
        w_loss_complex_f(adj_f).backward()
        self._close(zf.grad, zt.grad, tol=1e-4)

        cp_z_t = torch.conj_physical(z_base)
        cp_z_src = fire.from_torch(z_base)
        cp_z_f = fire.conj_physical(cp_z_src)
        self._close(cp_z_f, cp_z_t, tol=1e-6)
        self.assertNotEqual(cp_z_f.storage_id, cp_z_src.storage_id)
        cp_z_f.copy_(fire.from_torch(torch.zeros_like(z_base)))
        self._close(cp_z_src, z_base, tol=0.0)

        # 3. `F.gumbel_softmax` & `F.multi_head_attention_forward`
        gs_logits = fire.from_torch(det_sin([4, 5], 41.0, 1.2), requires_grad=True)
        gs_soft = FF.gumbel_softmax(gs_logits, tau=0.8, hard=False, dim=-1)
        self.assertEqual(gs_soft.shape, (4, 5))
        self._close(fire.sum(gs_soft, dim=-1), torch.ones(4), tol=1e-4)
        gs_hard = FF.gumbel_softmax(gs_logits, tau=0.8, hard=True, dim=-1)
        gs_hard_pt = gs_hard.to_torch()
        self._close(gs_hard.sum(dim=-1), torch.ones(4), tol=1e-5)
        self.assertTrue(bool(((gs_hard_pt == 0.0) | (gs_hard_pt == 1.0)).all()))
        w_loss_f(gs_hard).backward()
        self.assertIsNotNone(gs_logits.grad)
        self.assertTrue(bool(torch.isfinite(gs_logits.grad.to_torch()).all()))

        L, N, E, H = 5, 2, 8, 2
        mq_t = det_sin([L, N, E], 42.0, 0.5).requires_grad_(True)
        mk_t = det_sin([L, N, E], 43.0, 0.5).requires_grad_(True)
        mv_t = det_sin([L, N, E], 44.0, 0.5).requires_grad_(True)
        miw_t = det_sin([3 * E, E], 45.0, 0.3).requires_grad_(True)
        mib_t = det_sin([3 * E], 46.0, 0.1).requires_grad_(True)
        mow_t = det_sin([E, E], 47.0, 0.3).requires_grad_(True)
        mob_t = det_sin([E], 48.0, 0.1).requires_grad_(True)
        mq_f, mk_f, mv_f, miw_f, mib_f, mow_f, mob_f = (
            fire.from_torch(t.detach(), requires_grad=True)
            for t in (mq_t, mk_t, mv_t, miw_t, mib_t, mow_t, mob_t)
        )
        mha_out_t, mha_w_t = TF.multi_head_attention_forward(
            mq_t, mk_t, mv_t, E, H, miw_t, mib_t, None, None, False, 0.0, mow_t, mob_t, training=False
        )
        mha_out_f, mha_w_f = FF.multi_head_attention_forward(
            mq_f, mk_f, mv_f, E, H, miw_f, mib_f, None, None, False, 0.0, mow_f, mob_f, training=False
        )
        self._close(mha_out_f, mha_out_t, tol=1e-4)
        self._close(mha_w_f, mha_w_t, tol=1e-4)
        w_loss_t(mha_out_t).backward()
        w_loss_f(mha_out_f).backward()
        for f_p, t_p in (
            (mq_f, mq_t), (mk_f, mk_t), (mv_f, mv_t),
            (miw_f, miw_t), (mib_f, mib_t), (mow_f, mow_t), (mob_f, mob_t),
        ):
            self._close(f_p.grad, t_p.grad, tol=1e-4)

        # 4. `fire.special.{ndtr, log_ndtr, ndtri, entr, huber_loss, pseudo_huber_loss}`
        sp_real = torch.tensor([-2.5, -0.7, 0.0, 0.8, 2.2], dtype=torch.float32)
        sp_prob = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float32)
        sp_pos = torch.tensor([0.0, 0.1, 0.5, 1.5, 3.0], dtype=torch.float32)
        self._close(fspecial.ndtr(fire.from_torch(sp_real)), tspecial.ndtr(sp_real), tol=1e-5)
        self._close(fspecial.log_ndtr(fire.from_torch(sp_real)), tspecial.log_ndtr(sp_real), tol=1e-4)
        self._close(fspecial.ndtri(fire.from_torch(sp_prob)), tspecial.ndtri(sp_prob), tol=1e-4)
        self._close(fspecial.entr(fire.from_torch(sp_pos)), tspecial.entr(sp_pos), tol=1e-5)

        h_x = torch.tensor([-3.0, -1.0, 0.2, 1.5, 4.0], dtype=torch.float32)
        h_y = torch.tensor([0.0, 0.5, -0.3, 1.0, 1.2], dtype=torch.float32)
        delta_h = 1.5
        for fn_name, ref_2arg, ref_1arg in (
            (
                "huber_loss",
                lambda a, b: TF.huber_loss(a, b, reduction="none", delta=delta_h),
                lambda r: TF.huber_loss(r, torch.zeros_like(r), reduction="none", delta=delta_h),
            ),
            (
                "pseudo_huber_loss",
                lambda a, b: (delta_h ** 2) * (torch.sqrt(1.0 + ((a - b) / delta_h) ** 2) - 1.0),
                lambda r: (delta_h ** 2) * (torch.sqrt(1.0 + (r / delta_h) ** 2) - 1.0),
            ),
        ):
            fn = getattr(fspecial, fn_name)
            # 2-tensor `(input, target, delta=...)` form fwd+bwd
            xt, yt = h_x.clone().requires_grad_(True), h_y.clone().requires_grad_(True)
            xf, yf = fire.from_torch(h_x, requires_grad=True), fire.from_torch(h_y, requires_grad=True)
            out_f, out_t = fn(xf, yf, delta=delta_h), ref_2arg(xt, yt)
            self._close(out_f, out_t, tol=1e-4)
            w_loss_t(out_t).backward()
            w_loss_f(out_f).backward()
            self._close(xf.grad, xt.grad, tol=1e-4)
            self._close(yf.grad, yt.grad, tol=1e-4)
            # Residual `(residual, delta)` form fwd+bwd
            rt = (h_x - h_y).clone().requires_grad_(True)
            rf = fire.from_torch(rt.detach(), requires_grad=True)
            out_rf, out_rt = fn(rf, delta_h), ref_1arg(rt)
            self._close(out_rf, out_rt, tol=1e-4)
            w_loss_t(out_rt).backward()
            w_loss_f(out_rf).backward()
            self._close(rf.grad, rt.grad, tol=1e-4)

        # 5. `fire.testing.assert_allclose`
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ftesting.assert_allclose(fire.tensor([1.0, 2.0]), fire.tensor([1.0 + 1e-6, 2.0 - 1e-6]))
            with self.assertRaises(AssertionError):
                ftesting.assert_allclose(fire.tensor([1.0, 2.0]), fire.tensor([1.0, 3.0]), rtol=1e-4, atol=1e-4)

        # 6. `fire.distributions.{constraints, register_kl, tril_matrix_to_vec, vec_to_tril_matrix}`
        c_probe = torch.tensor([-1.0, 0.0, 0.5, 1.0, 2.5], dtype=torch.float32)
        c_probe_f = fire.from_torch(c_probe)
        self._close(fdistributions.constraints.positive.check(c_probe_f), TDC.positive.check(c_probe), tol=0.0)
        self._close(fdistributions.constraints.unit_interval.check(c_probe_f), TDC.unit_interval.check(c_probe), tol=0.0)
        self._close(fdistributions.constraints.real.check(c_probe_f), TDC.real.check(c_probe), tol=0.0)

        class _CustomDistA:
            def __init__(self, v: float) -> None:
                self.v = v

        class _CustomDistB:
            def __init__(self, v: float) -> None:
                self.v = v

        @fdistributions.register_kl(_CustomDistA, _CustomDistB)
        def _kl_custom(p: _CustomDistA, q: _CustomDistB) -> fire.Tensor:
            return fire.scalar_tensor(abs(p.v - q.v), dtype=fire.float32)

        kl_custom = fdistributions.kl_divergence(_CustomDistA(5.0), _CustomDistB(1.5))
        self._close(kl_custom, torch.tensor(3.5), tol=1e-6)

        tril_m = det_sin([2, 4, 4], 49.0, 1.0).tril()
        for diag in (0, -1):
            mt = tril_m.clone().requires_grad_(True)
            mf = fire.from_torch(tril_m, requires_grad=True)
            vt = TDU.tril_matrix_to_vec(mt, diag=diag)
            vf = fdistributions.tril_matrix_to_vec(mf, diag=diag)
            self._close(vf, vt, tol=1e-6)
            rt = TDU.vec_to_tril_matrix(vt, diag=diag)
            rf = fdistributions.vec_to_tril_matrix(vf, diag=diag)
            self._close(rf, rt, tol=1e-6)
            w_loss_t(rt).backward()
            w_loss_f(rf).backward()
            self._close(mf.grad, mt.grad, tol=1e-5)

        # 7. All 9 drop-in submodule `import` statements (via importlib to avoid local `fire` shadowing)
        import importlib
        for mod_name in (
            "fire.nn.attention",
            "fire.nn.attention.flex_attention",
            "fire.quasirandom",
            "fire.random",
            "fire.nn.parallel",
            "fire.utils.checkpoint",
            "fire.utils.hooks",
            "fire.compiler",
            "fire.library",
        ):
            mod_obj = importlib.import_module(mod_name)
            self.assertIn(mod_name, sys.modules)
            self.assertIs(sys.modules[mod_name], mod_obj)

    # ------------------------------------------------------------------
    # 5. Group 36: Sparse BSR, BSC, SampledAddmm & 2:4 Semi-Structured
    # ------------------------------------------------------------------

    def test_sparse_bsr_bsc_sampled_addmm_and_2_4_semi_structured_parity(self) -> None:
        # 1. BSR (`to_sparse_bsr`, `sparse_bsr_tensor`, `bsr.mm`, `bsr.addmm`) fwd+bwd
        # [4, 6] with (2, 2) square blocks (compatible with PyTorch CPU MKL Sparse `bsr @ rhs`):
        # nonzero blocks at (0,0), (0,1), (0,2), (1,1), (1,2); zero block at (1,0)
        d_raw = det_sin([4, 6], 50.0, 1.2)
        d_raw[2:4, 0:2] = 0.0
        rhs_raw = det_sin([6, 5], 51.0, 0.8)
        bias_raw = det_sin([4, 5], 52.0, 0.4)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bsr_t = d_raw.to_sparse_bsr((2, 2))
            bsr_f = fire.from_torch(d_raw).to_sparse_bsr((2, 2))
            self.assertEqual(bsr_f.shape, (4, 6))
            self._close(bsr_f.crow_indices(), bsr_t.crow_indices(), tol=0.0)
            self._close(bsr_f.col_indices(), bsr_t.col_indices(), tol=0.0)
            self._close(bsr_f.values(), bsr_t.values(), tol=1e-6)
            self._close(bsr_f.to_dense(), bsr_t.to_dense(), tol=1e-6)

            # Construct via `sparse_bsr_tensor` with requires_grad=True on values
            crow_f = fire.from_torch(bsr_t.crow_indices())
            col_f = fire.from_torch(bsr_t.col_indices())
            vals_bsr_t = bsr_t.values().detach().clone()
            vals_bsr_f = fire.from_torch(vals_bsr_t, requires_grad=True)
            bsr2_t = torch.sparse_bsr_tensor(bsr_t.crow_indices(), bsr_t.col_indices(), vals_bsr_t, size=(4, 6))
            bsr2_f = fire.sparse_bsr_tensor(crow_f, col_f, vals_bsr_f, size=(4, 6))
            self._close(bsr2_f.to_dense(), bsr2_t.to_dense(), tol=1e-6)

            # Live PyTorch BSR forward parity + dense PyTorch autograd backward parity
            rhs_t = rhs_raw.clone().requires_grad_(True)
            d_ref_t = d_raw.clone().requires_grad_(True)
            rhs_f = fire.from_torch(rhs_raw, requires_grad=True)
            mm_live_t = bsr2_t @ rhs_raw
            mm_ref_t = d_ref_t @ rhs_t
            mm_f = bsr2_f.mm(rhs_f)
            self._close(mm_f, mm_live_t, tol=1e-4)
            self._close(bsr2_f @ rhs_f, mm_live_t, tol=1e-4)
            w_loss_t(mm_ref_t).backward()
            w_loss_f(mm_f).backward()
            self._close(rhs_f.grad, rhs_t.grad, tol=1e-4)
            # Check block-level gradient parity on BSR values (5 nonzero 2x2 blocks in row-major order)
            exp_bsr_vgrad = torch.stack(
                [
                    d_ref_t.grad[0:2, 0:2],
                    d_ref_t.grad[0:2, 2:4],
                    d_ref_t.grad[0:2, 4:6],
                    d_ref_t.grad[2:4, 2:4],
                    d_ref_t.grad[2:4, 4:6],
                ],
                dim=0,
            )
            self._close(vals_bsr_f.grad, exp_bsr_vgrad, tol=1e-4)

            # `bsr.addmm` fwd+bwd
            vals_add_f = fire.from_torch(vals_bsr_t, requires_grad=True)
            bsr_add_f = fire.sparse_bsr_tensor(crow_f, col_f, vals_add_f, size=(4, 6))
            bias_t = bias_raw.clone().requires_grad_(True)
            d_add_t = d_raw.clone().requires_grad_(True)
            rhs_add_t = rhs_raw.clone().requires_grad_(True)
            bias_f = fire.from_torch(bias_raw, requires_grad=True)
            rhs_add_f = fire.from_torch(rhs_raw, requires_grad=True)
            addmm_ref_t = 0.5 * bias_t + 1.5 * (d_add_t @ rhs_add_t)
            addmm_f = bsr_add_f.addmm(bias_f, rhs_add_f, beta=0.5, alpha=1.5)
            self._close(addmm_f, addmm_ref_t, tol=1e-4)
            w_loss_t(addmm_ref_t).backward()
            w_loss_f(addmm_f).backward()
            self._close(bias_f.grad, bias_t.grad, tol=1e-4)
            self._close(rhs_add_f.grad, rhs_add_t.grad, tol=1e-4)
            exp_add_vgrad = torch.stack(
                [
                    d_add_t.grad[0:2, 0:2],
                    d_add_t.grad[0:2, 2:4],
                    d_add_t.grad[0:2, 4:6],
                    d_add_t.grad[2:4, 2:4],
                    d_add_t.grad[2:4, 4:6],
                ],
                dim=0,
            )
            self._close(vals_add_f.grad, exp_add_vgrad, tol=1e-4)

            # Non-square (2, 3) BSR block support (`to_dense` & `mm`)
            d_rect = det_sin([4, 6], 50.5, 1.1)
            d_rect[2:4, 0:3] = 0.0
            bsr_rect_t = d_rect.to_sparse_bsr((2, 3))
            bsr_rect_f = fire.from_torch(d_rect).to_sparse_bsr((2, 3))
            self._close(bsr_rect_f.to_dense(), bsr_rect_t.to_dense(), tol=1e-6)
            self._close(bsr_rect_f.mm(fire.from_torch(rhs_raw)), d_rect @ rhs_raw, tol=1e-4)

            # 2. BSC (`to_sparse_bsc`, `sparse_bsc_tensor`, `bsc.mm`) fwd+bwd
            bsc_t = d_rect.to_sparse_bsc((2, 3))
            bsc_f = fire.from_torch(d_rect).to_sparse_bsc((2, 3))
            self.assertEqual(bsc_f.shape, (4, 6))
            self._close(bsc_f.ccol_indices(), bsc_t.ccol_indices(), tol=0.0)
            self._close(bsc_f.row_indices(), bsc_t.row_indices(), tol=0.0)
            self._close(bsc_f.values(), bsc_t.values(), tol=1e-6)
            self._close(bsc_f.to_dense(), bsc_t.to_dense(), tol=1e-6)

            vals_bsc_t = bsc_t.values().detach().clone()
            vals_bsc_f = fire.from_torch(vals_bsc_t, requires_grad=True)
            bsc2_f = fire.sparse_bsc_tensor(
                fire.from_torch(bsc_t.ccol_indices()),
                fire.from_torch(bsc_t.row_indices()),
                vals_bsc_f,
                size=(4, 6),
            )
            d_bsc_t = d_rect.clone().requires_grad_(True)
            rhs_bsc_t = rhs_raw.clone().requires_grad_(True)
            rhs_bsc_f = fire.from_torch(rhs_raw, requires_grad=True)
            bsc_ref_t = d_bsc_t @ rhs_bsc_t
            bsc_out_f = bsc2_f.mm(rhs_bsc_f)
            self._close(bsc_out_f, bsc_ref_t, tol=1e-4)
            w_loss_t(bsc_ref_t).backward()
            w_loss_f(bsc_out_f).backward()
            self._close(rhs_bsc_f.grad, rhs_bsc_t.grad, tol=1e-4)
            exp_bsc_vgrad = torch.stack([d_bsc_t.grad[0:2, 0:3], d_bsc_t.grad[0:2, 3:6], d_bsc_t.grad[2:4, 3:6]], dim=0)
            self._close(vals_bsc_f.grad, exp_bsc_vgrad, tol=1e-4)

        # 3. `fire.sparse.sampled_addmm` fwd+bwd vs `torch.sparse.sampled_addmm`
        pat = torch.tensor(
            [
                [1.0, 0.0, -2.0, 0.0, 0.5],
                [0.0, 3.0, 0.0, 1.5, 0.0],
                [0.0, 0.0, 2.0, 0.0, -1.0],
                [0.7, 0.0, 0.0, -0.4, 2.5],
            ],
            dtype=torch.float32,
        )
        csr_t = pat.to_sparse_csr()
        csr_f = fire.from_torch(pat).to_sparse_csr()
        m1_raw = det_sin([4, 3], 53.0, 0.8)
        m2_raw = det_sin([3, 5], 54.0, 0.7)
        m1_t = m1_raw.clone().requires_grad_(True)
        m2_t = m2_raw.clone().requires_grad_(True)
        m1_f = fire.from_torch(m1_raw, requires_grad=True)
        m2_f = fire.from_torch(m2_raw, requires_grad=True)

        sa_t = torch.sparse.sampled_addmm(csr_t, m1_t, m2_t, beta=0.5, alpha=1.5)
        sa_f = fsparse.sampled_addmm(csr_f, m1_f, m2_f, beta=0.5, alpha=1.5)
        self._close(sa_f.values(), sa_t.values(), tol=1e-4)
        self._close(sa_f.to_dense(), sa_t.to_dense(), tol=1e-4)
        w_loss_t(sa_t.values()).backward()
        w_loss_f(sa_f.values()).backward()
        self._close(m1_f.grad, m1_t.grad, tol=1e-4)
        self._close(m2_f.grad, m2_t.grad, tol=1e-4)

        # 4. `to_sparse_semi_structured` (2:4 prune, `to_dense`, `mm`, `linear` fwd+bwd)
        w_dense_raw = det_distinct([4, 8], 55.0, 1.0)
        # Compute exact expected top-2-per-4 pruned matrix & binary survival mask
        w_pruned_t = torch.zeros_like(w_dense_raw)
        keep_mask_t = torch.zeros_like(w_dense_raw)
        for r in range(4):
            for g in range(2):
                grp = w_dense_raw[r, g * 4 : (g + 1) * 4]
                top2 = torch.topk(grp.abs(), k=2).indices
                for idx in top2.tolist():
                    w_pruned_t[r, g * 4 + idx] = grp[idx]
                    keep_mask_t[r, g * 4 + idx] = 1.0

        w_semi_f = fire.from_torch(w_dense_raw, requires_grad=True)
        semi_f = fsparse.to_sparse_semi_structured(w_semi_f, prune=True)
        self.assertEqual(semi_f.shape, (4, 8))
        self.assertEqual(semi_f.compressed_values().shape, (4, 4))
        self.assertEqual(semi_f.metadata().shape, (4, 2))
        self._close(semi_f.to_dense(), w_pruned_t, tol=1e-6)

        # `semi.mm` fwd+bwd
        srhs_raw = det_sin([8, 3], 56.0, 0.9)
        srhs_t = srhs_raw.clone().requires_grad_(True)
        wp_mm_t = w_pruned_t.clone().requires_grad_(True)
        srhs_f = fire.from_torch(srhs_raw, requires_grad=True)
        smm_ref_t = wp_mm_t @ srhs_t
        smm_f = semi_f.mm(srhs_f)
        self._close(smm_f, smm_ref_t, tol=1e-4)
        w_loss_t(smm_ref_t).backward()
        w_loss_f(smm_f).backward()
        self._close(srhs_f.grad, srhs_t.grad, tol=1e-4)
        self._close(w_semi_f.grad, wp_mm_t.grad * keep_mask_t, tol=1e-4)

        # `semi.linear` fwd+bwd
        lin_x_raw = det_sin([3, 8], 57.0, 0.8)
        lin_b_raw = det_sin([4], 58.0, 0.3)
        w_lin_f = fire.from_torch(w_dense_raw, requires_grad=True)
        semi_lin_f = fsparse.to_sparse_semi_structured(w_lin_f, prune=True)
        lx_t = lin_x_raw.clone().requires_grad_(True)
        lw_t = w_pruned_t.clone().requires_grad_(True)
        lb_t = lin_b_raw.clone().requires_grad_(True)
        lx_f = fire.from_torch(lin_x_raw, requires_grad=True)
        lb_f = fire.from_torch(lin_b_raw, requires_grad=True)
        slin_ref_t = TF.linear(lx_t, lw_t, lb_t)
        slin_f = semi_lin_f.linear(lx_f, lb_f)
        self._close(slin_f, slin_ref_t, tol=1e-4)
        w_loss_t(slin_ref_t).backward()
        w_loss_f(slin_f).backward()
        self._close(lx_f.grad, lx_t.grad, tol=1e-4)
        self._close(lb_f.grad, lb_t.grad, tol=1e-4)
        self._close(w_lin_f.grad, lw_t.grad * keep_mask_t, tol=1e-4)

    # ------------------------------------------------------------------
    # 6. Group 36B: Stores, Collectives, Object Collectives, ZB PP, FSDP2 & DTensor
    # ------------------------------------------------------------------

    def test_distributed_stores_collectives_object_zero_bubble_fsdp2_and_dtensor(self) -> None:
        # 1. `InMemoryStore`, `PrefixStore`, `FileStore`, `TCPStore` (ephemeral port 0)
        mem = fdist.InMemoryStore()
        mem.set("k1", b"hello\x00world")
        self.assertEqual(mem.get("k1"), b"hello\x00world")
        self.assertEqual(mem.add("cnt", 7), 7)
        self.assertEqual(mem.add("cnt", -3), 4)
        self.assertTrue(mem.check(["k1", "cnt"]))
        self.assertFalse(mem.check(["k1", "missing"]))
        self.assertEqual(mem.num_keys(), 2)

        def _delayed_put() -> None:
            time.sleep(0.03)
            mem.set("delayed", b"ready")

        t_put = threading.Thread(target=_delayed_put)
        t_put.start()
        mem.wait(["delayed"], timeout=2.0)
        t_put.join(timeout=5.0)
        self.assertEqual(mem.get("delayed"), b"ready")

        pfx = fdist.PrefixStore("ns0", mem)
        pfx.set("sub", b"val")
        self.assertEqual(pfx.get("sub"), b"val")
        self.assertEqual(mem.get("ns0/sub"), b"val")
        self.assertTrue(pfx.delete_key("sub"))
        self.assertFalse(pfx.delete_key("sub"))
        self.assertTrue(mem.delete_key("k1"))
        self.assertFalse(mem.delete_key("k1"))

        with tempfile.TemporaryDirectory() as tmpdir:
            fstore = fdist.FileStore(Path(tmpdir) / "filestore", world_size=2)
            fstore.set("fk", b"persisted")
            self.assertEqual(fstore.get("fk"), b"persisted")
            self.assertEqual(fstore.add("fc", 5), 5)
            self.assertTrue(fstore.check(["fk", "fc"]))
            fstore.wait(["fk", "fc"], timeout=2.0)
            self.assertEqual(fstore.num_keys(), 2)
            self.assertTrue(fstore.delete_key("fk"))
            self.assertEqual(fstore.num_keys(), 1)

        tcp_srv = fdist.TCPStore("127.0.0.1", 0, is_master=True, timeout=5.0)
        self.assertGreater(tcp_srv.port, 0)
        tcp_cli = fdist.TCPStore("127.0.0.1", tcp_srv.port, is_master=False, timeout=5.0)
        tcp_cli.set("tk", b"tcp_ok")
        self.assertEqual(tcp_srv.get("tk"), b"tcp_ok")
        self.assertEqual(tcp_cli.add("tcnt", 3), 3)
        self.assertEqual(tcp_srv.add("tcnt", 9), 12)
        self.assertTrue(tcp_cli.check(["tk", "tcnt"]))
        tcp_srv.wait(["tk", "tcnt"], timeout=2.0)
        self.assertTrue(tcp_srv.delete_key("tk"))
        self.assertEqual(tcp_cli.num_keys(), 1)

        # 2. Multi-thread extended collectives + pickle-free object collectives
        def _run_ext_collectives(rank: int, pg: fdist.ProcessGroup) -> dict:
            fdist.monitored_barrier(group=pg, timeout=5.0)

            # reduce -> dst=1
            red_t = fire.tensor([float(rank + 1), float((rank + 1) * 10)], dtype=fire.float32)
            fdist.reduce(red_t, dst=1, op=fdist.ReduceOp.SUM, group=pg)

            # all_reduce_coalesced
            arc_0 = fire.tensor([float(rank + 1)], dtype=fire.float32)
            arc_1 = fire.tensor([float((rank + 1) * 2)], dtype=fire.float32)
            fdist.all_reduce_coalesced([arc_0, arc_1], op=fdist.ReduceOp.SUM, group=pg)

            # all_gather_coalesced
            agc_in = [
                fire.tensor([float(rank + 10)], dtype=fire.float32),
                fire.tensor([float(rank + 20)], dtype=fire.float32),
            ]
            agc_out = [[fire.zeros((1,), dtype=fire.float32) for _ in range(2)] for _ in range(4)]
            fdist.all_gather_coalesced(agc_out, agc_in, group=pg)

            # reduce_scatter (list input)
            rs_in = [fire.tensor([float(rank + 1 + j * 10)], dtype=fire.float32) for j in range(4)]
            rs_out = fire.zeros((1,), dtype=fire.float32)
            fdist.reduce_scatter(rs_out, rs_in, op=fdist.ReduceOp.SUM, group=pg)

            # split_group (even vs odd; rank 3 excluded to test color=None)
            color = None if rank == 3 else (rank % 2)
            sg = fdist.split_group(color=color, key=rank, group=pg)
            sg_sum = None
            if sg is not None:
                st = fire.tensor([float(rank + 1)], dtype=fire.float32)
                fdist.all_reduce(st, op=fdist.ReduceOp.SUM, group=sg)
                sg_sum = float(st.item())
                sg.destroy()

            # new_subgroups(group_size=2) -> {0,1} and {2,3}
            nsub = fdist.new_subgroups(group_size=2, group=pg)
            nt = fire.tensor([float(rank + 1)], dtype=fire.float32)
            fdist.all_reduce(nt, op=fdist.ReduceOp.SUM, group=nsub)
            nsub_ws, nsub_sum = nsub.world_size, float(nt.item())
            nsub.destroy()

            # Pickle-free object collectives with nested dicts/lists + fire.Tensor
            bcast_list = (
                [
                    {"tag": "cfg", "nested": [1, 2.5, True, None], "t": fire.tensor([[1.0, 2.0], [3.0, 4.0]])},
                    b"raw\x00bytes",
                ]
                if rank == 0
                else [None, None]
            )
            fdist.broadcast_object_list(bcast_list, src=0, group=pg)

            local_obj = {"rank": rank, "vec": fire.tensor([float(rank), float(rank * 3)])}
            ag_objs = [None] * 4
            fdist.all_gather_object(ag_objs, local_obj, group=pg)

            g_objs = [None] * 4 if rank == 1 else None
            fdist.gather_object(local_obj, g_objs, dst=1, group=pg)

            sc_in = [{"dst": r, "t": fire.tensor([float(r + 100)])} for r in range(4)] if rank == 2 else None
            sc_out = [None]
            fdist.scatter_object_list(sc_out, sc_in, src=2, group=pg)

            return {
                "red": red_t.to_torch(),
                "arc": (float(arc_0.item()), float(arc_1.item())),
                "agc": [[t.to_torch() for t in row] for row in agc_out],
                "rs": float(rs_out.item()),
                "sg_sum": sg_sum,
                "nsub": (nsub_ws, nsub_sum),
                "bcast_tag": bcast_list[0]["tag"],
                "bcast_nested": bcast_list[0]["nested"],
                "bcast_t": bcast_list[0]["t"].to_torch(),
                "bcast_bytes": bcast_list[1],
                "ag_ranks": [o["rank"] for o in ag_objs],
                "ag_vecs": [o["vec"].to_torch() for o in ag_objs],
                "g_objs_ranks": [o["rank"] for o in g_objs] if g_objs is not None else None,
                "sc_out_dst": sc_out[0]["dst"],
                "sc_out_t": sc_out[0]["t"].to_torch(),
            }

        ext_res = run_inproc_workers(4, _run_ext_collectives)
        torch.testing.assert_close(ext_res[1]["red"], torch.tensor([10.0, 100.0]))
        for r in range(4):
            self.assertAlmostEqual(ext_res[r]["arc"][0], 10.0, places=5)
            self.assertAlmostEqual(ext_res[r]["arc"][1], 20.0, places=5)
            self.assertAlmostEqual(ext_res[r]["rs"], 10.0 + 40.0 * r, places=5)
            for peer in range(4):
                torch.testing.assert_close(ext_res[r]["agc"][peer][0], torch.tensor([float(peer + 10)]))
                torch.testing.assert_close(ext_res[r]["agc"][peer][1], torch.tensor([float(peer + 20)]))
            self.assertEqual(ext_res[r]["nsub"][0], 2)
            self.assertAlmostEqual(ext_res[r]["nsub"][1], 3.0 if r < 2 else 7.0, places=5)
            self.assertEqual(ext_res[r]["bcast_tag"], "cfg")
            self.assertEqual(ext_res[r]["bcast_nested"], [1, 2.5, True, None])
            torch.testing.assert_close(ext_res[r]["bcast_t"], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
            self.assertEqual(ext_res[r]["bcast_bytes"], b"raw\x00bytes")
            self.assertEqual(ext_res[r]["ag_ranks"], [0, 1, 2, 3])
            for peer in range(4):
                torch.testing.assert_close(ext_res[r]["ag_vecs"][peer], torch.tensor([float(peer), float(peer * 3)]))
            self.assertEqual(ext_res[r]["sc_out_dst"], r)
            torch.testing.assert_close(ext_res[r]["sc_out_t"], torch.tensor([float(r + 100)]))
        self.assertAlmostEqual(ext_res[0]["sg_sum"], 4.0, places=5)
        self.assertAlmostEqual(ext_res[2]["sg_sum"], 4.0, places=5)
        self.assertAlmostEqual(ext_res[1]["sg_sum"], 2.0, places=5)
        self.assertIsNone(ext_res[3]["sg_sum"])
        self.assertEqual(ext_res[1]["g_objs_ranks"], [0, 1, 2, 3])

        # 3. `ScheduleInterleaved1F1B` & `ScheduleInterleavedZeroBubble` plan & step parity
        plan_1f1b = fdist.ScheduleInterleaved1F1B(4).plan(num_ranks=2, stages_per_rank=2, num_microbatches=4)
        self.assertEqual(plan_1f1b["kind"], "Interleaved1F1B")
        self.assertEqual(plan_1f1b["total_stages"], 4)
        self.assertEqual(plan_1f1b["total_forward"], 16)
        self.assertEqual(plan_1f1b["total_backward_weight"], 0)

        plan_zb = fdist.ScheduleInterleavedZeroBubble(4).plan(num_ranks=2, stages_per_rank=2, num_microbatches=4)
        self.assertEqual(plan_zb["kind"], "InterleavedZeroBubble")
        self.assertTrue(plan_zb["all_b_before_w_valid"])
        self.assertTrue(plan_zb["any_deferred_weights"])
        self.assertEqual(plan_zb["total_forward"], 16)
        self.assertEqual(plan_zb["total_backward_input"], 16)
        self.assertEqual(plan_zb["total_backward_weight"], 16)

        # Single-process 4-stage MLP reference in PyTorch
        pp_x = det_sin([8, 4], 60.0, 0.8)
        pp_y = det_sin([8, 4], 61.0, 0.8)
        ws_t = [det_sin([4, 4], 62.0 + i, 0.4) for i in range(4)]
        bs_t = [det_sin([4], 66.0 + i, 0.1) for i in range(4)]
        ref_layers = [tnn.Linear(4, 4) for _ in range(4)]
        with torch.no_grad():
            for lyr, w, b in zip(ref_layers, ws_t, bs_t):
                lyr.weight.copy_(w)
                lyr.bias.copy_(b)
        h_ref = pp_x
        for i, lyr in enumerate(ref_layers):
            h_ref = lyr(h_ref)
            if i < 3:
                h_ref = TF.relu(h_ref)
        ref_loss = TF.mse_loss(h_ref, pp_y)
        ref_loss.backward()

        class _StageMod(fnn.Module):
            def __init__(self, w_init: torch.Tensor, b_init: torch.Tensor, with_relu: bool) -> None:
                super().__init__()
                self.lin = fnn.Linear(4, 4)
                copy_param(self.lin.weight, w_init)
                copy_param(self.lin.bias, b_init)
                self._relu = with_relu

            def forward(self, x: fire.Tensor) -> fire.Tensor:
                y = self.lin(x)
                return FF.relu(y) if self._relu else y

        for sched_cls in (fdist.ScheduleInterleaved1F1B, fdist.ScheduleInterleavedZeroBubble):
            with self.subTest(pp_schedule=sched_cls.__name__):
                def _run_pp(rank: int, pg: fdist.ProcessGroup):
                    s0_idx, s1_idx = rank, rank + 2
                    m0 = _StageMod(ws_t[s0_idx], bs_t[s0_idx], with_relu=(s0_idx < 3))
                    m1 = _StageMod(ws_t[s1_idx], bs_t[s1_idx], with_relu=(s1_idx < 3))
                    sc = sched_cls([m0, m1], n_microbatches=4, loss_fn=lambda p, t: FF.mse_loss(p, t, reduction="mean"), group=pg)
                    out = sc.step(
                        fire.from_torch(pp_x) if rank == 0 else None,
                        target=fire.from_torch(pp_y) if rank == 1 else None,
                    )
                    return (
                        out.loss,
                        {
                            s0_idx: (m0.lin.weight.grad.to_torch(), m0.lin.bias.grad.to_torch()),
                            s1_idx: (m1.lin.weight.grad.to_torch(), m1.lin.bias.grad.to_torch()),
                        },
                    )

                pp_res = run_inproc_workers(2, _run_pp)
                self.assertIsNone(pp_res[0][0])
                self.assertAlmostEqual(pp_res[1][0], float(ref_loss.item()), places=4)
                merged_grads = {**pp_res[0][1], **pp_res[1][1]}
                for idx in range(4):
                    torch.testing.assert_close(merged_grads[idx][0], ref_layers[idx].weight.grad, rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(merged_grads[idx][1], ref_layers[idx].bias.grad, rtol=1e-4, atol=1e-4)

        # 4. `fully_shard` + `CPUOffloadPolicy(pin_memory=True)` & `distribute_tensor`
        from fire.distributed.fsdp import CPUOffloadPolicy, fully_shard

        fw_t = det_sin([4, 4], 70.0, 0.5)
        fb_t = det_sin([4], 71.0, 0.2)
        fx_ranks = [det_sin([2, 4], 72.0 + r, 0.7) for r in range(2)]
        fy_ranks = [det_sin([2, 4], 74.0 + r, 0.7) for r in range(2)]

        # Reference averaged gradient across the 2 ranks
        ref_lin = tnn.Linear(4, 4)
        with torch.no_grad():
            ref_lin.weight.copy_(fw_t)
            ref_lin.bias.copy_(fb_t)
        ref_fsdp_loss = 0.5 * (
            TF.mse_loss(ref_lin(fx_ranks[0]), fy_ranks[0]) + TF.mse_loss(ref_lin(fx_ranks[1]), fy_ranks[1])
        )
        ref_fsdp_loss.backward()

        def _run_fsdp2_and_dt(rank: int, pg: fdist.ProcessGroup):
            lin = fnn.Linear(4, 4)
            if rank == 0:
                copy_param(lin.weight, fw_t)
                copy_param(lin.bias, fb_t)
            else:
                copy_param(lin.weight, torch.full_like(fw_t, -9.0))
                copy_param(lin.bias, torch.full_like(fb_t, -9.0))
            mesh = fdist.DeviceMesh.from_1d(pg, name="dp")
            fsdp_mod = fully_shard(lin, mesh=mesh, offload_policy=CPUOffloadPolicy(pin_memory=True))
            shards = fsdp_mod.local_shards()
            pinned_ok = all(s.is_pinned() for s in shards)
            shard_lens = [s.numel for s in shards]

            fulls = fsdp_mod.unshard()
            unsharded_w = fulls[0].to_torch()
            out_y = FF.mse_loss(lin(fire.from_torch(fx_ranks[rank])), fire.from_torch(fy_ranks[rank]))
            out_y.backward()
            g_shards = fsdp_mod.reduce_scatter_grads()
            fsdp_mod.reshard()

            # `distribute_tensor`: Replicate & Shard(1)
            dt_src = det_sin([2, 4], 76.0, 1.0)
            dt_rep = fdist.distribute_tensor(fire.from_torch(dt_src), mesh, fdist.Replicate())
            dt_shd = fdist.distribute_tensor(fire.from_torch(dt_src), mesh, fdist.Shard(1))
            return (
                pinned_ok,
                shard_lens,
                unsharded_w,
                [g.to_torch() for g in g_shards],
                dt_rep.to_local().to_torch(),
                dt_shd.to_local().to_torch(),
            )

        f2_res = run_inproc_workers(2, _run_fsdp2_and_dt)
        dt_src_ref = det_sin([2, 4], 76.0, 1.0)
        for r in range(2):
            self.assertTrue(f2_res[r][0])
            self.assertEqual(f2_res[r][1], [8, 2])
            torch.testing.assert_close(f2_res[r][2], fw_t, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(f2_res[r][4], dt_src_ref, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(f2_res[r][5], dt_src_ref[:, r * 2 : (r + 1) * 2], rtol=1e-6, atol=1e-6)
        recon_gw = torch.cat([f2_res[0][3][0], f2_res[1][3][0]], dim=0).reshape(4, 4)
        recon_gb = torch.cat([f2_res[0][3][1], f2_res[1][3][1]], dim=0).reshape(4)
        torch.testing.assert_close(recon_gw, ref_lin.weight.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(recon_gb, ref_lin.bias.grad, rtol=1e-4, atol=1e-4)

    # ------------------------------------------------------------------
    # 7. Group 36C: `fire.utils.benchmark` & Safetensors-Only `fire.hub`
    # ------------------------------------------------------------------

    def test_utils_benchmark_and_safetensors_only_hub_security(self) -> None:
        from fire import hub
        from fire.utils.benchmark import Compare, Measurement, Timer

        # 1. `Timer`, `Measurement`, `Compare`
        a = fire.from_torch(det_sin([16, 16], 80.0, 0.5))
        b = fire.from_torch(det_sin([16, 16], 81.0, 0.5))
        t_mm = Timer(
            stmt="a @ b",
            globals={"a": a, "b": b},
            label="tensor_ops",
            sub_label="16x16",
            description="matmul",
            num_threads=1,
        )
        t_add = Timer(
            stmt="a + b",
            globals={"a": a, "b": b},
            label="tensor_ops",
            sub_label="16x16",
            description="add",
            num_threads=1,
        )
        m1 = t_mm.timeit(10)
        m2 = t_add.blocked_autorange(min_run_time=0.005)
        self.assertIsInstance(m1, Measurement)
        self.assertIsInstance(m2, Measurement)
        self.assertEqual(m1.number_per_run, 10)
        self.assertGreater(m1.mean, 0.0)
        self.assertGreater(m1.median, 0.0)
        self.assertGreater(m2.mean, 0.0)
        self.assertGreaterEqual(len(m2.times), 1)

        table = str(Compare([m1, m2]))
        self.assertIn("tensor_ops", table)
        self.assertIn("matmul", table)
        self.assertIn("add", table)
        self.assertIn("16x16", table)

        # 2. `fire.hub`: `get_dir`/`set_dir`, valid `.safetensors` load, strict pickle rejection
        orig_dir = hub.get_dir()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                cache_dir = tmp / "hub_cache"
                hub.set_dir(cache_dir)
                self.assertEqual(Path(hub.get_dir()).resolve(), cache_dir.resolve())

                # Valid local `.safetensors` checkpoint succeeds
                w_ref = det_sin([4, 3], 82.0, 1.0)
                b_ref = det_sin([4], 83.0, 0.5)
                st_path = tmp / "weights.safetensors"
                fsafetensors.save_file({"weight": fire.from_torch(w_ref), "bias": fire.from_torch(b_ref)}, st_path)
                loaded = hub.load_state_dict_from_url(st_path.as_uri(), model_dir=cache_dir)
                self.assertEqual(set(loaded.keys()), {"weight", "bias"})
                self._close(loaded["weight"], w_ref, tol=0.0)
                self._close(loaded["bias"], b_ref, tol=0.0)

                # Strict rejection of `.pt`, `.pth`, `.bin`, `.pkl` (local file:// and https://)
                for bad_ext in (".pt", ".pth", ".bin", ".pkl"):
                    bad_file = tmp / f"evil{bad_ext}"
                    bad_file.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00.")
                    with self.subTest(rejected_ext=bad_ext):
                        with self.assertRaises(FireError):
                            hub.load_state_dict_from_url(bad_file.as_uri(), model_dir=cache_dir)
                        with self.assertRaises(FireError):
                            hub.load_state_dict_from_url(f"https://example.com/model{bad_ext}", model_dir=cache_dir)

                # Disguised pickle/zip bytes renamed to `.safetensors` must also raise `FireError`
                fake_st = tmp / "disguised.safetensors"
                fake_st.write_bytes(b"PK\x03\x04" + b"\x00" * 32)
                with self.assertRaises(FireError):
                    hub.load_state_dict_from_url(fake_st.as_uri(), model_dir=cache_dir)
        finally:
            hub.set_dir(orig_dir)

    # ------------------------------------------------------------------
    # 8. Group 37: All 24 Wave 14 Compiler IR Ops (76 Total), AOT Backward & ONNX Export
    # ------------------------------------------------------------------

    def test_compile_76_irops_aot_backward_and_onnx_export(self) -> None:
        def _verify_graph_fwd_and_aot_bwd(
            name: str,
            inputs_t: list[torch.Tensor],
            build_graph,
            run_torch,
            *,
            grad_indices: list[int] | None = None,
            fire_input_overrides: dict[int, fire.Tensor] | None = None,
            graph_dtypes: dict[int, str] | None = None,
            tol: float = 1e-4,
        ) -> None:
            g_idxs = list(range(len(inputs_t))) if grad_indices is None else list(grad_indices)
            overrides = fire_input_overrides or {}
            gdtypes = graph_dtypes or {}
            with self.subTest(wave14_graph_op=name):
                # Eager PyTorch forward + backward reference
                t_inps = [
                    t.detach().clone().requires_grad_(i in g_idxs) for i, t in enumerate(inputs_t)
                ]
                out_t = run_torch(*t_inps)
                tgt_t = det_sin(out_t.shape, 90.0, 0.5, dtype=out_t.dtype)
                loss_t = TF.mse_loss(out_t, tgt_t)
                loss_t.backward()

                f_inps = [
                    overrides[i] if i in overrides else fire.from_torch(t.detach())
                    for i, t in enumerate(inputs_t)
                ]
                in_dts = [
                    gdtypes.get(i, _torch_dtype_to_fire_str(t.dtype)) for i, t in enumerate(inputs_t)
                ]

                # Fire Graph forward (`Graph.compile`)
                g_fwd = fcompile.GraphBuilder()
                ids_fwd = [g_fwd.input(list(t.shape), dt) for t, dt in zip(inputs_t, in_dts)]
                out_id_fwd = build_graph(g_fwd, ids_fwd)
                cg = g_fwd.compile(out_id_fwd, device="cpu")
                self._close(cg(*f_inps), out_t, tol=tol)

                # Fire Graph joint AOT forward + backward (`Graph.compile_training`)
                g_bwd = fcompile.GraphBuilder()
                ids_bwd = [g_bwd.input(list(t.shape), dt) for t, dt in zip(inputs_t, in_dts)]
                vtgt = g_bwd.input(list(tgt_t.shape), _torch_dtype_to_fire_str(tgt_t.dtype))
                out_id_bwd = build_graph(g_bwd, ids_bwd)
                vloss = g_bwd.mse_loss(out_id_bwd, vtgt)
                jt = g_bwd.compile_training(vloss, [ids_bwd[i] for i in g_idxs], device="cpu")
                loss_f, grads_f = jt.run_step(*f_inps, fire.from_torch(tgt_t))
                self._close(loss_f, loss_t, tol=tol)
                self.assertEqual(len(grads_f), len(g_idxs))
                for gf, gi in zip(grads_f, g_idxs):
                    self.assertIsNotNone(gf)
                    self._close(gf, t_inps[gi].grad, tol=tol)

        # 1. `grouped_mm` (batched 3D; PyTorch CPU lacks float32 `_grouped_mm`, exact ref is `torch.bmm`)
        _verify_graph_fwd_and_aot_bwd(
            "grouped_mm",
            [det_sin([3, 4, 4], 101.0, 0.7), det_sin([3, 4, 5], 102.0, 0.6)],
            lambda g, ids: g.grouped_mm(ids[0], ids[1]),
            lambda a, b: torch.bmm(a, b),
        )

        # 2. `scaled_grouped_mm` (batched 3D + per-group scales + bias)
        _verify_graph_fwd_and_aot_bwd(
            "scaled_grouped_mm",
            [
                det_sin([2, 3, 4], 103.0, 0.6),
                det_sin([2, 4, 5], 104.0, 0.5),
                torch.tensor([0.8, 1.2], dtype=torch.float32),
                torch.tensor([1.1, 0.7], dtype=torch.float32),
                det_sin([2, 5], 105.0, 0.2),
            ],
            lambda g, ids: g.scaled_grouped_mm(ids[0], ids[1], ids[2], ids[3], None, ids[4]),
            lambda a, b, sa, sb, bi: torch.bmm(a * sa[:, None, None], b * sb[:, None, None]) + bi[:, None, :],
        )

        # 3. `rope`
        _verify_graph_fwd_and_aot_bwd(
            "rope",
            [
                det_sin([2, 3, 4, 8], 106.0, 0.8),
                torch.cos(det_sin([1, 1, 4, 4], 107.0, 1.0)),
                torch.sin(det_sin([1, 1, 4, 4], 107.0, 1.0)),
            ],
            lambda g, ids: g.rope(ids[0], ids[1], ids[2]),
            lambda x, c, s: _ref_rope_torch(x, c, s),
        )

        # 4. `linear_cross_entropy` (scalar loss directly -> fwd + joint AOT backward)
        lce_h_t = det_sin([6, 4], 108.0, 0.8).requires_grad_(True)
        lce_w_t = det_sin([5, 4], 109.0, 0.6).requires_grad_(True)
        lce_b_t = det_sin([5], 110.0, 0.2).requires_grad_(True)
        lce_y_t = torch.tensor([0, 2, -100, 4, 1, 3], dtype=torch.int64)
        lce_ref = TF.cross_entropy(TF.linear(lce_h_t, lce_w_t, lce_b_t), lce_y_t, ignore_index=-100, label_smoothing=0.1)
        lce_ref.backward()

        g_lce_f = fcompile.GraphBuilder()
        vh, vw, vb, vy = g_lce_f.input([6, 4]), g_lce_f.input([5, 4]), g_lce_f.input([5]), g_lce_f.input([6], "i64")
        vl_f = g_lce_f.linear_cross_entropy(vh, vw, vy, bias=vb, ignore_index=-100, label_smoothing=0.1)
        cg_lce = g_lce_f.compile(vl_f, device="cpu")
        lce_inps = (
            fire.from_torch(lce_h_t.detach()),
            fire.from_torch(lce_w_t.detach()),
            fire.from_torch(lce_b_t.detach()),
            fire.from_torch(lce_y_t),
        )
        self._close(cg_lce(*lce_inps), lce_ref, tol=1e-4)

        g_lce_b = fcompile.GraphBuilder()
        vh, vw, vb, vy = g_lce_b.input([6, 4]), g_lce_b.input([5, 4]), g_lce_b.input([5]), g_lce_b.input([6], "i64")
        vl_b = g_lce_b.linear_cross_entropy(vh, vw, vy, bias=vb, ignore_index=-100, label_smoothing=0.1)
        jt_lce = g_lce_b.compile_training(vl_b, [vh, vw, vb], device="cpu")
        lce_loss_f, lce_grads_f = jt_lce.run_step(*lce_inps)
        self._close(lce_loss_f, lce_ref, tol=1e-4)
        self._close(lce_grads_f[0], lce_h_t.grad, tol=1e-4)
        self._close(lce_grads_f[1], lce_w_t.grad, tol=1e-4)
        self._close(lce_grads_f[2], lce_b_t.grad, tol=1e-4)

        # 5. `flex_attention` (softcap_causal + GQA)
        fa_q = det_sin([2, 4, 6, 8], 111.0, 0.5)
        fa_k = det_sin([2, 2, 6, 8], 112.0, 0.5)
        fa_v = det_sin([2, 2, 6, 8], 113.0, 0.5)
        fa_mask = (torch.arange(6).view(1, 1, 1, 6) <= torch.arange(6).view(1, 1, 6, 1)).expand(2, 4, 6, 6)
        _verify_graph_fwd_and_aot_bwd(
            "flex_attention",
            [fa_q, fa_k, fa_v],
            lambda g, ids: g.flex_attention(ids[0], ids[1], ids[2], score_mod="softcap_causal", param=5.0, enable_gqa=True),
            lambda q, k, v: _ref_flex_attention_torch(
                q, k, v, score_mod_fn=lambda s: 5.0 * torch.tanh(s / 5.0), mask_bool=fa_mask, enable_gqa=True
            )[0],
        )

        # 6-8. `conv_transpose1d`, `conv_transpose2d`, `conv_transpose3d`
        _verify_graph_fwd_and_aot_bwd(
            "conv_transpose1d",
            [det_sin([2, 3, 5], 114.0, 0.7), det_sin([3, 4, 3], 115.0, 0.5), det_sin([4], 116.0, 0.2)],
            lambda g, ids: g.conv_transpose1d(ids[0], ids[1], ids[2], stride=2, padding=1, output_padding=1),
            lambda x, w, b: TF.conv_transpose1d(x, w, b, stride=2, padding=1, output_padding=1),
        )
        _verify_graph_fwd_and_aot_bwd(
            "conv_transpose2d",
            [det_sin([2, 3, 4, 4], 117.0, 0.7), det_sin([3, 2, 3, 3], 118.0, 0.5), det_sin([2], 119.0, 0.2)],
            lambda g, ids: g.conv_transpose2d(ids[0], ids[1], ids[2], stride=(2, 2), padding=(1, 1), output_padding=(1, 1)),
            lambda x, w, b: TF.conv_transpose2d(x, w, b, stride=(2, 2), padding=(1, 1), output_padding=(1, 1)),
        )
        _verify_graph_fwd_and_aot_bwd(
            "conv_transpose3d",
            [det_sin([1, 2, 3, 3, 3], 120.0, 0.6), det_sin([2, 2, 2, 2, 2], 121.0, 0.5), det_sin([2], 122.0, 0.2)],
            lambda g, ids: g.conv_transpose3d(ids[0], ids[1], ids[2], stride=2, padding=0, output_padding=0),
            lambda x, w, b: TF.conv_transpose3d(x, w, b, stride=2, padding=0, output_padding=0),
        )

        # 9-11. `instance_norm`, `adaptive_max_pool2d`, `affine_grid`
        _verify_graph_fwd_and_aot_bwd(
            "instance_norm",
            [det_sin([2, 3, 4, 4], 123.0, 1.0), det_sin([3], 124.0, 0.3) + 1.0, det_sin([3], 125.0, 0.2)],
            lambda g, ids: g.instance_norm(ids[0], ids[1], ids[2], eps=1e-5),
            lambda x, w, b: TF.instance_norm(x, weight=w, bias=b, eps=1e-5),
        )
        _verify_graph_fwd_and_aot_bwd(
            "adaptive_max_pool2d",
            [det_distinct([2, 2, 5, 6], 126.0, 1.0)],
            lambda g, ids: g.adaptive_max_pool2d(ids[0], (2, 3)),
            lambda x: TF.adaptive_max_pool2d(x, (2, 3)),
        )
        _verify_graph_fwd_and_aot_bwd(
            "affine_grid",
            [det_sin([2, 2, 3], 127.0, 0.4)],
            lambda g, ids: g.affine_grid(ids[0], [2, 3, 4, 5], align_corners=False),
            lambda th: TF.affine_grid(th, [2, 3, 4, 5], align_corners=False),
        )

        # 12-24. `cdist`, `kron`, `unfold`, `cumsum`, `topk`, `scatter_add`, `triu`, `tril`,
        #        `masked_fill`, `roll`, `flip`, `repeat_interleave`, `addcdiv`
        _verify_graph_fwd_and_aot_bwd(
            "cdist",
            [det_sin([2, 3, 4], 128.0, 0.9), det_sin([2, 5, 4], 129.0, 0.9) + 1.5],
            lambda g, ids: g.cdist(ids[0], ids[1], p=2.0),
            lambda a, b: torch.cdist(a, b, p=2.0),
        )
        _verify_graph_fwd_and_aot_bwd(
            "kron",
            [det_sin([2, 3], 130.0, 0.8), det_sin([2, 2], 131.0, 0.7)],
            lambda g, ids: g.kron(ids[0], ids[1]),
            lambda a, b: torch.kron(a, b),
        )
        _verify_graph_fwd_and_aot_bwd(
            "unfold",
            [det_sin([2, 6, 3], 132.0, 0.9)],
            lambda g, ids: g.unfold(ids[0], 1, 3, 2),
            lambda x: x.unfold(1, 3, 2),
        )
        _verify_graph_fwd_and_aot_bwd(
            "cumsum",
            [det_sin([2, 5, 3], 133.0, 0.9)],
            lambda g, ids: g.cumsum(ids[0], 1),
            lambda x: torch.cumsum(x, dim=1),
        )
        _verify_graph_fwd_and_aot_bwd(
            "topk",
            [det_distinct([2, 6], 134.0, 1.0)],
            lambda g, ids: g.topk(ids[0], 3, dim=1, largest=True),
            lambda x: torch.topk(x, 3, dim=1, largest=True).values,
        )
        sa_idx_t = torch.tensor([[0, 2, 1, 0], [3, 1, 2, 3]], dtype=torch.int64)
        _verify_graph_fwd_and_aot_bwd(
            "scatter_add",
            [det_sin([2, 4], 135.0, 0.8), sa_idx_t, det_sin([2, 4], 136.0, 0.7)],
            lambda g, ids: g.scatter_add(ids[0], 1, ids[1], ids[2]),
            lambda x, idx, src: x.scatter_add(1, idx, src),
            grad_indices=[0, 2],
            fire_input_overrides={1: fire.from_torch(sa_idx_t.to(torch.int32))},
            graph_dtypes={1: "i32"},
        )
        _verify_graph_fwd_and_aot_bwd(
            "triu",
            [det_sin([2, 4, 4], 137.0, 1.0)],
            lambda g, ids: g.triu(ids[0], diagonal=1),
            lambda x: torch.triu(x, diagonal=1),
        )
        _verify_graph_fwd_and_aot_bwd(
            "tril",
            [det_sin([2, 4, 4], 138.0, 1.0)],
            lambda g, ids: g.tril(ids[0], diagonal=-1),
            lambda x: torch.tril(x, diagonal=-1),
        )
        mf_mask_t = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)
        _verify_graph_fwd_and_aot_bwd(
            "masked_fill",
            [det_sin([2, 3], 139.0, 1.0), mf_mask_t],
            lambda g, ids: g.masked_fill(ids[0], ids[1], -3.5),
            lambda x, m: x.masked_fill(m, -3.5),
            grad_indices=[0],
        )
        _verify_graph_fwd_and_aot_bwd(
            "roll",
            [det_sin([2, 3, 4], 140.0, 1.0)],
            lambda g, ids: g.roll(ids[0], shifts=(1, -1), dims=(1, 2)),
            lambda x: torch.roll(x, shifts=(1, -1), dims=(1, 2)),
        )
        _verify_graph_fwd_and_aot_bwd(
            "flip",
            [det_sin([2, 3, 4], 141.0, 1.0)],
            lambda g, ids: g.flip(ids[0], dims=(0, 2)),
            lambda x: torch.flip(x, dims=(0, 2)),
        )
        _verify_graph_fwd_and_aot_bwd(
            "repeat_interleave",
            [det_sin([2, 3, 4], 142.0, 1.0)],
            lambda g, ids: g.repeat_interleave(ids[0], 2, dim=1),
            lambda x: torch.repeat_interleave(x, 2, dim=1),
        )
        _verify_graph_fwd_and_aot_bwd(
            "addcdiv",
            [
                det_sin([2, 4], 143.0, 0.8),
                det_sin([2, 4], 144.0, 0.7),
                det_sin([2, 4], 145.0, 0.3) + 1.5,
            ],
            lambda g, ids: g.addcdiv(ids[0], ids[1], ids[2], value=0.75),
            lambda x, t1, t2: torch.addcdiv(x, t1, t2, value=0.75),
        )

        # 25. ONNX export & `inspect_onnx` verification over Wave 14 IR ops
        g_onnx = fcompile.GraphBuilder()
        ox = g_onnx.input([2, 4, 4], "f32")
        o1 = g_onnx.cumsum(ox, 1)
        o2 = g_onnx.triu(o1, 0)
        o3 = g_onnx.roll(o2, shifts=1, dims=2)
        o4 = g_onnx.flip(o3, dims=[1])
        o5 = g_onnx.topk(o4, 2, dim=2, largest=True)
        prog = fire.export.export_program(
            g_onnx,
            o5,
            user_input_specs=[fire.export.TensorSpec("x", [2, 4, 4], "f32")],
        )
        onnx_bytes = fire.onnx.export_onnx(prog, opset=18)
        self.assertGreater(len(onnx_bytes), 0)
        summary = fire.onnx.inspect_onnx(onnx_bytes)
        self.assertEqual(summary["ir_version"], 9)
        self.assertEqual(summary["opset_version"], 18)
        for expected_op in ("CumSum", "Trilu", "Roll", "Flip", "TopK"):
            self.assertIn(expected_op, summary["op_types"])

    # ------------------------------------------------------------------
    # 9. Group 38: 80-Kernel CUDA/ROCm Catalog, Introspection, RNG, NVTX/ROCTX, NCCL/RCCL
    # ------------------------------------------------------------------

    def test_cuda_rocm_80_catalog_introspection_rng_nvtx_roctx_nccl_rccl(self) -> None:
        # 1. Exact 80-kernel symmetric CUDA & ROCm catalogs
        self.assertEqual(fcuda.kernel_catalog_count(), 80)
        self.assertEqual(frocm.kernel_catalog_count(), 80)
        cuda_names = fire.cuda_kernel_names()
        rocm_names = fire.rocm_kernel_names()
        self.assertEqual(len(cuda_names), 80)
        self.assertEqual(len(rocm_names), 80)
        self.assertEqual(len(set(cuda_names)), 80)
        self.assertEqual(len(set(rocm_names)), 80)

        # 2. Symmetric telemetry, per-GPU RNG state roundtrip, NVTX/ROCTX & NCCL/RCCL probes
        for mod, name, tx_attr, comm_attr in (
            (fcuda, "cuda", "nvtx", "nccl"),
            (frocm, "rocm", "roctx", "rccl"),
        ):
            with self.subTest(gpu_backend=name):
                stats = mod.memory_stats(0)
                self.assertIsInstance(stats, dict)
                self.assertIn("allocated_bytes_current", stats)
                self.assertIn("allocated_bytes.all.current", stats)
                self.assertGreaterEqual(stats["allocated_bytes_current"], 0)
                self.assertGreaterEqual(stats["reserved_bytes_current"], 0)

                summary = mod.memory_summary(0)
                self.assertIsInstance(summary, str)
                self.assertGreater(len(summary.strip()), 0)
                mod.reset_peak_memory_stats(0)

                # Per-device RNG seed & 16-byte state roundtrip
                mod.manual_seed(mod.initial_seed(0))
                saved_all = mod.get_rng_state_all()
                self.assertIsInstance(saved_all, list)
                self.assertGreaterEqual(len(saved_all), 1)
                try:
                    mod.manual_seed(123456)
                    self.assertEqual(mod.initial_seed(0), 123456)
                    st0 = mod.get_rng_state(0)
                    self.assertEqual(len(st0), 16)

                    mod.manual_seed_all(987654)
                    self.assertEqual(mod.initial_seed(0), 987654)
                    st1 = mod.get_rng_state(0)
                    self.assertNotEqual(st0, st1)

                    mod.set_rng_state(st0, 0)
                    self.assertEqual(mod.get_rng_state(0), st0)
                finally:
                    mod.set_rng_state_all(saved_all)
                self.assertEqual(mod.get_rng_state_all(), saved_all)

                # Device properties & mem_get_info graceful probe
                if mod.is_available():
                    props = mod.get_device_properties(0)
                    self.assertTrue(bool(props.name))
                    self.assertGreater(props.total_memory, 0)
                    free_b, total_b = mod.mem_get_info(0)
                    self.assertGreaterEqual(free_b, 0)
                    self.assertGreaterEqual(total_b, free_b)
                else:
                    with self.assertRaises(FireError):
                        mod.get_device_properties(0)
                    with self.assertRaises(FireError):
                        mod.mem_get_info(0)

                # NVTX / ROCTX markers & nested ranges
                tx_mod = getattr(mod, tx_attr)
                d0 = tx_mod.range_push("wave14_outer")
                d1 = tx_mod.range_push("wave14_inner")
                self.assertGreaterEqual(d0, 0)
                self.assertEqual(d1, d0 + 1)
                tx_mod.mark("wave14_mark")
                if not tx_mod.is_available():
                    self.assertEqual(tx_mod.range_pop(), d1)
                    self.assertEqual(tx_mod.range_pop(), d0)
                else:
                    tx_mod.range_pop()
                    tx_mod.range_pop()
                with tx_mod.range("wave14_ctx"):
                    tx_mod.mark("inside_ctx")

                # NCCL / RCCL graceful capability probes
                comm_mod = getattr(mod, comm_attr)
                avail = comm_mod.is_available()
                self.assertIsInstance(avail, bool)
                ver = comm_mod.version()
                self.assertTrue(ver is None or isinstance(ver, int))
                caps = comm_mod.capabilities()
                self.assertIsInstance(caps, dict)
                self.assertEqual(bool(caps["available"]), avail)

    # ------------------------------------------------------------------
    # 10. Structural Hygiene Gates: < 450 Line Budget & 1-to-1 Wave 14 FFI Symbol Parity
    # ------------------------------------------------------------------

    def test_python_file_line_budget_and_wave14_ffi_symbol_parity(self) -> None:
        fire_pkg_dir = PYTHON_ROOT / "fire"

        # 1. Every `python/fire/*.py` module strictly `< 450` lines
        py_files = sorted(fire_pkg_dir.rglob("*.py"))
        self.assertGreater(len(py_files), 0)
        oversized: list[tuple[str, int]] = []
        for path in py_files:
            line_count = len(path.read_text(encoding="utf-8").splitlines())
            if line_count >= 450:
                oversized.append((str(path.relative_to(fire_pkg_dir)), line_count))
        self.assertEqual(
            oversized,
            [],
            f"python/fire/*.py files exceeding strict <450-line budget: {oversized}",
        )

        # 2. Exact 1-to-1 Wave 14 `fire_w14_*` symbol parity (Rust FFI <-> Python ctypes)
        ffi_src_dir = REPO_ROOT / "crates" / "fire-ffi" / "src"
        w14_rust_re = re.compile(r'\bpub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(fire_w14_[a-zA-Z0-9_]+)\b')
        w14_py_re = re.compile(r"^fire_w14_[a-z0-9_]+$")

        def _extract_py_syms(path: Path, pattern: re.Pattern[str]) -> set[str]:
            syms: set[str] = set()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if pattern.match(node.value) and node.value != "fire_ffi":
                        syms.add(node.value)
                elif isinstance(node, ast.Attribute) and pattern.match(node.attr):
                    syms.add(node.attr)
            return syms

        def _collect_w14_rust_syms(stem: str) -> set[str]:
            syms: set[str] = set()
            paths = [ffi_src_dir / f"{stem}.rs"]
            sub_dir = ffi_src_dir / stem
            if sub_dir.is_dir():
                paths.extend(sorted(sub_dir.rglob("*.rs")))
            for rs_path in paths:
                syms.update(w14_rust_re.findall(rs_path.read_text(encoding="utf-8")))
            return syms

        rust_attn_syms = _collect_w14_rust_syms("wave14_tensor_attn_api")
        py_attn_syms = _extract_py_syms(fire_pkg_dir / "_ffi_wave14_attn.py", w14_py_re)
        self.assertEqual(len(rust_attn_syms), 54)
        self.assertEqual(
            rust_attn_syms,
            py_attn_syms,
            f"Wave 14 attn FFI mismatch: rust-only={sorted(rust_attn_syms - py_attn_syms)}, "
            f"py-only={sorted(py_attn_syms - rust_attn_syms)}",
        )

        rust_sys_syms = _collect_w14_rust_syms("wave14_sys_compile_api")
        py_sys_syms = _extract_py_syms(fire_pkg_dir / "_ffi_wave14_sys.py", w14_py_re)
        self.assertEqual(len(rust_sys_syms), 91)
        self.assertEqual(
            rust_sys_syms,
            py_sys_syms,
            f"Wave 14 sys FFI mismatch: rust-only={sorted(rust_sys_syms - py_sys_syms)}, "
            f"py-only={sorted(py_sys_syms - rust_sys_syms)}",
        )

        self.assertEqual(len(rust_attn_syms | rust_sys_syms), 145)

        # 3. Full bidirectional FFI parity across all `crates/fire-ffi/src/*.rs` and `python/fire/_ffi*.py`
        all_py_re = re.compile(r"^fire_[a-z][a-z0-9_]*$")
        all_py_syms: set[str] = set()
        for ffi_file in sorted(fire_pkg_dir.glob("_ffi*.py")):
            all_py_syms.update(_extract_py_syms(ffi_file, all_py_re))

        direct_export_re = re.compile(
            r'#\[no_mangle\](?:\s*(?:#\[[^\]]*\]|///[^\n]*|//[^\n]*))*\s*pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(fire_[a-zA-Z0-9_]+)\b'
        )
        macro_block_re = re.compile(r"define_optimizer_lifecycle_ffi!\s*\{([^}]*)\}", re.DOTALL)
        macro_field_re = re.compile(r"\b(?:step|zero_grad|set_lr|free)\s*:\s*(fire_[a-zA-Z0-9_]+)\b")

        all_rust_syms: set[str] = set()
        for rs_file in sorted(ffi_src_dir.rglob("*.rs")):
            src = rs_file.read_text(encoding="utf-8")
            all_rust_syms.update(direct_export_re.findall(src))
            for block in macro_block_re.findall(src):
                all_rust_syms.update(macro_field_re.findall(block))

        self.assertGreaterEqual(len(all_rust_syms), 1085)
        self.assertEqual(
            sorted(all_py_syms - all_rust_syms),
            [],
            f"FFI symbols bound in python/fire/_ffi*.py missing from Rust: {sorted(all_py_syms - all_rust_syms)}",
        )
        self.assertEqual(
            sorted(all_rust_syms - all_py_syms),
            [],
            f"FFI symbols exported in Rust missing from python/fire/_ffi*.py: {sorted(all_rust_syms - all_py_syms)}",
        )

    def test_wave14_audit_remediation_regressions(self) -> None:
        import copy
        import gc
        import json
        from fire import compiler as fcompiler, hub

        # 1. `replicate` / `DataParallel` / `Tensor.__deepcopy__` FFI handle safety (no double-free)
        self.assertIs(fnn.DataParallel, fnn.parallel.DataParallel)
        lin = fnn.Linear(4, 3)
        w_orig = lin.weight.to_torch().clone()
        b_orig = lin.bias.to_torch().clone()
        t_orig = fire.from_torch(det_sin([2, 4], 201.0, 0.8), requires_grad=True)
        t_dup = copy.deepcopy(t_orig)
        self.assertNotEqual(t_dup.handle, t_orig.handle)
        del t_dup
        gc.collect()
        self._close(t_orig, det_sin([2, 4], 201.0, 0.8), tol=0.0)

        reps = fnn.parallel.replicate(lin, ["cpu", "cpu"], detach=False)
        self.assertIs(reps[0], lin)
        self.assertIsNot(reps[1], lin)
        self.assertNotEqual(reps[1].weight.handle, lin.weight.handle)
        reps_det = fnn.parallel.replicate(lin, ["cpu", "cpu"], detach=True)
        self.assertNotEqual(reps_det[0].weight.handle, lin.weight.handle)
        self.assertFalse(reps_det[0].weight.requires_grad)
        self.assertTrue(lin.weight.requires_grad)
        del reps, reps_det
        gc.collect()
        self._close(lin.weight, w_orig, tol=0.0)
        self._close(lin.bias, b_orig, tol=0.0)

        x_dp_t = det_sin([4, 4], 202.0, 0.7)
        dp = fnn.DataParallel(lin, device_ids=["cpu", "cpu"])
        y_dp = dp(fire.from_torch(x_dp_t))
        w_loss_f(y_dp).backward()
        gc.collect()
        self.assertIsNotNone(lin.weight.grad)
        wt_ref = w_orig.clone().requires_grad_(True)
        bt_ref = b_orig.clone().requires_grad_(True)
        y_ref = TF.linear(x_dp_t, wt_ref, bt_ref)
        w_loss_t(y_ref).backward()
        self._close(y_dp, y_ref, tol=1e-5)
        self._close(lin.weight.grad, wt_ref.grad, tol=1e-4)
        self._close(lin.weight, w_orig, tol=0.0)

        # 2. `hub.load_state_dict_from_url` never caches rejected pickle/ZIP files & `hub.load` checks
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cache_dir = tmp / "hub_cache"
            fake_st = tmp / "bad_payload.safetensors"
            fake_st.write_bytes(b"PK\x03\x04" + b"\x00" * 32)
            with self.assertRaises(FireError):
                hub.load_state_dict_from_url(fake_st.as_uri(), model_dir=cache_dir)
            self.assertFalse((cache_dir / "bad_payload.safetensors").exists())

            repo_dir = tmp / "local_repo"
            repo_dir.mkdir()
            valid_st = repo_dir / "ok.safetensors"
            fsafetensors.save_file({"w": fire.from_torch(w_orig)}, valid_st)
            (repo_dir / "fire_hub_manifest.json").write_text(
                json.dumps({"models": {"missing": {"weights": "nope.safetensors"}, "ok": {"weights": "ok.safetensors"}}}),
                encoding="utf-8",
            )
            with self.assertRaises(FireError):
                hub.load(repo_dir, "missing", source="local")
            scaled = hub.load(repo_dir, "ok", source="local", map_location=lambda t, _loc: t * 2.0)
            self._close(scaled["w"], w_orig * 2.0, tol=1e-6)

        # 3. `y_cl.to(dtype="f64")` / `y_cl.to(copy=True)` preserve `channels_last` & NCHW `(2,1,4,4)` stays NCHW
        x4_t = det_sin([2, 3, 4, 5], 203.0, 0.9)
        y_cl = fire.from_torch(x4_t).to(memory_format=fire.channels_last)
        y_cl_f64 = y_cl.to(dtype="f64")
        self.assertEqual(y_cl_f64.dtype, fire.float64)
        self.assertEqual(y_cl_f64.strides, y_cl.strides)
        self.assertTrue(bool(y_cl_f64.is_contiguous(memory_format=fire.channels_last)))
        y_cl_cp = y_cl.to(copy=True)
        self.assertNotEqual(y_cl_cp.storage_id, y_cl.storage_id)
        self.assertEqual(y_cl_cp.strides, y_cl.strides)
        self.assertTrue(bool(y_cl_cp.is_contiguous(memory_format=fire.channels_last)))

        x_c1_nchw = fire.from_torch(det_sin([2, 1, 4, 4], 204.0, 0.9))
        self.assertEqual(x_c1_nchw.strides, (16, 16, 4, 1))
        self.assertEqual(x_c1_nchw.to(dtype="f64").strides, (16, 16, 4, 1))
        self.assertEqual(x_c1_nchw.to(dtype="f64", memory_format=fire.preserve_format).strides, (16, 16, 4, 1))

        # 4. Consolidated `UntypedStorage.clone()/tolist()/resize_()` & `TypedStorage(x, dtype=f16)`
        u_base = fire.from_torch(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32))
        u_st = u_base.untyped_storage()
        self.assertIsInstance(u_st, fire.UntypedStorage)
        self.assertTrue(fire.is_storage(u_st))
        self.assertEqual(u_st.dtype, fire.uint8)
        self.assertFalse(u_st.is_cuda)
        u_clone = u_st.clone()
        self.assertNotEqual(u_clone.data_ptr(), u_st.data_ptr())
        self.assertEqual(u_clone.tolist(), u_st.tolist())
        u_buf = fire.UntypedStorage(16)
        self.assertEqual(u_buf.nbytes(), 16)
        self.assertIs(u_buf.resize_(8), u_buf)
        self.assertEqual(u_buf.nbytes(), 8)
        self.assertEqual(len(u_buf.tolist()), 8)

        ts_f16 = fire.TypedStorage(u_base, dtype=fire.float16)
        self.assertEqual(ts_f16.element_size(), 2)
        self.assertEqual(ts_f16.size(), 8)
        self.assertEqual(len(ts_f16), 8)

        # 5. `@fire.compiler.compile` & `@fire.compile` Wave 14 tracing regressions
        q_t = det_sin([1, 2, 4, 4], 205.0, 0.7)
        k_t = det_sin([1, 2, 4, 4], 206.0, 0.7)
        v_t = det_sin([1, 2, 4, 4], 207.0, 0.7)
        q_f, k_f, v_f = fire.from_torch(q_t), fire.from_torch(k_t), fire.from_torch(v_t)

        @fcompiler.compile(fullgraph=True)
        def _compiled_flex_softcap(q, k, v):
            return fire.nn.attention.flex_attention(q, k, v, softcap=2.0)

        out_flex_c = _compiled_flex_softcap(q_f, k_f, v_f)
        out_flex_e = fire.nn.attention.flex_attention(q_f, k_f, v_f, softcap=2.0)
        self._close(out_flex_c, out_flex_e.to_torch(), tol=1e-4)
        out_flex_noop = fire.nn.attention.flex_attention(q_f, k_f, v_f)
        self.assertGreater(float((out_flex_c.to_torch() - out_flex_noop.to_torch()).abs().max().item()), 1e-4)

        seen_compiling_in_fallback: list[bool] = []
        @fcompiler.compile(fullgraph=False)
        def _compiled_flex_fallback(q, k, v):
            seen_compiling_in_fallback.append(fcompiler.is_compiling())
            return fire.nn.attention.flex_attention(q, k, v, scale=0.25)

        out_fb = _compiled_flex_fallback(q_f, k_f, v_f)
        self._close(out_fb, fire.nn.attention.flex_attention(q_f, k_f, v_f, scale=0.25).to_torch(), tol=1e-5)
        self.assertEqual(seen_compiling_in_fallback, [True, False])

        lce_h = fire.from_torch(det_sin([4, 6], 208.0, 0.6))
        lce_w = fire.from_torch(det_sin([5, 6], 209.0, 0.5))
        lce_b = fire.from_torch(det_sin([5], 210.0, 0.2))
        lce_y = fire.from_torch(torch.tensor([0, 2, 4, 1], dtype=torch.int64))

        @fcompiler.compile(fullgraph=True)
        def _compiled_lce(h, w, y, b):
            return FF.linear_cross_entropy(h, w, y, None, -100, "mean", 0.05, linear_bias=b)

        self._close(
            _compiled_lce(lce_h, lce_w, lce_y, lce_b),
            FF.linear_cross_entropy(lce_h, lce_w, lce_y, bias=lce_b, ignore_index=-100, reduction="mean", label_smoothing=0.05).to_torch(),
            tol=1e-4,
        )
        with self.assertRaises(FireError):
            fcompiler.compile(lambda h, w, y: FF.linear_cross_entropy(h, w, y, reduction="sum"), fullgraph=True)(lce_h, lce_w, lce_y)

        ct_x_t = det_sin([1, 4, 3, 3], 211.0, 0.6)
        ct_w_t = det_sin([4, 3, 2, 2], 212.0, 0.5)
        ct_b_t = det_sin([6], 213.0, 0.2)

        @fcompiler.compile(fullgraph=True)
        def _compiled_ct2d(x, w, b):
            return FF.conv_transpose2d(x, w, b, 1, 0, 0, 2, 1)

        self._close(
            _compiled_ct2d(fire.from_torch(ct_x_t), fire.from_torch(ct_w_t), fire.from_torch(ct_b_t)),
            TF.conv_transpose2d(ct_x_t, ct_w_t, ct_b_t, 1, 0, 0, 2, 1),
            tol=1e-4,
        )
        with self.assertRaises(FireError):
            fcompiler.compile(lambda x: FF.adaptive_max_pool2d(x, (2, 2), return_indices=True), fullgraph=True)(fire.from_torch(ct_x_t))
        with self.assertRaises(FireError):
            fcompiler.compile(lambda x: fire.topk(x, 2, sorted=False), fullgraph=True)(fire.from_torch(det_distinct([2, 4], 214.0)))
        self._close(
            fcompiler.compile(lambda x: x.repeat_interleave(2), fullgraph=True)(fire.from_torch(det_sin([3, 2], 215.0))),
            det_sin([3, 2], 215.0).repeat_interleave(2, dim=0),
            tol=1e-6,
        )

        # 6. `BackwardHook.user_pre_hooks`, `gpu_introspect._to_rng_bytes`, `Fsdp2Module`, & `swap_in_optimizer_params_and_state`
        pre_seen: list[tuple[int, float]] = []
        bh_lin = fnn.Linear(3, 2)
        bh = fire.utils.hooks.BackwardHook(
            bh_lin, [], [lambda _m, go: (pre_seen.append((len(go), float(go[0].sum().item()))), (go[0] * 3.0,))[1]]
        )
        bx = fire.from_torch(det_sin([2, 3], 216.0), requires_grad=True)
        bx_in = bh.setup_input_hook((bx,))
        by = bh.setup_output_hook(bh_lin(*bx_in))
        by.sum().backward()
        self.assertEqual(len(pre_seen), 1)
        self._close(bx.grad, (torch.ones(2, 2) * 3.0) @ bh_lin.weight.to_torch(), tol=1e-4)

        with self.assertRaises(FireError):
            fcuda.set_rng_state(42, 0)

        p0 = fire.from_torch(torch.tensor([1.0, 2.0]), requires_grad=True)
        opt = fire.optim.SGD([p0], lr=0.1)
        p0_new = fire.from_torch(torch.tensor([9.0, 8.0]), requires_grad=True)
        fire.optim.swap_in_optimizer_params_and_state(opt, {id(p0): p0_new})
        self._close(p0, torch.tensor([9.0, 8.0]), tol=0.0)
        p0_new2 = fire.from_torch(torch.tensor([5.0, 6.0]), requires_grad=True)
        fire.optim.swap_in_optimizer_params_and_state(opt, [(p0, p0_new2)])
        self._close(p0, torch.tensor([5.0, 6.0]), tol=0.0)
        with self.assertRaises(FireError):
            fire.optim.swap_tensors(p0 * 2.0, p0_new)

        pg1 = fdist.init_inproc_groups(1)[0]
        try:
            frozen_mod = fnn.Linear(3, 2)
            for fp in frozen_mod.parameters():
                fp.requires_grad_(False)
            fsdp2 = fdist.fully_shard(frozen_mod, pg=pg1)
            with self.assertRaises(AttributeError):
                _ = getattr(fsdp2, "_nonexistent_private_attr")
            _ = fsdp2(fire.from_torch(det_sin([2, 3], 217.0)))
            self.assertEqual(fsdp2._unsharded, [])
            with self.assertRaises(FireError):
                fdist.fully_shard(frozen_mod, pg=pg1, mp_policy="not_a_dtype")
            gc.collect()
        finally:
            pg1.destroy()

        # 7. Round-3 Python SDK regressions (`Parameter`/`Buffer`/`Generator` deepcopy, NHWC singleton, compile dtype guards)
        import copy as _copy
        param_orig = fnn.Parameter(fire.from_torch(det_sin([2, 3], 218.0)), requires_grad=True)
        param_cp = _copy.deepcopy(param_orig)
        self.assertIs(type(param_cp), fnn.Parameter)
        self.assertTrue(param_cp.requires_grad)
        self.assertNotEqual(param_cp.storage_id, param_orig.storage_id)
        buf_orig = fnn.Buffer(fire.from_torch(det_sin([2, 3], 219.0)), persistent=False)
        buf_cp = _copy.deepcopy(buf_orig)
        self.assertIs(type(buf_cp), fnn.Buffer)
        self.assertFalse(buf_cp.persistent)
        self.assertNotEqual(buf_cp.storage_id, buf_orig.storage_id)
        dp_mod = fnn.DataParallel(fnn.Sequential(fnn.Linear(4, 4), fnn.Dropout(0.1), fnn.RReLU()))
        dp_out = dp_mod(fire.from_torch(det_sin([2, 4], 220.0)))
        self.assertEqual(dp_out.shape, (2, 4))
        del param_cp, buf_cp, dp_mod, dp_out
        gc.collect()

        nhwc_hw1 = fire.from_torch(det_sin([2, 3, 1, 1], 221.0)).contiguous(memory_format=fire.channels_last)
        self.assertEqual(nhwc_hw1.strides, (3, 1, 3, 3))
        self.assertEqual(nhwc_hw1.to(dtype=fire.float64).strides, (3, 1, 3, 3))

        cs_x = fire.from_torch(det_sin([2, 4], 222.0))
        self._close(
            fcompiler.compile(lambda x: fire.cumsum(x, 1, dtype=fire.float32), fullgraph=True)(cs_x),
            det_sin([2, 4], 222.0).cumsum(1, dtype=torch.float32),
            tol=1e-5,
        )
        with self.assertRaises(FireError):
            fcompiler.compile(lambda x: fire.cumsum(x, 1, dtype=fire.float64), fullgraph=True)(cs_x)
        cs_fb = fcompiler.compile(lambda x: fire.cumsum(x, 1, dtype=fire.float64), fullgraph=False)(cs_x)
        self.assertEqual(cs_fb.dtype, "f64")
        with self.assertRaises(FireError):
            fcompiler.compile(lambda x: FF.instance_norm(x, use_input_stats=False), fullgraph=True)(
                fire.from_torch(det_sin([2, 3, 4, 4], 223.0))
            )
        gm_a = fire.from_torch(det_sin([2, 3, 4], 224.0))
        gm_b = fire.from_torch(det_sin([2, 4, 5], 225.0))
        self._close(
            fcompiler.compile(lambda a, b: FF.grouped_mm(a, b, out_dtype=fire.float32), fullgraph=True)(gm_a, gm_b),
            FF.grouped_mm(gm_a, gm_b).to_torch(),
            tol=1e-4,
        )
        with self.assertRaises(FireError):
            fcompiler.compile(lambda a, b: FF.grouped_mm(a, b, out_dtype=fire.float64), fullgraph=True)(gm_a, gm_b)
        fp8_a = gm_a.to(dtype="f8e4m3fn")
        fp8_b = gm_b.to(dtype="f8e4m3fn")
        fp8_sa = fire.ones((2,), dtype="f32")
        fp8_sb = fire.ones((2,), dtype="f32")
        sgm_out = fcompiler.compile(
            lambda a, b, sa, sb: FF.scaled_grouped_mm(a, b, sa, sb, out_dtype=fire.float32), fullgraph=True
        )(fp8_a, fp8_b, fp8_sa, fp8_sb)
        self.assertEqual(sgm_out.dtype, "f32")
        with self.assertRaises(FireError):
            fcompiler.compile(
                lambda a, b, sa, sb: FF.scaled_grouped_mm(a, b, sa, sb, out_dtype="f8e4m3fn"), fullgraph=True
            )(fp8_a, fp8_b, fp8_sa, fp8_sb)


if __name__ == "__main__":
    unittest.main()
