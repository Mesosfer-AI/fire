"""Wave 1 PyTorch parity test suite for the Fire Python SDK (CPU + OpenCL iGPU)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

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


def weighted_loss_fire(out: fire.Tensor, w_torch: torch.Tensor) -> fire.Tensor:
    w_f = fire.from_torch(w_torch, device=out.device)
    return fire.sum((out * w_f).flatten(0, -1), dim=0)


class FireWave1ParityTest(unittest.TestCase):
    """Verifies Wave 1 shapes, slicing, indexing, comparisons, dunders, raw-byte interop, and RNG."""

    def _assert_close(self, actual: fire.Tensor, expected: torch.Tensor, device: str = "cpu") -> None:
        tol = 5e-5 if device == "igpu" else 1e-5
        torch.testing.assert_close(actual.to_torch(), expected.detach().cpu(), rtol=tol, atol=tol)

    def test_shape_views_and_gradients_vs_torch(self) -> None:
        x_t = det_sin_torch([2, 3, 4], seed=10, scale=1.2).requires_grad_(True)
        x_f = fire.from_torch(x_t, requires_grad=True)

        # Signed view/reshape (-1 inference)
        self._assert_close(x_f.view(4, -1), x_t.view(4, -1))
        self._assert_close(x_f.transpose(1, 2).reshape(-1, 6), x_t.transpose(1, 2).reshape(-1, 6))

        # unsqueeze / squeeze / flatten / permute / select / slice
        u_t = x_t.unsqueeze(-2)
        u_f = x_f.unsqueeze(-2)
        self.assertTrue(u_f.is_view)
        self.assertEqual(u_f.storage_id, x_f.storage_id)
        self._assert_close(u_f, u_t)
        self._assert_close(u_f.squeeze(), u_t.squeeze())
        self._assert_close(u_f.squeeze(2), u_t.squeeze(2))
        self._assert_close(x_f.flatten(1, 2), x_t.flatten(1, 2))
        self._assert_close(x_f.permute(2, 0, 1), x_t.permute(2, 0, 1))
        self._assert_close(x_f.permute(-1, 0, -2), x_t.permute(-1, 0, -2))

        # Backward through select + stepped slice
        s_t = x_t.select(1, -1)[:, 1:4:2]
        s_f = x_f.select(1, -1).slice(1, 1, 4, 2)
        self._assert_close(s_f, s_t)
        w = det_sin_torch(list(s_t.shape), seed=99)
        (s_t * w).sum().backward()
        weighted_loss_fire(s_f, w).backward()
        self._assert_close(x_f.grad, x_t.grad)

        # cat / stack / chunk / split / repeat_interleave / triu / tril + gradients
        a_t = det_sin_torch([2, 3], seed=21).requires_grad_(True)
        b_t = det_sin_torch([2, 3], seed=22).requires_grad_(True)
        a_f = fire.from_torch(a_t, requires_grad=True)
        b_f = fire.from_torch(b_t, requires_grad=True)

        cat_t = torch.cat([a_t, b_t], dim=1)
        cat_f = fire.cat([a_f, b_f], dim=1)
        self._assert_close(cat_f, cat_t)
        w_cat = det_sin_torch(list(cat_t.shape), seed=23)
        (cat_t * w_cat).sum().backward()
        weighted_loss_fire(cat_f, w_cat).backward()
        self._assert_close(a_f.grad, a_t.grad)
        self._assert_close(b_f.grad, b_t.grad)

        a_t.grad = None
        b_t.grad = None
        a_f.zero_grad()
        b_f.zero_grad()
        st_t = torch.stack([a_t, b_t], dim=1)
        st_f = fire.stack([a_f, b_f], dim=1)
        self._assert_close(st_f, st_t)
        w_st = det_sin_torch(list(st_t.shape), seed=24)
        (st_t * w_st).sum().backward()
        weighted_loss_fire(st_f, w_st).backward()
        self._assert_close(a_f.grad, a_t.grad)
        self._assert_close(b_f.grad, b_t.grad)

        for p_f, p_t in zip(cat_f.chunk(3, dim=1), cat_t.chunk(3, dim=1)):
            self._assert_close(p_f, p_t)
        for p_f, p_t in zip(cat_f.split(4, dim=1), cat_t.split(4, dim=1)):
            self._assert_close(p_f, p_t)

        r_t = det_sin_torch([2, 3], seed=25).requires_grad_(True)
        r_f = fire.from_torch(r_t, requires_grad=True)
        ri_t = r_t.repeat_interleave(2, dim=1)
        ri_f = r_f.repeat_interleave(2, dim=1)
        self._assert_close(ri_f, ri_t)
        w_ri = det_sin_torch(list(ri_t.shape), seed=26)
        (ri_t * w_ri).sum().backward()
        weighted_loss_fire(ri_f, w_ri).backward()
        self._assert_close(r_f.grad, r_t.grad)

        m_t = det_sin_torch([3, 4], seed=27).requires_grad_(True)
        m_f = fire.from_torch(m_t, requires_grad=True)
        tu_t = torch.triu(m_t, diagonal=1)
        tu_f = fire.triu(m_f, diagonal=1)
        self._assert_close(tu_f, tu_t)
        self._assert_close(fire.tril(m_f, diagonal=-1), torch.tril(m_t, diagonal=-1))
        w_m = det_sin_torch([3, 4], seed=28)
        (tu_t * w_m).sum().backward()
        weighted_loss_fire(tu_f, w_m).backward()
        self._assert_close(m_f.grad, m_t.grad)

    def test_python_slicing_getitem_and_setitem(self) -> None:
        x_t = det_sin_torch([2, 5, 32], seed=30)
        x_f = fire.from_torch(x_t)

        # Standard transformer / RoPE slicing idioms
        self._assert_close(x_f[:, 1:, :24], x_t[:, 1:, :24])
        d = 16
        self._assert_close(x_f[..., :d], x_t[..., :d])
        self._assert_close(x_f[0, -2:, ::3], x_t[0, -2:, ::3])

        cos_t = det_sin_torch([5, 16], seed=31)
        cos_f = fire.from_torch(cos_t)
        c_view = cos_f[None, :, None, :]
        self.assertTrue(c_view.is_view)
        self.assertEqual(c_view.storage_id, cos_f.storage_id)
        self._assert_close(c_view, cos_t[None, :, None, :])

        # 1D integer Tensor indexing
        idx_t = torch.tensor([3, 0, 3], dtype=torch.int64)
        idx_f = fire.from_torch(idx_t)
        self._assert_close(x_f[:, idx_f], x_t[:, idx_t])

        # Boolean mask __setitem__: logits[logits < v] = -float("inf")
        logits_t = det_sin_torch([2, 6], seed=32, scale=3.0)
        logits_f = fire.from_torch(logits_t)
        v_t = torch.topk(logits_t, 2, dim=-1).values[:, -1:]
        v_f = fire.topk(logits_f, 2, dim=-1)[0][:, -1:]
        ver_before = logits_f.storage_version
        logits_t[logits_t < v_t] = -float("inf")
        logits_f[logits_f < v_f] = -float("inf")
        self.assertGreater(logits_f.storage_version, ver_before)
        torch.testing.assert_close(logits_f.to_torch(), logits_t, rtol=1e-5, atol=1e-5, equal_nan=False)

        # View slice __setitem__ with scalar and tensor
        buf_t = det_sin_torch([3, 4], seed=33)
        buf_f = fire.from_torch(buf_t)
        buf_t[:, 1:3] = 0.0
        buf_f[:, 1:3] = 0.0
        self._assert_close(buf_f, buf_t)

        row_t = torch.tensor([9.0, 8.0, 7.0, 6.0], dtype=torch.float32)
        buf_t[2] = row_t
        buf_f[2] = fire.from_torch(row_t)
        self._assert_close(buf_f, buf_t)

    def test_indexing_sorting_and_gradients_cpu_and_igpu(self) -> None:
        devices = ["cpu", "igpu"] if fire.igpu_is_available() else ["cpu"]
        for dev in devices:
            # where + grad
            cond_t = torch.tensor([[True, False, True, False]], dtype=torch.bool)
            x_t = det_sin_torch([2, 4], seed=40).requires_grad_(True)
            y_t = det_sin_torch([2, 4], seed=41).requires_grad_(True)
            cond_f = fire.from_torch(cond_t, device=dev)
            x_f = fire.from_torch(x_t, device=dev, requires_grad=True)
            y_f = fire.from_torch(y_t, device=dev, requires_grad=True)

            out_t = torch.where(cond_t, x_t, y_t)
            out_f = fire.where(cond_f, x_f, y_f)
            self._assert_close(out_f, out_t, dev)
            w = det_sin_torch([2, 4], seed=42)
            (out_t * w).sum().backward()
            weighted_loss_fire(out_f, w).backward()
            self._assert_close(x_f.grad, x_t.grad, dev)
            self._assert_close(y_f.grad, y_t.grad, dev)

            # masked_fill + grad
            mx_t = det_sin_torch([2, 4], seed=43).requires_grad_(True)
            mx_f = fire.from_torch(mx_t, device=dev, requires_grad=True)
            mf_t = mx_t.masked_fill(cond_t, -99.0)
            mf_f = mx_f.masked_fill(cond_f, -99.0)
            self._assert_close(mf_f, mf_t, dev)
            (mf_t * w).sum().backward()
            weighted_loss_fire(mf_f, w).backward()
            self._assert_close(mx_f.grad, mx_t.grad, dev)

            # index_select + grad
            ix_t = det_sin_torch([2, 4], seed=44).requires_grad_(True)
            ix_f = fire.from_torch(ix_t, device=dev, requires_grad=True)
            idx1_t = torch.tensor([2, 0, 2], dtype=torch.int64)
            idx1_f = fire.from_torch(idx1_t, device=dev)
            is_t = torch.index_select(ix_t, 1, idx1_t)
            is_f = fire.index_select(ix_f, 1, idx1_f)
            self._assert_close(is_f, is_t, dev)
            w_is = det_sin_torch(list(is_t.shape), seed=45)
            (is_t * w_is).sum().backward()
            weighted_loss_fire(is_f, w_is).backward()
            self._assert_close(ix_f.grad, ix_t.grad, dev)

            # gather + grad
            gx_t = det_sin_torch([2, 4], seed=46).requires_grad_(True)
            gx_f = fire.from_torch(gx_t, device=dev, requires_grad=True)
            gidx_t = torch.tensor([[3, 1, 1], [0, 2, 0]], dtype=torch.int64)
            gidx_f = fire.from_torch(gidx_t, device=dev)
            g_t = torch.gather(gx_t, 1, gidx_t)
            g_f = fire.gather(gx_f, 1, gidx_f)
            self._assert_close(g_f, g_t, dev)
            (g_t * w_is).sum().backward()
            weighted_loss_fire(g_f, w_is).backward()
            self._assert_close(gx_f.grad, gx_t.grad, dev)

            # scatter_add + grad wrt self and src
            sx_t = det_sin_torch([2, 4], seed=47).requires_grad_(True)
            ssrc_t = det_sin_torch([2, 3], seed=48).requires_grad_(True)
            sx_f = fire.from_torch(sx_t, device=dev, requires_grad=True)
            ssrc_f = fire.from_torch(ssrc_t, device=dev, requires_grad=True)
            sa_t = sx_t.scatter_add(1, gidx_t, ssrc_t)
            sa_f = sx_f.scatter_add(1, gidx_f, ssrc_f)
            self._assert_close(sa_f, sa_t, dev)
            (sa_t * w).sum().backward()
            weighted_loss_fire(sa_f, w).backward()
            self._assert_close(sx_f.grad, sx_t.grad, dev)
            self._assert_close(ssrc_f.grad, ssrc_t.grad, dev)

            # topk + sort + argsort + grad
            tkx_t = det_sin_torch([2, 5], seed=49, scale=2.0).requires_grad_(True)
            tkx_f = fire.from_torch(tkx_t, device=dev, requires_grad=True)
            tv_t, ti_t = torch.topk(tkx_t, 3, dim=-1, largest=True, sorted=True)
            tv_f, ti_f = fire.topk(tkx_f, 3, dim=-1, largest=True, sorted=True)
            self._assert_close(tv_f, tv_t, dev)
            self.assertEqual(ti_f.tolist(), ti_t.tolist())
            w_tk = det_sin_torch([2, 3], seed=50)
            (tv_t * w_tk).sum().backward()
            weighted_loss_fire(tv_f, w_tk).backward()
            self._assert_close(tkx_f.grad, tkx_t.grad, dev)

            tkx_t.grad = None
            tkx_f.zero_grad()
            sv_t, si_t = torch.sort(tkx_t, dim=-1, descending=True, stable=True)
            sv_f, si_f = fire.sort(tkx_f, dim=-1, descending=True)
            self._assert_close(sv_f, sv_t, dev)
            self.assertEqual(si_f.tolist(), si_t.tolist())
            self.assertEqual(fire.argsort(tkx_f, dim=-1, descending=True).tolist(), si_t.tolist())
            w_s = det_sin_torch([2, 5], seed=51)
            (sv_t * w_s).sum().backward()
            weighted_loss_fire(sv_f, w_s).backward()
            self._assert_close(tkx_f.grad, tkx_t.grad, dev)

    def test_scalar_dunders_and_comparisons(self) -> None:
        x_t = torch.tensor([[1.0, 2.0, 4.0], [0.5, 3.0, 1.5]], dtype=torch.float32, requires_grad=True)
        x_f = fire.from_torch(x_t, requires_grad=True)

        self._assert_close(x_f * 1.2, x_t * 1.2)
        self._assert_close(3 * x_f, 3 * x_t)
        self._assert_close(x_f + 2.5, x_t + 2.5)
        self._assert_close(2.5 + x_f, 2.5 + x_t)
        self._assert_close(x_f - 1.5, x_t - 1.5)
        self._assert_close(1.5 - x_f, 1.5 - x_t)
        self._assert_close(x_f / 2.0, x_t / 2.0)
        self._assert_close(2.0 / x_f, 2.0 / x_t)
        self._assert_close(x_f**2, x_t**2)
        self._assert_close(x_f**3, x_t**3)
        self._assert_close(x_f**0.5, x_t**0.5)
        self._assert_close(x_f**1.5, x_t**1.5)

        # Autograd through scalar dunders
        w = det_sin_torch([2, 3], seed=60)
        y_t = (3.0 * (x_t**2) - 1.5 * x_t + 2.0) / 2.0
        y_f = (3.0 * (x_f**2) - 1.5 * x_f + 2.0) / 2.0
        self._assert_close(y_f, y_t)
        (y_t * w).sum().backward()
        weighted_loss_fire(y_f, w).backward()
        self._assert_close(x_f.grad, x_t.grad)

        # Comparisons & None safety
        self.assertFalse(x_f == None)  # noqa: E711
        self.assertTrue(x_f != None)  # noqa: E711
        self.assertEqual((x_f > 1.5).tolist(), (x_t > 1.5).tolist())
        self.assertEqual((x_f <= 2.0).tolist(), (x_t <= 2.0).tolist())
        self.assertEqual((x_f == 2.0).tolist(), (x_t == 2.0).tolist())
        self.assertEqual((x_f != 2.0).tolist(), (x_t != 2.0).tolist())
        self.assertEqual((~(x_f > 1.5)).tolist(), (~(x_t > 1.5)).tolist())
        self.assertEqual(((x_f > 1.0) & (x_f < 3.5)).tolist(), ((x_t > 1.0) & (x_t < 3.5)).tolist())
        self.assertEqual(((x_f < 1.0) | (x_f > 3.5)).tolist(), ((x_t < 1.0) | (x_t > 3.5)).tolist())
        self.assertTrue((x_f > 3.0).any())
        self.assertFalse((x_f > 3.0).all())
        self.assertEqual((x_f > 1.5).any(dim=1).tolist(), (x_t > 1.5).any(dim=1).tolist())
        self.assertEqual((x_f > 0.25).all(dim=1, keepdim=True).tolist(), (x_t > 0.25).all(dim=1, keepdim=True).tolist())

        # isnan / isinf
        sp = fire.tensor([1.0, float("nan"), float("inf"), float("-inf")])
        self.assertEqual(sp.isnan().tolist(), [False, True, False, False])
        self.assertEqual(sp.isinf().tolist(), [False, False, True, True])

    def test_raw_byte_from_torch_to_torch_all_dtypes_and_empty(self) -> None:
        cases = [
            (torch.tensor([[1.25, -2.5], [3.75, 0.0]], dtype=torch.float32), "f32"),
            (torch.tensor([math.pi, -1.0000000000001234], dtype=torch.float64), "f64"),
            (torch.tensor([1, -2, 3, 4], dtype=torch.int32), "i32"),
            (torch.tensor([1 << 45, -(1 << 42), 0, 99], dtype=torch.int64), "i64"),
            (torch.tensor([[1.5, -0.25], [2.0, 0.5]], dtype=torch.bfloat16), "bf16"),
            (torch.tensor([[1.5, -0.25], [2.0, 0.5]], dtype=torch.float16), "f16"),
            (torch.tensor([-128, 0, 127], dtype=torch.int8), "i8"),
            (torch.tensor([0, 128, 255], dtype=torch.uint8), "u8"),
            (torch.tensor([[True, False], [False, True]], dtype=torch.bool), "bool"),
        ]
        for ref_t, expected_dtype in cases:
            f_t = fire.from_torch(ref_t)
            self.assertEqual(f_t.dtype, expected_dtype)
            self.assertEqual(f_t.shape, tuple(ref_t.shape))
            back = f_t.to_torch()
            self.assertEqual(back.dtype, ref_t.dtype)
            torch.testing.assert_close(back, ref_t, rtol=0.0, atol=0.0)

            # Raw bytes round-trip
            raw = f_t.to_bytes()
            f_t2 = fire.from_bytes(raw, f_t.shape, dtype=expected_dtype)
            torch.testing.assert_close(f_t2.to_torch(), ref_t, rtol=0.0, atol=0.0)

        # 0-element tensors preserve shape and dtype cleanly
        for dt_t, dt_f in ((torch.float32, "f32"), (torch.bfloat16, "bf16"), (torch.int64, "i64"), (torch.bool, "bool")):
            empty_t = torch.empty((0, 3), dtype=dt_t)
            empty_f = fire.from_torch(empty_t)
            self.assertEqual(empty_f.shape, (0, 3))
            self.assertEqual(empty_f.dtype, dt_f)
            back0 = empty_f.to_torch()
            self.assertEqual(back0.shape, (0, 3))
            self.assertEqual(back0.dtype, dt_t)

        # Tensor.to() supports dtype cast, device transfer, and combined calls
        base = fire.tensor([1.0, 2.0, 3.0])
        cast64 = base.to("f64")
        self.assertEqual(cast64.dtype, "f64")
        self.assertEqual(base.to(dtype="i64").tolist(), [1, 2, 3])
        if fire.igpu_is_available():
            gpu_t = base.to("igpu")
            self.assertEqual(gpu_t.device, "igpu")
            self.assertEqual(gpu_t.to("cpu", dtype="i32").tolist(), [1, 2, 3])

    def test_factories_generator_replay_and_error_contracts(self) -> None:
        # Factories
        e = fire.empty([2, 3], dtype="f64")
        self.assertEqual(e.shape, (2, 3))
        self.assertEqual(fire.zeros_like(e).dtype, "f64")
        self.assertEqual(fire.ones_like(e).tolist(), [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
        self.assertEqual(fire.full([2, 2], 4.5).tolist(), [[4.5, 4.5], [4.5, 4.5]])
        self.assertEqual(fire.full_like(e, -2.0).tolist(), [[-2.0, -2.0, -2.0], [-2.0, -2.0, -2.0]])
        self.assertEqual(fire.arange(5).tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(fire.arange(1, 7, 2).tolist(), [1, 3, 5])
        torch.testing.assert_close(
            fire.linspace(0.0, 1.0, 5).to_torch(), torch.linspace(0.0, 1.0, 5), rtol=1e-6, atol=1e-6
        )

        # Generator state save & replay
        g = fire.Generator(123)
        self.assertEqual(g.initial_seed(), 123)
        _ = fire.rand([4], generator=g)
        state = g.get_state()

        u1 = fire.rand([6], generator=g).tolist()
        n1 = fire.randn([6], generator=g).tolist()
        i1 = fire.randint(0, 100, [6], generator=g).tolist()
        b1 = fire.bernoulli([8], 0.5, dtype="bool", generator=g).tolist()
        probs = fire.tensor([0.1, 0.2, 0.3, 0.4])
        m1 = probs.multinomial(3, replacement=False, generator=g).tolist()
        self.assertEqual(len(set(m1)), 3)

        g.set_state(state)
        self.assertEqual(fire.rand([6], generator=g).tolist(), u1)
        self.assertEqual(fire.randn([6], generator=g).tolist(), n1)
        self.assertEqual(fire.randint(0, 100, [6], generator=g).tolist(), i1)
        self.assertEqual(fire.bernoulli([8], 0.5, dtype="bool", generator=g).tolist(), b1)
        self.assertEqual(probs.multinomial(3, replacement=False, generator=g).tolist(), m1)

        # In-place uniform_ / normal_ replay
        g.manual_seed(77)
        t1 = fire.zeros([5])
        t1.uniform_(-1.0, 1.0, generator=g)
        vals_u = t1.tolist()
        t1.normal_(2.0, 0.25, generator=g)
        vals_n = t1.tolist()

        g.manual_seed(77)
        t2 = fire.zeros([5])
        t2.uniform_(-1.0, 1.0, generator=g)
        self.assertEqual(t2.tolist(), vals_u)
        t2.normal_(2.0, 0.25, generator=g)
        self.assertEqual(t2.tolist(), vals_n)

        # Error contracts
        x = fire.zeros([2, 3])
        with self.assertRaises(fire.FireError) as c1:
            _ = x.reshape(-1, -1)
        self.assertEqual(c1.exception.code, "INVALID_ARGUMENT")

        with self.assertRaises(fire.FireError) as c2:
            _ = x.slice(1, 0, 3, 0)
        self.assertEqual(c2.exception.code, "INVALID_ARGUMENT")

        with self.assertRaises(fire.FireError) as c3:
            _ = x.select(1, 5)
        self.assertEqual(c3.exception.code, "OUT_OF_BOUNDS")

        with self.assertRaises(fire.FireError) as c4:
            _ = x.index_select(0, fire.tensor([0, 9], dtype="i32"))
        self.assertEqual(c4.exception.code, "OUT_OF_BOUNDS")

        with self.assertRaises(fire.FireError) as c5:
            _ = x.gather(1, fire.tensor([[0, 5], [1, 2]], dtype="i32"))
        self.assertEqual(c5.exception.code, "OUT_OF_BOUNDS")

        with self.assertRaises(fire.FireError) as c6:
            _ = x.topk(5, dim=1)
        self.assertEqual(c6.exception.code, "OUT_OF_BOUNDS")

    def test_remediation_clone_overflow_and_i64_bounds(self) -> None:
        # 1. clone() & fire.tensor(existing) allocate independent storage; clone supports autograd.
        a = fire.tensor([1.0, 2.0, 3.0])
        b = a.clone()
        self.assertNotEqual(b.storage_id, a.storage_id)
        b.fill_(99.0)
        self.assertEqual(a.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(b.tolist(), [99.0, 99.0, 99.0])

        x = fire.tensor([1.0, 2.0, 3.0], requires_grad=True)
        xc = x.clone()
        self.assertNotEqual(xc.storage_id, x.storage_id)
        self.assertTrue(xc.requires_grad)
        w = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
        weighted_loss_fire(xc, w).backward()
        self._assert_close(x.grad, w)

        copied = fire.tensor(x)
        self.assertNotEqual(copied.storage_id, x.storage_id)
        self.assertFalse(copied.requires_grad)
        copied.fill_(42.0)
        self.assertEqual(x.tolist(), [1.0, 2.0, 3.0])

        # Non-float requires_grad=True is rejected with DTYPE_MISMATCH.
        with self.assertRaises(fire.FireError) as rg_int:
            _ = fire.zeros([2], dtype="i64", requires_grad=True)
        self.assertEqual(rg_int.exception.code, "DTYPE_MISMATCH")
        with self.assertRaises(fire.FireError) as rg_bool:
            _ = fire.zeros([2], dtype="bool").requires_grad_(True)
        self.assertEqual(rg_bool.exception.code, "DTYPE_MISMATCH")

        # 2. embedding & cross_entropy with I64 index (1 << 32) raise OUT_OF_BOUNDS (no i32 wrap).
        emb_w = fire.tensor([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(fire.FireError) as emb_oob:
            _ = fire.embedding(emb_w, fire.tensor([1 << 32], dtype="i64"))
        self.assertEqual(emb_oob.exception.code, "OUT_OF_BOUNDS")

        logits = fire.tensor([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(fire.FireError) as ce_oob:
            _ = fire.cross_entropy(logits, fire.tensor([0, 1 << 32], dtype="i64"))
        self.assertEqual(ce_oob.exception.code, "OUT_OF_BOUNDS")

        # 3. Overflowing shapes are rejected cleanly.
        with self.assertRaises(fire.FireError) as ov_z:
            _ = fire.zeros([1 << 33, 1 << 33])
        self.assertEqual(ov_z.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(fire.FireError) as ov_b:
            _ = fire.from_bytes(b"", [1 << 33, 1 << 33])
        self.assertEqual(ov_b.exception.code, "INVALID_ARGUMENT")

    def test_remediation_f64_and_pow_edges(self) -> None:
        # 4. Full-precision F64 arithmetic, matmul, reduce, and backward (no f32 truncation).
        a_t = torch.tensor([1.0, 1e100], dtype=torch.float64)
        b_t = torch.tensor([1e-12, 1.0], dtype=torch.float64)
        s_f = fire.from_torch(a_t) + fire.from_torch(b_t)
        self.assertEqual(s_f.dtype, "f64")
        torch.testing.assert_close(s_f.to_torch(), a_t + b_t, rtol=1e-14, atol=1e-15)

        m1_t = torch.tensor([[1.0 + 1e-12, 2.0], [3.0, 4.0]], dtype=torch.float64, requires_grad=True)
        m2_t = torch.tensor([[1.0, 1e-12], [0.0, 1.0]], dtype=torch.float64, requires_grad=True)
        m1_f = fire.from_torch(m1_t, requires_grad=True)
        m2_f = fire.from_torch(m2_t, requires_grad=True)
        out_t = (m1_t @ m2_t).sum()
        out_f = fire.sum((m1_f @ m2_f).flatten(0, -1), dim=0)
        self.assertEqual(out_f.dtype, "f64")
        torch.testing.assert_close(out_f.to_torch(), out_t.detach(), rtol=1e-13, atol=1e-13)
        out_t.backward()
        out_f.backward()
        self.assertEqual(m1_f.grad.dtype, "f64")
        torch.testing.assert_close(m1_f.grad.to_torch(), m1_t.grad, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(m2_f.grad.to_torch(), m2_t.grad, rtol=1e-13, atol=1e-13)

        # 5. __pow__ & __rpow__ edge cases vs PyTorch.
        neg_t = torch.tensor([-2.0, -3.0], dtype=torch.float32)
        neg_f = fire.from_torch(neg_t)
        self._assert_close(neg_f**-2, neg_t**-2)
        self._assert_close(neg_f**4.0, neg_t**4.0)
        self._assert_close(fire.pow(neg_f, 4.0), torch.pow(neg_t, 4.0))
        self._assert_close(neg_f ** fire.tensor([2.0]), neg_t ** torch.tensor([2.0]))
        self._assert_close(2.0 ** fire.tensor([3.0, 4.0]), 2.0 ** torch.tensor([3.0, 4.0]))

        z_t = torch.tensor([0.0, 4.0], dtype=torch.float32, requires_grad=True)
        z_f = fire.from_torch(z_t, requires_grad=True)
        (z_t**1.5).sum().backward()
        fire.sum(z_f**1.5, dim=0).backward()
        self._assert_close(z_f.grad, z_t.grad)
        self.assertEqual(z_f.grad.tolist()[0], 0.0)

        x0_t = torch.tensor([2.0, -3.0], dtype=torch.float32, requires_grad=True)
        x0_f = fire.from_torch(x0_t, requires_grad=True)
        y0_t = x0_t**0
        y0_f = x0_f**0
        self.assertTrue(y0_f.requires_grad)
        self._assert_close(y0_f, y0_t)
        y0_t.sum().backward()
        fire.sum(y0_f, dim=0).backward()
        self._assert_close(x0_f.grad, x0_t.grad)

        z0_f = fire.tensor([0.0]) ** fire.tensor([0.0])
        self.assertEqual(z0_f.tolist(), [1.0])

    def test_remediation_getitem_precision_and_edge_cases(self) -> None:
        # 6. __getitem__ fixes: multi-axis rejection, bool list/mask, neg fancy, 0-D int tensor, i8/u8 rejection.
        x_t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
        x_f = fire.from_torch(x_t)

        with self.assertRaises(fire.FireError) as multi_l:
            _ = x_f[[0, 1], [1, 2]]
        self.assertEqual(multi_l.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(fire.FireError) as multi_t:
            _ = x_f[fire.tensor([0, 1]), fire.tensor([1, 2])]
        self.assertEqual(multi_t.exception.code, "INVALID_ARGUMENT")

        self._assert_close(x_f[[True, False]], x_t[[True, False]])
        self._assert_close(x_f[:, [True, False, True]], x_t[:, [True, False, True]])
        self._assert_close(x_f[:, fire.tensor([False, True, True])], x_t[:, torch.tensor([False, True, True])])
        self.assertEqual(x_f[[False, False]].shape, (0, 3))
        self._assert_close(x_f[x_f > 2.0], x_t[x_t > 2.0])
        self._assert_close(fire.masked_select(x_f, x_f > 2.0), torch.masked_select(x_t, x_t > 2.0))
        self._assert_close(x_f[[-1]], x_t[[-1]])
        self._assert_close(x_f[fire.tensor([-1, -2])], x_t[torch.tensor([-1, -2])])
        self._assert_close(x_f[fire.tensor(1)], x_t[torch.tensor(1)])

        with self.assertRaises(fire.FireError) as neg_oob:
            _ = x_f[[-3]]
        self.assertEqual(neg_oob.exception.code, "OUT_OF_BOUNDS")
        with self.assertRaises(fire.FireError) as i8_idx:
            _ = x_f[fire.tensor([0, 1], dtype="i8")]
        self.assertEqual(i8_idx.exception.code, "DTYPE_MISMATCH")
        with self.assertRaises(fire.FireError) as u8_idx:
            _ = x_f[fire.tensor([0, 1], dtype="u8")]
        self.assertEqual(u8_idx.exception.code, "DTYPE_MISMATCH")

        # .T reverses all axes; .mT swaps last two; narrow supports negative start; expand supports -1.
        t3_t = det_sin_torch([2, 3, 4], seed=88)
        t3_f = fire.from_torch(t3_t)
        self._assert_close(t3_f.T, t3_t.permute(2, 1, 0))
        self._assert_close(t3_f.mT, t3_t.mT)
        self._assert_close(x_f.narrow(1, -2, 2), x_t.narrow(1, -2, 2))
        self._assert_close(fire.tensor([[1.0], [2.0]]).expand(-1, 3), torch.tensor([[1.0], [2.0]]).expand(-1, 3))

        # 7. Exact I64 > 2^53 scalar compare, arange_i64, full_i64, i32/i64/f64 masked_fill & __setitem__.
        big = (1 << 53) + 1
        t_big = fire.tensor([1 << 53, big, big + 1], dtype="i64")
        self.assertEqual((t_big == big).tolist(), [False, True, False])
        self.assertEqual(fire.eq(t_big, big).tolist(), [False, True, False])
        self.assertEqual(fire.gt(t_big, big).tolist(), [False, False, True])
        self.assertEqual(fire.arange(big, big + 4, 1).tolist(), [big, big + 1, big + 2, big + 3])
        self.assertEqual(fire.full([2], big, dtype="i64").tolist(), [big, big])

        m2 = fire.tensor([False, True])
        self.assertEqual(fire.tensor([1, 2], dtype="i32").masked_fill(m2, 1_000_000_001).tolist(), [1, 1_000_000_001])
        i64_buf = fire.zeros([2], dtype="i64")
        i64_buf[m2] = big
        self.assertEqual(i64_buf.tolist(), [0, big])
        f64_filled = fire.zeros([2], dtype="f64").masked_fill(m2, 1.0 + 1e-12)
        self.assertAlmostEqual(f64_filled.tolist()[1], 1.0 + 1e-12, places=15)

        # 8. Remaining edge cases: chunk dim_size=0, bcast masked_fill, 0-D ops, arange/randint errs,
        #    scatter_add i8/u8/bool, unseeded randn, any/all 0-D Bool tensor, self-aliasing, iGPU checks.
        self.assertEqual([p.shape for p in fire.zeros([0, 4]).chunk(3, dim=0)], [(0, 4), (0, 4), (0, 4)])

        bx_t = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32, requires_grad=True)
        bm_t = torch.tensor([[False, True, False, True], [True, False, False, True]], dtype=torch.bool)
        bx_f = fire.from_torch(bx_t, requires_grad=True)
        bm_f = fire.from_torch(bm_t)
        bo_t = bx_t.masked_fill(bm_t, -5.0)
        bo_f = bx_f.masked_fill(bm_f, -5.0)
        self._assert_close(bo_f, bo_t)
        w_b = det_sin_torch([2, 4], seed=91)
        (bo_t * w_b).sum().backward()
        weighted_loss_fire(bo_f, w_b).backward()
        self._assert_close(bx_f.grad, bx_t.grad)

        s0_t = torch.tensor(3.5, dtype=torch.float32)
        s0_f = fire.from_torch(s0_t)
        self._assert_close(s0_f.transpose(0, 0), s0_t.transpose(0, 0))
        self.assertEqual(s0_f.any(dim=0).tolist(), True)
        self._assert_close(s0_f.topk(1, dim=0)[0], s0_t.topk(1, dim=0).values)
        self._assert_close(s0_f.sort(dim=0)[0], s0_t.sort(dim=0).values)
        idx0_t = torch.tensor(0, dtype=torch.int64)
        idx0_f = fire.from_torch(idx0_t)
        self._assert_close(s0_f.gather(0, idx0_f), s0_t.gather(0, idx0_t))
        self._assert_close(s0_f.scatter_add(0, idx0_f, fire.tensor(2.5)), s0_t.scatter_add(0, idx0_t, torch.tensor(2.5)))

        with self.assertRaises(fire.FireError) as ar_err:
            _ = fire.arange(5, 1, 1)
        self.assertEqual(ar_err.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(fire.FireError) as ri_u8:
            _ = fire.randint(0, 300, [4], dtype="u8")
        self.assertEqual(ri_u8.exception.code, "INVALID_ARGUMENT")
        with self.assertRaises(fire.FireError) as ri_i8:
            _ = fire.randint(-200, 10, [4], dtype="i8")
        self.assertEqual(ri_i8.exception.code, "INVALID_ARGUMENT")

        for dt_t, vals_x, vals_s in (
            (torch.int8, [1, 2, 3], [10, 20]),
            (torch.uint8, [1, 2, 3], [10, 20]),
            (torch.bool, [False, False, True], [True, False]),
        ):
            sx_t = torch.tensor(vals_x, dtype=dt_t)
            ss_t = torch.tensor(vals_s, dtype=dt_t)
            si_t = torch.tensor([1, 1] if dt_t != torch.bool else [0, 1], dtype=torch.int64)
            out_sc = fire.from_torch(sx_t).scatter_add(0, fire.from_torch(si_t), fire.from_torch(ss_t))
            torch.testing.assert_close(out_sc.to_torch(), sx_t.scatter_add(0, si_t, ss_t), rtol=0.0, atol=0.0)

        # Unseeded fire.randn advances DEFAULT_GENERATOR each call.
        self.assertNotEqual(fire.randn([16]).tolist(), fire.randn([16]).tolist())

        # any() / all() return 0-D Bool Tensor (supporting .item() and bool()).
        any_res = (x_f > 5.0).any()
        all_res = (x_f > 5.0).all()
        self.assertIsInstance(any_res, fire.Tensor)
        self.assertEqual(any_res.shape, ())
        self.assertEqual(any_res.dtype, "bool")
        self.assertTrue(any_res.item())
        self.assertTrue(bool(any_res))
        self.assertIsInstance(all_res, fire.Tensor)
        self.assertEqual(all_res.shape, ())
        self.assertEqual(all_res.dtype, "bool")
        self.assertFalse(all_res.item())
        self.assertTrue(fire.any(x_f > 5.0).item())
        self.assertFalse(fire.all(x_f > 5.0).item())

        # Self-aliasing: copy_(self.T), add_(self), masked_fill_(self).
        sq = fire.tensor([[1.0, 2.0], [3.0, 4.0]])
        sq.copy_(sq.T)
        self.assertEqual(sq.tolist(), [[1.0, 3.0], [2.0, 4.0]])
        vs = fire.tensor([1.0, 2.0, 3.0])
        vs.add_(vs, alpha=2.0)
        self.assertEqual(vs.tolist(), [3.0, 6.0, 9.0])
        bm_self = fire.tensor([True, False, True])
        bm_self.masked_fill_(bm_self, False)
        self.assertEqual(bm_self.tolist(), [False, False, False])

        # iGPU zero-fallback on to("cpu", dtype=...) & empty-axis bool_reduce_dim fallback telemetry.
        if fire.igpu_is_available():
            gpu_t = fire.tensor([1.0, 2.0, 3.0], device="igpu")
            fire.reset_execution_stats()
            cpu_i32 = gpu_t.to("cpu", dtype="i32")
            self.assertEqual(cpu_i32.device, "cpu")
            self.assertEqual(cpu_i32.dtype, "i32")
            self.assertEqual(cpu_i32.tolist(), [1, 2, 3])
            self.assertEqual(fire.execution_stats()["cpu_fallback_ops"], 0)

            empty_gpu = fire.zeros([2, 0], dtype="bool", device="igpu")
            fire.reset_execution_stats()
            self.assertEqual(empty_gpu.any(dim=1).tolist(), [False, False])
            self.assertEqual(empty_gpu.all(dim=1).tolist(), [True, True])
            self.assertGreaterEqual(fire.execution_stats()["cpu_fallback_ops"], 2)


if __name__ == "__main__":
    unittest.main()
