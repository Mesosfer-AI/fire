"""`Tensor.sum` on bool/small-int dtypes: exact F32 fast path vs the cumsum fallback."""

from __future__ import annotations

from pathlib import Path
import itertools
import sys
import time
import unittest
from unittest import mock

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire
from fire import _tensor_longtail

_RANGES = {"bool": (0, 1), "u8": (0, 255), "i8": (-128, 127), "i16": (-32768, 32767),
           "u16": (0, 65535), "i32": (-(2**31), 2**31 - 1), "i64": (-(2**40), 2**40)}
_DEFAULT_OUT = {"bool": "i64", "u8": "i64", "i8": "i64", "i16": "i64", "u16": "u64", "i32": "i64", "i64": "i64"}


def _values(dt: str, n: int) -> list:
    lo, hi = _RANGES[dt]
    vals = [lo, hi, lo + 1, hi - 1, 0] + [lo + (i * 7919) % (hi - lo + 1) for i in range(n)]
    vals = vals[:n]
    return [bool(v) for v in vals] if dt == "bool" else vals


def _ref_sum(flat: list, shape: tuple, axes: list[int], keepdim: bool) -> list | int:
    """Pure-Python reference sum over `axes` of a row-major `flat` list."""
    rank = len(shape)
    out_shape = [1 if a in axes else s for a, s in enumerate(shape)]
    acc: dict = {}
    for idx in itertools.product(*[range(s) for s in shape]):
        lin = 0
        for d, i in enumerate(idx):
            lin = lin * shape[d] + i
        key = tuple(0 if a in axes else i for a, i in enumerate(idx))
        acc[key] = acc.get(key, 0) + int(flat[lin])

    def build(prefix: tuple, d: int):
        if d == rank:
            return acc.get(prefix, 0)
        return [build(prefix + (i,), d + 1) for i in range(out_shape[d])]

    nested = build((), 0)
    if keepdim:
        return nested

    def squeeze(v, d: int):
        if d == rank:
            return v
        if d in axes:
            return squeeze(v[0], d + 1)
        return [squeeze(x, d + 1) for x in v]

    return squeeze(nested, 0)


def _make(dt: str, shape: tuple) -> tuple[fire.Tensor, list]:
    n = 1
    for s in shape:
        n *= s
    flat = _values(dt, n)
    t = fire.tensor(flat, dtype=dt).reshape(list(shape)) if shape else fire.tensor(flat[0], dtype=dt)
    return t, flat


class IntSumCpuTest(unittest.TestCase):
    def _check(self, dt: str, shape: tuple, dim, keepdim: bool) -> None:
        t, flat = _make(dt, shape)
        rank = len(shape)
        if dim is None or (isinstance(dim, list) and not dim):
            axes = list(range(rank))
        else:
            axes = sorted({d % rank for d in ([dim] if isinstance(dim, int) else dim)})
        out = t.sum(dim=dim, keepdim=keepdim)
        self.assertEqual(str(out.dtype), _DEFAULT_OUT[dt], (dt, shape, dim, keepdim))
        self.assertEqual(out.tolist(), _ref_sum(flat, shape, axes, keepdim), (dt, shape, dim, keepdim))

    def test_values_and_dtypes(self) -> None:
        dims = [None, 0, 1, -1, -3, [0, 2], [-1, 0], [], [0, 1, 2]]
        for dt in _RANGES:
            for dim, keepdim in itertools.product(dims, (False, True)):
                self._check(dt, (2, 3, 4), dim, keepdim)

    def test_zero_d_and_empty(self) -> None:
        for dt in _RANGES:
            t, flat = _make(dt, ())
            for dim in (None, 0, -1, [0]):
                out = t.sum(dim=dim)
                self.assertEqual((out.shape, out.item(), str(out.dtype)), ((), int(flat[0]), _DEFAULT_OUT[dt]))
            with self.assertRaises(fire.FireError):
                t.sum(dim=[0, 0])
            e = fire.zeros([0, 3], dtype=dt)
            self.assertEqual(e.sum().item(), 0)
            self.assertEqual(e.sum(dim=0).tolist(), [0, 0, 0])
            self.assertEqual(e.sum(dim=1, keepdim=True).shape, (0, 1))
            with self.assertRaises(fire.FireError):
                e.sum(dim=[1, -1])

    def test_dtype_overrides(self) -> None:
        b = fire.tensor([True, False, True, True])
        self.assertEqual((str(b.sum(dtype="i32").dtype), b.sum(dtype="i32").item()), ("i32", 3))
        self.assertEqual(str(b.sum(dtype="u64").dtype), "u64")
        u = fire.tensor([200, 100, 50], dtype="u8")
        self.assertEqual((str(u.sum(dtype="f32").dtype), u.sum(dtype="f32").item()), ("f32", 350.0))
        self.assertEqual((str(u.sum(dtype="u8").dtype), u.sum(dtype="u8").item()), ("u8", 350 % 256))
        i = fire.tensor([-5, 2], dtype="i8")
        self.assertEqual(i.sum(dtype="i16").item(), -3)
        self.assertEqual(i.sum(dtype="u64").item(), 2**64 - 3)

    def test_routing_at_exactness_bound(self) -> None:
        def boom(*_a, **_k):
            raise AssertionError("cumsum path taken")

        with mock.patch.object(_tensor_longtail.ops_ext, "cumsum", side_effect=boom):
            self.assertEqual(fire.ones([1000], dtype="bool").sum().item(), 1000)
            self.assertEqual(fire.full([3, 1000], 255, dtype="u8").sum(dim=1).tolist(), [255000] * 3)
            # i16: 511 * 32768 < 2**24 takes the fast path.
            below = fire.full([511], -32768, dtype="i16")
            self.assertEqual(below.sum().item(), -32768 * 511)
            with self.assertRaises(AssertionError):
                fire.full([512], -32768, dtype="i16").sum()
            with self.assertRaises(AssertionError):
                fire.tensor([1, 2], dtype="i64").sum()
        self.assertEqual(fire.full([512], -32768, dtype="i16").sum().item(), -32768 * 512)

    def test_generator_dim_and_chained_axes(self) -> None:
        t = fire.ones([3, 6000], dtype="i16")  # above the bound: fallback must see the same dims
        self.assertEqual(t.sum(dim=(d for d in [1])).tolist(), [6000] * 3)
        u = fire.full([128, 2, 2], 65535, dtype="u16")  # 256 * 65535 < 2**24 across two axes
        self.assertEqual(u.sum(dim=[0, 2]).tolist(), [256 * 65535] * 2)


@unittest.skipUnless(fire.cuda_is_available(), "CUDA not available")
class IntSumCudaTest(unittest.TestCase):
    def test_large_bool_mask_native(self) -> None:
        n = 4 * 1024 * 1024
        host = fire.tensor([i % 3 == 0 for i in range(1024)]).repeat(n // 1024)
        expected = host.sum().item()
        mask = host.to(device="cuda:0")
        before = fire.execution_stats()["cpu_fallback_ops"]
        t0 = time.perf_counter()
        with mock.patch.object(_tensor_longtail.ops_ext, "cumsum", side_effect=AssertionError("cumsum path taken")):
            out = mask.sum()
            got = out.item()
        elapsed = time.perf_counter() - t0
        self.assertEqual(fire.execution_stats()["cpu_fallback_ops"] - before, 0)
        self.assertEqual((got, str(out.dtype)), (expected, "i64"))
        print(f"cuda bool sum n={n}: {elapsed * 1e3:.2f} ms")


if __name__ == "__main__":
    unittest.main()
