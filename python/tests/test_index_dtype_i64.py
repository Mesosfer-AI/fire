"""Public index outputs are `fire.int64` on every device (argmax/argmin/min/max/topk/sort/argsort/...)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire

_DATA = [[1.0, 5.0, -2.0, 5.0], [4.0, -7.0, 3.0, -7.0], [0.5, 0.25, 0.75, 0.125]]


def _ref_extremum(rows: list[list[float]], is_max: bool) -> tuple[list[float], list[int]]:
    """Pure-Python `max(dim=-1)` / `min(dim=-1)` with first-occurrence tie-breaking."""
    pick = max if is_max else min
    vals = [pick(r) for r in rows]
    return vals, [r.index(v) for r, v in zip(rows, vals)]


def _native_ops(x: fire.Tensor, gen: fire.Generator) -> dict[str, fire.Tensor]:
    probs = fire.tensor([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], device=x.device)
    return {
        "argmax": x.argmax(dim=-1),
        "argmin": fire.argmin(x, dim=-1),
        "max_dim": x.max(dim=-1)[1],
        "min_dim": fire.min(x, dim=1, keepdim=True)[1],
        "topk": x.topk(2, dim=-1)[1],
        "sort": fire.sort(x, dim=-1, descending=True)[1],
        "argsort": x.argsort(dim=0),
        "multinomial": probs.multinomial(3, replacement=True, generator=gen),
        "multinomial_norep": probs.multinomial(2, replacement=False, generator=gen),
    }


def _composite_ops(x: fire.Tensor, gen: fire.Generator) -> dict[str, fire.Tensor]:
    mask = fire.tensor([[True, False, True, True]] * 3, device=x.device)
    cat = fire.distributions.Categorical(probs=fire.tensor([0.2, 0.3, 0.5], device=x.device))
    return {
        "masked_argmax": fire.masked.argmax(x, 1, mask=mask),
        "masked_argmin": fire.masked.argmin(x, 1, mask=mask),
        "categorical_sample": cat.sample((16,), generator=gen),
    }


class IndexDtypeI64Tests(unittest.TestCase):
    def _check_all(self, device: str) -> None:
        x = fire.tensor(_DATA, device=device)
        gen = fire.Generator(seed=7)
        for name, out in {**_native_ops(x, gen), **_composite_ops(x, gen)}.items():
            with self.subTest(op=name, device=device):
                self.assertEqual(out.dtype, fire.int64)

    def test_cpu_index_dtypes(self) -> None:
        self._check_all("cpu")

    def test_max_min_dim_tuple_parity(self) -> None:
        x = fire.tensor(_DATA)
        for is_max in (True, False):
            out = x.max(dim=-1) if is_max else x.min(dim=-1)
            self.assertIsInstance(out, tuple)
            self.assertEqual(len(out), 2)
            vals, idx = out
            ref_vals, ref_idx = _ref_extremum(_DATA, is_max)
            self.assertEqual(vals.tolist(), ref_vals)
            self.assertEqual(idx.tolist(), ref_idx)
            self.assertEqual(out.values.tolist(), ref_vals)
            self.assertEqual(out.indices.tolist(), ref_idx)
            self.assertEqual(idx.dtype, fire.int64)
        kv, ki = fire.max(x, 0, keepdim=True)
        self.assertEqual((kv.shape, ki.shape), ((1, 4), (1, 4)))
        self.assertEqual(ki.tolist(), [[1, 0, 1, 0]])
        self.assertEqual(tuple(x.max().shape), ())
        self.assertEqual(x.max().item(), 5.0)

    def test_max_dim_backward_routes_to_argmax(self) -> None:
        x = fire.tensor([[1.0, 3.0, 2.0]], requires_grad=True)
        x.max(dim=1)[0].sum().backward()
        self.assertEqual(x.grad.tolist(), [[0.0, 1.0, 0.0]])

    def test_cat_with_i64(self) -> None:
        idx = fire.tensor(_DATA).argmax(dim=-1)
        out = fire.cat([idx, fire.tensor([9], dtype="i64")])
        self.assertEqual((out.dtype, out.tolist()), (fire.int64, [1, 0, 2, 9]))

    def test_gumbel_hard_one_hot(self) -> None:
        logits = fire.tensor([[0.1, 2.0, -1.0], [3.0, 0.0, 0.5]])
        y = fire.distributions.gumbel_softmax(logits, tau=0.5, hard=True, gumbels=fire.zeros([2, 3]))
        self.assertEqual([[round(v, 5) for v in r] for r in y.tolist()], [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])


@unittest.skipUnless(fire.cuda_is_available(), "CUDA not available")
class IndexDtypeI64CudaTests(unittest.TestCase):
    def test_cuda_index_dtypes_zero_fallback(self) -> None:
        x = fire.tensor(_DATA, device="cuda:0")
        gen = fire.Generator(seed=7)
        before = fire.execution_stats()["cpu_fallback_ops"]
        outs = _native_ops(x, gen)
        self.assertEqual(fire.execution_stats()["cpu_fallback_ops"] - before, 0)
        cpu = _native_ops(fire.tensor(_DATA), fire.Generator(seed=7))
        for name, out in {**outs, **_composite_ops(x, gen)}.items():
            with self.subTest(op=name):
                self.assertEqual(out.dtype, fire.int64)
                if name in ("argmax", "argmin", "max_dim", "min_dim"):
                    self.assertEqual(out.tolist(), cpu[name].tolist())

    def test_cuda_cross_entropy_i64_targets_zero_fallback(self) -> None:
        logits = fire.tensor(_DATA, device="cuda:0", requires_grad=True)
        targets = fire.tensor([1, 0, 2], dtype="i64", device="cuda:0")
        before = fire.execution_stats()["cpu_fallback_ops"]
        loss = fire.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        self.assertEqual(fire.execution_stats()["cpu_fallback_ops"] - before, 0)
        self.assertIsNotNone(logits.grad)


if __name__ == "__main__":
    unittest.main()
