"""Regression tests for v0.2.0-beta.7 zero-fallback utility ops and max/min/int-inplace parity."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _gpu_devices() -> list[str]:
    devs: list[str] = []
    if fire.igpu_is_available():
        devs.append("igpu")
    if fire.cuda_is_available():
        devs.append("cuda:0")
    return devs


class ZeroFallbackUtilityOpsTests(unittest.TestCase):
    def test_max_and_min_zero_arg_and_dim_parity_across_dtypes(self) -> None:
        # 0-arg global 0-D scalar reduction (PyTorch contract) + backward.
        x = fire.tensor([[1.0, 5.0, -2.0], [4.0, 5.0, -7.0]], dtype="f32", requires_grad=True)
        mx = x.max()
        mn = x.min()
        self.assertEqual(tuple(mx.shape), ())
        self.assertEqual(tuple(mn.shape), ())
        self.assertAlmostEqual(float(mx.item()), 5.0, places=6)
        self.assertAlmostEqual(float(mn.item()), -7.0, places=6)
        self.assertAlmostEqual(float(fire.max(x).item()), 5.0, places=6)
        self.assertAlmostEqual(float(fire.min(x).item()), -7.0, places=6)
        mx.backward()
        self.assertEqual(x.grad.tolist(), [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])

        # 0-D scalar input stays 0-D.
        s0 = fire.tensor(3.5, dtype="f32")
        self.assertEqual(tuple(s0.max().shape), ())
        self.assertAlmostEqual(float(s0.max().item()), 3.5, places=6)
        self.assertAlmostEqual(float(s0.min().item()), 3.5, places=6)

        # Explicit dim returns (values, indices) for both max and min, like PyTorch.
        mx_d, mx_i = x.detach().max(dim=-1)
        mn_v, mn_i = x.detach().min(dim=-1)
        self.assertEqual(mx_d.tolist(), [5.0, 5.0])
        self.assertEqual(mx_i.tolist(), [1, 1])
        self.assertEqual(mn_v.tolist(), [-2.0, -7.0])
        self.assertEqual(mn_i.tolist(), [2, 2])

        # Integer and Bool dtypes supported for both 0-arg and dim reductions.
        for dt, data, exp_max, exp_min in [
            ("i32", [[7, -3, 9], [1, 8, -5]], 9, -5),
            ("i64", [[(1 << 55) + 1, (1 << 55) + 2], [0, -10]], (1 << 55) + 2, -10),
            ("u8", [[1, 250], [3, 4]], 250, 1),
            ("bool", [[False, True], [False, False]], True, False),
        ]:
            t = fire.tensor(data, dtype=dt)
            self.assertEqual(tuple(t.max().shape), ())
            self.assertEqual(t.max().item(), exp_max)
            self.assertEqual(t.min().item(), exp_min)

        if torch is not None:
            xt = torch.tensor([[1.0, 5.0, -2.0], [4.0, 5.0, -7.0]], dtype=torch.float32)
            self.assertAlmostEqual(float(x.detach().max().item()), float(xt.max().item()), places=6)
            self.assertAlmostEqual(float(x.detach().min().item()), float(xt.min().item()), places=6)

    def test_exact_i64_scalar_and_0d_tensor_inplace_arithmetic(self) -> None:
        base = 1 << 55
        t = fire.tensor([base, base + 10], dtype="i64")
        t.add_(1)
        self.assertEqual(t.tolist(), [base + 1, base + 11])
        t.sub_(2)
        self.assertEqual(t.tolist(), [base - 1, base + 9])

        ti = fire.tensor([4, 8], dtype="i32")
        ti.add_(3)
        self.assertEqual(ti.tolist(), [7, 11])
        ti.add_(fire.tensor(2, dtype="i32"))
        self.assertEqual(ti.tolist(), [9, 13])
        ti.mul_(2)
        self.assertEqual(ti.tolist(), [18, 26])

    def test_gpu_zero_cpu_fallback_for_all_seven_utility_paths(self) -> None:
        for dev in _gpu_devices():
            with self.subTest(device=dev):
                logits = fire.tensor([[1.0, 4.5, -2.0], [3.0, -1.0, 6.0]], dtype="f32", device=dev)
                ids = fire.tensor([1, 5, 9, 12], dtype="i32", device=dev)
                seen = fire.tensor([5, 12], dtype="i32", device=dev)
                probs = fire.tensor([[0.1, 0.2, 0.7], [0.5, 0.3, 0.2]], dtype="f32", device=dev)
                mat = fire.ones((4, 4), dtype="f32", device=dev)
                mask = fire.tensor([[False, False], [False, True]], dtype="bool", device=dev)
                buf = fire.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype="f32", device=dev)
                idx = fire.tensor([-1, 0], dtype="i32", device=dev)
                seqlens = fire.tensor([8], dtype="i32", device=dev)
                step_0d = fire.tensor(1, dtype="i32", device=dev)

                fire.reset_execution_stats()

                # 1. Tensor.max() / Tensor.min() (0-arg & dim)
                mx0 = logits.max()
                mn0 = logits.min()
                mx_d = logits.max(dim=-1)[0]
                mn_v, mn_i = logits.min(dim=-1)

                # 2. fire.isin
                in_mask = fire.isin(ids, seen)

                # 3. fire.cumsum (+ int sum via cumsum)
                cs = fire.cumsum(probs, dim=-1)
                isum = ids.sum()

                # 4. fire.tril / fire.triu (+ tril_)
                tl = fire.tril(mat)
                tu = fire.triu(mat, diagonal=1)
                mat.tril_(0)

                # 5. Tensor.any() / Tensor.all() (0-arg & dim)
                a0 = mask.any()
                l0 = mask.all()
                ad = mask.any(dim=-1)

                # 6. Tensor.index_fill_
                buf.index_fill_(1, idx, -9.0)

                # 7. i32 scalar & 0-D GPU tensor .add_() / .sub_() + alpha scaling + exact i64 tensor alpha
                seqlens.add_(4)
                seqlens.add_(step_0d)
                seqlens.add_(step_0d, alpha=2)
                seqlens.sub_(2)

                big_i64 = fire.tensor([1 << 55], dtype="i64", device=dev)
                alpha_i64 = fire.tensor(1, dtype="i64", device=dev)
                big_i64.add_(1, alpha=alpha_i64)

                stats = fire.execution_stats()
                self.assertEqual(
                    int(stats["cpu_fallback_ops"]),
                    0,
                    f"Expected 0 CPU fallback ops on {dev}, got stats={stats}",
                )

                # Verify outputs after reading execution_stats.
                self.assertAlmostEqual(float(mx0.item()), 6.0, places=5)
                self.assertAlmostEqual(float(mn0.item()), -2.0, places=5)
                self.assertEqual([round(v, 4) for v in mx_d.tolist()], [4.5, 6.0])
                self.assertEqual([round(v, 4) for v in mn_v.tolist()], [-2.0, -1.0])
                self.assertEqual(mn_i.tolist(), [2, 1])
                self.assertEqual(in_mask.tolist(), [False, True, False, True])
                self.assertAlmostEqual(float(cs.tolist()[0][2]), 1.0, places=5)
                self.assertEqual(int(isum.item()), 27)
                self.assertEqual(tl.tolist()[0], [1.0, 0.0, 0.0, 0.0])
                self.assertEqual(tu.tolist()[0], [0.0, 1.0, 1.0, 1.0])
                self.assertEqual(mat.tolist()[0], [1.0, 0.0, 0.0, 0.0])
                self.assertTrue(bool(a0.item()))
                self.assertFalse(bool(l0.item()))
                self.assertEqual(ad.tolist(), [False, True])
                self.assertEqual(buf.tolist(), [[-9.0, 2.0, -9.0], [-9.0, 5.0, -9.0]])
                self.assertEqual(seqlens.tolist(), [13])
                self.assertEqual(big_i64.tolist(), [(1 << 55) + 1])


if __name__ == "__main__":
    unittest.main()
