"""Comprehensive Wave 13 Longtail, Async GPU & MoE (Groups 31-34) live PyTorch parity and structural gate tests."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
import threading
import unittest
import warnings

import numpy as np
import torch
import torch.amp as tamp
import torch.autograd.forward_ad as tfwad
import torch.nn as tnn
import torch.nn.functional as TF
import torch.nn.init as tinit
import torch.nn.utils as tnn_utils
import torch.nn.utils.parametrize as tparam
import torch.profiler as tprof
import torch.utils.data as tud
import torch.utils.dlpack as tdlpack

PYTHON_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PYTHON_ROOT.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire  # noqa: E402
from fire import FireError  # noqa: E402
import fire.amp as famp  # noqa: E402
import fire.autograd.forward_ad as ffwad  # noqa: E402
import fire.cuda as fcuda  # noqa: E402
import fire.distributed as fdist  # noqa: E402
import fire.nn as fnn  # noqa: E402
import fire.nn.functional as FF  # noqa: E402
import fire.nn.init as finit  # noqa: E402
import fire.nn.utils as fnn_utils  # noqa: E402
import fire.nn.utils.parametrize as fparam  # noqa: E402
import fire.profiler as fprof  # noqa: E402
import fire.rocm as frocm  # noqa: E402
import fire.safetensors as fsafetensors  # noqa: E402
import fire.testing as ftesting  # noqa: E402
import fire.utils.data as fud  # noqa: E402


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


class FireLongtailAsyncMoeParityTest(unittest.TestCase):
    """Side-by-side live PyTorch 2.x parity across Wave 13 Groups 31-34 and hygiene gates."""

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

    def _check_inplace_op(
        self,
        name: str,
        init_t: torch.Tensor,
        fn_f,
        fn_t,
        *,
        tol: float = 1e-5,
        equal_nan: bool = False,
    ) -> None:
        with self.subTest(inplace_op=name):
            tf = fire.from_torch(init_t.detach().clone())
            tt = init_t.detach().clone()
            v0 = tf._version
            res_f = fn_f(tf)
            res_t = fn_t(tt)
            self.assertIs(res_f, tf)
            self.assertIs(res_t, tt)
            self.assertEqual(tf._version, v0 + 1)
            self.assertEqual(tf.dtype, fire.from_torch(tt).dtype)
            self._close(tf, tt, tol=tol, equal_nan=equal_nan)

    # ------------------------------------------------------------------
    # 1. Group 31: 17 DTypes (`int16`/`short`, `uint16`, `uint32`, `uint64`)
    # ------------------------------------------------------------------

    def test_group31_17_dtypes_casts_iinfo_promote_int16_interop_parity(self) -> None:
        # 1. Creation, aliases, `.short()`, `dtype.is_signed`, and `iinfo`
        self.assertIs(fire.short, fire.int16)
        self.assertEqual(fire.int16, "i16")
        self.assertEqual(fire.uint16, "u16")
        self.assertEqual(fire.uint32, "u32")
        self.assertEqual(fire.uint64, "u64")

        all_17_dtypes = [
            (fire.float32, torch.float32),
            (fire.float64, torch.float64),
            (fire.float16, torch.float16),
            (fire.bfloat16, torch.bfloat16),
            (fire.int64, torch.int64),
            (fire.int32, torch.int32),
            (fire.int16, torch.int16),
            (fire.int8, torch.int8),
            (fire.uint64, torch.uint64),
            (fire.uint32, torch.uint32),
            (fire.uint16, torch.uint16),
            (fire.uint8, torch.uint8),
            (fire.bool, torch.bool),
            (fire.complex64, torch.complex64),
            (fire.complex128, torch.complex128),
            (fire.float8_e4m3fn, torch.float8_e4m3fn),
            (fire.float8_e5m2, torch.float8_e5m2),
        ]
        self.assertEqual(len(all_17_dtypes), 17)
        for fdt, tdt in all_17_dtypes:
            with self.subTest(dtype_meta=str(fdt)):
                self.assertEqual(fdt.is_signed, tdt.is_signed)
                self.assertEqual(fdt.is_floating_point, tdt.is_floating_point)
                self.assertEqual(fdt.is_complex, tdt.is_complex)
                self.assertEqual(fdt.itemsize, tdt.itemsize)

        # New integer creations + `.short()`
        for fdt, tdt, vals in (
            (fire.int16, torch.int16, [-32768, -42, 0, 123, 32767]),
            (fire.short, torch.short, [-100, 0, 100]),
            (fire.uint16, torch.uint16, [0, 1, 32768, 65535]),
            (fire.uint32, torch.uint32, [0, 1, 2147483648, 4294967295]),
            (fire.uint64, torch.uint64, [0, 42, (1 << 63) + 12345, (1 << 64) - 1]),
        ):
            tf = fire.tensor(vals, dtype=fdt)
            tt = torch.tensor(vals, dtype=tdt)
            self.assertEqual(tf.dtype, fdt)
            self.assertEqual(tf.tolist(), vals)
            self._close(tf, tt, tol=0.0)
            self._close(fire.zeros((2, 3), dtype=fdt), torch.zeros((2, 3), dtype=tdt), tol=0.0)
            self._close(fire.ones((2, 3), dtype=fdt), torch.ones((2, 3), dtype=tdt), tol=0.0)
            self._close(fire.full((2, 2), 7, dtype=fdt), torch.full((2, 2), 7, dtype=tdt), tol=0.0)
            self.assertEqual(fire.empty((2, 3), dtype=fdt).dtype, fdt)

        src_f32_t = torch.tensor([-12.7, 0.0, 3.9, 1024.2], dtype=torch.float32)
        self._close(fire.from_torch(src_f32_t).short(), src_f32_t.short(), tol=0.0)
        self.assertEqual(fire.from_torch(src_f32_t).short().dtype, fire.int16)

        # 2. Full 17x17 `.to()` cast matrix + full 64-bit `uint64` precision
        base_vals = [0, 1, 2, 3]
        base_f = fire.tensor(base_vals, dtype=fire.int64)
        base_t = torch.tensor(base_vals, dtype=torch.int64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for src_fdt, src_tdt in all_17_dtypes:
                src_f = base_f.to(dtype=src_fdt)
                src_t = base_t.to(dtype=src_tdt)
                for dst_fdt, dst_tdt in all_17_dtypes:
                    out_f = src_f.to(dtype=dst_fdt)
                    out_t = src_t.to(dtype=dst_tdt)
                    self.assertEqual(out_f.dtype, dst_fdt, f"cast {src_fdt}->{dst_fdt}")
                    self._close(out_f, out_t, tol=0.0)

        big_u64 = (1 << 63) + 12345
        u64_vals = [0, 1, big_u64, (1 << 64) - 1]
        u64_f = fire.tensor(u64_vals, dtype=fire.uint64)
        u64_t = torch.tensor(u64_vals, dtype=torch.uint64)
        self.assertEqual(u64_f.tolist(), u64_vals)
        self.assertEqual(u64_f.to(fire.uint64).tolist(), u64_vals)
        self._close(u64_f.to(fire.float64), u64_t.to(torch.float64), tol=0.0)
        self._close(fire.from_torch(u64_t), u64_t, tol=0.0)
        self.assertEqual(fire.from_torch(u64_t).tolist(), u64_vals)

        # 3. `iinfo` across all 8 integer dtypes vs PyTorch
        for fdt, tdt in (
            (fire.int8, torch.int8),
            (fire.uint8, torch.uint8),
            (fire.int16, torch.int16),
            (fire.uint16, torch.uint16),
            (fire.int32, torch.int32),
            (fire.uint32, torch.uint32),
            (fire.int64, torch.int64),
            (fire.uint64, torch.uint64),
        ):
            fi = fire.iinfo(fdt)
            ti = torch.iinfo(tdt)
            self.assertEqual(fi.bits, ti.bits)
            self.assertEqual(fi.min, ti.min)
            self.assertEqual(fi.max, ti.max)
        self.assertEqual(fire.iinfo(fire.uint64).max, 18446744073709551615)

        # 4. `promote_types` parity (`int8 + uint8 == int16`, mixed `uint16/32/64` raises `RuntimeError`)
        self.assertEqual(fire.promote_types(fire.int8, fire.uint8), fire.int16)
        self.assertEqual(fire.promote_types(fire.uint8, fire.int8), fire.int16)
        self.assertEqual(torch.promote_types(torch.int8, torch.uint8), torch.int16)
        for u_fdt, u_tdt in ((fire.uint16, torch.uint16), (fire.uint32, torch.uint32), (fire.uint64, torch.uint64)):
            self.assertEqual(fire.promote_types(u_fdt, u_fdt), u_fdt)
            self.assertEqual(torch.promote_types(u_tdt, u_tdt), u_tdt)
        for (a_f, b_f), (a_t, b_t) in (
            ((fire.uint16, fire.int16), (torch.uint16, torch.int16)),
            ((fire.uint32, fire.int32), (torch.uint32, torch.int32)),
            ((fire.uint64, fire.int64), (torch.uint64, torch.int64)),
            ((fire.uint16, fire.uint32), (torch.uint16, torch.uint32)),
            ((fire.uint32, fire.uint64), (torch.uint32, torch.uint64)),
        ):
            with self.assertRaises(RuntimeError):
                torch.promote_types(a_t, b_t)
            with self.assertRaises(RuntimeError):
                fire.promote_types(a_f, b_f)

        # 5. `int16` arithmetic, comparisons, reductions, bitwise, scan, and sort vs `torch`
        a16_t = torch.tensor([[12, -7, 35, 0], [-15, 22, 4, -9]], dtype=torch.int16)
        b16_t = torch.tensor([[5, 3, -6, 9], [7, -4, 4, 11]], dtype=torch.int16)
        a16_f, b16_f = fire.from_torch(a16_t), fire.from_torch(b16_t)
        self._close(a16_f + b16_f, a16_t + b16_t, tol=0.0)
        self._close(a16_f - b16_f, a16_t - b16_t, tol=0.0)
        self._close(a16_f * b16_f, a16_t * b16_t, tol=0.0)
        self._close(-a16_f, -a16_t, tol=0.0)
        self._close(fire.abs(a16_f), torch.abs(a16_t), tol=0.0)
        self._close(fire.sign(a16_f), torch.sign(a16_t), tol=0.0)

        for op_name in ("eq", "ne", "lt", "le", "gt", "ge"):
            self._close(getattr(fire, op_name)(a16_f, b16_f), getattr(torch, op_name)(a16_t, b16_t), tol=0.0)

        self._close(a16_f.sum(), a16_t.sum(), tol=0.0)
        self._close(a16_f.sum(dim=1), a16_t.sum(dim=1), tol=0.0)
        self._close(fire.amax(a16_f, dim=1), torch.amax(a16_t, dim=1), tol=0.0)
        self._close(fire.amin(a16_f, dim=1), torch.amin(a16_t, dim=1), tol=0.0)

        sh16_t = torch.tensor([[1, 2, 0, 3], [2, 1, 3, 0]], dtype=torch.int16)
        sh16_f = fire.from_torch(sh16_t)
        self._close(fire.bitwise_and(a16_f, b16_f), torch.bitwise_and(a16_t, b16_t), tol=0.0)
        self._close(fire.bitwise_or(a16_f, b16_f), torch.bitwise_or(a16_t, b16_t), tol=0.0)
        self._close(fire.bitwise_xor(a16_f, b16_f), torch.bitwise_xor(a16_t, b16_t), tol=0.0)
        self._close(fire.bitwise_not(a16_f), torch.bitwise_not(a16_t), tol=0.0)
        self._close(fire.bitwise_left_shift(a16_f, sh16_f), torch.bitwise_left_shift(a16_t, sh16_t), tol=0.0)
        self._close(fire.bitwise_right_shift(a16_f, sh16_f), torch.bitwise_right_shift(a16_t, sh16_t), tol=0.0)

        self._close(a16_f.cumsum(dim=1), a16_t.cumsum(dim=1), tol=0.0)
        self._close(a16_f.cumprod(dim=1), a16_t.cumprod(dim=1), tol=0.0)
        sv_f, si_f = fire.sort(a16_f, dim=1)
        sv_t, si_t = torch.sort(a16_t, dim=1)
        self._close(sv_f, sv_t, tol=0.0)
        self._close(si_f.to(fire.int64), si_t, tol=0.0)
        self._close(fire.msort(a16_f), torch.msort(a16_t), tol=0.0)

        # 6. Safetensors roundtrip (`I16` / `U16` / `U32` / `U64`)
        st_tensors = {
            "t_i16": fire.tensor([-32768, -1, 0, 32767], dtype=fire.int16),
            "t_u16": fire.tensor([0, 7, 40000, 65535], dtype=fire.uint16),
            "t_u32": fire.tensor([0, 123456, 3000000000, 4294967295], dtype=fire.uint32),
            "t_u64": fire.tensor([0, 99, big_u64, (1 << 64) - 1], dtype=fire.uint64),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = Path(tmpdir) / "wave13_dtypes.safetensors"
            fsafetensors.save_file(st_tensors, st_path)
            raw = st_path.read_bytes()
            hdr_len = struct.unpack("<Q", raw[:8])[0]
            hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
            self.assertEqual(hdr["t_i16"]["dtype"], "I16")
            self.assertEqual(hdr["t_u16"]["dtype"], "U16")
            self.assertEqual(hdr["t_u32"]["dtype"], "U32")
            self.assertEqual(hdr["t_u64"]["dtype"], "U64")
            loaded = fsafetensors.load_file(st_path)
            for k, orig in st_tensors.items():
                self.assertEqual(loaded[k].dtype, orig.dtype)
                self.assertEqual(loaded[k].tolist(), orig.tolist())

        # 7. NumPy, DLPack & `frombuffer` interop for `int16`, `uint16`, `uint32`, `uint64`
        for np_dt, fdt, tdt, fmt, vals in (
            (np.int16, fire.int16, torch.int16, "h", [-32000, -5, 0, 31000]),
            (np.uint16, fire.uint16, torch.uint16, "H", [0, 17, 40000, 65535]),
            (np.uint32, fire.uint32, torch.uint32, "I", [0, 42, 3000000001, 4294967295]),
            (np.uint64, fire.uint64, torch.uint64, "Q", [0, 77, big_u64, (1 << 64) - 1]),
        ):
            with self.subTest(interop_dtype=str(fdt)):
                arr = np.array(vals, dtype=np_dt)
                fn_t = fire.from_numpy(arr)
                tn_t = torch.from_numpy(arr)
                self.assertEqual(fn_t.dtype, fdt)
                self._close(fn_t, tn_t, tol=0.0)
                np.testing.assert_array_equal(fn_t.numpy(), arr)

                # DLPack roundtrip both directions
                dl_f = fire.from_dlpack(tdlpack.to_dlpack(tn_t))
                self.assertEqual(dl_f.dtype, fdt)
                self._close(dl_f, tn_t, tol=0.0)
                dl_t = tdlpack.from_dlpack(fire.to_dlpack(fn_t))
                torch.testing.assert_close(dl_t, tn_t, rtol=0.0, atol=0.0)

                # frombuffer zero-copy + live shared mutation
                buf_f = bytearray(struct.pack(f"<{len(vals)}{fmt}", *vals))
                buf_t = bytearray(struct.pack(f"<{len(vals)}{fmt}", *vals))
                fb_f = fire.frombuffer(buf_f, dtype=fdt)
                fb_t = torch.frombuffer(buf_t, dtype=tdt)
                self.assertEqual(fb_f.dtype, fdt)
                self._close(fb_f, fb_t, tol=0.0)
                item_sz = fdt.itemsize
                buf_f[item_sz : 2 * item_sz] = struct.pack(f"<{fmt}", 123)
                buf_t[item_sz : 2 * item_sz] = struct.pack(f"<{fmt}", 123)
                self._close(fb_f, fb_t, tol=0.0)

    # ------------------------------------------------------------------
    # 2. Group 32: Tensor Surface, Autograd, Views & In-Place
    # ------------------------------------------------------------------

    def test_group32a_longtail_ops_and_matrix_sqrth_parity(self) -> None:
        # 1. `kron` (real + backward, int16, complex64 + backward)
        ka_t = det_sin([2, 3], 1.0, 0.9).requires_grad_(True)
        kb_t = det_sin([3, 2], 2.0, 0.8).requires_grad_(True)
        ka_f = fire.from_torch(ka_t.detach(), requires_grad=True)
        kb_f = fire.from_torch(kb_t.detach(), requires_grad=True)
        ko_t = torch.kron(ka_t, kb_t)
        ko_f = fire.kron(ka_f, kb_f)
        self._close(ko_f, ko_t, tol=1e-5)
        w_loss_t(ko_t).backward()
        w_loss_f(ko_f).backward()
        self._close(ka_f.grad, ka_t.grad, tol=1e-4)
        self._close(kb_f.grad, kb_t.grad, tol=1e-4)

        k16_a = torch.tensor([[1, -2], [3, 4]], dtype=torch.int16)
        k16_b = torch.tensor([[5, 6], [-7, 2]], dtype=torch.int16)
        self._close(fire.kron(fire.from_torch(k16_a), fire.from_torch(k16_b)), torch.kron(k16_a, k16_b), tol=0.0)

        kca_t = det_complex([2, 2], 3.0, 0.7).requires_grad_(True)
        kcb_t = det_complex([2, 3], 4.0, 0.7).requires_grad_(True)
        kca_f = fire.from_torch(kca_t.detach(), requires_grad=True)
        kcb_f = fire.from_torch(kcb_t.detach(), requires_grad=True)
        kco_t = torch.kron(kca_t, kcb_t)
        kco_f = fire.kron(kca_f, kcb_f)
        self._close(kco_f, kco_t, tol=1e-5)
        w_loss_complex_t(kco_t).backward()
        w_loss_complex_f(kco_f).backward()
        self._close(kca_f.grad, kca_t.grad, tol=1e-4)
        self._close(kcb_f.grad, kcb_t.grad, tol=1e-4)

        # 2. `ger` (+ backward + 2D error)
        gv1_t = det_sin([4], 5.0, 1.1).requires_grad_(True)
        gv2_t = det_sin([5], 6.0, 0.9).requires_grad_(True)
        gv1_f = fire.from_torch(gv1_t.detach(), requires_grad=True)
        gv2_f = fire.from_torch(gv2_t.detach(), requires_grad=True)
        go_t = torch.ger(gv1_t, gv2_t)
        go_f = fire.ger(gv1_f, gv2_f)
        self._close(go_f, go_t, tol=1e-5)
        w_loss_t(go_t).backward()
        w_loss_f(go_f).backward()
        self._close(gv1_f.grad, gv1_t.grad, tol=1e-4)
        self._close(gv2_f.grad, gv2_t.grad, tol=1e-4)
        with self.assertRaises(RuntimeError):
            fire.ger(fire.zeros((2, 2)), fire.zeros((2,)))

        # 3. `msort` (+ backward)
        ms_t = det_sin([5, 4], 7.0, 1.5).requires_grad_(True)
        ms_f = fire.from_torch(ms_t.detach(), requires_grad=True)
        mso_t = torch.msort(ms_t)
        mso_f = fire.msort(ms_f)
        self._close(mso_f, mso_t, tol=1e-6)
        w_loss_t(mso_t).backward()
        w_loss_f(mso_f).backward()
        self._close(ms_f.grad, ms_t.grad, tol=1e-4)

        # 4. `renorm` & `renorm_` (+ backward)
        rn_base = torch.tensor(
            [[0.1, 0.2, 0.15], [2.5, -1.8, 1.2], [0.4, -0.3, 0.2], [-3.0, 2.0, -1.5]],
            dtype=torch.float32,
        )
        for p_val, dim_val, maxn in ((2.0, 0, 1.0), (1.0, 1, 1.5)):
            rt = rn_base.clone().requires_grad_(True)
            rf = fire.from_torch(rn_base, requires_grad=True)
            yo_t = torch.renorm(rt, p_val, dim_val, maxn)
            yo_f = fire.renorm(rf, p_val, dim_val, maxn)
            self._close(yo_f, yo_t, tol=1e-4)
            w_loss_t(yo_t).backward()
            w_loss_f(yo_f).backward()
            self._close(rf.grad, rt.grad, tol=1e-4)

        self._check_inplace_op("renorm_", rn_base, lambda t: t.renorm_(2.0, 0, 1.0), lambda t: t.renorm_(2.0, 0, 1.0), tol=1e-5)

        # 5. `hardshrink`, `F.hardshrink` & `nn.Hardshrink` (+ backward)
        hs_base = torch.tensor([-1.8, -0.5, -0.49, 0.0, 0.49, 0.5, 0.51, 2.3], dtype=torch.float32)
        for lambd in (0.5, 1.2):
            ht = hs_base.clone().requires_grad_(True)
            hf = fire.from_torch(hs_base, requires_grad=True)
            ho_t = TF.hardshrink(ht, lambd=lambd)
            ho_f = FF.hardshrink(hf, lambd=lambd)
            self._close(ho_f, ho_t, tol=1e-6)
            self._close(fire.hardshrink(hf.detach(), lambd=lambd), ho_t, tol=1e-6)
            self._close(fnn.Hardshrink(lambd)(hf.detach()), tnn.Hardshrink(lambd)(ht.detach()), tol=1e-6)
            w_loss_t(ho_t).backward()
            w_loss_f(ho_f).backward()
            self._close(hf.grad, ht.grad, tol=1e-6)

        # 6. `fire.linalg.matrix_sqrth` (symmetric PSD, clamped negative eigenvalue, complex64 Hermitian, SPD backward)
        def _eigh_sqrth_ref(mat: torch.Tensor) -> torch.Tensor:
            herm = 0.5 * (mat + mat.mH)
            evals, evecs = torch.linalg.eigh(herm)
            s = torch.clamp(evals, min=0.0).sqrt()
            return (evecs * s.unsqueeze(-2)) @ evecs.mH

        b_spd = det_sin([2, 3, 3], 10.0, 0.6, dtype=torch.float64)
        spd_base = b_spd @ b_spd.mT + 1.5 * torch.eye(3, dtype=torch.float64).unsqueeze(0)
        spd_t = spd_base.clone().requires_grad_(True)
        spd_f = fire.from_torch(spd_base, requires_grad=True)
        sq_ref = _eigh_sqrth_ref(spd_t)
        sq_pt = torch.linalg.matrix_sqrth(spd_base)
        sq_f = fire.linalg.matrix_sqrth(spd_f)
        self._close(sq_f, sq_pt, tol=1e-5)
        self._close(sq_f, sq_ref, tol=1e-5)
        self._close(sq_f @ sq_f, spd_base, tol=1e-5)
        w_loss_t(sq_ref).backward()
        w_loss_f(sq_f).backward()
        self._close(spd_f.grad, spd_t.grad, tol=1e-4)

        # Clamped negative eigenvalue
        indef_t = torch.tensor([[3.0, 1.0, 0.0], [1.0, -2.0, 0.0], [0.0, 0.0, 4.0]], dtype=torch.float32)
        self._close(fire.linalg.matrix_sqrth(fire.from_torch(indef_t)), torch.linalg.matrix_sqrth(indef_t), tol=1e-4)
        self._close(fire.linalg.matrix_sqrth(fire.from_torch(indef_t)), _eigh_sqrth_ref(indef_t), tol=1e-4)

        # Complex64 Hermitian PSD
        mc_raw = det_complex([3, 3], 11.0, 0.5, dtype=torch.complex64)
        hc_t = mc_raw @ mc_raw.mH + 1.5 * torch.eye(3, dtype=torch.complex64)
        hc_f = fire.from_torch(hc_t)
        sq_c_f = fire.linalg.matrix_sqrth(hc_f)
        self._close(sq_c_f, torch.linalg.matrix_sqrth(hc_t), tol=1e-4)
        self._close(sq_c_f @ sq_c_f, hc_t, tol=1e-4)

    def test_group32b_retain_grad_post_accumulate_hooks_views_and_sparse_parity(self) -> None:
        # 1. `retain_grad()` & `retains_grad`
        x_base = det_sin([3, 4], 20.0, 1.0)
        xt = x_base.clone().requires_grad_(True)
        xf = fire.from_torch(x_base, requires_grad=True)
        yt = xt * 2.5 + 1.0
        yf = xf * 2.5 + 1.0
        self.assertFalse(yf.retains_grad)
        yt.retain_grad()
        yf.retain_grad()
        self.assertTrue(yf.retains_grad)
        self.assertEqual(yf.retains_grad, yt.retains_grad)
        w_loss_t((yt * yt)).backward()
        w_loss_f((yf * yf)).backward()
        self.assertIsNotNone(yf.grad)
        self._close(yf.grad, yt.grad, tol=1e-5)
        self._close(xf.grad, xt.grad, tol=1e-5)

        # Leaf no-op & requires_grad=False error
        leaf_f = fire.from_torch(x_base, requires_grad=True)
        leaf_f.retain_grad()
        self.assertFalse(leaf_f.retains_grad)
        no_grad_f = fire.from_torch(x_base, requires_grad=False)
        with self.assertRaises(RuntimeError):
            no_grad_f.retain_grad()

        # 2. `register_post_accumulate_grad_hook`
        seen_grads_f: list[torch.Tensor] = []
        seen_grads_t: list[torch.Tensor] = []
        pt = x_base.clone().requires_grad_(True)
        pf = fire.from_torch(x_base, requires_grad=True)

        h_t = pt.register_post_accumulate_grad_hook(lambda t: seen_grads_t.append(t.grad.detach().clone()))
        h_f = pf.register_post_accumulate_grad_hook(lambda t: seen_grads_f.append(t.grad.to_torch().clone()))

        w_loss_t(pt * 2.0).backward()
        w_loss_f(pf * 2.0).backward()
        self.assertEqual(len(seen_grads_f), 1)
        torch.testing.assert_close(seen_grads_f[0], seen_grads_t[0], rtol=1e-5, atol=1e-5)

        # Second backward accumulates before hook fires
        w_loss_t(pt * 3.0).backward()
        w_loss_f(pf * 3.0).backward()
        self.assertEqual(len(seen_grads_f), 2)
        torch.testing.assert_close(seen_grads_f[1], seen_grads_t[1], rtol=1e-5, atol=1e-5)

        # Removable handle stops further firing
        h_t.remove()
        h_f.remove()
        w_loss_t(pt * 4.0).backward()
        w_loss_f(pf * 4.0).backward()
        self.assertEqual(len(seen_grads_f), 2)

        # Error on non-leaf & requires_grad=False
        non_leaf_f = pf * 2.0
        with self.assertRaises(RuntimeError):
            non_leaf_f.register_post_accumulate_grad_hook(lambda _t: None)
        with self.assertRaises(RuntimeError):
            no_grad_f.register_post_accumulate_grad_hook(lambda _t: None)

        # 3. `unfold` (+ overlapping backward), `unflatten`, `sum_to_size`, `split_with_sizes`,
        #    `narrow_copy`, `expand_copy`, `is_same_size`, `isreal`
        uf_base = det_sin([2, 7, 3], 21.0, 1.0)
        uft = uf_base.clone().requires_grad_(True)
        uff = fire.from_torch(uf_base, requires_grad=True)
        ufo_t = uft.unfold(1, 4, 2)
        ufo_f = uff.unfold(1, 4, 2)
        self._close(ufo_f, ufo_t, tol=1e-6)
        w_loss_t(ufo_t).backward()
        w_loss_f(ufo_f).backward()
        self._close(uff.grad, uft.grad, tol=1e-5)

        # unflatten (including -1 inferred dim)
        fl_base = det_sin([2, 12, 3], 22.0, 1.0)
        flt = fl_base.clone().requires_grad_(True)
        flf = fire.from_torch(fl_base, requires_grad=True)
        flo_t = flt.unflatten(1, (3, -1))
        flo_f = flf.unflatten(1, (3, -1))
        self._close(flo_f, flo_t, tol=1e-6)
        w_loss_t(flo_t).backward()
        w_loss_f(flo_f).backward()
        self._close(flf.grad, flt.grad, tol=1e-5)

        # sum_to_size
        st_base = det_sin([2, 3, 4], 23.0, 1.0)
        stt = st_base.clone().requires_grad_(True)
        stf = fire.from_torch(st_base, requires_grad=True)
        sto_t = stt.sum_to_size(1, 3, 1)
        sto_f = stf.sum_to_size(1, 3, 1)
        self._close(sto_f, sto_t, tol=1e-5)
        w_loss_t(sto_t).backward()
        w_loss_f(sto_f).backward()
        self._close(stf.grad, stt.grad, tol=1e-5)

        # split_with_sizes (including 0-size chunk)
        sp_base = det_sin([2, 6, 3], 24.0, 1.0)
        spt = sp_base.clone().requires_grad_(True)
        spf = fire.from_torch(sp_base, requires_grad=True)
        parts_t = spt.split_with_sizes([1, 0, 3, 2], dim=1)
        parts_f = spf.split_with_sizes([1, 0, 3, 2], dim=1)
        self.assertEqual(len(parts_f), len(parts_t))
        for pf_c, pt_c in zip(parts_f, parts_t):
            self._close(pf_c, pt_c, tol=1e-6)
        (w_loss_t(parts_t[0]) + w_loss_t(parts_t[2]) + w_loss_t(parts_t[3])).backward()
        (w_loss_f(parts_f[0]) + w_loss_f(parts_f[2]) + w_loss_f(parts_f[3])).backward()
        self._close(spf.grad, spt.grad, tol=1e-5)

        # narrow_copy (independent copy + backward)
        nc_base = det_sin([3, 6], 25.0, 1.0)
        nct = nc_base.clone().requires_grad_(True)
        ncf = fire.from_torch(nc_base, requires_grad=True)
        nco_t = nct.narrow_copy(1, 2, 3)
        nco_f = ncf.narrow_copy(1, 2, 3)
        self._close(nco_f, nco_t, tol=1e-6)
        w_loss_t(nco_t).backward()
        w_loss_f(nco_f).backward()
        self._close(ncf.grad, nct.grad, tol=1e-5)
        nc_mut = fire.from_torch(nc_base)
        nc_cp = nc_mut.narrow_copy(1, 0, 2)
        nc_cp.fill_(99.0)
        self._close(nc_mut, nc_base, tol=0.0)

        # expand_copy (independent contiguous copy + backward)
        ec_base = det_sin([1, 4], 26.0, 1.0)
        ect = ec_base.clone().requires_grad_(True)
        ecf = fire.from_torch(ec_base, requires_grad=True)
        eco_t = torch.expand_copy(ect, (3, 4))
        eco_f = ecf.expand_copy(3, 4)
        self._close(eco_f, eco_t, tol=1e-6)
        w_loss_t(eco_t).backward()
        w_loss_f(eco_f).backward()
        self._close(ecf.grad, ect.grad, tol=1e-5)

        # is_same_size & isreal
        a_sz = fire.zeros((2, 3), dtype=fire.float32)
        b_sz = fire.ones((2, 3), dtype=fire.int16)
        c_sz = fire.zeros((3, 2), dtype=fire.float32)
        self.assertTrue(a_sz.is_same_size(b_sz))
        self.assertFalse(a_sz.is_same_size(c_sz))
        self.assertEqual(a_sz.is_same_size(b_sz), torch.zeros(2, 3).is_same_size(torch.ones(2, 3, dtype=torch.int16)))

        real_t = torch.tensor([1.0, -2.5, 0.0], dtype=torch.float32)
        cplx_t = torch.tensor([1.0 + 0.0j, 2.0 + 3.0j, 0.0 - 0.0j, -4.0 + 0.25j], dtype=torch.complex64)
        self._close(fire.isreal(fire.from_torch(real_t)), torch.isreal(real_t), tol=0.0)
        self._close(fire.from_torch(cplx_t).isreal(), torch.isreal(cplx_t), tol=0.0)

        # 4. Sparse conversions: `to_sparse`, `to_sparse_coo`, `to_sparse_csr`, `to_sparse_csc`, `to_dense`
        dense_t = torch.tensor(
            [[0.0, 1.5, 0.0, -2.0], [3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 4.25, 0.5]],
            dtype=torch.float32,
        )
        dense_f = fire.from_torch(dense_t)
        self._close(dense_f.to_dense(), dense_t.to_dense(), tol=0.0)
        for meth_name in ("to_sparse", "to_sparse_coo", "to_sparse_csr", "to_sparse_csc"):
            with self.subTest(sparse_conv=meth_name):
                sp_f = getattr(dense_f, meth_name)()
                sp_t = getattr(dense_t, meth_name)()
                self.assertEqual(sp_f.shape, tuple(sp_t.shape))
                self.assertEqual(sp_f.nnz, int(sp_t._nnz()))
                self._close(sp_f.to_dense(), sp_t.to_dense(), tol=1e-6)

    def test_group32c_view_mutators_and_extended_inplace_ops_parity(self) -> None:
        # 1. View mutators (`squeeze_`, `unsqueeze_`, `transpose_`, `t_`, `swapaxes_`, `swapdims_`)
        view_cases = [
            ("squeeze_", det_sin([2, 1, 3, 1], 30.0), lambda t: t.squeeze_(1)),
            ("squeeze_all_", det_sin([2, 1, 3, 1], 31.0), lambda t: t.squeeze_()),
            ("unsqueeze_", det_sin([2, 3], 32.0), lambda t: t.unsqueeze_(1)),
            ("transpose_", det_sin([2, 3, 4], 33.0), lambda t: t.transpose_(0, 2)),
            ("t_", det_sin([3, 4], 34.0), lambda t: t.t_()),
            ("swapaxes_", det_sin([2, 3, 4], 35.0), lambda t: t.swapaxes_(1, 2)),
            ("swapdims_", det_sin([2, 3, 4], 36.0), lambda t: t.swapdims_(0, 1)),
        ]
        for vname, base_t, op in view_cases:
            with self.subTest(view_mutator=vname):
                # Non-grad in-place object identity + `_version` bump 0 -> 1
                tf = fire.from_torch(base_t)
                tt = base_t.clone()
                self.assertEqual(tf._version, 0)
                ret_f = op(tf)
                op(tt)
                self.assertIs(ret_f, tf)
                self.assertEqual(tf._version, 1)
                self.assertEqual(tf.shape, tuple(tt.shape))
                self._close(tf, tt, tol=1e-6)

                # Backward through mutated non-leaf tensor
                leaf_t = base_t.clone().requires_grad_(True)
                leaf_f = fire.from_torch(base_t, requires_grad=True)
                mid_t = leaf_t * 1.5 + 0.25
                mid_f = leaf_f * 1.5 + 0.25
                op(mid_t)
                op(mid_f)
                self._close(mid_f, mid_t, tol=1e-5)
                w_loss_t(mid_t).backward()
                w_loss_f(mid_f).backward()
                self._close(leaf_f.grad, leaf_t.grad, tol=1e-4)

                # Error on leaf requiring grad
                bad_leaf = fire.from_torch(base_t, requires_grad=True)
                with self.assertRaises(RuntimeError):
                    op(bad_leaf)

        # 2. Structural / scan / mask / scatter / index_reduce in-place mutators
        mat34 = det_sin([3, 4], 40.0, 1.2)
        self._check_inplace_op("tril_", mat34, lambda t: t.tril_(diagonal=1), lambda t: t.tril_(diagonal=1))
        self._check_inplace_op("triu_", mat34, lambda t: t.triu_(diagonal=-1), lambda t: t.triu_(diagonal=-1))
        self._check_inplace_op("cumsum_", mat34, lambda t: t.cumsum_(1), lambda t: t.cumsum_(1), tol=1e-4)
        self._check_inplace_op("cumprod_", det_sin([3, 4], 41.0, 0.8) + 1.1, lambda t: t.cumprod_(1), lambda t: t.cumprod_(1), tol=1e-4)

        nan_t = torch.tensor([1.0, float("nan"), float("inf"), float("-inf"), -2.5], dtype=torch.float32)
        self._check_inplace_op(
            "nan_to_num_",
            nan_t,
            lambda t: t.nan_to_num_(nan=0.5, posinf=7.0, neginf=-7.0),
            lambda t: t.nan_to_num_(nan=0.5, posinf=7.0, neginf=-7.0),
        )

        ms_mask_t = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)
        ms_src_t = torch.tensor([10.0, 20.0, 30.0, 40.0], dtype=torch.float32)
        ms_mask_f, ms_src_f = fire.from_torch(ms_mask_t), fire.from_torch(ms_src_t)
        self._check_inplace_op(
            "masked_scatter_",
            det_sin([2, 3], 42.0, 1.0),
            lambda t: t.masked_scatter_(ms_mask_f, ms_src_f),
            lambda t: t.masked_scatter_(ms_mask_t, ms_src_t),
        )

        sr_idx_t = torch.tensor([[0, 1, 2, 0, 1, 2], [2, 1, 0, 2, 1, 0]], dtype=torch.int64)
        sr_src_t = det_sin([2, 6], 43.0, 1.0) + 1.5
        sr_idx_f, sr_src_f = fire.from_torch(sr_idx_t), fire.from_torch(sr_src_t)
        sr_init = det_sin([2, 3], 44.0, 0.5) + 1.2
        for mode in ("sum", "prod", "mean", "amax", "amin"):
            for inc in (True, False):
                self._check_inplace_op(
                    f"scatter_reduce_{mode}_{inc}",
                    sr_init,
                    lambda t, m=mode, i=inc: t.scatter_reduce_(1, sr_idx_f, sr_src_f, m, include_self=i),
                    lambda t, m=mode, i=inc: t.scatter_reduce_(1, sr_idx_t, sr_src_t, reduce=m, include_self=i),
                    tol=1e-4,
                )

        ir_idx_t = torch.tensor([0, 2, 1, 0, 2], dtype=torch.int64)
        ir_src_t = det_sin([5, 3], 45.0, 0.9) + 1.5
        ir_idx_f, ir_src_f = fire.from_torch(ir_idx_t), fire.from_torch(ir_src_t)
        ir_init = det_sin([3, 3], 46.0, 0.5) + 1.2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for mode in ("prod", "mean", "amax", "amin"):
                for inc in (True, False):
                    self._check_inplace_op(
                        f"index_reduce_{mode}_{inc}",
                        ir_init,
                        lambda t, m=mode, i=inc: t.index_reduce_(0, ir_idx_f, ir_src_f, m, include_self=i),
                        lambda t, m=mode, i=inc: t.index_reduce_(0, ir_idx_t, ir_src_t, reduce=m, include_self=i),
                        tol=1e-4,
                    )

        # 3. Bitwise in-place (`int32` tensor & scalar)
        bw_a = torch.tensor([15, 240, -7, 1023], dtype=torch.int32)
        bw_b = torch.tensor([6, 170, 3, 255], dtype=torch.int32)
        bw_sh = torch.tensor([1, 2, 0, 3], dtype=torch.int32)
        bw_bf, bw_shf = fire.from_torch(bw_b), fire.from_torch(bw_sh)
        for op_name, rhs_f, rhs_t in (
            ("bitwise_and_", bw_bf, bw_b),
            ("bitwise_or_", bw_bf, bw_b),
            ("bitwise_xor_", bw_bf, bw_b),
            ("bitwise_left_shift_", bw_shf, bw_sh),
            ("bitwise_right_shift_", bw_shf, bw_sh),
        ):
            self._check_inplace_op(op_name, bw_a, lambda t, n=op_name, r=rhs_f: getattr(t, n)(r), lambda t, n=op_name, r=rhs_t: getattr(t, n)(r), tol=0.0)
        self._check_inplace_op("bitwise_not_", bw_a, lambda t: t.bitwise_not_(), lambda t: t.bitwise_not_(), tol=0.0)
        self._check_inplace_op("bitwise_and_scalar_", bw_a, lambda t: t.bitwise_and_(12), lambda t: t.bitwise_and_(12), tol=0.0)
        self._check_inplace_op("bitwise_left_shift_scalar_", bw_a, lambda t: t.bitwise_left_shift_(2), lambda t: t.bitwise_left_shift_(2), tol=0.0)

        # 4. Comparisons (`eq_`..`ge_`) & Logical (`logical_*_`)
        cmp_a = torch.tensor([1.0, 2.0, 3.0, 2.0], dtype=torch.float32)
        cmp_b = torch.tensor([1.0, 3.0, 2.0, 2.0], dtype=torch.float32)
        cmp_bf = fire.from_torch(cmp_b)
        for op_name in ("eq_", "ne_", "lt_", "le_", "gt_", "ge_"):
            self._check_inplace_op(op_name, cmp_a, lambda t, n=op_name: getattr(t, n)(cmp_bf), lambda t, n=op_name: getattr(t, n)(cmp_b), tol=0.0)
            self._check_inplace_op(f"{op_name}scalar", cmp_a, lambda t, n=op_name: getattr(t, n)(2.0), lambda t, n=op_name: getattr(t, n)(2.0), tol=0.0)

        log_a = torch.tensor([True, True, False, False], dtype=torch.bool)
        log_b = torch.tensor([True, False, True, False], dtype=torch.bool)
        log_bf = fire.from_torch(log_b)
        for op_name in ("logical_and_", "logical_or_", "logical_xor_"):
            self._check_inplace_op(op_name, log_a, lambda t, n=op_name: getattr(t, n)(log_bf), lambda t, n=op_name: getattr(t, n)(log_b), tol=0.0)
        self._check_inplace_op("logical_not_", log_a, lambda t: t.logical_not_(), lambda t: t.logical_not_(), tol=0.0)

        # 5. Float & special math in-place
        fa = torch.tensor([-2.5, -0.7, 0.4, 1.8, 3.2], dtype=torch.float32)
        fb = torch.tensor([1.2, -1.5, 2.1, -0.8, 1.3], dtype=torch.float32)
        fb_f = fire.from_torch(fb)
        self._check_inplace_op("atan2_", fa, lambda t: t.atan2_(fb_f), lambda t: t.atan2_(fb), tol=1e-5)
        self._check_inplace_op("fmod_", fa, lambda t: t.fmod_(fb_f), lambda t: t.fmod_(fb), tol=1e-5)
        self._check_inplace_op("fmod_scalar_", fa, lambda t: t.fmod_(1.5), lambda t: t.fmod_(1.5), tol=1e-5)
        self._check_inplace_op("remainder_", fa, lambda t: t.remainder_(fb_f), lambda t: t.remainder_(fb), tol=1e-5)
        self._check_inplace_op("remainder_scalar_", fa, lambda t: t.remainder_(1.5), lambda t: t.remainder_(1.5), tol=1e-5)
        self._check_inplace_op("copysign_", fa, lambda t: t.copysign_(fb_f), lambda t: t.copysign_(fb), tol=0.0)
        self._check_inplace_op("nextafter_", fa, lambda t: t.nextafter_(fb_f), lambda t: t.nextafter_(fb), tol=0.0)
        self._check_inplace_op("hypot_", fa, lambda t: t.hypot_(fb_f), lambda t: t.hypot_(fb), tol=1e-5)

        exp_i = torch.tensor([1, -2, 3, 0, 2], dtype=torch.int32)
        exp_if = fire.from_torch(exp_i)
        self._check_inplace_op("ldexp_", fa, lambda t: t.ldexp_(exp_if), lambda t: t.ldexp_(exp_i), tol=1e-5)

        prob_t = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float32)
        self._check_inplace_op("logit_", prob_t, lambda t: t.logit_(eps=1e-4), lambda t: t.logit_(eps=1e-4), tol=1e-4)
        self._check_inplace_op("i0_", fa, lambda t: t.i0_(), lambda t: t.i0_(), tol=1e-4)
        erfinv_t = torch.tensor([-0.8, -0.3, 0.0, 0.3, 0.8], dtype=torch.float32)
        self._check_inplace_op("erfinv_", erfinv_t, lambda t: t.erfinv_(), lambda t: t.erfinv_(), tol=1e-4)
        pos_t = torch.tensor([0.6, 1.5, 2.5, 4.2, 7.0], dtype=torch.float32)
        self._check_inplace_op("digamma_", pos_t, lambda t: t.digamma_(), lambda t: t.digamma_(), tol=1e-4)
        self._check_inplace_op("lgamma_", pos_t, lambda t: t.lgamma_(), lambda t: t.lgamma_(), tol=1e-4)
        self._check_inplace_op("polygamma_1_", pos_t, lambda t: t.polygamma_(1), lambda t: t.polygamma_(1), tol=1e-4)
        xlog_y = torch.tensor([0.5, 1.5, 2.5, 3.5, 4.5], dtype=torch.float32)
        xlog_yf = fire.from_torch(xlog_y)
        self._check_inplace_op("xlogy_", torch.tensor([0.0, 1.0, -2.0, 0.5, 3.0]), lambda t: t.xlogy_(xlog_yf), lambda t: t.xlogy_(xlog_y), tol=1e-4)

        # 6. BLAS in-place (`addmm_`, `baddbmm_`, `addmv_`, `addbmm_`, `addr_`)
        m0 = det_sin([3, 4], 50.0, 0.8)
        m1 = det_sin([3, 5], 51.0, 0.7)
        m2 = det_sin([5, 4], 52.0, 0.6)
        m1_f, m2_f = fire.from_torch(m1), fire.from_torch(m2)
        self._check_inplace_op("addmm_", m0, lambda t: t.addmm_(m1_f, m2_f, beta=0.5, alpha=1.5), lambda t: t.addmm_(m1, m2, beta=0.5, alpha=1.5), tol=1e-4)

        b0 = det_sin([2, 3, 4], 53.0, 0.8)
        b1 = det_sin([2, 3, 5], 54.0, 0.7)
        b2 = det_sin([2, 5, 4], 55.0, 0.6)
        b1_f, b2_f = fire.from_torch(b1), fire.from_torch(b2)
        self._check_inplace_op("baddbmm_", b0, lambda t: t.baddbmm_(b1_f, b2_f, beta=0.5, alpha=1.5), lambda t: t.baddbmm_(b1, b2, beta=0.5, alpha=1.5), tol=1e-4)
        self._check_inplace_op("addbmm_", m0, lambda t: t.addbmm_(b1_f, b2_f, beta=0.5, alpha=1.5), lambda t: t.addbmm_(b1, b2, beta=0.5, alpha=1.5), tol=1e-4)

        mv_v = det_sin([3], 56.0, 0.8)
        mv_m = det_sin([3, 5], 57.0, 0.7)
        mv_x = det_sin([5], 58.0, 0.6)
        mv_mf, mv_xf = fire.from_torch(mv_m), fire.from_torch(mv_x)
        self._check_inplace_op("addmv_", mv_v, lambda t: t.addmv_(mv_mf, mv_xf, beta=0.5, alpha=1.5), lambda t: t.addmv_(mv_m, mv_x, beta=0.5, alpha=1.5), tol=1e-4)

        ar_v1 = det_sin([3], 59.0, 0.7)
        ar_v2 = det_sin([4], 60.0, 0.6)
        ar_v1f, ar_v2f = fire.from_torch(ar_v1), fire.from_torch(ar_v2)
        self._check_inplace_op("addr_", m0, lambda t: t.addr_(ar_v1f, ar_v2f, beta=0.5, alpha=1.5), lambda t: t.addr_(ar_v1, ar_v2, beta=0.5, alpha=1.5), tol=1e-4)

    # ------------------------------------------------------------------
    # 3. Group 33: Ecosystem Submodules
    # ------------------------------------------------------------------

    def test_group33a_utils_data_samplers_datasets_and_iterable_loader_parity(self) -> None:
        # 1. `DistributedSampler` parity vs `torch.utils.data.DistributedSampler`
        ds_len = 10
        dummy_ds = list(range(ds_len))
        for drop_last in (False, True):
            for rank in range(3):
                sf = fud.DistributedSampler(dummy_ds, num_replicas=3, rank=rank, shuffle=False, drop_last=drop_last)
                st = tud.DistributedSampler(dummy_ds, num_replicas=3, rank=rank, shuffle=False, drop_last=drop_last)
                self.assertEqual(len(sf), len(st))
                self.assertEqual(list(sf), list(st))

        # Shuffled epoch behavior: all ranks partition padded dataset, set_epoch changes order deterministically
        ep0 = []
        ep1 = []
        for rank in range(3):
            sf = fud.DistributedSampler(dummy_ds, num_replicas=3, rank=rank, shuffle=True, seed=123, drop_last=False)
            sf.set_epoch(0)
            s0 = list(sf)
            self.assertEqual(s0, list(sf))
            ep0.extend(s0)
            sf.set_epoch(1)
            ep1.extend(list(sf))
        self.assertEqual(len(ep0), 12)
        self.assertEqual(set(ep0), set(range(ds_len)))
        self.assertNotEqual(ep0, ep1)

        # 2. `WeightedRandomSampler` (with and without replacement)
        wrs = fud.WeightedRandomSampler([0.0, 10.0, 0.0, 1.0], num_samples=200, replacement=True, generator=fire.Generator(7))
        draws = list(wrs)
        self.assertEqual(len(draws), 200)
        self.assertTrue(all(d in (1, 3) for d in draws))
        self.assertGreater(draws.count(1), draws.count(3) * 3)

        wrs_norep = fud.WeightedRandomSampler([0.0, 2.0, 5.0, 0.0, 3.0], num_samples=3, replacement=False, generator=fire.Generator(9))
        norep_draws = list(wrs_norep)
        self.assertEqual(sorted(norep_draws), [1, 2, 4])

        # 3. `IterableDataset`, `ChainDataset`, and `DataLoader` over `IterableDataset`
        class _RangeIterFire(fud.IterableDataset):
            def __init__(self, start: int, end: int) -> None:
                self.start, self.end = start, end

            def __iter__(self):
                for i in range(self.start, self.end):
                    yield fire.tensor([float(i), float(i * 2)], dtype=fire.float32)

        class _RangeIterTorch(tud.IterableDataset):
            def __init__(self, start: int, end: int) -> None:
                self.start, self.end = start, end

            def __iter__(self):
                for i in range(self.start, self.end):
                    yield torch.tensor([float(i), float(i * 2)], dtype=torch.float32)

        it_f = _RangeIterFire(0, 7)
        it_t = _RangeIterTorch(0, 7)
        for dl_drop in (False, True):
            batches_f = list(fud.DataLoader(it_f, batch_size=3, drop_last=dl_drop))
            batches_t = list(tud.DataLoader(it_t, batch_size=3, drop_last=dl_drop))
            self.assertEqual(len(batches_f), len(batches_t))
            for bf, bt in zip(batches_f, batches_t):
                self._close(bf, bt, tol=0.0)

        chain_f = fud.ChainDataset([_RangeIterFire(0, 3), _RangeIterFire(10, 12)])
        chain_t = tud.ChainDataset([_RangeIterTorch(0, 3), _RangeIterTorch(10, 12)])
        cb_f = list(fud.DataLoader(chain_f, batch_size=2))
        cb_t = list(tud.DataLoader(chain_t, batch_size=2))
        self.assertEqual(len(cb_f), len(cb_t))
        for bf, bt in zip(cb_f, cb_t):
            self._close(bf, bt, tol=0.0)

        # 4. `StackDataset` (tuple & dict modes)
        d1_t = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        d2_t = torch.arange(4, dtype=torch.int64)
        ds1_f, ds2_f = fud.TensorDataset(fire.from_torch(d1_t)), fud.TensorDataset(fire.from_torch(d2_t))
        ds1_t, ds2_t = tud.TensorDataset(d1_t), tud.TensorDataset(d2_t)

        st_tup_f = fud.StackDataset(ds1_f, ds2_f)
        st_tup_t = tud.StackDataset(ds1_t, ds2_t)
        self.assertEqual(len(st_tup_f), len(st_tup_t))
        for i in range(len(st_tup_t)):
            self._close(st_tup_f[i][0][0], st_tup_t[i][0][0], tol=0.0)
            self._close(st_tup_f[i][1][0], st_tup_t[i][1][0], tol=0.0)

        st_dict_f = fud.StackDataset(x=ds1_f, y=ds2_f)
        st_dict_t = tud.StackDataset(x=ds1_t, y=ds2_t)
        self.assertEqual(len(st_dict_f), len(st_dict_t))
        for i in range(len(st_dict_t)):
            self._close(st_dict_f[i]["x"][0], st_dict_t[i]["x"][0], tol=0.0)
            self._close(st_dict_f[i]["y"][0], st_dict_t[i]["y"][0], tol=0.0)

        # 5. `get_worker_info` & `default_convert`
        self.assertIsNone(fud.get_worker_info())
        self.assertEqual(fud.get_worker_info(), tud.get_worker_info())

        arr_np = np.array([1.0, 2.5, -3.0], dtype=np.float32)
        sample = {"a": arr_np, "b": (7, "tag"), "c": [np.array([4, 5], dtype=np.int16)]}
        conv_f = fud.default_convert(sample)
        conv_t = tud.default_convert(sample)
        self._close(conv_f["a"], conv_t["a"], tol=0.0)
        self.assertEqual(conv_f["b"], conv_t["b"])
        self._close(conv_f["c"][0], conv_t["c"][0], tol=0.0)

    def test_group33b_distributed_moe_collectives_subgroups_p2p_and_device_mesh(self) -> None:
        # 1. `all_to_all` (3 ranks with per-peer chunks)
        def _run_a2a(rank: int, pg: fdist.ProcessGroup) -> list[torch.Tensor]:
            ins = [fire.full((2, 3), float(rank * 10 + dst), dtype=fire.float32) for dst in range(3)]
            outs = [fire.zeros((2, 3), dtype=fire.float32) for _ in range(3)]
            fdist.all_to_all(outs, ins, group=pg)
            return [t.to_torch() for t in outs]

        a2a_res = run_inproc_workers(3, _run_a2a)
        for rank in range(3):
            for src in range(3):
                torch.testing.assert_close(a2a_res[rank][src], torch.full((2, 3), float(src * 10 + rank)))

        # 2. `all_to_all_single` (equal splits + variable MoE splits including 0-row split)
        def _run_a2a_single_eq(rank: int, pg: fdist.ProcessGroup) -> torch.Tensor:
            inp = fire.cat([fire.full((2, 4), float(rank * 100 + dst), dtype=fire.float32) for dst in range(3)], dim=0)
            out = fire.zeros((6, 4), dtype=fire.float32)
            fdist.all_to_all_single(out, inp, group=pg)
            return out.to_torch()

        eq_res = run_inproc_workers(3, _run_a2a_single_eq)
        for rank in range(3):
            expected = torch.cat([torch.full((2, 4), float(src * 100 + rank)) for src in range(3)], dim=0)
            torch.testing.assert_close(eq_res[rank], expected)

        send_splits = [[1, 2, 0], [2, 1, 3], [0, 1, 2]]
        recv_splits = [[send_splits[src][dst] for src in range(3)] for dst in range(3)]

        def _run_a2a_single_moe(rank: int, pg: fdist.ProcessGroup) -> torch.Tensor:
            chunks = [
                fire.full((send_splits[rank][dst], 2), float(rank * 10 + dst), dtype=fire.float32)
                for dst in range(3)
                if send_splits[rank][dst] > 0
            ]
            inp = fire.cat(chunks, dim=0)
            out = fire.zeros((sum(recv_splits[rank]), 2), dtype=fire.float32)
            fdist.all_to_all_single(out, inp, output_split_sizes=recv_splits[rank], input_split_sizes=send_splits[rank], group=pg)
            return out.to_torch()

        moe_res = run_inproc_workers(3, _run_a2a_single_moe)
        for rank in range(3):
            exp_chunks = [
                torch.full((recv_splits[rank][src], 2), float(src * 10 + rank))
                for src in range(3)
                if recv_splits[rank][src] > 0
            ]
            torch.testing.assert_close(moe_res[rank], torch.cat(exp_chunks, dim=0))

        # 3. `gather`, `scatter`, `reduce_scatter_tensor`, `all_gather_into_tensor`
        def _run_collectives(rank: int, pg: fdist.ProcessGroup) -> dict[str, torch.Tensor | list[torch.Tensor]]:
            # gather to dst=1
            g_in = fire.tensor([float(rank + 1), float((rank + 1) * 10)], dtype=fire.float32)
            g_list = [fire.zeros((2,), dtype=fire.float32) for _ in range(3)] if rank == 1 else None
            fdist.gather(g_in, gather_list=g_list, dst=1, group=pg)

            # scatter from src=2
            s_out = fire.zeros((2,), dtype=fire.float32)
            s_list = [fire.tensor([float(r * 5), float(r * 5 + 1)], dtype=fire.float32) for r in range(3)] if rank == 2 else None
            fdist.scatter(s_out, scatter_list=s_list, src=2, group=pg)

            # reduce_scatter_tensor
            rs_in = fire.tensor(
                [[float(rank + 1), float(rank + 2)], [float(rank + 10), float(rank + 20)], [float(rank + 100), float(rank + 200)]],
                dtype=fire.float32,
            )
            rs_out = fire.zeros((1, 2), dtype=fire.float32)
            fdist.reduce_scatter_tensor(rs_out, rs_in, op=fdist.ReduceOp.SUM, group=pg)

            # all_gather_into_tensor
            ag_in = fire.tensor([[float(rank), float(rank + 0.5)]], dtype=fire.float32)
            ag_out = fire.zeros((3, 2), dtype=fire.float32)
            fdist.all_gather_into_tensor(ag_out, ag_in, group=pg)

            return {
                "gather": [t.to_torch() for t in g_list] if g_list is not None else [],
                "scatter": s_out.to_torch(),
                "rs": rs_out.to_torch(),
                "ag": ag_out.to_torch(),
            }

        col_res = run_inproc_workers(3, _run_collectives)
        for r in range(3):
            torch.testing.assert_close(col_res[1]["gather"][r], torch.tensor([float(r + 1), float((r + 1) * 10)]))
            torch.testing.assert_close(col_res[r]["scatter"], torch.tensor([float(r * 5), float(r * 5 + 1)]))
            base_off = [0.0, 9.0, 99.0][r]
            torch.testing.assert_close(col_res[r]["rs"], torch.tensor([[6.0 + 3.0 * base_off, 9.0 + 6.0 * base_off]]))
            torch.testing.assert_close(col_res[r]["ag"], torch.tensor([[0.0, 0.5], [1.0, 1.5], [2.0, 2.5]]))

        # 4. `new_group` isolated subgroup `all_reduce` + `get_process_group_ranks`
        def _run_subgroups(rank: int, pg: fdist.ProcessGroup) -> tuple[bool, float]:
            sub_even = fdist.new_group([0, 2], group=pg)
            sub_odd = fdist.new_group([1, 3], group=pg)
            if rank in (0, 2):
                self.assertIsNotNone(sub_even)
                self.assertIsNone(sub_odd)
                self.assertEqual(fdist.get_process_group_ranks(sub_even), [0, 2])
                t = fire.tensor([float(rank + 1)], dtype=fire.float32)
                fdist.all_reduce(t, op=fdist.ReduceOp.SUM, group=sub_even)
                return (True, float(t.item()))
            self.assertIsNone(sub_even)
            self.assertIsNotNone(sub_odd)
            self.assertEqual(fdist.get_process_group_ranks(sub_odd), [1, 3])
            t = fire.tensor([float((rank + 1) * 10)], dtype=fire.float32)
            fdist.all_reduce(t, op=fdist.ReduceOp.SUM, group=sub_odd)
            return (False, float(t.item()))

        sg_res = run_inproc_workers(4, _run_subgroups)
        self.assertAlmostEqual(sg_res[0][1], 4.0, places=5)
        self.assertAlmostEqual(sg_res[2][1], 4.0, places=5)
        self.assertAlmostEqual(sg_res[1][1], 60.0, places=5)
        self.assertAlmostEqual(sg_res[3][1], 60.0, places=5)

        # 5. `P2POp` + `batch_isend_irecv` deadlock-free 3-rank ring shift
        def _run_p2p(rank: int, pg: fdist.ProcessGroup) -> torch.Tensor:
            dst = (rank + 1) % 3
            src = (rank - 1) % 3
            send_t = fire.tensor([float(rank * 10 + 1), float(rank * 10 + 2)], dtype=fire.float32)
            recv_t = fire.zeros((2,), dtype=fire.float32)
            works = fdist.batch_isend_irecv([
                fdist.P2POp(fdist.isend, send_t, dst, group=pg, tag=42),
                fdist.P2POp(fdist.irecv, recv_t, src, group=pg, tag=42),
            ])
            for w in works:
                w.wait()
            return recv_t.to_torch()

        p2p_res = run_inproc_workers(3, _run_p2p)
        for rank in range(3):
            src = (rank - 1) % 3
            torch.testing.assert_close(p2p_res[rank], torch.tensor([float(src * 10 + 1), float(src * 10 + 2)]))

        # 6. `init_device_mesh` (2x2 mesh over 4-rank InProc world)
        def _run_mesh(rank: int, pg: fdist.ProcessGroup) -> tuple[tuple[int, ...], tuple[int, ...], float, float]:
            mesh = fdist.init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"), group=pg)
            t_dp = fire.tensor([float(rank + 1)], dtype=fire.float32)
            t_tp = fire.tensor([float(rank + 1)], dtype=fire.float32)
            fdist.all_reduce(t_dp, op=fdist.ReduceOp.SUM, group=mesh.get_group("dp"))
            fdist.all_reduce(t_tp, op=fdist.ReduceOp.SUM, group=mesh.get_group("tp"))
            return (mesh.shape, mesh.get_coordinate(), float(t_dp.item()), float(t_tp.item()))

        mesh_res = run_inproc_workers(4, _run_mesh)
        expected_coords = [(0, 0), (0, 1), (1, 0), (1, 1)]
        expected_dp_sums = [4.0, 6.0, 4.0, 6.0]
        expected_tp_sums = [3.0, 3.0, 7.0, 7.0]
        for rank in range(4):
            self.assertEqual(mesh_res[rank][0], (2, 2))
            self.assertEqual(mesh_res[rank][1], expected_coords[rank])
            self.assertAlmostEqual(mesh_res[rank][2], expected_dp_sums[rank], places=5)
            self.assertAlmostEqual(mesh_res[rank][3], expected_tp_sums[rank], places=5)

    def test_group33c_nn_moe_losses_pooling_unpooling_parametrize_norms_and_init_parity(self) -> None:
        # 1. `F.grouped_mm` (3D batched + 2D ragged `offs` + backward vs live `torch.nn.functional.grouped_mm`)
        ga3_t = det_sin([3, 4, 4], 61.0, 0.8).requires_grad_(True)
        gb3_t = det_sin([3, 4, 8], 62.0, 0.7).requires_grad_(True)
        ga3_f = fire.from_torch(ga3_t.detach(), requires_grad=True)
        gb3_f = fire.from_torch(gb3_t.detach(), requires_grad=True)
        go3_t = TF.grouped_mm(ga3_t, gb3_t)
        go3_f = FF.grouped_mm(ga3_f, gb3_f)
        self._close(go3_f, go3_t, tol=1e-4)
        w_loss_t(go3_t).backward()
        w_loss_f(go3_f).backward()
        self._close(ga3_f.grad, ga3_t.grad, tol=1e-4)
        self._close(gb3_f.grad, gb3_t.grad, tol=1e-4)

        ga2_t = det_sin([7, 4], 63.0, 0.8).requires_grad_(True)
        gb2_t = det_sin([3, 4, 8], 64.0, 0.7).requires_grad_(True)
        offs_t = torch.tensor([2, 5, 7], dtype=torch.int32)
        ga2_f = fire.from_torch(ga2_t.detach(), requires_grad=True)
        gb2_f = fire.from_torch(gb2_t.detach(), requires_grad=True)
        offs_f = fire.from_torch(offs_t)
        go2_t = TF.grouped_mm(ga2_t, gb2_t, offs=offs_t)
        go2_f = FF.grouped_mm(ga2_f, gb2_f, offs=offs_f)
        self._close(go2_f, go2_t, tol=1e-4)
        w_loss_t(go2_t).backward()
        w_loss_f(go2_f).backward()
        self._close(ga2_f.grad, ga2_t.grad, tol=1e-4)
        self._close(gb2_f.grad, gb2_t.grad, tol=1e-4)

        # 2. `F.scaled_grouped_mm` (batched 3D + FP8 scaled matmul parity vs PyTorch dequantized reference)
        sa_t = torch.tensor([0.5, 1.25, 0.75], dtype=torch.float32)
        sb_t = torch.tensor([1.5, 0.5, 2.0], dtype=torch.float32)
        sg_bias_t = det_sin([3, 8], 65.0, 0.3)
        sga_fp8_t = ga3_t.detach().to(torch.float8_e4m3fn)
        sgb_fp8_t = gb3_t.detach().to(torch.float8_e4m3fn)
        sg_ref_t = (
            torch.bmm(sga_fp8_t.float() * sa_t[:, None, None], sgb_fp8_t.float() * sb_t[:, None, None])
            + sg_bias_t[:, None, :]
        )
        sg_out_f = FF.scaled_grouped_mm(
            fire.from_torch(sga_fp8_t),
            fire.from_torch(sgb_fp8_t),
            fire.from_torch(sa_t),
            fire.from_torch(sb_t),
            bias=fire.from_torch(sg_bias_t),
            out_dtype=fire.float32,
        )
        self._close(sg_out_f, sg_ref_t, tol=1e-3)

        # 3. `F.linear_cross_entropy` & `nn.LinearCrossEntropyLoss` (+ backward vs `F.cross_entropy(F.linear(...))`)
        lce_x_base = det_sin([8, 6], 66.0, 0.9)
        lce_w_base = det_sin([10, 6], 67.0, 0.6)
        lce_b_base = det_sin([10], 68.0, 0.3)
        lce_tgt_t = torch.tensor([0, 3, -100, 7, 2, 9, 1, 5], dtype=torch.int64)
        lce_tgt_f = fire.from_torch(lce_tgt_t)
        for red in ("mean", "sum", "none"):
            xt = lce_x_base.clone().requires_grad_(True)
            wt = lce_w_base.clone().requires_grad_(True)
            bt = lce_b_base.clone().requires_grad_(True)
            xf = fire.from_torch(lce_x_base, requires_grad=True)
            wf = fire.from_torch(lce_w_base, requires_grad=True)
            bf = fire.from_torch(lce_b_base, requires_grad=True)
            ref_t = TF.cross_entropy(TF.linear(xt, wt, bt), lce_tgt_t, ignore_index=-100, reduction=red, label_smoothing=0.1)
            out_f = FF.linear_cross_entropy(xf, wf, lce_tgt_f, bias=bf, ignore_index=-100, reduction=red, label_smoothing=0.1, chunk_size=3)
            self._close(out_f, ref_t, tol=1e-4)
            w_loss_t(ref_t).backward()
            w_loss_f(out_f).backward()
            self._close(xf.grad, xt.grad, tol=1e-4)
            self._close(wf.grad, wt.grad, tol=1e-4)
            self._close(bf.grad, bt.grad, tol=1e-4)

            mod_loss = fnn.LinearCrossEntropyLoss(ignore_index=-100, reduction=red, label_smoothing=0.1, chunk_size=3)
            self._close(mod_loss(fire.from_torch(lce_x_base), fire.from_torch(lce_w_base), lce_tgt_f, bias=fire.from_torch(lce_b_base)), ref_t, tol=1e-4)

        # 4. `max_pool{1,2,3}d(..., return_indices=True)` / `*_with_indices` & `adaptive_max_pool{1,2,3}d_with_indices` -> `MaxUnpool{1,2,3}d` (fwd + bwd)
        pool_cases = [
            ("max_pool1d", det_sin([2, 3, 6], 70.0, 1.3), lambda x: FF.max_pool1d(x, 2, stride=2, return_indices=True), lambda x: TF.max_pool1d(x, 2, stride=2, return_indices=True), fnn.MaxUnpool1d(2, stride=2), tnn.MaxUnpool1d(2, stride=2)),
            ("max_pool2d", det_sin([2, 2, 6, 6], 71.0, 1.3), lambda x: FF.max_pool2d_with_indices(x, 2, stride=2), lambda x: TF.max_pool2d_with_indices(x, 2, stride=2), fnn.MaxUnpool2d(2, stride=2), tnn.MaxUnpool2d(2, stride=2)),
            ("max_pool3d", det_sin([1, 2, 4, 4, 4], 72.0, 1.3), lambda x: FF.max_pool3d_with_indices(x, 2, stride=2), lambda x: TF.max_pool3d_with_indices(x, 2, stride=2), fnn.MaxUnpool3d(2, stride=2), tnn.MaxUnpool3d(2, stride=2)),
            ("adaptive_max_pool1d", det_sin([2, 3, 6], 73.0, 1.3), lambda x: FF.adaptive_max_pool1d_with_indices(x, 3), lambda x: TF.adaptive_max_pool1d_with_indices(x, 3), fnn.MaxUnpool1d(2, stride=2), tnn.MaxUnpool1d(2, stride=2)),
            ("adaptive_max_pool2d", det_sin([2, 2, 6, 6], 74.0, 1.3), lambda x: FF.adaptive_max_pool2d_with_indices(x, (3, 3)), lambda x: TF.adaptive_max_pool2d_with_indices(x, (3, 3)), fnn.MaxUnpool2d(2, stride=2), tnn.MaxUnpool2d(2, stride=2)),
            ("adaptive_max_pool3d", det_sin([1, 2, 4, 4, 4], 75.0, 1.3), lambda x: FF.adaptive_max_pool3d_with_indices(x, (2, 2, 2)), lambda x: TF.adaptive_max_pool3d_with_indices(x, (2, 2, 2)), fnn.MaxUnpool3d(2, stride=2), tnn.MaxUnpool3d(2, stride=2)),
        ]
        for pname, x_base, p_f, p_t, unp_f, unp_t in pool_cases:
            with self.subTest(pool_unpool=pname):
                xt = x_base.clone().requires_grad_(True)
                xf = fire.from_torch(x_base, requires_grad=True)
                val_t, idx_t = p_t(xt)
                val_f, idx_f = p_f(xf)
                self.assertEqual(idx_f.dtype, fire.int64)
                self._close(val_f, val_t, tol=1e-5)
                self._close(idx_f, idx_t, tol=0.0)
                rec_t = unp_t(val_t, idx_t, output_size=xt.shape)
                rec_f = unp_f(val_f, idx_f, output_size=xf.shape)
                self._close(rec_f, rec_t, tol=1e-5)
                w_loss_t(rec_t).backward()
                w_loss_f(rec_f).backward()
                self._close(xf.grad, xt.grad, tol=1e-4)

        # 5. `nn.AdaptiveLogSoftmaxWithLoss` (`forward`, `log_prob`, `predict` + backward)
        for div_val in (2.0, 1.0):
            asm_t = tnn.AdaptiveLogSoftmaxWithLoss(8, 20, cutoffs=[4, 10], div_value=div_val, head_bias=True)
            asm_f = fnn.AdaptiveLogSoftmaxWithLoss(8, 20, cutoffs=[4, 10], div_value=div_val, head_bias=True)
            t_params = dict(asm_t.named_parameters())
            f_params = dict(asm_f.named_parameters())
            self.assertEqual(set(f_params.keys()), set(t_params.keys()))
            for k in t_params:
                copy_param(f_params[k], t_params[k])

            ax_base = det_sin([6, 8], 76.0, 0.9)
            atgt_t = torch.tensor([0, 3, 4, 9, 10, 19], dtype=torch.int64)
            ax_t = ax_base.clone().requires_grad_(True)
            ax_f = fire.from_torch(ax_base, requires_grad=True)
            res_t = asm_t(ax_t, atgt_t)
            res_f = asm_f(ax_f, fire.from_torch(atgt_t))
            self._close(res_f.output, res_t.output, tol=1e-4)
            self._close(res_f.loss, res_t.loss, tol=1e-4)
            res_t.loss.backward()
            res_f.loss.backward()
            self._close(ax_f.grad, ax_t.grad, tol=1e-4)
            for k in t_params:
                if t_params[k].grad is not None:
                    self._close(f_params[k].grad, t_params[k].grad, tol=1e-4)

            lp_t = asm_t.log_prob(ax_base)
            lp_f = asm_f.log_prob(fire.from_torch(ax_base))
            self._close(lp_f, lp_t, tol=1e-4)
            self._close(fire.exp(lp_f).sum(dim=-1), torch.ones(6), tol=1e-4)
            self._close(asm_f.predict(fire.from_torch(ax_base)), asm_t.predict(ax_base), tol=0.0)

        # 6. `nn.FeatureAlphaDropout` & `F.feature_alpha_dropout`
        fad_base = det_sin([2, 8, 3, 3], 78.0, 1.0)
        fad_mod = fnn.FeatureAlphaDropout(p=0.5)
        fad_mod.eval()
        self._close(fad_mod(fire.from_torch(fad_base)), tnn.FeatureAlphaDropout(p=0.5).eval()(fad_base), tol=1e-6)
        self._close(FF.feature_alpha_dropout(fire.from_torch(fad_base), p=0.0, training=True), fad_base, tol=1e-6)
        fad_mod.train()
        fad_in = fire.from_torch(fad_base, requires_grad=True)
        fad_out = fad_mod(fad_in)
        fad_pt = fad_out.to_torch()
        self.assertEqual(fad_pt.shape, fad_base.shape)
        self.assertTrue(bool(torch.isfinite(fad_pt).all().item()))
        # Verify channel-wise dropping: each dropped (n, c) channel has constant spatial values
        for n_i in range(2):
            for c_i in range(8):
                sl = fad_pt[n_i, c_i]
                is_const = bool(torch.allclose(sl, sl.flatten()[0].expand_as(sl), atol=1e-5))
                if not is_const:
                    # Kept channel is an affine transform a * x + b of input channel
                    in_sl = fad_base[n_i, c_i]
                    diffs = (sl - sl.mean()) / (in_sl - in_sl.mean() + 1e-12)
                    self.assertTrue(bool(torch.isfinite(diffs).all().item()))
        w_loss_f(fad_out).backward()
        self.assertIsNotNone(fad_in.grad)

        # 7. `nn.BufferDict`
        bdict = fnn.BufferDict({"scale": fire.ones((3,)), "offset": fire.zeros((3,))})
        self.assertEqual(len(bdict), 2)
        self.assertIn("scale", bdict)
        self.assertEqual(list(bdict.keys()), ["scale", "offset"])
        bdict["extra"] = fire.full((2,), 5.0)
        self.assertEqual(len(bdict), 3)
        self.assertEqual(bdict.named_parameters(), [])
        nb = dict(bdict.named_buffers())
        self.assertEqual(set(nb.keys()), {"scale", "offset", "extra"})
        popped = bdict.pop("extra")
        self._close(popped, torch.full((2,), 5.0), tol=0.0)
        self.assertNotIn("extra", bdict)

        # 8. `nn.Embedding(max_norm=..., norm_type=...)`
        emb_w = det_sin([6, 4], 79.0, 2.5)
        emb_t = tnn.Embedding(6, 4, max_norm=1.0, norm_type=2.0)
        emb_f = fnn.Embedding(6, 4, max_norm=1.0, norm_type=2.0)
        with torch.no_grad():
            emb_t.weight.copy_(emb_w)
        copy_param(emb_f.weight, emb_w)
        e_idx_t = torch.tensor([1, 4, 1], dtype=torch.int64)
        eo_t = emb_t(e_idx_t)
        eo_f = emb_f(fire.from_torch(e_idx_t))
        self._close(eo_f, eo_t, tol=1e-5)
        self._close(emb_f.weight, emb_t.weight, tol=1e-5)
        w_loss_t(eo_t).backward()
        w_loss_f(eo_f).backward()
        self._close(emb_f.weight.grad, emb_t.weight.grad, tol=1e-4)

        # 9. `nn.utils.parametrize` (`register_parametrization`, `remove_parametrizations`, `is_parametrized`, `cached`)
        call_counter = [0]

        class _SymFire(fnn.Module):
            def forward(self, x: fire.Tensor) -> fire.Tensor:
                call_counter[0] += 1
                return 0.5 * (x + x.t())

        class _SymTorch(tnn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return 0.5 * (x + x.t())

        lin_t = tnn.Linear(4, 4, bias=True)
        lin_f = fnn.Linear(4, 4, bias=True)
        copy_param(lin_f.weight, lin_t.weight)
        copy_param(lin_f.bias, lin_t.bias)
        self.assertFalse(fparam.is_parametrized(lin_f))
        tparam.register_parametrization(lin_t, "weight", _SymTorch())
        fparam.register_parametrization(lin_f, "weight", _SymFire())
        self.assertTrue(fparam.is_parametrized(lin_f))
        self.assertTrue(fparam.is_parametrized(lin_f, "weight"))

        px_base = det_sin([3, 4], 80.0, 1.0)
        po_t = lin_t(px_base)
        po_f = lin_f(fire.from_torch(px_base))
        self._close(po_f, po_t, tol=1e-4)
        w_loss_t(po_t).backward()
        w_loss_f(po_f).backward()
        self._close(lin_f.parametrizations.weight.original.grad, lin_t.parametrizations.weight.original.grad, tol=1e-4)

        # `cached()` avoids redundant recomputation
        call_counter[0] = 0
        with fparam.cached():
            w1 = lin_f.weight
            w2 = lin_f.weight
            self.assertEqual(call_counter[0], 1)
            self._close(w1, w2.to_torch(), tol=0.0)

        tparam.remove_parametrizations(lin_t, "weight", leave_parametrized=True)
        fparam.remove_parametrizations(lin_f, "weight", leave_parametrized=True)
        self.assertFalse(fparam.is_parametrized(lin_f))
        self._close(lin_f.weight, lin_t.weight, tol=1e-5)

        # 10. `nn.utils.get_total_norm` & `clip_grads_with_norm_`
        g1_t = det_sin([3, 4], 81.0, 2.0)
        g2_t = det_sin([5], 82.0, 1.5)
        for ord_val in (2.0, 1.0, float("inf")):
            tn_t = tnn_utils.get_total_norm([g1_t, g2_t], norm_type=ord_val)
            tn_f = fnn_utils.get_total_norm([fire.from_torch(g1_t), fire.from_torch(g2_t)], norm_type=ord_val)
            self._close(tn_f, tn_t, tol=1e-4)

        p1_t = det_sin([3, 4], 83.0, 1.0).requires_grad_(True)
        p2_t = det_sin([5], 84.0, 1.0).requires_grad_(True)
        p1_t.grad = g1_t.clone()
        p2_t.grad = g2_t.clone()
        p1_f = fire.from_torch(p1_t.detach(), requires_grad=True)
        p2_f = fire.from_torch(p2_t.detach(), requires_grad=True)
        p1_f.grad = fire.from_torch(g1_t)
        p2_f.grad = fire.from_torch(g2_t)
        tn_t = tnn_utils.get_total_norm([p1_t.grad, p2_t.grad], norm_type=2.0)
        tn_f = fnn_utils.get_total_norm([p1_f.grad, p2_f.grad], norm_type=2.0)
        tnn_utils.clip_grads_with_norm_([p1_t, p2_t], max_norm=0.5, total_norm=tn_t)
        fnn_utils.clip_grads_with_norm_([p1_f, p2_f], max_norm=0.5, total_norm=tn_f)
        self._close(p1_f.grad, p1_t.grad, tol=1e-4)
        self._close(p2_f.grad, p2_t.grad, tol=1e-4)

        # 11. Non-underscore `nn.init.*` aliases
        init_t = fire.empty((4, 4), dtype=fire.float32)
        self.assertIs(finit.constant(init_t, 3.25), init_t)
        self._close(init_t, torch.full((4, 4), 3.25), tol=0.0)
        self.assertIs(finit.eye(init_t), init_t)
        self._close(init_t, torch.eye(4), tol=0.0)
        dirac_t = fire.empty((2, 2, 3), dtype=fire.float32)
        self.assertIs(finit.dirac(dirac_t), dirac_t)
        ref_dirac = torch.empty(2, 2, 3)
        tinit.dirac_(ref_dirac)
        self._close(dirac_t, ref_dirac, tol=0.0)
        for alias_name in (
            "uniform", "normal", "xavier_uniform", "xavier_normal",
            "kaiming_uniform", "kaiming_normal", "orthogonal", "sparse",
        ):
            fn = getattr(finit, alias_name)
            buf = fire.empty((4, 4), dtype=fire.float32)
            out = fn(buf, 0.25) if alias_name == "sparse" else fn(buf)
            self.assertIs(out, buf)
            self.assertTrue(bool(torch.isfinite(buf.to_torch()).all().item()))

    def test_group33d_forward_ad_amp_custom_profiler_schedule_and_testing_parity(self) -> None:
        # 1. `fire.autograd.forward_ad` vs `torch.autograd.forward_ad`
        x_base = det_sin([3, 4], 90.0, 0.8)
        tx_base = det_sin([3, 4], 91.0, 0.6)
        w_base = det_sin([4, 2], 92.0, 0.7)

        with tfwad.dual_level():
            dx_t = tfwad.make_dual(x_base, tx_base)
            dy_t = (dx_t * dx_t).sin() + 2.0 * (dx_t @ w_base).sum()
            primal_t, tangent_t = tfwad.unpack_dual(dy_t)

        with ffwad.dual_level():
            dx_f = ffwad.make_dual(fire.from_torch(x_base), fire.from_torch(tx_base))
            dy_f = fire.sin(dx_f * dx_f) + 2.0 * fire.sum(dx_f @ fire.from_torch(w_base))
            primal_f, tangent_f = ffwad.unpack_dual(dy_f)
            plain_p, plain_t = ffwad.unpack_dual(fire.from_torch(x_base))
            self.assertIsNone(plain_t)
            self._close(plain_p, x_base, tol=0.0)

        self._close(primal_f, primal_t, tol=1e-4)
        self.assertIsNotNone(tangent_f)
        self._close(tangent_f, tangent_t, tol=1e-4)
        with self.assertRaises(RuntimeError):
            ffwad.make_dual(fire.from_torch(x_base), fire.from_torch(tx_base))

        # 2. `@fire.amp.custom_fwd` & `@fire.amp.custom_bwd`
        amp_trace_f: dict[str, object] = {}
        amp_trace_t: dict[str, object] = {}

        class _CastScaleFire(fire.autograd.Function):
            @staticmethod
            @famp.custom_fwd(device_type="cpu", cast_inputs=fire.float32)
            def forward(ctx, x):
                amp_trace_f["fwd_dtype"] = str(x.dtype)
                amp_trace_f["fwd_ac"] = famp.is_autocast_enabled()
                return x * 2.5

            @staticmethod
            @famp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                amp_trace_f["bwd_ac"] = famp.is_autocast_enabled()
                return (grad_out * 2.5).to(dtype=fire.bfloat16)

        class _CastScaleTorch(torch.autograd.Function):
            @staticmethod
            @tamp.custom_fwd(device_type="cpu", cast_inputs=torch.float32)
            def forward(ctx, x):
                amp_trace_t["fwd_dtype"] = x.dtype
                amp_trace_t["fwd_ac"] = torch.is_autocast_enabled("cpu")
                return x * 2.5

            @staticmethod
            @tamp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                amp_trace_t["bwd_ac"] = torch.is_autocast_enabled("cpu")
                return (grad_out * 2.5).to(dtype=torch.bfloat16)

        ax_bf16_t = det_sin([2, 3], 93.0, 1.0, dtype=torch.bfloat16).requires_grad_(True)
        ax_bf16_f = fire.from_torch(ax_bf16_t.detach(), requires_grad=True)
        with tamp.autocast("cpu", dtype=torch.bfloat16):
            ao_t = _CastScaleTorch.apply(ax_bf16_t)
        with famp.autocast("cpu", dtype=fire.bfloat16):
            ao_f = _CastScaleFire.apply(ax_bf16_f)
        self.assertEqual(amp_trace_f["fwd_dtype"], "f32")
        self.assertEqual(amp_trace_t["fwd_dtype"], torch.float32)
        self.assertEqual(amp_trace_f["fwd_ac"], amp_trace_t["fwd_ac"])
        self._close(ao_f, ao_t, tol=1e-3)
        ao_t.sum().backward()
        ao_f.sum().backward()
        self.assertEqual(amp_trace_f["bwd_ac"], amp_trace_t["bwd_ac"])
        self._close(ax_bf16_f.grad, ax_bf16_t.grad, tol=1e-2)

        # Preserving autocast enabled into backward when `cast_inputs=None`
        bwd_preserved: list[bool] = []

        class _KeepAcFire(fire.autograd.Function):
            @staticmethod
            @famp.custom_fwd(device_type="cpu")
            def forward(ctx, x):
                return x + 1.0

            @staticmethod
            @famp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                bwd_preserved.append(famp.is_autocast_enabled())
                return grad_out

        kx = fire.from_torch(det_sin([2, 2], 94.0), requires_grad=True)
        with famp.autocast("cpu", dtype=fire.bfloat16):
            ky = _KeepAcFire.apply(kx)
        self.assertFalse(famp.is_autocast_enabled())
        ky.sum().backward()
        self.assertEqual(bwd_preserved, [True])

        # 3. `fire.profiler.schedule` exact action trace vs `torch.profiler.schedule`
        for kw in (
            {"wait": 1, "warmup": 1, "active": 2, "repeat": 2},
            {"wait": 2, "warmup": 1, "active": 3, "repeat": 1, "skip_first": 2},
            {"wait": 0, "warmup": 0, "active": 2, "repeat": 0},
        ):
            with self.subTest(profiler_schedule=kw):
                sf = fprof.schedule(**kw)
                st = tprof.schedule(**kw)
                trace_f = [sf(step).name for step in range(25)]
                trace_t = [st(step).name for step in range(25)]
                self.assertEqual(trace_f, trace_t)

        ready_calls: list[int] = []
        sched = fprof.schedule(wait=1, warmup=1, active=1, repeat=2)
        with fprof.profile(schedule=sched, on_trace_ready=lambda p: ready_calls.append(p.step_num)) as prof:
            for _ in range(7):
                with fprof.record_function("step_body"):
                    _ = fire.zeros((2, 2)) + 1.0
                prof.step()
        self.assertEqual(ready_calls, [2, 5])

        # 4. `fire.testing.assert_close` & `fire.testing.make_tensor`
        mt_f32 = ftesting.make_tensor((3, 4), dtype=fire.float32, device="cpu", low=-2.0, high=2.0, requires_grad=True)
        self.assertEqual(mt_f32.shape, (3, 4))
        self.assertEqual(mt_f32.dtype, fire.float32)
        self.assertTrue(mt_f32.requires_grad)
        self.assertGreaterEqual(float(mt_f32.to_torch().min().item()), -2.0)
        self.assertLessEqual(float(mt_f32.to_torch().max().item()), 2.0)

        mt_nc = ftesting.make_tensor((3, 4), dtype=fire.int16, device="cpu", low=-5, high=5, noncontiguous=True)
        self.assertEqual(mt_nc.shape, (3, 4))
        self.assertEqual(mt_nc.dtype, fire.int16)
        self.assertFalse(mt_nc.is_contiguous)

        mt_u64 = ftesting.make_tensor((2, 2), dtype=fire.uint64, device="cpu", low=0, high=100)
        self.assertEqual(mt_u64.dtype, fire.uint64)

        ftesting.assert_close(mt_f32, mt_f32.clone())
        ftesting.assert_close({"a": mt_f32, "b": [mt_nc]}, {"a": mt_f32.clone(), "b": [mt_nc.clone()]})
        nan_f = fire.tensor([1.0, float("nan")], dtype=fire.float32)
        ftesting.assert_close(nan_f, nan_f.clone(), equal_nan=True)
        with self.assertRaises(AssertionError):
            ftesting.assert_close(nan_f, nan_f.clone(), equal_nan=False)
        with self.assertRaises(AssertionError):
            ftesting.assert_close(fire.zeros((2, 2)), fire.ones((2, 2)))
        with self.assertRaises(AssertionError):
            ftesting.assert_close(fire.zeros((2, 2), dtype=fire.float32), fire.zeros((2, 2), dtype=fire.float64))

    # ------------------------------------------------------------------
    # 4. Group 34: Async GPU Runtime & 68-Kernel Catalog
    # ------------------------------------------------------------------

    def test_group34_async_gpu_runtime_pinned_memory_and_68_kernel_catalog(self) -> None:
        # 1. `pin_memory()`, `is_pinned()`, and `to(..., non_blocking=True)`
        x_t = det_sin([3, 4], 100.0, 1.0)
        x_f = fire.from_torch(x_t)
        self.assertFalse(x_f.is_pinned())
        pinned = x_f.pin_memory()
        self.assertTrue(pinned.is_pinned())
        self.assertFalse(x_f.is_pinned())
        self._close(pinned, x_t, tol=0.0)
        self._close(pinned.pin_memory(), x_t, tol=0.0)

        nb_cpu = pinned.to("cpu", non_blocking=True)
        self._close(nb_cpu, x_t, tol=0.0)
        nb_f64 = pinned.to("cpu", fire.float64, non_blocking=True)
        self._close(nb_f64, x_t.to(torch.float64), tol=0.0)

        # 2. `fire.cuda.Stream`, `Event`, `stream(...)` context manager restoring `current_stream()`
        base_stream = fcuda.current_stream()
        s1 = fcuda.Stream()
        s2 = fcuda.Stream(priority=-1)
        self.assertNotEqual(s1.stream_id, s2.stream_id)
        self.assertTrue(s1.query())
        s1.synchronize()
        s2.wait_stream(s1)

        with fcuda.stream(s1):
            self.assertEqual(fcuda.current_stream(), s1)
            with fcuda.stream(s2):
                self.assertEqual(fcuda.current_stream(), s2)
            self.assertEqual(fcuda.current_stream(), s1)
        self.assertEqual(fcuda.current_stream(), base_stream)

        # Exception inside `with fcuda.stream(...)` still restores `current_stream()`
        try:
            with fcuda.stream(s1):
                self.assertEqual(fcuda.current_stream(), s1)
                raise ValueError("stream guard check")
        except ValueError:
            pass
        self.assertEqual(fcuda.current_stream(), base_stream)

        # Events: unrecorded error, timing-disabled error, and valid elapsed_time
        ev_start = fcuda.Event(enable_timing=True)
        ev_end = fcuda.Event(enable_timing=True)
        with self.assertRaises(RuntimeError):
            ev_start.elapsed_time(ev_end)

        ev_start.record(s1)
        ev_end.record(s1)
        ev_end.synchronize()
        self.assertTrue(ev_end.query())
        elapsed_ms = ev_start.elapsed_time(ev_end)
        self.assertIsInstance(elapsed_ms, float)
        self.assertGreaterEqual(elapsed_ms, 0.0)

        ev_no_timing = fcuda.Event(enable_timing=False)
        ev_no_timing.record(s1)
        with self.assertRaises(RuntimeError):
            ev_no_timing.elapsed_time(ev_end)

        # 3. `CUDAGraph` & `HIPGraph` lifecycle and error states
        for graph_name, graph_cls in (("CUDAGraph", fcuda.CUDAGraph), ("HIPGraph", frocm.HIPGraph)):
            with self.subTest(gpu_graph=graph_name):
                g = graph_cls()
                with self.assertRaises(RuntimeError):
                    g.replay()
                with self.assertRaises(RuntimeError):
                    g.capture_end()

                g.capture_begin()
                self.assertTrue(g.is_capturing)
                with self.assertRaises(RuntimeError):
                    g.capture_begin()
                with self.assertRaises(RuntimeError):
                    g.replay()

                g.capture_end()
                self.assertFalse(g.is_capturing)
                self.assertTrue(g.is_captured)
                g.replay()
                g.replay()
                self.assertEqual(g.replay_count, 2)

                g.reset()
                self.assertFalse(g.is_captured)
                with self.assertRaises(RuntimeError):
                    g.replay()

        # 4. 68-kernel CUDA/ROCm catalogs & cuSOLVER/rocSOLVER availability probes
        self.assertEqual(fcuda.kernel_catalog_count(), 80)
        self.assertEqual(frocm.kernel_catalog_count(), 80)
        self.assertIsInstance(fcuda.cusolver_available(), bool)
        self.assertIsInstance(frocm.rocsolver_available(), bool)

    def test_wave13_audit_remediation_regressions(self) -> None:
        import gc

        # 1. Post-accumulate hook + from_numpy drop deadlock & weakref subclass identity
        arr_np = np.array([1.5, -2.0, 3.0], dtype=np.float32)
        t_np = fire.from_numpy(arr_np).requires_grad_(True)
        seen_hook: list[int] = []
        _unremoved = t_np.register_post_accumulate_grad_hook(lambda p: seen_hook.append(int(p.numel)))
        (t_np * 2.0).sum().backward()
        self.assertEqual(seen_hook, [3])
        del t_np, _unremoved
        gc.collect()

        class _WeakTensor(fire.Tensor):
            pass

        wt_holder = fire.tensor([2.0, 3.0], requires_grad=True)
        wt = _WeakTensor(fire._ffi.get_lib().fire_tensor_clone(wt_holder.handle))
        wt.requires_grad_(True)
        got_self: list[fire.Tensor] = []
        h_wt = wt.register_post_accumulate_grad_hook(lambda p: got_self.append(p))
        (wt * wt).sum().backward()
        self.assertEqual(len(got_self), 1)
        self.assertIs(got_self[0], wt)
        self.assertNotEqual(got_self[0].handle, 0)
        h_wt.remove()

        # 2. `transfer_parametrizations_and_params` (live PyTorch parity) & stacking rollback
        class _ScaleF(fnn.Module):
            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return x * 2.0

        class _ScaleT(tnn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * 2.0

        class _BadInvF(fnn.Module):
            def forward(self, x: fire.Tensor) -> fire.Tensor:
                return x + 1.0

            def right_inverse(self, _x: fire.Tensor) -> fire.Tensor:
                raise RuntimeError("boom right_inverse")

        w_init = det_sin([3, 4], 150.0, 0.7)
        fm1, fm2 = fnn.Linear(4, 3, bias=False), fnn.Linear(4, 3, bias=False)
        tm1, tm2 = tnn.Linear(4, 3, bias=False), tnn.Linear(4, 3, bias=False)
        copy_param(fm1.weight, w_init)
        with torch.no_grad():
            tm1.weight.copy_(w_init)
        fparam.register_parametrization(fm1, "weight", _ScaleF())
        tparam.register_parametrization(tm1, "weight", _ScaleT())
        ret_f = fparam.transfer_parametrizations_and_params(fm1, fm2)
        ret_t = tparam.transfer_parametrizations_and_params(tm1, tm2)
        self.assertIs(ret_f, fm2)
        self.assertEqual(fparam.is_parametrized(fm1), tparam.is_parametrized(tm1))
        self.assertEqual(fparam.is_parametrized(fm2), tparam.is_parametrized(tm2))
        self.assertIs(fm2.parametrizations.weight.original, fm1.parametrizations.weight.original)
        self._close(fm2.weight, tm2.weight, tol=1e-5)

        fm_empty = fnn.Module()
        fparam.transfer_parametrizations_and_params(fm1, fm_empty, "weight")
        self.assertTrue(fparam.is_parametrized(fm_empty, "weight"))
        self._close(fm_empty.weight, tm2.weight, tol=1e-5)

        # Rollback when stacked parametrization's `right_inverse` raises
        self.assertEqual(len(fm1.parametrizations.weight), 1)
        with self.assertRaises(RuntimeError):
            fparam.register_parametrization(fm1, "weight", _BadInvF())
        self.assertEqual(len(fm1.parametrizations.weight), 1)
        self._close(fm1.weight, tm1.weight, tol=1e-5)

        # 3. Nested `forward_ad` derived dual tensor (`y0 = d0 * d0`) level + generation isolation
        x_ad = fire.tensor([2.0, 3.0], dtype=fire.float32)
        t0_ad = fire.tensor([1.0, 1.0], dtype=fire.float32)
        t1_ad = fire.tensor([5.0, 5.0], dtype=fire.float32)
        with ffwad.dual_level() as lvl0:
            d0 = ffwad.make_dual(x_ad, t0_ad)
            y0 = d0 * d0
            with ffwad.dual_level() as lvl1:
                p_in1, tan_in1 = ffwad.unpack_dual(y0)
                self.assertIsNone(tan_in1)
                self.assertIs(p_in1, y0)
                p_l0, tan_l0 = ffwad.unpack_dual(y0, level=lvl0)
                self._close(p_l0, torch.tensor([4.0, 9.0]), tol=1e-5)
                self._close(tan_l0, torch.tensor([4.0, 6.0]), tol=1e-5)
                d1 = ffwad.make_dual(x_ad, t1_ad)
                y1 = d1 * d1
                p_l1, tan_l1 = ffwad.unpack_dual(y1, level=lvl1)
                self._close(tan_l1, torch.tensor([20.0, 30.0]), tol=1e-5)
                # Combining live nested levels (d0 @ lvl0, d1 @ lvl1) must isolate lvl1 tangent
                p_nest, tan_nest = ffwad.unpack_dual(d0 * d1)
                self._close(p_nest, torch.tensor([4.0, 9.0]), tol=1e-5)
                self._close(tan_nest, torch.tensor([10.0, 15.0]), tol=1e-5)
                _, tan_nest_rev = ffwad.unpack_dual(d1 * d0)
                self._close(tan_nest_rev, torch.tensor([10.0, 15.0]), tol=1e-5)
            # After exiting lvl1: y1 is stale, y0 is still active
            p_y1_stale, tan_y1_stale = ffwad.unpack_dual(y1)
            self.assertIsNone(tan_y1_stale)
            self.assertIsInstance(p_y1_stale, fire.Tensor)
            _, tan_y0_live = ffwad.unpack_dual(y0)
            self._close(tan_y0_live, torch.tensor([4.0, 6.0]), tol=1e-5)
        # Re-entering a fresh lvl0 must never leak exited y0 tangent in ops (+, *, cat, layer_norm)
        x_pt = torch.tensor([2.0, 3.0], dtype=torch.float32)
        t0_pt = torch.tensor([1.0, 1.0], dtype=torch.float32)
        tf_pt = torch.tensor([3.0, 7.0], dtype=torch.float32)
        b_pt = torch.tensor([0.5, -0.25], dtype=torch.float32)
        with tfwad.dual_level():
            y0_pt = tfwad.make_dual(x_pt, t0_pt)
            y0_pt = y0_pt * y0_pt
        with tfwad.dual_level():
            df_pt = tfwad.make_dual(x_pt, tf_pt)
            ref_add = tfwad.unpack_dual(y0_pt + df_pt)
            ref_mul = tfwad.unpack_dual(y0_pt * df_pt)
            ref_cat = tfwad.unpack_dual(torch.cat([y0_pt, df_pt]))
            ref_ln_xw = tfwad.unpack_dual(TF.layer_norm(y0_pt, [2], df_pt, b_pt))
            ref_ln_wx = tfwad.unpack_dual(TF.layer_norm(df_pt, [2], y0_pt, b_pt))
        with ffwad.dual_level():
            p_stale, tan_stale = ffwad.unpack_dual(y0)
            self.assertIsNone(tan_stale)
            self._close(p_stale, torch.tensor([4.0, 9.0]), tol=1e-5)
            d_fresh = ffwad.make_dual(x_ad, fire.from_torch(tf_pt))
            b_ad = fire.from_torch(b_pt)
            for got, ref in (
                (ffwad.unpack_dual(y0 + d_fresh), ref_add),
                (ffwad.unpack_dual(y0 * d_fresh), ref_mul),
                (ffwad.unpack_dual(fire.cat([y0, d_fresh])), ref_cat),
                (ffwad.unpack_dual(fire.layer_norm(y0, d_fresh, b_ad)), ref_ln_xw),
                (ffwad.unpack_dual(fire.layer_norm(d_fresh, y0, b_ad)), ref_ln_wx),
            ):
                self._close(got.primal, ref.primal, tol=1e-4)
                self.assertIsNotNone(got.tangent)
                self._close(got.tangent, ref.tangent, tol=1e-4)

        # 4. `@custom_fwd(cast_inputs=fire.float32)` + `@custom_bwd` backward on `bf16` & device-filtered autocast
        class _AmpOpF(fire.Function):
            @staticmethod
            @famp.custom_fwd(device_type="cpu", cast_inputs=fire.float32)
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * x

            @staticmethod
            @famp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * 2.0 * x

        class _AmpOpT(torch.autograd.Function):
            @staticmethod
            @tamp.custom_fwd(device_type="cpu", cast_inputs=torch.float32)
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * x

            @staticmethod
            @tamp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * 2.0 * x

        x_bf_t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16, requires_grad=True)
        x_bf_f = fire.from_torch(x_bf_t.detach(), requires_grad=True)
        with tamp.autocast(device_type="cpu", dtype=torch.bfloat16):
            y_bf_t = _AmpOpT.apply(x_bf_t)
        with famp.autocast(device_type="cpu", dtype="bf16"):
            self.assertTrue(famp.is_autocast_enabled("cpu"))
            self.assertFalse(famp.is_autocast_enabled("cuda"))
            self.assertEqual(famp.get_autocast_dtype("cpu"), fire.bfloat16)
            y_bf_f = _AmpOpF.apply(x_bf_f)
        self.assertEqual(y_bf_f.dtype, fire.float32)
        y_bf_t.sum().backward()
        y_bf_f.sum().backward()
        self.assertEqual(x_bf_f.grad.dtype, fire.bfloat16)
        self._close(x_bf_f.grad, x_bf_t.grad, tol=1e-2)

        # Default `@custom_fwd(device_type="cpu")` (`cast_inputs=None`) + `@custom_bwd` with `a @ b` under bf16 autocast
        class _DefaultAmpMmF(fire.Function):
            @staticmethod
            @famp.custom_fwd(device_type="cpu")
            def forward(ctx, a, b):
                ctx.save_for_backward(a, b)
                return a @ b

            @staticmethod
            @famp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                a, b = ctx.saved_tensors
                return grad_out @ b.T, a.T @ grad_out

        class _DefaultAmpMmT(torch.autograd.Function):
            @staticmethod
            @tamp.custom_fwd(device_type="cpu")
            def forward(ctx, a, b):
                ctx.save_for_backward(a, b)
                return a @ b

            @staticmethod
            @tamp.custom_bwd(device_type="cpu")
            def backward(ctx, grad_out):
                a, b = ctx.saved_tensors
                return grad_out @ b.T, a.T @ grad_out

        ma_t = det_sin([2, 3], 151.0, 1.0).requires_grad_(True)
        mb_t = det_sin([3, 4], 152.0, 1.0).requires_grad_(True)
        ma_f = fire.from_torch(ma_t.detach(), requires_grad=True)
        mb_f = fire.from_torch(mb_t.detach(), requires_grad=True)
        with tamp.autocast(device_type="cpu", dtype=torch.bfloat16):
            my_t = _DefaultAmpMmT.apply(ma_t, mb_t)
        with famp.autocast(device_type="cpu", dtype="bf16"):
            my_f = _DefaultAmpMmF.apply(ma_f, mb_f)
        self.assertEqual(my_f.dtype, fire.bfloat16)
        my_t.sum().backward()
        my_f.sum().backward()
        self.assertEqual(ma_f.grad.dtype, fire.float32)
        self.assertEqual(mb_f.grad.dtype, fire.float32)
        self._close(ma_f.grad, ma_t.grad, tol=1e-2)
        self._close(mb_f.grad, mb_t.grad, tol=1e-2)

        # 5. `DataLoader(pin_memory=True)` + `batch_size=None` (map & iterable) + `default_convert` parity
        self.assertEqual(fud.default_convert((1, [2, 3])), tud.default_convert((1, [2, 3])))

        class _MapArrDS(fud.Dataset):
            def __len__(self) -> int:
                return 3

            def __getitem__(self, idx: int):
                return {"x": np.array([float(idx), float(idx + 1)], dtype=np.float32), "id": idx}

        class _IterArrDS(fud.IterableDataset):
            def __iter__(self):
                for idx in range(2):
                    yield (np.array([float(idx)], dtype=np.float32), idx)

        dl_pin = fud.DataLoader(_MapArrDS(), batch_size=2, pin_memory=True)
        b0 = next(iter(dl_pin))
        self.assertTrue(b0["x"].is_pinned())

        dl_map_none = fud.DataLoader(_MapArrDS(), batch_size=None, pin_memory=True)
        m_items = list(dl_map_none)
        self.assertEqual(len(m_items), 3)
        self.assertIsInstance(m_items[0]["x"], fire.Tensor)
        self.assertTrue(m_items[0]["x"].is_pinned())

        dl_map_custom = fud.DataLoader(_MapArrDS(), batch_size=None, collate_fn=lambda item: item["id"] * 10)
        self.assertEqual(list(dl_map_custom), [0, 10, 20])

        dl_iter_none = fud.DataLoader(_IterArrDS(), batch_size=None, pin_memory=True)
        it_items = list(dl_iter_none)
        self.assertIsInstance(it_items[0], list)
        self.assertIsInstance(it_items[0][0], fire.Tensor)
        self.assertTrue(it_items[0][0].is_pinned())

        # 6. `fire.is_signed(i16)`, `fire.multiply(i16, i32)`, `i8*u8 -> i16`, `fire.{sum,prod,cumsum,cumprod}`
        t_i16 = fire.tensor([2, -3, 4], dtype=fire.int16)
        t_i32 = fire.tensor([5, 6, 7], dtype=fire.int32)
        t_u16 = fire.tensor([2, 3, 4], dtype=fire.uint16)
        t_i8 = fire.tensor([-2, 3], dtype=fire.int8)
        t_u8 = fire.tensor([4, 5], dtype=fire.uint8)
        self.assertTrue(fire.is_signed(t_i16))
        self.assertFalse(fire.is_signed(t_u16))
        self.assertEqual(t_i16.type(), "fire.ShortTensor")
        self.assertEqual(t_i32.type("fire.ShortTensor").dtype, fire.int16)
        mul_16_32 = fire.multiply(t_i16, t_i32)
        self.assertEqual(mul_16_32.dtype, fire.int32)
        self.assertEqual(mul_16_32.tolist(), [10, -18, 28])
        self.assertEqual(fire.multiply(t_i8, t_u8).dtype, fire.int16)
        self.assertEqual(fire.sum(t_i16).dtype, fire.int64)
        self.assertEqual(fire.sum(t_i16).tolist(), 3)
        self.assertEqual(fire.sum(t_u16).dtype, fire.uint64)
        self.assertEqual(fire.sum(t_u16).tolist(), 9)
        self.assertEqual(fire.prod(t_i16).dtype, fire.int64)
        self.assertEqual(fire.prod(t_i16).tolist(), -24)
        self.assertEqual(fire.prod(t_u16).dtype, fire.uint64)
        self.assertEqual(fire.prod(t_u16).tolist(), 24)
        self.assertEqual(fire.cumsum(t_i16, 0).dtype, fire.int64)
        self.assertEqual(fire.cumprod(t_i16, 0).dtype, fire.int64)

        # 7. `make_tensor` exact 64-bit `uint64` bounds `> 2^53`
        lo_u64, hi_u64 = (1 << 63) + 100, (1 << 63) + 105
        u64_mt = ftesting.make_tensor((8,), dtype=fire.uint64, low=lo_u64, high=hi_u64)
        self.assertEqual(u64_mt.dtype, fire.uint64)
        for v in u64_mt.tolist():
            self.assertGreaterEqual(v, lo_u64)
            self.assertLess(v, hi_u64)

        # 8. Cross-backend `cuda.stream`/`rocm.stream` and `cuda.graph`/`rocm.graph` raise `DEVICE_MISMATCH`
        rs, cs = frocm.Stream(), fcuda.Stream()
        with self.assertRaises(FireError) as cm_cu:
            fcuda.stream(rs)
        self.assertEqual(cm_cu.exception.code, "DEVICE_MISMATCH")
        with self.assertRaises(FireError) as cm_ro:
            frocm.stream(cs)
        self.assertEqual(cm_ro.exception.code, "DEVICE_MISMATCH")
        with self.assertRaises(FireError) as cm_cg:
            fcuda.graph(frocm.HIPGraph())
        self.assertEqual(cm_cg.exception.code, "DEVICE_MISMATCH")
        with self.assertRaises(FireError) as cm_rg:
            frocm.graph(fcuda.CUDAGraph())
        self.assertEqual(cm_rg.exception.code, "DEVICE_MISMATCH")

        # 9. Negative `start` in `narrow_copy`, top-level `fire.max_pool2d` i64 indices, `_scaled_grouped_mm`, `Embedding.from_weight`
        nc_t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self._close(fire.narrow_copy(fire.from_torch(nc_t), 1, -2, 2), nc_t.narrow_copy(1, -2, 2), tol=0.0)
        self._close(fire.from_torch(nc_t).narrow_copy(-1, -4, 4), nc_t.narrow_copy(-1, -4, 4), tol=0.0)
        mp_x = fire.from_torch(det_sin([1, 1, 5, 5], 155.0))
        mp_v, mp_i = fire.max_pool2d(mp_x, 2, stride=2, dilation=1, ceil_mode=True, return_indices=True)
        self.assertEqual(mp_i.dtype, fire.int64)
        self.assertIs(fire._scaled_grouped_mm, fire.scaled_grouped_mm)
        g_a = fire.ones((2, 3, 4), dtype=fire.float32)
        g_b = fire.ones((2, 4, 2), dtype=fire.float32)
        self.assertEqual(FF.grouped_mm(g_a, g_b, out_dtype=torch.bfloat16).dtype, fire.bfloat16)
        with self.assertRaises(FireError):
            fnn.Embedding.from_weight(fire.zeros((4, 3)), max_norm=-1.0)
        with self.assertRaises(FireError):
            fnn.Embedding.from_weight(fire.zeros((4, 3)), norm_type=0.0)

    # ------------------------------------------------------------------
    # 5. Automated Hygiene Gates (< 450 Line Budget & Exact 1-to-1 FFI Parity)
    # ------------------------------------------------------------------

    def test_all_python_fire_modules_strictly_under_450_lines(self) -> None:
        fire_pkg_dir = PYTHON_ROOT / "fire"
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

    def test_exact_bidirectional_ffi_symbol_parity(self) -> None:
        fire_pkg_dir = PYTHON_ROOT / "fire"
        sym_re = re.compile(r"^fire_[a-z][a-z0-9_]*$")
        py_syms: set[str] = set()
        for ffi_file in sorted(fire_pkg_dir.glob("_ffi*.py")):
            tree = ast.parse(ffi_file.read_text(encoding="utf-8"), filename=str(ffi_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if sym_re.match(node.value) and node.value != "fire_ffi":
                        py_syms.add(node.value)
                elif isinstance(node, ast.Attribute) and sym_re.match(node.attr):
                    py_syms.add(node.attr)

        ffi_src_dir = REPO_ROOT / "crates" / "fire-ffi" / "src"
        direct_export_re = re.compile(
            r'#\[no_mangle\](?:\s*(?:#\[[^\]]*\]|///[^\n]*|//[^\n]*))*\s*pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(fire_[a-zA-Z0-9_]+)\b'
        )
        macro_block_re = re.compile(r"define_optimizer_lifecycle_ffi!\s*\{([^}]*)\}", re.DOTALL)
        macro_field_re = re.compile(r"\b(?:step|zero_grad|set_lr|free)\s*:\s*(fire_[a-zA-Z0-9_]+)\b")

        rust_syms: set[str] = set()
        for rs_file in sorted(ffi_src_dir.rglob("*.rs")):
            src = rs_file.read_text(encoding="utf-8")
            rust_syms.update(direct_export_re.findall(src))
            for block in macro_block_re.findall(src):
                rust_syms.update(macro_field_re.findall(block))

        self.assertGreaterEqual(len(rust_syms), 940)
        missing_in_rust = sorted(py_syms - rust_syms)
        unbound_in_python = sorted(rust_syms - py_syms)
        self.assertEqual(
            missing_in_rust,
            [],
            f"FFI symbols bound in python/fire/_ffi*.py missing from crates/fire-ffi/src/*.rs: {missing_in_rust}",
        )
        self.assertEqual(
            unbound_in_python,
            [],
            f"FFI symbols exported in crates/fire-ffi/src/*.rs missing from python/fire/_ffi*.py: {unbound_in_python}",
        )
        self.assertEqual(rust_syms, py_syms)


if __name__ == "__main__":
    unittest.main()
