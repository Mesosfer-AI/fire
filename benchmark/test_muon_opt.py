import ctypes as ct
import math
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

BENCH_DIR = str(Path(__file__).resolve().parent)
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import native_muon


class _FakeStorage:
    def __init__(self, ptr):
        self._ptr = ptr

    def data_ptr(self):
        return self._ptr


class _FakeTensor:
    def __init__(self, shape, base, *, storage_offset=0, device="cuda:0",
                 dtype="float32", contiguous=True, requires_grad=True,
                 fail_data_ptr=False):
        self.shape = tuple(shape)
        self._base = base
        self.storage_offset = storage_offset
        self.device = device
        self.dtype = dtype
        self._contiguous = contiguous
        self.requires_grad = requires_grad
        self.fail_data_ptr = fail_data_ptr
        self.grad = None
        self.data_ptr_calls = 0
        self.untyped_storage_calls = 0
        self.contiguous_calls = 0

    def is_contiguous(self):
        return self._contiguous

    def contiguous(self):
        self.contiguous_calls += 1
        return _FakeTensor(self.shape, self._base + 4096, device=self.device,
                           dtype=self.dtype, contiguous=True,
                           requires_grad=self.requires_grad)

    def data_ptr(self):
        self.data_ptr_calls += 1
        if self.fail_data_ptr:
            raise RuntimeError("data_ptr unavailable")
        return self._base + 4 * self.storage_offset if self._base else 0

    def untyped_storage(self):
        self.untyped_storage_calls += 1
        return _FakeStorage(self._base)

    def select(self, dim, index):
        assert dim == 0
        stride = math.prod(self.shape[1:])
        return _FakeTensor(self.shape[1:], self._base,
                           storage_offset=self.storage_offset + index * stride,
                           device=self.device, dtype=self.dtype,
                           contiguous=self._contiguous,
                           requires_grad=self.requires_grad)


class _FakeFire:
    float32 = "float32"

    def __init__(self):
        self._next_ptr = 0x10000000

    def _alloc(self, numel):
        ptr = self._next_ptr
        nbytes = max(256, ((numel * 4 + 255) // 256) * 256)
        self._next_ptr += nbytes
        return ptr

    def stack(self, tensors):
        shape = (len(tensors),) + tuple(tensors[0].shape)
        return _FakeTensor(shape, self._alloc(math.prod(shape)), dtype=self.float32)

    def zeros(self, shape, device="cuda", dtype=None):
        return _FakeTensor(shape, self._alloc(math.prod(shape)),
                           device=device, dtype=dtype or self.float32)

    def empty(self, shape, device="cuda", dtype=None):
        return _FakeTensor(shape, self._alloc(math.prod(shape)),
                           device=device, dtype=dtype or self.float32)


class _FakeFn:
    def __init__(self, handler):
        self.argtypes = None
        self._handler = handler

    def __call__(self, *args):
        return self._handler(*args)


class _FakeLib:
    def __init__(self):
        self.muon_calls = []
        self.closed = []
        self.init_muon = _FakeFn(self._init_muon)
        self.close_muon = _FakeFn(self._close_muon)
        self.muon = _FakeFn(self._muon)

    def _init_muon(self, handle_ptr):
        handle_ptr._obj.value = 0xDEADBEEF
        return 0

    def _close_muon(self, handle):
        self.closed.append(handle)
        return 0

    def _muon(self, *args):
        self.muon_calls.append(args)
        return 0


class WorkspacePlanTests(unittest.TestCase):
    def test_workspace_plan_tc_levels_alignment_and_bounds(self):
        cases = [
            (13, 768, 768, 1),
            (5, 768, 3072, 3),
            (5, 3072, 768, 3),
        ]
        for b, r, c, chunk in cases:
            d, l = min(r, c), max(r, c)
            tile0, cap0 = native_muon.workspace_plan(b, r, c, chunk, compact=True, tc=False)
            tile1_bool, cap1_bool = native_muon.workspace_plan(b, r, c, chunk, compact=True, tc=True)
            tile1_int, cap1_int = native_muon.workspace_plan(b, r, c, chunk, compact=True, tc=1)
            tile2, cap2 = native_muon.workspace_plan(b, r, c, chunk, compact=True, tc=2)

            self.assertEqual(tile0, tile1_bool)
            self.assertEqual(tile1_bool, tile1_int)
            self.assertEqual(cap1_bool, cap1_int)
            self.assertEqual(tile2, tile1_int)

            # chunk == 1 needs no s2 buffer, so tc=2 matches tc=1.
            # chunk > 1 reserves one extra d*d FP16 buffer (d*d // 2 FP32 elements per tile).
            expected_extra = 0 if chunk == 1 else tile2 * (d * d // 2)
            self.assertEqual(cap2, cap1_int + expected_extra)
            self.assertGreater(cap1_int, cap0)

            for count in range(1, tile2 + 1):
                size = count * d * l
                small = count * d * d
                norms_offset = count * (2 * r * c + d * d + l)
                sx_offset_f32 = norms_offset + ((count + 7) // 8) * 8
                sx_byte_offset = sx_offset_f32 * 4
                sm_byte_offset = sx_byte_offset + size * 2
                s2_byte_offset = sm_byte_offset + small * 2

                # Verify 16-byte alignment of sx, sm, and s2 relative to 256-byte aligned work.
                self.assertEqual(sx_byte_offset % 16, 0)
                self.assertEqual(sm_byte_offset % 16, 0)
                self.assertEqual(s2_byte_offset % 16, 0)

                end_tc1_f32 = sx_offset_f32 + (size + small) // 2
                end_tc2_f32 = sx_offset_f32 + (size + (2 if chunk > 1 else 1) * small) // 2
                self.assertLessEqual(end_tc1_f32, cap1_int)
                self.assertLessEqual(end_tc2_f32, cap2)

    def test_workspace_plan_rejects_invalid_tc_configs(self):
        with self.assertRaises(ValueError):
            native_muon.workspace_plan(2, 768, 768, 1, compact=False, tc=2)
        with self.assertRaises(ValueError):
            native_muon.workspace_plan(2, 768, 768, 1, compact=True, tc=3)
        with self.assertRaises(ValueError):
            native_muon.workspace_plan(2, 768, 768, 1, compact=True, tc=-1)
        with self.assertRaises(ValueError):
            native_muon.workspace_plan(2, 768, 1536, 1, compact=True, tc=2)


class PointerTests(unittest.TestCase):
    def test_pointer_uses_data_ptr_without_double_adding_offset(self):
        t = _FakeTensor((4, 4), base=0x2000, storage_offset=16)
        ptr = native_muon.pointer(t)
        self.assertEqual(ptr, 0x2000 + 4 * 16)
        self.assertEqual(t.data_ptr_calls, 1)
        self.assertEqual(t.untyped_storage_calls, 0)

    def test_pointer_falls_back_to_untyped_storage_when_data_ptr_raises(self):
        t = _FakeTensor((4, 4), base=0x4000, storage_offset=12, fail_data_ptr=True)
        ptr = native_muon.pointer(t)
        self.assertEqual(ptr, 0x4000 + 4 * 12)
        self.assertEqual(t.data_ptr_calls, 1)
        self.assertEqual(t.untyped_storage_calls, 1)

    def test_pointer_validates_device_contiguity_and_nonzero_address(self):
        with self.assertRaises(ValueError):
            native_muon.pointer(_FakeTensor((4, 4), base=0x1000, device="cpu"))
        with self.assertRaises(ValueError):
            native_muon.pointer(_FakeTensor((4, 4), base=0x1000, contiguous=False))
        with self.assertRaises(ValueError):
            native_muon.pointer(_FakeTensor((4, 4), base=0, storage_offset=8))
        with self.assertRaises(ValueError):
            native_muon.pointer(_FakeTensor((4, 4), base=0, storage_offset=8, fail_data_ptr=True))


class EngineTests(unittest.TestCase):
    def _build_engine(self, tc_env, shapes):
        fire = _FakeFire()
        fake_lib = _FakeLib()
        groups = []
        for b, r, c in shapes:
            params = [_FakeTensor((r, c), fire._alloc(r * c), dtype=fire.float32) for _ in range(b)]
            groups.append(dict(params=params, ns_steps=5, momentum=0.95, beta2=0.95,
                               lr=0.02, weight_decay=0.01))
        coeff = [[1.0, -0.5, 0.25]] * 5

        nn_ext = types.ModuleType("fire.nn_utils_ext")
        def _swap_data(p, view, req_grad, name):
            p._base = view._base
            p.storage_offset = view.storage_offset
        nn_ext._swap_data = _swap_data
        fire_pkg = types.ModuleType("fire")
        fire_pkg.nn_utils_ext = nn_ext

        env = {
            "FIRE_MUON_SYMMETRIC": "1",
            "FIRE_MUON_COMPACT": "1",
            "FIRE_MUON_POLAR": "0",
            "FIRE_MUON_TC": tc_env,
        }
        with mock.patch.dict(os.environ, env, clear=False), \
             mock.patch.dict(sys.modules, {"fire": fire_pkg, "fire.nn_utils_ext": nn_ext}), \
             mock.patch.object(native_muon.ct, "CDLL", return_value=fake_lib):
            engine = native_muon.Engine(fire, groups, coeff, gram=True)
        return engine, fake_lib, fire, groups

    def test_engine_caches_pointers_forwards_grad_scale_and_tc_levels(self):
        shapes = [(2, 768, 768), (2, 768, 3072)]
        engine1, lib1, fire1, groups1 = self._build_engine("1", shapes)
        engine2, lib2, fire2, groups2 = self._build_engine("2", shapes)

        self.assertIs(engine1.stats["tc"], True)
        self.assertEqual(engine1.stats["tc_level"], 1)
        self.assertIs(engine2.stats["tc"], True)
        self.assertEqual(engine2.stats["tc_level"], 2)
        self.assertEqual(engine1.grad_scale, 1.0)
        self.assertEqual(len(lib1.muon.argtypes), 20)
        self.assertIs(lib1.muon.argtypes[-1], ct.c_float)

        # TC=2 reserves extra s2 capacity for the rectangular chunk=3 group.
        self.assertGreater(engine2.stats["workspace_bytes"], engine1.stats["workspace_bytes"])

        # Verify persistent pointer caching: compute() must not re-query weights/mom/var/work pointers.
        for engine, lib, fire, groups, expected_compact in [
            (engine1, lib1, fire1, groups1, 2),
            (engine2, lib2, fire2, groups2, 3),
        ]:
            engine.grad_scale = 0.125
            for group in groups:
                weights, mom, var, chunk, tile, compact, w_ptr, m_ptr, v_ptr = engine.groups[id(group)]
                self.assertEqual(w_ptr, weights._base)
                self.assertEqual(m_ptr, mom._base)
                self.assertEqual(v_ptr, var._base)
                self.assertEqual(engine.work_ptr, engine.work._base)

                before = (
                    weights.data_ptr_calls,
                    mom.data_ptr_calls,
                    var.data_ptr_calls,
                    engine.work.data_ptr_calls,
                )
                r, c = weights.shape[1:]
                grads = [_FakeTensor((r, c), fire._alloc(r * c), dtype=fire.float32)
                         for _ in range(weights.shape[0])]
                engine.compute(group, grads, None, 0)
                after = (
                    weights.data_ptr_calls,
                    mom.data_ptr_calls,
                    var.data_ptr_calls,
                    engine.work.data_ptr_calls,
                )
                self.assertEqual(after, before)

                call = lib.muon_calls[-1]
                self.assertEqual(call[2], w_ptr)
                self.assertEqual(call[3], m_ptr)
                self.assertEqual(call[4], v_ptr)
                self.assertEqual(call[5], engine.work_ptr)
                self.assertEqual(call[17], expected_compact)
                self.assertAlmostEqual(call[19], 0.125)

    def test_engine_reduce_skips_contiguous_on_contiguous_grads(self):
        engine, _, fire, groups = self._build_engine("1", [(2, 768, 768)])
        group = groups[0]
        g0 = _FakeTensor((768, 768), fire._alloc(768 * 768), contiguous=True)
        g1 = _FakeTensor((768, 768), fire._alloc(768 * 768), contiguous=False)
        group["params"][0].grad = g0
        group["params"][1].grad = g1

        reduced = engine.reduce(group, world_size=1)
        self.assertIs(reduced[0], g0)
        self.assertEqual(g0.contiguous_calls, 0)
        self.assertIsNot(reduced[1], g1)
        self.assertEqual(g1.contiguous_calls, 1)
        self.assertTrue(reduced[1].is_contiguous())

    def test_engine_rejects_invalid_tc_env(self):
        with self.assertRaises(ValueError):
            self._build_engine("3", [(2, 768, 768)])
        with self.assertRaises(ValueError):
            self._build_engine("invalid", [(2, 768, 768)])


if __name__ == "__main__":
    unittest.main()
