"""CPU checks for CUDA dispatch, pointer resolution, deferred unscale, and training wiring."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import dynamic_scaler


def _fake_fire(flag_ptr=0x9000):
    flag_calls = []

    def flag_data_ptr():
        flag_calls.append(1)
        return flag_ptr

    flag = SimpleNamespace(data_ptr=flag_data_ptr)
    fire = SimpleNamespace(
        empty=lambda *args, **kw: flag,
        int32="int32",
        float16="float16",
        float32="float32",
    )
    return fire, flag_calls


def _fake_grad(ptr, numel, dtype="float32", *, device="cuda:0", offset=0, raise_data_ptr=False):
    def data_ptr():
        if raise_data_ptr:
            raise RuntimeError("legacy wheel without tensor.data_ptr()")
        return ptr

    storage = SimpleNamespace(data_ptr=lambda: ptr)
    return SimpleNamespace(
        numel=numel,
        dtype=dtype,
        device=device,
        storage_offset=offset,
        is_contiguous=lambda: True,
        data_ptr=data_ptr,
        untyped_storage=lambda: storage,
    )


class ScalerDispatchTest(unittest.TestCase):
    def test_legacy_switch_works_after_kernel_is_cached(self):
        lib = SimpleNamespace(unscale=SimpleNamespace(), unscale_fused=SimpleNamespace())
        fire = SimpleNamespace(empty=lambda *args, **kw: None, int32="int32")
        model = SimpleNamespace(parameters=lambda: [])
        dynamic_scaler._kernel.cache_clear()
        self.addCleanup(dynamic_scaler._kernel.cache_clear)
        with patch.dict("sys.modules", fire=fire), patch.dict(os.environ), \
                patch("dynamic_scaler.subprocess.run"), patch("dynamic_scaler.ct.CDLL", return_value=lib):
            os.environ.pop("FIRE_SCALER_LEGACY", None)
            self.assertIs(dynamic_scaler.DynamicScaler(model)._unscale, lib.unscale_fused)
            os.environ["FIRE_SCALER_LEGACY"] = "1"
            self.assertIs(dynamic_scaler.DynamicScaler(model)._unscale, lib.unscale)

    def test_grad_ptr_uses_direct_data_ptr_without_double_offset_and_falls_back(self):
        # Tensor.data_ptr() already includes storage_offset; must not add it again.
        direct = _fake_grad(0x2000, 16, "float32", offset=10)
        self.assertEqual(dynamic_scaler._grad_ptr(direct, False), 0x2000)
        self.assertEqual(dynamic_scaler._grad_ptr(direct, True), 0x2000)

        # Fallback adds elem_size * storage_offset when data_ptr() raises.
        fb_f32 = _fake_grad(0x3000, 16, "float32", offset=10, raise_data_ptr=True)
        fb_f16 = _fake_grad(0x3000, 16, "float16", offset=10, raise_data_ptr=True)
        self.assertEqual(dynamic_scaler._grad_ptr(fb_f32, False), 0x3000 + 40)
        self.assertEqual(dynamic_scaler._grad_ptr(fb_f16, True), 0x3000 + 20)

        # Missing data_ptr attribute also falls back cleanly.
        no_attr = SimpleNamespace(storage_offset=5, untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 0x4000))
        self.assertEqual(dynamic_scaler._grad_ptr(no_attr, False), 0x4020 - 12)

        # Null storage pointer raises even when storage_offset is non-zero.
        null_direct = _fake_grad(0, 8, "float32", offset=4)
        null_fb = _fake_grad(0, 8, "float32", offset=4, raise_data_ptr=True)
        with self.assertRaises(ValueError):
            dynamic_scaler._grad_ptr(null_direct, False)
        with self.assertRaises(ValueError):
            dynamic_scaler._grad_ptr(null_fb, False)

    def test_deferred_flags_and_legacy_override(self):
        p_def_f32 = SimpleNamespace(grad=_fake_grad(0x1000, 64, "float32", offset=8))
        p_nondef_f32 = SimpleNamespace(grad=_fake_grad(0x2000, 32, "float32"))
        p_def_f16 = SimpleNamespace(grad=_fake_grad(0x3000, 16, "float16"))
        model = SimpleNamespace(parameters=lambda: [p_def_f32, p_nondef_f32, p_def_f16])
        fire, flag_calls = _fake_fire(flag_ptr=0xABCD)
        calls = []

        def fake_kernel(grads, count, inv, flag_ptr):
            calls.append(([(grads[i].data, grads[i].count, grads[i].flags) for i in range(count)], inv, flag_ptr))
            return 0

        with patch.dict("sys.modules", fire=fire), patch.dict(os.environ), \
                patch("dynamic_scaler._kernel", return_value=fake_kernel):
            os.environ["FIRE_SCALER_LEGACY"] = "0"
            scaler = dynamic_scaler.DynamicScaler(model)
            self.assertEqual(len(flag_calls), 0)  # Lazy resolution on first unscale().
            scaler.enable_deferred([id(p_def_f32), id(p_def_f16)])
            self.assertTrue(scaler.unscale())
            self.assertTrue(scaler.unscale())
            self.assertEqual(len(flag_calls), 1)  # Cached after first unscale().
            entries, inv, flag_ptr = calls[0]
            self.assertEqual(entries, [(0x1000, 64, 2), (0x2000, 32, 0), (0x3000, 16, 1)])
            self.assertAlmostEqual(inv, 1.0 / 256.0)
            self.assertEqual(flag_ptr, 0xABCD)
            self.assertAlmostEqual(scaler.grad_scale, 1.0 / 256.0)

            # Under FIRE_SCALER_LEGACY=1, flags=2 must never be emitted and grad_scale stays 1.0.
            calls.clear()
            os.environ["FIRE_SCALER_LEGACY"] = "1"
            legacy_scaler = dynamic_scaler.DynamicScaler(model)
            legacy_scaler.enable_deferred([id(p_def_f32), id(p_def_f16)])
            self.assertEqual(legacy_scaler.deferred_ids, set())
            self.assertTrue(legacy_scaler.unscale())
            entries_leg, _, _ = calls[0]
            self.assertEqual(entries_leg, [(0x1000, 64, 0), (0x2000, 32, 0), (0x3000, 16, 1)])
            self.assertEqual(legacy_scaler.grad_scale, 1.0)

    def test_step_100_growth_boundary_preserves_pre_growth_grad_scale(self):
        p = SimpleNamespace(grad=_fake_grad(0x5000, 128, "float32"))
        model = SimpleNamespace(parameters=lambda: [p])
        fire, _ = _fake_fire()
        seen_inv = []

        def fake_kernel(grads, count, inv, flag_ptr):
            seen_inv.append(inv)
            return 0

        with patch.dict("sys.modules", fire=fire), patch.dict(os.environ), \
                patch("dynamic_scaler._kernel", return_value=fake_kernel):
            os.environ["FIRE_SCALER_LEGACY"] = "0"
            scaler = dynamic_scaler.DynamicScaler(model)
            scaler.enable_deferred([id(p)])
            scaler.scale = 256.0
            scaler.good_steps = 99
            self.assertTrue(scaler.unscale())
            self.assertEqual(seen_inv, [1.0 / 256.0])
            self.assertEqual(scaler.scale, 512.0)
            self.assertEqual(scaler.good_steps, 0)
            self.assertEqual(scaler.grad_scale, 1.0 / 256.0)

    def test_overflow_and_cuda_error_reset_grad_scale(self):
        p = SimpleNamespace(grad=_fake_grad(0x6000, 128, "float32"))
        model = SimpleNamespace(parameters=lambda: [p])
        fire, _ = _fake_fire()
        status_code = [-1]

        def fake_kernel(grads, count, inv, flag_ptr):
            return status_code[0]

        with patch.dict("sys.modules", fire=fire), patch.dict(os.environ), \
                patch("dynamic_scaler._kernel", return_value=fake_kernel):
            os.environ["FIRE_SCALER_LEGACY"] = "0"
            scaler = dynamic_scaler.DynamicScaler(model)
            scaler.enable_deferred([id(p)])
            scaler.scale = 256.0
            scaler.good_steps = 42
            scaler.grad_scale = 1.0 / 256.0

            self.assertFalse(scaler.unscale())
            self.assertEqual(scaler.scale, 128.0)
            self.assertEqual(scaler.good_steps, 0)
            self.assertEqual(scaler.grad_scale, 1.0)

            scaler.grad_scale = 1.0 / 128.0
            status_code[0] = 700
            with self.assertRaises(RuntimeError):
                scaler.unscale()
            self.assertEqual(scaler.grad_scale, 1.0)

    def test_validation_error_resets_stale_grad_scale(self):
        fire, _ = _fake_fire()
        for bad_grad in (
            _fake_grad(0x7000, 64, "bfloat16", device="cuda:0"),
            _fake_grad(0x7000, 64, "float32", device="cpu"),
        ):
            p = SimpleNamespace(grad=bad_grad)
            model = SimpleNamespace(parameters=lambda: [p])
            with patch.dict("sys.modules", fire=fire), patch.dict(os.environ), \
                    patch("dynamic_scaler._kernel", return_value=lambda *a: 0):
                os.environ["FIRE_SCALER_LEGACY"] = "0"
                scaler = dynamic_scaler.DynamicScaler(model)
                scaler.enable_deferred([id(p)])
                scaler.grad_scale = 1.0 / 256.0
                with self.assertRaises(ValueError):
                    scaler.unscale()
                self.assertEqual(scaler.grad_scale, 1.0)


class RealTrainDeferredWiringTest(unittest.TestCase):
    def _run_fire_harness(
        self,
        *,
        probe_cls,
        cover_all=True,
        defer_env="1",
        gradients_override=None,
        include_fallback_muon=False,
    ):
        import real_train

        p_adam = SimpleNamespace(shape=(4,), dtype="float32", copy_=lambda x: None)
        p_muon = SimpleNamespace(shape=(4, 4), dtype="float32", copy_=lambda x: None)
        p_ve_gate = SimpleNamespace(shape=(6, 12), dtype="float32", copy_=lambda x: None)
        g_adam = {"kind": "adamw", "params": [p_adam]}
        g_muon = {"kind": "muon", "params": [p_muon]}
        g_ve_gate = {"kind": "muon", "params": [p_ve_gate]}
        param_groups = [g_adam, g_muon] + ([g_ve_gate] if include_fallback_muon else [])
        named = [("a", p_adam), ("m", p_muon)] + ([("ve_gate", p_ve_gate)] if include_fallback_muon else [])
        params_list = [p for _, p in named]

        observed = {"empty_cache": [], "step_engine_scale": [], "step_getter_scale": [], "deferred_ids": None}
        captured_getter = []

        def fake_install_multi_adamw(m, opt, *, grad_scale_getter=None):
            captured_getter.append(grad_scale_getter)
            return {"enabled": True, "param_ids": {id(p_adam)} if cover_all else set()}

        class FakeScaler:
            def __init__(self):
                self.scale = 256.0
                self.grad_scale = 1.0
                self.deferred_ids = set()

            def enable_deferred(self, ids):
                self.deferred_ids = set(ids)
                observed["deferred_ids"] = set(ids)

            def unscale(self):
                self.grad_scale = (1.0 / 256.0) if self.deferred_ids else 1.0
                return True

        scaler = FakeScaler()
        engine = SimpleNamespace(groups={id(g_muon): ()}, stats={"tc": True}, grad_scale=1.0)

        def opt_step():
            observed["step_engine_scale"].append(engine.grad_scale)
            observed["step_getter_scale"].append(captured_getter[0]())

        opt = SimpleNamespace(param_groups=param_groups, step=opt_step, zero_grad=lambda **kw: None)

        class FakeTensor:
            def to(self, **kw):
                return self

            def item(self):
                return 1.0

            def __mul__(self, other):
                return self

            def backward(self):
                pass

        m = SimpleNamespace(
            manual_seed=lambda s: None,
            cuda=SimpleNamespace(manual_seed_all=lambda s: None),
            no_grad=nullcontext,
            from_numpy=lambda a: FakeTensor(),
            int64="int64",
            empty_cache=lambda dev: observed["empty_cache"].append(dev),
        )

        class FakeGPT:
            def __init__(self, cfg):
                pass

            def init_weights(self):
                pass

            def to(self, dev):
                pass

            def named_parameters(self):
                return list(named)

            def parameters(self):
                return list(params_list)

            def setup_optimizer(self):
                return opt

            def __call__(self, x, targets=None):
                return FakeTensor()

        probe = probe_cls.__new__(probe_cls)
        probe.scaler = scaler
        probe.fp32_dw = False
        probe.split = 999
        probe.initialize = lambda *a, **kw: 0
        probe.begin = lambda step: None
        probe.loss = lambda v: None
        probe.updated = lambda: None
        probe.digest = lambda: "0" * 64
        if gradients_override is not None:
            probe.gradients = gradients_override
        elif probe_cls.__name__ == "Probe":
            probe.trace = False
            probe.active = False
            probe.cast = SimpleNamespace(handles=[])

        bench_mod = SimpleNamespace(
            configure_fp16_mlp=lambda *a, **kw: None,
            get_peak_cpu_mib=lambda: (0.0, 0.0),
            install_fp32_backout=lambda *a, **kw: None,
            install_fused_adamw=lambda *a, **kw: None,
            install_multi_adamw=fake_install_multi_adamw,
            install_scaled_mlp=lambda *a, **kw: None,
            make_nanochat_config=lambda scale: (None, 1, 1),
        )
        native_muon_mod = SimpleNamespace(install=lambda *a, **kw: engine)
        gpt_mod = SimpleNamespace(GPT=FakeGPT)

        with (
            TemporaryDirectory() as folder,
            patch.dict(os.environ, {"FIRE_DEFER_UNSCALE": defer_env}),
            patch.dict(sys.modules, {
                "benchmark_nanochat_colab_t4": bench_mod,
                "nanochat.gpt": gpt_mod,
                "native_muon": native_muon_mod,
            }),
            patch.object(real_train.worker.suite, "_load_mod", return_value=(m, lambda: None)),
            patch.object(real_train, "ROOT", Path(folder)),
            patch("builtins.print"),
        ):
            xy = np.zeros((2, 1, 1, 1), dtype=np.int64)
            np.savez(Path(folder) / "batches.npz", train=xy, val=xy)
            snap = Path(folder) / "weights.npz"
            snap_arrays = {"a": np.zeros((4,), dtype=np.float32), "m": np.zeros((4, 4), dtype=np.float32)}
            if include_fallback_muon:
                snap_arrays["ve_gate"] = np.zeros((6, 12), dtype=np.float32)
            np.savez(snap, **snap_arrays)
            real_train.train("fire", 73, 1, snap, recovery=probe, probe=probe)

        observed["param_ids"] = {"adam": id(p_adam), "muon": id(p_muon), "ve_gate": id(p_ve_gate)}
        return observed, engine, scaler

    def test_real_train_enables_deferred_and_flushes_cpu_cache_for_timed_probe(self):
        from paired_d12 import TimedProbe
        from optimizer_study import Probe

        obs, engine, scaler = self._run_fire_harness(probe_cls=TimedProbe, cover_all=True, defer_env="1")
        self.assertEqual(obs["empty_cache"], ["cpu", "cpu"])
        self.assertIsNotNone(obs["deferred_ids"])
        self.assertEqual(obs["step_engine_scale"], [1.0 / 256.0])
        self.assertEqual(obs["step_getter_scale"], [1.0 / 256.0])
        self.assertEqual(engine.grad_scale, 1.0)
        self.assertEqual(scaler.grad_scale, 1.0)

        # Disabled when FIRE_DEFER_UNSCALE=0.
        obs_off, _, _ = self._run_fire_harness(probe_cls=TimedProbe, cover_all=True, defer_env="0")
        self.assertIsNone(obs_off["deferred_ids"])
        self.assertEqual(obs_off["step_engine_scale"], [1.0])

        # Disabled when coverage is incomplete.
        obs_part, _, _ = self._run_fire_harness(probe_cls=TimedProbe, cover_all=False, defer_env="1")
        self.assertIsNone(obs_part["deferred_ids"])

        # Disabled for diagnostic Probe whose Probe.gradients inspects unscaled gradients.
        obs_diag, _, _ = self._run_fire_harness(probe_cls=Probe, cover_all=True, defer_env="1")
        self.assertIsNone(obs_diag["deferred_ids"])

    def test_instance_monkey_patch_gradients_disables_deferred(self):
        from paired_d12 import TimedProbe

        obs, engine, scaler = self._run_fire_harness(
            probe_cls=TimedProbe,
            cover_all=True,
            defer_env="1",
            gradients_override=lambda: None,
        )
        self.assertIsNone(obs["deferred_ids"])
        self.assertEqual(obs["step_engine_scale"], [1.0])
        self.assertEqual(obs["step_getter_scale"], [1.0])
        self.assertEqual(engine.grad_scale, 1.0)
        self.assertEqual(scaler.grad_scale, 1.0)

    def test_fallback_unaligned_muon_group_enables_deferred_for_covered_params(self):
        from paired_d12 import TimedProbe

        obs, engine, scaler = self._run_fire_harness(
            probe_cls=TimedProbe,
            cover_all=True,
            defer_env="1",
            include_fallback_muon=True,
        )
        ids = obs["param_ids"]
        self.assertEqual(obs["deferred_ids"], {ids["adam"], ids["muon"]})
        self.assertNotIn(ids["ve_gate"], obs["deferred_ids"])
        self.assertEqual(obs["step_engine_scale"], [1.0 / 256.0])
        self.assertEqual(obs["step_getter_scale"], [1.0 / 256.0])
        self.assertEqual(engine.grad_scale, 1.0)
        self.assertEqual(scaler.grad_scale, 1.0)


class BenchScalerPhaseWiringTest(unittest.TestCase):
    def _run_phase(self, mode, *, include_fallback_muon=False):
        import bench_scaler
        import real_data
        import worker

        p_adam = SimpleNamespace(shape=(4,), dtype="float32", copy_=lambda x: None)
        p_muon = SimpleNamespace(shape=(4, 4), dtype="float32", copy_=lambda x: None)
        p_ve_gate = SimpleNamespace(shape=(6, 12), dtype="float32", copy_=lambda x: None)
        g_adam = {"kind": "adamw", "params": [p_adam], "lr": 0.1}
        g_muon = {"kind": "muon", "params": [p_muon], "lr": 0.02}
        g_ve_gate = {"kind": "muon", "params": [p_ve_gate], "lr": 0.02}
        param_groups = [g_adam, g_muon] + ([g_ve_gate] if include_fallback_muon else [])
        named = [("a", p_adam), ("m", p_muon)] + ([("ve_gate", p_ve_gate)] if include_fallback_muon else [])
        params_list = [p for _, p in named]

        obs = {
            "empty_cache": [],
            "multi_adamw_calls": 0,
            "deferred_ids": None,
            "step_engine_scale": [],
            "step_getter_scale": [],
            "phase_engine_scale": [],
            "phase_getter_scale": [],
        }
        captured_getter = []

        def fake_install_multi_adamw(m, opt, *, grad_scale_getter=None):
            obs["multi_adamw_calls"] += 1
            captured_getter.append(grad_scale_getter)
            return {"enabled": True, "param_ids": {id(p_adam)}}

        scalers = []

        class FakeDynamicScaler:
            def __init__(self, model):
                self.scale = 256.0
                self.grad_scale = 1.0
                self.deferred_ids = set()
                self._unscale = SimpleNamespace(__name__="unscale" if mode == "fire_legacy" else "unscale_fused")
                scalers.append(self)

            def enable_deferred(self, ids):
                self.deferred_ids = set(ids)
                obs["deferred_ids"] = set(ids)

            def unscale(self):
                self.grad_scale = (1.0 / 256.0) if self.deferred_ids else 1.0
                return True

        engine = SimpleNamespace(groups={id(g_muon): ()}, stats={"tc": True}, grad_scale=1.0)

        def opt_step():
            obs["step_engine_scale"].append(engine.grad_scale)
            obs["step_getter_scale"].append(captured_getter[0]() if captured_getter else None)

        opt = SimpleNamespace(param_groups=param_groups, step=opt_step, zero_grad=lambda **kw: None)

        def fake_measure_phases(optimizer, sync, read_stats):
            obs["phase_engine_scale"].append(engine.grad_scale)
            obs["phase_getter_scale"].append(captured_getter[0]() if captured_getter else None)
            optimizer.zero_grad(set_to_none=True)
            return {"optimizer_adamw": 1.0, "optimizer_muon": 2.0}, {}

        class FakeTensor:
            def to(self, **kw):
                return self

            def item(self):
                return 1.0

            def __mul__(self, other):
                return self

            def backward(self):
                pass

        m = SimpleNamespace(
            manual_seed=lambda s: None,
            cuda=SimpleNamespace(manual_seed_all=lambda s: None),
            no_grad=nullcontext,
            from_numpy=lambda a: FakeTensor(),
            int64="int64",
            empty_cache=lambda dev: obs["empty_cache"].append(dev),
            reset_peak_memory=lambda dev: None,
            reset_execution_stats=lambda: None,
            execution_stats=lambda: {"cuda_ops": 10, "cpu_ops": 0, "cpu_fallback_ops": 0},
            memory_stats=lambda dev: {"peak_active_bytes": 1048576, "reserved_pooled_bytes": 2097152},
        )

        class FakeGPT:
            def __init__(self, cfg):
                self.x0_lambdas = p_adam

            def init_weights(self):
                pass

            def to(self, dev):
                pass

            def named_parameters(self):
                return list(named)

            def parameters(self):
                return list(params_list)

            def setup_optimizer(self):
                return opt

            def __call__(self, x, targets=None):
                return FakeTensor()

        with TemporaryDirectory() as folder:
            root = Path(folder)
            fire_dir = root / "fire_pkg"
            fire_dir.mkdir()
            lib_path = fire_dir / "libfire_ffi.so"
            lib_path.write_bytes(b"")
            fake_ffi = SimpleNamespace(get_lib=lambda: SimpleNamespace(_name=str(lib_path)))
            fake_fire_mod = SimpleNamespace(__file__=str(fire_dir / "__init__.py"), _ffi=fake_ffi)
            bench_mod = SimpleNamespace(
                configure_fp16_mlp=lambda *a, **kw: None,
                get_peak_cpu_mib=lambda: (100.0, 200.0),
                install_fp32_backout=lambda *a, **kw: None,
                install_fp32_weight_grad=lambda *a, **kw: None,
                install_fused_adamw=lambda *a, **kw: None,
                install_multi_adamw=fake_install_multi_adamw,
                install_scaled_mlp=lambda *a, **kw: None,
                make_nanochat_config=lambda scale: (None, 1, 1),
                measure_optimizer_phases=fake_measure_phases,
            )
            init_path = root / "target" / "p73" / "init.npz"
            init_path.parent.mkdir(parents=True)
            init_arrays = {"a": np.zeros((4,), dtype=np.float32), "m": np.zeros((4, 4), dtype=np.float32)}
            if include_fallback_muon:
                init_arrays["ve_gate"] = np.zeros((6, 12), dtype=np.float32)
            np.savez(init_path, **init_arrays)
            xy = np.zeros((2, 6, 1, 1), dtype=np.int64)
            np.savez(root / "batches.npz", train=xy, val=xy)

            orig_cwd = os.getcwd()
            os.chdir(root)
            try:
                with (
                    patch.dict(os.environ, {"FIRE_DEFER_UNSCALE": "1"}),
                    patch.dict(sys.modules, {
                        "fire": fake_fire_mod,
                        "benchmark_nanochat_colab_t4": bench_mod,
                        "nanochat.gpt": SimpleNamespace(GPT=FakeGPT),
                        "native_muon": SimpleNamespace(install=lambda *a, **kw: engine),
                        "dynamic_scaler": SimpleNamespace(DynamicScaler=FakeDynamicScaler),
                    }),
                    patch.object(worker.suite, "_load_mod", return_value=(m, lambda: None)),
                    patch.object(real_data, "ROOT", root),
                ):
                    res = bench_scaler._worker_phase(mode, 73, warmup=1, steps=2)
            finally:
                os.chdir(orig_cwd)

        obs["param_ids"] = {"adam": id(p_adam), "muon": id(p_muon), "ve_gate": id(p_ve_gate)}
        return res, obs, engine, scalers[0]

    def test_worker_phase_fire_full_vs_fire_legacy_wiring(self):
        _, obs_full, eng_full, sc_full = self._run_phase("fire_full")
        self.assertEqual(obs_full["empty_cache"], ["cpu", "cpu"])
        self.assertEqual(obs_full["multi_adamw_calls"], 1)
        self.assertIsNotNone(obs_full["deferred_ids"])
        # 1 warmup + 2 E2E steps forward 1/256; 2 phase breakdown steps also forward 1/256.
        self.assertEqual(obs_full["step_engine_scale"], [1.0 / 256.0] * 3)
        self.assertEqual(obs_full["step_getter_scale"], [1.0 / 256.0] * 3)
        self.assertEqual(obs_full["phase_engine_scale"], [1.0 / 256.0] * 2)
        self.assertEqual(obs_full["phase_getter_scale"], [1.0 / 256.0] * 2)
        self.assertEqual(eng_full.grad_scale, 1.0)
        self.assertEqual(sc_full.grad_scale, 1.0)

        # Unaligned fallback Muon group (D12 ve_gate.weight) still enables deferred unscale for covered params.
        _, obs_ve, eng_ve, sc_ve = self._run_phase("fire_full", include_fallback_muon=True)
        ve_ids = obs_ve["param_ids"]
        self.assertEqual(obs_ve["deferred_ids"], {ve_ids["adam"], ve_ids["muon"]})
        self.assertNotIn(ve_ids["ve_gate"], obs_ve["deferred_ids"])
        self.assertEqual(obs_ve["step_engine_scale"], [1.0 / 256.0] * 3)
        self.assertEqual(obs_ve["phase_engine_scale"], [1.0 / 256.0] * 2)
        self.assertEqual(eng_ve.grad_scale, 1.0)
        self.assertEqual(sc_ve.grad_scale, 1.0)

        # fire_legacy stays unbatched and non-deferred.
        _, obs_leg, eng_leg, sc_leg = self._run_phase("fire_legacy")
        self.assertEqual(obs_leg["empty_cache"], ["cpu", "cpu"])
        self.assertEqual(obs_leg["multi_adamw_calls"], 0)
        self.assertIsNone(obs_leg["deferred_ids"])
        self.assertEqual(obs_leg["step_engine_scale"], [1.0] * 3)
        self.assertEqual(obs_leg["phase_engine_scale"], [1.0] * 2)
        self.assertEqual(eng_leg.grad_scale, 1.0)
        self.assertEqual(sc_leg.grad_scale, 1.0)


class DynamicCudaArchDetectionTest(unittest.TestCase):
    def test_detect_cuda_arch_env_override(self):
        with patch.dict(os.environ, {"FIRE_CUDA_ARCH": "sm_90"}):
            self.assertEqual(dynamic_scaler._detect_cuda_arch(), "sm_90")

    def test_detect_cuda_arch_from_fire_capability(self):
        for cap, expected in (((8, 9), "sm_89"), ((8, 0), "sm_80")):
            fake_fire = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda dev=0, c=cap: c))
            with patch.dict(os.environ), patch.dict("sys.modules", fire=fake_fire):
                os.environ.pop("FIRE_CUDA_ARCH", None)
                self.assertEqual(dynamic_scaler._detect_cuda_arch(), expected)

    def test_detect_cuda_arch_nvidia_smi_and_fallback(self):
        fake_fire = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda dev=0: (0, 0)))
        with patch.dict(os.environ), patch.dict("sys.modules", fire=fake_fire), \
                patch("dynamic_scaler.subprocess.check_output", return_value="8.9\n"):
            os.environ.pop("FIRE_CUDA_ARCH", None)
            self.assertEqual(dynamic_scaler._detect_cuda_arch(), "sm_89")
        with patch.dict(os.environ), patch.dict("sys.modules", fire=fake_fire), \
                patch("dynamic_scaler.subprocess.check_output", side_effect=FileNotFoundError):
            os.environ.pop("FIRE_CUDA_ARCH", None)
            self.assertEqual(dynamic_scaler._detect_cuda_arch(), "sm_75")

    def test_kernel_passes_detected_arch_to_nvcc(self):
        lib = SimpleNamespace(unscale=SimpleNamespace(), unscale_fused=SimpleNamespace())
        fake_fire = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda dev=0: (8, 9)))
        dynamic_scaler._kernel.cache_clear()
        self.addCleanup(dynamic_scaler._kernel.cache_clear)
        with patch.dict(os.environ), patch.dict("sys.modules", fire=fake_fire), \
                patch("dynamic_scaler.subprocess.run") as run_mock, \
                patch("dynamic_scaler.ct.CDLL", return_value=lib):
            os.environ.pop("FIRE_CUDA_ARCH", None)
            fn = dynamic_scaler._kernel(False)
            self.assertIs(fn, lib.unscale_fused)
            cmd = run_mock.call_args.args[0]
            self.assertIn("-arch=sm_89", cmd)
