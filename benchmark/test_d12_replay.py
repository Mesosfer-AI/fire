import ctypes
import json
import math
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from release_d12 import Recovery
import release_d12


class ReplayTest(unittest.TestCase):
    def test_overflow_retries_once_and_restores_backoff(self):
        value = ctypes.c_float(256)
        grad = SimpleNamespace(numel=1, dtype="f32", device="cuda", storage_offset=0,
                               is_contiguous=lambda: True, untyped_storage=lambda: grad,
                               data_ptr=lambda: ctypes.addressof(value),
                               fill_=lambda x: setattr(value, "value", x))
        x0 = SimpleNamespace(grad=grad)
        model = SimpleNamespace(x0_lambdas=x0, parameters=lambda: [x0], named_parameters=lambda: [])
        engine = SimpleNamespace(groups={}, stats={"layouts": []})
        fire = SimpleNamespace(Tensor=type(None), int32="i32", float32="f32", float16="f16",
                               empty=lambda *a, **k: grad, no_grad=nullcontext,
                               load=lambda path, **kw: json.loads(path.read_text()),
                               save=lambda state, path: path.write_text(json.dumps(state)))

        def kernel(grads, *_):
            return 0 if math.isfinite(ctypes.c_float.from_address(grads[0].data).value) else -1

        def run(resume):
            group = dict(lr=0.5, kind="adamw", params=[x0])
            opt = SimpleNamespace(param_groups=[group], state_dict=lambda: dict(lr=group["lr"]),
                                  load_state_dict=group.update)
            r = Recovery(path, 50, resume, 1.0, schedule_steps=3000, overflow_step=50)
            r.initialize(fire, model, opt, engine, 73, memoryview(b"a"), memoryview(b"b"))
            return r

        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", fire=fire), \
                patch("dynamic_scaler._kernel", return_value=kernel):
            path = Path(tmp) / "test.safetensors"
            ref = run(False)
            for step in range(1, 50):
                ref.begin(step)
                self.assertTrue(ref.scaler.unscale())
            ref.begin(50)
            ref.loss_scale = ref.scaler.scale
            self.assertFalse(ref.scaler.unscale())
            self.assertEqual(value.value, math.inf)
            ref.retry()
            value.value = ref.loss_scale = ref.scaler.scale
            self.assertTrue(ref.scaler.unscale())
            ref.updated()
            ref.save()
            resumed = run(True)
            self.assertEqual(ref.retries, [[50, 256]])
            self.assertEqual(resumed.checkpoint_scaler, dict(scale=128, good_steps=1))
            for step in range(51, 161):
                resumed.begin(step)
                self.assertTrue(resumed.scaler.unscale())
                resumed.updated()
            self.assertEqual(resumed.growth, [[149, 256]])

    def test_restore_keeps_base_rates_and_growth_counter(self):
        # Stand in for CUDA allocation and the Fire tensor serializer on CPU.
        x0 = SimpleNamespace(grad=None)
        model = SimpleNamespace(x0_lambdas=x0, parameters=lambda: [x0], named_parameters=lambda: [])
        engine = SimpleNamespace(groups={}, stats={"layouts": []})
        fire = SimpleNamespace(Tensor=type(None), int32="i32", empty=lambda *a, **k: None,
                               no_grad=nullcontext, load=lambda path, **kw: json.loads(path.read_text()),
                               save=lambda state, path: path.write_text(json.dumps(state)))

        def run(path, resume, horizon=3000):
            group = dict(lr=0.5, kind="adamw", params=[x0])
            opt = SimpleNamespace(param_groups=[group], state_dict=lambda: dict(lr=group["lr"]),
                                  load_state_dict=group.update)
            r = Recovery(path, 150, resume, 1.0, schedule_steps=horizon)
            r.initialize(fire, model, opt, engine, 73, memoryview(b"a"), memoryview(b"b"))
            return r

        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", fire=fire), \
                patch("dynamic_scaler._kernel", return_value=None):
            path = Path(tmp) / "test.safetensors"
            ref = run(path, False)
            for step in range(1, 151):
                ref.begin(step)
                ref.scaler.update(True)
                ref.updated()
            ref.save()
            resumed = run(path, True)
            self.assertEqual(resumed.scaler.state_dict(), dict(scale=512, good_steps=50))
            self.assertEqual(resumed.schedule.base, (0.05,))
            for step in range(151, 221):
                for run_state in (ref, resumed):
                    run_state.begin(step)
                    run_state.scaler.update(True)
                    run_state.updated()
            self.assertAlmostEqual(resumed.opt.param_groups[0]["lr"], 0.05 * (1 - 0.9 * 219 / 2999))
            self.assertEqual(resumed.growth, [[200, 1024.0]])
            self.assertEqual(resumed.digest(), ref.digest())
            with self.assertRaises(ValueError):
                run(path, True, 220)
            state = json.loads(path.read_text())
            state["scaler"]["good_steps"] = 91
            path.write_text(json.dumps(state))
            with self.assertRaises(RuntimeError):
                run(path, True)

    def test_compare_rejects_any_suffix_drift(self):
        ref = dict(train=[1, 2, 3], val={"0": 2, "3": 1}, final_sha256="abc",
                   scaler={"scale": 512}, schedule={"steps": 3000}, growth=[[3, 512]], retries=[])
        resumed = dict(ref, train=[2, 3], val={"1": 2, "3": 1})
        release_d12.compare(ref, resumed, 3, 1, True)
        for key, bad in dict(train=[4, 3], val={"1": 2}, final_sha256="def", scaler={},
                             schedule={}, growth=[], retries=[[3, 512]]).items():
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                release_d12.compare(ref, {**resumed, key: bad}, 3, 1, True)
