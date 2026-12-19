import unittest
from types import SimpleNamespace

from paired_d12 import TimedProbe
from lr_schedule import Schedule


class TestPaired(unittest.TestCase):
    def test_variant_and_lr_horizon(self):
        for name, scale, dw, decay in [
            ("full", True, True, True), ("baseline", False, False, False),
            ("no_scale", False, True, True), ("no_dw", True, False, True),
            ("no_decay", True, True, False),
        ]:
            p = TimedProbe(name, 3000)
            self.assertEqual((p.args.dynamic_scale, p.fp32_dw), (scale, dw))
            opt = SimpleNamespace(param_groups=[{"lr": 0.05}])
            p.schedule = Schedule(opt, None, p.args.steps, p.args.mode)
            p.begin(1000)
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.03501000333 if decay else 0.05)
            p.gradients()
            p.updated()
            self.assertFalse(p.samples)

    def test_duel_workers_isolate_scaler_and_framework(self):
        import paired_d12
        from unittest.mock import patch
        with patch("profile_backward.environment", lambda fire: dict(is_fire=fire, FIRE_SCALER_LEGACY="1")):
            for name, legacy, fire in [("full", "0", True), ("legacy", "1", True), ("pytorch", "0", False)]:
                env = paired_d12.worker_environment(name)
                self.assertEqual((env["FIRE_SCALER_LEGACY"], env["is_fire"]), (legacy, fire))
