from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lr_schedule import Schedule
from optimizer_study import Probe


class ScheduleTest(unittest.TestCase):
    def test_decay_scales_all_live_groups_after_x0_cap(self):
        rates = [0.004, 0.2, 0.1, 0.005, 0.5, 0.2, 0.02, 0.02, 0.02, 0.02]
        groups = [dict(lr=lr, params=[object()], kind="adamw" if i < 6 else "muon")
                  for i, lr in enumerate(rates)]
        opt = SimpleNamespace(param_groups=groups)
        model = SimpleNamespace(x0_lambdas=groups[4]["params"][0], named_parameters=lambda: [])
        engine = SimpleNamespace(groups={id(g): None for g in groups[6:]}, stats={"layouts": []})
        probe = Probe(SimpleNamespace(mode="decay", steps=3000, x0_cap=0.05, diagnose=False))
        with patch("optimizer_study.LambdaProbe") as lambdas, patch("muon_ratio.MuonProbe"):
            lambdas.return_value.sample.return_value = {}
            probe.initialize(None, model, opt, engine, 42, memoryview(b"a"), memoryview(b"b"))

        rates[4] = 0.05
        for step in range(1, 3001):
            probe.begin(step)
            expected = 1 - (step - 1) * (0.9 / 2999)
            self.assertAlmostEqual(probe.scale, expected)
            for group, base in zip(groups, rates):
                self.assertAlmostEqual(group["lr"], base * expected)

    def test_existing_schedules(self):
        opt = SimpleNamespace(param_groups=[dict(lr=0.2)])
        for mode, scales in [("constant", [1] * 5), ("warmup_decay", [0.5, 1, 1, 0.55, 0.1])]:
            schedule = Schedule(opt, None, 40, mode)
            for step, scale in zip([1, 2, 20, 30, 40], scales):
                self.assertAlmostEqual(schedule.begin(step), scale)
                self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.2 * scale)
