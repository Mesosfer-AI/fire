import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from trace_default_lr import Trace


class Sample:
    dtype = "f16"

    def __init__(self, values):
        self.values = np.array(values, dtype=np.float32)

    def detach(self):
        return self

    cpu = float = detach

    def numpy(self):
        return self.values


class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.trace = Trace(SimpleNamespace(work=path, split=550, first=586, out=path/"trace"))

    def rows(self):
        return [json.loads(line) for line in self.trace.output.read_text().splitlines()]

    def test_probe_records_first_bad_index_and_finite_peak(self):
        self.trace.begin(588)
        with self.assertRaisesRegex(FloatingPointError, "Step 588"):
            self.trace.inspect("forward", "x", Sample([[2, -9], [np.inf, np.nan]]))
        row, = self.rows()
        self.assertEqual((row["first"], row["peak"], row["nan"], row["nonfinite"]),
                         ([1, 0], 9, 1, 2))

    def test_watcher_keeps_output_and_does_not_log_validation(self):
        y = Sample([-3])
        module = SimpleNamespace(forward=lambda x: y)
        self.trace.watch(module, "head")
        self.assertIs(module.forward(Sample([np.inf])), y)
        self.assertFalse(self.trace.output.exists())
        self.trace.begin(587)
        self.assertIs(module.forward(Sample([2])), y)
        self.assertEqual([r["name"] for r in self.rows()], ["head.in", "head.out"])

    def test_all_invalid(self):
        with self.assertRaises(FloatingPointError):
            self.trace.inspect("gradient", "p", Sample([np.nan, -np.inf]))
        self.assertIsNone(self.rows()[0]["peak"])

    def test_zero_split_starts_from_initial_weights(self):
        self.assertTrue(self.trace.resume)
        fresh = Trace(SimpleNamespace(work=self.trace.output.parent, split=0, first=505,
                                      out=self.trace.output))
        self.assertFalse(fresh.resume)
        fresh.begin(504)
        self.assertFalse(fresh.active)
