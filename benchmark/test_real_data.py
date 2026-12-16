import json
import unittest

import numpy as np

from real_data import BATCH, LENGTH, VOCAB, batches, encode
from real_summary import summarize


class SummaryTests(unittest.TestCase):
    def test_pair_validation(self):
        def row(framework, end, initial=10):
            return json.dumps(dict(framework=framework, seed=73, train=[initial, 8],
                                   val={"0": 10, "2": end}))

        pt, fire = row("pytorch", 8), row("fire", 7)
        self.assertEqual(summarize([pt, fire], [73], 2)["mean_gap"], -1)
        for lines in ([pt], [pt, fire, fire], [pt, row("fire", float("nan"))],
                      [pt, row("fire", 7, 9)]):
            with self.assertRaises(ValueError):
                summarize(lines, [73], 2)


class RealDataTests(unittest.TestCase):
    def test_next_token_targets_across_rows_and_steps(self):
        n = 3 * BATCH * LENGTH
        x, y = batches(range(n+1), 3)
        self.assertEqual(x.shape, (3, BATCH, LENGTH))
        np.testing.assert_array_equal(x.ravel(), np.arange(n))
        np.testing.assert_array_equal(y, x + 1)

    def test_bad_input(self):
        n = BATCH * LENGTH
        for ids in (range(n), [1]*n + [-1], [1]*n + [VOCAB]):
            with self.assertRaises(ValueError):
                batches(ids, 1)

    def test_document_boundaries(self):
        class Encoder:
            def encode(self, text, add_special_tokens):
                self.ids = [int(text)] * 1024
                return self

        (x, y), count = encode(Encoder(), iter(["17", "19", "23"]), 1)
        self.assertEqual(count, 2)
        self.assertEqual(tuple(x.ravel()[1023:1026]), (17, 0, 19))
        self.assertEqual(tuple(y.ravel()[1022:1025]), (17, 0, 19))
