"""Exercise the training loop with a deterministic clock and no GPU."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import real_train


class StepTimingTest(unittest.TestCase):
    def test_sample_includes_retry_and_sync_but_excludes_validation(self):
        elapsed = 0

        def tick(*args, **kwargs):
            nonlocal elapsed
            elapsed += 1
            return 1.0

        suite = MagicMock()
        suite.make_nanochat_config.return_value = (None, 1, 1)
        gpt = MagicMock()
        model = gpt.GPT.return_value
        model.return_value.item.side_effect = tick
        model.setup_optimizer.return_value.zero_grad.side_effect = tick
        probe = MagicMock(step_ms=[])
        probe.begin.side_effect = tick
        probe.scaler.unscale.side_effect = [False, True, True]

        with (
            TemporaryDirectory() as folder,
            patch.dict(sys.modules, {"benchmark_nanochat_colab_t4": suite, "nanochat.gpt": gpt}),
            patch.object(real_train.worker.suite, "_load_mod", return_value=(MagicMock(), tick)),
            patch.object(real_train, "ROOT", Path(folder)),
            patch("time.perf_counter", lambda: elapsed),
            patch("builtins.print"),
        ):
            xy = np.zeros((2, 2, 1, 1), dtype=np.int64)
            np.savez(Path(folder) / "batches.npz", train=xy, val=xy)
            real_train.train("pytorch", 42, 2, Path(folder) / "weights.npz", probe=probe)

        # Each step has begin, loss, zero_grad, sync. Retry adds zero_grad and loss.
        self.assertEqual(probe.step_ms, [6000, 4000])
        self.assertEqual(elapsed, 15)  # Four validation losses and one initial sync.
