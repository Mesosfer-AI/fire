"""Check matched D12 precision and optimizer controls on CPU or CUDA."""
import unittest

import torch
from torch_d12 import Linear, TorchProbe


class TorchD12Test(unittest.TestCase):
    def test_weight_gradient_keeps_sums_between_half_values(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for fp32 in (True, False):
            x = torch.tensor([[1.], [2**-12]], dtype=torch.half, device=device, requires_grad=True)
            weight = torch.ones((1, 1), device=device, requires_grad=True)
            y = Linear.apply(x, weight, fp32)
            self.assertEqual(y.dtype, torch.float32 if fp32 else torch.half)
            y.sum().backward()
            self.assertEqual(weight.grad.item(), 1 + 2**-12)
            torch.testing.assert_close(x.grad, torch.ones_like(x))

    def test_overflow_restarts_growth_and_preserves_decay(self):
        model = torch.nn.Module()
        model.x0_lambdas = torch.nn.Parameter(torch.ones(1))
        model.other = torch.nn.Parameter(torch.ones(1, dtype=torch.half))
        opt = torch.optim.SGD([dict(params=[model.x0_lambdas], kind="adamw", lr=.4),
                               dict(params=[model.other], lr=.02)])
        probe = TorchProbe(3000)
        probe.initialize(torch, model, opt, None, 42, memoryview(b"a"), memoryview(b"b"))
        probe.begin(1)
        self.assertEqual(probe.schedule.base, (.05, .02))
        scaler = probe.scaler
        model.other.grad = torch.tensor([float("inf")], dtype=torch.half)
        model.x0_lambdas.grad = torch.ones(1)
        self.assertFalse(scaler.unscale())
        self.assertEqual(scaler.scale, 128)
        for i in range(100):
            model.other.grad.fill_(128)
            model.x0_lambdas.grad.fill_(256)
            self.assertTrue(scaler.unscale())
            self.assertEqual(model.other.grad.item(), 1)
            self.assertEqual(model.x0_lambdas.grad.item(), 2)
        self.assertEqual(scaler.scale, 256)
        probe.begin(3000)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], .005)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], .002)
