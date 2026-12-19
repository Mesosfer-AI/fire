"""Eager PyTorch counterpart of the stable Fire D12 run."""
from functools import partial
import hashlib
from pathlib import Path

import torch

from dynamic_scaler import DynamicScaler
from lr_schedule import Schedule
from release_d12 import Recovery


def mm32(x, w):
    if x.is_cuda:
        return torch.mm(x, w, out_dtype=torch.float32)
    return x.float() @ w.float()


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, fp32_out):
        w = weight.half()
        ctx.save_for_backward(x, w)
        return mm32(x, w.t()) if fp32_out else x @ w.t()

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dy = grad.half()
        dx = dy @ w if ctx.needs_input_grad[0] else None
        return dx, mm32(dy.t(), x), None


def install_fp32_weight_grad(model):
    from nanochat.gpt import Linear as NanoLinear

    def project(weight, fp32_out, x):
        y = Linear.apply(x.reshape(-1, x.shape[-1]), weight, fp32_out)
        return y.view(*x.shape[:-1], -1)

    projections = {block.mlp.c_proj for block in model.transformer.h}
    layers = [layer for layer in model.modules() if isinstance(layer, NanoLinear)]
    if len(layers) < 6 * len(projections):
        raise RuntimeError("Missing D12 linear layers")
    for layer in layers:
        if layer.bias is not None or layer.weight.dtype != torch.float32:
            raise ValueError("Expected bias-free FP32 master weights")
        layer.forward = partial(project, layer.weight, layer in projections)


class TorchScaler(DynamicScaler):
    def __init__(self, model):
        self.params = list(model.parameters())
        self.scale, self.good_steps = 256., 0
        self.flag = torch.zeros(1, device=self.params[0].device)
        self.inverse = torch.empty_like(self.flag)

    def unscale(self):
        groups = {}
        for p in self.params:
            if p.grad is not None:
                groups.setdefault(p.grad.dtype, []).append(p.grad)
        if not groups:
            raise RuntimeError("No gradients to unscale")
        self.flag.zero_()
        self.inverse.fill_(1 / self.scale)
        for grads in groups.values():
            torch._amp_foreach_non_finite_check_and_unscale_(grads, self.flag, self.inverse)
        return self.update(self.flag.item() == 0)


class TorchProbe(Recovery):
    def __init__(self, horizon):
        super().__init__(None, 0, False, 1., schedule_steps=horizon)
        self.step_ms, self.retries, self.growth = [], [], []

    def initialize(self, mod, model, opt, engine, seed, train, val):
        self.fire, self.opt = mod, opt
        self.params = dict(model.named_parameters())
        self.ids = []  # NanoChat keeps all optimizer state in opt.state.
        group, = [g for g in opt.param_groups if any(p is model.x0_lambdas for p in g["params"])]
        if group["kind"] != "adamw" or len(group["params"]) != 1:
            raise ValueError("Expected a dedicated x0_lambdas AdamW group")
        group["lr"] = min(group["lr"], 0.05)
        self.schedule = Schedule(opt, None, self.schedule_steps, "decay")
        self.scaler = TorchScaler(model)
        h = hashlib.sha256()
        for batch in (train, val):
            h.update(batch.tobytes())
        self.batches = h.hexdigest()
        return 0


def run(seed, steps, snapshot: Path, horizon):
    import real_train
    probe = TorchProbe(horizon)
    result = real_train.train("pytorch", seed, steps, snapshot, recovery=probe, probe=probe)
    result.update(step_ms=probe.step_ms, retries=probe.retries, growth=probe.growth,
                  scaler=probe.scaler.state_dict(), scaler_kernel="torch_amp_foreach",
                  base_lr=probe.schedule.base, mode=probe.schedule.mode, fp32_dw=probe.fp32_dw,
                  dynamic_scale=True, library=torch.__file__, batches=probe.batches)
    return result
