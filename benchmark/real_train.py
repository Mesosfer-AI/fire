"""Paired D12 training on fixed ClimbMix token streams in fresh processes."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import worker
from real_data import ROOT
from run import worker_env


def install_torch_projection(model, torch):
    """Match Fire's output and gradient dtypes for paired ClimbMix runs."""
    class Project(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            # The out_dtype variant has no native derivative on Colab.
            return torch.mm(x, w.t(), out_dtype=torch.float32)

        @staticmethod
        def backward(ctx, grad):
            x, w = ctx.saved_tensors
            g = grad.half()
            return g @ w, g.t() @ x

    for block in model.transformer.h:
        proj = block.mlp.c_proj

        def forward(x, layer=proj):
            y = Project.apply(x.flatten(0, -2), layer.weight.to(x.dtype))
            return y.view(*x.shape[:-1], -1)

        proj.forward = forward


def train(framework, seed, steps, snapshot, *, recovery=None, probe=None):
    from benchmark_nanochat_colab_t4 import (
        configure_fp16_mlp, install_fp32_backout, install_fused_adamw,
        install_scaled_mlp, make_nanochat_config,
    )
    m, sync = worker.suite._load_mod(framework, "float16")
    from nanochat.gpt import GPT
    fire = framework == "fire"
    m.manual_seed(seed)
    m.cuda.manual_seed_all(seed)
    cfg, b, t = make_nanochat_config("d12")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    if fire or recovery is not None:
        with np.load(snapshot, allow_pickle=False) as weights, m.no_grad():
            if set(weights.files) != {k for k, _ in model.named_parameters()}:
                raise ValueError("Snapshot parameters differ from D12")
            for name, dst in model.named_parameters():
                src = np.ascontiguousarray(weights[name]).reshape(tuple(dst.shape))
                dst.copy_(m.from_numpy(src).to(device="cuda", dtype=dst.dtype))
    else:
        np.savez(snapshot, **{k: v.detach().cpu().numpy() for k, v in model.named_parameters()})
    if fire:
        install_fused_adamw(m)
        configure_fp16_mlp(model, m, "fire", "float16", "d12")
        if getattr(probe, "fp32_dw", False):
            from benchmark_nanochat_colab_t4 import install_fp32_weight_grad
            install_fp32_weight_grad(model)
    else:
        # Match Fire's precision boundaries while keeping eager PyTorch operators.
        install_scaled_mlp(model, m, restore_fp32=True)
        if recovery is not None and recovery.fp32_dw:
            from torch_d12 import install_fp32_weight_grad
            install_fp32_weight_grad(model)
        elif os.getenv("FIRE_NANOCHAT_FP32_PROJ", "1") == "1":
            install_torch_projection(model, m)
        install_fp32_backout(model, full_stream=True)
    opt = model.setup_optimizer()
    engine = None
    if fire:
        import native_muon
        engine = native_muon.install(m, opt, "gram", return_engine=True)
        assert engine.stats["tc"]
    with np.load(ROOT / "batches.npz", allow_pickle=False) as data:
        train_xy, val_xy = data["train"], data["val"]
    assert train_xy.shape[1] >= steps and train_xy.shape[2:] == (b, t)

    def batch_loss(xy, i):
        x, y = [m.from_numpy(a[i]).to(device="cuda", dtype=m.int64) for a in xy]
        return model(x, targets=y)

    def validate():
        with m.no_grad():
            values = [float(batch_loss(val_xy, j).item()) for j in range(val_xy.shape[1])]
        if not all(map(math.isfinite, values)):
            raise FloatingPointError("non-finite validation loss")
        return sum(values)/len(values)

    start = 0
    if recovery:
        start = recovery.initialize(m, model, opt, engine, seed, train_xy, val_xy)
    losses = []
    validation = {start: validate()}
    step_ms = getattr(probe, "step_ms", None)
    if step_ms is not None:
        sync()
    for i in range(start, steps):
        if step_ms is not None:
            step_start = time.perf_counter()
        if probe is not None:
            probe.begin(i + 1)
        loss = batch_loss(train_xy, i)
        value = float(loss.item())
        if probe is not None:
            probe.loss(value)
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite train loss after {i} updates")
        losses.append(value)
        scaler = getattr(probe, "scaler", None)
        if scaler is None:
            loss.backward()
        else:
            for attempt in range(25):
                probe.loss_scale = scaler.scale
                (loss * scaler.scale).backward()
                if scaler.unscale():
                    break
                opt.zero_grad(set_to_none=True)
                probe.retry()
                loss = batch_loss(train_xy, i)
                if float(loss.item()) != value:
                    raise RuntimeError("Retry changed the forward loss")
            else:
                raise FloatingPointError(f"Persistent gradient overflow at update {i+1}")
        if probe is not None:
            probe.gradients()
        opt.step()
        if probe is not None:
            probe.updated()
        opt.zero_grad(set_to_none=True)
        sync()
        if step_ms is not None:
            step_ms.append((time.perf_counter() - step_start) * 1000)
        if recovery and i+1 == recovery.split:
            recovery.save()
        if (i+1) % 50 == 0 or i+1 == steps:
            validation[i+1] = validate()
            print(json.dumps(dict(framework=framework, seed=seed, updates=i+1,
                                  train20=float(np.mean(losses[-20:])),
                                  validation=validation[i+1])), flush=True)
    result = dict(framework=framework, seed=seed, train=losses, val=validation)
    if recovery:
        result["final_sha256"] = recovery.digest()
        return result
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", nargs="+", type=int, default=[73, 42, 123])
    parser.add_argument("--worker", choices=["fire", "pytorch"])
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 300:
        parser.error("Use 1 to 300 updates")
    if args.worker:
        train(args.worker, args.seeds[0], args.steps, args.snapshot)
        return
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TC_ATTN_BWD="1",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608", FIRE_CUDA_STACK_INDEXING="1",
               FIRE_MUON_SYMMETRIC="1", FIRE_MUON_COMPACT="1", FIRE_MUON_POLAR="0",
               FIRE_MUON_TC="1", FIRE_NANOCHAT_SCALE_MLP="fused",
               FIRE_NANOCHAT_FP32_RESIDUAL="1", FIRE_NANOCHAT_FP32_RESTORE="1",
               FIRE_NANOCHAT_FUSED_RMS="1")
    failed = False
    for seed in args.seeds:
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "weights.npz"
            for framework in ("pytorch", "fire"):
                print("Start", seed, framework, flush=True)
                result = subprocess.run([sys.executable, "-u", __file__, "--worker", framework,
                                         "--seeds", str(seed), "--steps", str(args.steps),
                                         "--snapshot", str(snapshot)], env=env)
                if result.returncode:
                    failed = True
                    if not snapshot.exists():
                        break
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
