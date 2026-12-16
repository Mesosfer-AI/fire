"""Untimed D12 loss traces, one fresh process per mode. Run after benchmark/run.py."""
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import worker
import native_muon


def audit_precision(model, f):
    """Check actual tensor dtypes once in the untimed stability trace."""
    seen = set()

    def audit(module, name, dtype, output_dtype=None):
        forward = module.forward

        def checked(x, *args, **kwargs):
            out = forward(x, *args, **kwargs)
            if x.dtype != dtype or out.dtype != (output_dtype or dtype):
                raise RuntimeError(f"{name}: unexpected {x.dtype} -> {out.dtype}")
            seen.add(name)
            module.forward = forward
            return out

        module.forward = checked

    for i, block in enumerate(model.transformer.h):
        audit(block, f"block{i}", f.float32)
        audit(block.attn, f"attention{i}", f.float16)
        restored = os.getenv("FIRE_NANOCHAT_FP32_RESTORE", "1") == "1"
        audit(block.mlp, f"mlp{i}", f.float16, f.float32 if restored else f.float16)
    return seen


def trace(mode, seed=42, updates=14):
    from benchmark_nanochat_colab_t4 import configure_fp16_mlp, install_fire_torch_compat, install_fused_adamw, make_nanochat_config
    for name in ("rustbpe", "tiktoken"):
        sys.modules[name] = types.ModuleType(name)
    sys.path.insert(0, str(worker.suite.NANOCHAT_DIR))
    os.environ["NANOCHAT_DTYPE"] = "float16"
    f = install_fire_torch_compat(str(worker.ROOT/"python"), compile_mode="eager")
    from nanochat.gpt import GPT
    install_fused_adamw(f)
    f.manual_seed(seed)
    f.cuda.manual_seed_all(seed)
    cfg,b,t = make_nanochat_config("d12")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    configure_fp16_mlp(model, f, "fire", "float16", "d12")
    opt = model.setup_optimizer()
    if mode == "layout":
        # Keep the new weight views but run the original optimizer.
        native_muon.install(f, opt, "native")
        del opt._reduce_muon, opt._compute_muon
    elif mode != "legacy":
        native_muon.install(f, opt, mode)
    idx, tgt = [f.randint(0,cfg.vocab_size,(b,t),device="cuda",dtype=f.int64) for _ in range(2)]
    losses = []
    audit = audit_precision(model, f) if os.getenv("FIRE_NANOCHAT_FP32_RESIDUAL") == "1" else None
    for _ in range(updates):
        loss = model(idx,targets=tgt)
        if audit is not None:
            if len(audit) != 36:
                raise RuntimeError(f"Expected 36 D12 dtype checks, got {len(audit)}")
            audit = None
        losses.append(float(loss.item()))
        if not math.isfinite(losses[-1]):
            print(json.dumps(losses[:-1], allow_nan=False), flush=True)
            raise FloatingPointError(f"seed={seed} non-finite loss after {len(losses)-1} updates")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        f.synchronize("cuda")
    with f.no_grad():
        losses.append(float(model(idx,targets=tgt).item()))
    if not math.isfinite(losses[-1]):
        print(json.dumps(losses[:-1], allow_nan=False), flush=True)
        raise FloatingPointError(f"seed={seed} non-finite loss after {updates} updates")
    print(json.dumps(losses, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv)>1:
        trace(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 42,
              int(sys.argv[3]) if len(sys.argv)>3 else 14)
    else:
        from run import worker_env
        env = worker_env(8,"scoped")
        env.update(FIRE_FFI_LIB=str(worker.ROOT/"target/release/libfire_ffi.so"),
                   LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
                   FIRE_CUDA_STACK_INDEXING="1")
        results = {}
        for mode in ("legacy","layout","native","gram"):
            output = subprocess.check_output([sys.executable,__file__,mode],env=env,text=True)
            results[mode] = json.loads(output.splitlines()[-1])
            print(mode, results[mode][-1], flush=True)
        Path("muon_trace.json").write_text(json.dumps(results,indent=2))
