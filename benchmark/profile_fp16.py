"""Run under Nsight Systems after benchmark/run.py for D12 FP16."""

import os
import sys
import types

import worker


def trace():
    from benchmark_nanochat_colab_t4 import configure_fp16_mlp, install_fire_torch_compat, make_nanochat_config
    for name in ("rustbpe", "tiktoken"):
        sys.modules[name] = types.ModuleType(name)
    sys.path.insert(0, str(worker.suite.NANOCHAT_DIR))
    os.environ["NANOCHAT_DTYPE"] = "float16"
    f = install_fire_torch_compat(str(worker.ROOT/"python"), compile_mode="eager")
    from nanochat.gpt import GPT
    f.manual_seed(42)
    f.cuda.manual_seed_all(42)
    cfg, b, t = make_nanochat_config("d12")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    configure_fp16_mlp(model, f, "fire", "float16", "d12")
    opt = model.setup_optimizer()
    idx, tgt = [f.randint(0, cfg.vocab_size, (b, t), device="cuda", dtype=f.int64) for _ in range(2)]
    for _ in range(2):
        loss = model(idx, targets=tgt)
        f.synchronize("cuda")
        loss.backward()
        f.synchronize("cuda")
        opt.zero_grad(set_to_none=True)


if __name__ == "__main__":
    trace()
