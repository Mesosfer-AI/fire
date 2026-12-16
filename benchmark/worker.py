"""One fresh interpreter per measurement, including the framework import."""
import json
from pathlib import Path
import statistics
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python")]
import run_colab_t4_suite as suite

suite.FIRE_DIR = ROOT
suite.NANOCHAT_DIR = ROOT / "target" / suite.NANOCHAT_COMMIT


def linear(framework, device, warmup, steps):
    import numpy as np
    fire = framework == "fire"
    if fire:
        import fire as m
    else:
        import torch as m
    rng = np.random.default_rng(42)

    def tensor(shape):
        data = rng.standard_normal(shape).astype("float32") * 0.125
        return m.from_numpy(data).to(device=device).requires_grad_(True)

    x, w = tensor((128, 256)), tensor((512, 256))

    def sync():
        if device == "cuda":
            m.synchronize(device) if fire else m.cuda.synchronize()

    def step():
        x.grad = w.grad = None
        y = x @ w.transpose(0, 1)
        (y * y).mean().backward()
        return y

    if fire:
        m.reset_execution_stats()
    samples = []
    sync()
    for _ in range(1 + warmup + steps):
        start = time.perf_counter()
        y = step()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
    stats = suite._exec_stats(m) if fire else {}
    arrays = {k: v.detach().cpu().numpy() for k, v in
              (("output", y), ("grad_x", x.grad), ("grad_w", w.grad))}
    projection = {}
    if device == "cuda":
        # Outside timing. A 3D input and dense upstream exercise the shared-weight
        # gradient contraction. Compare every output and gradient with PyTorch.
        for dtype in ("float16", "float32"):
            def sample(shape):
                data = rng.standard_normal(shape).astype("float32") * 0.125
                return m.from_numpy(data).to(device=device, dtype=getattr(m, dtype))

            a = sample((4, 32, 128)).requires_grad_(True)
            weight = sample((256, 128)).requires_grad_(True)
            dy = sample((4, 32, 256))
            if fire:
                m.reset_execution_stats()
            out = a @ weight.transpose(0, 1)
            out.backward(dy)
            sync()
            projection[dtype] = dict(contiguous=weight.grad.is_contiguous(),
                                     stats=suite._exec_stats(m) if fire else {})
            for name, t in (("output", out), ("grad_x", a.grad), ("grad_w", weight.grad)):
                arrays[f"projection_{dtype}_{name}"] = t.detach().float().cpu().numpy()
        # Muon scales and cautious decay on offset views, with a partial final warp.
        with m.no_grad():
            # All finite half values, infinities, signed zeros and rounding boundaries.
            halves = np.arange(65536, dtype=np.uint16).view(np.float16)
            values = halves[~np.isnan(halves)].astype(np.float32)
            src = m.from_numpy(values).to(device="cuda")
            back = src.to(dtype=m.float16).float().cpu().numpy()
            np.testing.assert_array_equal(back.view(np.uint32), values.view(np.uint32))
            edges = np.array([2**-25, 3*2**-25, 1+2**-11, 1+3*2**-11, 65520], dtype=np.float32)
            with np.errstate(over="ignore"):
                expected = edges.astype(np.float16).astype(np.float32)
            rounded = m.from_numpy(edges).to(device="cuda").to(dtype=m.float16).float()
            np.testing.assert_array_equal(rounded.cpu().numpy(), expected)
            x4 = sample((3, 7, 5, 33)).to(dtype=m.float16)[1:].transpose(1, 2)
            y4 = sample((1, 5, 1, 33)).to(dtype=m.float16)
            arrays["broadcast_float16"] = (x4 * y4).float().cpu().numpy()
            g = tensor((4, 17, 65))[1:]
            for label, shape in (("matrix", (4, 1, 1)), ("row", (4, 17, 1)), ("column", (4, 1, 65))):
                scale = tensor(shape)[1:] + 1.0
                scaled = g / scale if label == "matrix" else g * scale
                arrays["muon_" + label] = scaled.cpu().numpy()
            arrays["muon_mask"] = (g >= 0).float().cpu().numpy()
    np.savez(sys.argv[2], **arrays)
    return dict(first_ms=samples[0], median_ms=statistics.median(samples[-steps:]),
                samples_ms=samples[-steps:], stats=stats, projection=projection)


def attention(framework, scale):
    """Untimed FP16 check with identical inputs across frameworks, including a partial tile."""
    import numpy as np
    if framework == "fire":
        import fire as m
    else:
        import torch as m
    rng = np.random.default_rng(42)
    masked = scale == "d12_mask"
    if scale == "long_causal":
        shape = (1, 2, 544, 128)  # First whole tile above the packed dS limit.
    elif scale in ("d12_mask", "d12_causal"):
        shape = (4, 6, 512, 128)
    else:
        shape = (1, 2, 257, 64)

    def sample():
        # Keep the original logical values but use NanoChat's BTHD storage.
        data = rng.standard_normal(shape).astype("float32")
        bthd = np.ascontiguousarray(data.transpose(0, 2, 1, 3))
        return m.from_numpy(bthd).to(device="cuda", dtype=m.float16).transpose(1, 2).detach()

    q, k, v = (sample().requires_grad_(True) for _ in range(3))
    upstream = sample()
    if framework == "fire":
        m.reset_execution_stats()
    if masked:
        pos = np.arange(shape[2])
        distance = pos[:, None] - pos[None, :]
        bias = np.where((distance >= 0) & (distance <= 128), 0., -np.inf).astype("float32")
        bias = m.from_numpy(bias).to(device="cuda", dtype=m.float16)
        if framework == "fire":
            from fire.nn_attention import flex_attention
            y = flex_attention(q, k, v, score_mod="bias", bias=bias)
        else:
            y = m.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    else:
        y = m.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    y.backward(upstream)
    stats = suite._exec_stats(m) if framework == "fire" else {}
    arrays = {key: t.detach().float().cpu().numpy() for key, t in
              (("output", y), ("grad_q", q.grad), ("grad_k", k.grad), ("grad_v", v.grad))}
    np.savez(sys.argv[2], **arrays)
    return dict(shape=shape, layout="BTHD viewed as BHTD", stats=stats)


def transfer(framework, warmup, steps):
    import numpy as np
    if framework == "fire":
        import fire as m
        def sync():
            m.synchronize("cuda")
    else:
        import torch as m
        sync = m.cuda.synchronize
    source = np.arange(2048 * 2048, dtype=np.float32).reshape(2048, 2048)
    host = m.from_numpy(source)
    samples = {"h2d": [], "d2h": []}
    for i in range(warmup + steps):
        sync()
        start = time.perf_counter()
        gpu = host.to(device="cuda")
        sync()
        middle = time.perf_counter()
        back = gpu.to(device="cpu")
        sync()
        end = time.perf_counter()
        if i >= warmup:
            samples["h2d"].append((middle - start) * 1000)
            samples["d2h"].append((end - middle) * 1000)
        if i == warmup + steps - 1:
            np.testing.assert_array_equal(source, back.numpy())
        del gpu, back
    values = {}
    for direction, times in samples.items():
        ms = statistics.median(times)
        values[direction + "_ms"] = ms
        values[direction + "_GB_per_s"] = source.nbytes / (ms * 1e6)
    return dict(samples_ms=samples, bytes=source.nbytes, metrics=values)


def trace_ops(torch, fn):
    """Record ATen dispatch without requiring GPU profiler counters or CUPTI."""
    with torch.autograd.profiler.profile(use_kineto=False) as profile:
        fn()
    return {event.key: event.count for event in profile.key_averages()
            if event.key.startswith("aten::")}


def trace_pytorch_step():
    torch, sync = suite._load_mod("pytorch", "float16")
    from benchmark_nanochat_colab_t4 import make_nanochat_config
    from nanochat.gpt import GPT
    torch.manual_seed(42)
    cfg, batch, length = make_nanochat_config("d12")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    opt = model.setup_optimizer()
    x, target = (torch.randint(0, cfg.vocab_size, (batch, length), device="cuda") for _ in range(2))
    model(x, targets=target).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    sync()
    losses = []
    forward = trace_ops(torch, lambda: losses.append(model(x, targets=target)))
    backward = trace_ops(torch, losses[0].backward)
    optimizer = trace_ops(torch, opt.step)
    sync()
    sdpa = {key: count for phase in (forward, backward) for key, count in phase.items()
            if "attention" in key or "scaled_dot_product" in key}
    return dict(git_version=torch.version.git_version, attention_ops=sdpa,
                forward=forward, backward=backward, optimizer=optimizer)


def muon_check():
    import os
    import numpy as np
    import native_muon
    from benchmark_nanochat_colab_t4 import install_fire_torch_compat
    os.environ["NANOCHAT_DTYPE"] = "float16"
    sys.path.insert(0, str(suite.NANOCHAT_DIR))
    f = install_fire_torch_compat(str(ROOT / "python"), compile_mode="eager")
    from nanochat.optim import muon_step_fused, polar_express_coeffs
    rng = np.random.default_rng(42)
    def tensor(shape):
        return f.from_numpy(rng.standard_normal(shape, dtype=np.float32)*0.01).to(device="cuda")

    results = {}
    with f.no_grad():
        for r,c in ((768,768), (768,3072), (3072,768)):
            shape = (2,r,c)
            w = tensor(shape)
            m = f.zeros_like(w)
            v = f.zeros((2,r,1) if r>=c else (2,1,c), device="cuda", dtype=f.float32)
            scalars = [f.tensor(a, dtype=f.float32, device="cpu")
                       for a in (.95, .02*max(1,r/c)**.5, .01, .9)]
            engines = []
            for gram in (False, True):
                group = dict(params=[f.nn.Parameter(p.clone()) for p in w.unbind(0)],
                             momentum=.95, beta2=.9, lr=.02, weight_decay=.01, ns_steps=5)
                engine = native_muon.Engine(f, [group], polar_express_coeffs, gram)
                engines.append((group, engine))
            for step in range(3):
                grad = tensor(shape) if step else f.zeros_like(w)
                for group, engine in engines:
                    engine.compute(group, grad.unbind(0), [], 0)
                muon_step_fused(grad, w, m, v, *scalars, 5, -1 if r>=c else -2)
                f.synchronize("cuda")
                for group, engine in engines:
                    key = f"{r}x{c}/{engine.stats['mode']}"
                    row = results.setdefault(key, {"passed": True})
                    for name, ref, act in zip(("weight","momentum","variance"), (w,m,v), engine.groups[id(group)]):
                        a, b = ref.cpu().numpy(), act.cpu().numpy()
                        error = float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-15))
                        row[name] = max(error, row.get(name,0))
                        row["passed"] &= error < 1e-3 if engine.stats["mode"] == "gram" else np.array_equal(a,b)
    return results


def run(task, framework, dtype, scale, warmup, steps, fused=False, muon_mode="legacy"):
    if task == "trace":
        return trace_pytorch_step()
    if task == "linear":
        return linear(framework, scale, warmup, steps)
    if task == "transfer":
        return transfer(framework, warmup, steps)
    if task == "attention":
        return attention(framework, scale)
    if task == "check":
        return suite.worker_cuda_check()
    for optional in ("rustbpe", "tiktoken"):
        sys.modules.setdefault(optional, types.ModuleType(optional))
    if task == "muon_check":
        return muon_check()
    if task == "parity":
        snapshot = sys.argv[2] + ".state.npz" if framework == "fire" else None
        return suite.worker_parity(framework, dtype, sys.argv[2], fused_adamw=fused,
                                   adamw_snapshot=snapshot, scale=scale)
    if task == "kv":
        return suite.worker_kv_infer(framework, dtype)
    if task == "micro":
        return suite.worker_micro(framework)
    if task == "train":
        from benchmark_nanochat_colab_t4 import run_train_step_benchmark
        return run_train_step_benchmark(
            framework, scale, dtype, False, warmup, steps, str(suite.NANOCHAT_DIR),
            str(ROOT / "python"), seed=42, fused_adamw=fused, muon_mode=muon_mode)
    raise ValueError(task)


if __name__ == "__main__":
    print("@@RESULT@@" + json.dumps(run(**json.loads(sys.argv[1])), allow_nan=False))
