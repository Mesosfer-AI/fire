"""Compare D12 FP16 residual or attention implementations on one built T4."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import worker
from profile_backward import environment


def check():
    import fire
    import numpy as np

    rng = np.random.default_rng(73)
    shape = (2, 17, 768)
    x, b, grad = [rng.standard_normal(shape).astype(np.float32) for _ in range(3)]
    x[0, 0] *= 1e5
    x[1, 0] = b[1, 0] = 0
    p = rng.uniform(-64, 64, shape).astype(np.float16)
    p[0, 0, :3] = (20000, -20000, 65504)
    weights = np.array([0., 1.15, 0.2], np.float32)
    upstream = fire.tensor(grad, device="cuda")
    for shared in (False, True):
        outputs = []
        for fused in (False, True):
            a, h, w, proj = [fire.tensor(t, device="cuda", requires_grad=True)
                             for t in (x, b, weights, p)]
            skip = a if shared else h
            if fused:
                s, y = a.mix_rms768(skip, w[1], w[2])
                out = s.mlp_residual4(proj)
            else:
                s, y = (w[1] * a).residual_rms768(w[2] * skip)
                out = s + proj.float() * 4.
            (out + y.float()).backward(upstream)
            values = [s, y, out, a.grad, w.grad, proj.grad]
            if not shared:
                values.append(h.grad)
            outputs.append([v.detach().cpu().numpy().copy() for v in values])
        for ref, got in zip(*outputs):
            assert np.isfinite(got).all()
            np.testing.assert_array_equal(got, ref)
    # A single addition cannot expose changes in the reduction order of
    # gradients from all twelve paths into the shared initial embedding.
    coeffs = rng.uniform(.07, 1.13, size=24).astype(np.float32)
    b[1, 0] = 1.
    repeated = []
    for fused in (False, True):
        initial = fire.tensor(b, device="cuda", requires_grad=True)
        w = fire.tensor(coeffs, device="cuda", requires_grad=True)
        stream = initial
        for i in range(12):
            if fused:
                stream, y = stream.mix_rms768(initial, w[i], w[12+i])
            else:
                stream, y = (w[i] * stream).residual_rms768(w[12+i] * initial)
            stream = stream + y.float()
        stream.backward(upstream)
        repeated.append([t.detach().cpu().numpy().copy() for t in (stream, initial.grad, w.grad)])
    for ref, got in zip(*repeated):
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got, ref)
    print("PASS residual mix, RMSNorm, projection, shared inputs and scalar gradients", flush=True)


def launch(script, args, enabled, *, attention=False):
    env = environment(True)
    env["FIRE_NANOCHAT_RESIDUAL_MIX"] = str(int(attention or enabled))
    if attention:
        env["FIRE_CUDA_HEAD128_PACK"] = env["FIRE_CUDA_SOFTMAX512"] = str(int(enabled))
    return subprocess.check_output([sys.executable, "-u", str(Path(__file__).with_name(script)), *args],
                                   text=True, env=env)


def check_attention(folder):
    import numpy as np
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        for scale in ("cuda", "long_causal", "d12_mask", "d12_causal"):
            spec = dict(task="attention", framework="fire", scale=scale, dtype="float16",
                        warmup=0, steps=1)
            paths = [Path(tmp)/f"{i}.npz" for i in range(2)]
            for i, path in enumerate(paths):
                launch("worker.py", [json.dumps(spec), str(path)], bool(i), attention=True)
            with np.load(paths[0]) as ref, np.load(paths[1]) as got:
                checks[scale] = {}
                for key in ("output", "grad_q", "grad_k", "grad_v"):
                    a, b = ref[key], got[key]
                    assert np.isfinite(b).all()
                    if scale == "long_causal" and key == "grad_q":
                        # Above 512 the existing backward accumulates dQ with
                        # FP32 atomicAdd. Its order can change across launches.
                        np.testing.assert_allclose(a, b, rtol=2**-10, atol=2**-24)
                    else:
                        np.testing.assert_array_equal(a, b)
                    checks[scale][key] = float(np.max(np.abs(a-b)))
            print("PASS attention", scale, flush=True)
    (folder/"parity.json").write_text(json.dumps(checks, indent=2))


def compare(folder, attention=False):
    if attention:
        check_attention(folder)
    else:
        print(launch(Path(__file__).name, ["--check"], True), flush=True)
        print(launch("benchmark_residual.py", ["--check"], False), flush=True)
    spec = dict(task="train", framework="fire", scale="d12", dtype="float16",
                warmup=4, steps=10, fused=True, muon_mode="gram")
    runs = []
    for enabled in (False, True, True, False):
        output = launch("worker.py", [json.dumps(spec)], enabled, attention=attention)
        row = json.loads(output.rsplit("@@RESULT@@", 1)[1])
        assert row["residual_mix"] == (attention or enabled)
        if attention:
            row["attention_forward"] = enabled
        assert not row["phase_execution_stats"]["total_step"]["cpu_fallback_ops"]
        runs.append(row)
        (folder/"timing.json").write_text(json.dumps(runs, indent=2))
        print(enabled, row["phases_median_ms"], row["step_median_ms"], row["validation_loss"], flush=True)
    assert len({r["validation_loss"] for r in runs}) == 1
    for step in (15, 20):
        pair = []
        for enabled in (False, True):
            path = folder/f"grad-{step}-{int(enabled)}.json"
            launch("profile_backward.py", ["--capture", "fire", str(step), str(path)], enabled,
                   attention=attention)
            pair.append(json.loads(path.read_text()))
        assert pair[0]["loss"] == pair[1]["loss"]
        assert len(pair[0]["grad_sha256"]) == 91
        assert pair[0]["grad_sha256"] == pair[1]["grad_sha256"]
        print("PASS gradients", step, flush=True)


def stability(folder, steps, attention=False):
    for seed in (73, 42, 123):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--seeds", str(seed), "--snapshot", str(Path(tmp)/"init.npz")]
            # PyTorch only creates the shared initial checkpoint. Both measured runs use Fire.
            launch("real_train.py", args + ["--worker", "pytorch", "--steps", "1"], False)
            for enabled in (False, True):
                raw = launch("real_train.py", args + ["--worker", "fire", "--steps", str(steps)],
                             enabled, attention=attention)
                row = json.loads(raw.splitlines()[-1])
                assert len(row["train"]) == steps
                assert all(map(math.isfinite, row["train"] + list(row["val"].values())))
                (folder/f"real-{seed}-{int(enabled)}.json").write_text(json.dumps(row, indent=2))
                print("ClimbMix", seed, enabled, row["val"], flush=True)
                if attention and enabled:
                    ref = json.loads((folder/f"real-{seed}-0.json").read_text())
                    assert row["train"] == ref["train"] and row["val"] == ref["val"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--real-steps", type=int, default=0, choices=range(301), metavar="0..300")
    parser.add_argument("--out", type=Path, default=Path("forward-results"))
    args = parser.parse_args()
    if args.check:
        check()
    else:
        args.out.mkdir(exist_ok=True, parents=True)
        compare(args.out, args.attention)
        if args.real_steps:
            stability(args.out, args.real_steps, args.attention)
