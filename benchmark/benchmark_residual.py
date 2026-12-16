"""Check fused CUDA residual gradients and time D12 FP32 residuals in ABBA order."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import worker
from run import worker_env


def check():
    import numpy as np
    import fire

    rng = np.random.default_rng(73)
    shape = (2, 17, 768)
    stream = rng.standard_normal(shape).astype(np.float32)
    stream[0, 0] *= 100000
    grad = fire.tensor(rng.standard_normal(shape).astype(np.float32), device="cuda")
    for dtype in (np.float16, np.float32):
        delta = rng.standard_normal(shape).astype(dtype)
        delta[1, 0] = 0
        stream[1, 0] = 0
        results = []
        for fused in (False, True):
            x = fire.tensor(stream, device="cuda", requires_grad=True)
            b = fire.tensor(delta, device="cuda", requires_grad=True)
            if fused:
                s, y = x.residual_rms768(b)
            else:
                s = x + b.float()
                y = fire.rms_norm(s, eps=1e-5).half()
            assert s.dtype == fire.float32 and y.dtype == fire.float16
            (s + y.float()).backward(grad)
            results.append([np.array(t.detach().cpu().tolist()) for t in (s, y, x.grad, b.grad)])
        for a, b in zip(*results):
            assert np.isfinite(b).all()
            np.testing.assert_array_equal(a, b)
        print("PASS", dtype.__name__, "sum, norm, stream grad, branch grad", flush=True)


def main(tc_muon=False):
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TC_ATTN_BWD="1",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608", FIRE_CUDA_STACK_INDEXING="1",
               FIRE_MUON_SYMMETRIC="1", FIRE_MUON_COMPACT="1", FIRE_MUON_POLAR="0",
               FIRE_NANOCHAT_FP32_RESIDUAL="1", FIRE_NANOCHAT_SCALE_MLP="fused")
    if tc_muon:
        env["FIRE_NANOCHAT_FUSED_RMS"] = "1"
    else:
        env["FIRE_MUON_TC"] = "0"
        subprocess.run([sys.executable, __file__, "--check"], env=env, check=True)
    task = dict(task="train", framework="fire", dtype="float16", scale="d12",
                warmup=4, steps=10, fused=True, muon_mode="gram")
    path = Path(__file__).with_name("worker.py")
    for enabled in (False, True, True, False):
        env["FIRE_MUON_TC" if tc_muon else "FIRE_NANOCHAT_FUSED_RMS"] = str(int(enabled))
        result = subprocess.check_output([sys.executable, str(path), json.dumps(task)],
                                         text=True, env=env)
        row = json.loads(result.split("@@RESULT@@")[-1])
        assert row["fp32_residual"] and row["fused_residual_rms"] == (tc_muon or enabled)
        assert row["native_muon"]["tc"] == (tc_muon and enabled)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--tc-muon", action="store_true", help="Compare compact FP32 vs Tensor Core Muon with RMS fusion fixed")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        main(args.tc_muon)
