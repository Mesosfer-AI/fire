"""Untimed T4 verification. Run from an extracted, built benchmark root."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np
import worker
from run import worker_env


def profile(env, directory, fused):
    prefix = directory / str(fused)
    subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                    "--export=sqlite", "-o", str(prefix), sys.executable, "benchmark/profile_fp16.py"],
                   env=env, check=True)
    with sqlite3.connect(prefix.with_suffix(".sqlite")) as db:
        return dict(db.execute("""
            SELECT s.value, count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName
            WHERE s.value IN ('cast_17dtype_kernel','fire_cuda_cast_strided_p2','fire_cuda_attn_softmax_bwd_p3',
                              'fire_attention_sm75_bwd','fire_attention_sm75_dq')
            GROUP BY s.value"""))


def peak_memory(env, planned):
    spec = dict(task="train", framework="fire", dtype="float16", scale="d12",
                warmup=4, steps=10, fused=True, muon_mode="gram")
    with tempfile.TemporaryFile(mode="w+") as log, tempfile.TemporaryFile(mode="w+") as samples:
        monitor = subprocess.Popen(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                    "--format=csv,noheader,nounits", "-lms", "100"], stdout=samples)
        try:
            proc = subprocess.Popen([sys.executable, "benchmark/worker.py", json.dumps(spec)],
                                    env=dict(env, FIRE_STATIC_STEP=str(planned)), stdout=log)
            if proc.wait(timeout=600):
                raise RuntimeError("Training diagnostic failed")
        finally:
            monitor.terminate()
            monitor.wait()
        log.seek(0)
        stats = json.loads(log.read().rsplit("@@RESULT@@", 1)[1])
        samples.seek(0)
        readings = [int(line.split(",")[1]) for line in samples if line.startswith(f"{proc.pid},")
                    and line.split(",")[1].strip().isdigit()]
        return dict(peak_mib=max(readings,default=None), samples=len(readings),
                    loss=stats["validation_loss"], plan=stats["static_plan"])


def main():
    env = worker_env(8,"scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT/"target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608", FIRE_CUDA_NATIVE_FP16="1")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for enabled in (0,1):
            env["FIRE_CUDA_FUSED_ATTN_BWD"] = str(enabled)
            for scale in ("cuda","d12_mask"):
                spec = dict(task="attention", framework="fire", dtype="float16", scale=scale,
                            warmup=0, steps=1)
                file = Path(tmp)/f"{scale}-{enabled}.npz"
                subprocess.run([sys.executable,"benchmark/worker.py",json.dumps(spec),str(file)],
                               env=env,check=True)
                if enabled:
                    with np.load(file) as actual, np.load(Path(tmp)/f"{scale}-0.npz") as ref:
                        results[scale] = {k:bool(np.array_equal(actual[k],ref[k])) for k in ref.files}
                        assert all(results[scale].values())
            results[f"kernels_{enabled}"] = profile(env, Path(tmp), enabled)
            Path("verify_static.json").write_text(json.dumps(results,indent=2))
        casts = "cast_17dtype_kernel"
        rows = results["kernels_0"]["fire_cuda_attn_softmax_bwd_p3"]
        if results["kernels_0"][casts] - results["kernels_1"][casts] != 2*rows:
            raise RuntimeError("Unexpected number of Q/K conversion launches")
        if "--profile-only" in sys.argv:
            return
        for planned in (0,1):
            results[f"memory_{planned}"] = peak_memory(env, planned)
            Path("verify_static.json").write_text(json.dumps(results,indent=2))
    assert results["memory_0"]["loss"]==results["memory_1"]["loss"]
    print("verified",flush=True)


if __name__ == "__main__":
    main()
