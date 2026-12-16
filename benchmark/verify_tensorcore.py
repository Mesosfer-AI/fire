"""Verify numerical parity and actual dispatch on a built Tesla T4 checkout."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import numpy as np
import worker
from run import attention_check, worker_env
from verify_static import profile


def main():
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_FUSED_ATTN_BWD="0",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608")
    results = {}
    names = ["fire_cuda_attn_softmax_bwd_p3", "fire_attention_sm75_bwd"]
    with tempfile.TemporaryDirectory() as tmp:
        for enabled in (0, 1):
            env["FIRE_CUDA_TC_ATTN_BWD"] = str(enabled)
            for scale in ("cuda", "long_causal", "d12_mask", "d12_causal"):
                spec = dict(task="attention", framework="fire", dtype="float16", scale=scale,
                            warmup=0, steps=1)
                file = Path(tmp) / f"{scale}-{enabled}.npz"
                subprocess.run([sys.executable, "benchmark/worker.py", json.dumps(spec), str(file)],
                               env=env, check=True)
                if enabled:
                    with np.load(file) as actual, np.load(Path(tmp) / f"{scale}-0.npz") as ref:
                        check = attention_check(ref, actual)
                        if scale == "cuda":
                            check["passed"] &= all(np.array_equal(actual[k], ref[k]) for k in ref.files)
                        results[scale] = check
                    if scale.startswith("d12_"):
                        repeat = Path(tmp) / f"{scale}-repeat.npz"
                        subprocess.run([sys.executable, "benchmark/worker.py", json.dumps(spec), str(repeat)],
                                       env=env, check=True)
                        with np.load(file) as first, np.load(repeat) as second:
                            repeat_check = attention_check(first, second)
                            repeat_check["passed"] &= all(np.array_equal(first[k], second[k]) for k in first.files)
                            results[scale + "_repeat"] = repeat_check
            counts = profile(env, Path(tmp), enabled)
            results[f"kernels_{enabled}"] = counts
            if counts.get("fire_attention_sm75_dq", 0) != 24 * enabled:
                raise RuntimeError(f"Unexpected dQ dispatch: {counts}")
            if enabled:
                with sqlite3.connect(Path(tmp) / "1.sqlite") as db:
                    db.row_factory = sqlite3.Row
                    row = db.execute("""
                        SELECT k.* FROM CUPTI_ACTIVITY_KIND_KERNEL k
                        JOIN StringIds s ON s.id=k.shortName WHERE s.value=? LIMIT 1
                    """, (names[1],)).fetchone()
                    if row:
                        results["resources"] = {key: row[key] for key in row.keys() if key in
                            ("registersPerThread", "staticSharedMemory", "blockX", "gridZ")}
                        if row["blockX"] != 256 or row["gridZ"] != 1:
                            raise RuntimeError("Expected tiled 256-thread kernel")
            Path("verify_tensorcore.json").write_text(json.dumps(results, indent=2))
            if counts.get(names[enabled]) != 24 or counts.get(names[1-enabled], 0):
                raise RuntimeError(f"Unexpected D12 dispatch: {counts}")
    if not all(v.get("passed", True) for v in results.values()):
        raise RuntimeError(f"Attention parity failed: {results}")
    print("verified", flush=True)


if __name__ == "__main__":
    main()
