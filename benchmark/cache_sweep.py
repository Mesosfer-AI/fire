"""D12 FP16 training cache sweep after a full build. Run from the extracted root."""
import json
import os
from pathlib import Path
import subprocess
import sys

import worker
from run import worker_env

SPEC = dict(task="train", framework="fire", dtype="float16", scale="d12",
            warmup=4, steps=10, fused=True, muon_mode="gram")


def main():
    if "--worker" in sys.argv:
        result = worker.run(**SPEC)
        # A post-run process snapshot includes cached slabs and the CUDA context.
        # It does not measure the high-water mark during a step.
        lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                         "--format=csv,noheader,nounits"], text=True)
        for line in lines.splitlines():
            pid, memory = line.split(",")
            if pid.strip() == str(os.getpid()) and memory.strip().isdigit():
                result["post_run_process_mib"] = int(memory)
        print("@@RESULT@@" + json.dumps(result, allow_nan=False))
        return
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT/"target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_STACK_INDEXING="1")
    runs = {}
    for cap, native in [(512,1), (2048,1), (3072,1), (4608,1), (6144,1), (4608,0)]:
        name = f"{cap}-{'native' if native else 'software'}"
        env.update(FIRE_CUDA_TRAIN_CACHE_MIB=str(cap), FIRE_CUDA_NATIVE_FP16=str(native))
        out = subprocess.check_output([sys.executable, __file__, "--worker"], env=env, text=True)
        row = json.loads(out.rsplit("@@RESULT@@", 1)[1])
        if row["timed_execution_stats"]["cpu_fallback_ops"] or (
                runs and row["validation_loss"] != runs["512-native"]["validation_loss"]):
            raise RuntimeError(f"Check failed for {name}")
        runs[name] = row
        Path("cache_sweep.json").write_text(json.dumps(runs, indent=2))
        print(name, row["step_median_ms"], row.get("post_run_process_mib"), flush=True)


if __name__ == "__main__":
    main()
