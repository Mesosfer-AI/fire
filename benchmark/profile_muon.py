"""Profile all D12 Muon compute groups on step 14 on a built T4 checkout."""
import ctypes
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import native_muon
import worker
from run import worker_env


def capture():
    import muon_trace
    rt = ctypes.CDLL("libcudart.so")
    install = native_muon.install

    def instrument(fire, opt, mode):
        stats = install(fire, opt, mode)
        groups = [g for g in opt.param_groups if g["kind"] == "muon"]
        print("Muon groups", [(len(g["params"]), tuple(g["params"][0].shape)) for g in groups], flush=True)
        compute = opt._compute_muon
        pos = 0

        def wrapped(*args, **kwargs):
            nonlocal pos
            count = len(groups)
            if pos == 13 * count:
                if rt.cudaDeviceSynchronize() or rt.cudaProfilerStart():
                    raise RuntimeError("Profiler start failed")
            result = compute(*args, **kwargs)
            pos += 1
            if pos == 14 * count:
                if rt.cudaDeviceSynchronize() or rt.cudaProfilerStop():
                    raise RuntimeError("Profiler stop failed")
                raise SystemExit(0)
            return result

        opt._compute_muon = wrapped
        return stats

    native_muon.install = instrument
    muon_trace.trace("gram")


def profile():
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TC_ATTN_BWD="1",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608", FIRE_CUDA_STACK_INDEXING="1")
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "muon"
        subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
                        "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                        "--export=sqlite", "-o", str(prefix), sys.executable, __file__, "capture"],
                       env=env, check=True)
        with sqlite3.connect(prefix.with_suffix(".sqlite")) as db:
            rows = db.execute("""
                SELECT s.value, count(*), round(sum(k.end-k.start)/1e6,4)
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                GROUP BY s.value ORDER BY 3 DESC""").fetchall()
            span = db.execute("SELECT (max(end)-min(start))/1e6 FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
            print(json.dumps(dict(span_ms=span, kernels=rows, step=14,
                                  polar=int(env.get("FIRE_MUON_POLAR", "0")),
                                  compact=env.get("FIRE_MUON_COMPACT") == "1",
                                  symmetric=env.get("FIRE_MUON_SYMMETRIC") == "1")), flush=True)


if __name__ == "__main__":
    capture() if len(sys.argv) > 1 else profile()
