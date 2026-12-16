"""Nsight Systems capture of the fifth D12 FP16 forward, outside the timing controls."""
import ctypes
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import worker
from profile_backward import analyze, environment


def capture():
    import benchmark_nanochat_colab_t4 as bench
    runtime = ctypes.CDLL("libcudart.so")
    configure = bench.configure_fp16_mlp

    def instrument(model, *args):
        enabled = configure(model, *args)
        original = model.forward
        count = 0

        def forward(*a, **kw):
            nonlocal count
            count += 1
            if count != 5:
                return original(*a, **kw)
            if runtime.cudaDeviceSynchronize() or runtime.cudaProfilerStart():
                raise RuntimeError("Failed to start capture")
            try:
                loss = original(*a, **kw)
                if runtime.cudaDeviceSynchronize():
                    raise RuntimeError("Forward failed")
            finally:
                if runtime.cudaProfilerStop():
                    raise RuntimeError("Failed to stop capture")
            print("Captured loss", loss.item(), flush=True)
            raise SystemExit(0)

        model.forward = forward
        return enabled

    bench.configure_fp16_mlp = instrument
    worker.run("train", "fire", "float16", "d12", 4, 10, True, "gram")
    raise RuntimeError("Missing forward capture")


def profile(dest):
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp)/"forward"
        subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none",
                        "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
                        "--capture-range-end=stop", "--export=sqlite", "-o", str(prefix),
                        sys.executable, __file__, "--capture"], check=True, env=environment(True))
        with sqlite3.connect(prefix.with_suffix(".sqlite")) as db:
            result = analyze(db)
        dest.write_text(json.dumps(result, indent=2))
        print(result["kernels"][:8])


if __name__ == "__main__":
    if sys.argv[1:] == ["--capture"]:
        capture()
    else:
        profile(Path(sys.argv[1] if len(sys.argv) > 1 else "forward.json"))
