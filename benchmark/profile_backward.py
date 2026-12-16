"""Isolate D12 FP16 backward on a built T4 checkout. No training code changes."""
import argparse
from collections import defaultdict
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile


def coverage(intervals):
    """Return union of kernel intervals, avoiding double-counting streams."""
    busy = end = 0
    for start, stop in sorted(intervals):
        busy += max(0, stop - max(start, end))
        end = max(stop, end)
    return busy


def gap_details(rows, events):
    # Clip host calls and device transfers to non-kernel intervals only.
    events.sort()
    head = 0
    previous = rows[0]
    gaps = []
    by_name = defaultdict(list)
    covered = []
    for row in rows[1:]:
        start, end = previous[2], row[1]
        if start < end:
            while head < len(events) and events[head][1] <= start:
                head += 1
            overlaps = defaultdict(list)
            for i in range(head, len(events)):
                a, b, name = events[i]
                if a >= end:
                    break
                if b > start:
                    segment = (max(start, a), min(end, b))
                    covered.append(segment)
                    overlaps[name].append(segment)
                    by_name[name].append(segment)
            gaps.append(dict(after=previous[0], before=row[0], ms=(end-start)/1e6,
                             overlap_ms={k: coverage(v)/1e6 for k,v in overlaps.items()}))
        if row[2] > previous[2]:
            previous = row
    return dict(count=len(gaps), covered_ms=coverage(covered)/1e6,
                overlap_ms={k: coverage(v)/1e6 for k,v in by_name.items()},
                largest=sorted(gaps, key=lambda g: -g["ms"])[:15])


def analyze(db):
    rows = db.execute("""
        SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
               k.registersPerThread,k.staticSharedMemory+k.dynamicSharedMemory
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
        ORDER BY k.start""").fetchall()
    if not rows:
        raise ValueError("No CUDA kernels in capture")
    span = max(r[2] for r in rows) - rows[0][1]
    busy = coverage((r[1], r[2]) for r in rows)
    groups = defaultdict(list)
    names = defaultdict(list)
    for name, start, end, *shape in rows:
        groups[name, tuple(shape)].append(end-start)
        names[name].append(end-start)
    detail = [dict(name=name, grid=shape[:3], block=shape[3:6], registers=shape[6],
                   shared_bytes=shape[7], launches=len(times), ms=sum(times)/1e6,
                   max_us=max(times)/1e3) for (name, shape), times in groups.items()]
    totals = [dict(name=name, launches=len(times), ms=sum(times)/1e6)
              for name, times in names.items()]
    tables = {x[0] for x in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    activity = {}
    events = []
    for kind in ("MEMCPY", "MEMSET", "RUNTIME", "DRIVER"):
        table = "CUPTI_ACTIVITY_KIND_" + kind
        if table not in tables:
            continue
        if kind.startswith("MEM"):
            events.extend(db.execute(f"SELECT start,end,? FROM {table}", (kind,)))
            activity[kind] = db.execute(
                f"SELECT count(*), sum(bytes), sum(end-start)/1e6 FROM {table}").fetchone()
        else:
            events.extend(db.execute(f"""SELECT k.start,k.end,s.value FROM {table} k
                                      JOIN StringIds s ON s.id=k.nameId"""))
            activity[kind] = db.execute(f"""
                SELECT s.value,count(*),sum(k.end-k.start)/1e6 FROM {table} k
                JOIN StringIds s ON s.id=k.nameId GROUP BY s.value ORDER BY 3 DESC""").fetchall()
    return dict(span_ms=span/1e6, kernel_busy_ms=busy/1e6, gap_ms=(span-busy)/1e6,
                launches=len(rows), activity=activity, gaps=gap_details(rows, events),
                kernels=sorted(totals, key=lambda r: -r["ms"]),
                configs=sorted(detail, key=lambda r: -r["ms"]))


def capture(framework, step, output):
    import worker
    import benchmark_nanochat_colab_t4 as bench
    import numpy as np
    rt = ctypes.CDLL("libcudart.so")
    configure = bench.configure_fp16_mlp

    def instrument(model, mod, *args):
        enabled = configure(model, mod, *args)
        backward = mod.Tensor.backward
        count = 0

        def wrapped(loss, *a, **kw):
            nonlocal count
            count += 1
            if count != step:
                return backward(loss, *a, **kw)
            if rt.cudaDeviceSynchronize() or rt.cudaProfilerStart():
                raise RuntimeError("Cannot start capture")
            try:
                backward(loss, *a, **kw)
                if rt.cudaDeviceSynchronize():
                    raise RuntimeError("CUDA backward failed")
            finally:
                if rt.cudaProfilerStop():
                    raise RuntimeError("Cannot stop capture")
            # All transfers and gradient checks are outside the CUDA trace.
            norms = {}
            digests = {}
            for name, param in model.named_parameters():
                grad = param.grad
                if grad is not None:
                    arr = grad.detach().cpu().numpy().astype(np.float32, copy=False)
                    norms[name] = float(np.linalg.norm(arr))
                    digests[name] = hashlib.sha256(arr.tobytes()).hexdigest()
            if not norms or not all(map(math.isfinite, norms.values())):
                raise ValueError("Missing or non-finite gradients")
            output.write_text(json.dumps(dict(loss=float(loss.item()), grad_norms=norms,
                                              grad_sha256=digests),
                                         allow_nan=False))
            raise SystemExit(0)

        mod.Tensor.backward = wrapped
        return enabled

    bench.configure_fp16_mlp = instrument
    fire = framework == "fire"
    worker.run("train", framework, "float16", "d12", 4, 10, fire, "gram" if fire else "legacy")
    raise RuntimeError("Capture step not reached")


def environment(fire):
    import worker
    from run import worker_env
    env = worker_env(8, "scoped")
    env.pop("FIRE_STATIC_STEP", None)
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TC_ATTN_BWD="1",
               FIRE_CUDA_FUSED_ATTN_BWD="0", FIRE_CUDA_STACK_INDEXING="1",
               FIRE_MUON_SYMMETRIC="1", FIRE_MUON_COMPACT="1", FIRE_MUON_POLAR="0",
               FIRE_MUON_TC=str(int(fire)), FIRE_NANOCHAT_SCALE_MLP="fused" if fire else "0",
               FIRE_NANOCHAT_FP32_RESIDUAL=str(int(fire)), FIRE_NANOCHAT_FP32_RESTORE="1",
               FIRE_NANOCHAT_FUSED_RMS=str(int(fire)))
    if fire:
        env["FIRE_CUDA_TRAIN_CACHE_MIB"] = "4608"
    return env


def profile(folder, frameworks=("fire", "pytorch")):
    import worker
    folder.mkdir(parents=True, exist_ok=True)
    for fw in frameworks:
        fire = fw == "fire"
        env = environment(fire)
        spec = dict(task="train", framework=fw, dtype="float16", scale="d12", warmup=4,
                    steps=10, fused=fire, muon_mode="gram" if fire else "legacy")
        print("Uninstrumented", fw, flush=True)
        raw = subprocess.check_output([sys.executable, str(worker.ROOT/"benchmark/worker.py"),
                                       json.dumps(spec)], env=env, text=True)
        control = json.loads(raw.rsplit("@@RESULT@@", 1)[1])
        (folder/f"{fw}-control.json").write_text(json.dumps(control, indent=2))
        for step in (15, 20):
            print("Capturing", fw, step, flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                prefix = Path(tmp)/"trace"
                stats = Path(tmp)/"stats.json"
                subprocess.run(["nsys", "profile", "--trace=cuda", "--sample=none",
                                "--cpuctxsw=none", "--capture-range=cudaProfilerApi",
                                "--capture-range-end=stop", "--export=sqlite", "-o", str(prefix),
                                sys.executable, __file__, "--capture", fw, str(step), str(stats)],
                               check=True, env=env)
                with sqlite3.connect(prefix.with_suffix(".sqlite")) as db:
                    result = analyze(db)
                result.update(json.loads(stats.read_text()), framework=fw, step=step)
                (folder/f"{fw}-{step}.json").write_text(json.dumps(result, indent=2))
                print(fw, step, result["span_ms"], result["kernels"][:3], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=Path("backward-profile"))
    parser.add_argument("--framework", choices=("fire", "pytorch"))
    args = parser.parse_args()
    if args.capture:
        fw, step, path = args.capture
        capture(fw, int(step), Path(path))
    else:
        profile(args.out, [args.framework] if args.framework else ("fire", "pytorch"))
