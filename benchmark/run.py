"""Fire vs PyTorch. Run from a checkout or the packaged Colab notebook."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "baselines" / "t4-9e9523e7.json"
PREVIOUS = HERE / "baselines" / "t4-791c7901.json"
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_colab_t4_suite as suite


def compare_baseline(base, current):
    """Compare complete steps by variant, with same-session PyTorch as a control."""
    reasons = [key for key in ("gpu", "sm", "cuda", "pytorch", "nanochat", "profile",
                               "steps", "warmup", "seed", "threads", "fire_workers")
               if base["environment"].get(key) != current["environment"].get(key)]
    if current["issues"] or not current["environment"].get("complete"):
        reasons.append("incomplete or failed checks")
    rows = []
    for key, old in base["runs"].items():
        if not key.startswith("train/"):
            continue
        new = current["runs"].get(key, {})
        control = key.rsplit("/", 1)[0] + "/pytorch"
        pt = current["runs"].get(control, {})
        if not new.get("step_median_ms") or not pt.get("step_median_ms"):
            reasons.append(key)
            continue
        counts = new["timed_execution_stats"]
        if (old["tokens_per_step"] != new["tokens_per_step"]
                or (key != control and (counts.get("cpu_fallback_ops") != 0
                    or len(new["timed_step_execution_stats"]) != new["timed_steps"]))):
            reasons.append(key)
        a, b = old["step_median_ms"], new["step_median_ms"]
        drift = pt["step_median_ms"] / base["runs"][control]["step_median_ms"]
        row = dict(case=key, baseline_ms=a, current_ms=b, step_delta_pct=round(100*(b/a-1), 3),
                   pytorch_delta_pct=round(100*(drift-1), 3), relative_speedup=round(a/b*drift, 4),
                   tok_per_s=new["tok_per_s"], vram_delta_mib=round(
                       new["vram"]["peak_active_mib"] - old["vram"]["peak_active_mib"], 3),
                   fallback_ops=counts.get("cpu_fallback_ops", ""))
        for phase, ms in new["phases_median_ms"].items():
            row[phase + "_delta_ms"] = round(ms - old["phases_median_ms"][phase], 3)
        rows.append(row)
    return rows, reasons


def metrics(task, result):
    if task == "transfer":
        return result["metrics"]
    if task == "linear":
        return {k: result[k] for k in ("first_ms", "median_ms")}
    if task == "micro":
        return {f"{name}/{key}": value for name, op in result.items()
                for key, value in op.items() if key.endswith("_ms")}
    values = {"ram_peak_mib": result["peak_cpu_hwm_mib"],
              "vram_active_peak_mib": result["vram"]["peak_active_mib"]}
    if task == "train":
        values.update(step_ms=result["step_median_ms"], tok_per_s=result["tok_per_s"],
                      step_p95_ms=float(np.percentile(result["step_samples_ms"], 95)))
        values.update({k + "_ms": v for k, v in result["phases_median_ms"].items()})
    elif task == "kv":
        values.update({f"{batch}/{key}": v for batch, row in result["batches"].items()
                       for key, v in row.items() if key.endswith(("_ms", "_tok_per_s"))})
    return values


def compare_arrays(reference, candidate):
    if reference.shape != candidate.shape or not reference.size:
        raise ValueError("incompatible shapes")
    if not (np.isfinite(reference).all() and np.isfinite(candidate).all()):
        raise ValueError("non-finite values")
    return float(np.max(np.abs(reference - candidate)))


def attention_check(reference, actual):
    keys = ("output", "grad_q", "grad_k", "grad_v")
    errors = {k: compare_arrays(reference[k], actual[k]) for k in keys}
    passed = all(np.allclose(reference[k], actual[k], atol=0.005, rtol=0.01) for k in keys)
    return dict(max_abs=errors, passed=passed)


def trial_comparison(reference, candidate):
    """Negative deltas favor the candidate. Compare the same optimizer and seed."""
    if "error" in reference or "error" in candidate:
        return {"passed": False}
    same = all(reference[k] == candidate[k] for k in ("seed", "scale", "dtype", "warmup_steps", "timed_steps"))
    return dict(passed=same and bool(np.isclose(reference["validation_loss"], candidate["validation_loss"],
                                                atol=0.005, rtol=0.01)),
                loss_abs=abs(reference["validation_loss"] - candidate["validation_loss"]),
                step_delta_pct=round(100 * (candidate["step_median_ms"] / reference["step_median_ms"] - 1), 3),
                muon_delta_ms=round(candidate["phases_median_ms"]["optimizer_muon"] -
                                    reference["phases_median_ms"]["optimizer_muon"], 3),
                forward_delta_ms=round(candidate["phases_median_ms"]["forward_loss"] -
                                       reference["phases_median_ms"]["forward_loss"], 3),
                backward_delta_ms=round(candidate["phases_median_ms"]["backward"] -
                                        reference["phases_median_ms"]["backward"], 3),
                peak_delta_mib=round(candidate["vram"]["peak_active_mib"] - reference["vram"]["peak_active_mib"], 3))


def diagnostics(data, path=""):
    issues = []
    for key, value in data.items():
        name = f"{path}/{key}"
        if isinstance(value, dict):
            issues.extend(diagnostics(value, name))
        elif key == "error" or (key.endswith("passed") and value is False):
            issues.append(f"{name}={value}")
        elif key in ("cpu_fallback_ops", "fused_adamw_fallback_ops") and value:
            issues.append(f"{name}={value}")
    return issues


def worker_env(threads, workers):
    count = str(threads)
    return dict(os.environ, FIRE_NUM_THREADS=count, OMP_NUM_THREADS=count,
                MKL_NUM_THREADS=count, OPENBLAS_NUM_THREADS=count, FIRE_CPU_GEMM_WORKERS=workers)


def setup(args, env, meta):
    if args.profile != "cpu":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Pilih runtime GPU di Colab, lalu jalankan ulang.")
        props = torch.cuda.get_device_properties(0)
        meta.update(gpu=props.name, sm=[props.major, props.minor], vram_bytes=props.total_memory,
                    cuda=torch.version.cuda, nanochat=suite.NANOCHAT_COMMIT,
                    driver=subprocess.getoutput("nvidia-smi --query-gpu=driver_version --format=csv,noheader"))
        env["LD_LIBRARY_PATH"] = suite.build_ld_path()
        dest = ROOT / "target" / suite.NANOCHAT_COMMIT
        if not (dest / "nanochat/gpt.py").is_file():
            if dest.exists():
                raise RuntimeError(f"Incomplete NanoChat directory: {dest}")
            suite.download_and_extract(suite.NANOCHAT_TARBALL, dest)
    if args.profile != "cpu" and args.ab in ("engine", "gram", "fp16", "static", "tensorcore", "symmetric", "compact", "polar", "latest"):
        subprocess.run(["nvcc", "-O3", f"-arch=sm_{props.major}{props.minor}", "-shared",
                        "-Xcompiler", "-fPIC", "benchmark/muon.cu", "-lcublas", "-o", "target/muon.so"],
                       cwd=ROOT, check=True)
    if not args.skip_build:
        command = ["cargo", "build", "--locked", "--release", "-p", "fire-ffi", "-j", str(args.jobs)]
        meta.update(command=command, rustc=subprocess.getoutput("rustc --version"),
                    target_preexisting=(ROOT / "target/release").exists())
        start = time.perf_counter()
        subprocess.run(command, cwd=ROOT, check=True)
        meta["fire_build_s"] = time.perf_counter() - start
    lib = "fire_ffi.dll" if os.name == "nt" else "libfire_ffi.so"
    if not args.skip_build or not env.get("FIRE_FFI_LIB"):
        env["FIRE_FFI_LIB"] = str(ROOT / "target/release" / lib)
    if not Path(env["FIRE_FFI_LIB"]).is_file():
        raise FileNotFoundError(env["FIRE_FFI_LIB"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["cpu", "quick", "full"], default="quick")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1, help="CPU GEMM thread budget per framework")
    parser.add_argument("--workers", choices=["scoped", "persistent"], default="scoped")
    parser.add_argument("--ab", choices=["engine", "gram", "muon", "attention", "fp16", "static", "tensorcore", "symmetric", "compact", "polar", "latest"], default="compact")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    full = args.profile == "full"
    steps = args.steps if args.steps is not None else (10 if full else 3)
    warmup = args.warmup if args.warmup is not None else (4 if full else 1)
    if args.ab == "polar" and full and warmup + steps <= 10:
        parser.error("Polar Express needs more than 10 total updates to measure the new path")
    if steps < 1 or warmup < 0 or args.jobs < 1 or args.threads < 1:
        parser.error("steps, threads and jobs must be positive, warmup must be nonnegative")
    now = datetime.datetime.now(datetime.timezone.utc)
    out = args.out or HERE / "results" / now.strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / "source.json"
    from importlib.metadata import version
    meta = dict(date=now.isoformat(), platform=platform.platform(), python=sys.version,
                pytorch=version("torch"), numpy=np.__version__, profile=args.profile,
                warmup=warmup, steps=steps, seed=42, threads=args.threads, fire_workers=args.workers,
                source=json.loads(source.read_text()) if source.exists() else
                subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    env = worker_env(args.threads, args.workers)
    spec_label = "native" if args.ab == "engine" else "gram"
    latest = args.ab == "latest"
    polar_trial = args.ab == "polar"
    compact_trial = args.ab in ("compact", "polar", "latest")
    symmetric_trial = args.ab in ("symmetric", "compact", "polar", "latest")
    tensor_trial = args.ab in ("tensorcore", "symmetric", "compact", "polar", "latest")
    static_trial = args.ab == "static"
    fp16_trial = args.ab == "fp16"
    attention_trial = args.ab == "attention"
    meta.update(fire_tiled_attention=attention_trial, ab=args.ab)
    runs, checks, rows, issues = {}, {}, [], []

    def save():
        tmp = out / "raw.tmp"
        tmp.write_text(json.dumps(dict(environment=meta, runs=runs, checks=checks, issues=issues),
                                  indent=2, allow_nan=False), encoding="utf8")
        tmp.replace(out / "raw.json")
        with (out / "comparison.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["case", "variant", "metric", "pytorch", "fire", "fire_delta_pct", "speedup"])
            writer.writerows(rows)

    def measure(case, task, fw, dtype, scale, path, fused=False, *, candidate=True, mode=None, reuse=True, fusion=None):
        variant = "fire_fused" if fused else fw
        name = f"{case}/{variant}"
        spec = dict(task=task, framework=fw, dtype=dtype, scale=scale, warmup=warmup, steps=steps, fused=fused)
        if args.ab in ("engine", "gram", "fp16", "static", "tensorcore", "symmetric", "compact", "polar", "latest") and task == "train" and fw == "fire" and fused and (candidate or fp16_trial or static_trial or tensor_trial):
            spec["muon_mode"] = mode or spec_label
        print(name, flush=True)
        cmd = [sys.executable, str(HERE / "worker.py"), json.dumps(spec), str(path)]
        try:
            child_env = dict(env, FIRE_CUDA_TILED_ATTN=str(int(attention_trial and candidate)),
                             FIRE_CUDA_STACK_INDEXING=str(int(args.ab != "muon" or candidate)))
            if fp16_trial:
                child_env["FIRE_CUDA_NATIVE_FP16"] = str(int(candidate))
                child_env.pop("FIRE_CUDA_TRAIN_CACHE_MIB", None)
                if candidate and reuse and task=="train" and dtype=="float16" and scale=="d12" and fw=="fire":
                    child_env["FIRE_CUDA_TRAIN_CACHE_MIB"] = "4608"
            child_env.pop("FIRE_STATIC_STEP", None)
            child_env["FIRE_CUDA_TC_ATTN_BWD"] = str(int(tensor_trial and (candidate or symmetric_trial)))
            child_env["FIRE_MUON_SYMMETRIC"] = str(int(compact_trial or (symmetric_trial and candidate)))
            child_env["FIRE_MUON_COMPACT"] = str(int(latest or polar_trial or (compact_trial and candidate)))
            child_env["FIRE_MUON_POLAR"] = "5" if polar_trial and candidate else "0"
            if latest:
                target = fw == "fire" and scale == "d12" and dtype == "float16"
                child_env.update(
                    FIRE_NANOCHAT_SCALE_MLP="fused" if target else "0",
                    FIRE_NANOCHAT_FP32_RESIDUAL=str(int(target)),
                    FIRE_NANOCHAT_FUSED_RMS=str(int(target)),
                    FIRE_NANOCHAT_FP32_RESTORE="1",
                    FIRE_MUON_TC=str(int(target and task == "train" and fused and candidate)),
                )
            if tensor_trial:
                child_env.update(FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_FUSED_ATTN_BWD="0")
                child_env.pop("FIRE_CUDA_TRAIN_CACHE_MIB", None)
                if task=="train" and dtype=="float16" and scale=="d12" and fw=="fire":
                    child_env["FIRE_CUDA_TRAIN_CACHE_MIB"] = "4608"
            if static_trial:
                child_env["FIRE_CUDA_NATIVE_FP16"] = "1"
                child_env["FIRE_CUDA_FUSED_ATTN_BWD"] = str(int(candidate if fusion is None else fusion))
                child_env.pop("FIRE_CUDA_TRAIN_CACHE_MIB", None)
                if task=="train" and dtype=="float16" and scale=="d12" and fw=="fire":
                    child_env["FIRE_CUDA_TRAIN_CACHE_MIB"] = "4608"
                    if candidate and fused:
                        child_env["FIRE_STATIC_STEP"] = "1"
            p = subprocess.run(cmd, cwd=ROOT, env=child_env, capture_output=True, text=True, timeout=900)
            if p.returncode or "@@RESULT@@" not in p.stdout:
                raise RuntimeError(f"exit {p.returncode}: " + (p.stdout + p.stderr)[-2400:])
            result = json.loads(p.stdout.rsplit("@@RESULT@@", 1)[1])
        except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            print(str(exc)[-500:], flush=True)
            result = {"error": str(exc)}
        if fw == "fire" and task == "train":
            if fp16_trial:
                result["native_fp16"] = candidate
                result["cache_limit_mib"] = int(child_env.get("FIRE_CUDA_TRAIN_CACHE_MIB", 512))
            if static_trial:
                result["fused_attention_bwd"] = child_env["FIRE_CUDA_FUSED_ATTN_BWD"]=="1"
                result["cache_limit_mib"] = int(child_env.get("FIRE_CUDA_TRAIN_CACHE_MIB", 512))
            if tensor_trial:
                result["tensor_core_bwd_requested"] = candidate or symmetric_trial
                result["cache_limit_mib"] = int(child_env.get("FIRE_CUDA_TRAIN_CACHE_MIB", 512))
            result["tiled_attention_enabled"] = attention_trial and candidate
            result["stack_indexing_enabled"] = args.ab != "muon" or candidate
        runs[name] = result
        issues.extend(diagnostics(result, name))
        save()
        return result

    def pair(task, scale, dtype="float32"):
        case = f"{task}/{scale}/{dtype}"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shared.npz"
            ref = measure(case, task, "pytorch", dtype, scale, path)
            for fused in ([False, True] if full and task in ("train", "parity") else [False]):
                variant = "fire_fused" if fused else "fire"
                key = f"{case}/{variant}"
                actual_path = Path(folder) / "actual.npz" if task in ("linear", "attention") else path
                ab = fused and case == "train/d12/float16"
                if ab:
                    base_label, new_label = ("dense", "tiled") if attention_trial else ("generic", "optimized")
                    if args.ab in ("engine", "gram", "fp16", "static", "tensorcore", "symmetric", "compact", "polar", "latest"):
                        base_label, new_label = "legacy", spec_label
                    if fp16_trial:
                        base_label, new_label = "software", "reuse"
                    if static_trial:
                        base_label, new_label = "pool", "combined"
                    if tensor_trial:
                        base_label, new_label = ("gram", "symmetric") if symmetric_trial else ("p3", "tensorcore")
                    if compact_trial:
                        base_label, new_label = ("compact", "polar") if polar_trial else ("symmetric", "compact")
                    if latest:
                        base_label, new_label = "compact", "tc_muon"
                    first = measure(f"ab/{base_label}_first", task, "fire", dtype, scale, actual_path, True, candidate=False)
                if ab and args.ab == "gram":
                    direct = measure("ab/native_first", task, "fire", dtype, scale, actual_path, True, mode="native")
                if ab and fp16_trial:
                    hw = measure("ab/hardware_first", task, "fire", dtype, scale, actual_path, True, reuse=False)
                if ab and static_trial:
                    def variant_run(label, planned, fusion):
                        return measure("ab/"+label, task, "fire", dtype, scale, actual_path, True,
                                       candidate=planned, fusion=fusion)
                    packed = variant_run("fusion_first", False, True)
                    arena = variant_run("plan_first", True, False)
                actual = measure(case, task, "fire", dtype, scale, actual_path, fused)
                if ab:
                    repeat = measure(f"ab/{new_label}_first", task, "fire", dtype, scale, actual_path, True)
                    if args.ab == "gram":
                        direct2 = measure("ab/native_last", task, "fire", dtype, scale, actual_path, True, mode="native")
                        for label, old, new in [("native_then_gram", direct, actual), ("gram_then_native", direct2, repeat)]:
                            checks[label] = trial_comparison(old, new)
                            issues.extend(diagnostics(checks[label], label))
                    if fp16_trial:
                        hw2 = measure("ab/hardware_last", task, "fire", dtype, scale, actual_path, True, reuse=False)
                    if static_trial:
                        arena2 = variant_run("plan_last", True, False)
                        packed2 = variant_run("fusion_last", False, True)
                    control = measure(f"ab/{base_label}_last", task, "fire", dtype, scale, actual_path, True, candidate=False)
                    if args.ab == "gram":
                        for label, old, new in [("legacy_then_native", first, direct),
                                                ("native_then_legacy", control, direct2)]:
                            check = trial_comparison(old, new)
                            check["passed"] &= check.get("loss_abs") == 0
                            checks[label] = check
                            issues.extend(diagnostics(check, label))
                    if fp16_trial:
                        for label, old, new in [("software_then_hardware", first, hw),
                                                ("hardware_then_software", control, hw2),
                                                ("hardware_then_reuse", hw, actual),
                                                ("reuse_then_hardware", hw2, repeat)]:
                            check = trial_comparison(old, new)
                            check["passed"] &= check.get("loss_abs") == 0
                            checks[label] = check
                            issues.extend(diagnostics(check, label))
                    if static_trial:
                        for label, old, new in [("pool_then_fusion", first, packed),
                                                ("fusion_then_pool", control, packed2),
                                                ("pool_then_plan", first, arena),
                                                ("plan_then_pool", control, arena2),
                                                ("plan_then_combined", arena, actual),
                                                ("combined_then_plan", arena2, repeat)]:
                            check = trial_comparison(old, new)
                            check["passed"] &= check.get("loss_abs") == 0
                            checks[label] = check
                            issues.extend(diagnostics(check, label))
                    for order, old, new in [(f"{base_label}_then_{new_label}", first, actual),
                                            (f"{new_label}_then_{base_label}", control, repeat)]:
                        result = trial_comparison(old, new)
                        if fp16_trial or static_trial:
                            result["passed"] &= result.get("loss_abs") == 0
                        if latest:
                            result["passed"] &= (old.get("native_muon") or {}).get("tc") is False
                            result["passed"] &= (new.get("native_muon") or {}).get("tc") is True
                            result["passed"] &= all(old.get(k) and new.get(k) for k in
                                                    ("fused_fp16_mlp", "fp32_restore", "fused_residual_rms"))
                        elif polar_trial:
                            result["passed"] &= (old.get("native_muon") or {}).get("polar") == 0
                            result["passed"] &= (new.get("native_muon") or {}).get("polar") == 5
                            result["passed"] &= bool((new.get("native_muon") or {}).get("polar_calls"))
                        elif symmetric_trial:
                            flag = "compact" if compact_trial else "symmetric"
                            result["passed"] &= (old.get("native_muon") or {}).get(flag) is False
                            result["passed"] &= (new.get("native_muon") or {}).get(flag) is True
                            if compact_trial:
                                result["passed"] &= result.get("loss_abs") == 0
                        checks[order] = result
                        print(order, result, flush=True)
                        issues.extend(diagnostics(result, order))
                if task == "train" and fused:
                    if args.ab in ("engine", "gram", "fp16", "static", "tensorcore", "symmetric", "compact", "polar", "latest"):
                        trial = trial_comparison(first if ab else runs[case + "/fire"], actual)
                        stats = actual.get("native_muon") or {}
                        trial["passed"] &= bool(stats.get("calls")) and stats.get("mode") == spec_label
                        if args.ab in ("gram","tensorcore","symmetric","compact","polar","latest"):
                            trial["passed"] &= bool(stats.get("gram_calls"))
                        elif ab:
                            trial["passed"] &= trial.get("loss_abs") == 0
                    else:
                        trial = suite.compare_adamw_trial_timing(runs[case + "/fire"], actual)
                    checks[key] = trial
                    if not trial["passed"]:
                        issues.append(key + " optimizer timing validation failed")
                if "error" in ref or "error" in actual:
                    continue
                if task == "attention":
                    with np.load(path) as a, np.load(actual_path) as b:
                        checks[key] = attention_check(a, b)
                    if not checks[key]["passed"]:
                        issues.append(key + " attention output/gradient mismatch")
                    continue
                if task == "linear":
                    with np.load(path) as a, np.load(actual_path) as b:
                        checks[key] = {k: compare_arrays(a[k], b[k]) for k in a.files}
                        if not all(np.allclose(a[k], b[k], rtol=1e-4,
                                               atol=0.001 if "float16" in k else 1e-5) for k in a.files):
                            issues.append(key + " output/gradient mismatch")
                        if any(not item["contiguous"] for item in actual["projection"].values()):
                            issues.append(key + " noncontiguous projection weight gradient")
                if task == "parity":
                    checks[key] = {k: compare_arrays(np.asarray(ref[k]), np.asarray(actual[k]))
                                   for k in ("losses", "pre_logits", "dec_logits")}
                    for k in ("pre_logits", "dec_logits"):
                        checks[key][k + "_cos"] = suite._cos_sim(ref[k], actual[k])
                    if (checks[key]["losses"] > 0.02 or
                            min(checks[key][k + "_cos"] for k in ("pre_logits", "dec_logits")) < 0.97):
                        issues.append(key + " d6 loss/logit drift")
                    continue
                pt, fr = metrics(task, ref), metrics(task, actual)
                for metric in sorted(pt.keys() & fr.keys()):
                    a, b = pt[metric], fr[metric]
                    ratio = "" if not a or not b or metric.endswith("_mib") else round(
                        b / a if metric.endswith("_per_s") else a / b, 4)
                    rows.append([case, variant, metric, a, b, round(100 * (b / a - 1), 3) if a else "", ratio])
                    if metric in ("step_ms", "median_ms", "B1/tpot_ms"):
                        print(f"  {metric} PyTorch {a} | {variant} {b} | speedup {ratio}", flush=True)
        save()

    print("Output", out, flush=True)
    save()
    setup(args, env, meta)
    if tensor_trial and args.profile != "cpu" and "T4" not in meta["gpu"].split():
        raise RuntimeError("Select T4 for --ab tensorcore, symmetric, compact or polar, or choose --ab fp16 on other GPUs")
    pair("linear", "cpu")
    if args.profile != "cpu":
        if not measure("cuda", "check", "fire", "float32", "cuda", out).get("cuda_is_available"):
            raise RuntimeError("Fire CUDA unavailable, see raw.json")
        if args.ab in ("engine", "gram", "fp16", "static", "tensorcore", "symmetric", "compact", "polar", "latest"):
            measure("muon", "muon_check", "fire", "float32", "d12", out)
        pair("linear", "cuda")
        pair("attention", "cuda", "float16")
        if full:
            pair("attention", "d12_mask", "float16")
            if tensor_trial:
                pair("attention", "d12_causal", "float16")
        pair("transfer", "cuda")
        for dtype in (["float16", "float32"] if full else ["float16"]):
            pair("parity", "d6", dtype)
            pair("train", "d6", dtype)
            pair("kv", "d6", dtype)
            if full:
                pair("train", "d12", dtype)
                with tempfile.TemporaryDirectory() as folder:
                    for fused in (False, True):
                        measure("state/d12/" + dtype, "parity", "fire", dtype, "d12",
                                Path(folder) / "d12.npz", fused)
        if full:
            pair("micro", "mixed", "mixed")
            # Separate process after all timings. CPU-side ATen events identify
            # selected implementations without altering any measured step.
            trace = measure("trace/d12/float16", "trace", "pytorch", "float16", "d12", out)
            print("PyTorch SDPA", trace.get("attention_ops", {}))
    meta["complete"] = True
    for label, path in ([("baseline", BASELINE), ("previous", PREVIOUS)] if full else []):
        base = json.loads(path.read_text(encoding="utf8"))
        changes, reasons = compare_baseline(base, dict(environment=meta, runs=runs, issues=issues))
        meta[label] = dict(file=path.name, source=base["environment"]["source"], warnings=reasons)
        if reasons:
            print("Perbandingan perlu ditinjau", label, reasons)
        if changes:
            with (out / (label + ".csv")).open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=list(changes[0]))
                writer.writeheader()
                writer.writerows(changes)
    save()
    print("Diagnostics", checks)
    if issues:
        print(*issues, sep="\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
