#!/usr/bin/env python3
"""One-command Google Colab NVIDIA Tesla T4 re-benchmark & parity suite for Fire vs. PyTorch.

Run directly inside a Google Colab T4 cell:
    !curl -sSL https://raw.githubusercontent.com/Mesosfer-AI/fire/main/scripts/run_colab_t4_suite.py | python3 -u

Run the optional Fire eager vs. fused AdamW trial:
    !curl -fsSL https://raw.githubusercontent.com/Mesosfer-AI/fire/main/scripts/run_colab_t4_suite.py | python3 -u - --fused-adamw
"""
from __future__ import annotations

import argparse, base64, datetime, glob, hashlib, json, math, os, platform, shutil, site
import statistics, subprocess, sys, tarfile, tempfile, textwrap, time, types, urllib.request, zlib
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable
from zipfile import ZipFile

FIRE_TARBALL = "https://github.com/Mesosfer-AI/fire/archive/refs/heads/main.tar.gz"
FIRE_API_MAIN = "https://api.github.com/repos/Mesosfer-AI/fire/commits/main"
NANOCHAT_COMMIT = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"
NANOCHAT_TARBALL = f"https://github.com/karpathy/nanochat/archive/{NANOCHAT_COMMIT}.tar.gz"
FIRE_DIR, NANOCHAT_DIR, OUT_JSON = Path("/content/fire"), Path("/content/nanochat_pkg"), Path("/content/nanochat_colab_t4_after.json")
JSON_START, JSON_END = "@@JSON_START@@", "@@JSON_END@@"
ADAMW_TRIAL_SEED = 42
ADAMW_D12_MATRICES_PER_STEP = 8  # Token embedding, LM head, and six value embeddings.
ADAMW_TRIAL_RTOL = 1e-4
ADAMW_TRIAL_LOSS_ATOL = 1e-5
ADAMW_TRIAL_STATE_ATOL = 2e-6
ADAMW_TRIAL_PARITY_STEPS = 3
ADAMW_PARITY_CASES = ("float32", "float16", "d12_float32", "d12_float16")
ADAMW_INIT_FINGERPRINT = "initialization_sha256"
D12_KERNEL_PARITY_CASES = ("d12_fp16_softcap_ce", "d12_f32_muon_row_norm",
                           "d12_f32_muon_column_norm", "d12_f32_muon_frobenius")
POLAR_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462), (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393), (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)
BASELINE = {
    "d6_f32_step_ms": 71765.442, "d6_f16_step_ms": 62809.38, "d12_f32_fwd_ms": 209994.071,
    "1_embedding_d6_f32": 30.899, "2_rmsnorm_d6_f32": 50.495, "3a_linear_3d_d6_f32": 1238.528,
    "3b_matmul_2d_contig_d6_f32": 1100.923, "3c_matmul_2d_d12_f16": 27.246, "3d_lm_head_d6_f32": 3984.438,
    "4a_rope_nanochat_d6_f32": 73.751, "5a_sdpa_causal_d6_f32": 1800.861, "5b_sdpa_sliding_window_d6_f32": 1019.818,
    "6_mlp_relu_sq_d6_f32": 130.304, "7a_softcap_ce_d6_f32": 1108.128,
    "8a_muon_polar_noncontig_6x384x1536_f32": 6274.833, "8c_adamw_4096x384_f32": 269.79,
}


def run_cmd_stream(cmd: list[str], *, cwd: Path | None = None) -> int:
    proc = subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout: print(line, end="", flush=True)
    return proc.wait()


def build_ld_path() -> str:
    import torch
    _ = torch.empty(1, device="cuda")
    dirs: list[str] = []; seen: set[str] = set()
    def _add(p: str) -> None:
        if p and os.path.isdir(p) and p not in seen: seen.add(p); dirs.append(p)
    if Path("/proc/self/maps").exists():
        for ln in Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 6 and ".so" in parts[-1] and any(k in os.path.basename(parts[-1]) for k in ("libcuda", "libnvrtc", "libcublas", "libcusolver", "libcudart")):
                _add(os.path.dirname(parts[-1]))
    for std in ("/usr/lib64-nvidia", "/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"): _add(std)
    for root in list(site.getsitepackages()) + list(sys.path):
        for pat in glob.glob(os.path.join(root, "nvidia", "*", "lib")): _add(pat)
    for cur in os.environ.get("LD_LIBRARY_PATH", "").split(":"): _add(cur)
    return ":".join(dirs)


def download_and_extract(url: str, dest: Path, *, preserve: tuple[str, ...] = ()) -> None:
    ts = int(time.time())
    tgz, ext, bak = Path(f"/tmp/dl_{dest.name}_{ts}.tar.gz"), Path(f"/tmp/ext_{dest.name}_{ts}"), Path(f"/tmp/bak_{dest.name}_{ts}")
    req = urllib.request.Request(url, headers={"User-Agent": "fire-colab-bench/1.0", "Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=120) as resp, tgz.open("wb") as fh: shutil.copyfileobj(resp, fh)
    ext.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(ext, filter="data") if sys.version_info >= (3, 12) else tf.extractall(ext)
    roots = [p for p in ext.iterdir() if p.is_dir()]
    if not roots: raise RuntimeError(f"Empty archive from {url}")
    saved: list[tuple[str, Path]] = []
    if dest.exists():
        bak.mkdir(parents=True, exist_ok=True)
        for nm in preserve:
            if (dest / nm).exists(): shutil.move(str(dest / nm), str(bak / nm)); saved.append((nm, bak / nm))
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True); shutil.move(str(roots[0]), str(dest))
    for nm, bp in saved:
        if (dest / nm).exists(): shutil.rmtree(dest / nm)
        shutil.move(str(bp), str(dest / nm))
    shutil.rmtree(ext, ignore_errors=True); shutil.rmtree(bak, ignore_errors=True); tgz.unlink(missing_ok=True)


def run_child(cmd: list[str], env: dict[str, str], label: str, *, marker: bool = True, timeout_s: int = 360) -> dict[str, Any]:
    print(f"[RUN] {label} ...", flush=True); t0 = time.perf_counter()
    try: cp = subprocess.run(cmd, cwd=str(FIRE_DIR), env=env, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] {label} ({timeout_s}s)", flush=True); return {"error": f"TimeoutExpired after {timeout_s}s"}
    dt, out = round(time.perf_counter() - t0, 2), cp.stdout or ""
    if cp.returncode != 0:
        tail = ((cp.stderr or "") + "\n" + out).strip().splitlines()[-12:]
        print(f"[FAIL] {label} (rc={cp.returncode}, {dt}s): {' | '.join(tail[-3:])}", flush=True)
        return {"error": f"rc={cp.returncode}", "tail": tail}
    try:
        payload = out.split(JSON_START)[-1].split(JSON_END)[0].strip() if (marker and JSON_START in out and JSON_END in out) else out[out.find("{"):].strip()
        res = json.loads(payload); print(f"[OK] {label} ({dt}s)", flush=True); return res
    except Exception as exc:
        print(f"[PARSE_ERR] {label}: {exc}", flush=True); return {"error": f"JSON parse failed: {exc}", "stdout_tail": out.splitlines()[-8:]}


def _load_mod(framework: str, dtype: str) -> tuple[Any, Callable[[], None]]:
    os.environ["NANOCHAT_DTYPE"] = dtype
    for _opt in ("rustbpe", "tiktoken"):
        sys.modules.setdefault(_opt, types.ModuleType(_opt))
    for p in (str(FIRE_DIR / "python"), str(FIRE_DIR / "scripts"), str(NANOCHAT_DIR)):
        if p not in sys.path: sys.path.insert(0, p)
    if framework == "fire":
        from benchmark_nanochat_colab_t4 import install_fire_torch_compat
        mod = install_fire_torch_compat(str(FIRE_DIR / "python"), compile_mode="eager")
        return mod, (lambda: mod.synchronize("cuda"))
    import torch as mod
    mod.compile = lambda fn=None, *a, **kw: (lambda f: f) if fn is None else fn  # type: ignore[assignment]
    return mod, mod.cuda.synchronize


def _cos_sim(a: list[float], b: list[float]) -> float:
    return round(sum(x * y for x, y in zip(a, b)) / max(math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)), 1e-12), 7)


def _exec_stats(mod: Any) -> dict[str, int]:
    s = mod.execution_stats()
    return {k: int(s[k]) for k in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")}


def worker_cuda_check() -> dict[str, Any]:
    sys.path.insert(0, str(FIRE_DIR / "python")); import fire
    avail = bool(fire.cuda_is_available())
    return {"cuda_is_available": avail, "cuda_device_count": int(fire.cuda_device_count()) if avail else 0, "device_name": str(fire.device_name("cuda")) if avail else "unavailable"}


def _adamw_snapshot_array(value: Any) -> Any:
    import numpy as np

    return value if isinstance(value, np.ndarray) else value.detach().cpu().numpy()


def write_adamw_trial_snapshot(path: str | Path, state: dict[str, Any]) -> None:
    import numpy as np

    # Write NumPy's NPZ container one tensor at a time. A d12 AdamW snapshot is over 2 GiB.
    with ZipFile(path, "w") as archive:
        for name, tensor in state.items():
            with archive.open(f"{name}.npy", "w", force_zip64=True) as record:
                np.save(record, _adamw_snapshot_array(tensor), allow_pickle=False)


def _adamw_initialization_fingerprint(model: Any, idx: Any, tgt: Any) -> Any:
    import numpy as np

    digest = hashlib.sha256()
    for name, tensor in (*model.named_parameters(), ("idx", idx), ("targets", tgt)):
        array = np.ascontiguousarray(_adamw_snapshot_array(tensor))
        digest.update(repr((name, array.shape, array.dtype.str)).encode("utf-8"))
        digest.update(memoryview(array).cast("B"))
    return np.frombuffer(digest.digest(), dtype=np.uint8)


def compare_adamw_trial_state(reference: Any, actual: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    if set(reference) != set(actual):
        return {
            "passed": False,
            "missing": sorted(set(reference) - set(actual)),
            "unexpected": sorted(set(actual) - set(reference)),
        }
    names = set(actual) - {ADAMW_INIT_FINGERPRINT}
    same_initialization = ADAMW_INIT_FINGERPRINT not in actual or np.array_equal(
        reference[ADAMW_INIT_FINGERPRINT], actual[ADAMW_INIT_FINGERPRINT]
    )
    if not same_initialization:
        return {"passed": False, "same_initialization": False, "checked_tensors": 0}
    failures = []
    max_abs_diff: dict[str, float] = {}
    for name in actual:
        if name not in names:
            continue
        candidate = _adamw_snapshot_array(actual[name])
        expected = reference[name]
        kind = name.split("::", 1)[0]
        atol = ADAMW_TRIAL_LOSS_ATOL if kind == "losses" else ADAMW_TRIAL_STATE_ATOL
        if (
            expected.shape != candidate.shape
            or expected.dtype != candidate.dtype
            or not np.isfinite(expected).all()
            or not np.isfinite(candidate).all()
        ):
            failures.append(name)
            continue
        diff = float(np.max(np.abs(candidate - expected), initial=0.0))
        if math.isfinite(diff):
            max_abs_diff[kind] = max(max_abs_diff.get(kind, 0.0), diff)
        if not np.allclose(candidate, expected, rtol=ADAMW_TRIAL_RTOL, atol=atol):
            failures.append(name)
    checked_tensors = len(names - {"losses"})
    return {
        "passed": not failures and "losses" in actual and checked_tensors > 0,
        "same_initialization": same_initialization,
        "checked_tensors": checked_tensors,
        "failures": failures,
        "max_abs_diff": max_abs_diff,
        "rtol": ADAMW_TRIAL_RTOL,
        "loss_atol": ADAMW_TRIAL_LOSS_ATOL,
        "state_atol": ADAMW_TRIAL_STATE_ATOL,
    }


def _adamw_same_gradient_probe(model: Any) -> tuple[Callable[..., Any], dict[str, Any]]:
    import numpy as np

    named_params = {id(param): name for name, param in model.named_parameters()}
    summary: dict[str, Any] = {"checked_updates": 0, "failures": [], "max_abs_diff": {}}

    def observe(eager: Callable[..., Any], tensors: tuple[Any, ...], scalars: tuple[Any, ...]) -> Any:
        if scalars[0].item() != 1:
            return None

        # Sample rows while keeping the model's gradient, hyperparameters and incoming states fixed.
        param, grad, first, second = (tensor[:64] if tensor.ndim and tensor.shape[0] > 64 else tensor for tensor in tensors)
        eager_param, eager_first, eager_second = (tensor.detach().clone() for tensor in (param, first, second))
        eager(eager_param, grad, eager_first, eager_second, *scalars)
        name = named_params[id(tensors[0])]

        def compare() -> None:
            summary["checked_updates"] += 1
            for kind, expected, actual in (
                ("parameter", eager_param, param),
                ("exp_avg", eager_first, first),
                ("exp_avg_sq", eager_second, second),
            ):
                expected_cpu, actual_cpu = (_adamw_snapshot_array(tensor) for tensor in (expected, actual))
                diff = float(np.max(np.abs(actual_cpu - expected_cpu), initial=0.0))
                if math.isfinite(diff):
                    summary["max_abs_diff"][kind] = max(summary["max_abs_diff"].get(kind, 0.0), diff)
                if not (
                    np.isfinite(expected_cpu).all() and np.isfinite(actual_cpu).all()
                    and np.allclose(actual_cpu, expected_cpu, rtol=ADAMW_TRIAL_RTOL, atol=ADAMW_TRIAL_STATE_ATOL)
                ):
                    summary["failures"].append(f"{kind}::{name}")

        return compare

    return observe, summary


def worker_parity(
    framework: str, dtype: str, npz_path: str, *,
    fused_adamw: bool = False, adamw_snapshot: str | None = None, scale: str = "d6",
    compare_eager_snapshot: bool = False,
) -> dict[str, Any]:
    import numpy as np
    mod, sync = _load_mod(framework, dtype)
    from benchmark_nanochat_colab_t4 import configure_fp16_mlp, install_fused_adamw, make_nanochat_config
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache
    from nanochat.gpt import GPT
    cfg, bsz, seq_len = make_nanochat_config(scale)
    if framework == "pytorch" or scale == "d12":
        mod.manual_seed(ADAMW_TRIAL_SEED)
        mod.cuda.manual_seed_all(ADAMW_TRIAL_SEED)
    model = GPT(cfg); model.init_weights(); model.to("cuda")
    configure_fp16_mlp(model, mod, framework, dtype, scale)
    initial_fingerprint = None
    if scale == "d12":
        idx = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
        tgt = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
        initial_fingerprint = _adamw_initialization_fingerprint(model, idx, tgt)
    elif framework == "pytorch":
        idx, tgt = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64), mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
        pre_idx, dec_idx = mod.randint(0, cfg.vocab_size, (1, 32), device="cuda", dtype=mod.int64), mod.randint(0, cfg.vocab_size, (1, 1), device="cuda", dtype=mod.int64)
        np.savez(npz_path, **{f"w::{k}": v.detach().cpu().numpy() for k, v in model.named_parameters()}, idx=idx.cpu().numpy(), tgt=tgt.cpu().numpy(), pre_idx=pre_idx.cpu().numpy(), dec_idx=dec_idx.cpu().numpy())
    else:
        with np.load(npz_path, allow_pickle=False) as data:
            with mod.no_grad():
                for k, dst in model.named_parameters(): dst.copy_(mod.from_numpy(np.ascontiguousarray(data[f"w::{k}"])).to(device="cuda", dtype=dst.dtype))
            idx, tgt, pre_idx, dec_idx = (mod.from_numpy(np.ascontiguousarray(data[n])).to(device="cuda", dtype=mod.int64) for n in ("idx", "tgt", "pre_idx", "dec_idx"))
    trial_counts = probe_summary = None
    if fused_adamw:
        observer, probe_summary = _adamw_same_gradient_probe(model)
        trial_counts = install_fused_adamw(mod, parity_observer=observer)
    opt, losses, step_ms, st0 = model.setup_optimizer(), [], [], None
    trial_fallbacks = 0
    for s in range(ADAMW_TRIAL_PARITY_STEPS):
        if framework == "fire": mod.reset_execution_stats()
        sync(); t0 = time.perf_counter(); loss = model(idx, targets=tgt); losses.append(float(loss.item()))
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); sync(); step_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
        if framework == "fire" and s == 0: st0 = _exec_stats(mod)
        if fused_adamw:
            trial_fallbacks += _exec_stats(mod)["cpu_fallback_ops"]
    logits = {}
    with mod.no_grad():
        losses.append(float(model(idx, targets=tgt).item()))
        if scale == "d6":
            kv = KVCache(1, cfg.n_kv_head, 64, cfg.n_embd // cfg.n_head, cfg.n_layer, "cuda", COMPUTE_DTYPE)
            logits["pre_logits"] = [float(v) for v in model(pre_idx, kv_cache=kv)[0, -1, :64].float().to(device="cpu").tolist()]
            logits["dec_logits"] = [float(v) for v in model(dec_idx, kv_cache=kv)[0, -1, :64].float().to(device="cpu").tolist()]
    sync()
    result = {"losses": losses, "step_times_ms": step_ms, **logits, **({"step0_exec_stats": st0} if st0 else {})}
    if adamw_snapshot is not None:
        names = {id(param): name for name, param in model.named_parameters()}
        snapshot: dict[str, Any] = {"losses": np.asarray(losses, dtype=np.float32)}
        if initial_fingerprint is not None:
            snapshot[ADAMW_INIT_FINGERPRINT] = initial_fingerprint
        for group in opt.param_groups:
            if group["kind"] != "adamw":
                continue
            for param in group["params"]:
                state = opt.state[param]
                for kind, tensor in (("parameter", param), ("exp_avg", state["exp_avg"]), ("exp_avg_sq", state["exp_avg_sq"])):
                    snapshot[f"{kind}::{names[id(param)]}"] = tensor
        if trial_counts is None and not compare_eager_snapshot:
            write_adamw_trial_snapshot(adamw_snapshot, snapshot)
        else:
            with np.load(adamw_snapshot, allow_pickle=False) as reference:
                parity = compare_adamw_trial_state(reference, snapshot)
            if compare_eager_snapshot:
                result["eager_repeat_parity"] = parity
                return result
            assert trial_counts is not None
            expected_d12 = ADAMW_D12_MATRICES_PER_STEP * ADAMW_TRIAL_PARITY_STEPS if scale == "d12" else None
            covered = trial_counts["applied"] > 0 and (
                expected_d12 is None or trial_counts["d12_matrix_updates"] == expected_d12
            )
            probe_passed = probe_summary is not None and probe_summary["checked_updates"] > 0 and not probe_summary["failures"]
            result["fused_adamw_parity"] = {
                **parity,
                "passed": parity["passed"] and covered and probe_passed and trial_fallbacks == 0,
                "state_passed": parity["passed"],
                "coverage_passed": covered,
                "expected_d12_matrix_updates": expected_d12,
                "same_gradient_update": {"passed": probe_passed, **(probe_summary or {})},
                "updates": trial_counts,
                "cpu_fallback_ops": trial_fallbacks,
            }
    return result


def worker_kv_infer(framework: str, dtype: str) -> dict[str, Any]:
    mod, sync = _load_mod(framework, dtype)
    from benchmark_nanochat_colab_t4 import get_peak_cpu_mib, make_nanochat_config
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import KVCache
    from nanochat.gpt import GPT
    mod.reset_peak_memory("cuda") if framework == "fire" else mod.cuda.reset_peak_memory_stats()
    cfg, _, _ = make_nanochat_config("d6"); model = GPT(cfg); model.init_weights(); model.to("cuda")
    t_pre, t_dec, reps, batches = 128, 32, 3, {}
    with mod.no_grad():
        for bsz in (1, 8):
            pre_idx, dec_idx = mod.randint(0, cfg.vocab_size, (bsz, t_pre), device="cuda", dtype=mod.int64), mod.randint(0, cfg.vocab_size, (bsz, 1), device="cuda", dtype=mod.int64)
            kv = KVCache(bsz, cfg.n_kv_head, t_pre + t_dec + 8, cfg.n_embd // cfg.n_head, cfg.n_layer, "cuda", COMPUTE_DTYPE)
            _ = model(pre_idx, kv_cache=kv)
            for _ in range(2): _ = model(dec_idx, kv_cache=kv)
            sync(); ttfts, tpots, pre_st, dec_st = [], [], None, None
            for r in range(reps):
                kv.reset()
                if framework == "fire": mod.reset_execution_stats()
                sync(); t0 = time.perf_counter(); _ = model(pre_idx, kv_cache=kv); sync(); t1 = time.perf_counter()
                if framework == "fire" and r == reps - 1: pre_st = _exec_stats(mod); mod.reset_execution_stats()
                t2 = time.perf_counter()
                for _ in range(t_dec): _ = model(dec_idx, kv_cache=kv)
                sync(); t3 = time.perf_counter()
                if framework == "fire" and r == reps - 1: dec_st = _exec_stats(mod)
                ttfts.append((t1 - t0) * 1000.0); tpots.append(((t3 - t2) * 1000.0) / t_dec)
            mt, mp = statistics.median(ttfts), statistics.median(tpots)
            batches[f"B{bsz}"] = {
                "batch_size": bsz, "prefill_len": t_pre, "decode_steps": t_dec,
                "ttft_ms": round(mt, 3), "prefill_tok_per_s": round((bsz * t_pre) / (mt / 1000.0), 1),
                "tpot_ms": round(mp, 3), "decode_tok_per_s": round(bsz / (mp / 1000.0), 1),
                **({"prefill_exec_stats": pre_st, "decode_exec_stats": dec_st} if pre_st else {}),
            }
    vm_hwm, _ = get_peak_cpu_mib()
    vram = ({"peak_active_mib": round(mod.memory_stats("cuda")["peak_active_bytes"] / 1048576, 3), "reserved_pooled_mib": round(mod.memory_stats("cuda")["reserved_pooled_bytes"] / 1048576, 3)} if framework == "fire" else {"peak_active_mib": round(mod.cuda.max_memory_allocated() / 1048576, 3), "reserved_pooled_mib": round(mod.cuda.max_memory_reserved() / 1048576, 3)})
    return {"framework": framework, "scale": "d6", "dtype": dtype, "batches": batches, "peak_cpu_hwm_mib": vm_hwm, "vram": vram}


def worker_native_opt() -> dict[str, Any]:
    mod, sync = _load_mod("fire", "float32")
    from benchmark_nanochat_colab_t4 import make_nanochat_config
    from nanochat.gpt import GPT
    cfg, bsz, seq_len = make_nanochat_config("d6"); model = GPT(cfg); model.init_weights(); model.to("cuda")
    muon_p = [p for n, p in model.named_parameters() if n.startswith("transformer.h.") and p.ndim == 2]; mids = {id(p) for p in muon_p}
    opt_a = mod.optim.AdamW([p for p in model.parameters() if id(p) not in mids], lr=1e-3, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01)
    opt_m = mod.optim.Muon(muon_p, lr=0.02, momentum=0.95, weight_decay=0.01, ns_steps=5)
    idx, tgt = mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64), mod.randint(0, cfg.vocab_size, (bsz, seq_len), device="cuda", dtype=mod.int64)
    a_ms, m_ms, stats = [], [], {}
    for step in range(4):
        model(idx, targets=tgt).backward(); sync(); mod.reset_execution_stats()
        t0 = time.perf_counter(); opt_a.step(); sync(); t1 = time.perf_counter(); sa = _exec_stats(mod)
        opt_m.step(); sync(); t2 = time.perf_counter(); sm = _exec_stats(mod)
        opt_a.zero_grad(); opt_m.zero_grad()
        if step >= 1:
            a_ms.append((t1 - t0) * 1000.0); m_ms.append((t2 - t1) * 1000.0)
            stats = {**sm, "adamw_fallback_ops": sa["cpu_fallback_ops"], "muon_fallback_ops": sm["cpu_fallback_ops"] - sa["cpu_fallback_ops"]}
    ma, mm = statistics.median(a_ms), statistics.median(m_ms)
    return {"fire_native_adamw_median_ms": round(ma, 3), "fire_native_muon_median_ms": round(mm, 3), "fire_native_total_median_ms": round(ma + mm, 3), "fire_native_stats": stats}


def worker_micro(framework: str) -> dict[str, Any]:
    mod, sync = _load_mod(framework, "float16")
    F, is_fire, f32, f16, i64 = mod.nn.functional, framework == "fire", mod.float32, mod.float16, mod.int64
    rn = lambda *sh, dt=f32, g=False: mod.randn(*sh, device="cuda", dtype=dt, requires_grad=g)
    def _bench(
        fn: Callable[[], Any], wu: int = 2, it: int = 5, *, prepare: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        for _ in range(wu):
            if prepare is not None:
                prepare()
            fn()
        sync(); ts, st = [], None
        for i in range(it):
            if prepare is not None:
                prepare()
            if is_fire and i == 0: mod.reset_execution_stats()
            sync(); t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) * 1000.0)
            if is_fire and i == 0: st = _exec_stats(mod)
        return {"median_ms": round(statistics.median(ts), 4), "iters": it, **({"exec_stats": st} if st else {})}
    def _fb(fn: Callable[[], Any], ps: list[Any], wu: int = 2, it: int = 5, *, grad: Any = None) -> dict[str, Any]:
        def backward(y: Any) -> None:
            if grad is not None:
                y.backward(grad)
            else:
                (y if y.ndim == 0 else y.sum()).backward()

        for _ in range(wu):
            for p in ps: p.grad = None
            backward(fn())
        sync(); ft, bt, fs, fbs = [], [], None, None
        for i in range(it):
            for p in ps: p.grad = None
            if is_fire and i == 0: mod.reset_execution_stats()
            sync(); t0 = time.perf_counter(); y = fn(); sync(); t1 = time.perf_counter()
            if is_fire and i == 0: fs = _exec_stats(mod)
            backward_start = time.perf_counter()
            backward(y); sync(); t2 = time.perf_counter()
            if is_fire and i == 0: fbs = _exec_stats(mod)
            ft.append((t1 - t0) * 1000.0); bt.append((t2 - backward_start) * 1000.0)
        mf, mb = statistics.median(ft), statistics.median(bt)
        return {"fwd_ms": round(mf, 4), "bwd_ms": round(mb, 4), "fwd_bwd_ms": round(mf + mb, 4), **({"fwd_stats": fs, "fwd_bwd_stats": fbs} if fs else {})}
    out: dict[str, Any] = {}
    def _run(k: str, th: Callable[[], dict[str, Any]]) -> None:
        try: out[k] = th()
        except Exception as exc: out[k] = {"error": f"{type(exc).__name__}: {exc}"}

    _run("0_matmul_2048_f32", lambda: (lambda a, b: _bench(lambda: a @ b))(rn(2048, 2048), rn(2048, 2048)))
    _run("1_embedding_d6_f32", lambda: (lambda w, idx: _fb((lambda: mod.embedding(w, idx)) if is_fire else (lambda: F.embedding(idx, w)), [w]))(rn(4096, 384, g=True), mod.randint(0, 4096, (4, 256), device="cuda", dtype=i64)))
    _run("2_rmsnorm_d6_f32", lambda: (lambda x: _fb(lambda: F.rms_norm(x, (384,)), [x]))(rn(4, 256, 384, g=True)))
    for tag, dt in (("f32", f32), ("f16", f16)):
        _run(f"3a_linear_3d_d6_{tag}", lambda dt=dt: (lambda x, w: _fb(lambda: F.linear(x, w), [x, w]))(rn(4, 256, 384, dt=dt, g=True), rn(1536, 384, dt=dt, g=True)))
        _run(f"3b_matmul_2d_contig_d6_{tag}", lambda dt=dt: (lambda x, w: _fb(lambda: x @ w, [x, w]))(rn(1024, 384, dt=dt, g=True), rn(384, 1536, dt=dt, g=True)))
        _run(f"3c_matmul_2d_d12_{tag}", lambda dt=dt: (lambda r: {"fwd_ms": r["median_ms"], **({"fwd_stats": r["exec_stats"]} if "exec_stats" in r else {})})((lambda a, b: _bench(lambda: a @ b))(rn(2048, 768, dt=dt), rn(768, 3072, dt=dt))))
    _run("3d_lm_head_d6_f32", lambda: (lambda x, w, x2, w2: {**_fb(lambda: F.linear(x, w), [x, w]), "fwd_2d_contig_ms": _bench(lambda: x2 @ w2)["median_ms"]})(rn(4, 256, 384, g=True), rn(4096, 384, g=True), rn(1024, 384), rn(384, 4096)))
    _run("4a_rope_nanochat_d6_f32", lambda: (lambda x, cs, sn: _fb(lambda: mod.cat([x[..., :32] * cs + x[..., 32:] * sn, x[..., :32] * (-sn) + x[..., 32:] * cs], 3), [x]))(rn(4, 256, 6, 64, g=True), rn(1, 256, 1, 32), rn(1, 256, 1, 32)))
    if is_fire: _run("4b_rope_fire_native_d6_f32", lambda: (lambda x: _fb(lambda: mod.apply_rope(x, 100000.0, 0), [x]))(rn(4, 6, 256, 64, g=True)))
    for tag, dt in (("f32", f32), ("f16", f16)):
        _run(f"5a_sdpa_causal_d6_{tag}", lambda dt=dt: (lambda q, k, v: _fb(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), [q, k, v]))(rn(4, 6, 256, 64, dt=dt, g=True), rn(4, 6, 256, 64, dt=dt, g=True), rn(4, 6, 256, 64, dt=dt, g=True)))
    def _sdpa_sw() -> dict[str, Any]:
        q, k, v = rn(4, 6, 256, 64, g=True), rn(4, 6, 256, 64, g=True), rn(4, 6, 256, 64, g=True)
        r, c = mod.arange(256, device="cuda").unsqueeze(1), mod.arange(256, device="cuda").unsqueeze(0)
        sw = (c <= r) & ((r - c) <= 128)
        return _fb(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=sw), [q, k, v])
    _run("5b_sdpa_sliding_window_d6_f32", _sdpa_sw)
    if is_fire: _run("5d_sdpa_native_sw128_d6_f32", lambda: (lambda q, k, v: _fb(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, window_size=128), [q, k, v]))(rn(4, 6, 256, 64, g=True), rn(4, 6, 256, 64, g=True), rn(4, 6, 256, 64, g=True)))
    _run("6_mlp_relu_sq_d6_f32", lambda: (lambda x: _fb(lambda: F.relu(x).square(), [x]))(rn(4, 256, 1536, g=True)))
    def _softcap_ce(tokens: int, vocab: int) -> dict[str, Any]:
        logits = rn(tokens, vocab, g=True)
        targets = mod.randint(0, vocab, (tokens,), device="cuda", dtype=i64)
        return _fb(lambda: F.cross_entropy(15.0 * mod.tanh(logits / 15.0), targets, ignore_index=-1), [logits])

    _run("7a_softcap_ce_d6_f32", lambda: _softcap_ce(1024, 4096))
    if is_fire: _run("7b_fused_linear_ce_d6_f32", lambda: (lambda x, w, t: _fb(lambda: mod.fused_linear_cross_entropy(x, w, t, bias=None), [x, w]))(rn(1024, 384, g=True), rn(4096, 384, g=True), mod.randint(0, 4096, (1024,), device="cuda", dtype=i64)))
    _run("7c_softcap_ce_d12_f32", lambda: _softcap_ce(2048, 32768))
    def _muon_p() -> dict[str, Any]:
        x0 = rn(6, 384, 1536)
        def _fn() -> Any:
            with mod.no_grad():
                x = x0 / (x0.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
                for a, b, c in POLAR_COEFFS: A = x @ x.mT; x = a * x + (b * A + c * (A @ A)) @ x
                return x
        return _bench(_fn)
    _run("8a_muon_polar_noncontig_6x384x1536_f32", _muon_p)
    def _adamw(rows: int, cols: int) -> dict[str, Any]:
        p, g = rn(rows, cols), rn(rows, cols)
        m, v = (mod.zeros(rows, cols, device="cuda", dtype=f32) for _ in range(2))
        st_t, lr_t, b1_t, b2_t, eps_t, wd_t = (mod.tensor(val, dtype=f32) for val in (1.0, 1e-3, 0.8, 0.95, 1e-10, 0.01))
        def _fn() -> None:
            with mod.no_grad():
                p.mul_(1 - lr_t * wd_t); m.lerp_(g, 1 - b1_t); v.lerp_(g.square(), 1 - b2_t)
                p.add_(m / ((v / (1 - b2_t ** st_t)).sqrt() + eps_t), alpha=-(lr_t / (1 - b1_t ** st_t)))
        return _bench(_fn)
    _run("8c_adamw_4096x384_f32", lambda: _adamw(4096, 384))
    _run("8d_adamw_32768x768_f32", lambda: _adamw(32768, 768))

    def _stack_muon() -> dict[str, Any]:
        matrices = [rn(768, 3072) for _ in range(12)]
        return _bench(lambda: mod.stack(matrices))

    _run("8e_muon_stack_12x768x3072_f32", _stack_muon)

    def _d12_attention(left_window: int) -> dict[str, Any]:
        from nanochat.flash_attention import flash_attn

        # NanoChat projects into BTHD. The wrapper converts to BHTD for SDPA.
        shape = (4, 512, 6, 128)
        q, k, v = (rn(*shape, dt=f16, g=True) for _ in range(3))
        grad = rn(*shape, dt=f16)
        return _fb(
            lambda: flash_attn.flash_attn_func(q, k, v, causal=True, window_size=(left_window, 0)),
            [q, k, v], grad=grad,
        )

    def _d12_fp16_softcap_ce() -> dict[str, Any]:
        logits = rn(4, 512, 32768, dt=f16, g=True)
        targets = mod.randint(0, 32768, (2048,), device="cuda", dtype=i64)

        def loss() -> Any:
            capped = 15.0 * mod.tanh(logits.float() / 15.0)
            return F.cross_entropy(capped.view(-1, 32768), targets, ignore_index=-1)

        result = _fb(loss, [logits])
        if is_fire:
            from fire.testing import assert_close

            # Use a strided view to exercise the general CUDA broadcast path.
            x = rn(2, 3, 16)
            strided = x.transpose(1, 2)
            assert_close(x / 15.0, (strided / 15.0).transpose(1, 2), rtol=0.0, atol=0.0)
            assert_close(15.0 * x, (15.0 * strided).transpose(1, 2), rtol=0.0, atol=0.0)
            result["exact_reference_passed"] = True
        return result

    def _d12_muon_norm(dim: int | tuple[int, int]) -> dict[str, Any]:
        x = rn(12, 768, 3072) if dim == -2 else rn(12, 3072, 768)
        result = _bench(lambda: x.norm(dim=dim, keepdim=True))
        if is_fire:
            from fire.testing import assert_close

            reference = x.square().sum(dim=dim, keepdim=True).sqrt()
            assert_close(x.norm(dim=dim, keepdim=True), reference, rtol=0.0, atol=0.0)
            result["exact_reference_passed"] = True
        return result

    def _d12_muon(rows: int, cols: int) -> dict[str, Any]:
        from nanochat.optim import muon_step_fused

        # NanoChat keeps Muon in FP32 on the T4, including during FP16 training.
        shape = (12, rows, cols)
        red_dim = -1 if rows >= cols else -2
        second_shape = (12, rows, 1) if red_dim == -1 else (12, 1, cols)
        source = rn(*shape)
        params = rn(*shape)
        grads = mod.empty_like(source)
        momentum = mod.zeros(*shape, device="cuda", dtype=f32)
        second_momentum = mod.zeros(*second_shape, device="cuda", dtype=f32)
        values = (0.95, 0.02 * max(1.0, rows / cols) ** 0.5, 0.0, 0.9)
        scalars = [mod.tensor(value, dtype=f32, device="cpu") for value in values]
        with mod.no_grad():
            return _bench(
                lambda: muon_step_fused(grads, params, momentum, second_momentum, *scalars, 5, red_dim),
                prepare=lambda: grads.copy_(source),
            )

    _run("d12_fp16_sdpa_short", lambda: _d12_attention(128))
    _run("d12_fp16_sdpa_full", lambda: _d12_attention(512))
    _run("d12_fp16_softcap_ce", _d12_fp16_softcap_ce)
    _run("d12_f32_muon_row_norm", lambda: _d12_muon_norm(-1))
    _run("d12_f32_muon_column_norm", lambda: _d12_muon_norm(-2))
    _run("d12_f32_muon_frobenius", lambda: _d12_muon_norm((-2, -1)))
    _run("d12_f32_muon_wide", lambda: _d12_muon(768, 3072))
    _run("d12_f32_muon_tall", lambda: _d12_muon(3072, 768))
    return out


def worker_fallback_diag() -> dict[str, Any]:
    mod, sync = _load_mod("fire", "float32")
    F, f32 = mod.nn.functional, mod.float32
    r, c = mod.arange(256, device="cuda").unsqueeze(1), mod.arange(256, device="cuda").unsqueeze(0)
    m_bool, z256 = (c <= r) & ((r - c) <= 128), mod.zeros(256, 256, device="cuda", dtype=f32)
    u, p = mod.randn(6, 384, 1536, device="cuda", dtype=f32), mod.randn(6, 384, 1536, device="cuda", dtype=f32)
    g_mask, x3, q = (u * p) >= 0, mod.randn(4, 256, 384, device="cuda", dtype=f32), mod.randn(4, 6, 256, 64, device="cuda", dtype=f32)
    probes = {
        "sw_mask_build_compare": lambda: (c <= r) & ((r - c) <= 128), "masked_fill_256x256": lambda: z256.masked_fill(m_bool.logical_not(), float("-inf")),
        "muon_cautious_ge0_mask": lambda: (u * p) >= 0, "muon_bool_to_f32_mul": lambda: p * g_mask,
        "smear_cat_dim1": lambda: mod.cat([x3[:, :1], x3[:, 1:] + x3[:, :-1]], dim=1), "sdpa_explicit_sw_mask": lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=m_bool),
    }
    res: dict[str, Any] = {}
    for name, fn in probes.items():
        try:
            with mod.no_grad():
                fn(); sync(); mod.reset_execution_stats(); t0 = time.perf_counter(); fn(); sync()
                res[name] = {"ms": round((time.perf_counter() - t0) * 1000.0, 3), **_exec_stats(mod)}
        except Exception as exc: res[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return res


def print_summary(results: dict[str, Any]) -> None:
    print("\n" + "=" * 86 + "\n  FIRE CUDA ZERO-FALLBACK OPTIMIZATION — TESLA T4 BEFORE vs. AFTER vs. PYTORCH\n" + "=" * 86, flush=True)
    tr = results.get("training_t4", {})
    rows = [
        ("d6 F32 Train Step (ms)", BASELINE["d6_f32_step_ms"], tr.get("fire_d6_float32", {}).get("step_median_ms"), tr.get("pytorch_d6_float32_eager", {}).get("step_median_ms")),
        ("d6 F16 Train Step (ms)", BASELINE["d6_f16_step_ms"], tr.get("fire_d6_float16", {}).get("step_median_ms"), tr.get("pytorch_d6_float16_eager", {}).get("step_median_ms")),
        ("d12 F32 Fwd+Loss (ms)", BASELINE["d12_f32_fwd_ms"], tr.get("fire_d12_float32", {}).get("phases_median_ms", {}).get("forward_loss"), tr.get("pytorch_d12_float32_eager", {}).get("phases_median_ms", {}).get("forward_loss")),
        ("d12 F32 Train Step (ms)", None, tr.get("fire_d12_float32", {}).get("step_median_ms"), tr.get("pytorch_d12_float32_eager", {}).get("step_median_ms")),
        ("d12 F16 Train Step (ms)", None, tr.get("fire_d12_float16", {}).get("step_median_ms"), tr.get("pytorch_d12_float16_eager", {}).get("step_median_ms")),
    ]
    print(f"{'Metric':34s} | {'Before':>10s} | {'After':>10s} | {'Speedup':>9s} | {'PyTorch':>9s} | {'vs PT':>7s}\n" + "-" * 86, flush=True)
    for lbl, bef, aft, pt in rows:
        b_s = f"{bef:10.2f}" if isinstance(bef, (int, float)) else f"{'—':>10s}"
        a_s = f"{aft:10.2f}" if isinstance(aft, (int, float)) else f"{'ERR':>10s}"
        p_s = f"{pt:9.2f}" if isinstance(pt, (int, float)) else f"{'—':>9s}"
        sp = f"{bef / aft:8.1f}x" if (isinstance(bef, (int, float)) and isinstance(aft, (int, float)) and aft > 0) else f"{'—':>9s}"
        vp = f"{aft / pt:6.2f}x" if (isinstance(aft, (int, float)) and isinstance(pt, (int, float)) and pt > 0) else f"{'—':>7s}"
        print(f"{lbl:34s} | {b_s} | {a_s} | {sp} | {p_s} | {vp}", flush=True)
    print("Train Step uses opt.step() with one sync per step. Historical Before steps used phase syncs.", flush=True)
    print("\nTraining phases (separate synchronized samples, median ms)", flush=True)
    print(f"{'Workload':<9} | {'Phase':<16} | {'Fire':>9} | {'PyTorch':>9} | {'Fire - PT':>9} | {'Fallbacks':>9}", flush=True)
    for scale in ("d12", "d6"):
        for dtype, short in (("float16", "F16"), ("float32", "F32")):
            fire = tr.get(f"fire_{scale}_{dtype}", {})
            pt = tr.get(f"pytorch_{scale}_{dtype}_eager", {})
            counts = fire.get("phase_execution_stats", {})
            for phase in ("forward_loss", "backward", "optimizer_adamw", "optimizer_muon"):
                fr_ms = fire.get("phases_median_ms", {}).get(phase)
                pt_ms = pt.get("phases_median_ms", {}).get(phase)
                fr_text = f"{fr_ms:.2f}" if fr_ms is not None else "—"
                pt_text = f"{pt_ms:.2f}" if pt_ms is not None else "—"
                delta = f"{fr_ms - pt_ms:+.2f}" if fr_ms is not None and pt_ms is not None else "—"
                fallback = counts.get(phase, {}).get("cpu_fallback_ops", "—")
                print(f"{scale + ' ' + short:<9} | {phase.removeprefix('optimizer_'):<16} | {fr_text:>9} | {pt_text:>9} | {delta:>9} | {fallback:>9}", flush=True)
            step_stats = fire.get("timed_execution_stats", fire.get("step_execution_stats", {}))
            if step_stats:
                print(f"  Fire step ops -> cuda={step_stats['cuda_ops']}, fallback={step_stats['cpu_fallback_ops']}, cpu={step_stats['cpu_ops']}", flush=True)
    mf, mp = results.get("micro_profiler_t4", {}).get("fire", {}), results.get("micro_profiler_t4", {}).get("pytorch", {})
    print("\nMicro-Profiler Highlights (ms, Fire Before -> After vs PyTorch):", flush=True)
    for k in (
        "3a_linear_3d_d6_f32", "3b_matmul_2d_contig_d6_f32", "3c_matmul_2d_d12_f16",
        "3d_lm_head_d6_f32", "5a_sdpa_causal_d6_f32", "6_mlp_relu_sq_d6_f32",
        "7a_softcap_ce_d6_f32", "8a_muon_polar_noncontig_6x384x1536_f32", "8c_adamw_4096x384_f32",
        "7c_softcap_ce_d12_f32", "8d_adamw_32768x768_f32", "8e_muon_stack_12x768x3072_f32",
    ):
        fe, pe = mf.get(k, {}), mp.get(k, {})
        av, pv = fe.get("fwd_bwd_ms") or fe.get("fwd_ms") or fe.get("median_ms"), pe.get("fwd_bwd_ms") or pe.get("fwd_ms") or pe.get("median_ms")
        fb = (fe.get("fwd_bwd_stats") or fe.get("fwd_stats") or fe.get("exec_stats") or {}).get("cpu_fallback_ops", "?")
        before = f"{BASELINE[k]:8.2f}" if k in BASELINE else f"{'—':>8s}"
        print(f"  {k:38s}: {before} -> {av if isinstance(av, (int, float)) else -1:8.3f} ms (fb={fb}) | PT={pv if isinstance(pv, (int, float)) else -1:7.3f} ms", flush=True)

    probes = {
        "d12_fp16_sdpa_short": ("FP16 sliding-window SDPA backward", "bwd_ms"),
        "d12_fp16_sdpa_full": ("FP16 full-context SDPA backward", "bwd_ms"),
        "d12_fp16_softcap_ce": ("FP16 cast + softcap CE backward", "bwd_ms"),
        "d12_f32_muon_row_norm": ("FP32 Muon row norm", "median_ms"),
        "d12_f32_muon_column_norm": ("FP32 Muon column norm", "median_ms"),
        "d12_f32_muon_frobenius": ("FP32 Muon Frobenius norm", "median_ms"),
        "d12_f32_muon_wide": ("FP32 Muon update [12, 768, 3072]", "median_ms"),
        "d12_f32_muon_tall": ("FP32 Muon update [12, 3072, 768]", "median_ms"),
    }
    if any(key in mf or key in mp for key in probes):
        print("\nd12 FP16 training micro-probes (median ms)", flush=True)
        for key, (label, metric) in probes.items():
            fire_probe, pt_probe = mf.get(key, {}), mp.get(key, {})
            fire_ms, pt_ms = fire_probe.get(metric), pt_probe.get(metric)
            fire_text = f"{fire_ms:.3f}" if fire_ms is not None else fire_probe.get("error", "—")
            pt_text = f"{pt_ms:.3f}" if pt_ms is not None else pt_probe.get("error", "—")
            parity = " | exact reference PASS" if fire_probe.get("exact_reference_passed") else ""
            print(f"  {label:35s} | Fire {fire_text} | PyTorch {pt_text}{parity}", flush=True)


def compare_adamw_trial_timing(eager: dict[str, Any], fused: dict[str, Any]) -> dict[str, Any]:
    if "error" in eager or "error" in fused:
        return {"passed": False, "eager_error": eager.get("error"), "fused_error": fused.get("error")}

    same_workload = eager.get("seed") is not None and all(
        eager.get(key) == fused.get(key)
        for key in ("seed", "scale", "dtype", "warmup_steps", "timed_steps")
    )
    expected, actual = eager["validation_loss"], fused["validation_loss"]
    finite_losses = math.isfinite(expected) and math.isfinite(actual)
    loss_delta = abs(actual - expected) if finite_losses else None
    loss_passed = finite_losses and abs(actual - expected) <= ADAMW_TRIAL_LOSS_ATOL + ADAMW_TRIAL_RTOL * abs(expected)
    counts = fused["fused_adamw_timed"]
    expected_d12 = ADAMW_D12_MATRICES_PER_STEP * fused["timed_steps"] if fused["scale"] == "d12" else None
    covered = counts["applied"] > 0 and (expected_d12 is None or counts["d12_matrix_updates"] == expected_d12)
    fallback_ops = fused["fused_adamw_fallback_ops"]
    adamw_ms = [entry["phases_median_ms"]["optimizer_adamw"] for entry in (eager, fused)]
    step_ms = [entry["step_median_ms"] for entry in (eager, fused)]
    eager_phases, fused_phases = (entry["phases_median_ms"] for entry in (eager, fused))
    phases = {
        phase: {
            "eager": eager_phases[phase],
            "fused": fused_phases[phase],
            "delta": round(fused_phases[phase] - eager_phases[phase], 3),
        }
        for phase in ("forward_loss", "backward", "optimizer_adamw", "optimizer_muon")
        if phase in eager_phases and phase in fused_phases
    }
    return {
        "passed": same_workload and loss_passed and covered and fallback_ops == 0,
        "same_workload": same_workload,
        "coverage_passed": covered,
        "expected_d12_matrix_updates": expected_d12,
        "adamw_ms": {"eager": adamw_ms[0], "fused": adamw_ms[1]},
        "step_ms": {"eager": step_ms[0], "fused": step_ms[1]},
        "step_samples_ms": {"eager": eager.get("step_samples_ms", []), "fused": fused.get("step_samples_ms", [])},
        "phases_median_ms": phases,
        "loss_abs_diff": loss_delta,
        "validation_loss_passed": loss_passed,
        "updates": counts,
        "cpu_fallback_ops": fallback_ops,
    }


def train_benchmark_command(bench_py: str, framework: str, scale: str, dtype: str, warmup: int, steps: int) -> list[str]:
    return [
        sys.executable, "-u", bench_py, "--framework", framework, "--scale", scale, "--dtype", dtype,
        "--warmup", str(warmup), "--steps", str(steps),
        "--nanochat-dir", str(NANOCHAT_DIR), "--fire-python-dir", str(FIRE_DIR / "python"),
    ]


def run_d6_fp16_adamw_repeat(bench_py: str, env: dict[str, str]) -> dict[str, Any]:
    warmup, steps = 4, 7
    cmd = train_benchmark_command(bench_py, "fire", "d6", "float16", warmup, steps)
    cmd.extend(("--seed", str(ADAMW_TRIAL_SEED)))
    pairs = []
    for i, order in enumerate((("eager", "fused"), ("fused", "eager")), start=1):
        runs = {}
        for mode in order:
            worker_cmd = cmd + ["--fused-adamw"] if mode == "fused" else cmd
            runs[mode] = run_child(worker_cmd, env, f"d6 FP16 AdamW repeat {i} {mode}", marker=False, timeout_s=240)
        pairs.append({"order": order, "comparison": compare_adamw_trial_timing(runs["eager"], runs["fused"])})
    return {"warmup_steps": warmup, "timed_steps": steps, "pairs": pairs}


def print_adamw_trial(trial: dict[str, Any]) -> None:
    verdict = "PASS" if trial["passed"] else "FAIL"
    print(f"\nFused AdamW trial gates: {verdict}", flush=True)
    for case, parity in trial["parity"].items():
        state = parity.get("fused_adamw_parity", {})
        verdict = "PASS" if state.get("passed") else "FAIL"
        workload = case.replace("_", " ", 1) if case.startswith("d12_") else f"d6 {case}"
        print(f"  {workload} losses, parameters and moments: {verdict} {json.dumps(state or parity)}", flush=True)
    for key, comparison in trial["comparisons"].items():
        verdict = "PASS" if comparison["passed"] else "FAIL"
        print(f"  {key}: {verdict} {json.dumps(comparison)}", flush=True)
    if repeat := trial.get("d6_fp16_repeat"):
        print(
            f"\nd6 FP16 balanced repeat with {repeat['warmup_steps']} warmup and {repeat['timed_steps']} timed steps per worker",
            flush=True,
        )
        print("Phase medians use separate synchronized runs. Step samples use the end-to-end path.", flush=True)
        for pair in repeat["pairs"]:
            print(f"  {' then '.join(pair['order'])} {json.dumps(pair['comparison'])}", flush=True)


def orchestrate(patch_after: bool = False, fused_adamw: bool = False) -> None:
    import torch
    if not torch.cuda.is_available(): sys.exit("ERROR: CUDA GPU not available! Enable T4 GPU in Colab Runtime -> Change runtime type.")
    props, ld_path = torch.cuda.get_device_properties(0), build_ld_path()
    drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    mem_gib = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 2) if hasattr(os, "sysconf") else 0.0
    env_info: dict[str, Any] = {
        "platform": f"Google Colab ({platform.platform()})", "gpu_name": props.name, "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count, "total_vram_mib": round(props.total_memory / 1048576, 1), "driver_version": drv,
        "cuda_version": torch.version.cuda, "cpu_cores": os.cpu_count(), "host_ram_gib": mem_gib,
        "python_version": platform.python_version(), "pytorch_version": torch.__version__,
    }
    print(f"[ENV] {props.name} (sm_{props.major}{props.minor}, {env_info['total_vram_mib']} MiB) | CUDA {torch.version.cuda} | PyTorch {torch.__version__}", flush=True)
    so_dst = FIRE_DIR / "python" / "fire" / "libfire_ffi.so"
    if patch_after and so_dst.exists() and OUT_JSON.exists():
        self_py = str(FIRE_DIR / "scripts" / "run_colab_t4_suite.py")
        urllib.request.urlretrieve("https://raw.githubusercontent.com/Mesosfer-AI/fire/main/scripts/run_colab_t4_suite.py", self_py)
        cenv = {**os.environ, "LD_LIBRARY_PATH": ld_path, "PYTHONPATH": f"{FIRE_DIR / 'python'}:{FIRE_DIR / 'scripts'}:{NANOCHAT_DIR}", "PYTHONUNBUFFERED": "1"}
        wk = lambda name, label, extra=(), tmo=240: run_child([sys.executable, "-u", self_py, "--worker", name, *extra], cenv, label, timeout_s=tmo)
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        parity: dict[str, Any] = {}
        for dt in ("float32", "float16"):
            npz = f"/tmp/shared_init_d6_{dt}.npz"
            pt_p = wk("parity_pt", f"Suite A Parity PyTorch d6 {dt}", ("--dtype", dt, "--init-npz", npz), 180)
            fr_p = wk("parity_fire", f"Suite A Parity Fire d6 {dt}", ("--dtype", dt, "--init-npz", npz), 240)
            e: dict[str, Any] = {"pytorch": pt_p, "fire": fr_p}
            if "losses" in pt_p and "losses" in fr_p:
                e.update({"step0_loss_abs_diff": abs(pt_p["losses"][0] - fr_p["losses"][0]), "step3_loss_abs_diff": abs(pt_p["losses"][-1] - fr_p["losses"][-1]), "pre_logits_max_abs_diff": max(abs(a - b) for a, b in zip(pt_p["pre_logits"], fr_p["pre_logits"])), "pre_logits_cos_sim": _cos_sim(pt_p["pre_logits"], fr_p["pre_logits"]), "dec_logits_max_abs_diff": max(abs(a - b) for a, b in zip(pt_p["dec_logits"], fr_p["dec_logits"])), "dec_logits_cos_sim": _cos_sim(pt_p["dec_logits"], fr_p["dec_logits"])})
            parity[f"d6_{dt}"] = e
        results["parity_t4"] = parity
        results["kv_infer_t4"] = {f"{fw}_d6_{dt}": wk("kv_infer", f"Suite B KVCache {fw} d6 {dt}", ("--framework", fw, "--dtype", dt), 240) for fw in ("fire", "pytorch") for dt in ("float32", "float16")}
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
        compact = json.dumps(results, separators=(",", ":")).encode("utf-8")
        b64 = base64.b64encode(zlib.compress(compact, level=9)).decode("ascii")
        print(f"\nPatched {OUT_JSON} ({len(compact)} bytes -> {len(b64)} b64 chars)\n=== BEGIN_FIRE_T4_JSON_B64 ===", flush=True)
        for ln in textwrap.wrap(b64, 100): print(ln, flush=True)
        print("=== END_FIRE_T4_JSON_B64 ===", flush=True)
        return
    cargo_bin = str(Path.home() / ".cargo" / "bin")
    if cargo_bin not in os.environ.get("PATH", ""): os.environ["PATH"] = f"{cargo_bin}:{os.environ.get('PATH', '')}"
    if shutil.which("cargo") is None:
        print("[SETUP] Installing rustup minimal toolchain...", flush=True)
        if run_cmd_stream(["bash", "-lc", "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"]) != 0: sys.exit("ERROR: rustup failed")
    fire_ref, fire_tarball = "main", FIRE_TARBALL
    try:
        request = urllib.request.Request(FIRE_API_MAIN, headers={"User-Agent": "fire-colab-bench/1.0"})
        with urllib.request.urlopen(request, timeout=8) as response:
            fire_ref = json.load(response)["sha"]
            fire_tarball = f"https://github.com/Mesosfer-AI/fire/archive/{fire_ref}.tar.gz"
    except (OSError, ValueError, KeyError):
        pass
    print(f"[SETUP] Downloading Mesosfer-AI/fire@{fire_ref[:7]} -> {FIRE_DIR} ...", flush=True)
    download_and_extract(fire_tarball, FIRE_DIR, preserve=("target", ".fire_cache"))
    env_info.update({"fire_commit": fire_ref[:7], "fire_revision": fire_ref, "rustc_version": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip(), "cargo_version": subprocess.run(["cargo", "--version"], capture_output=True, text=True).stdout.strip()})
    print("[BUILD] Running `cargo build --release -p fire-ffi` ...", flush=True)
    tb0 = time.perf_counter()
    if run_cmd_stream(["cargo", "build", "--release", "-p", "fire-ffi"], cwd=FIRE_DIR) != 0: sys.exit("ERROR: cargo build failed")
    build_s = round(time.perf_counter() - tb0, 2)
    so_src, so_dst = FIRE_DIR / "target" / "release" / "libfire_ffi.so", FIRE_DIR / "python" / "fire" / "libfire_ffi.so"
    so_dst.unlink(missing_ok=True); shutil.copy2(so_src, so_dst)
    print(f"[BUILD] libfire_ffi.so ready ({round(so_dst.stat().st_size / 1048576, 2)} MiB, {build_s}s)", flush=True)
    if not (NANOCHAT_DIR / "nanochat" / "gpt.py").exists():
        print(f"[SETUP] Downloading karpathy/nanochat@{NANOCHAT_COMMIT[:8]} -> {NANOCHAT_DIR} ...", flush=True)
        download_and_extract(NANOCHAT_TARBALL, NANOCHAT_DIR)

    cenv = {**os.environ, "LD_LIBRARY_PATH": ld_path, "PYTHONPATH": f"{FIRE_DIR / 'python'}:{FIRE_DIR / 'scripts'}:{NANOCHAT_DIR}", "PYTHONUNBUFFERED": "1"}
    self_py, bench_py = str(FIRE_DIR / "scripts" / "run_colab_t4_suite.py"), str(FIRE_DIR / "scripts" / "benchmark_nanochat_colab_t4.py")
    wk = lambda name, label, extra=(), tmo=240: run_child([sys.executable, "-u", self_py, "--worker", name, *extra], cenv, label, timeout_s=tmo)
    cuda_chk = wk("cuda_check", "Fire CUDA Check", tmo=60)
    if not cuda_chk.get("cuda_is_available"): sys.exit(f"ERROR: Fire CUDA unavailable: {cuda_chk} | LD_LIBRARY_PATH={ld_path}")

    parity: dict[str, Any] = {}
    trial_parity: dict[str, Any] = {}
    with (tempfile.TemporaryDirectory(prefix="fire-adamw-parity-") if fused_adamw else nullcontext()) as trial_dir:
        for dt in ("float32", "float16"):
            npz = f"/tmp/shared_init_d6_{dt}.npz"
            args = ("--dtype", dt, "--init-npz", npz)
            snapshot = ("--adamw-snapshot", str(Path(trial_dir) / f"{dt}.npz")) if trial_dir else ()
            pt_p = wk("parity_pt", f"Suite A Parity PyTorch d6 {dt}", args, 180)
            fr_p = wk("parity_fire", f"Suite A Parity Fire d6 {dt}", args + snapshot, 240)
            if fused_adamw:
                case = dt
                if "error" in pt_p or "error" in fr_p:
                    trial_parity[case] = {"error": "missing eager parity reference"}
                else:
                    trial_parity[case] = wk(
                        "parity_fire", f"Suite A Parity Fire fused AdamW d6 {dt}",
                        args + snapshot + ("--fused-adamw",), 240,
                    )
                    state = trial_parity[case].get("fused_adamw_parity", {})
                    if state.get("state_passed") is False:
                        repeat = wk(
                            "parity_fire", f"Suite A Parity Fire eager repeat d6 {dt}",
                            args + snapshot + ("--compare-eager-snapshot",), 240,
                        )
                        state["eager_repeat"] = repeat.get("eager_repeat_parity", repeat)
            e: dict[str, Any] = {"pytorch": pt_p, "fire": fr_p}
            if "losses" in pt_p and "losses" in fr_p:
                e.update({"step0_loss_abs_diff": abs(pt_p["losses"][0] - fr_p["losses"][0]), "step3_loss_abs_diff": abs(pt_p["losses"][-1] - fr_p["losses"][-1]), "pre_logits_max_abs_diff": max(abs(a - b) for a, b in zip(pt_p["pre_logits"], fr_p["pre_logits"])), "pre_logits_cos_sim": _cos_sim(pt_p["pre_logits"], fr_p["pre_logits"]), "dec_logits_max_abs_diff": max(abs(a - b) for a, b in zip(pt_p["dec_logits"], fr_p["dec_logits"])), "dec_logits_cos_sim": _cos_sim(pt_p["dec_logits"], fr_p["dec_logits"])})
            parity[f"d6_{dt}"] = e
        if fused_adamw:
            for dt in ("float32", "float16"):
                # Release each ~2 GiB eager snapshot before writing the next dtype.
                with tempfile.TemporaryDirectory(prefix="d12-", dir=trial_dir) as d12_dir:
                    case = f"d12_{dt}"
                    args = ("--scale", "d12", "--dtype", dt, "--adamw-snapshot", str(Path(d12_dir) / "reference.npz"))
                    eager = wk("parity_fire", f"Suite A Parity Fire eager d12 {dt}", args, 420)
                    if "error" in eager:
                        trial_parity[case] = {"error": "missing eager parity reference", "eager": eager}
                    else:
                        trial_parity[case] = wk(
                            "parity_fire", f"Suite A Parity Fire fused AdamW d12 {dt}",
                            args + ("--fused-adamw",), 420,
                        )

    training_specs = (
        ("fire_d6_float32", "fire", "d6", "float32", 1, 3, 240), ("fire_d6_float16", "fire", "d6", "float16", 1, 3, 240),
        ("fire_d12_float32", "fire", "d12", "float32", 1, 2, 420), ("fire_d12_float16", "fire", "d12", "float16", 1, 2, 420),
        ("pytorch_d6_float32_eager", "pytorch", "d6", "float32", 1, 3, 180), ("pytorch_d6_float16_eager", "pytorch", "d6", "float16", 1, 3, 180),
        ("pytorch_d12_float32_eager", "pytorch", "d12", "float32", 1, 2, 240), ("pytorch_d12_float16_eager", "pytorch", "d12", "float16", 1, 2, 240),
    )
    training, fused_training = {}, {}
    for key, fw, sc, dt, wu, st, tmo in training_specs:
        cmd = train_benchmark_command(bench_py, fw, sc, dt, wu, st)
        if fused_adamw and fw == "fire":
            cmd.extend(("--seed", str(ADAMW_TRIAL_SEED)))
        training[key] = run_child(cmd, cenv, f"Suite B Train {key}", marker=False, timeout_s=tmo)
        if fused_adamw and fw == "fire":
            fused_training[key] = run_child(
                cmd + ["--fused-adamw"], cenv, f"Suite B Train {key} fused AdamW",
                marker=False, timeout_s=tmo,
            )
    kv_infer = {f"{fw}_d6_{dt}": wk("kv_infer", f"Suite B KVCache {fw} d6 {dt}", ("--framework", fw, "--dtype", dt), 240) for fw in ("fire", "pytorch") for dt in ("float32", "float16")}
    native_opt = wk("native_opt", "Suite B Native Rust fire.optim d6 f32", tmo=240)
    d6_run = training.get("fire_d6_float32", {})
    d6_fb = d6_run.get("timed_execution_stats", d6_run.get("step_execution_stats", {})).get("cpu_fallback_ops", 0)
    fb_diag = wk("fallback_diag", f"Fallback Diagnostic (residual fb={d6_fb})", tmo=180) if (isinstance(d6_fb, int) and d6_fb > 0) else None
    micro = {"fire": wk("micro_fire", "Suite C Micro-Profiler Fire (8 families)", tmo=360), "pytorch": wk("micro_pt", "Suite C Micro-Profiler PyTorch (8 families)", tmo=240)}

    results = {
        "benchmark_date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": env_info, "build_s": build_s, "libfire_ffi_so_mib": round(so_dst.stat().st_size / 1048576, 2),
        "cuda_check": cuda_chk, "parity_t4": parity, "training_t4": training,
        "kv_infer_t4": kv_infer, "native_opt_t4": native_opt, "fallback_diag_t4": fb_diag, "micro_profiler_t4": micro,
    }
    if fused_adamw:
        comparisons = {key: compare_adamw_trial_timing(training[key], candidate) for key, candidate in fused_training.items()}
        results["fused_adamw_t4"] = {
            "passed": (
                all(trial_parity.get(case, {}).get("fused_adamw_parity", {}).get("passed", False) for case in ADAMW_PARITY_CASES)
                and all(result["passed"] for result in comparisons.values())
            ),
            "parity": trial_parity,
            "timings": fused_training,
            "comparisons": comparisons,
            "d6_fp16_repeat": run_d6_fp16_adamw_repeat(bench_py, cenv),
        }
        results["d12_kernel_parity_t4"] = {
            key: micro["fire"].get(key, {}).get("exact_reference_passed") is True
            for key in D12_KERNEL_PARITY_CASES
        }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_summary(results)
    if fused_adamw:
        print_adamw_trial(results["fused_adamw_t4"])
        failed_d12_checks = [key for key, passed in results["d12_kernel_parity_t4"].items() if not passed]
        verdict = f"FAIL ({', '.join(failed_d12_checks)})" if failed_d12_checks else "PASS"
        print(f"\nd12 exact CUDA kernel parity gates: {verdict}", flush=True)
    compact = json.dumps(results, separators=(",", ":")).encode("utf-8")
    b64 = base64.b64encode(zlib.compress(compact, level=9)).decode("ascii")
    print(f"\nSaved full JSON to {OUT_JSON} ({len(compact)} bytes -> {len(b64)} b64 chars)\n=== BEGIN_FIRE_T4_JSON_B64 ===", flush=True)
    for ln in textwrap.wrap(b64, 100): print(ln, flush=True)
    print("=== END_FIRE_T4_JSON_B64 ===", flush=True)
    if fused_adamw:
        if not results["fused_adamw_t4"]["passed"]:
            sys.exit("Fused AdamW trial did not pass its numerical or coverage gates")
        if failed_d12_checks:
            sys.exit("The d12 CUDA kernel parity trial did not pass all exact reference checks")


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command Colab T4 benchmark runner for Fire vs. PyTorch")
    ap.add_argument("--worker", choices=["cuda_check", "parity_pt", "parity_fire", "kv_infer", "native_opt", "micro_fire", "micro_pt", "fallback_diag"])
    ap.add_argument("--framework", choices=["fire", "pytorch"], default="fire")
    ap.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    ap.add_argument("--scale", choices=["d6", "d12"], default="d6", help=argparse.SUPPRESS)
    ap.add_argument("--init-npz", default="/tmp/shared_init_d6_float32.npz")
    ap.add_argument("--patch-after", action="store_true")
    ap.add_argument("--fused-adamw", action="store_true", help="run the opt-in Fire eager vs. fused AdamW trial")
    ap.add_argument("--adamw-snapshot", help=argparse.SUPPRESS)
    ap.add_argument("--compare-eager-snapshot", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.fused_adamw and a.patch_after:
        ap.error("--fused-adamw requires a regular run")
    if a.fused_adamw and a.worker is not None and (a.worker != "parity_fire" or not a.adamw_snapshot):
        ap.error("--fused-adamw parity workers need --worker parity_fire and --adamw-snapshot")
    if a.adamw_snapshot and a.worker != "parity_fire":
        ap.error("--adamw-snapshot is only used by the Fire parity worker")
    if a.scale == "d12" and (a.worker != "parity_fire" or not a.adamw_snapshot):
        ap.error("--scale d12 is only used by the Fire AdamW parity worker")
    if a.compare_eager_snapshot and (a.worker != "parity_fire" or not a.adamw_snapshot or a.fused_adamw or a.scale != "d6"):
        ap.error("--compare-eager-snapshot requires a d6 eager Fire parity worker and a reference snapshot")
    dispatch = {
        "cuda_check": worker_cuda_check, "parity_pt": lambda: worker_parity("pytorch", a.dtype, a.init_npz),
        "parity_fire": lambda: worker_parity("fire", a.dtype, a.init_npz, fused_adamw=a.fused_adamw, adamw_snapshot=a.adamw_snapshot, scale=a.scale, compare_eager_snapshot=a.compare_eager_snapshot),
        "kv_infer": lambda: worker_kv_infer(a.framework, a.dtype),
        "native_opt": worker_native_opt, "micro_fire": lambda: worker_micro("fire"),
        "micro_pt": lambda: worker_micro("pytorch"), "fallback_diag": worker_fallback_diag,
    }
    if a.worker is None: orchestrate(patch_after=a.patch_after, fused_adamw=a.fused_adamw)
    else: print(f"{JSON_START}\n{json.dumps(dispatch[a.worker]())}\n{JSON_END}", flush=True)


if __name__ == "__main__":
    main()
