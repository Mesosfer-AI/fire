"""Check a Fire Linux or Windows wheel on one visible CUDA device, without PyTorch."""
import argparse
from collections import defaultdict
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


def _linux_library_paths(stem):
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split(maxsplit=5)[-1]
        if Path(path).name.startswith(stem + ".so"):
            paths.add(path)
    return paths


def _win32_library_paths(stem):
    from ctypes import wintypes

    prefix_map = {"libnvrtc": "nvrtc64_", "libcublas": "cublas64_"}
    prefix = prefix_map.get(stem, stem[3:] if stem.startswith("lib") else stem).lower()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModules.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
    ]
    psapi.EnumProcessModules.restype = wintypes.BOOL
    psapi.GetModuleFileNameExW.argtypes = [
        wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD,
    ]
    psapi.GetModuleFileNameExW.restype = wintypes.DWORD

    proc = kernel32.GetCurrentProcess()
    needed = wintypes.DWORD(0)
    if not psapi.EnumProcessModules(proc, None, 0, ctypes.byref(needed)):
        raise RuntimeError(f"EnumProcessModules sizing failed (err={ctypes.get_last_error()})")
    hmod_size = ctypes.sizeof(wintypes.HMODULE)
    cap = max(needed.value // hmod_size, 1)
    while True:
        mods = (wintypes.HMODULE * cap)()
        needed = wintypes.DWORD(0)
        if not psapi.EnumProcessModules(proc, mods, cap * hmod_size, ctypes.byref(needed)):
            raise RuntimeError(f"EnumProcessModules failed (err={ctypes.get_last_error()})")
        count = needed.value // hmod_size
        if count <= cap:
            break
        cap = count + 32

    paths = set()
    buf = ctypes.create_unicode_buffer(32768)
    for idx in range(count):
        if psapi.GetModuleFileNameExW(proc, mods[idx], buf, len(buf)):
            full = buf.value
            name = Path(full).name.lower()
            if name.startswith(prefix) and name.endswith(".dll"):
                paths.add(full)
    return paths


def library(stem):
    # Check what Fire actually mapped, not the maximum CUDA version in nvidia-smi.
    paths = _win32_library_paths(stem) if sys.platform == "win32" else _linux_library_paths(stem)
    if len(paths) != 1:
        raise RuntimeError(f"Expected one loaded {stem}, found {sorted(paths)}")
    path = paths.pop()
    return ctypes.WinDLL(path) if sys.platform == "win32" else ctypes.CDLL(path)


def versions():
    nvrtc = library("libnvrtc")
    blas = library("libcublas")
    nvrtc.nvrtcVersion.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    nvrtc.nvrtcVersion.restype = ctypes.c_int
    blas.cublasGetProperty.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    blas.cublasGetProperty.restype = ctypes.c_int
    major, minor = ctypes.c_int(), ctypes.c_int()
    if nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)):
        raise RuntimeError("nvrtcVersion failed")
    parts = []
    for prop in range(3):  # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
        value = ctypes.c_int()
        if blas.cublasGetProperty(prop, ctypes.byref(value)):
            raise RuntimeError("cublasGetProperty failed")
        parts.append(value.value)
    return dict(nvrtc=f"{major.value}.{minor.value}", nvrtc_path=nvrtc._name,
                cublas=".".join(map(str, parts)), cublas_path=blas._name)


def reference(q, k, v, upstream):
    scale = np.float32(q.shape[-1] ** -0.5)
    scores = (q @ k.swapaxes(-2, -1)) * scale
    rows, cols = np.triu_indices(q.shape[-2], 1)
    scores[..., rows, cols] = -np.inf
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dp = upstream @ v.swapaxes(-2, -1)
    ds = p * (dp - (dp * p).sum(-1, keepdims=True)) * scale
    return dict(output=p @ v, dq=ds @ k, dk=ds.swapaxes(-2, -1) @ q,
                dv=p.swapaxes(-2, -1) @ upstream)


def stats(fire):
    fire.cuda.synchronize()
    counts = fire.execution_stats()
    result = {k: int(counts[k]) for k in ("cuda_ops", "cpu_ops", "cpu_fallback_ops")}
    if not result["cuda_ops"] or result["cpu_fallback_ops"]:
        raise RuntimeError(f"Expected native CUDA execution, got {result}")
    return result


def check(tensor, expected):
    if not str(tensor.device).startswith("cuda"):
        raise RuntimeError(f"Unexpected device {tensor.device}")
    actual = tensor.detach().float().cpu().numpy()
    if not np.isfinite(actual).all():
        raise FloatingPointError("Non-finite CUDA output")
    np.testing.assert_allclose(actual, expected, atol=0.005, rtol=0.01)
    return float(np.max(np.abs(expected - actual)))


def run(args, report):
    if sys.platform not in ("linux", "win32") or os.environ.get("FIRE_FFI_LIB"):
        raise RuntimeError("Use Linux or Windows with FIRE_FFI_LIB unset")
    import fire
    from fire import _ffi
    lib = Path(_ffi.get_lib()._name).resolve()
    if lib != Path(fire.__file__).resolve().parent / _ffi._default_lib_name():
        raise RuntimeError(f"Unexpected native library {lib}")
    report["platform"] = sys.platform
    report["library"] = str(lib)
    if not fire.cuda_is_available():
        raise RuntimeError("Fire CUDA backend unavailable")
    report["gpu"] = fire.cuda.get_device_name(0)
    report["compute_capability"] = list(fire.cuda.get_device_capability(0))
    report["bf16_supported"] = bool(fire.cuda.is_bf16_supported())
    if report["bf16_supported"] != (report["compute_capability"][0] >= 8):
        raise RuntimeError(
            f"is_bf16_supported={report['bf16_supported']} disagrees with capability {report['compute_capability']}"
        )
    report["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True).splitlines()[0]
    if args.expect_gpu and not re.search(r"\b" + re.escape(args.expect_gpu) + r"\b",
                                         report["gpu"], re.I):
        raise RuntimeError(f"Expected GPU {args.expect_gpu}, got {report['gpu']}")

    rng = np.random.default_rng(42)

    def sample(shape):
        return rng.standard_normal(shape).astype(np.float16).astype(np.float32)

    def upload(data):
        return fire.from_numpy(data).to(device="cuda", dtype=fire.float16)

    a, b = sample((128, 128)), sample((128, 128))
    left, right = upload(a), upload(b)
    fire.reset_execution_stats()
    product = left @ right
    report["matmul"] = stats(fire)
    report["matmul_error"] = check(product, a @ b)

    # An FP16 output followed by a cast would have already overflowed.
    x = upload(np.full((16, 128), 64, np.float32)).requires_grad_(True)
    w = upload(np.full((16, 128), 12, np.float32)).requires_grad_(True)
    stream = fire.tensor(np.ones((16, 16), np.float32), device="cuda", requires_grad=True)
    fire.reset_execution_stats()
    projection = x.matmul_fp32_out(w.T)
    residual = stream.mlp_residual4(projection)
    residual.backward(fire.tensor(np.full((16, 16), 1/64, np.float32), device="cuda"))
    report["mlp_projection"] = stats(fire)
    for tensor, value, dtype in ((projection, 98304, fire.float32),
                                 (residual, 393217, fire.float32),
                                 (stream.grad, 1/64, fire.float32),
                                 (x.grad, 12, fire.float16), (w.grad, 64, fire.float16)):
        if tensor.dtype != dtype:
            raise AssertionError(f"Expected {dtype}, got {tensor.dtype}")
        np.testing.assert_array_equal(tensor.detach().cpu().numpy(), value)

    shape = (4, 6, 512, 128)
    report["shape"] = shape
    data = [sample(shape) for _ in range(4)]
    # Reproduce BTHD storage with BHTD strides as used by NanoChat.
    q, k, v, grad = [upload(np.ascontiguousarray(x.transpose(0, 2, 1, 3)))
                     .transpose(1, 2).detach() for x in data]
    for x in (q, k, v):
        x.requires_grad_(True)
    fire.reset_execution_stats()
    y = fire.scaled_dot_product_attention(q, k, v, is_causal=True)
    report["forward"] = stats(fire)
    fire.reset_execution_stats()
    y.backward(grad)
    report["backward"] = stats(fire)
    report.update(versions())
    if args.expect_cuda:
        for key in ("nvrtc", "cublas"):
            if int(report[key].split(".")[0]) != args.expect_cuda:
                raise RuntimeError(f"Expected CUDA {args.expect_cuda}, got {key} {report[key]}")
    expected = reference(*data)
    outputs = dict(output=y, dq=q.grad, dk=k.grad, dv=v.grad)
    report["max_abs_error"] = {k: check(x, expected[k]) for k, x in outputs.items()}

    w0 = fire.from_numpy(sample((64, 64))).to(device="cuda").requires_grad_(True)
    w1 = fire.from_numpy(sample((64,))).to(device="cuda").requires_grad_(True)
    x_in = fire.from_numpy(sample((16, 64))).to(device="cuda")
    opt = fire.optim.AdamW([w0, w1], lr=1e-3, weight_decay=0.01)
    scaler = fire.amp.GradScaler("cuda", init_scale=256.0, growth_interval=10)
    fire.reset_execution_stats()
    y_out = x_in @ w0 + w1
    loss = (y_out * y_out).mean()
    scaler.scale(loss).backward()
    if not scaler.step(opt):
        raise RuntimeError("GradScaler skipped finite CUDA AdamW step")
    scaler.update()
    report["scaler_adamw"] = stats(fire)
    opt_sd = opt.state_dict()
    sc_sd = scaler.state_dict()
    if len(opt_sd["state"]) != 2 or sc_sd["scale"] != 256.0 or sc_sd["_growth_tracker"] != 1:
        raise RuntimeError(f"Unexpected GradScaler/AdamW state_dict: {sc_sd}")
    opt2 = fire.optim.AdamW([w0, w1], lr=1e-3, weight_decay=0.01)
    opt2.load_state_dict(opt_sd)
    if opt2.state_dict()["state"][0]["step"] != 1:
        raise RuntimeError("AdamW state_dict round-trip mismatch")
    scaler2 = fire.amp.GradScaler("cuda", init_scale=128.0, growth_interval=5)
    scaler2.load_state_dict(sc_sd)
    if scaler2.state_dict() != sc_sd:
        raise RuntimeError("GradScaler state_dict round-trip mismatch")

    m0 = fire.from_numpy(sample((64, 64))).to(device="cuda").requires_grad_(True)
    m1 = fire.from_numpy(sample((64, 64))).to(device="cuda").requires_grad_(True)
    m2 = fire.from_numpy(sample((64, 192))).to(device="cuda").requires_grad_(True)
    m3 = fire.from_numpy(sample((192, 64))).to(device="cuda").requires_grad_(True)
    m_snap = m0.detach().cpu().numpy().copy()
    m2_snap = m2.detach().cpu().numpy().copy()

    class _StubMuon:
        def __init__(self, groups):
            self.state = defaultdict(dict)
            self.param_groups = [{
                "kind": "muon", "params": list(params), "lr": 0.02,
                "momentum": 0.95, "beta2": 0.95, "weight_decay": 0.01, "ns_steps": 5,
            } for params in groups]

        def _reduce_muon(self, group, world_size):
            raise RuntimeError("Unexpected Python Muon fallback in _reduce_muon")

        def _compute_muon(self, group, info, gather_list, rank):
            raise RuntimeError("Unexpected Python Muon fallback in _compute_muon")

        def step(self):
            with fire.no_grad():
                for group in self.param_groups:
                    info = self._reduce_muon(group, 1)
                    self._compute_muon(group, info, None, 0)

    m_opt = _StubMuon([[m0, m1], [m2], [m3]])
    m_scaler = fire.amp.GradScaler("cuda", init_scale=256.0, growth_interval=10)
    muon_stats = fire.optim.install_multi_muon(m_opt, grad_scale_getter=lambda: m_scaler.grad_scale)
    if not (muon_stats["enabled"] and muon_stats["tc_level"] == 2):
        raise RuntimeError(f"Expected enabled TC=2 Muon CUDA hook, got {muon_stats}")
    m_scaler.enable_deferred(muon_stats["param_ids"])
    fire.reset_execution_stats()
    m_out = (((x_in @ m0) @ m1) @ m2) @ m3
    m_loss = (m_out * m_out).mean()
    m_scaler.scale(m_loss).backward()
    if not m_scaler.step(m_opt):
        raise RuntimeError("GradScaler skipped finite CUDA Muon step")
    m_scaler.update()
    report["scaler_muon_tc"] = stats(fire)
    if muon_stats["calls"] != 3 or muon_stats["gram_calls"] != 2:
        raise RuntimeError(f"Expected 3 native Muon calls (2 chunked gram), got {muon_stats}")
    for weight, before in ((m0, m_snap), (m2, m2_snap)):
        after = weight.detach().cpu().numpy()
        if not np.isfinite(after).all():
            raise FloatingPointError("Non-finite CUDA Muon updated weights")
        if np.array_equal(after, before):
            raise RuntimeError("CUDA Muon step did not update weights")
    m_state = m_opt.state[m0]
    if "momentum_buffer" not in m_state or "second_momentum_buffer" not in m_state:
        raise RuntimeError(f"Missing persistent Muon state buffers: {sorted(m_state.keys())}")

    F = fire.nn.functional
    fx = upload(sample((2, 8, 128))).requires_grad_(True)
    fw = fire.from_numpy(sample((128, 128))).to(device="cuda").requires_grad_(True)
    fs = fire.from_numpy(sample((16, 128))).to(device="cuda").requires_grad_(True)
    fb = upload(sample((16, 128))).requires_grad_(True)
    fs2 = fire.from_numpy(sample((16, 128))).to(device="cuda").requires_grad_(True)
    fa = fire.tensor(0.8, dtype=fire.float32, device="cuda", requires_grad=True)
    fc = fire.tensor(0.2, dtype=fire.float32, device="cuda", requires_grad=True)
    fs96 = fire.from_numpy(sample((16, 96))).to(device="cuda").requires_grad_(True)
    fb96 = upload(sample((16, 96))).requires_grad_(True)
    fs96_2 = fire.from_numpy(sample((16, 96))).to(device="cuda").requires_grad_(True)
    fa96 = fire.tensor(0.6, dtype=fire.float32, device="cuda", requires_grad=True)
    fc96 = fire.tensor(0.4, dtype=fire.float32, device="cuda", requires_grad=True)
    fire.reset_execution_stats()
    fy_lin = F.linear_fp32_grad(fx, fw, fp32_out=True)
    fy_act = F.scaled_relu2(fx)
    fres1, fnorm1 = F.residual_rms_norm(fs, fb, eps=1e-5)
    fres2, fnorm2 = F.mix_rms_norm(fres1, fs2, fa, fc, eps=1e-5)
    fy_mlp = F.mlp_residual4(fres2, fnorm2)
    fres96_1, fnorm96_1 = F.residual_rms_norm(fs96, fb96, eps=1e-5)
    fres96_2, fnorm96_2 = F.mix_rms_norm(fres96_1, fs96_2, fa96, fc96, eps=1e-5)
    fy_cap = F.logit_softcap(fy_act, cap=15.0)
    floss = (
        fy_lin.mean() + fy_cap.mean() + fy_mlp.mean() + fnorm1.float().mean()
        + fres96_2.mean() + fnorm96_1.float().mean() + fnorm96_2.float().mean()
    )
    floss.backward()
    report["fused_transformer_ops"] = stats(fire)
    if fy_lin.dtype != fire.float32 or fy_act.dtype != fire.float16 or fy_cap.dtype != fire.float32:
        raise RuntimeError(f"Unexpected fused op dtypes: {fy_lin.dtype}, {fy_act.dtype}, {fy_cap.dtype}")
    if (
        fres1.dtype != fire.float32 or fnorm1.dtype != fire.float16 or fnorm2.dtype != fire.float16
        or fy_mlp.dtype != fire.float32 or fres96_1.dtype != fire.float32 or fnorm96_1.dtype != fire.float16
        or fnorm96_2.dtype != fire.float16
    ):
        raise RuntimeError("Unexpected fused residual/norm dtypes")
    for name, param in (
        ("fx", fx), ("fw", fw), ("fs", fs), ("fb", fb), ("fs2", fs2), ("fa", fa), ("fc", fc),
        ("fs96", fs96), ("fb96", fb96), ("fs96_2", fs96_2), ("fa96", fa96), ("fc96", fc96),
    ):
        if param.grad is None or not np.isfinite(param.grad.detach().float().cpu().numpy()).all():
            raise FloatingPointError(f"Missing or non-finite gradient for {name} in fused_transformer_ops")

    flin = fire.nn.Linear(128, 64, bias=True, seed=7, device="cuda")
    if F.install_fp32_linear_weights(flin, fp32_out_modules=(flin,)) != 1:
        raise RuntimeError("install_fp32_linear_weights did not patch CUDA nn.Linear")
    flin_x = upload(sample((2, 8, 128))).requires_grad_(True)
    fire.reset_execution_stats()
    flin_y = flin(flin_x)
    flin_y.mean().backward()
    report["install_fp32_linear"] = stats(fire)
    if flin_y.dtype != fire.float32 or flin.weight.grad is None or flin.weight.grad.dtype != fire.float32:
        raise RuntimeError("install_fp32_linear_weights produced unexpected output or weight.grad dtype")
    for name, param in (("flin_x", flin_x), ("flin.weight", flin.weight), ("flin.bias", flin.bias)):
        if param.grad is None or not np.isfinite(param.grad.detach().float().cpu().numpy()).all():
            raise FloatingPointError(f"Missing or non-finite gradient for {name} in install_fp32_linear")

    plan = fire.cuda.TrainingPlan()
    pw = fire.from_numpy(sample((64, 64))).to(device="cuda").requires_grad_(True)
    px = fire.from_numpy(sample((16, 64))).to(device="cuda")

    def _plan_step():
        py = px @ pw
        (py * py).mean().backward()
        pw.zero_grad()

    _plan_step()
    try:
        with plan.capture():
            _plan_step()
        with plan.step():
            _plan_step()
        st = plan.stats()
        if st.get("hits", 0) <= 0 or st.get("misses", -1) != 0:
            raise RuntimeError(f"Unexpected CUDA TrainingPlan stats: {st}")
        report["training_plan"] = st
    finally:
        plan.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-gpu")
    parser.add_argument("--expect-cuda", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = dict(passed=False, python=sys.version.split()[0], numpy=np.__version__)
    try:
        run(args, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        output = json.dumps(report, indent=2)
        print(output)
        if args.out:
            args.out.write_text(output + "\n", encoding="utf8")
