"""Check a Fire Linux wheel on one visible CUDA device, without PyTorch."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np


def library(stem):
    # Check what Fire actually mapped, not the maximum CUDA version in nvidia-smi.
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = line.split(maxsplit=5)[-1]
        if Path(path).name.startswith(stem + ".so"):
            paths.add(path)
    if len(paths) != 1:
        raise RuntimeError(f"Expected one loaded {stem}, found {sorted(paths)}")
    return ctypes.CDLL(paths.pop())


def versions():
    nvrtc = library("libnvrtc")
    blas = library("libcublas")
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
    if sys.platform != "linux" or os.environ.get("FIRE_FFI_LIB"):
        raise RuntimeError("Use Linux with FIRE_FFI_LIB unset")
    os.environ.update(FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TILED_ATTN="0",
                      FIRE_CUDA_TC_ATTN_BWD="1", FIRE_CUDA_HEAD128_PACK="1",
                      FIRE_CUDA_SOFTMAX512="1")
    import fire
    from fire import _ffi
    lib = Path(_ffi.get_lib()._name).resolve()
    if lib != Path(fire.__file__).resolve().parent / "libfire_ffi.so":
        raise RuntimeError(f"Unexpected native library {lib}")
    report["library"] = str(lib)
    if not fire.cuda_is_available():
        raise RuntimeError("Fire CUDA backend unavailable")
    report["gpu"] = fire.cuda.get_device_name(0)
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
