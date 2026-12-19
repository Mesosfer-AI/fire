"""Run with the installed Fire wheel and PyTorch on a CUDA device."""
import os
from pathlib import Path

import numpy as np


def main():
    os.environ["FIRE_CUDA_NATIVE_FP16"] = "1"
    import fire
    from fire import _ffi
    import torch

    lib = Path(_ffi.get_lib()._name).resolve()
    if lib.parent != Path(fire.__file__).resolve().parent or os.getenv("FIRE_FFI_LIB"):
        raise RuntimeError(f"Use the wheel's bundled library, got {lib}")

    # D12 widths with dyadic operands so every partial sum fits exactly in FP32.
    rng = np.random.default_rng(73)
    x = rng.integers(0, 9, (32, 3072)).astype(np.float16)
    w = rng.integers(-4, 5, (768, 3072)).astype(np.float16) / 8
    x[0] = 64
    w[0], w[1] = 0.5, -0.5
    residual = rng.standard_normal((32, 768)).astype(np.float32)
    grad = rng.integers(-4, 5, residual.shape).astype(np.float32) / 256

    def run(mod):
        a, weight, stream = [mod.tensor(data, device="cuda", requires_grad=True)
                             for data in (x, w, residual)]
        if mod is torch:
            projected = a.float() @ weight.float().t()
            out = stream + 4 * projected
        else:
            fire.reset_execution_stats()
            projected = a.matmul_fp32_out(weight.t())
            out = stream.mlp_residual4(projected)
        out.backward(mod.tensor(grad, device="cuda"))
        tensors = (projected, out, a.grad, weight.grad, stream.grad)
        for value in tensors:
            assert str(value.device).startswith("cuda")
        return [value.detach().cpu().numpy().copy() for value in tensors]

    expected = run(torch)
    actual = run(fire)
    stats = fire.execution_stats()
    assert stats["cuda_ops"] and not stats["cpu_fallback_ops"], stats
    np.testing.assert_array_equal(actual[0][0, :2], [98304, -98304])
    for name, got, ref in zip(("projection", "residual", "dx", "dw", "dstream"),
                              actual, expected):
        assert got.dtype == ref.dtype and np.isfinite(got).all(), name
        np.testing.assert_array_equal(got, ref, err_msg=name)
    print("PASS FP32 projection and residual, gradients, no CPU fallback",
          fire.cuda.get_device_name(0), lib)


if __name__ == "__main__":
    main()
