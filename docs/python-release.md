# Fire Python wheel and API guide

The distribution is named `fire-ml`. Import it as `fire`. Keep `fire-ml` in a
clean virtual environment isolated from Google's `fire` CLI (`pip install fire`)
or any other package exposing a top-level `fire` module, since both use
`import fire`.

The wheel contains a host-specific Rust shared library called through `ctypes`.
Python package metadata follows `fire.__version__`. A `py3-none` tag describes
the Python ABI, while the last tag matches the target host platform. Local
Linux `pip wheel` builds produce host-specific Ubuntu 22.04+ wheels
(`glibc >= 2.35`) with no `manylinux` tag, whereas the multi-platform release
workflow ([`../.github/workflows/publish.yml`](../.github/workflows/publish.yml))
builds PEP 600 `manylinux_2_28_x86_64` (`auditwheel`, `glibc >= 2.28`),
`win_amd64`, and `sdist` (`0.2.0b6`) by default (plus optional Apple Silicon
`macosx_11_0_arm64` CPU wheels via `build_macos=true`) for PyPI
(`pip install --pre fire-ml`), alongside Rust `crates.io`
packaging (`cargo add fire-ml@0.2.0-beta.6`, imported in Rust as `use fire::*;`).

See the [Private Beta onboarding guide](private-beta.md) for the tester
matrix and onboarding checklist.

## Build and install

For published pre-releases, install from PyPI into a clean venv via
`pip install --pre fire-ml`, or add the Rust crate with
`cargo add fire-ml@0.2.0-beta.6` (imported in Rust as `use fire::*;`).

To build locally from the repository root, use a host Rust toolchain with Cargo,
a native linker, and Python 3.10 or newer with pip. On Windows use the MSVC
build tools. The backend runs `cargo build --locked --release -p fire-ffi` and
copies the artifact into the build directory. Set `CARGO_BUILD_JOBS=2` on small
machines. If installing a prebuilt wheel, skip the first command.

```bash
python -m pip wheel --no-deps -w dist .
python -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps dist/fire_ml-0.2.0b6-py3-none-linux_x86_64.whl
.venv/bin/python -m pip check
.venv/bin/python -I scripts/release_smoke.py
```

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --no-index --no-deps dist\fire_ml-0.2.0b6-py3-none-win_amd64.whl
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -I scripts\release_smoke.py
```

Leave `FIRE_FFI_LIB` and `PYTHONPATH` unset. The smoke test verifies the
loaded library against the installed distribution's RECORD, computes
gradients and round-trips a checkpoint without NumPy or PyTorch.

## Python API

```python
import fire

x = fire.tensor([1., 2., 3.], requires_grad=True)
loss = (x * x).sum()
loss.backward()
assert x.grad.tolist() == [2., 4., 6.]

device = "cuda" if fire.cuda_is_available() else "cpu"
layer = fire.nn.Linear(16, 8, seed=73, device=device)
optimizer = fire.optim.AdamW(layer.parameters(), lr=0.001)
scaler = fire.amp.GradScaler(device=device, enabled=(device == "cuda"))

batch = fire.randn((32, 16), seed=42).to(device=device)
y = layer(batch)  # [32, 8]
objective = (y * y).mean()
scaler.scale(objective).backward()
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad()

fire.save(
    {
        "model": layer.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
    },
    "checkpoint.safetensors",
)
state = fire.load("checkpoint.safetensors", map_location=device)
layer.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
scaler.load_state_dict(state["scaler"])
```

| API | Contract |
|---|---|
| `fire.tensor(data, dtype=..., device=..., requires_grad=...)` | Create a tensor. Inspect shape, dtype and device before training. |
| `fire.from_numpy(a)`, `x.detach().cpu().numpy()` | Exchange arrays with NumPy. Install NumPy separately. |
| `fire.no_grad()` | Context manager for evaluation and parameter copies. |
| `fire.scaled_dot_product_attention(q, k, v, is_causal=True)` | Q, K and V in [batch, heads, tokens, width]. D12 uses [4, 6, 512, 128]. |
| `fire.nn.functional.flash_attn_with_kvcache(...)` | Native CUDA Split-K Flash-Decoding (`T_q=1`) and 3-tier prefill cascade (`sm_75+` SRAM TC -> `sm_70` Volta cuBLAS `P3` TC -> tiled `P2`). |
| `fire.nn.functional.qk_rope_rms_norm(...)` | Fused Q/K half-split RoPE + RMSNorm supporting device-resident `cache_seqlens` cursors for `CUDAGraph` replay. |
| `fire.optim.AdamW` | Decoupled AdamW with batched CUDA FP32 multi-tensor updates and full `state_dict()` / `load_state_dict()` export/import compatible with `fire.save` / `fire.load`. |
| `fire.optim.install_multi_adamw(optimizer, ...)` | Helper attaching Fire's batched multi-tensor CUDA FP32 AdamW step path to compatible parameter groups. |
| `fire.amp.GradScaler`, `fire.amp.DynamicScaler` | Native CUDA NVRTC-backed dynamic loss scaling (`scale`, `unscale_`, `step`, `update`, `enable_deferred`, `state_dict`, `load_state_dict`). |
| `fire.cuda.graph(...)` / `fire.cuda.cuda_graph(...)` | Reusable `CUDAGraph` capture-pool context manager with zero-host-sync decode replay. |
| `fire.cuda.get_device_capability(0)`, `fire.cuda.synchronize()` | Query GPU compute capability `(major, minor)` and synchronize before stopping a host timer. |
| `fire.reset_execution_stats()`, `fire.execution_stats()` | Measure native calls and CPU fallbacks between boundaries. |
| `fire.save(obj, path)`, `fire.load(path, map_location=...)` | Pickle-free Fire Safetensors bundle for tensors and supported nested containers. |

Native `fire.optim.AdamW` executes batched CUDA FP32 multi-tensor updates and
supports full `state_dict()` / `load_state_dict()` round-tripping alongside
`fire.amp.GradScaler` (`scale`, `unscale_`, `step`, `update`, `enable_deferred`,
`state_dict`, `load_state_dict`) and `fire.amp.DynamicScaler` through
`fire.save` / `fire.load`. For a complete training restart, also persist step
counters, LR schedule state, and data-sampler state; see [recovery](recovery.md).
The NanoChat D12 benchmark test uses NanoChat's own `MuonAdamW` optimizer and
a separate compiled Muon helper from the benchmark tree.

## Automatic CUDA 12/13 library discovery

Fire does not bundle proprietary NVIDIA CUDA libraries inside the wheel. At
runtime it dynamically discovers and loads `libnvrtc` (+ `libnvrtc-builtins`),
`libcublas` (+ `libcublasLt`), `libcusolver`, and `libcuda` (or their Windows
DLL equivalents: `nvrtc64_*`, `nvrtc-builtins64_*`, `cublas64_*`, `cublasLt64_*`,
`cusolver64_*`, `nvcuda.dll`) in the following precedence order:

1. `FIRE_CUDA_LIB_DIRS` (explicit override; OS path-list separator)
2. `LD_LIBRARY_PATH` (Linux) / `PATH` (Windows) and standard OS dynamic loader search paths
3. Active Python environment `site-packages/nvidia/*/lib` (Linux) or `site-packages/nvidia/*/bin` (Windows)
4. `CUDA_HOME` / `CUDA_PATH`
5. Standard system toolkit and driver locations (`/usr/local/cuda*`, `/usr/lib64-nvidia` on Linux; default NVIDIA GPU Computing Toolkit installs on Windows)

Because of auto-discovery, setting `LD_LIBRARY_PATH` is optional by default on
hosts with either a system CUDA 12/13 Toolkit or pip-installed NVIDIA runtime
wheels (such as `nvidia-cuda-nvrtc-cu12` and `nvidia-cublas-cu12`). When both
CUDA 12 and CUDA 13 libraries are installed on the same host, `FIRE_CUDA_LIB_DIRS`
or `LD_LIBRARY_PATH` is still honored first so you can explicitly pin a specific
CUDA major in separate processes.

## Regression checks

Ubuntu 22.04+ x64:

```bash
.venv/bin/python -I scripts/release_recovery.py --steps 10000
.venv/bin/python -m pip install numpy
.venv/bin/python -I scripts/release_gpu.py --out gpu.json
.venv/bin/python -I scripts/release_recovery.py --device cuda --steps 5000
```

Windows x64 (PowerShell):

```powershell
.venv\Scripts\python.exe -I scripts\release_recovery.py --steps 10000
.venv\Scripts\python.exe -m pip install numpy
.venv\Scripts\python.exe -I scripts\release_gpu.py --out gpu.json
.venv\Scripts\python.exe -I scripts\release_recovery.py --device cuda --steps 5000
```

`scripts/release_gpu.py` supports both **Ubuntu 22.04+ Linux** and **Windows x64**
with one visible NVIDIA GPU (`sm_70+`), a compatible driver, and CUDA 12 or 13
libraries (NVRTC with builtins and cuBLAS). It dynamically queries the GPU's
compute capability (`sm_70+`), checks FP16 matmul, FP32-output MLP projection,
causal attention forward and backward against FP32 NumPy (`atol=0.005`,
`rtol=0.01`), native `GradScaler` + batched `AdamW` execution, and rejects any
CPU fallback (`cpu_fallback_ops == 0`).

Pass `--expect-gpu <MODEL>` and `--expect-cuda <12|13>` when asserting a
specific target environment. On multi-CUDA Linux hosts (such as Colab images
where both CUDA 12 and CUDA 13 packages are installed and the driver lives in
`/usr/lib64-nvidia`), test each CUDA major in a separate process by explicitly
pinning `LD_LIBRARY_PATH` (or `FIRE_CUDA_LIB_DIRS`):

```bash
lib=/usr/local/lib/python3.13/dist-packages/nvidia
LD_LIBRARY_PATH="$lib/cublas/lib:$lib/cuda_nvrtc/lib:/usr/lib64-nvidia" \
  .venv/bin/python -I scripts/release_gpu.py --expect-gpu T4 --expect-cuda 12 --out gpu-cu12.json
LD_LIBRARY_PATH="$lib/cu13/lib:/usr/lib64-nvidia" \
  .venv/bin/python -I scripts/release_gpu.py --expect-gpu T4 --expect-cuda 13 --out gpu-cu13.json
```

If a Linux container lacks `ensurepip`, run `python -m venv --without-pip .venv`
and install with
`python -m pip --python .venv/bin/python install --no-index --no-deps dist/fire_ml-0.2.0b6-py3-none-linux_x86_64.whl`.

[Wheel CI](../.github/workflows/wheel.yml) builds and tests on pushes to `main`
and manual `workflow_dispatch`, while
[Release Publishing](../.github/workflows/publish.yml) builds and publishes
multi-platform PyPI wheels (`manylinux_2_28_x86_64`, `win_amd64`, and optional
`macosx_11_0_arm64` via `build_macos=true`), `sdist`, and the `fire-ml` Rust crate on `crates.io`. To
test additional GPUs, dispatch `wheel.yml` from the default branch with the
GPU option enabled. The six jobs require trusted self-hosted Linux x64 runners
labelled with one GPU model (`T4`, `L4`, `A100`) and one CUDA label (`cuda-12`,
`cuda-13`), Python with venv, and a compatible libc for the Ubuntu 22.04
artifact. Each job uploads JSON results. Missing runner combinations stay
queued.
