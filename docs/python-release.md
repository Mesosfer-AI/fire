# Fire Python wheel and API guide

The distribution is named `fire-ml`. Import it as `fire`. Use a separate
environment from other packages with a top-level module named `fire`.
The wheel contains a host-specific Rust shared library called through
`ctypes`. Python package metadata follows `fire.__version__`. A `py3-none`
tag describes the Python ABI. The last tag still has to match the host.
Linux builds are local Linux wheels with a dependency on the host libc.
They have no manylinux portability certification.

## Build and install

From the repository root, use a host Rust toolchain with Cargo, a native
linker, and Python 3.10 or newer with pip. On Windows use the MSVC build tools.
The backend runs `cargo build --locked --release -p fire-ffi` and copies
the artifact into the build directory. Set `CARGO_BUILD_JOBS=2` on small
machines. If installing a prebuilt wheel, skip the first command.

```bash
python -m pip wheel --no-deps -w dist .
python -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps dist/fire_ml-0.2.0-py3-none-linux_x86_64.whl
.venv/bin/python -m pip check
.venv/bin/python -I scripts/release_smoke.py
```

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --no-index --no-deps dist\fire_ml-0.2.0-py3-none-win_amd64.whl
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -I scripts/release_smoke.py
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
batch = fire.randn((32, 16), seed=42).to(device=device)
y = layer(batch)  # [32, 8]
objective = (y * y).mean()
objective.backward()
optimizer.step()
optimizer.zero_grad()
fire.save({"model": layer.state_dict()}, "weights.safetensors")
state = fire.load("weights.safetensors", map_location=device)
layer.load_state_dict(state["model"])
```

| API | Contract |
|---|---|
| `fire.tensor(data, dtype=..., device=..., requires_grad=...)` | Create a tensor. Inspect shape, dtype and device before training. |
| `fire.from_numpy(a)`, `x.detach().cpu().numpy()` | Exchange arrays with NumPy. Install NumPy separately. |
| `fire.no_grad()` | Context manager for evaluation and parameter copies. |
| `fire.scaled_dot_product_attention(q, k, v, is_causal=True)` | Q, K and V in [batch, heads, tokens, width]. D12 uses [4, 6, 512, 128]. |
| `fire.cuda.synchronize()` | Wait for GPU work before stopping a host timer. |
| `fire.reset_execution_stats()`, `fire.execution_stats()` | Measure native calls and CPU fallbacks between boundaries. |
| `fire.save(obj, path)`, `fire.load(path, map_location=...)` | Fire Safetensors bundle for tensors and supported nested containers. |

The example saves model weights only. A training restart also needs
optimizer state, step and sampler state. See [recovery](recovery.md).
The native `fire.optim.AdamW` wrapper has no general state export.
The NanoChat test uses NanoChat's own optimizer and a separate compiled
Muon helper from the benchmark tree.

## Regression checks

```bash
.venv/bin/python -I scripts/release_recovery.py --steps 10000
.venv/bin/python -m pip install numpy
.venv/bin/python -I scripts/release_gpu.py --expect-gpu T4 --expect-cuda 12 --out gpu.json
.venv/bin/python -I scripts/release_recovery.py --device cuda --steps 5000
```

The GPU probe requires Linux, one visible NVIDIA GPU, a compatible driver,
NVRTC with builtins, cuBLAS and its dependencies on the loader path. These
are external to the wheel. Use separate processes for each CUDA major.
Check both loaded versions in the report. If both majors are installed,
Fire tries version 12 first. The probe checks FP16 matmul and causal
attention forward and backward against FP32 NumPy with absolute tolerance
0.005 and relative tolerance 0.01, and rejects CPU fallback.

On the tested Colab image the driver lived in `/usr/lib64-nvidia`.
The following commands ran in separate processes with the CUDA packages
provided by the host. Adapt the library paths to the Colab image. If the
image lacks ensurepip, run `python -m venv --without-pip .venv` and install
with `python -m pip --python .venv/bin/python install --no-index --no-deps dist/fire_ml-0.2.0-py3-none-linux_x86_64.whl`.

```bash
lib=/usr/local/lib/python3.13/dist-packages/nvidia
LD_LIBRARY_PATH="$lib/cublas/lib:$lib/cuda_nvrtc/lib:/usr/lib64-nvidia" \
  .venv/bin/python -I scripts/release_gpu.py --expect-gpu T4 --expect-cuda 12
LD_LIBRARY_PATH="$lib/cu13/lib:/usr/lib64-nvidia" \
  .venv/bin/python -I scripts/release_gpu.py --expect-gpu T4 --expect-cuda 13
```

[Wheel CI](../.github/workflows/wheel.yml) builds and tests on pull requests
and pushes to main or master. To test additional GPUs, dispatch the workflow
from the default branch with the GPU option enabled. The six jobs require
trusted self-hosted Linux x64 runners labelled with one GPU model
(`T4`, `L4`, `A100`) and one CUDA label (`cuda-12`, `cuda-13`), Python
with venv, and a compatible libc for the Ubuntu 22.04 artifact. Each job
uploads JSON results. Missing runner combinations stay queued.
