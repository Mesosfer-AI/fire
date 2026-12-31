# Fire `v0.2.0-beta.7` Private Beta Invitation & Onboarding Guide

Welcome to the **Fire `v0.2.0-beta.7` Private Beta**. This guide covers the
supported hardware/software matrix, prebuilt wheel installation, mandatory
verification gates, known beta boundaries, and how to submit your onboarding
report.

## Scope & Supported Matrix

| Dimension | Supported in `v0.2.0-beta.7` |
|---|---|
| **Operating Systems** | Ubuntu 22.04+ x86_64 (`glibc >= 2.35` GitHub wheels; `manylinux_2_28_x86_64` `glibc >= 2.28` on PyPI), Windows 10/11 x64, plus optional macOS 11+ Apple Silicon CPU (`build_macos=true` or source build) |
| **Python** | `>= 3.10` (`py3-none` ABI; zero required Python dependencies for `fire-ai`) |
| **NVIDIA GPUs (CUDA)** | Compute capability `sm_70+` (Tesla V100, T4, RTX 20/30/40/50 series, L4, A10, A100, H100) |
| **CUDA Runtime** | CUDA 12 or CUDA 13 — either system CUDA Toolkit or pip-installed NVIDIA runtime wheels (e.g., `nvidia-cuda-nvrtc-cu12` and `nvidia-cublas-cu12`); auto-discovered with no manual `LD_LIBRARY_PATH` |
| **Other Backends** | Native CPU and OpenCL 3.0 iGPU |

Fire does not bundle NVIDIA CUDA binaries inside the wheel. At runtime it
automatically locates `libnvrtc` (+ builtins), `libcublas` (+ `libcublasLt`),
`libcusolver`, and `libcuda` (or Windows DLL equivalents) from `FIRE_CUDA_LIB_DIRS`,
`LD_LIBRARY_PATH` / `PATH`, OS loader paths, Python `site-packages/nvidia/*/lib`
(or `bin`), `CUDA_HOME` / `CUDA_PATH`, `/usr/local/cuda*`, and `/usr/lib64-nvidia`.
See [Python wheel and API guide](python-release.md) for pinning rules on
multi-CUDA hosts.

## Installation (Prebuilt Wheels)

Always install into a clean virtual environment with `FIRE_FFI_LIB` and
`PYTHONPATH` unset, and keep `fire-ai` isolated from Google's `fire` CLI
(`pip install fire`) or any other package exposing a top-level `fire` module.

Local source builds and `.github/workflows/publish.yml` / PyPI wheels
carry PEP 440 `fire-ai` `0.2.0b7` (`dist/fire_ai-0.2.0b7-*.whl`), superseding
`0.2.0b6` with native zero-fallback CUDA dispatchers for `max`/`min` reductions
(including 0-arg scalar reductions), exact 15-dtype `isin`, `cumsum`/`cumprod`,
`tril`/`triu`, `any`/`all`, `index_fill`/`index_fill_`, and integer in-place
scalar ops. All wheels install with the same clean-venv flow below.

### Ubuntu 22.04+ x86_64 (GitHub / Local Wheel)

```bash
unset FIRE_FFI_LIB PYTHONPATH
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps dist/fire_*.whl
.venv/bin/python -m pip check
```

If your Linux host has an NVIDIA driver but no system CUDA Toolkit installed,
install CUDA 12 runtime libraries into the same venv (auto-discovered by Fire):

```bash
.venv/bin/python -m pip install nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12
```

### Windows 10/11 x64 (PowerShell, GitHub / Local Wheel)

```powershell
Remove-Item Env:FIRE_FFI_LIB -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
python -m venv .venv
.venv\Scripts\python.exe -m pip install --no-index --no-deps (Get-Item dist\fire_*.whl).FullName
.venv\Scripts\python.exe -m pip check
```

If your Windows host has an NVIDIA driver without a system CUDA Toolkit, install
the pip CUDA runtime wheels into the same venv:

```powershell
.venv\Scripts\python.exe -m pip install nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12
```

### PyPI Pre-Release (Once Published)

Once `0.2.0b7` is published to PyPI, install directly into a fresh virtual
environment:

```bash
unset FIRE_FFI_LIB PYTHONPATH
python3 -m venv .venv
.venv/bin/python -m pip install --pre fire-ai
# Optional if no system CUDA Toolkit is installed:
.venv/bin/python -m pip install nvidia-cuda-nvrtc-cu12 nvidia-cublas-cu12
.venv/bin/python -m pip check
```

> **Warning — separate venv from Google's `fire` CLI:** Keep `fire-ai` in a
> dedicated virtual environment separate from Google's `fire` CLI
> (`pip install fire`). Both packages expose a top-level `import fire` module
> and will conflict if installed together.

## Mandatory First Onboarding Check

Run these commands from the repository root (or the unpacked release bundle
containing `scripts/release_*.py`):

### 1. Isolated Wheel & Serialization Smoke Test

```bash
# Ubuntu
.venv/bin/python -I scripts/release_smoke.py
```

```powershell
# Windows
.venv\Scripts\python.exe -I scripts\release_smoke.py
```

Confirms the bundled native library matches the installed wheel `RECORD`,
computes gradients, and round-trips a Safetensors checkpoint with zero third-party
dependencies.

### 2. Primary GPU Onboarding Gate (`gpu.json`)

Install NumPy (required only for the numerical reference check in `release_gpu.py`)
and run the GPU probe:

```bash
# Ubuntu
.venv/bin/python -m pip install numpy
.venv/bin/python -I scripts/release_gpu.py --out gpu.json
```

```powershell
# Windows
.venv\Scripts\python.exe -m pip install numpy
.venv\Scripts\python.exe -I scripts\release_gpu.py --out gpu.json
```

Verify the generated `gpu.json` contains:
- `"passed": true`
- `"gpu"` — your detected NVIDIA GPU model name
- `"compute_capability"` — detected SM version as `[major, minor]` (e.g., `[7, 0]`, `[7, 5]`, `[8, 0]`, `[8, 6]`, `[8, 9]`, `[9, 0]`)
- `"bf16_supported"` — live hardware BF16 capability check (`false` on `sm_70` V100 / `sm_75` T4, `true` on `sm_80+`)
- `"nvrtc"` and `"cublas"` — loaded CUDA 12 or CUDA 13 shared-library versions
- `"cpu_fallback_ops": 0` across every GPU check (`matmul`, `mlp_projection`, `forward`, `backward`)
- `"scaler_adamw"` — passing native CUDA `GradScaler` + batched `AdamW` step check
- `"scaler_muon_tc"` — passing native NVRTC + cuBLAS Tensor-Core `Muon` (`TC=2`, `fire.optim.install_multi_muon`) + deferred `GradScaler` check
- `"fused_transformer_ops"` & `"install_fp32_linear"` — passing public `fire.nn.functional` fused transformer checks (general-width `residual_rms_norm`/`mix_rms_norm`, 3D `linear_fp32_grad`, `scaled_relu2`, `mlp_residual4`, `logit_softcap`, and `install_fp32_linear_weights`)
- `"training_plan"` — passing `fire.cuda.TrainingPlan` capture/replay pool reuse check (`hits > 0`, `misses == 0`)

### 3. Optional Determinism & Checkpoint Recovery Gate

```bash
# Ubuntu
.venv/bin/python -I scripts/release_recovery.py --device cuda --steps 5000
```

```powershell
# Windows
.venv\Scripts\python.exe -I scripts\release_recovery.py --device cuda --steps 5000
```

Verifies bit-exact cross-process checkpoint save/reload over 5,000 CUDA updates
with `cpu_fallback_ops == 0`. See [recovery.md](recovery.md) for details.

## Known Beta Scope & Limits

- **Wheel portability & public packaging:** The GitHub Pre-Release Linux wheel
  is built on Ubuntu 22.04 (`glibc >= 2.35`) and does not carry a `manylinux`
  tag. The public packaging pipeline (`.github/workflows/publish.yml`) builds
  PEP 600 `manylinux_2_28_x86_64` (`glibc >= 2.28`), `win_amd64`, and `sdist`
  (`0.2.0b7`) by default for PyPI, with optional Apple Silicon
  `macosx_11_0_arm64` CPU wheels (`build_macos=true`). Older distros or
  musl Linux can also build from source (`cargo` + `python -m pip wheel --no-deps -w dist .`).
- **Single-GPU focus:** This Private Beta validates single-GPU CUDA (`sm_70+`),
  OpenCL 3.0 iGPU, and CPU execution. Multi-GPU distributed training
  (`fire-distributed`) is outside the `v0.2.0-beta.7` beta gate.
- **GPU architecture coverage:** Full NanoChat `d12` benchmarks and release
  gates are verified across:
  - **Tesla V100-PCIE-32GB (`sm_70`, CUDA 12.6):** NanoChat `d12` KV-cache
    decode, sampling, and Volta `P3` Tensor-Core prefill reach `2.23x-4.69x`
    over `PyTorch + torch.compile` (`548.5 -> 6,484.6 tok/s`, `0.14-0.30 s`
    cold warmup, `6,939.4 MiB` peak active VRAM at `B=64` [`-58.2%` vs
    pre-remediation Fire, matching PyTorch `upstream_sliced` `6,547.4 MiB`],
    `cpu_fallback_ops == 0` — see
    [V100 32GB KV-decode benchmark report](../report/benchmarks/v100_32gb_kv_decode_fire_vs_pytorch.md)).
  - **Tesla T4 (`sm_75`, CUDA 13.0):** Full NanoChat D12 training benchmarks
    and convergence soaks (see
    [T4 benchmark report](../report/banchmark%20pytorch%20vs%20fire/d12_stable_colab_t4_report.md)).
  - **NVIDIA L4 (`sm_89`, CUDA 13.0 / cuBLAS 13.1):** Full NanoChat D12
    training in FP16, BF16, and native `cuBLASLt` FP8.
  Community verification on Ampere (`sm_80`/`sm_86`), Hopper (`sm_90`),
  Blackwell (`sm_100`/`sm_120`), and Windows x64 CUDA 12/13 is explicitly
  welcome.
- **Platforms out of scope for this drop:** Prebuilt macOS MPS GPU and ROCm
  wheels are not included in `v0.2.0-beta.7` (PyPI `macosx_11_0_arm64` wheels
  target Apple Silicon CPU execution).
- **API stability:** Public Python and Rust APIs are stabilizing toward PyTorch
  parity, but minor breaking changes may still occur before `v1.0`.

## Ready-to-Send Tester Invitation Snippet

```text
You're invited to test Fire v0.2.0-beta.7 (Private Beta) — a fast-compiling,
memory-efficient Rust deep learning engine with a PyTorch-compatible Python SDK
and native CUDA 12/13, OpenCL 3.0 iGPU, and CPU backends.

Supported targets:
- Ubuntu 22.04+ x64 (glibc >= 2.35; or manylinux_2_28 glibc >= 2.28 on PyPI) or Windows 10/11 x64
- Python >= 3.10
- NVIDIA GPU with compute capability sm_70+ (Tesla V100, T4, RTX 20/30/40/50, L4, A10, A100, H100)
  on CUDA 12 or 13 (system Toolkit or pip nvidia-cuda-nvrtc-cu12 + nvidia-cublas-cu12;
  no manual LD_LIBRARY_PATH needed)

5-minute onboarding test:
1. Create a fresh venv (with FIRE_FFI_LIB and PYTHONPATH unset) and install the
   platform wheel from the beta release bundle (or `pip install --pre fire-ai` once published).
2. Run: python -I scripts/release_smoke.py
3. Install numpy and run: python -I scripts/release_gpu.py --out gpu.json
4. (Optional) Run: python -I scripts/release_recovery.py --device cuda --steps 5000

Reply with your gpu.json, OS version, GPU model, and CUDA source/version —
whether everything passed or you hit an issue. Full guide: docs/private-beta.md
```

## Bug Report / Onboarding Submission Checklist

When reporting a successful onboarding run or filing a bug, please include:

- [ ] Attached `gpu.json` from `python -I scripts/release_gpu.py --out gpu.json`
- [ ] OS and version (e.g., `Ubuntu 22.04` / `24.04` + `ldd --version`, or `Windows 11 23H2`)
- [ ] GPU model, driver version, and compute capability (`nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv`)
- [ ] Python version (`python --version`) and wheel filename installed
- [ ] CUDA library source (system CUDA 12/13 Toolkit vs pip `nvidia-*` packages) and whether `FIRE_CUDA_LIB_DIRS` or `LD_LIBRARY_PATH` was set
- [ ] Exact command executed and full stdout/stderr traceback (if failing)
- [ ] Optional: output of `python -I scripts/release_recovery.py --device cuda --steps 5000`
