# Fire

![Status: Experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental:** Fire is an experimental research deep learning framework under active development and optimization. APIs, operator coverage, and GPU backend kernels (CUDA, ROCm, OpenCL 3.0 iGPU) are evolving rapidly and may change without notice. Not recommended for production workloads yet.

**Fire** is a fast-compiling, memory-efficient deep learning framework written in Rust with a PyTorch-compatible Python SDK and native CPU, CUDA, ROCm, and OpenCL 3.0 iGPU backends.

See the [Python wheel and API guide](docs/python-release.md) for installation,
examples, GPU requirements and regression checks. The [recovery guide](docs/recovery.md)
describes which training state is tested.

## Architecture

Fire is organized as a modular Cargo workspace with strict separation between metadata, memory management, compute backends, autograd, graph compilation, and language bindings:

- **`fire-types`**: Stack-inline `Shape` / `Strides` algebra (`SmallVec`), compact `DType` (`F32`, `F16`, `BF16`, `I32`, `I8`, `U8`, `Bool`), `Device`, and structured `FireError` codes.
- **`fire-alloc`**: 64-byte aligned CPU slab pool (`CpuSlabPool`) and active/peak/reserved `MemoryTracker`.
- **`fire-backend`**: Native CPU and dynamic OpenCL 3.0 (`libloading`, zero compile-time SDK lock-in) kernels for elementwise, broadcast, reduction, tiled GEMM, RMSNorm, LayerNorm, chunked CrossEntropy, block-tiled SDPA, INT8 quantized linear, and runtime-fused OpenCL C kernels with persistent binary/source caching and explicit `BackendExecutionStats` provenance.
- **`fire-tensor`**: PyTorch-semantic `Tensor` with zero-copy `view` / `transpose` / `narrow` / `expand` (`stride=0`), `storage_offset`, shared storage aliasing, in-place mutation version counters, reverse-mode autograd, `no_grad`, and activation checkpointing.
- **`fire-compile`**: Static SSA graph builder (`GraphBuilder`), pointwise fusion pass, static liveness buffer-slot planner, and `CompiledGraph` runtime.
- **`fire-nn` & `fire-optim`**: `Linear`, weight-only `Int8Linear`, `RMSNorm`, `LayerNorm`, `Embedding`, `CausalSelfAttention`, zero-dependency Safetensors I/O, decoupled `AdamW`, block-wise `AdamW8bit`, `Sgd`, cosine scheduler, and gradient clipping.
- **`fire-ffi` & `python/fire`**: Panic-safe C-ABI shared library (`cdylib`) and zero-dependency `ctypes` Python package (`fire-ml`).
- **`fire-cli`**: `#![forbid(unsafe_code)]` CLI and multi-threaded HTTP/1.1 JSON parity server (`eval` and `serve`).

## Building the Workspace

```bash
# Build all Rust crates, the FFI shared library, and the CLI server
cargo build --release --workspace

# Run Rust unit and integration tests
cargo test --workspace
```

The compiled FFI shared library (`target/release/fire_ffi.dll` on Windows or `target/release/libfire_ffi.so` on Linux) is discovered automatically by the Python package.

## Python Usage

```python
import fire

# Create tensors and run differentiable ops on CPU or OpenCL iGPU
device = "igpu" if fire.igpu_is_available() else "cpu"
x = fire.randn([4, 8], seed=1, device="cpu", requires_grad=True)
layer = fire.nn.Linear(8, 6, seed=2)
norm = fire.nn.RMSNorm(6)

logits = norm(fire.silu(layer(x)))
loss = fire.cross_entropy(logits, fire.tensor([0, 2, 1, 5], dtype="i32"))
loss.backward()

opt = fire.optim.AdamW(layer.parameters() + norm.parameters(), lr=1e-2)
opt.step()
opt.zero_grad()

# Static graph fusion and memory planning
g = fire.Graph()
vx = g.input([3, 8])
vs = g.input([3, 8])
vb = g.input([3, 8])
vr = g.input([3, 8])
vnw = g.input([8])
out_id = g.rms_norm(g.add(g.silu(g.add(g.mul(vx, vs), vb)), vr), vnw, eps=1e-5)
compiled = g.compile(out_id, device=device)
print(compiled.report)
```

## PyTorch Parity Testing

Run the ported PyTorch raw-float parity suite through the Python FFI bindings (checks CPU at `1e-5` and OpenCL iGPU at `5e-5` plus `igpu_ops > 0` and `cpu_fallback_ops == 0`):

```bash
python -m unittest python/tests/test_pytorch_parity.py -v
```

Run the HTTP differential parity test against the PyTorch golden oracle:

```bash
# Terminal 1: PyTorch golden oracle
python scripts/pytorch_oracle_driver.py serve --port 18000

# Terminal 2: Fire CLI HTTP server
./target/release/fire-cli serve --addr 127.0.0.1:18080

# Terminal 3: Compare recorded baseline or live traffic
python scripts/traffic_diff.py live-compare \
  --cases .migration/foundation/real-traffic-cases.jsonl \
  --original-url http://127.0.0.1:18000 \
  --rust-url http://127.0.0.1:18080 \
  --ignore-fields timestamp,request_id,backend_meta \
  --concurrency 4
```

## Benchmarks

Benchmark methodology (cold/incremental build times, cold/warm graph and kernel compile latency, per-process peak CPU RAM, and iGPU unified memory tracking) and PyTorch-vs-Fire measurements are stored under `report/banchmark pytorch vs fire/`.

## GitHub Actions CI & Cloud Benchmark

- **`.github/workflows/ci.yml`** (manual `workflow_dispatch`): verifies `cargo fmt`, `cargo clippy -- -D warnings`, `cargo test`, Python parity tests, and 38-case `traffic_diff.py` baseline + concurrent `live-compare` on Ubuntu (including OpenCL ICD via `pocl`) and Windows MSVC.
- **`.github/workflows/benchmark.yml`** (manual `workflow_dispatch`): runs on a 16 GB RAM `ubuntu-latest` runner with `g++`/`lld`/`ninja` to measure real `torch.compile(backend="inductor")` vs `fire.compile`, Linux OS peak RSS (`VmHWM`), and optional clean + 3x incremental **PyTorch C++ source build** vs **Fire Cargo release build**, publishing the report to GitHub Step Summary and uploading `report/banchmark pytorch vs fire/` as an artifact.

## Contributing

Fire follows a strict, minimal, zero-bloat engineering philosophy inspired by [nanochat](https://github.com/karpathy/nanochat): no giant configuration objects, no unnecessary abstractions, zero new external Cargo dependencies, `#![forbid(unsafe_code)]` outside sanctioned low-level crates, and mandatory PyTorch parity verification.

- Direct pushes to `main` are blocked; all changes require a Pull Request reviewed and merged by `@PabloRaka`.
- **AI / LLM Disclosure Policy:** When opening a PR, declare any parts with substantial LLM assistance and confirm you have personally read, understood, and verified every line. Unverified AI-generated submissions will be closed.
- Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md) before submitting an Issue or Pull Request.

## License

Dual-licensed under either of:

- **MIT License** ([`LICENSE`](LICENSE))
- **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE))

at your option.

