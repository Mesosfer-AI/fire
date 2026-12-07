# Contributing to Fire

Thank you for your interest in **Fire**. This repository is maintained with a strict, high-signal, minimal-complexity engineering bar inspired by [nanochat](https://github.com/karpathy/nanochat). Please read every rule below carefully before opening an Issue or Pull Request.

---

## 1. Engineering Philosophy (Zero Bloat, High Signal)

Fire is a fast-compiling, memory-efficient deep learning engine in Rust with a PyTorch-compatible Python SDK and native CPU / OpenCL iGPU / CUDA / ROCm backends.

- **Not a kitchen-sink framework:** We aggressively reject unnecessary configuration matrices, speculative abstractions, factory boilerplate, and esoteric one-off knobs. Every line of code must justify its existence, compile time, and memory footprint.
- **Minimal, readable, hackable diffs win:** Even if a PR improves performance or adds a valid feature, it will be weighed against code bloat and cognitive complexity. Keep changes tightly scoped to a single problem.
- **Discuss before large changes:** Open an Issue before investing time in large features, architectural refactors, or new backend/operator surfaces. Unsolicited massive PRs, formatting-only sweeps, or cosmetic typo-farming PRs may be closed without review.

---

## 2. Review & Merge Governance

- **Maintainer-only merge:** Direct pushes to `main` are disabled. All changes must go through a Pull Request, pass every required CI check (Linux + OpenCL `pocl` + Windows MSVC), resolve all review conversations, and receive explicit review and merge approval from `@PabloRaka` (see [`.github/CODEOWNERS`](.github/CODEOWNERS)).
- **Linear history:** `main` enforces linear history (squash or rebase merge only; no merge commits). Keep your branch rebased on top of `main`.
- **External CI approval:** Workflows on external fork PRs require manual maintainer approval before running.

---

## 3. AI / LLM Contribution Policy (Mandatory Disclosure)

Inspired directly by `nanochat`'s disclosure policy:

1. **Disclose substantial AI usage:** In the Pull Request template, you **must** declare any code, tests, kernels, or documentation with substantial LLM / AI assistance.
2. **Full human ownership:** You are 100% responsible for reading, understanding, and empirically verifying every line you submit. Do **not** submit AI-generated code that you cannot explain or defend during review.
3. **Zero AI slop:** Drive-by or unverified LLM-generated PRs, hallucinated PyTorch behavior, superficial tests, or verbose boilerplate will be closed immediately.

---

## 4. Non-Negotiable Architectural & Safety Gates

Every Pull Request touching Rust, GPU kernels, FFI, or Python must uphold all of the following invariants:

- **Zero new external Cargo dependencies & zero proc-macros:** Workspace dependencies are strictly minimal (`libloading`, `serde_json`, `smallvec`). Do not add crates to `Cargo.toml` without explicit prior maintainer approval.
- **Strict `unsafe` containment:**
  - `#![forbid(unsafe_code)]` is mandatory in every crate except `fire-alloc`, `fire-backend::{igpu,cuda,rocm}`, and `fire-ffi`.
  - Every `unsafe` block (including inside `#[cfg(test)]`) must include an explicit `// SAFETY:` comment proving its invariants.
  - FFI entry points must catch all panics across the C ABI and must **never** create `&mut [T]` over uninitialized caller-provided buffers (use `ptr::write` / `ptr::copy_nonoverlapping` after null and overflow validation).
- **Zero panics in production code:** No `.unwrap()`, `.expect()`, `panic!()`, or `unreachable!()` in non-test code. Return structured `FireError` variants instead.
- **Python SDK modularity & FFI parity:** Every file under `python/fire/*.py` must stay strictly **`< 450` lines**, with exact 1-to-1 bidirectional symbol parity between `crates/fire-ffi` exports and `python/fire/_ffi*.py` bindings.
- **Zero silent CPU fallback:** GPU paths (`Device::Igpu`, `Device::Cuda`, `Device::Rocm`) must preserve `cpu_fallback_ops == 0`.
- **Frozen baselines are immutable:** Never modify or regenerate any frozen `.migration/*/baseline.jsonl` or `.sha256` file to make a test pass — fix the Rust implementation instead.

---

## 5. Required Pre-PR Verification

Before opening a Pull Request, run and verify all checks locally and include the summary in your PR description:

```bash
# 1. Formatting and strict Clippy lints
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# 2. Full Rust workspace tests (including OpenCL iGPU zero-fallback gates)
cargo test --workspace

# 3. Release FFI library + Python PyTorch parity suite
cargo build --release --workspace
# Linux:   cp target/release/libfire_ffi.so python/fire/libfire_ffi.so
# Windows: Copy-Item target\release\fire_ffi.dll python\fire\fire_ffi.dll -Force
PYTHONPATH=python python -m unittest discover -s python/tests -v
```

For operator, autograd, or numerical changes:
- Include direct raw-float and gradient parity tests against live PyTorch 2.x (CPU and GPU where applicable).
- Verify HTTP differential parity via `scripts/traffic_diff.py verify` and `live-compare --concurrency 4`.
- For performance or memory optimization PRs, include exact reproducible commands and before/after measurements (hardware, dtype, shape, latency/throughput, peak memory).

---

## 6. Licensing & Sign-Off

Fire is dual-licensed under the **MIT License** ([`LICENSE`](LICENSE)) or the **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in Fire is dual-licensed under **MIT OR Apache-2.0**, without any additional terms or conditions. Please sign off commits with `git commit -s` (Developer Certificate of Origin).
