# Security Policy

## Supported Versions

Security fixes are applied to the latest `main` branch of `Mesosfer-AI/fire`.

| Branch / Version | Supported |
| ---------------- | --------- |
| `main` (latest)  | Yes       |
| Older commits    | No        |

## Reporting a Vulnerability

**Do not open public GitHub Issues or Pull Requests for security vulnerabilities.**

Please report security issues privately using GitHub Private Vulnerability Reporting:

- **Private Security Advisory:** https://github.com/Mesosfer-AI/fire/security/advisories/new

### In-Scope Security Areas

We especially appreciate responsible reports covering:

- Memory safety or undefined behavior in `fire-alloc`, `fire-ffi` (C-ABI / DLPack), or dynamic GPU loaders (`fire-backend::{igpu,cuda,rocm}`).
- Out-of-bounds memory access or integer overflows in OpenCL / CUDA / ROCm kernels.
- Malformed input handling, denial-of-service panics, or buffer over-reads in Safetensors (`fire-nn`), ONNX (`fire-export`), or HTTP/TCP parsers (`fire-cli`, `fire-distributed`).

### What to Include

- A minimal standalone reproduction script (Rust or Python).
- Affected crate(s), commit hash, OS, CPU/GPU architecture, and driver versions.
- Impact assessment and suggested remediation, if known.

The maintainer (`@PabloRaka`) will acknowledge reports and coordinate a fix before public disclosure.
