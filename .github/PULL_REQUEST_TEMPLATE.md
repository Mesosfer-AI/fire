## Summary

<!-- Explain WHAT changed, WHY it is necessary, and link the related Issue (required for non-trivial changes). -->

- Related Issue: #

## Scope & Simplicity Check (`nanochat` Philosophy)

<!-- Confirm this PR is minimal, readable, and avoids speculative abstractions or config bloat. -->

- [ ] This change is tightly scoped to a single bug, operator, or agreed feature.
- [ ] No unnecessary abstractions, formatting churn, or unrelated file edits are included.

## AI / LLM Disclosure (Mandatory)

<!-- Disclose any substantial LLM / AI assistance per CONTRIBUTING.md. Unverified AI-generated PRs will be closed. -->

- [ ] No substantial AI/LLM assistance was used, **OR**
- [ ] Substantial AI/LLM assistance was used (describe which parts below) and I have personally read, understood, and verified every single line:
  - AI-assisted parts: <!-- e.g. None / test scaffolding / ... -->

## Architectural & Safety Invariants

- [ ] Zero new external Cargo dependencies and zero procedural macros.
- [ ] `#![forbid(unsafe_code)]` preserved outside `fire-alloc`, `fire-backend::{igpu,cuda,rocm}`, and `fire-ffi`.
- [ ] Every `unsafe` block (including tests) has a `// SAFETY:` comment; no `&mut [T]` over uninitialized FFI buffers.
- [ ] Zero `.unwrap()`, `.expect()`, `panic!()`, or `unreachable!()` in non-test Rust code.
- [ ] Every modified/added `python/fire/*.py` file is `< 450` lines and maintains 1-to-1 C-ABI FFI symbol parity.
- [ ] GPU paths preserve `cpu_fallback_ops == 0`; no frozen `.migration/*/baseline.jsonl` files were modified.

## Verification Evidence

<!-- Paste exact pass/fail summaries from your local runs. -->

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `python -m unittest discover -s python/tests -v`
- [ ] PyTorch differential parity (`traffic_diff.py` / raw-float + gradient checks) if applicable

```text
# Paste verification output or benchmark table (before vs after) here
```
