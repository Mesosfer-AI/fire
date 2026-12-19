#![forbid(unsafe_code)]
//! Deterministic module-layout and kernel-catalog hygiene invariants for `fire-backend`.

use std::fs;
use std::path::{Path, PathBuf};

const MAX_SRC_FILE_BYTES: u64 = 95_000;

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|err| {
        panic!("failed to read directory {}: {err}", dir.display());
    });
    for entry in entries {
        let entry = entry.unwrap_or_else(|err| {
            panic!("failed to inspect entry in {}: {err}", dir.display());
        });
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn fire_backend_src_module_hygiene() {
    let src_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    files.sort();

    assert!(
        files.len() > 100,
        "expected > 100 .rs files under {}, found {}",
        src_root.display(),
        files.len()
    );

    let mut forbidden_names = Vec::new();
    let mut oversized = Vec::new();

    for path in &files {
        let rel = path.strip_prefix(&src_root).unwrap_or(path);
        let rel_str = rel.to_string_lossy();
        let lower = rel_str.to_ascii_lowercase();
        if lower.contains("wave") || lower.ends_with("_p2.rs") {
            forbidden_names.push(rel_str.into_owned());
        }

        let len = fs::metadata(path)
            .unwrap_or_else(|err| panic!("failed to stat {}: {err}", path.display()))
            .len();
        if len >= MAX_SRC_FILE_BYTES {
            oversized.push(format!("{} ({len} bytes)", rel.display()));
        }
    }

    assert!(
        forbidden_names.is_empty(),
        "found forbidden wave/_p2 Rust source paths under src/:\n{}",
        forbidden_names.join("\n")
    );
    assert!(
        oversized.is_empty(),
        "found Rust source files >= {MAX_SRC_FILE_BYTES} bytes under src/:\n{}",
        oversized.join("\n")
    );

    assert_eq!(fire_backend::cuda::cuda_kernel_catalog_count(), 80);
    assert_eq!(fire_backend::rocm::rocm_kernel_catalog_count(), 80);
}
