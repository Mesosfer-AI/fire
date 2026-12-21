#![forbid(unsafe_code)]
//! Deterministic workspace-wide Rust source-file hygiene gate across all 16 crates.

use std::fs;
use std::path::{Path, PathBuf};

const MAX_SRC_LINES: usize = 1_650;
const MAX_SRC_BYTES: u64 = 85_000;
const MIN_EXPECTED_SRC_FILES: usize = 350;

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
fn workspace_all_crates_src_module_hygiene() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates_dir = manifest_dir
        .parent()
        .expect("crates/fire must live under crates/");

    let mut crate_dirs = Vec::new();
    for entry in fs::read_dir(crates_dir).expect("read crates directory") {
        let path = entry.expect("inspect crates entry").path();
        if path.is_dir() && path.join("src").is_dir() {
            crate_dirs.push(path);
        }
    }
    crate_dirs.sort();
    assert_eq!(
        crate_dirs.len(),
        16,
        "expected 16 workspace crates under {}, found {}",
        crates_dir.display(),
        crate_dirs.len()
    );

    let mut files = Vec::new();
    for crate_dir in &crate_dirs {
        collect_rs_files(&crate_dir.join("src"), &mut files);
    }
    files.sort();
    assert!(
        files.len() >= MIN_EXPECTED_SRC_FILES,
        "expected >= {MIN_EXPECTED_SRC_FILES} .rs files under crates/*/src/**, found {}",
        files.len()
    );

    let mut oversized_lines = Vec::new();
    let mut oversized_bytes = Vec::new();
    for path in &files {
        let rel = path.strip_prefix(crates_dir).unwrap_or(path);
        let text = fs::read_to_string(path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()));
        let lines = text.lines().count();
        let bytes = fs::metadata(path)
            .unwrap_or_else(|err| panic!("failed to stat {}: {err}", path.display()))
            .len();

        if lines >= MAX_SRC_LINES {
            oversized_lines.push(format!("{} ({lines} lines)", rel.display()));
        }
        if bytes >= MAX_SRC_BYTES {
            oversized_bytes.push(format!("{} ({bytes} bytes)", rel.display()));
        }
    }

    assert!(
        oversized_lines.is_empty(),
        "found Rust source files >= {MAX_SRC_LINES} lines under crates/*/src/**:\n{}",
        oversized_lines.join("\n")
    );
    assert!(
        oversized_bytes.is_empty(),
        "found Rust source files >= {MAX_SRC_BYTES} bytes under crates/*/src/**:\n{}",
        oversized_bytes.join("\n")
    );
}
