//! Tiered runtime auto-discovery for NVIDIA CUDA shared libraries (`libcuda` / `nvcuda`,
//! `libnvrtc`, `libcublas`, `libcusolver`) and co-located companion libraries (`libcublasLt`,
//! `libnvrtc-builtins`) across Linux, Windows, and macOS.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use libloading::Library;

/// Companion shared library preloaded from the same directory before opening the main library.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaCompanionKind {
    None,
    CublasLt,
    NvrtcBuiltins,
}

/// Dynamically loaded CUDA shared library along with any co-located companion library
/// handle and detected CUDA major version (`11`, `12`, or `13`).
#[derive(Debug)]
pub struct LoadedCudaLib {
    pub lib: Library,
    pub companion: Option<Library>,
    pub detected_major: Option<u32>,
}

/// Detects the CUDA major version (`11`, `12`, or `13`) from a library filename or path.
pub fn detect_cuda_major(name: &str) -> Option<u32> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let bytes = base.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'.' || b == b'_' {
            match bytes.get(idx + 1..idx + 3) {
                Some(b"12") => return Some(12),
                Some(b"13") => return Some(13),
                Some(b"11") => return Some(11),
                _ => {}
            }
        }
    }
    None
}

/// Orders `candidates` so filenames matching `preferred_major` appear first while
/// preserving relative order within matching and non-matching groups.
pub fn order_candidates_for_major<'a>(
    candidates: &[&'a str],
    preferred_major: Option<u32>,
) -> Vec<&'a str> {
    let Some(major) = preferred_major else {
        return candidates.to_vec();
    };
    let mut ordered = Vec::with_capacity(candidates.len());
    for &name in candidates {
        if detect_cuda_major(name) == Some(major) {
            ordered.push(name);
        }
    }
    for &name in candidates {
        if detect_cuda_major(name) != Some(major) {
            ordered.push(name);
        }
    }
    ordered
}

fn push_unique_existing_dir(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>, dir: PathBuf) {
    if dir.as_os_str().is_empty() || !dir.is_dir() {
        return;
    }
    let key = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
    if seen.insert(key) {
        dirs.push(dir);
    }
}

fn push_split_paths(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>, raw: Option<&OsStr>) {
    let Some(val) = raw else {
        return;
    };
    for path in std::env::split_paths(val) {
        push_unique_existing_dir(dirs, seen, path);
    }
}

fn push_nvidia_wheel_dirs(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>, site_dir: &Path) {
    let Ok(entries) = fs::read_dir(site_dir.join("nvidia")) else {
        return;
    };
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort();
    for sub in subdirs {
        push_unique_existing_dir(dirs, seen, sub.join("lib"));
        #[cfg(target_os = "windows")]
        push_unique_existing_dir(dirs, seen, sub.join("bin"));
    }
}

fn push_cuda_home_subdirs(
    dirs: &mut Vec<PathBuf>,
    seen: &mut HashSet<PathBuf>,
    home: Option<&OsStr>,
) {
    let Some(raw) = home.filter(|val| !val.is_empty()) else {
        return;
    };
    let base = PathBuf::from(raw);
    let subpaths: [&[&str]; 6] = [
        &["lib64"],
        &["targets", "x86_64-linux", "lib"],
        &["targets", "sbsa-linux", "lib"],
        &["targets", "aarch64-linux", "lib"],
        &["lib"],
        &["bin"],
    ];
    for parts in subpaths {
        let mut dir = base.clone();
        for part in parts {
            dir.push(part);
        }
        push_unique_existing_dir(dirs, seen, dir);
    }
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
type VersionDirKey = (u8, std::cmp::Reverse<u32>, String);

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn parse_cuda_version_dir(name: &str, prefix: &str) -> Option<VersionDirKey> {
    let rest = name.strip_prefix(prefix)?;
    let mut parts = rest.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .and_then(|m| m.parse::<u32>().ok())
        .unwrap_or(0);
    let priority = match major {
        12 => 0,
        13 => 1,
        11 => 2,
        _ => 3,
    };
    Some((priority, std::cmp::Reverse(minor), name.to_string()))
}

#[cfg(target_os = "linux")]
fn push_linux_system_dirs(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>) {
    for fixed in [
        "/usr/lib64-nvidia",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda/targets/x86_64-linux/lib",
        "/usr/local/cuda/targets/aarch64-linux/lib",
    ] {
        push_unique_existing_dir(dirs, seen, PathBuf::from(fixed));
    }

    if let Ok(entries) = fs::read_dir("/usr/local") {
        let mut cuda_dirs: Vec<(VersionDirKey, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_str()?.to_string();
                let key = parse_cuda_version_dir(&name, "cuda-")?;
                (key.0 <= 1).then_some((key, entry.path()))
            })
            .collect();
        cuda_dirs.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, path) in cuda_dirs {
            push_unique_existing_dir(dirs, seen, path.join("lib64"));
        }
    }

    for py_root in ["/usr/local/lib", "/usr/lib"] {
        let Ok(entries) = fs::read_dir(py_root) else {
            continue;
        };
        let mut py_dirs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("python"))
            })
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        py_dirs.sort();
        for py_dir in py_dirs {
            push_nvidia_wheel_dirs(dirs, seen, &py_dir.join("dist-packages"));
            push_nvidia_wheel_dirs(dirs, seen, &py_dir.join("site-packages"));
        }
    }

    for sys_lib in [
        "/usr/lib/x86_64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    ] {
        push_unique_existing_dir(dirs, seen, PathBuf::from(sys_lib));
    }
}

#[cfg(target_os = "windows")]
fn push_windows_system_dirs(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>) {
    let mut roots = vec![PathBuf::from(
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
    )];
    if let Some(pf) = std::env::var_os("ProgramFiles") {
        let alt = PathBuf::from(pf)
            .join("NVIDIA GPU Computing Toolkit")
            .join("CUDA");
        if !roots.iter().any(|r| r == &alt) {
            roots.push(alt);
        }
    }

    for cuda_root in roots {
        let Ok(entries) = fs::read_dir(&cuda_root) else {
            continue;
        };
        let mut ver_dirs: Vec<(VersionDirKey, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_str()?.to_string();
                let key = parse_cuda_version_dir(&name, "v")?;
                Some((key, entry.path()))
            })
            .collect();
        ver_dirs.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, path) in ver_dirs {
            push_unique_existing_dir(dirs, seen, path.join("bin"));
        }
    }
}

#[cfg(target_os = "macos")]
fn push_macos_system_dirs(dirs: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>) {
    push_unique_existing_dir(dirs, seen, PathBuf::from("/usr/local/cuda/lib"));
}

/// Collects deduplicated existing Tier-1 explicit override directories from
/// `FIRE_CUDA_LIB_DIRS` followed by the platform loader path (`LD_LIBRARY_PATH` /
/// `DYLD_LIBRARY_PATH`).
pub fn collect_tier1_dirs_from(
    fire_cuda_lib_dirs: Option<&OsStr>,
    loader_path: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();
    push_split_paths(&mut dirs, &mut seen, fire_cuda_lib_dirs);
    push_split_paths(&mut dirs, &mut seen, loader_path);
    dirs
}

/// Collects deduplicated existing Tier-3 auto-discovered directories from
/// `FIRE_PYTHON_SITE_DIRS` (direct + `nvidia/*/lib`, plus `nvidia/*/bin` on Windows),
/// `CUDA_HOME`, `CUDA_PATH`, and optionally OS-standard toolkit and wheel directories.
pub fn collect_auto_dirs_from(
    python_site_dirs: Option<&OsStr>,
    cuda_home: Option<&OsStr>,
    cuda_path: Option<&OsStr>,
    include_system_dirs: bool,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    if let Some(raw_sites) = python_site_dirs {
        for site in std::env::split_paths(raw_sites) {
            push_unique_existing_dir(&mut dirs, &mut seen, site.clone());
            push_nvidia_wheel_dirs(&mut dirs, &mut seen, &site);
        }
    }

    push_cuda_home_subdirs(&mut dirs, &mut seen, cuda_home);
    push_cuda_home_subdirs(&mut dirs, &mut seen, cuda_path);

    if include_system_dirs {
        #[cfg(target_os = "linux")]
        push_linux_system_dirs(&mut dirs, &mut seen);
        #[cfg(target_os = "windows")]
        push_windows_system_dirs(&mut dirs, &mut seen);
        #[cfg(target_os = "macos")]
        push_macos_system_dirs(&mut dirs, &mut seen);
    }

    dirs
}

fn collect_tier1_dirs() -> Vec<PathBuf> {
    let fire_dirs = std::env::var_os("FIRE_CUDA_LIB_DIRS");
    #[cfg(target_os = "linux")]
    let loader_path = std::env::var_os("LD_LIBRARY_PATH");
    #[cfg(target_os = "macos")]
    let loader_path = std::env::var_os("DYLD_LIBRARY_PATH");
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let loader_path: Option<std::ffi::OsString> = None;

    collect_tier1_dirs_from(fire_dirs.as_deref(), loader_path.as_deref())
}

fn collect_auto_dirs() -> Vec<PathBuf> {
    let site_dirs = std::env::var_os("FIRE_PYTHON_SITE_DIRS");
    let cuda_home = std::env::var_os("CUDA_HOME");
    let cuda_path = std::env::var_os("CUDA_PATH");
    collect_auto_dirs_from(
        site_dirs.as_deref(),
        cuda_home.as_deref(),
        cuda_path.as_deref(),
        true,
    )
}

fn scan_dir_files(
    dir: &Path,
    prefix: &str,
    suffix: &str,
    preferred_prefix: Option<&str>,
    case_insensitive: bool,
) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut scanned: Vec<(u8, usize, String, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let path = entry.path();
            if !path.is_file() {
                return None;
            }
            let raw = entry.file_name().to_str()?.to_string();
            let key = if case_insensitive {
                raw.to_ascii_lowercase()
            } else {
                raw
            };
            if !key.starts_with(prefix) || !key.ends_with(suffix) {
                return None;
            }
            let prio = u8::from(!preferred_prefix.is_some_and(|p| key.starts_with(p)));
            Some((prio, key.len(), key, path))
        })
        .collect();
    scanned.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    scanned.into_iter().map(|(_, _, _, path)| path).collect()
}

fn find_cublas_lt_candidates(dir: &Path, major: Option<u32>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    #[cfg(target_os = "windows")]
    {
        if let Some(m) = major {
            let exact = dir.join(format!("cublasLt64_{m}.dll"));
            if exact.is_file() {
                out.push(exact);
            }
        }
        let pref = major.map(|m| format!("cublaslt64_{m}"));
        for path in scan_dir_files(dir, "cublaslt64_", ".dll", pref.as_deref(), true) {
            if !out.iter().any(|existing| existing == &path) {
                out.push(path);
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = major;
        let exact = dir.join("libcublasLt.dylib");
        if exact.is_file() {
            out.push(exact);
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(m) = major {
            let exact = dir.join(format!("libcublasLt.so.{m}"));
            if exact.is_file() {
                out.push(exact);
            }
        }
        let unversioned = dir.join("libcublasLt.so");
        if unversioned.is_file() {
            out.push(unversioned);
        }
        let pref = major.map(|m| format!("libcublasLt.so.{m}"));
        for path in scan_dir_files(dir, "libcublasLt.so", "", pref.as_deref(), false) {
            if !out.iter().any(|existing| existing == &path) {
                out.push(path);
            }
        }
    }
    out
}

fn find_nvrtc_builtins_candidates(dir: &Path, major: Option<u32>) -> Vec<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        let pref = major.map(|m| format!("nvrtc-builtins64_{m}"));
        scan_dir_files(dir, "nvrtc-builtins64_", ".dll", pref.as_deref(), true)
    }
    #[cfg(target_os = "macos")]
    {
        let _ = major;
        scan_dir_files(dir, "libnvrtc-builtins", ".dylib", None, false)
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        let pref = major.map(|m| format!("libnvrtc-builtins.so.{m}"));
        scan_dir_files(dir, "libnvrtc-builtins.so", "", pref.as_deref(), false)
    }
}

fn preload_companion_in_dir(
    dir: &Path,
    kind: CudaCompanionKind,
    major: Option<u32>,
) -> (Option<Library>, Option<u32>) {
    let candidates = match kind {
        CudaCompanionKind::None => return (None, None),
        CudaCompanionKind::CublasLt => find_cublas_lt_candidates(dir, major),
        CudaCompanionKind::NvrtcBuiltins => find_nvrtc_builtins_candidates(dir, major),
    };
    for path in candidates {
        // SAFETY: `path` is an existing co-located NVIDIA companion shared library file;
        // failed loads are ignored cleanly so fallback resolution continues.
        if let Ok(lib) = unsafe { Library::new(&path) } {
            let detected = path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(detect_cuda_major);
            return (Some(lib), detected);
        }
    }
    (None, None)
}

pub(crate) fn plan_dir_candidate_probes<'a>(
    dirs: &[PathBuf],
    candidates: &[&'a str],
    preferred_major: Option<u32>,
) -> Vec<(PathBuf, &'a str)> {
    let mut probes = Vec::new();
    let push_filtered = |out: &mut Vec<(PathBuf, &'a str)>, match_major: Option<bool>| {
        for dir in dirs {
            for &candidate in candidates {
                if Path::new(candidate).is_absolute() {
                    continue;
                }
                let matches = match (preferred_major, match_major) {
                    (Some(m), Some(want)) => (detect_cuda_major(candidate) == Some(m)) == want,
                    _ => true,
                };
                if matches {
                    out.push((dir.clone(), candidate));
                }
            }
        }
    };
    if preferred_major.is_some() {
        push_filtered(&mut probes, Some(true));
        push_filtered(&mut probes, Some(false));
    } else {
        push_filtered(&mut probes, None);
    }
    probes
}

fn try_load_in_dirs(
    dirs: &[PathBuf],
    candidates: &[&str],
    preferred_major: Option<u32>,
    companion_kind: CudaCompanionKind,
) -> Option<LoadedCudaLib> {
    for (dir, candidate) in plan_dir_candidate_probes(dirs, candidates, preferred_major) {
        let full_path = dir.join(candidate);
        if !full_path.is_file() {
            continue;
        }
        let major = detect_cuda_major(candidate);
        let (companion, companion_major) = preload_companion_in_dir(&dir, companion_kind, major);
        // SAFETY: `full_path` is an existing NVIDIA CUDA shared library file found in
        // an explicit or standard toolkit/wheel directory; load failures are skipped cleanly.
        if let Ok(lib) = unsafe { Library::new(&full_path) } {
            return Some(LoadedCudaLib {
                lib,
                companion,
                detected_major: major.or(companion_major),
            });
        }
        drop(companion);
    }
    None
}

/// Loads a CUDA shared library using three tiers and stops at the first successful load:
/// 1. Explicit environment override directories (`FIRE_CUDA_LIB_DIRS`, `LD_LIBRARY_PATH` /
///    `DYLD_LIBRARY_PATH`), honoring directory order first (or `preferred_major` first when pinned),
///    with companion preloading from the same directory.
/// 2. Standard OS dynamic loader search (`Library::new(candidate)`).
/// 3. Auto-discovered Python wheel (`FIRE_PYTHON_SITE_DIRS`) and CUDA toolkit directories,
///    with companion preloading from the same directory.
pub fn load_cuda_library_tiered(
    candidates: &[&str],
    preferred_major: Option<u32>,
    companion_kind: CudaCompanionKind,
) -> Option<LoadedCudaLib> {
    let tier1_dirs = collect_tier1_dirs();
    if let Some(loaded) = try_load_in_dirs(&tier1_dirs, candidates, preferred_major, companion_kind)
    {
        return Some(loaded);
    }

    let ordered = order_candidates_for_major(candidates, preferred_major);
    for &candidate in &ordered {
        // SAFETY: Attempting to load a platform-standard NVIDIA CUDA shared library via the
        // OS dynamic loader; missing libraries return Err and are skipped cleanly.
        if let Ok(lib) = unsafe { Library::new(candidate) } {
            return Some(LoadedCudaLib {
                lib,
                companion: None,
                detected_major: detect_cuda_major(candidate),
            });
        }
    }

    let tier3_dirs = collect_auto_dirs();
    try_load_in_dirs(&tier3_dirs, candidates, preferred_major, companion_kind)
}
