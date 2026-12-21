//! Directory-backed persistent `FileStore` with cross-process lock files and atomic renames.

use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{FireError, FireResult};

use super::in_memory_prefix::{
    checked_deadline, checked_increment_bytes, DistStore, DEFAULT_STORE_TIMEOUT_MS,
};

const FILE_STORE_HEX_CUTOFF: usize = 32;

static NEXT_FILE_TMP_ID: AtomicU64 = AtomicU64::new(1);

/// Directory-backed persistent store using per-key hex-encoded (<= 32 B) or hashed (> 32 B)
/// filenames, cross-process `create_new` lock files, and durable temp-file + `sync_data` + rename
/// writes safe on Windows and Linux.
#[derive(Debug, Clone)]
pub struct FileStore {
    dir: PathBuf,
    timeout_ms: u64,
}

struct FileLockGuard {
    path: PathBuf,
}

#[inline]
fn is_lock_contention_err(err: &std::io::Error) -> bool {
    #[cfg(windows)]
    {
        err.kind() == ErrorKind::AlreadyExists || err.kind() == ErrorKind::PermissionDenied
    }
    #[cfg(not(windows))]
    {
        err.kind() == ErrorKind::AlreadyExists
    }
}

impl FileLockGuard {
    fn acquire(lock_path: PathBuf, deadline: Option<Instant>) -> FireResult<Self> {
        let mut sleep_ms = 1u64;
        loop {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(file) => {
                    // Drop handle immediately so `remove_file` never collides with an open handle on Windows.
                    drop(file);
                    return Ok(Self { path: lock_path });
                }
                Err(e) if is_lock_contention_err(&e) => {
                    if let Some(d) = deadline {
                        let now = Instant::now();
                        if now >= d {
                            return Err(FireError::BackendError(format!(
                                "FileStore timed out acquiring lock '{}'",
                                lock_path.display()
                            )));
                        }
                        let rem = d.saturating_duration_since(now);
                        thread::sleep(Duration::from_millis(sleep_ms).min(rem));
                    } else {
                        thread::sleep(Duration::from_millis(sleep_ms));
                    }
                    sleep_ms = (sleep_ms * 2).min(5);
                }
                Err(e) => {
                    return Err(FireError::IoError(format!(
                        "FileStore failed to acquire lock '{}': {e}",
                        lock_path.display()
                    )));
                }
            }
        }
    }
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = retry_fs_op(|| match fs::remove_file(&self.path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        });
    }
}

#[inline]
fn is_windows_transient_fs_err(err: &std::io::Error) -> bool {
    #[cfg(windows)]
    {
        err.kind() == ErrorKind::PermissionDenied || matches!(err.raw_os_error(), Some(5 | 32 | 33))
    }
    #[cfg(not(windows))]
    {
        let _ = err;
        false
    }
}

fn retry_fs_op<T>(mut op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    let deadline = checked_deadline(250);
    let mut sleep_ms = 1u64;
    loop {
        match op() {
            Ok(v) => return Ok(v),
            Err(e)
                if is_windows_transient_fs_err(&e)
                    && deadline.is_none_or(|d| Instant::now() < d) =>
            {
                thread::sleep(Duration::from_millis(sleep_ms));
                sleep_ms = (sleep_ms * 2).min(10);
            }
            Err(e) => return Err(e),
        }
    }
}

fn fnv1a_64_seeded(seed: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut hash = seed;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[inline]
fn is_hashed_key(key: &str) -> bool {
    key.len() > FILE_STORE_HEX_CUTOFF
}

fn encode_key_stem(key: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = key.as_bytes();
    if bytes.len() <= FILE_STORE_HEX_CUTOFF {
        let mut stem = String::with_capacity(2 + bytes.len() * 2);
        stem.push_str("k_");
        for &b in bytes {
            stem.push(HEX[(b >> 4) as usize] as char);
            stem.push(HEX[(b & 0x0f) as usize] as char);
        }
        stem
    } else {
        // 128-bit dual-seeded FNV-1a stem keeps filenames short well within Windows MAX_PATH (260).
        let h1 = fnv1a_64_seeded(0xcbf2_9ce4_8422_2325, bytes);
        let h2 = fnv1a_64_seeded(0x8422_2325_cbf2_9ce4 ^ (bytes.len() as u64), bytes);
        format!("h_{h1:016x}{h2:016x}")
    }
}

fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn decode_hex_key(hex: &str) -> Option<String> {
    let bytes = hex.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut idx = 0usize;
    while idx < bytes.len() {
        let hi = decode_hex_nibble(bytes[idx])?;
        let lo = decode_hex_nibble(bytes[idx + 1])?;
        out.push((hi << 4) | lo);
        idx += 2;
    }
    String::from_utf8(out).ok()
}

fn read_hashed_file_key(val_path: &Path) -> FireResult<Option<String>> {
    let res = retry_fs_op(|| {
        let mut f = fs::File::open(val_path)?;
        let mut len_buf = [0u8; 4];
        f.read_exact(&mut len_buf)?;
        let key_len = u32::from_le_bytes(len_buf) as usize;
        let mut key_buf = vec![0u8; key_len];
        f.read_exact(&mut key_buf)?;
        Ok(key_buf)
    });
    match res {
        Ok(key_buf) => String::from_utf8(key_buf).map(Some).map_err(|_| {
            FireError::IoError(format!(
                "FileStore hashed key file '{}' contains non-UTF8 key header",
                val_path.display()
            ))
        }),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(FireError::IoError(format!(
            "FileStore failed to read key header from '{}': {e}",
            val_path.display()
        ))),
    }
}

impl FileStore {
    /// Opens or creates a directory-backed [`FileStore`] at `path` with [`DEFAULT_STORE_TIMEOUT_MS`].
    pub fn new(path: impl AsRef<Path>) -> FireResult<Self> {
        Self::with_timeout_ms(path, DEFAULT_STORE_TIMEOUT_MS)
    }

    /// Opens or creates a directory-backed [`FileStore`] at `path` with an explicit default `get`
    /// timeout in milliseconds.
    pub fn with_timeout_ms(path: impl AsRef<Path>, timeout_ms: u64) -> FireResult<Self> {
        let dir = path.as_ref().to_path_buf();
        if dir.exists() && !dir.is_dir() {
            return Err(FireError::InvalidArgument(format!(
                "FileStore path '{}' exists and is not a directory",
                dir.display()
            )));
        }
        fs::create_dir_all(&dir).map_err(|e| {
            FireError::IoError(format!(
                "FileStore failed to create directory '{}': {e}",
                dir.display()
            ))
        })?;
        Ok(Self { dir, timeout_ms })
    }

    /// Returns the backing directory path of this store.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Returns the default blocking `get` timeout in milliseconds.
    #[inline]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    pub(super) fn key_paths(&self, key: &str) -> (PathBuf, PathBuf) {
        let stem = encode_key_stem(key);
        let val_path = self.dir.join(format!("{stem}.val"));
        let lock_path = self.dir.join(format!("{stem}.lock"));
        (val_path, lock_path)
    }

    fn atomic_write_value(&self, val_path: &Path, key: &str, value: &[u8]) -> FireResult<()> {
        let hashed = is_hashed_key(key);
        let key_len_u32 = if hashed {
            Some(u32::try_from(key.len()).map_err(|_| {
                FireError::InvalidArgument("FileStore key length exceeds u32".into())
            })?)
        } else {
            None
        };

        let seq = NEXT_FILE_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = self.dir.join(format!("tmp_{pid}_{seq}.tmp"));

        let write_res = (|| -> std::io::Result<()> {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            if let Some(key_len) = key_len_u32 {
                // Store `[u32 key_len_le][key UTF-8 bytes]` header for hashed filenames so
                // `num_keys_with_prefix` recovers the exact original key accurately.
                f.write_all(&key_len.to_le_bytes())?;
                f.write_all(key.as_bytes())?;
            }
            f.write_all(value)?;
            f.flush()?;
            f.sync_data()?;
            drop(f);
            retry_fs_op(|| match fs::rename(&tmp_path, val_path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    match fs::remove_file(val_path) {
                        Ok(()) => {}
                        Err(re) if re.kind() == ErrorKind::NotFound => {}
                        Err(re) => return Err(re),
                    }
                    fs::rename(&tmp_path, val_path)
                }
                Err(e) => Err(e),
            })
        })();

        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(FireError::IoError(format!(
                "FileStore failed atomic write to '{}': {e}",
                val_path.display()
            )));
        }
        Ok(())
    }

    fn read_value_unlocked(&self, val_path: &Path, key: &str) -> FireResult<Option<Vec<u8>>> {
        let bytes = match retry_fs_op(|| fs::read(val_path)) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(FireError::IoError(format!(
                    "FileStore failed to read '{}': {e}",
                    val_path.display()
                )));
            }
        };
        if !is_hashed_key(key) {
            return Ok(Some(bytes));
        }
        if bytes.len() < 4 {
            return Err(FireError::IoError(format!(
                "FileStore corrupted hashed key file '{}': truncated header",
                val_path.display()
            )));
        }
        let key_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let val_start = 4usize.checked_add(key_len).ok_or_else(|| {
            FireError::IoError(format!(
                "FileStore corrupted hashed key file '{}': header length overflow",
                val_path.display()
            ))
        })?;
        if val_start > bytes.len() {
            return Err(FireError::IoError(format!(
                "FileStore corrupted hashed key file '{}': truncated key header",
                val_path.display()
            )));
        }
        if &bytes[4..val_start] != key.as_bytes() {
            return Err(FireError::BackendError(format!(
                "FileStore hashed key collision for key '{key}' in '{}'",
                val_path.display()
            )));
        }
        Ok(Some(bytes[val_start..].to_vec()))
    }

    fn with_key_lock_deadline<T>(
        &self,
        key: &str,
        deadline: Option<Instant>,
        f: impl FnOnce(&Path) -> FireResult<T>,
    ) -> FireResult<T> {
        let (val_path, lock_path) = self.key_paths(key);
        let _fs_guard = FileLockGuard::acquire(lock_path, deadline)?;
        f(&val_path)
    }

    fn with_key_lock<T>(&self, key: &str, f: impl FnOnce(&Path) -> FireResult<T>) -> FireResult<T> {
        let deadline = checked_deadline(self.timeout_ms.max(1_000));
        self.with_key_lock_deadline(key, deadline, f)
    }
}

impl DistStore for FileStore {
    fn set(&self, key: &str, value: &[u8]) -> FireResult<()> {
        self.with_key_lock(key, |val_path| {
            self.atomic_write_value(val_path, key, value)
        })
    }

    fn get(&self, key: &str) -> FireResult<Vec<u8>> {
        let deadline = checked_deadline(self.timeout_ms);
        let (val_path, _) = self.key_paths(key);
        if val_path.is_file() {
            if let Some(val) =
                self.with_key_lock_deadline(key, deadline, |vp| self.read_value_unlocked(vp, key))?
            {
                return Ok(val);
            }
        }
        let mut sleep_ms = 1u64;
        loop {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::BackendError(format!(
                        "FileStore::get('{key}') timed out after {}ms",
                        self.timeout_ms
                    )));
                }
                let rem = d.saturating_duration_since(now);
                thread::sleep(Duration::from_millis(sleep_ms).min(rem));
            } else {
                thread::sleep(Duration::from_millis(sleep_ms));
            }
            sleep_ms = (sleep_ms * 2).min(10);
            if val_path.is_file() {
                if let Some(val) = self
                    .with_key_lock_deadline(key, deadline, |vp| self.read_value_unlocked(vp, key))?
                {
                    return Ok(val);
                }
            }
        }
    }

    fn try_get(&self, key: &str) -> FireResult<Option<Vec<u8>>> {
        self.with_key_lock(key, |val_path| self.read_value_unlocked(val_path, key))
    }

    fn add(&self, key: &str, amount: i64) -> FireResult<i64> {
        self.with_key_lock(key, |val_path| {
            let existing = self.read_value_unlocked(val_path, key)?;
            let (next, encoded) = checked_increment_bytes(key, existing.as_deref(), amount)?;
            self.atomic_write_value(val_path, key, &encoded)?;
            Ok(next)
        })
    }

    fn check(&self, keys: &[&str]) -> FireResult<bool> {
        for &key in keys {
            let (val_path, _) = self.key_paths(key);
            if !val_path.is_file() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn wait(&self, keys: &[&str], timeout_ms: u64) -> FireResult<()> {
        if keys.is_empty() || self.check(keys)? {
            return Ok(());
        }
        let deadline = checked_deadline(timeout_ms);
        let mut sleep_ms = 1u64;
        loop {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::BackendError(format!(
                        "FileStore::wait timed out after {timeout_ms}ms waiting for {} key(s)",
                        keys.len()
                    )));
                }
                let rem = d.saturating_duration_since(now);
                thread::sleep(Duration::from_millis(sleep_ms).min(rem));
            } else {
                thread::sleep(Duration::from_millis(sleep_ms));
            }
            sleep_ms = (sleep_ms * 2).min(10);
            if self.check(keys)? {
                return Ok(());
            }
        }
    }

    fn delete_key(&self, key: &str) -> FireResult<bool> {
        self.with_key_lock(key, |val_path| {
            match retry_fs_op(|| fs::remove_file(val_path)) {
                Ok(()) => Ok(true),
                Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
                Err(e) => Err(FireError::IoError(format!(
                    "FileStore failed to delete '{}': {e}",
                    val_path.display()
                ))),
            }
        })
    }

    fn num_keys(&self) -> FireResult<usize> {
        let entries = fs::read_dir(&self.dir).map_err(|e| {
            FireError::IoError(format!(
                "FileStore failed to read directory '{}': {e}",
                self.dir.display()
            ))
        })?;
        let mut count = 0usize;
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.ends_with(".val")
                && (name_str.starts_with("k_") || name_str.starts_with("h_"))
            {
                count += 1;
            }
        }
        Ok(count)
    }

    fn num_keys_with_prefix(&self, prefix: &str) -> FireResult<usize> {
        if prefix.is_empty() {
            return self.num_keys();
        }
        let entries = fs::read_dir(&self.dir).map_err(|e| {
            FireError::IoError(format!(
                "FileStore failed to read directory '{}': {e}",
                self.dir.display()
            ))
        })?;
        let mut count = 0usize;
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(stem) = name_str.strip_suffix(".val") else {
                continue;
            };
            if let Some(hex) = stem.strip_prefix("k_") {
                if let Some(decoded) = decode_hex_key(hex) {
                    if decoded.starts_with(prefix) {
                        count += 1;
                    }
                }
            } else if stem.starts_with("h_") {
                if let Some(orig_key) = read_hashed_file_key(&entry.path())? {
                    if orig_key.starts_with(prefix) {
                        count += 1;
                    }
                }
            }
        }
        Ok(count)
    }
}
