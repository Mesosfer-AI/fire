//! Distributed key-value coordination stores (`DistStore`, `InMemoryStore`, `FileStore`,
//! `TCPStore`, and `PrefixStore`) mirroring `torch.distributed.Store`.
//!
//! All implementations are pure Rust (`#![forbid(unsafe_code)]`), thread-safe (`Send + Sync`),
//! and deadlock-free across Windows and Unix platforms.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{FireError, FireResult};

use crate::tcp_ring::normalize_host;

/// Default blocking timeout (30 seconds) used by store operations without an explicit timeout.
pub const DEFAULT_STORE_TIMEOUT_MS: u64 = 30_000;

/// Maximum binary RPC frame payload size (64 MiB) accepted by [`TCPStore`].
const MAX_STORE_FRAME_BYTES: u32 = 64 * 1024 * 1024;
/// Maximum single value size accepted by [`TCPStore::set`] on both master and client,
/// leaving headroom for RPC framing headers (e.g. `OP_TRY_GET` presence tag).
const MAX_STORE_VALUE_BYTES: usize = (MAX_STORE_FRAME_BYTES as usize) - 64;
const MAX_CLIENT_POOL_SIZE: usize = 8;
const MAX_ACTIVE_CONNECTIONS: usize = 128;
const SERVER_IDLE_POLL_MS: u64 = 50;
const SHUTDOWN_WRITE_TIMEOUT_MS: u64 = 200;
const STALE_POOL_RECONNECT_TIMEOUT_MS: u64 = 500;
const CLIENT_RPC_CONNECT_TIMEOUT_MS: u64 = 2_000;
const ACCEPT_POLL_SLEEP_MS: u64 = 5;
const CONNECT_RETRY_SLEEP_MS: u64 = 10;
const FILE_STORE_HEX_CUTOFF: usize = 32;
/// Upper bound (24 hours) for OS socket read/write timeouts to stay within platform `setsockopt`
/// limits while still supporting arbitrarily large logical wait timeouts (including `u64::MAX`).
const MAX_SOCKET_IO_TIMEOUT_MS: u64 = 24 * 60 * 60 * 1_000;

// Binary RPC opcodes for `TCPStore`.
const OP_SET: u8 = 1;
const OP_GET: u8 = 2;
const OP_TRY_GET: u8 = 3;
const OP_ADD: u8 = 4;
const OP_CHECK: u8 = 5;
const OP_WAIT: u8 = 6;
const OP_DELETE: u8 = 7;
const OP_NUM_KEYS: u8 = 8;
const OP_NUM_KEYS_PREFIX: u8 = 9;

// Binary RPC status codes for `TCPStore`.
const STATUS_OK: u8 = 0;
const STATUS_TIMEOUT: u8 = 1;
const STATUS_INVALID_ARG: u8 = 2;
const STATUS_BACKEND_ERR: u8 = 3;

static NEXT_FILE_TMP_ID: AtomicU64 = AtomicU64::new(1);

/// Distributed key-value store interface mirroring `torch.distributed.Store`.
pub trait DistStore: Send + Sync {
    /// Stores `value` under `key`, overwriting any existing value and waking blocked waiters.
    fn set(&self, key: &str, value: &[u8]) -> FireResult<()>;

    /// Returns the value stored under `key`, blocking until the key appears or the store's
    /// default timeout expires (returning [`FireError::BackendError`] on timeout).
    fn get(&self, key: &str) -> FireResult<Vec<u8>>;

    /// Non-blocking lookup returning `Ok(Some(value))` if `key` exists or `Ok(None)` otherwise.
    fn try_get(&self, key: &str) -> FireResult<Option<Vec<u8>>>;

    /// Atomically parses the value at `key` as decimal ASCII `i64` (defaulting to `0` if absent),
    /// adds `amount`, stores the updated decimal ASCII representation, and returns the new value.
    fn add(&self, key: &str, amount: i64) -> FireResult<i64>;

    /// Non-blocking check returning `Ok(true)` iff every key in `keys` currently exists.
    fn check(&self, keys: &[&str]) -> FireResult<bool>;

    /// Blocks until every key in `keys` exists or `timeout_ms` elapses (returning
    /// [`FireError::BackendError`] on timeout).
    fn wait(&self, keys: &[&str], timeout_ms: u64) -> FireResult<()>;

    /// Deletes `key`, returning `Ok(true)` if the key existed or `Ok(false)` if it was absent.
    fn delete_key(&self, key: &str) -> FireResult<bool>;

    /// Returns the number of keys currently present in the store.
    fn num_keys(&self) -> FireResult<usize>;

    /// Returns the number of keys currently present in the store whose key starts with `prefix`.
    ///
    /// When `prefix` is empty, returns the total key count (equivalent to [`DistStore::num_keys`]).
    fn num_keys_with_prefix(&self, prefix: &str) -> FireResult<usize>;
}

/// Computes an overflow-safe deadline `Instant::now() + timeout_ms`, returning `None` when
/// `timeout_ms` overflows `Instant` (treated as an unbounded wait).
#[inline]
fn checked_deadline(timeout_ms: u64) -> Option<Instant> {
    Instant::now().checked_add(Duration::from_millis(timeout_ms))
}

#[inline]
fn checked_deadline_duration(timeout: Duration) -> Option<Instant> {
    Instant::now().checked_add(timeout)
}

fn parse_i64_decimal_bytes(key: &str, bytes: &[u8]) -> FireResult<i64> {
    let text = std::str::from_utf8(bytes).map_err(|_| {
        FireError::InvalidArgument(format!(
            "DistStore::add('{key}'): stored value is not valid UTF-8 decimal integer"
        ))
    })?;
    text.trim().parse::<i64>().map_err(|_| {
        FireError::InvalidArgument(format!(
            "DistStore::add('{key}'): stored value '{text}' is not a valid i64 integer"
        ))
    })
}

fn checked_increment_bytes(
    key: &str,
    existing: Option<&[u8]>,
    amount: i64,
) -> FireResult<(i64, Vec<u8>)> {
    let current = match existing {
        Some(raw) => parse_i64_decimal_bytes(key, raw)?,
        None => 0,
    };
    let next = current.checked_add(amount).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "DistStore::add('{key}'): integer overflow ({current} + {amount})"
        ))
    })?;
    Ok((next, next.to_string().into_bytes()))
}

// ============================================================================
// InMemoryStore
// ============================================================================

type StoreMap = HashMap<String, Vec<u8>>;

/// Thread-safe in-process key-value store backed by `Arc<(Mutex<HashMap>, Condvar)>`.
#[derive(Debug, Clone)]
pub struct InMemoryStore {
    inner: Arc<(Mutex<StoreMap>, Condvar)>,
    timeout_ms: u64,
}

impl Default for InMemoryStore {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryStore {
    /// Creates an empty [`InMemoryStore`] with [`DEFAULT_STORE_TIMEOUT_MS`].
    pub fn new() -> Self {
        Self::with_timeout_ms(DEFAULT_STORE_TIMEOUT_MS)
    }

    /// Creates an empty [`InMemoryStore`] with an explicit default `get` timeout in milliseconds.
    pub fn with_timeout_ms(timeout_ms: u64) -> Self {
        Self {
            inner: Arc::new((Mutex::new(HashMap::new()), Condvar::new())),
            timeout_ms,
        }
    }

    /// Returns the default blocking `get` timeout in milliseconds.
    #[inline]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }
}

impl DistStore for InMemoryStore {
    fn set(&self, key: &str, value: &[u8]) -> FireResult<()> {
        let (lock, cv) = &*self.inner;
        let mut map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        map.insert(key.to_string(), value.to_vec());
        cv.notify_all();
        Ok(())
    }

    fn get(&self, key: &str) -> FireResult<Vec<u8>> {
        let (lock, cv) = &*self.inner;
        let mut map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        if let Some(val) = map.get(key) {
            return Ok(val.clone());
        }
        let deadline = checked_deadline(self.timeout_ms);
        loop {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::BackendError(format!(
                        "InMemoryStore::get('{key}') timed out after {}ms",
                        self.timeout_ms
                    )));
                }
                let remaining = d.saturating_duration_since(now);
                let (next_map, _) = cv.wait_timeout(map, remaining).map_err(|_| {
                    FireError::BackendError("InMemoryStore condvar poisoned".into())
                })?;
                map = next_map;
            } else {
                map = cv.wait(map).map_err(|_| {
                    FireError::BackendError("InMemoryStore condvar poisoned".into())
                })?;
            }
            if let Some(val) = map.get(key) {
                return Ok(val.clone());
            }
        }
    }

    fn try_get(&self, key: &str) -> FireResult<Option<Vec<u8>>> {
        let (lock, _) = &*self.inner;
        let map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        Ok(map.get(key).cloned())
    }

    fn add(&self, key: &str, amount: i64) -> FireResult<i64> {
        let (lock, cv) = &*self.inner;
        let mut map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        let existing = map.get(key).map(Vec::as_slice);
        let (next, encoded) = checked_increment_bytes(key, existing, amount)?;
        map.insert(key.to_string(), encoded);
        cv.notify_all();
        Ok(next)
    }

    fn check(&self, keys: &[&str]) -> FireResult<bool> {
        let (lock, _) = &*self.inner;
        let map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        Ok(keys.iter().all(|k| map.contains_key(*k)))
    }

    fn wait(&self, keys: &[&str], timeout_ms: u64) -> FireResult<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let (lock, cv) = &*self.inner;
        let mut map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        if keys.iter().all(|k| map.contains_key(*k)) {
            return Ok(());
        }
        let deadline = checked_deadline(timeout_ms);
        loop {
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::BackendError(format!(
                        "InMemoryStore::wait timed out after {timeout_ms}ms waiting for {} key(s)",
                        keys.len()
                    )));
                }
                let remaining = d.saturating_duration_since(now);
                let (next_map, _) = cv.wait_timeout(map, remaining).map_err(|_| {
                    FireError::BackendError("InMemoryStore condvar poisoned".into())
                })?;
                map = next_map;
            } else {
                map = cv.wait(map).map_err(|_| {
                    FireError::BackendError("InMemoryStore condvar poisoned".into())
                })?;
            }
            if keys.iter().all(|k| map.contains_key(*k)) {
                return Ok(());
            }
        }
    }

    fn delete_key(&self, key: &str) -> FireResult<bool> {
        let (lock, _) = &*self.inner;
        let mut map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        Ok(map.remove(key).is_some())
    }

    fn num_keys(&self) -> FireResult<usize> {
        let (lock, _) = &*self.inner;
        let map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        Ok(map.len())
    }

    fn num_keys_with_prefix(&self, prefix: &str) -> FireResult<usize> {
        let (lock, _) = &*self.inner;
        let map = lock
            .lock()
            .map_err(|_| FireError::BackendError("InMemoryStore mutex poisoned".into()))?;
        if prefix.is_empty() {
            Ok(map.len())
        } else {
            Ok(map.keys().filter(|k| k.starts_with(prefix)).count())
        }
    }
}

// ============================================================================
// FileStore
// ============================================================================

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

    fn key_paths(&self, key: &str) -> (PathBuf, PathBuf) {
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

// ============================================================================
// TCPStore
// ============================================================================

struct TcpServerState {
    map: Mutex<HashMap<String, Vec<u8>>>,
    cv: Condvar,
    shutdown: AtomicBool,
}

impl TcpServerState {
    fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
        }
    }

    fn set(&self, key: String, value: Vec<u8>) -> FireResult<()> {
        if value.len() > MAX_STORE_VALUE_BYTES {
            return Err(FireError::InvalidArgument(format!(
                "TCPStore::set value length {} exceeds maximum allowed size {MAX_STORE_VALUE_BYTES}",
                value.len()
            )));
        }
        let mut map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        map.insert(key, value);
        self.cv.notify_all();
        Ok(())
    }

    fn get(&self, key: &str, timeout_ms: u64) -> FireResult<Vec<u8>> {
        let mut map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        if let Some(val) = map.get(key) {
            return Ok(val.clone());
        }
        let deadline = checked_deadline(timeout_ms);
        loop {
            if self.shutdown.load(Ordering::Acquire) {
                return Err(FireError::BackendError(
                    "TCPStore server shut down while waiting in get".into(),
                ));
            }
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::BackendError(format!(
                        "TCPStore::get('{key}') timed out after {timeout_ms}ms"
                    )));
                }
                let rem = d.saturating_duration_since(now);
                let (next_map, _) = self.cv.wait_timeout(map, rem).map_err(|_| {
                    FireError::BackendError("TCPStore server condvar poisoned".into())
                })?;
                map = next_map;
            } else {
                map = self.cv.wait(map).map_err(|_| {
                    FireError::BackendError("TCPStore server condvar poisoned".into())
                })?;
            }
            if let Some(val) = map.get(key) {
                return Ok(val.clone());
            }
        }
    }

    fn try_get(&self, key: &str) -> FireResult<Option<Vec<u8>>> {
        let map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        Ok(map.get(key).cloned())
    }

    fn add(&self, key: &str, amount: i64) -> FireResult<i64> {
        let mut map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        let existing = map.get(key).map(Vec::as_slice);
        let (next, encoded) = checked_increment_bytes(key, existing, amount)?;
        map.insert(key.to_string(), encoded);
        self.cv.notify_all();
        Ok(next)
    }

    fn check(&self, keys: &[&str]) -> FireResult<bool> {
        let map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        Ok(keys.iter().all(|k| map.contains_key(*k)))
    }

    fn wait(&self, keys: &[&str], timeout_ms: u64) -> FireResult<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        if keys.iter().all(|k| map.contains_key(*k)) {
            return Ok(());
        }
        let deadline = checked_deadline(timeout_ms);
        loop {
            if self.shutdown.load(Ordering::Acquire) {
                return Err(FireError::BackendError(
                    "TCPStore server shut down while waiting in wait".into(),
                ));
            }
            if let Some(d) = deadline {
                let now = Instant::now();
                if now >= d {
                    return Err(FireError::BackendError(format!(
                        "TCPStore::wait timed out after {timeout_ms}ms waiting for {} key(s)",
                        keys.len()
                    )));
                }
                let rem = d.saturating_duration_since(now);
                let (next_map, _) = self.cv.wait_timeout(map, rem).map_err(|_| {
                    FireError::BackendError("TCPStore server condvar poisoned".into())
                })?;
                map = next_map;
            } else {
                map = self.cv.wait(map).map_err(|_| {
                    FireError::BackendError("TCPStore server condvar poisoned".into())
                })?;
            }
            if keys.iter().all(|k| map.contains_key(*k)) {
                return Ok(());
            }
        }
    }

    fn delete_key(&self, key: &str) -> FireResult<bool> {
        let mut map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        Ok(map.remove(key).is_some())
    }

    fn num_keys(&self) -> FireResult<usize> {
        let map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        Ok(map.len())
    }

    fn num_keys_with_prefix(&self, prefix: &str) -> FireResult<usize> {
        let map = self
            .map
            .lock()
            .map_err(|_| FireError::BackendError("TCPStore server mutex poisoned".into()))?;
        if prefix.is_empty() {
            Ok(map.len())
        } else {
            Ok(map.keys().filter(|k| k.starts_with(prefix)).count())
        }
    }
}

struct TcpServerHandle {
    state: Arc<TcpServerState>,
    wakeup_addr: SocketAddr,
    accept_thread: Option<thread::JoinHandle<()>>,
}

impl Drop for TcpServerHandle {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.state.map.lock();
            self.state.cv.notify_all();
        }
        // Wake the blocking `TcpListener::accept()` call so the accept loop exits cleanly.
        let _ = TcpStream::connect_timeout(&self.wakeup_addr, Duration::from_millis(200));
        if let Some(jh) = self.accept_thread.take() {
            let _ = jh.join();
        }
    }
}

enum TcpStoreRole {
    Master {
        server: TcpServerHandle,
    },
    Client {
        target: SocketAddr,
        pool: Mutex<Vec<TcpStream>>,
    },
}

/// Pure-Rust TCP coordinator key-value store mirroring `torch.distributed.TCPStore`.
///
/// When created with `is_master = true`, binds a `TcpListener` (supporting `port == 0` for
/// OS-assigned ephemeral ports discoverable via [`TCPStore::port`]) and runs a background
/// multi-client RPC server that shuts down cleanly on [`Drop`] without leaking threads.
pub struct TCPStore {
    host: String,
    port: u16,
    world_size: Option<usize>,
    timeout_ms: u64,
    role: TcpStoreRole,
}

impl fmt::Debug for TCPStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TCPStore")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("world_size", &self.world_size)
            .field("is_master", &self.is_master())
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

fn resolve_store_addr(host: &str, port: u16) -> FireResult<SocketAddr> {
    let addrs: Vec<SocketAddr> = (host, port)
        .to_socket_addrs()
        .map_err(|e| FireError::IoError(format!("TCPStore failed to resolve {host}:{port}: {e}")))?
        .collect();
    if let Some(&v4) = addrs.iter().find(|a| a.is_ipv4()) {
        return Ok(v4);
    }
    addrs.into_iter().next().ok_or_else(|| {
        FireError::IoError(format!(
            "TCPStore resolved no socket addresses for {host}:{port}"
        ))
    })
}

fn wakeup_addr_for(bound: SocketAddr) -> SocketAddr {
    let ip = match bound.ip() {
        IpAddr::V4(v4) if v4.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v6) if v6.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    };
    SocketAddr::new(ip, bound.port())
}

fn connect_store_stream(target: SocketAddr, timeout_ms: u64) -> FireResult<TcpStream> {
    let deadline = checked_deadline(timeout_ms);
    loop {
        let attempt_timeout = match deadline {
            Some(d) => {
                let rem = d.saturating_duration_since(Instant::now());
                rem.clamp(Duration::from_millis(50), Duration::from_secs(2))
            }
            None => Duration::from_secs(2),
        };
        match TcpStream::connect_timeout(&target, attempt_timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_nonblocking(false);
                return Ok(stream);
            }
            Err(e) => {
                if let Some(d) = deadline {
                    let now = Instant::now();
                    if now >= d {
                        return Err(FireError::BackendError(format!(
                            "TCPStore failed to connect to {target} within {timeout_ms}ms: {e}"
                        )));
                    }
                    let sleep_rem = d.saturating_duration_since(now);
                    thread::sleep(Duration::from_millis(CONNECT_RETRY_SLEEP_MS).min(sleep_rem));
                } else {
                    thread::sleep(Duration::from_millis(CONNECT_RETRY_SLEEP_MS));
                }
            }
        }
    }
}

fn connect_store_stream_once(target: SocketAddr, timeout_ms: u64) -> FireResult<TcpStream> {
    let attempt_timeout =
        Duration::from_millis(timeout_ms.clamp(50, STALE_POOL_RECONNECT_TIMEOUT_MS));
    match TcpStream::connect_timeout(&target, attempt_timeout) {
        Ok(stream) => {
            let _ = stream.set_nodelay(true);
            let _ = stream.set_nonblocking(false);
            Ok(stream)
        }
        Err(e) => Err(FireError::BackendError(format!(
            "TCPStore failed to reconnect to {target} within {}ms: {e}",
            attempt_timeout.as_millis()
        ))),
    }
}

/// Returns `true` for fast, non-blocking, idempotent RPC ops that are safe to retry once on a
/// fresh socket if a pooled connection was closed by the peer after sending the request.
///
/// Mutating ops (`OP_ADD`, `OP_DELETE`) must never be replayed after sending, and blocking wait
/// ops (`OP_GET`, `OP_WAIT`) must not auto-reconnect on post-send EOF/reset so server shutdown
/// never stalls a blocked client retrying against a closed listener.
#[inline]
fn is_retryable_after_write_rpc_op(op: u8) -> bool {
    matches!(
        op,
        OP_SET | OP_TRY_GET | OP_CHECK | OP_NUM_KEYS | OP_NUM_KEYS_PREFIX
    )
}

fn write_rpc_frame(stream: &mut TcpStream, code: u8, payload: &[u8]) -> std::io::Result<()> {
    let len = u32::try_from(payload.len()).map_err(|_| {
        std::io::Error::new(
            ErrorKind::InvalidInput,
            "TCPStore RPC frame exceeds u32 length",
        )
    })?;
    if len > MAX_STORE_FRAME_BYTES {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "TCPStore RPC frame exceeds maximum safety size",
        ));
    }
    let mut header = [0u8; 5];
    header[0] = code;
    header[1..5].copy_from_slice(&len.to_le_bytes());
    stream.write_all(&header)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()
}

fn read_rpc_frame(stream: &mut TcpStream) -> std::io::Result<(u8, Vec<u8>)> {
    let mut header = [0u8; 5];
    stream.read_exact(&mut header)?;
    let code = header[0];
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]);
    if len > MAX_STORE_FRAME_BYTES {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            format!("TCPStore RPC frame length {len} exceeds safety limit"),
        ));
    }
    let mut payload = vec![0u8; len as usize];
    if len > 0 {
        stream.read_exact(&mut payload)?;
    }
    Ok((code, payload))
}

fn encode_len_prefixed_str(buf: &mut Vec<u8>, s: &str) -> FireResult<()> {
    let bytes = s.as_bytes();
    let len = u32::try_from(bytes.len())
        .map_err(|_| FireError::InvalidArgument("TCPStore key exceeds u32 length".into()))?;
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(bytes);
    Ok(())
}

fn decode_len_prefixed_str<'a>(buf: &'a [u8], pos: &mut usize) -> FireResult<&'a str> {
    let end_len = pos
        .checked_add(4)
        .ok_or_else(|| FireError::InvalidArgument("TCPStore RPC offset overflow".into()))?;
    if end_len > buf.len() {
        return Err(FireError::InvalidArgument(
            "Truncated TCPStore RPC string length".into(),
        ));
    }
    let len = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]) as usize;
    *pos = end_len;
    let end_str = pos
        .checked_add(len)
        .ok_or_else(|| FireError::InvalidArgument("TCPStore RPC string length overflow".into()))?;
    if end_str > buf.len() {
        return Err(FireError::InvalidArgument(
            "Truncated TCPStore RPC string bytes".into(),
        ));
    }
    let s = std::str::from_utf8(&buf[*pos..end_str])
        .map_err(|_| FireError::InvalidArgument("Non-UTF8 key in TCPStore RPC".into()))?;
    *pos = end_str;
    Ok(s)
}

fn decode_u64_at(buf: &[u8], pos: &mut usize) -> FireResult<u64> {
    let end = pos
        .checked_add(8)
        .ok_or_else(|| FireError::InvalidArgument("TCPStore RPC offset overflow".into()))?;
    if end > buf.len() {
        return Err(FireError::InvalidArgument(
            "Truncated TCPStore RPC u64 field".into(),
        ));
    }
    let val = u64::from_le_bytes([
        buf[*pos],
        buf[*pos + 1],
        buf[*pos + 2],
        buf[*pos + 3],
        buf[*pos + 4],
        buf[*pos + 5],
        buf[*pos + 6],
        buf[*pos + 7],
    ]);
    *pos = end;
    Ok(val)
}

fn decode_u32_at(buf: &[u8], pos: &mut usize) -> FireResult<u32> {
    let end = pos
        .checked_add(4)
        .ok_or_else(|| FireError::InvalidArgument("TCPStore RPC offset overflow".into()))?;
    if end > buf.len() {
        return Err(FireError::InvalidArgument(
            "Truncated TCPStore RPC u32 field".into(),
        ));
    }
    let val = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos = end;
    Ok(val)
}

fn encode_keys_list(buf: &mut Vec<u8>, keys: &[&str]) -> FireResult<()> {
    let count = u32::try_from(keys.len())
        .map_err(|_| FireError::InvalidArgument("TCPStore key list exceeds u32 length".into()))?;
    buf.extend_from_slice(&count.to_le_bytes());
    for &k in keys {
        encode_len_prefixed_str(buf, k)?;
    }
    Ok(())
}

fn decode_keys_list<'a>(buf: &'a [u8], pos: &mut usize) -> FireResult<Vec<&'a str>> {
    let count = decode_u32_at(buf, pos)? as usize;
    let mut keys = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        keys.push(decode_len_prefixed_str(buf, pos)?);
    }
    Ok(keys)
}

fn handle_rpc_request(state: &TcpServerState, op: u8, payload: &[u8]) -> (u8, Vec<u8>) {
    let mut pos = 0usize;
    match op {
        OP_SET => {
            let key = match decode_len_prefixed_str(payload, &mut pos) {
                Ok(k) => k,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            let val_len = match decode_u32_at(payload, &mut pos) {
                Ok(n) => n as usize,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            let Some(val_end) = pos.checked_add(val_len) else {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore SET value length overflow".to_vec(),
                );
            };
            if val_end != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore SET malformed value length".to_vec(),
                );
            }
            match state.set(key.to_string(), payload[pos..val_end].to_vec()) {
                Ok(()) => (STATUS_OK, Vec::new()),
                Err(FireError::InvalidArgument(msg)) => (STATUS_INVALID_ARG, msg.into_bytes()),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_GET => {
            let timeout_ms = match decode_u64_at(payload, &mut pos) {
                Ok(t) => t,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            let key = match decode_len_prefixed_str(payload, &mut pos) {
                Ok(k) => k,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore GET trailing payload bytes".to_vec(),
                );
            }
            match state.get(key, timeout_ms) {
                Ok(val) => (STATUS_OK, val),
                Err(FireError::BackendError(msg)) => (STATUS_TIMEOUT, msg.into_bytes()),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_TRY_GET => {
            let key = match decode_len_prefixed_str(payload, &mut pos) {
                Ok(k) => k,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore TRY_GET trailing payload bytes".to_vec(),
                );
            }
            match state.try_get(key) {
                Ok(Some(val)) => {
                    let mut out = Vec::with_capacity(1 + val.len());
                    out.push(1u8);
                    out.extend_from_slice(&val);
                    (STATUS_OK, out)
                }
                Ok(None) => (STATUS_OK, vec![0u8]),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_ADD => {
            let amount_u64 = match decode_u64_at(payload, &mut pos) {
                Ok(v) => v,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            let amount = i64::from_le_bytes(amount_u64.to_le_bytes());
            let key = match decode_len_prefixed_str(payload, &mut pos) {
                Ok(k) => k,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore ADD trailing payload bytes".to_vec(),
                );
            }
            match state.add(key, amount) {
                Ok(next) => (STATUS_OK, next.to_le_bytes().to_vec()),
                Err(FireError::InvalidArgument(msg)) => (STATUS_INVALID_ARG, msg.into_bytes()),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_CHECK => {
            let keys = match decode_keys_list(payload, &mut pos) {
                Ok(ks) => ks,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore CHECK trailing payload bytes".to_vec(),
                );
            }
            match state.check(&keys) {
                Ok(found) => (STATUS_OK, vec![u8::from(found)]),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_WAIT => {
            let timeout_ms = match decode_u64_at(payload, &mut pos) {
                Ok(t) => t,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            let keys = match decode_keys_list(payload, &mut pos) {
                Ok(ks) => ks,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore WAIT trailing payload bytes".to_vec(),
                );
            }
            match state.wait(&keys, timeout_ms) {
                Ok(()) => (STATUS_OK, Vec::new()),
                Err(FireError::BackendError(msg)) => (STATUS_TIMEOUT, msg.into_bytes()),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_DELETE => {
            let key = match decode_len_prefixed_str(payload, &mut pos) {
                Ok(k) => k,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore DELETE trailing payload bytes".to_vec(),
                );
            }
            match state.delete_key(key) {
                Ok(removed) => (STATUS_OK, vec![u8::from(removed)]),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_NUM_KEYS => {
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore NUM_KEYS trailing payload bytes".to_vec(),
                );
            }
            match state.num_keys() {
                Ok(n) => (STATUS_OK, (n as u64).to_le_bytes().to_vec()),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        OP_NUM_KEYS_PREFIX => {
            let prefix = match decode_len_prefixed_str(payload, &mut pos) {
                Ok(p) => p,
                Err(e) => return (STATUS_INVALID_ARG, e.to_string().into_bytes()),
            };
            if pos != payload.len() {
                return (
                    STATUS_INVALID_ARG,
                    b"TCPStore NUM_KEYS_PREFIX trailing payload bytes".to_vec(),
                );
            }
            match state.num_keys_with_prefix(prefix) {
                Ok(n) => (STATUS_OK, (n as u64).to_le_bytes().to_vec()),
                Err(e) => (STATUS_BACKEND_ERR, e.to_string().into_bytes()),
            }
        }
        other => (
            STATUS_INVALID_ARG,
            format!("Unknown TCPStore RPC opcode {other}").into_bytes(),
        ),
    }
}

fn read_exact_interruptible(
    stream: &mut TcpStream,
    buf: &mut [u8],
    state: &TcpServerState,
    io_timeout: Duration,
) -> std::io::Result<()> {
    let deadline = checked_deadline_duration(io_timeout);
    let mut offset = 0usize;
    while offset < buf.len() {
        if state.shutdown.load(Ordering::Acquire) {
            return Err(std::io::Error::new(
                ErrorKind::Interrupted,
                "TCPStore server shutting down",
            ));
        }
        match stream.read(&mut buf[offset..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "TCPStore client closed connection mid-frame",
                ));
            }
            Ok(n) => offset += n,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(std::io::Error::new(
                        ErrorKind::TimedOut,
                        "TCPStore server read frame timed out",
                    ));
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn apply_shutdown_write_grace(
    state: &TcpServerState,
    deadline: &mut Option<Instant>,
    shutdown_grace_applied: &mut bool,
) {
    if !*shutdown_grace_applied && state.shutdown.load(Ordering::Acquire) {
        *shutdown_grace_applied = true;
        let grace_deadline =
            Instant::now().checked_add(Duration::from_millis(SHUTDOWN_WRITE_TIMEOUT_MS));
        *deadline = match (*deadline, grace_deadline) {
            (Some(cur), Some(grace)) => Some(cur.min(grace)),
            (None, Some(grace)) => Some(grace),
            (cur, None) => cur,
        };
    }
}

fn write_all_interruptible(
    stream: &mut TcpStream,
    buf: &[u8],
    state: &TcpServerState,
    deadline: &mut Option<Instant>,
    shutdown_grace_applied: &mut bool,
) -> std::io::Result<()> {
    let mut offset = 0usize;
    while offset < buf.len() {
        apply_shutdown_write_grace(state, deadline, shutdown_grace_applied);
        match stream.write(&buf[offset..]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "TCPStore server write returned 0 bytes",
                ));
            }
            Ok(n) => offset += n,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                apply_shutdown_write_grace(state, deadline, shutdown_grace_applied);
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return Err(std::io::Error::new(
                        ErrorKind::TimedOut,
                        "TCPStore server write frame timed out",
                    ));
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_rpc_frame_interruptible(
    stream: &mut TcpStream,
    code: u8,
    payload: &[u8],
    state: &TcpServerState,
    io_timeout: Duration,
) -> std::io::Result<()> {
    let len = u32::try_from(payload.len()).map_err(|_| {
        std::io::Error::new(
            ErrorKind::InvalidInput,
            "TCPStore RPC frame exceeds u32 length",
        )
    })?;
    if len > MAX_STORE_FRAME_BYTES {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "TCPStore RPC frame exceeds maximum safety size",
        ));
    }
    let mut header = [0u8; 5];
    header[0] = code;
    header[1..5].copy_from_slice(&len.to_le_bytes());
    let mut deadline = checked_deadline_duration(io_timeout);
    let mut shutdown_grace_applied = false;
    write_all_interruptible(
        stream,
        &header,
        state,
        &mut deadline,
        &mut shutdown_grace_applied,
    )?;
    if !payload.is_empty() {
        write_all_interruptible(
            stream,
            payload,
            state,
            &mut deadline,
            &mut shutdown_grace_applied,
        )?;
    }
    stream.flush()
}

fn serve_client_connection(
    mut stream: TcpStream,
    state: Arc<TcpServerState>,
    io_timeout: Duration,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_nonblocking(false);
    let idle_timeout = Duration::from_millis(SERVER_IDLE_POLL_MS);
    if stream.set_read_timeout(Some(idle_timeout)).is_err()
        || stream.set_write_timeout(Some(idle_timeout)).is_err()
    {
        return;
    }

    loop {
        if state.shutdown.load(Ordering::Acquire) {
            break;
        }
        // Read byte 0 under the short idle timeout so shutdown checks never split a frame.
        let mut op_byte = [0u8; 1];
        match stream.read(&mut op_byte) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(_) => break,
        }

        let mut len_buf = [0u8; 4];
        if read_exact_interruptible(&mut stream, &mut len_buf, &state, io_timeout).is_err() {
            break;
        }
        let len = u32::from_le_bytes(len_buf);
        if len > MAX_STORE_FRAME_BYTES {
            let _ = write_rpc_frame_interruptible(
                &mut stream,
                STATUS_INVALID_ARG,
                b"TCPStore RPC frame exceeds maximum safety size",
                &state,
                io_timeout,
            );
            break;
        }
        let mut payload = vec![0u8; len as usize];
        if len > 0
            && read_exact_interruptible(&mut stream, &mut payload, &state, io_timeout).is_err()
        {
            break;
        }

        let (status, resp) = handle_rpc_request(&state, op_byte[0], &payload);
        let send_res = if resp.len() > MAX_STORE_FRAME_BYTES as usize {
            write_rpc_frame_interruptible(
                &mut stream,
                STATUS_BACKEND_ERR,
                b"TCPStore RPC response exceeds maximum safety frame size",
                &state,
                io_timeout,
            )
        } else {
            write_rpc_frame_interruptible(&mut stream, status, &resp, &state, io_timeout)
        };
        if send_res.is_err() || state.shutdown.load(Ordering::Acquire) {
            break;
        }
    }
}

struct ActiveConnGuard(Arc<AtomicUsize>);

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn run_accept_loop(listener: TcpListener, state: Arc<TcpServerState>, io_timeout: Duration) {
    let _ = listener.set_nonblocking(true);
    let active_conns = Arc::new(AtomicUsize::new(0));
    let mut workers: Vec<thread::JoinHandle<()>> = Vec::new();
    loop {
        if state.shutdown.load(Ordering::Acquire) {
            break;
        }
        match listener.accept() {
            Ok((mut stream, _addr)) => {
                if state.shutdown.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                // Reap finished worker handles so long-running servers stay bounded.
                let mut active = Vec::with_capacity(workers.len());
                for jh in workers.drain(..) {
                    if jh.is_finished() {
                        let _ = jh.join();
                    } else {
                        active.push(jh);
                    }
                }
                workers = active;

                let acquired = {
                    let mut cur = active_conns.load(Ordering::Acquire);
                    loop {
                        if cur >= MAX_ACTIVE_CONNECTIONS {
                            break false;
                        }
                        match active_conns.compare_exchange_weak(
                            cur,
                            cur + 1,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => break true,
                            Err(actual) => cur = actual,
                        }
                    }
                };
                if !acquired {
                    let _ = stream.set_nonblocking(false);
                    let _ =
                        stream.set_write_timeout(Some(Duration::from_millis(SERVER_IDLE_POLL_MS)));
                    let _ = write_rpc_frame(
                        &mut stream,
                        STATUS_BACKEND_ERR,
                        b"TCPStore server reached maximum active connection limit",
                    );
                    drop(stream);
                    continue;
                }

                let conn_guard = ActiveConnGuard(Arc::clone(&active_conns));
                let st = Arc::clone(&state);
                match thread::Builder::new()
                    .name("fire-tcpstore-worker".into())
                    .spawn(move || {
                        let _conn_guard = conn_guard;
                        serve_client_connection(stream, st, io_timeout);
                    }) {
                    Ok(jh) => workers.push(jh),
                    Err(_) => {
                        // Closure (holding `conn_guard` and `stream`) was dropped by `Builder::spawn`,
                        // decrementing `active_conns` and closing the client socket cleanly.
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if state.shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(ACCEPT_POLL_SLEEP_MS));
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => {
                if state.shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(ACCEPT_POLL_SLEEP_MS));
            }
        }
    }
    drop(listener);
    for jh in workers {
        let _ = jh.join();
    }
}

impl TCPStore {
    /// Creates a [`TCPStore`] server (`is_master = true`) or client (`is_master = false`).
    ///
    /// When `is_master == true`, `port == 0` binds an OS-assigned ephemeral port retrievable via
    /// [`TCPStore::port`]. When `is_master == false`, `port` must be non-zero and the client
    /// connects with retries until `timeout_ms` expires.
    pub fn new(
        host: &str,
        port: u16,
        world_size: Option<usize>,
        is_master: bool,
        timeout_ms: u64,
    ) -> FireResult<Self> {
        if host.trim().is_empty() {
            return Err(FireError::InvalidArgument(
                "TCPStore::new requires a non-empty host".into(),
            ));
        }
        if world_size == Some(0) {
            return Err(FireError::InvalidArgument(
                "TCPStore::new requires world_size >= 1 when specified".into(),
            ));
        }
        let normalized_host = normalize_host(host);
        if is_master {
            let bind_addr = resolve_store_addr(&normalized_host, port)?;
            let listener = TcpListener::bind(bind_addr).map_err(|e| {
                FireError::IoError(format!(
                    "TCPStore master failed to bind {normalized_host}:{port}: {e}"
                ))
            })?;
            let bound_addr = listener.local_addr().map_err(|e| {
                FireError::IoError(format!("TCPStore failed to query bound local_addr: {e}"))
            })?;
            listener.set_nonblocking(true).map_err(|e| {
                FireError::IoError(format!(
                    "TCPStore master failed to set nonblocking accept listener: {e}"
                ))
            })?;
            let actual_port = bound_addr.port();
            let wakeup_addr = wakeup_addr_for(bound_addr);
            let state = Arc::new(TcpServerState::new());
            let io_timeout =
                Duration::from_millis(timeout_ms.clamp(5_000, MAX_SOCKET_IO_TIMEOUT_MS));
            let st_clone = Arc::clone(&state);
            let accept_thread = thread::Builder::new()
                .name("fire-tcpstore-accept".into())
                .spawn(move || {
                    run_accept_loop(listener, st_clone, io_timeout);
                })
                .map_err(|e| {
                    FireError::IoError(format!(
                        "TCPStore master failed to spawn accept thread: {e}"
                    ))
                })?;
            Ok(Self {
                host: normalized_host,
                port: actual_port,
                world_size,
                timeout_ms,
                role: TcpStoreRole::Master {
                    server: TcpServerHandle {
                        state,
                        wakeup_addr,
                        accept_thread: Some(accept_thread),
                    },
                },
            })
        } else {
            if port == 0 {
                return Err(FireError::InvalidArgument(
                    "TCPStore::new client requires port > 0".into(),
                ));
            }
            let target = resolve_store_addr(&normalized_host, port)?;
            let initial_stream = connect_store_stream(target, timeout_ms)?;
            Ok(Self {
                host: normalized_host,
                port,
                world_size,
                timeout_ms,
                role: TcpStoreRole::Client {
                    target,
                    pool: Mutex::new(vec![initial_stream]),
                },
            })
        }
    }

    /// Returns the normalized host name or IP address for this store.
    #[inline]
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Returns the active TCP port (the OS-assigned ephemeral port when master bound `port == 0`).
    #[inline]
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Returns the optional world size metadata passed to [`TCPStore::new`].
    #[inline]
    pub fn world_size(&self) -> Option<usize> {
        self.world_size
    }

    /// Returns `true` if this handle owns the coordinator TCP server.
    #[inline]
    pub fn is_master(&self) -> bool {
        matches!(self.role, TcpStoreRole::Master { .. })
    }

    /// Returns the default blocking `get` timeout in milliseconds.
    #[inline]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    #[inline]
    fn io_timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms.clamp(1_000, MAX_SOCKET_IO_TIMEOUT_MS))
    }

    #[inline]
    fn blocking_sock_timeout(timeout_ms: u64) -> Option<Duration> {
        if timeout_ms > MAX_SOCKET_IO_TIMEOUT_MS || checked_deadline(timeout_ms).is_none() {
            // Effectively unbounded or beyond platform `setsockopt` range: wait for the server's
            // structured `STATUS_TIMEOUT` / shutdown reply instead of hitting OS socket timeout caps.
            None
        } else {
            Some(Duration::from_millis(
                timeout_ms
                    .saturating_add(5_000)
                    .clamp(500, MAX_SOCKET_IO_TIMEOUT_MS),
            ))
        }
    }

    fn client_rpc(
        &self,
        op: u8,
        payload: &[u8],
        read_timeout: Option<Duration>,
    ) -> FireResult<Vec<u8>> {
        let TcpStoreRole::Client { target, pool } = &self.role else {
            return Err(FireError::BackendError(
                "Internal error: client_rpc called on master TCPStore".into(),
            ));
        };
        let write_timeout = self.io_timeout();

        let popped = {
            let mut guard = pool.lock().map_err(|_| {
                FireError::BackendError("TCPStore client pool mutex poisoned".into())
            })?;
            guard.pop()
        };

        let mut reused = popped.is_some();
        let mut stream = match popped {
            Some(s) => s,
            None => {
                connect_store_stream(*target, self.timeout_ms.min(CLIENT_RPC_CONNECT_TIMEOUT_MS))?
            }
        };

        loop {
            let mut wrote_request = false;
            let io_res = (|| -> std::io::Result<(u8, Vec<u8>)> {
                stream.set_write_timeout(Some(write_timeout))?;
                stream.set_read_timeout(read_timeout)?;
                write_rpc_frame(&mut stream, op, payload)?;
                wrote_request = true;
                read_rpc_frame(&mut stream)
            })();

            match io_res {
                Ok((status, resp)) => {
                    if status != STATUS_BACKEND_ERR {
                        if let Ok(mut guard) = pool.lock() {
                            if guard.len() < MAX_CLIENT_POOL_SIZE {
                                guard.push(stream);
                            }
                        }
                    }
                    return match status {
                        STATUS_OK => Ok(resp),
                        STATUS_TIMEOUT => Err(FireError::BackendError(
                            String::from_utf8_lossy(&resp).into_owned(),
                        )),
                        STATUS_INVALID_ARG => Err(FireError::InvalidArgument(
                            String::from_utf8_lossy(&resp).into_owned(),
                        )),
                        _ => Err(FireError::BackendError(
                            String::from_utf8_lossy(&resp).into_owned(),
                        )),
                    };
                }
                Err(e)
                    if reused
                        && (!wrote_request || is_retryable_after_write_rpc_op(op))
                        && matches!(
                            e.kind(),
                            ErrorKind::UnexpectedEof
                                | ErrorKind::BrokenPipe
                                | ErrorKind::ConnectionReset
                                | ErrorKind::ConnectionAborted
                        ) =>
                {
                    // Transparently reconnect once (with a short bounded single attempt) if an
                    // idle pooled socket was closed by the peer, never replaying non-idempotent
                    // mutations (`OP_ADD`, `OP_DELETE`) or blocking wait ops (`OP_GET`, `OP_WAIT`)
                    // after sending.
                    reused = false;
                    stream = connect_store_stream_once(
                        *target,
                        self.timeout_ms.min(STALE_POOL_RECONNECT_TIMEOUT_MS),
                    )?;
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::InvalidInput => {
                    return Err(FireError::InvalidArgument(format!(
                        "TCPStore RPC (op={op}) invalid request: {e}"
                    )));
                }
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                    return Err(FireError::BackendError(format!(
                        "TCPStore RPC (op={op}) timed out waiting for response from {target}: {e}"
                    )));
                }
                Err(e) => {
                    return Err(FireError::BackendError(format!(
                        "TCPStore RPC (op={op}) failed talking to {target}: {e}"
                    )));
                }
            }
        }
    }
}

impl DistStore for TCPStore {
    fn set(&self, key: &str, value: &[u8]) -> FireResult<()> {
        if value.len() > MAX_STORE_VALUE_BYTES {
            return Err(FireError::InvalidArgument(format!(
                "TCPStore::set value length {} exceeds maximum allowed size {MAX_STORE_VALUE_BYTES}",
                value.len()
            )));
        }
        match &self.role {
            TcpStoreRole::Master { server } => server.state.set(key.to_string(), value.to_vec()),
            TcpStoreRole::Client { .. } => {
                let val_len = u32::try_from(value.len()).map_err(|_| {
                    FireError::InvalidArgument("TCPStore value exceeds u32 length".into())
                })?;
                let mut payload = Vec::with_capacity(8 + key.len() + value.len());
                encode_len_prefixed_str(&mut payload, key)?;
                payload.extend_from_slice(&val_len.to_le_bytes());
                payload.extend_from_slice(value);
                let io_timeout = self.io_timeout();
                let _ = self.client_rpc(OP_SET, &payload, Some(io_timeout))?;
                Ok(())
            }
        }
    }

    fn get(&self, key: &str) -> FireResult<Vec<u8>> {
        match &self.role {
            TcpStoreRole::Master { server } => server.state.get(key, self.timeout_ms),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::with_capacity(12 + key.len());
                payload.extend_from_slice(&self.timeout_ms.to_le_bytes());
                encode_len_prefixed_str(&mut payload, key)?;
                let sock_timeout = Self::blocking_sock_timeout(self.timeout_ms);
                self.client_rpc(OP_GET, &payload, sock_timeout)
            }
        }
    }

    fn try_get(&self, key: &str) -> FireResult<Option<Vec<u8>>> {
        match &self.role {
            TcpStoreRole::Master { server } => server.state.try_get(key),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::with_capacity(4 + key.len());
                encode_len_prefixed_str(&mut payload, key)?;
                let io_timeout = self.io_timeout();
                let resp = self.client_rpc(OP_TRY_GET, &payload, Some(io_timeout))?;
                match resp.as_slice() {
                    [0] => Ok(None),
                    [1, rest @ ..] => Ok(Some(rest.to_vec())),
                    _ => Err(FireError::BackendError(
                        "TCPStore TRY_GET received malformed response".into(),
                    )),
                }
            }
        }
    }

    fn add(&self, key: &str, amount: i64) -> FireResult<i64> {
        match &self.role {
            TcpStoreRole::Master { server } => server.state.add(key, amount),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::with_capacity(12 + key.len());
                payload.extend_from_slice(&amount.to_le_bytes());
                encode_len_prefixed_str(&mut payload, key)?;
                let io_timeout = self.io_timeout();
                let resp = self.client_rpc(OP_ADD, &payload, Some(io_timeout))?;
                if resp.len() != 8 {
                    return Err(FireError::BackendError(
                        "TCPStore ADD received malformed i64 response".into(),
                    ));
                }
                Ok(i64::from_le_bytes([
                    resp[0], resp[1], resp[2], resp[3], resp[4], resp[5], resp[6], resp[7],
                ]))
            }
        }
    }

    fn check(&self, keys: &[&str]) -> FireResult<bool> {
        match &self.role {
            TcpStoreRole::Master { server } => server.state.check(keys),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::new();
                encode_keys_list(&mut payload, keys)?;
                let io_timeout = self.io_timeout();
                let resp = self.client_rpc(OP_CHECK, &payload, Some(io_timeout))?;
                match resp.as_slice() {
                    [0] => Ok(false),
                    [1] => Ok(true),
                    _ => Err(FireError::BackendError(
                        "TCPStore CHECK received malformed bool response".into(),
                    )),
                }
            }
        }
    }

    fn wait(&self, keys: &[&str], timeout_ms: u64) -> FireResult<()> {
        if keys.is_empty() {
            return Ok(());
        }
        match &self.role {
            TcpStoreRole::Master { server } => server.state.wait(keys, timeout_ms),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::new();
                payload.extend_from_slice(&timeout_ms.to_le_bytes());
                encode_keys_list(&mut payload, keys)?;
                let sock_timeout = Self::blocking_sock_timeout(timeout_ms);
                let _ = self.client_rpc(OP_WAIT, &payload, sock_timeout)?;
                Ok(())
            }
        }
    }

    fn delete_key(&self, key: &str) -> FireResult<bool> {
        match &self.role {
            TcpStoreRole::Master { server } => server.state.delete_key(key),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::with_capacity(4 + key.len());
                encode_len_prefixed_str(&mut payload, key)?;
                let io_timeout = self.io_timeout();
                let resp = self.client_rpc(OP_DELETE, &payload, Some(io_timeout))?;
                match resp.as_slice() {
                    [0] => Ok(false),
                    [1] => Ok(true),
                    _ => Err(FireError::BackendError(
                        "TCPStore DELETE received malformed bool response".into(),
                    )),
                }
            }
        }
    }

    fn num_keys(&self) -> FireResult<usize> {
        match &self.role {
            TcpStoreRole::Master { server } => server.state.num_keys(),
            TcpStoreRole::Client { .. } => {
                let io_timeout = self.io_timeout();
                let resp = self.client_rpc(OP_NUM_KEYS, &[], Some(io_timeout))?;
                if resp.len() != 8 {
                    return Err(FireError::BackendError(
                        "TCPStore NUM_KEYS received malformed u64 response".into(),
                    ));
                }
                let n = u64::from_le_bytes([
                    resp[0], resp[1], resp[2], resp[3], resp[4], resp[5], resp[6], resp[7],
                ]);
                usize::try_from(n).map_err(|_| {
                    FireError::BackendError("TCPStore NUM_KEYS count overflows usize".into())
                })
            }
        }
    }

    fn num_keys_with_prefix(&self, prefix: &str) -> FireResult<usize> {
        if prefix.is_empty() {
            return self.num_keys();
        }
        match &self.role {
            TcpStoreRole::Master { server } => server.state.num_keys_with_prefix(prefix),
            TcpStoreRole::Client { .. } => {
                let mut payload = Vec::with_capacity(4 + prefix.len());
                encode_len_prefixed_str(&mut payload, prefix)?;
                let io_timeout = self.io_timeout();
                let resp = self.client_rpc(OP_NUM_KEYS_PREFIX, &payload, Some(io_timeout))?;
                if resp.len() != 8 {
                    return Err(FireError::BackendError(
                        "TCPStore NUM_KEYS_PREFIX received malformed u64 response".into(),
                    ));
                }
                let n = u64::from_le_bytes([
                    resp[0], resp[1], resp[2], resp[3], resp[4], resp[5], resp[6], resp[7],
                ]);
                usize::try_from(n).map_err(|_| {
                    FireError::BackendError("TCPStore NUM_KEYS_PREFIX count overflows usize".into())
                })
            }
        }
    }
}

// ============================================================================
// PrefixStore
// ============================================================================

/// Key-namespacing store wrapper mirroring `torch.distributed.PrefixStore`.
///
/// Trailing `'/'` characters are trimmed from `prefix` on construction. When non-empty, every key
/// passed to `PrefixStore` is forwarded to the underlying store as `format!("{prefix}/{key}")`;
/// when empty, keys pass through unchanged without adding a leading `'/'`.
#[derive(Clone)]
pub struct PrefixStore {
    prefix: String,
    store: Arc<dyn DistStore>,
}

impl fmt::Debug for PrefixStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrefixStore")
            .field("prefix", &self.prefix)
            .finish()
    }
}

impl PrefixStore {
    /// Wraps `store` so every key is prefixed with `"{normalized_prefix}/"` (or passed through
    /// unchanged when `prefix` is empty or consists only of `'/'`).
    pub fn new(prefix: impl Into<String>, store: Arc<dyn DistStore>) -> Self {
        let normalized = prefix.into().trim_end_matches('/').to_string();
        Self {
            prefix: normalized,
            store,
        }
    }

    /// Returns the normalized namespace prefix string (with trailing `'/'` trimmed).
    #[inline]
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Returns a reference to the wrapped underlying store.
    #[inline]
    pub fn underlying_store(&self) -> &Arc<dyn DistStore> {
        &self.store
    }

    #[inline]
    fn prefixed(&self, key: &str) -> String {
        if self.prefix.is_empty() {
            key.to_string()
        } else {
            format!("{}/{key}", self.prefix)
        }
    }
}

impl DistStore for PrefixStore {
    fn set(&self, key: &str, value: &[u8]) -> FireResult<()> {
        self.store.set(&self.prefixed(key), value)
    }

    fn get(&self, key: &str) -> FireResult<Vec<u8>> {
        self.store.get(&self.prefixed(key))
    }

    fn try_get(&self, key: &str) -> FireResult<Option<Vec<u8>>> {
        self.store.try_get(&self.prefixed(key))
    }

    fn add(&self, key: &str, amount: i64) -> FireResult<i64> {
        self.store.add(&self.prefixed(key), amount)
    }

    fn check(&self, keys: &[&str]) -> FireResult<bool> {
        let owned: Vec<String> = keys.iter().map(|k| self.prefixed(k)).collect();
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        self.store.check(&refs)
    }

    fn wait(&self, keys: &[&str], timeout_ms: u64) -> FireResult<()> {
        let owned: Vec<String> = keys.iter().map(|k| self.prefixed(k)).collect();
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        self.store.wait(&refs, timeout_ms)
    }

    fn delete_key(&self, key: &str) -> FireResult<bool> {
        self.store.delete_key(&self.prefixed(key))
    }

    fn num_keys(&self) -> FireResult<usize> {
        if self.prefix.is_empty() {
            self.store.num_keys()
        } else {
            self.store
                .num_keys_with_prefix(&format!("{}/", self.prefix))
        }
    }

    fn num_keys_with_prefix(&self, prefix: &str) -> FireResult<usize> {
        if self.prefix.is_empty() {
            self.store.num_keys_with_prefix(prefix)
        } else {
            self.store
                .num_keys_with_prefix(&format!("{}/{prefix}", self.prefix))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    use fire_types::FireError;

    use super::{DistStore, FileStore, InMemoryStore, PrefixStore, TCPStore};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let dir = std::env::temp_dir().join(format!("fire_dist_store_{label}_{pid}_{id}"));
            let _ = fs::remove_dir_all(&dir);
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn in_memory_store_basic_blocking_and_prefix() {
        let store = Arc::new(InMemoryStore::with_timeout_ms(2_000));
        assert_eq!(store.num_keys().unwrap(), 0);
        assert_eq!(store.try_get("missing").unwrap(), None);
        assert!(!store.check(&["a"]).unwrap());
        assert!(store.check(&[]).unwrap());

        // Atomic add from absent key + negative decrement + invalid non-integer error.
        assert_eq!(store.add("counter", 10).unwrap(), 10);
        assert_eq!(store.get("counter").unwrap(), b"10");
        assert_eq!(store.add("counter", -3).unwrap(), 7);
        store.set("not_int", b"hello").unwrap();
        assert!(matches!(
            store.add("not_int", 1),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(store.get("not_int").unwrap(), b"hello");

        // Blocking get + wait across threads.
        let s_writer = Arc::clone(&store);
        let writer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            s_writer.set("delayed_a", b"alpha").unwrap();
            thread::sleep(Duration::from_millis(20));
            s_writer.set("delayed_b", b"").unwrap();
        });
        assert_eq!(store.get("delayed_a").unwrap(), b"alpha");
        store.wait(&["delayed_a", "delayed_b"], 2_000).unwrap();
        assert_eq!(store.get("delayed_b").unwrap(), b"");
        writer.join().unwrap();

        // Timeout returns BackendError.
        let short = InMemoryStore::with_timeout_ms(40);
        assert!(matches!(
            short.get("never_arrives"),
            Err(FireError::BackendError(_))
        ));
        assert!(matches!(
            short.wait(&["never_arrives"], 40),
            Err(FireError::BackendError(_))
        ));

        // PrefixStore isolation and key forwarding.
        let pfx = PrefixStore::new("worker0", store.clone());
        pfx.set("rank", b"0").unwrap();
        assert_eq!(store.get("worker0/rank").unwrap(), b"0");
        assert_eq!(pfx.add("rank", 5).unwrap(), 5);
        assert_eq!(pfx.get("rank").unwrap(), b"5");
        assert!(pfx.check(&["rank"]).unwrap());
        assert!(pfx.delete_key("rank").unwrap());
        assert!(!pfx.delete_key("rank").unwrap());
    }

    #[test]
    fn file_store_concurrent_threads_special_keys_and_prefix() {
        let tmp = TempDirGuard::new("filestore");
        let base_path = tmp.0.clone();

        // Simulate multiple processes by creating independent `FileStore` handles to the same dir.
        let fs_main = Arc::new(FileStore::with_timeout_ms(&base_path, 3_000).unwrap());
        assert_eq!(fs_main.num_keys().unwrap(), 0);

        // Special keys: empty key, slash/colon/unicode, and very long key (> 80 bytes).
        let long_key = "long_key_".repeat(20);
        fs_main.set("", b"empty_key_val").unwrap();
        fs_main.set("a/b:c*d?e", b"special").unwrap();
        fs_main.set(&long_key, b"long_val").unwrap();
        assert_eq!(fs_main.get("").unwrap(), b"empty_key_val");
        assert_eq!(fs_main.get("a/b:c*d?e").unwrap(), b"special");
        assert_eq!(fs_main.get(&long_key).unwrap(), b"long_val");
        assert_eq!(fs_main.num_keys().unwrap(), 3);

        // 4 concurrent workers with separate FileStore instances performing atomic `add` & blocking `get`.
        let start = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let dir = base_path.clone();
            let bar = Arc::clone(&start);
            handles.push(thread::spawn(move || {
                let store = FileStore::with_timeout_ms(&dir, 5_000).unwrap();
                bar.wait();
                for _ in 0..15 {
                    let _ = store.add("shared_counter", 1).unwrap();
                }
                store
                    .set(&format!("ready_{tid}"), format!("ok_{tid}").as_bytes())
                    .unwrap();
                store
                    .wait(&["ready_0", "ready_1", "ready_2", "ready_3"], 5_000)
                    .unwrap();
                store.get("final_go").unwrap()
            }));
        }

        // Wait until all 4 workers published their ready keys, then release them.
        fs_main
            .wait(&["ready_0", "ready_1", "ready_2", "ready_3"], 5_000)
            .unwrap();
        fs_main.set("final_go", b"released").unwrap();

        for h in handles {
            assert_eq!(h.join().unwrap(), b"released");
        }
        assert_eq!(fs_main.get("shared_counter").unwrap(), b"60");
        assert!(fs_main.delete_key("final_go").unwrap());
        assert!(!fs_main.delete_key("final_go").unwrap());

        // Timeout check on missing key.
        let fast_fs = FileStore::with_timeout_ms(&base_path, 40).unwrap();
        assert!(matches!(
            fast_fs.get("does_not_exist"),
            Err(FireError::BackendError(_))
        ));

        // PrefixStore wrapping FileStore.
        let pfx = PrefixStore::new("exp1", fs_main.clone());
        pfx.set("ckpt", b"step_100").unwrap();
        assert_eq!(fs_main.get("exp1/ckpt").unwrap(), b"step_100");
        assert!(pfx.delete_key("ckpt").unwrap());
    }

    #[test]
    fn tcp_store_master_and_four_concurrent_clients_blocking_add_delete_prefix() {
        let master = Arc::new(TCPStore::new("127.0.0.1", 0, Some(4), true, 5_000).unwrap());
        let port = master.port();
        assert!(port > 0);
        assert!(master.is_master());
        assert_eq!(master.world_size(), Some(4));

        let start = Arc::new(Barrier::new(4));
        let mut workers = Vec::with_capacity(4);
        for rank in 0..4usize {
            let bar = Arc::clone(&start);
            workers.push(thread::spawn(move || {
                let client =
                    Arc::new(TCPStore::new("127.0.0.1", port, Some(4), false, 5_000).unwrap());
                assert!(!client.is_master());
                assert_eq!(client.port(), port);
                bar.wait();

                // Concurrent atomic increments across 4 TCP clients.
                for _ in 0..25 {
                    let _ = client.add("global_steps", 1).unwrap();
                }

                // Publish per-rank payload and empty payload.
                client
                    .set(
                        &format!("rank_{rank}"),
                        format!("payload_{rank}").as_bytes(),
                    )
                    .unwrap();
                if rank == 0 {
                    client.set("empty_blob", b"").unwrap();
                }

                // Blocking wait for all ranks.
                client
                    .wait(
                        &["rank_0", "rank_1", "rank_2", "rank_3", "empty_blob"],
                        5_000,
                    )
                    .unwrap();
                assert!(client.check(&["rank_0", "rank_3"]).unwrap());
                assert_eq!(client.get("empty_blob").unwrap(), b"");

                // Blocking get waiting for master release key.
                let release = client.get("master_release").unwrap();
                assert_eq!(release, b"go_all");

                // PrefixStore over TCPStore client.
                let pfx = PrefixStore::new(format!("ns_{rank}"), client.clone());
                pfx.set("val", &[rank as u8, 0xAB, 0xCD]).unwrap();
                assert_eq!(pfx.get("val").unwrap(), vec![rank as u8, 0xAB, 0xCD]);
                assert_eq!(pfx.add("cnt", 3).unwrap(), 3);
                assert_eq!(pfx.add("cnt", 4).unwrap(), 7);
                assert!(pfx.delete_key("cnt").unwrap());
                assert!(!pfx.delete_key("cnt").unwrap());

                // Verify timeout returns BackendError cleanly.
                assert!(matches!(
                    client.wait(&["never_created_key"], 40),
                    Err(FireError::BackendError(_))
                ));

                // Verify non-integer `add` returns InvalidArgument without corrupting value.
                if rank == 1 {
                    assert!(matches!(
                        client.add("rank_0", 1),
                        Err(FireError::InvalidArgument(_))
                    ));
                    assert_eq!(
                        client.try_get("rank_0").unwrap(),
                        Some(b"payload_0".to_vec())
                    );
                }
            }));
        }

        // Master waits for all 4 ranks to publish their keys, then releases them.
        master
            .wait(
                &["rank_0", "rank_1", "rank_2", "rank_3", "empty_blob"],
                5_000,
            )
            .unwrap();
        master.set("master_release", b"go_all").unwrap();

        for w in workers {
            w.join().unwrap();
        }

        assert_eq!(master.get("global_steps").unwrap(), b"100");
        // Keys present: global_steps, rank_0..3, empty_blob, master_release, ns_0..3/val => 11.
        assert_eq!(master.num_keys().unwrap(), 11);
        assert!(master.delete_key("master_release").unwrap());
        assert_eq!(master.num_keys().unwrap(), 10);

        // Verify dropping master shuts down listener & worker threads promptly without hanging.
        let t0 = Instant::now();
        drop(master);
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "TCPStore master Drop took too long: {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn tcp_store_same_client_concurrent_blocking_get_and_set_no_deadlock() {
        let master = TCPStore::new("127.0.0.1", 0, Some(1), true, 3_000).unwrap();
        let port = master.port();
        let shared_client =
            Arc::new(TCPStore::new("127.0.0.1", port, Some(1), false, 3_000).unwrap());

        let reader_client = Arc::clone(&shared_client);
        let reader = thread::spawn(move || reader_client.get("wakeup_key").unwrap());

        thread::sleep(Duration::from_millis(40));
        shared_client.set("wakeup_key", b"awake").unwrap();
        assert_eq!(reader.join().unwrap(), b"awake");
    }

    #[test]
    fn tcp_store_shutdown_wakes_blocked_client_and_large_binary_payload() {
        let master = TCPStore::new("localhost", 0, None, true, 5_000).unwrap();
        let port = master.port();
        let client = Arc::new(TCPStore::new("localhost", port, None, false, 5_000).unwrap());

        // 128 KiB binary payload roundtrip covering multi-segment TCP framing.
        let large: Vec<u8> = (0..(128 * 1024)).map(|i| (i % 251) as u8).collect();
        client.set("large_blob", &large).unwrap();
        assert_eq!(master.get("large_blob").unwrap(), large);
        assert_eq!(client.get("large_blob").unwrap(), large);

        // Validation errors.
        assert!(matches!(
            TCPStore::new("", port, None, false, 100),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            TCPStore::new("127.0.0.1", 0, None, false, 100),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            TCPStore::new("127.0.0.1", 0, Some(0), true, 100),
            Err(FireError::InvalidArgument(_))
        ));

        // Spawn a client blocked in `get` and drop master: both must finish promptly.
        let blocked_client = Arc::clone(&client);
        let waiter = thread::spawn(move || blocked_client.get("never_written_before_shutdown"));
        thread::sleep(Duration::from_millis(40));

        let t0 = Instant::now();
        drop(master);
        let res = waiter.join().unwrap();
        assert!(matches!(res, Err(FireError::BackendError(_))));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "TCPStore shutdown with blocked client took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn u64_max_timeout_does_not_panic_across_all_stores() {
        // 1. InMemoryStore with u64::MAX timeout.
        let mem = Arc::new(InMemoryStore::with_timeout_ms(u64::MAX));
        let mem_w = Arc::clone(&mem);
        let jh = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            mem_w.set("k_mem", b"v_mem").unwrap();
        });
        assert_eq!(mem.get("k_mem").unwrap(), b"v_mem");
        mem.wait(&["k_mem"], u64::MAX).unwrap();
        jh.join().unwrap();

        // 2. FileStore with u64::MAX timeout.
        let tmp = TempDirGuard::new("u64_max");
        let fs_store = Arc::new(FileStore::with_timeout_ms(&tmp.0, u64::MAX).unwrap());
        let fs_w = Arc::clone(&fs_store);
        let jh = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            fs_w.set("k_file", b"v_file").unwrap();
        });
        assert_eq!(fs_store.get("k_file").unwrap(), b"v_file");
        fs_store.wait(&["k_file"], u64::MAX).unwrap();
        jh.join().unwrap();

        // 3. TCPStore master & client with u64::MAX timeout, plus clean shutdown waking blocked client.
        let master = Arc::new(TCPStore::new("127.0.0.1", 0, None, true, u64::MAX).unwrap());
        let port = master.port();
        let client = Arc::new(TCPStore::new("127.0.0.1", port, None, false, u64::MAX).unwrap());
        let master_w = Arc::clone(&master);
        let jh = thread::spawn(move || {
            thread::sleep(Duration::from_millis(20));
            master_w.set("k_tcp", b"v_tcp").unwrap();
        });
        assert_eq!(client.get("k_tcp").unwrap(), b"v_tcp");
        client.wait(&["k_tcp"], u64::MAX).unwrap();
        jh.join().unwrap();

        let blocked = Arc::clone(&client);
        let waiter = thread::spawn(move || blocked.get("never_arrives_u64_max"));
        thread::sleep(Duration::from_millis(30));
        let t0 = Instant::now();
        drop(master);
        assert!(matches!(
            waiter.join().unwrap(),
            Err(FireError::BackendError(_))
        ));
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "TCPStore u64::MAX shutdown took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn prefix_store_num_keys_isolation_normalization_and_nesting_all_backends() {
        let tmp = TempDirGuard::new("prefix_isolation");
        let mem: Arc<dyn DistStore> = Arc::new(InMemoryStore::with_timeout_ms(2_000));
        let fstore: Arc<dyn DistStore> =
            Arc::new(FileStore::with_timeout_ms(&tmp.0, 2_000).unwrap());
        let tcp_master = Arc::new(TCPStore::new("127.0.0.1", 0, None, true, 2_000).unwrap());
        let tcp_client: Arc<dyn DistStore> =
            Arc::new(TCPStore::new("127.0.0.1", tcp_master.port(), None, false, 2_000).unwrap());

        let backends: Vec<(&str, Arc<dyn DistStore>)> = vec![
            ("InMemoryStore", mem),
            ("FileStore", fstore),
            ("TCPStoreClient", tcp_client),
        ];

        for (label, backing) in backends {
            // Root key outside any prefix.
            backing.set("root_key", b"r").unwrap();

            // Trailing slashes trimmed; no double "//".
            let pfx_a = PrefixStore::new("ns_a///", Arc::clone(&backing));
            assert_eq!(pfx_a.prefix(), "ns_a", "{label}");
            let pfx_a_extra = PrefixStore::new("ns_a_extra", Arc::clone(&backing));
            let pfx_b = PrefixStore::new("ns_b/", Arc::clone(&backing));

            // Mix of short keys (<= 32 B) and long hashed keys (> 32 B for FileStore `h_` format).
            let long_key = "very_long_key_exceeding_thirty_two_bytes_cutoff_12345";
            pfx_a.set("short", b"1").unwrap();
            pfx_a.set(long_key, b"2").unwrap();
            pfx_a_extra.set("sibling", b"3").unwrap();
            pfx_b.set("only_b", b"4").unwrap();

            // Verify canonical key paths (no "//").
            assert_eq!(backing.get("ns_a/short").unwrap(), b"1", "{label}");
            assert_eq!(
                backing.get(&format!("ns_a/{long_key}")).unwrap(),
                b"2",
                "{label}"
            );

            // Each PrefixStore counts ONLY keys under its own namespace!
            assert_eq!(pfx_a.num_keys().unwrap(), 2, "{label} ns_a");
            assert_eq!(pfx_a_extra.num_keys().unwrap(), 1, "{label} ns_a_extra");
            assert_eq!(pfx_b.num_keys().unwrap(), 1, "{label} ns_b");
            assert_eq!(backing.num_keys().unwrap(), 5, "{label} total");

            // Nested PrefixStore chaining: outer/inner/*
            let outer = Arc::new(PrefixStore::new("outer/", Arc::clone(&backing)));
            let inner = PrefixStore::new("inner//", outer.clone());
            let inner2 = PrefixStore::new("inner_other", outer.clone());
            outer.set("top", b"t").unwrap();
            inner.set("leaf_short", b"ls").unwrap();
            inner.set(long_key, b"ll").unwrap();
            inner2.set("other", b"o").unwrap();

            assert_eq!(
                backing.get("outer/inner/leaf_short").unwrap(),
                b"ls",
                "{label}"
            );
            assert_eq!(inner.num_keys().unwrap(), 2, "{label} nested inner");
            assert_eq!(inner2.num_keys().unwrap(), 1, "{label} nested inner2");
            assert_eq!(outer.num_keys().unwrap(), 4, "{label} nested outer");

            // Empty prefix (and slash-only prefix) passes key through unchanged (no leading '/').
            let empty_pfx = PrefixStore::new("", Arc::clone(&backing));
            let slash_pfx = PrefixStore::new("///", Arc::clone(&backing));
            assert_eq!(empty_pfx.prefix(), "", "{label}");
            assert_eq!(slash_pfx.prefix(), "", "{label}");
            empty_pfx.set("direct_key", b"dk").unwrap();
            assert_eq!(backing.get("direct_key").unwrap(), b"dk", "{label}");
            assert_eq!(slash_pfx.get("direct_key").unwrap(), b"dk", "{label}");
            assert_eq!(
                empty_pfx.num_keys().unwrap(),
                backing.num_keys().unwrap(),
                "{label} empty prefix num_keys"
            );
        }
        drop(tcp_master);
    }

    #[test]
    fn tcp_store_stalled_half_frame_shutdown_value_cap_trailing_bytes_and_filestore_lock_timeout() {
        use super::{
            read_rpc_frame, write_rpc_frame, MAX_STORE_VALUE_BYTES, OP_NUM_KEYS, STATUS_INVALID_ARG,
        };
        use std::io::Write;
        use std::net::TcpStream;

        // 1. Stalled client sending only 1 byte of a frame must NOT hang `TCPStore::drop()`.
        let master = TCPStore::new("127.0.0.1", 0, None, true, 5_000).unwrap();
        let port = master.port();
        let mut raw_stalled = TcpStream::connect(("127.0.0.1", port)).unwrap();
        raw_stalled.write_all(&[OP_NUM_KEYS]).unwrap();
        raw_stalled.flush().unwrap();

        // 2. Trailing payload bytes on an RPC request must return `STATUS_INVALID_ARG`.
        let mut raw_bad = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write_rpc_frame(&mut raw_bad, OP_NUM_KEYS, &[0xDE, 0xAD]).unwrap();
        let (status, _msg) = read_rpc_frame(&mut raw_bad).unwrap();
        assert_eq!(status, STATUS_INVALID_ARG);
        drop(raw_bad);

        // 3. Oversized value (`MAX_STORE_VALUE_BYTES + 1`) rejected on both master and client.
        let client = TCPStore::new("127.0.0.1", port, None, false, 5_000).unwrap();
        let too_big = vec![0u8; MAX_STORE_VALUE_BYTES + 1];
        assert!(matches!(
            master.set("oversized_m", &too_big),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            client.set("oversized_c", &too_big),
            Err(FireError::InvalidArgument(_))
        ));
        drop(client);

        let t0 = Instant::now();
        drop(master);
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "TCPStore::drop hung on stalled half-frame client: {:?}",
            t0.elapsed()
        );
        drop(raw_stalled);

        // 4. FileStore short timeout must not be clamped to >= 1000ms when lock is held.
        let tmp = TempDirGuard::new("lock_deadline");
        let fs_store = FileStore::with_timeout_ms(&tmp.0, 50).unwrap();
        fs_store.set("contended", b"val").unwrap();
        let (_, lock_path) = fs_store.key_paths("contended");
        fs::write(&lock_path, b"").unwrap();
        let t_lock = Instant::now();
        let err = fs_store
            .get("contended")
            .expect_err("held lock must time out");
        let lock_elapsed = t_lock.elapsed();
        let _ = fs::remove_file(&lock_path);
        assert!(matches!(err, FireError::BackendError(_)));
        assert!(
            lock_elapsed < Duration::from_millis(500),
            "FileStore::get lock wait ignored short 50ms timeout: {lock_elapsed:?}"
        );
    }

    #[test]
    fn tcp_store_u64_max_blocked_pooled_client_exits_promptly_on_shutdown_and_eof() {
        use super::{read_rpc_frame, write_rpc_frame, OP_GET, OP_NUM_KEYS, STATUS_OK};
        use std::net::TcpListener;

        // 1. Pooled clients with `timeout_ms = u64::MAX` blocked in `get` and `wait` must receive
        //    the server's clean `STATUS_TIMEOUT` shutdown reply promptly when master drops, and
        //    subsequent RPCs on the closed/stale pooled socket must also fail fast (never hang).
        let master = TCPStore::new("127.0.0.1", 0, None, true, u64::MAX).unwrap();
        let port = master.port();
        let client_get = Arc::new(TCPStore::new("127.0.0.1", port, None, false, u64::MAX).unwrap());
        let client_wait =
            Arc::new(TCPStore::new("127.0.0.1", port, None, false, u64::MAX).unwrap());

        // Warm up both client pools so the blocking calls reuse pooled connections (`reused = true`).
        client_get.set("warmup", b"ready").unwrap();
        assert_eq!(client_get.get("warmup").unwrap(), b"ready");
        assert_eq!(client_wait.get("warmup").unwrap(), b"ready");

        let c_get = Arc::clone(&client_get);
        let h_get = thread::spawn(move || c_get.get("never_written_get"));
        let c_wait = Arc::clone(&client_wait);
        let h_wait = thread::spawn(move || c_wait.wait(&["never_written_wait"], u64::MAX));
        thread::sleep(Duration::from_millis(40));

        let t0 = Instant::now();
        drop(master);
        let res_get = h_get.join().unwrap();
        let res_wait = h_wait.join().unwrap();
        let elapsed = t0.elapsed();

        assert!(
            matches!(res_get, Err(FireError::BackendError(ref m)) if m.contains("shut down")),
            "expected clean server shutdown error on blocked get, got {res_get:?}"
        );
        assert!(
            matches!(res_wait, Err(FireError::BackendError(ref m)) if m.contains("shut down")),
            "expected clean server shutdown error on blocked wait, got {res_wait:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "TCPStore u64::MAX shutdown with blocked pooled clients took {elapsed:?}"
        );

        // Stale-pooled non-blocking op (`try_get`) and subsequent empty-pool op after server drop
        // must both fail within bounded reconnect time even with `timeout_ms = u64::MAX`.
        let t_post = Instant::now();
        assert!(matches!(
            client_get.try_get("warmup"),
            Err(FireError::BackendError(_))
        ));
        assert!(
            t_post.elapsed() < Duration::from_secs(2),
            "stale pooled u64::MAX try_get hung after shutdown: {:?}",
            t_post.elapsed()
        );
        let t_empty = Instant::now();
        assert!(matches!(
            client_get.try_get("warmup"),
            Err(FireError::BackendError(_))
        ));
        assert!(
            t_empty.elapsed() < Duration::from_secs(3),
            "empty-pool u64::MAX try_get hung after shutdown: {:?}",
            t_empty.elapsed()
        );

        // 2. Abrupt EOF after `wrote_request == true` on a pooled `OP_GET` with `timeout_ms = u64::MAX`
        //    and an already-closed listener must NOT auto-reconnect or hang on ConnectionRefused.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mock_port = listener.local_addr().unwrap().port();
        let mock_srv = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let (op, _) = read_rpc_frame(&mut stream).unwrap();
            assert_eq!(op, OP_NUM_KEYS);
            write_rpc_frame(&mut stream, STATUS_OK, &0u64.to_le_bytes()).unwrap();
            // Close listener BEFORE closing the client stream so any reconnect gets ConnectionRefused.
            drop(listener);
            let (op2, _) = read_rpc_frame(&mut stream).unwrap();
            assert_eq!(op2, OP_GET);
            // Drop without sending any response frame -> forces UnexpectedEof on client `OP_GET`.
            drop(stream);
        });

        let eof_client = TCPStore::new("127.0.0.1", mock_port, None, false, u64::MAX).unwrap();
        assert_eq!(eof_client.num_keys().unwrap(), 0); // returns socket to pool
        let t_eof = Instant::now();
        let eof_res = eof_client.get("abrupt_eof_key");
        let eof_elapsed = t_eof.elapsed();
        mock_srv.join().unwrap();
        assert!(matches!(eof_res, Err(FireError::BackendError(_))));
        assert!(
            eof_elapsed < Duration::from_secs(2),
            "u64::MAX pooled OP_GET hung on abrupt server EOF: {eof_elapsed:?}"
        );
    }

    #[test]
    fn tcp_store_backend_err_does_not_repool_closed_socket() {
        use super::{
            read_rpc_frame, write_rpc_frame, TcpStoreRole, OP_NUM_KEYS, STATUS_BACKEND_ERR,
            STATUS_OK,
        };
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            // Connection 1: reject with STATUS_BACKEND_ERR and close socket (like excess conn cap).
            let (mut s1, _) = listener.accept().unwrap();
            let (op1, _) = read_rpc_frame(&mut s1).unwrap();
            assert_eq!(op1, OP_NUM_KEYS);
            write_rpc_frame(&mut s1, STATUS_BACKEND_ERR, b"simulated backend rejection").unwrap();
            drop(s1);

            // Connection 2: client must open a fresh socket rather than reusing rejected s1.
            let (mut s2, _) = listener.accept().unwrap();
            let (op2, _) = read_rpc_frame(&mut s2).unwrap();
            assert_eq!(op2, OP_NUM_KEYS);
            write_rpc_frame(&mut s2, STATUS_OK, &7u64.to_le_bytes()).unwrap();
        });

        let client = TCPStore::new("127.0.0.1", port, None, false, 2_000).unwrap();
        let err = client
            .num_keys()
            .expect_err("STATUS_BACKEND_ERR must surface as error");
        assert!(
            matches!(err, FireError::BackendError(ref m) if m.contains("simulated backend rejection")),
            "unexpected error: {err:?}"
        );

        // Verify the rejected/closed socket was NOT pushed back into the client pool.
        let TcpStoreRole::Client { pool, .. } = &client.role else {
            panic!("expected client role");
        };
        assert!(
            pool.lock().unwrap().is_empty(),
            "socket closed after STATUS_BACKEND_ERR must not be re-pooled"
        );

        assert_eq!(client.num_keys().unwrap(), 7);
        srv.join().unwrap();
    }
}
