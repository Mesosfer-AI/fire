//! `DistStore` trait, `InMemoryStore`, `PrefixStore`, and shared store helpers.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use fire_types::{FireError, FireResult};

/// Default blocking timeout (30 seconds) used by store operations without an explicit timeout.
pub const DEFAULT_STORE_TIMEOUT_MS: u64 = 30_000;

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
pub(super) fn checked_deadline(timeout_ms: u64) -> Option<Instant> {
    Instant::now().checked_add(Duration::from_millis(timeout_ms))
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

pub(super) fn checked_increment_bytes(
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
