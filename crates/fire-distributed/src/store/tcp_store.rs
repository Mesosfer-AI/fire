//! Pure-Rust TCP coordinator key-value store (`TCPStore`) and binary RPC server.

use std::collections::HashMap;
use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::{FireError, FireResult};

use crate::tcp_ring::normalize_host;

use super::in_memory_prefix::{checked_deadline, checked_increment_bytes, DistStore};

/// Maximum binary RPC frame payload size (64 MiB) accepted by [`TCPStore`].
const MAX_STORE_FRAME_BYTES: u32 = 64 * 1024 * 1024;
/// Maximum single value size accepted by [`TCPStore::set`] on both master and client,
/// leaving headroom for RPC framing headers (e.g. `OP_TRY_GET` presence tag).
pub(super) const MAX_STORE_VALUE_BYTES: usize = (MAX_STORE_FRAME_BYTES as usize) - 64;
const MAX_CLIENT_POOL_SIZE: usize = 8;
const MAX_ACTIVE_CONNECTIONS: usize = 128;
const SERVER_IDLE_POLL_MS: u64 = 50;
const SHUTDOWN_WRITE_TIMEOUT_MS: u64 = 200;
const STALE_POOL_RECONNECT_TIMEOUT_MS: u64 = 500;
const CLIENT_RPC_CONNECT_TIMEOUT_MS: u64 = 2_000;
const ACCEPT_POLL_SLEEP_MS: u64 = 5;
const CONNECT_RETRY_SLEEP_MS: u64 = 10;
/// Upper bound (24 hours) for OS socket read/write timeouts to stay within platform `setsockopt`
/// limits while still supporting arbitrarily large logical wait timeouts (including `u64::MAX`).
const MAX_SOCKET_IO_TIMEOUT_MS: u64 = 24 * 60 * 60 * 1_000;

// Binary RPC opcodes for `TCPStore`.
const OP_SET: u8 = 1;
pub(super) const OP_GET: u8 = 2;
const OP_TRY_GET: u8 = 3;
const OP_ADD: u8 = 4;
const OP_CHECK: u8 = 5;
const OP_WAIT: u8 = 6;
const OP_DELETE: u8 = 7;
pub(super) const OP_NUM_KEYS: u8 = 8;
const OP_NUM_KEYS_PREFIX: u8 = 9;

// Binary RPC status codes for `TCPStore`.
pub(super) const STATUS_OK: u8 = 0;
const STATUS_TIMEOUT: u8 = 1;
pub(super) const STATUS_INVALID_ARG: u8 = 2;
pub(super) const STATUS_BACKEND_ERR: u8 = 3;

#[inline]
fn checked_deadline_duration(timeout: Duration) -> Option<Instant> {
    Instant::now().checked_add(timeout)
}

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

pub(super) struct TcpServerHandle {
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

pub(super) enum TcpStoreRole {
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
    pub(super) role: TcpStoreRole,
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

pub(super) fn write_rpc_frame(
    stream: &mut TcpStream,
    code: u8,
    payload: &[u8],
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
    stream.write_all(&header)?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()
}

pub(super) fn read_rpc_frame(stream: &mut TcpStream) -> std::io::Result<(u8, Vec<u8>)> {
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
