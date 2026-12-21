//! Wave 14 C-ABI entrypoints for distributed coordination stores (`InMemoryStore`, `FileStore`,
//! `TCPStore`, `PrefixStore`), extended collectives (`reduce`, `all_reduce_coalesced`,
//! `all_gather_coalesced`, `reduce_scatter_list`, `monitored_barrier`, `split_group`,
//! `new_subgroups`, and variable-length byte collectives), interleaved / zero-bubble pipeline
//! schedule plans, FSDP2 per-parameter sharding with pinned CPU offload & `distribute_tensor`,
//! all 24 new Wave 14 static SSA `GraphBuilder` IR ops, and symmetric CUDA / ROCm device
//! introspection, VRAM telemetry, per-GPU RNG state, NVTX / ROCTX markers, and NCCL / RCCL probes.
//!
//! All `extern "C"` entrypoints trap panics at the FFI boundary, validate raw pointers and lengths
//! before dereferencing, use module-local handle tables without touching `handles.rs`, and clean
//! up partial allocations on error so handles never leak.

pub mod collectives_pp_fsdp2;
pub mod dist_store;
pub mod gpu_introspect_nccl;
pub mod graph_compile_ir;

pub use collectives_pp_fsdp2::*;
pub use dist_store::*;
pub use gpu_introspect_nccl::*;
pub use graph_compile_ir::*;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};

use fire_types::{FireError, FireResult};

static NEXT_W14_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_w14_id() -> u64 {
    NEXT_W14_ID.fetch_add(1, Ordering::Relaxed)
}

fn b64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n =
            (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8) | u32::from(input[i + 2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = u32::from(input[i]) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(input: &str) -> FireResult<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(FireError::InvalidArgument(format!(
            "Invalid base64 length {} (must be a multiple of 4)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let (chunks, _) = bytes.as_chunks::<4>();
    for (chunk_idx, chunk) in chunks.iter().enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let a = b64_val(chunk[0]).ok_or_else(|| {
            FireError::InvalidArgument(format!("Invalid base64 byte at offset {}", chunk_idx * 4))
        })?;
        let b = b64_val(chunk[1]).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Invalid base64 byte at offset {}",
                chunk_idx * 4 + 1
            ))
        })?;
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(FireError::InvalidArgument(
                    "Invalid base64 padding sequence".into(),
                ));
            }
            out.push((a << 2) | (b >> 4));
        } else {
            let c = b64_val(chunk[2]).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "Invalid base64 byte at offset {}",
                    chunk_idx * 4 + 2
                ))
            })?;
            if chunk[3] == b'=' {
                if !is_last {
                    return Err(FireError::InvalidArgument(
                        "Invalid base64 padding before end of input".into(),
                    ));
                }
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
            } else {
                let d = b64_val(chunk[3]).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "Invalid base64 byte at offset {}",
                        chunk_idx * 4 + 3
                    ))
                })?;
                out.push((a << 2) | (b >> 4));
                out.push((b << 4) | (c >> 2));
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}
