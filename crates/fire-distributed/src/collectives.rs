//! High-level distributed tensor collective operations (`all_reduce`, `broadcast`, `all_gather`,
//! `all_gather_into_tensor`, `reduce_scatter_tensor`, `send`, `recv`, `barrier`) preserving
//! original [`Device`] (`Cpu`, `Igpu`, `Meta`) and [`DType`] across all ranks.

use std::sync::Arc;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::group::{DistReduceOp, ProcessGroup, Transport, WorkHandle};

pub use crate::moe_subgroups::{
    all_to_all, all_to_all_async, all_to_all_single, all_to_all_single_async, batch_isend_irecv,
    gather, gather_async, new_group, scatter, scatter_async, P2POp, P2POpKind,
};

pub(crate) fn read_tensor_bytes(tensor: &Tensor) -> FireResult<Vec<u8>> {
    if tensor.numel() == 0 {
        return Ok(Vec::new());
    }
    if tensor.device() == Device::Meta {
        let byte_len = tensor
            .numel()
            .checked_mul(tensor.dtype().byte_size())
            .ok_or_else(|| FireError::InvalidArgument("Tensor byte length overflow".into()))?;
        return Ok(vec![0u8; byte_len]);
    }
    tensor.to_bytes()
}

pub(crate) fn write_tensor_bytes_inplace(dst: &Tensor, bytes: &[u8]) -> FireResult<()> {
    if dst.device() == Device::Meta || dst.numel() == 0 {
        return Ok(());
    }
    // Constructing the temporary tensor on `dst.device()` lets `copy_` take the native
    // device-to-device fast path on `Device::Igpu` without recording a host-CPU fallback.
    let tmp = Tensor::from_bytes(bytes, dst.dims(), dst.dtype(), dst.device())?;
    no_grad(|| dst.copy_(&tmp))
}

fn run_sync_or_async<F>(async_op: bool, work: F) -> FireResult<WorkHandle>
where
    F: FnOnce() -> FireResult<()> + Send + 'static,
{
    if async_op {
        Ok(WorkHandle::spawn(work))
    } else {
        work()?;
        Ok(WorkHandle::completed())
    }
}

/// Validates that `op` is supported for tensors of `dtype`.
pub(crate) fn validate_reduce_dtype_op(dtype: DType, op: DistReduceOp) -> FireResult<()> {
    if dtype == DType::Bool && op == DistReduceOp::Avg {
        return Err(FireError::DTypeMismatch(
            "Avg reduce_op is not supported for Bool tensors".into(),
        ));
    }
    if dtype.is_complex() && matches!(op, DistReduceOp::Min | DistReduceOp::Max) {
        return Err(FireError::DTypeMismatch(format!(
            "Min/Max reduce_op is not supported for {dtype} tensors"
        )));
    }
    Ok(())
}

/// Reduces `tensor` across all ranks in `pg` using `op` and writes the result back to `tensor`
/// in place, preserving its original [`Device`] and [`DType`].
pub fn all_reduce(
    pg: &Arc<ProcessGroup>,
    tensor: &Tensor,
    op: DistReduceOp,
    async_op: bool,
) -> FireResult<WorkHandle> {
    validate_reduce_dtype_op(tensor.dtype(), op)?;
    if pg.world_size() == 1 {
        return Ok(WorkHandle::completed());
    }
    let dtype = tensor.dtype();
    let dims = tensor.dims().to_vec();
    let bytes = read_tensor_bytes(tensor)?;
    let seq = pg.next_collective_seq();
    let pg = Arc::clone(pg);
    let tensor = tensor.clone();

    run_sync_or_async(async_op, move || {
        let reduced: Vec<u8> = match pg.transport() {
            Transport::InProc(t) => {
                let shared = t.all_reduce(seq, pg.rank(), dtype, dims, op, bytes)?;
                shared.as_ref().clone()
            }
            Transport::Tcp(t) => t.all_reduce(seq, dtype, &dims, op, &bytes)?,
        };
        write_tensor_bytes_inplace(&tensor, &reduced)
    })
}

/// Broadcasts `tensor` from `src_rank` to every rank in `pg`, mutating non-source ranks in place
/// while preserving each tensor's [`Device`] and [`DType`].
pub fn broadcast(
    pg: &Arc<ProcessGroup>,
    tensor: &Tensor,
    src_rank: usize,
    async_op: bool,
) -> FireResult<WorkHandle> {
    if src_rank >= pg.world_size() {
        return Err(FireError::OutOfBounds(format!(
            "broadcast: src_rank {src_rank} out of bounds for world_size {}",
            pg.world_size()
        )));
    }
    if pg.world_size() == 1 {
        return Ok(WorkHandle::completed());
    }
    let dtype = tensor.dtype();
    let dims = tensor.dims().to_vec();
    let _expected_len = tensor
        .numel()
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::InvalidArgument("Tensor byte length overflow".into()))?;
    let bytes = if pg.rank() == src_rank {
        read_tensor_bytes(tensor)?
    } else {
        Vec::new()
    };
    let seq = pg.next_collective_seq();
    let pg = Arc::clone(pg);
    let tensor = tensor.clone();

    run_sync_or_async(async_op, move || {
        let bcast_bytes: Vec<u8> = match pg.transport() {
            Transport::InProc(t) => {
                let shared = t.broadcast(seq, pg.rank(), dtype, dims, src_rank, bytes)?;
                shared.as_ref().clone()
            }
            Transport::Tcp(t) => t.broadcast(seq, dtype, &dims, src_rank, &bytes)?,
        };
        if pg.rank() != src_rank {
            write_tensor_bytes_inplace(&tensor, &bcast_bytes)?;
        }
        Ok(())
    })
}

/// Gathers `input` from all ranks into the per-rank slice `outputs` (`outputs.len() == world_size`),
/// writing each rank's tensor in place while preserving each output's [`Device`] and [`DType`].
pub fn all_gather(
    pg: &Arc<ProcessGroup>,
    outputs: &[Tensor],
    input: &Tensor,
    async_op: bool,
) -> FireResult<WorkHandle> {
    if outputs.len() != pg.world_size() {
        return Err(FireError::ShapeMismatch(format!(
            "all_gather: outputs length {} does not match world_size {}",
            outputs.len(),
            pg.world_size()
        )));
    }
    for (idx, out) in outputs.iter().enumerate() {
        if out.dtype() != input.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "all_gather: outputs[{idx}] dtype {} does not match input dtype {}",
                out.dtype(),
                input.dtype()
            )));
        }
        if out.shape() != input.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "all_gather: outputs[{idx}] shape {} does not match input shape {}",
                out.shape(),
                input.shape()
            )));
        }
    }
    let dtype = input.dtype();
    let dims = input.dims().to_vec();
    let bytes = read_tensor_bytes(input)?;
    if pg.world_size() == 1 {
        write_tensor_bytes_inplace(&outputs[0], &bytes)?;
        return Ok(WorkHandle::completed());
    }
    let seq = pg.next_collective_seq();
    let pg = Arc::clone(pg);
    let outputs: Vec<Tensor> = outputs.to_vec();

    run_sync_or_async(async_op, move || {
        match pg.transport() {
            Transport::InProc(t) => {
                let chunks = t.all_gather(seq, pg.rank(), dtype, dims, bytes)?;
                for (dst, chunk) in outputs.iter().zip(chunks.iter()) {
                    write_tensor_bytes_inplace(dst, chunk)?;
                }
            }
            Transport::Tcp(t) => {
                let chunks = t.all_gather(seq, dtype, &dims, &bytes)?;
                for (dst, chunk) in outputs.iter().zip(chunks.iter()) {
                    write_tensor_bytes_inplace(dst, chunk)?;
                }
            }
        }
        Ok(())
    })
}

/// Gathers `input` from all ranks and concatenates along dim 0 into `output` in place,
/// preserving `output`'s [`Device`] and [`DType`].
pub fn all_gather_into_tensor(
    pg: &Arc<ProcessGroup>,
    output: &Tensor,
    input: &Tensor,
    async_op: bool,
) -> FireResult<WorkHandle> {
    let ws = pg.world_size();
    if output.dtype() != input.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "all_gather_into_tensor: output dtype {} does not match input dtype {}",
            output.dtype(),
            input.dtype()
        )));
    }
    let expected_dims: Vec<usize> = if input.rank() == 0 {
        vec![ws]
    } else {
        let mut d = input.dims().to_vec();
        d[0] = d[0].checked_mul(ws).ok_or_else(|| {
            FireError::InvalidArgument("all_gather_into_tensor: dim 0 overflow".into())
        })?;
        d
    };
    if output.dims() != expected_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "all_gather_into_tensor: expected output shape {expected_dims:?} for input {:?} and world_size {ws}, got {:?}",
            input.dims(),
            output.dims()
        )));
    }
    let dtype = input.dtype();
    let dims = input.dims().to_vec();
    let bytes = read_tensor_bytes(input)?;
    let total_bytes = bytes.len().checked_mul(ws).ok_or_else(|| {
        FireError::InvalidArgument("all_gather_into_tensor: total byte length overflow".into())
    })?;
    if ws == 1 {
        write_tensor_bytes_inplace(output, &bytes)?;
        return Ok(WorkHandle::completed());
    }
    let seq = pg.next_collective_seq();
    let pg = Arc::clone(pg);
    let output = output.clone();

    run_sync_or_async(async_op, move || {
        let mut concat = Vec::with_capacity(total_bytes);
        match pg.transport() {
            Transport::InProc(t) => {
                let chunks = t.all_gather(seq, pg.rank(), dtype, dims, bytes)?;
                for chunk in chunks.iter() {
                    concat.extend_from_slice(chunk);
                }
            }
            Transport::Tcp(t) => {
                let chunks = t.all_gather(seq, dtype, &dims, &bytes)?;
                for chunk in &chunks {
                    concat.extend_from_slice(chunk);
                }
            }
        }
        write_tensor_bytes_inplace(&output, &concat)
    })
}

/// Reduces `input` across all ranks using `op`, splits along dim 0 into `world_size` equal chunks,
/// and writes this rank's chunk into `output` in place, preserving [`Device`] and [`DType`].
pub fn reduce_scatter_tensor(
    pg: &Arc<ProcessGroup>,
    output: &Tensor,
    input: &Tensor,
    op: DistReduceOp,
    async_op: bool,
) -> FireResult<WorkHandle> {
    let ws = pg.world_size();
    if input.dtype() != output.dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "reduce_scatter_tensor: output dtype {} does not match input dtype {}",
            output.dtype(),
            input.dtype()
        )));
    }
    validate_reduce_dtype_op(input.dtype(), op)?;
    if input.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "reduce_scatter_tensor requires input rank >= 1".into(),
        ));
    }
    if !input.dims()[0].is_multiple_of(ws) {
        return Err(FireError::ShapeMismatch(format!(
            "reduce_scatter_tensor: input dim 0 ({}) is not divisible by world_size ({ws})",
            input.dims()[0]
        )));
    }
    let mut expected_out = input.dims().to_vec();
    expected_out[0] /= ws;
    if output.dims() != expected_out.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "reduce_scatter_tensor: expected output shape {expected_out:?} for input {:?} and world_size {ws}, got {:?}",
            input.dims(),
            output.dims()
        )));
    }
    let dtype = input.dtype();
    let dims = input.dims().to_vec();
    let bytes = read_tensor_bytes(input)?;
    if ws == 1 {
        write_tensor_bytes_inplace(output, &bytes)?;
        return Ok(WorkHandle::completed());
    }
    let seq = pg.next_collective_seq();
    let pg = Arc::clone(pg);
    let output = output.clone();

    run_sync_or_async(async_op, move || {
        let chunk = match pg.transport() {
            Transport::InProc(t) => t.reduce_scatter(seq, pg.rank(), dtype, dims, op, bytes)?,
            Transport::Tcp(t) => t.reduce_scatter(seq, dtype, &dims, op, &bytes)?,
        };
        write_tensor_bytes_inplace(&output, &chunk)
    })
}

/// Sends `tensor` point-to-point from `pg.rank()` to `dst`.
pub fn send(pg: &Arc<ProcessGroup>, tensor: &Tensor, dst: usize) -> FireResult<()> {
    if dst >= pg.world_size() {
        return Err(FireError::OutOfBounds(format!(
            "send: dst rank {dst} out of bounds for world_size {}",
            pg.world_size()
        )));
    }
    let dtype = tensor.dtype();
    let dims = tensor.dims().to_vec();
    let bytes = read_tensor_bytes(tensor)?;
    match pg.transport() {
        Transport::InProc(t) => t.send(pg.rank(), dst, dtype, dims, bytes),
        Transport::Tcp(t) => t.send(dst, dtype, &dims, &bytes),
    }
}

/// Receives a point-to-point tensor sent from `src` into `tensor` in place, validating matching
/// `dtype` and `shape` and preserving `tensor`'s [`Device`] and [`DType`].
pub fn recv(pg: &Arc<ProcessGroup>, tensor: &Tensor, src: usize) -> FireResult<()> {
    if src >= pg.world_size() {
        return Err(FireError::OutOfBounds(format!(
            "recv: src rank {src} out of bounds for world_size {}",
            pg.world_size()
        )));
    }
    let dtype = tensor.dtype();
    let dims = tensor.dims();
    let bytes = match pg.transport() {
        Transport::InProc(t) => t.recv(pg.rank(), src, dtype, dims)?,
        Transport::Tcp(t) => t.recv(src, dtype, dims)?,
    };
    write_tensor_bytes_inplace(tensor, &bytes)
}

/// Synchronizes all ranks in `pg` until every rank has reached the barrier.
pub fn barrier(pg: &Arc<ProcessGroup>) -> FireResult<()> {
    if pg.world_size() == 1 {
        return Ok(());
    }
    let seq = pg.next_collective_seq();
    match pg.transport() {
        Transport::InProc(t) => t.barrier(seq, pg.rank()),
        Transport::Tcp(t) => t.barrier(seq),
    }
}

/// Launches an asynchronous barrier synchronizing all ranks in `pg`.
///
/// Allocates the collective sequence number eagerly before spawning so concurrent async
/// collectives remain deterministically ordered across ranks.
pub fn barrier_async(pg: &Arc<ProcessGroup>) -> FireResult<WorkHandle> {
    if pg.world_size() == 1 {
        return Ok(WorkHandle::completed());
    }
    let seq = pg.next_collective_seq();
    let pg = Arc::clone(pg);
    Ok(WorkHandle::spawn(move || match pg.transport() {
        Transport::InProc(t) => t.barrier(seq, pg.rank()),
        Transport::Tcp(t) => t.barrier(seq),
    }))
}

// -----------------------------------------------------------------------------
// Pure-Rust dtype-aware elementwise reduction kernels shared by InProc and Tcp
// -----------------------------------------------------------------------------

#[inline]
fn f32_min_prop_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

#[inline]
fn f32_max_prop_nan(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn f64_min_prop_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

#[inline]
fn f64_max_prop_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn combine_f32(a: f32, b: f32, op: DistReduceOp) -> f32 {
    match op {
        DistReduceOp::Sum | DistReduceOp::Avg => a + b,
        DistReduceOp::Min => f32_min_prop_nan(a, b),
        DistReduceOp::Max => f32_max_prop_nan(a, b),
        DistReduceOp::Product => a * b,
    }
}

#[inline]
fn combine_f64(a: f64, b: f64, op: DistReduceOp) -> f64 {
    match op {
        DistReduceOp::Sum | DistReduceOp::Avg => a + b,
        DistReduceOp::Min => f64_min_prop_nan(a, b),
        DistReduceOp::Max => f64_max_prop_nan(a, b),
        DistReduceOp::Product => a * b,
    }
}

/// Reduces `slices` elementwise according to `dtype` and `op`.
pub(crate) fn reduce_slices(
    slices: &[&[u8]],
    dtype: DType,
    op: DistReduceOp,
) -> FireResult<Vec<u8>> {
    let Some(&first) = slices.first() else {
        return Err(FireError::InvalidArgument(
            "reduce_slices requires at least one slice".into(),
        ));
    };
    let byte_len = first.len();
    let elem_size = dtype.byte_size();
    if !byte_len.is_multiple_of(elem_size) {
        return Err(FireError::ShapeMismatch(format!(
            "Buffer byte length {byte_len} is not divisible by {dtype} element size {elem_size}"
        )));
    }
    for (idx, s) in slices.iter().enumerate().skip(1) {
        if s.len() != byte_len {
            return Err(FireError::ShapeMismatch(format!(
                "reduce_slices length mismatch at rank {idx}: expected {byte_len}, got {}",
                s.len()
            )));
        }
    }
    validate_reduce_dtype_op(dtype, op)?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if slices.len() == 1 {
        return Ok(first.to_vec());
    }

    let numel = byte_len / elem_size;
    let count = slices.len();
    let mut out = Vec::with_capacity(byte_len);

    match dtype {
        DType::F32 => {
            let count_f = count as f32;
            for i in 0..numel {
                let off = i * 4;
                let mut acc = f32::from_le_bytes([
                    first[off],
                    first[off + 1],
                    first[off + 2],
                    first[off + 3],
                ]);
                for s in &slices[1..] {
                    let v = f32::from_le_bytes([s[off], s[off + 1], s[off + 2], s[off + 3]]);
                    acc = combine_f32(acc, v, op);
                }
                if op == DistReduceOp::Avg {
                    acc /= count_f;
                }
                out.extend_from_slice(&acc.to_le_bytes());
            }
        }
        DType::F64 => {
            let count_f = count as f64;
            for i in 0..numel {
                let off = i * 8;
                let mut acc = f64::from_le_bytes([
                    first[off],
                    first[off + 1],
                    first[off + 2],
                    first[off + 3],
                    first[off + 4],
                    first[off + 5],
                    first[off + 6],
                    first[off + 7],
                ]);
                for s in &slices[1..] {
                    let v = f64::from_le_bytes([
                        s[off],
                        s[off + 1],
                        s[off + 2],
                        s[off + 3],
                        s[off + 4],
                        s[off + 5],
                        s[off + 6],
                        s[off + 7],
                    ]);
                    acc = combine_f64(acc, v, op);
                }
                if op == DistReduceOp::Avg {
                    acc /= count_f;
                }
                out.extend_from_slice(&acc.to_le_bytes());
            }
        }
        DType::F16 | DType::BF16 => {
            let decode = if dtype == DType::F16 {
                DType::f16_bits_to_f32
            } else {
                DType::bf16_bits_to_f32
            };
            let encode = if dtype == DType::F16 {
                DType::f32_to_f16_bits
            } else {
                DType::f32_to_bf16_bits
            };
            let count_f = count as f64;
            for i in 0..numel {
                let off = i * 2;
                let mut acc = f64::from(decode(u16::from_le_bytes([first[off], first[off + 1]])));
                for s in &slices[1..] {
                    let v = f64::from(decode(u16::from_le_bytes([s[off], s[off + 1]])));
                    acc = combine_f64(acc, v, op);
                }
                if op == DistReduceOp::Avg {
                    acc /= count_f;
                }
                out.extend_from_slice(&encode(acc as f32).to_le_bytes());
            }
        }
        DType::F8E4M3Fn | DType::F8E5M2 => {
            let decode = if dtype == DType::F8E4M3Fn {
                DType::f8e4m3fn_bits_to_f32
            } else {
                DType::f8e5m2_bits_to_f32
            };
            let encode = if dtype == DType::F8E4M3Fn {
                DType::f32_to_f8e4m3fn_bits
            } else {
                DType::f32_to_f8e5m2_bits
            };
            let count_f = count as f64;
            for i in 0..numel {
                let mut acc = f64::from(decode(first[i]));
                for s in &slices[1..] {
                    let v = f64::from(decode(s[i]));
                    acc = combine_f64(acc, v, op);
                }
                if op == DistReduceOp::Avg {
                    acc /= count_f;
                }
                out.push(encode(acc as f32));
            }
        }
        DType::I32 => {
            let count_i = count as i128;
            for i in 0..numel {
                let off = i * 4;
                let first_v = i32::from_le_bytes([
                    first[off],
                    first[off + 1],
                    first[off + 2],
                    first[off + 3],
                ]);
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = i128::from(first_v);
                        for s in &slices[1..] {
                            sum += i128::from(i32::from_le_bytes([
                                s[off],
                                s[off + 1],
                                s[off + 2],
                                s[off + 3],
                            ]));
                        }
                        (sum / count_i) as i32
                    }
                    DistReduceOp::Sum => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_add(i32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.min(i32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.max(i32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                    DistReduceOp::Product => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_mul(i32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                };
                out.extend_from_slice(&res.to_le_bytes());
            }
        }
        DType::I64 => {
            let count_i = count as i128;
            for i in 0..numel {
                let off = i * 8;
                let first_v = i64::from_le_bytes([
                    first[off],
                    first[off + 1],
                    first[off + 2],
                    first[off + 3],
                    first[off + 4],
                    first[off + 5],
                    first[off + 6],
                    first[off + 7],
                ]);
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = i128::from(first_v);
                        for s in &slices[1..] {
                            sum += i128::from(i64::from_le_bytes([
                                s[off],
                                s[off + 1],
                                s[off + 2],
                                s[off + 3],
                                s[off + 4],
                                s[off + 5],
                                s[off + 6],
                                s[off + 7],
                            ]));
                        }
                        (sum / count_i) as i64
                    }
                    DistReduceOp::Sum => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_add(i64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.min(i64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.max(i64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                    DistReduceOp::Product => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_mul(i64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                };
                out.extend_from_slice(&res.to_le_bytes());
            }
        }
        DType::I16 => {
            let count_i = count as i128;
            for i in 0..numel {
                let off = i * 2;
                let first_v = i16::from_le_bytes([first[off], first[off + 1]]);
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = i128::from(first_v);
                        for s in &slices[1..] {
                            sum += i128::from(i16::from_le_bytes([s[off], s[off + 1]]));
                        }
                        (sum / count_i) as i16
                    }
                    DistReduceOp::Sum => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_add(i16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.min(i16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.max(i16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                    DistReduceOp::Product => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_mul(i16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                };
                out.extend_from_slice(&res.to_le_bytes());
            }
        }
        DType::U16 => {
            let count_u = count as u128;
            for i in 0..numel {
                let off = i * 2;
                let first_v = u16::from_le_bytes([first[off], first[off + 1]]);
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = u128::from(first_v);
                        for s in &slices[1..] {
                            sum += u128::from(u16::from_le_bytes([s[off], s[off + 1]]));
                        }
                        (sum / count_u) as u16
                    }
                    DistReduceOp::Sum => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_add(u16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.min(u16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.max(u16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                    DistReduceOp::Product => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_mul(u16::from_le_bytes([s[off], s[off + 1]]))
                    }),
                };
                out.extend_from_slice(&res.to_le_bytes());
            }
        }
        DType::U32 => {
            let count_u = count as u128;
            for i in 0..numel {
                let off = i * 4;
                let first_v = u32::from_le_bytes([
                    first[off],
                    first[off + 1],
                    first[off + 2],
                    first[off + 3],
                ]);
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = u128::from(first_v);
                        for s in &slices[1..] {
                            sum += u128::from(u32::from_le_bytes([
                                s[off],
                                s[off + 1],
                                s[off + 2],
                                s[off + 3],
                            ]));
                        }
                        (sum / count_u) as u32
                    }
                    DistReduceOp::Sum => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_add(u32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.min(u32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.max(u32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                    DistReduceOp::Product => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_mul(u32::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                        ]))
                    }),
                };
                out.extend_from_slice(&res.to_le_bytes());
            }
        }
        DType::U64 => {
            let count_u = count as u128;
            for i in 0..numel {
                let off = i * 8;
                let first_v = u64::from_le_bytes([
                    first[off],
                    first[off + 1],
                    first[off + 2],
                    first[off + 3],
                    first[off + 4],
                    first[off + 5],
                    first[off + 6],
                    first[off + 7],
                ]);
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = u128::from(first_v);
                        for s in &slices[1..] {
                            sum += u128::from(u64::from_le_bytes([
                                s[off],
                                s[off + 1],
                                s[off + 2],
                                s[off + 3],
                                s[off + 4],
                                s[off + 5],
                                s[off + 6],
                                s[off + 7],
                            ]));
                        }
                        (sum / count_u) as u64
                    }
                    DistReduceOp::Sum => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_add(u64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.min(u64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.max(u64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                    DistReduceOp::Product => slices[1..].iter().fold(first_v, |acc, s| {
                        acc.wrapping_mul(u64::from_le_bytes([
                            s[off],
                            s[off + 1],
                            s[off + 2],
                            s[off + 3],
                            s[off + 4],
                            s[off + 5],
                            s[off + 6],
                            s[off + 7],
                        ]))
                    }),
                };
                out.extend_from_slice(&res.to_le_bytes());
            }
        }
        DType::I8 => {
            let count_i = count as i128;
            for i in 0..numel {
                let first_v = first[i] as i8;
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = i128::from(first_v);
                        for s in &slices[1..] {
                            sum += i128::from(s[i] as i8);
                        }
                        (sum / count_i) as i8
                    }
                    DistReduceOp::Sum => slices[1..]
                        .iter()
                        .fold(first_v, |acc, s| acc.wrapping_add(s[i] as i8)),
                    DistReduceOp::Min => slices[1..]
                        .iter()
                        .fold(first_v, |acc, s| acc.min(s[i] as i8)),
                    DistReduceOp::Max => slices[1..]
                        .iter()
                        .fold(first_v, |acc, s| acc.max(s[i] as i8)),
                    DistReduceOp::Product => slices[1..]
                        .iter()
                        .fold(first_v, |acc, s| acc.wrapping_mul(s[i] as i8)),
                };
                out.push(res as u8);
            }
        }
        DType::U8 => {
            let count_u = count as u128;
            for i in 0..numel {
                let first_v = first[i];
                let res = match op {
                    DistReduceOp::Avg => {
                        let mut sum = u128::from(first_v);
                        for s in &slices[1..] {
                            sum += u128::from(s[i]);
                        }
                        (sum / count_u) as u8
                    }
                    DistReduceOp::Sum => slices[1..]
                        .iter()
                        .fold(first_v, |acc, s| acc.wrapping_add(s[i])),
                    DistReduceOp::Min => slices[1..].iter().fold(first_v, |acc, s| acc.min(s[i])),
                    DistReduceOp::Max => slices[1..].iter().fold(first_v, |acc, s| acc.max(s[i])),
                    DistReduceOp::Product => slices[1..]
                        .iter()
                        .fold(first_v, |acc, s| acc.wrapping_mul(s[i])),
                };
                out.push(res);
            }
        }
        DType::Bool => {
            let is_or = match op {
                DistReduceOp::Sum | DistReduceOp::Max => true,
                DistReduceOp::Product | DistReduceOp::Min => false,
                DistReduceOp::Avg => {
                    return Err(FireError::DTypeMismatch(
                        "Avg reduce_op is not supported for Bool tensors".into(),
                    ));
                }
            };
            for i in 0..numel {
                let mut acc = first[i] != 0;
                for s in &slices[1..] {
                    let v = s[i] != 0;
                    acc = if is_or { acc || v } else { acc && v };
                }
                out.push(u8::from(acc));
            }
        }
        DType::Complex64 => {
            let is_product = match op {
                DistReduceOp::Sum | DistReduceOp::Avg => false,
                DistReduceOp::Product => true,
                DistReduceOp::Min | DistReduceOp::Max => {
                    return Err(FireError::DTypeMismatch(
                        "Min/Max reduce_op is not supported for Complex64 tensors".into(),
                    ));
                }
            };
            for i in 0..numel {
                let s0 = i * 8;
                let mut re =
                    f32::from_le_bytes([first[s0], first[s0 + 1], first[s0 + 2], first[s0 + 3]]);
                let mut im = f32::from_le_bytes([
                    first[s0 + 4],
                    first[s0 + 5],
                    first[s0 + 6],
                    first[s0 + 7],
                ]);
                for s in &slices[1..] {
                    let r = f32::from_le_bytes([s[s0], s[s0 + 1], s[s0 + 2], s[s0 + 3]]);
                    let m = f32::from_le_bytes([s[s0 + 4], s[s0 + 5], s[s0 + 6], s[s0 + 7]]);
                    if is_product {
                        let nr = re * r - im * m;
                        let ni = re * m + im * r;
                        re = nr;
                        im = ni;
                    } else {
                        re += r;
                        im += m;
                    }
                }
                if op == DistReduceOp::Avg {
                    let d = count as f32;
                    re /= d;
                    im /= d;
                }
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
        }
        DType::Complex128 => {
            let is_product = match op {
                DistReduceOp::Sum | DistReduceOp::Avg => false,
                DistReduceOp::Product => true,
                DistReduceOp::Min | DistReduceOp::Max => {
                    return Err(FireError::DTypeMismatch(
                        "Min/Max reduce_op is not supported for Complex128 tensors".into(),
                    ));
                }
            };
            for i in 0..numel {
                let s0 = i * 16;
                let mut re = f64::from_le_bytes([
                    first[s0],
                    first[s0 + 1],
                    first[s0 + 2],
                    first[s0 + 3],
                    first[s0 + 4],
                    first[s0 + 5],
                    first[s0 + 6],
                    first[s0 + 7],
                ]);
                let mut im = f64::from_le_bytes([
                    first[s0 + 8],
                    first[s0 + 9],
                    first[s0 + 10],
                    first[s0 + 11],
                    first[s0 + 12],
                    first[s0 + 13],
                    first[s0 + 14],
                    first[s0 + 15],
                ]);
                for s in &slices[1..] {
                    let r = f64::from_le_bytes([
                        s[s0],
                        s[s0 + 1],
                        s[s0 + 2],
                        s[s0 + 3],
                        s[s0 + 4],
                        s[s0 + 5],
                        s[s0 + 6],
                        s[s0 + 7],
                    ]);
                    let m = f64::from_le_bytes([
                        s[s0 + 8],
                        s[s0 + 9],
                        s[s0 + 10],
                        s[s0 + 11],
                        s[s0 + 12],
                        s[s0 + 13],
                        s[s0 + 14],
                        s[s0 + 15],
                    ]);
                    if is_product {
                        let nr = re * r - im * m;
                        let ni = re * m + im * r;
                        re = nr;
                        im = ni;
                    } else {
                        re += r;
                        im += m;
                    }
                }
                if op == DistReduceOp::Avg {
                    let d = count as f64;
                    re /= d;
                    im /= d;
                }
                out.extend_from_slice(&re.to_le_bytes());
                out.extend_from_slice(&im.to_le_bytes());
            }
        }
    }

    Ok(out)
}

/// Pairwise in-place reduction `acc = op(acc, rhs)` used by ring all-reduce.
pub(crate) fn reduce_pair_inplace(
    acc: &mut [u8],
    rhs: &[u8],
    dtype: DType,
    op: DistReduceOp,
) -> FireResult<()> {
    let reduced = reduce_slices(&[acc, rhs], dtype, op)?;
    acc.copy_from_slice(&reduced);
    Ok(())
}

/// Elementwise in-place division `buf /= divisor` used to finalize `DistReduceOp::Avg` in ring all-reduce.
pub(crate) fn divide_inplace(buf: &mut [u8], divisor: usize, dtype: DType) -> FireResult<()> {
    if divisor <= 1 || buf.is_empty() {
        return Ok(());
    }
    let elem_size = dtype.byte_size();
    if !buf.len().is_multiple_of(elem_size) {
        return Err(FireError::ShapeMismatch(format!(
            "divide_inplace buffer length {} not divisible by {dtype} element size {elem_size}",
            buf.len()
        )));
    }
    match dtype {
        DType::F32 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<4>().0 {
                let v = f32::from_le_bytes(*chunk) / d;
                *chunk = v.to_le_bytes();
            }
        }
        DType::F64 => {
            let d = divisor as f64;
            for chunk in buf.as_chunks_mut::<8>().0 {
                let v = f64::from_le_bytes(*chunk) / d;
                *chunk = v.to_le_bytes();
            }
        }
        DType::F16 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<2>().0 {
                let v = DType::f16_bits_to_f32(u16::from_le_bytes(*chunk)) / d;
                *chunk = DType::f32_to_f16_bits(v).to_le_bytes();
            }
        }
        DType::BF16 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<2>().0 {
                let v = DType::bf16_bits_to_f32(u16::from_le_bytes(*chunk)) / d;
                *chunk = DType::f32_to_bf16_bits(v).to_le_bytes();
            }
        }
        DType::F8E4M3Fn => {
            let d = divisor as f32;
            for b in buf.iter_mut() {
                let v = DType::f8e4m3fn_bits_to_f32(*b) / d;
                *b = DType::f32_to_f8e4m3fn_bits(v);
            }
        }
        DType::F8E5M2 => {
            let d = divisor as f32;
            for b in buf.iter_mut() {
                let v = DType::f8e5m2_bits_to_f32(*b) / d;
                *b = DType::f32_to_f8e5m2_bits(v);
            }
        }
        DType::I32 => {
            let d = divisor as i128;
            for chunk in buf.as_chunks_mut::<4>().0 {
                let v = (i128::from(i32::from_le_bytes(*chunk)) / d) as i32;
                *chunk = v.to_le_bytes();
            }
        }
        DType::I64 => {
            let d = divisor as i128;
            for chunk in buf.as_chunks_mut::<8>().0 {
                let v = (i128::from(i64::from_le_bytes(*chunk)) / d) as i64;
                *chunk = v.to_le_bytes();
            }
        }
        DType::I16 => {
            let d = divisor as i128;
            for chunk in buf.as_chunks_mut::<2>().0 {
                let v = (i128::from(i16::from_le_bytes(*chunk)) / d) as i16;
                *chunk = v.to_le_bytes();
            }
        }
        DType::U16 => {
            let d = divisor as u128;
            for chunk in buf.as_chunks_mut::<2>().0 {
                let v = (u128::from(u16::from_le_bytes(*chunk)) / d) as u16;
                *chunk = v.to_le_bytes();
            }
        }
        DType::U32 => {
            let d = divisor as u128;
            for chunk in buf.as_chunks_mut::<4>().0 {
                let v = (u128::from(u32::from_le_bytes(*chunk)) / d) as u32;
                *chunk = v.to_le_bytes();
            }
        }
        DType::U64 => {
            let d = divisor as u128;
            for chunk in buf.as_chunks_mut::<8>().0 {
                let v = (u128::from(u64::from_le_bytes(*chunk)) / d) as u64;
                *chunk = v.to_le_bytes();
            }
        }
        DType::I8 => {
            let d = divisor as i128;
            for b in buf.iter_mut() {
                let v = (i128::from(*b as i8) / d) as i8;
                *b = v as u8;
            }
        }
        DType::U8 => {
            let d = divisor as u128;
            for b in buf.iter_mut() {
                *b = (u128::from(*b) / d) as u8;
            }
        }
        DType::Bool => {
            return Err(FireError::DTypeMismatch(
                "Avg reduce_op is not supported for Bool tensors".into(),
            ));
        }
        DType::Complex64 => {
            let d = divisor as f32;
            for chunk in buf.as_chunks_mut::<4>().0 {
                let v = f32::from_le_bytes(*chunk) / d;
                *chunk = v.to_le_bytes();
            }
        }
        DType::Complex128 => {
            let d = divisor as f64;
            for chunk in buf.as_chunks_mut::<8>().0 {
                let v = f64::from_le_bytes(*chunk) / d;
                *chunk = v.to_le_bytes();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError};

    use crate::group::{DistReduceOp, ProcessGroup};

    use super::{
        all_reduce, divide_inplace, reduce_scatter_tensor, reduce_slices, validate_reduce_dtype_op,
    };

    #[test]
    fn validate_reduce_dtype_op_rejects_invalid_pairs_before_fast_paths() {
        let single = ProcessGroup::init_inproc(1).expect("init_inproc(1)");
        let pg = &single[0];

        // Bool + Avg rejected even on world_size == 1 and empty buffers.
        let empty_bool = Tensor::zeros(&[0], DType::Bool, Device::Cpu).expect("empty bool");
        assert!(matches!(
            all_reduce(pg, &empty_bool, DistReduceOp::Avg, false),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            reduce_scatter_tensor(pg, &empty_bool, &empty_bool, DistReduceOp::Avg, false),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            reduce_slices(&[&[]], DType::Bool, DistReduceOp::Avg),
            Err(FireError::DTypeMismatch(_))
        ));

        // Complex64 / Complex128 + Min/Max rejected even on world_size == 1 and empty buffers.
        for dtype in [DType::Complex64, DType::Complex128] {
            let empty_c = Tensor::zeros(&[0], dtype, Device::Cpu).expect("empty complex");
            let single_c = Tensor::zeros(&[1], dtype, Device::Cpu).expect("single complex");
            for op in [DistReduceOp::Min, DistReduceOp::Max] {
                assert!(matches!(
                    validate_reduce_dtype_op(dtype, op),
                    Err(FireError::DTypeMismatch(_))
                ));
                assert!(matches!(
                    all_reduce(pg, &empty_c, op, false),
                    Err(FireError::DTypeMismatch(_))
                ));
                assert!(matches!(
                    all_reduce(pg, &single_c, op, false),
                    Err(FireError::DTypeMismatch(_))
                ));
                assert!(matches!(
                    reduce_scatter_tensor(pg, &empty_c, &empty_c, op, false),
                    Err(FireError::DTypeMismatch(_))
                ));
                assert!(matches!(
                    reduce_slices(&[&[]], dtype, op),
                    Err(FireError::DTypeMismatch(_))
                ));
                let one = vec![0u8; dtype.byte_size()];
                assert!(matches!(
                    reduce_slices(&[&one], dtype, op),
                    Err(FireError::DTypeMismatch(_))
                ));
            }
        }
    }

    #[test]
    fn divide_inplace_widens_integer_divisors_without_truncation() {
        // divisor = 65_536 previously truncated to 0u16 / 0i16 for U8/I8 and panicked.
        let mut i8_buf = vec![100i8 as u8, (-100i8) as u8];
        divide_inplace(&mut i8_buf, 65_536, DType::I8).expect("i8 divide_inplace");
        assert_eq!(i8_buf, vec![0, 0]);

        let mut u8_buf = vec![200u8, 255u8];
        divide_inplace(&mut u8_buf, 65_536, DType::U8).expect("u8 divide_inplace");
        assert_eq!(u8_buf, vec![0, 0]);

        let mut i32_buf = 1000i32.to_le_bytes().to_vec();
        let big_divisor = (i32::MAX as usize).saturating_add(1);
        divide_inplace(&mut i32_buf, big_divisor, DType::I32).expect("i32 divide_inplace");
        assert_eq!(
            i32::from_le_bytes([i32_buf[0], i32_buf[1], i32_buf[2], i32_buf[3]]),
            0
        );

        let mut i64_buf = (-120i64).to_le_bytes().to_vec();
        divide_inplace(&mut i64_buf, 4, DType::I64).expect("i64 divide_inplace");
        assert_eq!(
            i64::from_le_bytes([
                i64_buf[0], i64_buf[1], i64_buf[2], i64_buf[3], i64_buf[4], i64_buf[5], i64_buf[6],
                i64_buf[7],
            ]),
            -30
        );
    }

    #[test]
    fn reduce_slices_integer_bool_and_complex_ops() {
        // I8 / U8 / I32 / I64 Avg & Sum
        let i8_a = [(-100i8) as u8, 120u8];
        let i8_b = [(-100i8) as u8, 120u8];
        let i8_avg = reduce_slices(&[&i8_a, &i8_b], DType::I8, DistReduceOp::Avg).expect("i8 avg");
        assert_eq!(i8_avg, vec![(-100i8) as u8, 120u8]);

        let u8_a = [200u8, 100u8];
        let u8_b = [200u8, 50u8];
        let u8_avg = reduce_slices(&[&u8_a, &u8_b], DType::U8, DistReduceOp::Avg).expect("u8 avg");
        assert_eq!(u8_avg, vec![200u8, 75u8]);

        let i32_a = i32::MAX.to_le_bytes();
        let i32_b = i32::MAX.to_le_bytes();
        let i32_avg =
            reduce_slices(&[&i32_a, &i32_b], DType::I32, DistReduceOp::Avg).expect("i32 avg");
        assert_eq!(i32_avg, i32::MAX.to_le_bytes().to_vec());

        let i64_a = i64::MAX.to_le_bytes();
        let i64_b = i64::MAX.to_le_bytes();
        let i64_avg =
            reduce_slices(&[&i64_a, &i64_b], DType::I64, DistReduceOp::Avg).expect("i64 avg");
        assert_eq!(i64_avg, i64::MAX.to_le_bytes().to_vec());

        // Bool OR / AND
        let b_a = [1u8, 0u8, 1u8];
        let b_b = [0u8, 0u8, 1u8];
        assert_eq!(
            reduce_slices(&[&b_a, &b_b], DType::Bool, DistReduceOp::Sum).expect("bool sum"),
            vec![1, 0, 1]
        );
        assert_eq!(
            reduce_slices(&[&b_a, &b_b], DType::Bool, DistReduceOp::Product).expect("bool prod"),
            vec![0, 0, 1]
        );

        // Complex64 Product: (1 + 2i) * (3 + 4i) = -5 + 10i
        let mut c64_a = Vec::new();
        c64_a.extend_from_slice(&1.0f32.to_le_bytes());
        c64_a.extend_from_slice(&2.0f32.to_le_bytes());
        let mut c64_b = Vec::new();
        c64_b.extend_from_slice(&3.0f32.to_le_bytes());
        c64_b.extend_from_slice(&4.0f32.to_le_bytes());
        let c64_prod = reduce_slices(&[&c64_a, &c64_b], DType::Complex64, DistReduceOp::Product)
            .expect("c64 prod");
        let re = f32::from_le_bytes([c64_prod[0], c64_prod[1], c64_prod[2], c64_prod[3]]);
        let im = f32::from_le_bytes([c64_prod[4], c64_prod[5], c64_prod[6], c64_prod[7]]);
        assert_eq!((re, im), (-5.0, 10.0));

        // Complex128 Avg: ((2 + 4i) + (6 + 8i)) / 2 = 4 + 6i
        let mut c128_a = Vec::new();
        c128_a.extend_from_slice(&2.0f64.to_le_bytes());
        c128_a.extend_from_slice(&4.0f64.to_le_bytes());
        let mut c128_b = Vec::new();
        c128_b.extend_from_slice(&6.0f64.to_le_bytes());
        c128_b.extend_from_slice(&8.0f64.to_le_bytes());
        let c128_avg = reduce_slices(&[&c128_a, &c128_b], DType::Complex128, DistReduceOp::Avg)
            .expect("c128 avg");
        let re128 = f64::from_le_bytes([
            c128_avg[0],
            c128_avg[1],
            c128_avg[2],
            c128_avg[3],
            c128_avg[4],
            c128_avg[5],
            c128_avg[6],
            c128_avg[7],
        ]);
        let im128 = f64::from_le_bytes([
            c128_avg[8],
            c128_avg[9],
            c128_avg[10],
            c128_avg[11],
            c128_avg[12],
            c128_avg[13],
            c128_avg[14],
            c128_avg[15],
        ]);
        assert_eq!((re128, im128), (4.0, 6.0));
    }
}
