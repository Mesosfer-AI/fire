//! C-ABI static graph compiler (`fire-compile`), runtime/memory inspection, and string helpers.

use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

use fire_backend::{
    clear_kernel_cache, device_name, empty_cache, execution_stats, igpu_is_available, memory_stats,
    reset_execution_stats, reset_peak_memory, synchronize, BinaryOp, UnaryOp,
};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder};
use fire_types::{FireError, Shape};
use serde_json::json;

use crate::handles::{
    catch_cstring, catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype,
    get_tensor, insert_compiled, insert_graph, insert_joint_graph, insert_tensor, read_slice,
    remove_compiled, remove_joint_graph, remove_tensor, take_graph, with_compiled, with_graph_mut,
    with_joint_graph, write_slice, JointGraphEntry,
};

fn decode_unary_op(code: i32) -> Result<UnaryOp, FireError> {
    match code {
        0 => Ok(UnaryOp::Neg),
        1 => Ok(UnaryOp::Abs),
        2 => Ok(UnaryOp::Exp),
        3 => Ok(UnaryOp::Log),
        4 => Ok(UnaryOp::Sqrt),
        5 => Ok(UnaryOp::Rsqrt),
        6 => Ok(UnaryOp::Silu),
        7 => Ok(UnaryOp::Gelu),
        8 => Ok(UnaryOp::Relu),
        9 => Ok(UnaryOp::Tanh),
        10 => Ok(UnaryOp::Sigmoid),
        11 => Ok(UnaryOp::Sin),
        12 => Ok(UnaryOp::Cos),
        13 => Ok(UnaryOp::Square),
        14 => Ok(UnaryOp::Reciprocal),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown unary op code {code}"
        ))),
    }
}

fn decode_binary_op(code: i32) -> Result<BinaryOp, FireError> {
    match code {
        0 => Ok(BinaryOp::Add),
        1 => Ok(BinaryOp::Sub),
        2 => Ok(BinaryOp::Mul),
        3 => Ok(BinaryOp::Div),
        4 => Ok(BinaryOp::Maximum),
        5 => Ok(BinaryOp::Minimum),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown binary op code {code}"
        ))),
    }
}

/// Allocates a new `GraphBuilder` handle.
#[no_mangle]
pub extern "C" fn fire_graph_new() -> u64 {
    catch_handle(|| insert_graph(GraphBuilder::new()))
}

/// Adds an input node to a `GraphBuilder` and returns its `ValueId`, or `-1` on error.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_input(
    graph: u64,
    shape: *const usize,
    rank: usize,
    dtype: i32,
) -> i64 {
    catch_i64(|| {
        let dims = read_slice(shape, rank, "shape")?;
        let dt = decode_dtype(dtype)?;
        let sh = Shape::new(dims);
        with_graph_mut(graph, |g| Ok(g.input(sh, dt) as i64))
    })
}

/// Adds a unary op node to a `GraphBuilder` and returns its `ValueId`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_graph_unary(graph: u64, op_code: i32, x: usize) -> i64 {
    catch_i64(|| {
        let op = decode_unary_op(op_code)?;
        with_graph_mut(graph, |g| Ok(g.unary(op, x) as i64))
    })
}

/// Adds a binary op node to a `GraphBuilder` and returns its `ValueId`, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_graph_binary(graph: u64, op_code: i32, a: usize, b: usize) -> i64 {
    catch_i64(|| {
        let op = decode_binary_op(op_code)?;
        with_graph_mut(graph, |g| Ok(g.binary(op, a, b)? as i64))
    })
}

/// Adds a matrix multiplication node to a `GraphBuilder` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_matmul(graph: u64, a: usize, b: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.matmul(a, b)? as i64)))
}

/// Adds an RMSNorm node to a `GraphBuilder` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_rms_norm(graph: u64, x: usize, weight: usize, eps: f32) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.rms_norm(x, weight, eps)? as i64)))
}

/// Adds a softmax node to a `GraphBuilder` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_softmax(graph: u64, x: usize, dim: isize) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.softmax(x, dim)? as i64)))
}

/// Adds a LayerNorm node to a `GraphBuilder` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_add_layer_norm(
    graph: u64,
    x: usize,
    weight: usize,
    bias: usize,
    eps: f32,
) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.layer_norm(x, weight, bias, eps)? as i64)))
}

/// Adds a CrossEntropy loss node to a `GraphBuilder` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_add_cross_entropy(graph: u64, logits: usize, targets: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.cross_entropy(logits, targets)? as i64)))
}

/// Consumes a `GraphBuilder` and compiles a joint AOT forward+backward `CompiledTrainingGraph`.
///
/// Each entry in `param_inputs[0..num_param_inputs]` must be a graph input `ValueId` returned by
/// `fire_graph_input`; gradient outputs are returned in the exact caller-specified order.
///
/// # Safety
/// `param_inputs` must be valid for reads of `num_param_inputs` elements when `num_param_inputs > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_compile_training(
    graph: u64,
    loss_output: usize,
    param_inputs: *const usize,
    num_param_inputs: usize,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let target_device = decode_device(device)?;
        let raw_ids = read_slice(param_inputs, num_param_inputs, "param_inputs")?;
        let builder = take_graph(graph)?;
        let ir = builder.finish(loss_output)?;
        let mut requested_slots = Vec::with_capacity(raw_ids.len());
        for &vid in raw_ids {
            let Some(slot) = ir.input_ids.iter().position(|&id| id == vid) else {
                return Err(FireError::InvalidArgument(format!(
                    "param_inputs entry {vid} is not a graph input ValueId"
                )));
            };
            if requested_slots.contains(&slot) {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate param_inputs ValueId {vid} (input slot {slot})"
                )));
            }
            requested_slots.push(slot);
        }
        let compiled = compile_training_graph(ir, requested_slots.clone())?;
        insert_joint_graph(JointGraphEntry {
            graph: compiled,
            requested_slots,
            device: target_device,
        })
    })
}

/// Runs one forward+backward step of a `CompiledTrainingGraph`, returning the scalar loss handle
/// and writing parameter gradient handles into `out_grads[0..num_grads]` in requested order
/// (`0` for disconnected/unused parameters).
///
/// # Safety
/// `inputs` must be valid for `num_inputs` reads; `out_grads` must be valid for `num_grads` writes.
#[no_mangle]
pub unsafe extern "C" fn fire_joint_graph_run_step(
    handle: u64,
    inputs: *const u64,
    num_inputs: usize,
    out_grads: *mut u64,
    num_grads: usize,
) -> u64 {
    catch_handle(|| {
        let in_ids = read_slice(inputs, num_inputs, "inputs")?;
        let grad_slots = write_slice(out_grads, num_grads, "out_grads")?;
        let mut owned = Vec::with_capacity(in_ids.len());
        for &id in in_ids {
            owned.push(get_tensor(id)?);
        }

        let (loss, mut input_grads, requested_slots) = with_joint_graph(handle, |entry| {
            let explicit_slots = if entry.requested_slots.is_empty() {
                None
            } else {
                if num_grads != entry.requested_slots.len() {
                    return Err(FireError::InvalidArgument(format!(
                        "fire_joint_graph_run_step expected num_grads={}, got {num_grads}",
                        entry.requested_slots.len()
                    )));
                }
                Some(entry.requested_slots.clone())
            };

            let mut placed = Vec::with_capacity(owned.len());
            for t in &owned {
                if t.device() != entry.device {
                    placed.push(fire_tensor::no_grad(|| t.detach().to_device(entry.device))?);
                } else {
                    placed.push(t.clone());
                }
            }
            let refs: Vec<&fire_tensor::Tensor> = placed.iter().collect();
            let (loss, input_grads, _report) = entry.graph.run_step(&refs)?;

            if explicit_slots.is_none() && num_grads != 0 && num_grads != input_grads.len() {
                return Err(FireError::InvalidArgument(format!(
                    "fire_joint_graph_run_step expected num_grads=0 (or {}), got {num_grads}",
                    input_grads.len()
                )));
            }
            Ok((loss, input_grads, explicit_slots))
        })?;

        let loss_h = insert_tensor(loss)?;
        let mut inserted_grads: Vec<u64> = Vec::with_capacity(num_grads);
        let write_res: Result<(), FireError> = (|| {
            if let Some(slots) = requested_slots {
                for (out_idx, slot) in slots.into_iter().enumerate() {
                    if let Some(g) = input_grads.get_mut(slot).and_then(Option::take) {
                        let gh = insert_tensor(g)?;
                        inserted_grads.push(gh);
                        grad_slots[out_idx] = gh;
                    } else {
                        grad_slots[out_idx] = 0;
                    }
                }
            } else if num_grads == input_grads.len() {
                for (out_idx, maybe_g) in input_grads.into_iter().enumerate() {
                    if let Some(g) = maybe_g {
                        let gh = insert_tensor(g)?;
                        inserted_grads.push(gh);
                        grad_slots[out_idx] = gh;
                    } else {
                        grad_slots[out_idx] = 0;
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = write_res {
            let _ = remove_tensor(loss_h);
            for gh in inserted_grads {
                let _ = remove_tensor(gh);
            }
            for slot in grad_slots.iter_mut() {
                *slot = 0;
            }
            return Err(err);
        }
        Ok(loss_h)
    })
}

/// Returns the JSON compilation and joint memory planning report for a `CompiledTrainingGraph`.
#[no_mangle]
pub extern "C" fn fire_joint_graph_report_json(handle: u64) -> *mut c_char {
    catch_cstring(|| {
        with_joint_graph(handle, |entry| {
            let r = entry.graph.report();
            Ok(json!({
                "fwd_nodes": r.fwd_nodes,
                "bwd_nodes": r.bwd_nodes,
                "fused_ops": r.fused_ops,
                "peak_planned_bytes": r.peak_planned_bytes,
                "naive_bytes": r.naive_bytes,
                "saved_activation_count": r.saved_activation_count,
            })
            .to_string())
        })
    })
}

/// Releases a `CompiledTrainingGraph` handle.
#[no_mangle]
pub extern "C" fn fire_joint_graph_free(handle: u64) -> i32 {
    catch_status(|| remove_joint_graph(handle))
}

/// Consumes a `GraphBuilder`, runs fusion + memory planning, and returns a `CompiledGraph` handle.
#[no_mangle]
pub extern "C" fn fire_graph_compile(graph: u64, output: usize, device: i32) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let builder = take_graph(graph)?;
        let ir = builder.finish(output)?;
        let compiled = CompiledGraph::compile(ir, dev)?;
        insert_compiled(compiled)
    })
}

/// Releases an uncompiled `GraphBuilder` handle if it was not passed to `fire_graph_compile`.
#[no_mangle]
pub extern "C" fn fire_graph_free(graph: u64) -> i32 {
    catch_status(|| {
        if graph != 0 {
            let _ = take_graph(graph);
        }
        Ok(())
    })
}

/// Runs a compiled graph with the provided input tensor handles and returns an output handle.
///
/// # Safety
/// `inputs` must be valid for reads of `num_inputs` elements when `num_inputs > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_compiled_run(
    compiled: u64,
    inputs: *const u64,
    num_inputs: usize,
) -> u64 {
    catch_handle(|| {
        let ids = read_slice(inputs, num_inputs, "inputs")?;
        let mut owned = Vec::with_capacity(ids.len());
        for &id in ids {
            owned.push(get_tensor(id)?);
        }
        let refs: Vec<&fire_tensor::Tensor> = owned.iter().collect();
        let out = with_compiled(compiled, |c| c.run(&refs))?;
        insert_tensor(out)
    })
}

/// Returns the JSON compilation report (timings, fusion groups, static memory plan) for a graph.
#[no_mangle]
pub extern "C" fn fire_compiled_report_json(compiled: u64) -> *mut c_char {
    catch_cstring(|| {
        with_compiled(compiled, |c| {
            let r = c.report();
            let mp = &r.memory_plan;
            let payload = json!({
                "compile_phase_ms": r.compile_phase_ms,
                "kernel_compile_ms": r.kernel_compile_ms,
                "kernel_cache_hit": r.kernel_cache_hit,
                "fused_groups": r.fused_groups,
                "device": r.device.as_str(),
                "memory_plan": {
                    "num_ssa_intermediates": mp.num_ssa_intermediates,
                    "num_allocated_slots": mp.num_allocated_slots,
                    "unplanned_bytes": mp.unplanned_bytes,
                    "planned_peak_bytes": mp.planned_peak_bytes,
                    "bytes_saved_pct": mp.bytes_saved_pct,
                }
            });
            Ok(payload.to_string())
        })
    })
}

/// Releases a `CompiledGraph` handle.
#[no_mangle]
pub extern "C" fn fire_compiled_free(compiled: u64) -> i32 {
    catch_status(|| remove_compiled(compiled))
}

/// Returns `1` if an OpenCL iGPU backend is available on this host, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_igpu_is_available() -> i32 {
    catch_i32(|| Ok(i32::from(igpu_is_available())))
}

/// Returns a JSON object `{"device": "...", "name": "..."}` describing the requested device.
#[no_mangle]
pub extern "C" fn fire_device_name_json(device: i32) -> *mut c_char {
    catch_cstring(|| {
        let dev = decode_device(device)?;
        Ok(json!({
            "device": dev.as_str(),
            "name": device_name(dev),
        })
        .to_string())
    })
}

/// Returns a JSON snapshot of active, peak, and pooled allocator memory bytes for `device`.
#[no_mangle]
pub extern "C" fn fire_memory_stats_json(device: i32) -> *mut c_char {
    catch_cstring(|| {
        let dev = decode_device(device)?;
        let s = memory_stats(dev);
        Ok(json!({
            "device": dev.as_str(),
            "active_bytes": s.active_bytes,
            "peak_active_bytes": s.peak_active_bytes,
            "reserved_pooled_bytes": s.reserved_pooled_bytes,
            "alloc_calls": s.alloc_calls,
            "pool_hits": s.pool_hits,
        })
        .to_string())
    })
}

/// Resets the tracked peak active memory watermark for `device`.
#[no_mangle]
pub extern "C" fn fire_reset_peak_memory(device: i32) -> i32 {
    catch_status(|| {
        let dev = decode_device(device)?;
        reset_peak_memory(dev);
        Ok(())
    })
}

/// Releases idle pooled memory blocks back to the OS/runtime for `device`.
#[no_mangle]
pub extern "C" fn fire_empty_cache(device: i32) -> i32 {
    catch_status(|| {
        let dev = decode_device(device)?;
        empty_cache(dev);
        Ok(())
    })
}

/// Clears both in-memory and on-disk compiled OpenCL kernel caches.
#[no_mangle]
pub extern "C" fn fire_clear_kernel_cache() -> i32 {
    catch_status(|| {
        clear_kernel_cache();
        Ok(())
    })
}

/// Synchronizes the target device queue (e.g., `clFinish` on OpenCL iGPU).
#[no_mangle]
pub extern "C" fn fire_synchronize(device: i32) -> i32 {
    catch_status(|| synchronize(decode_device(device)?))
}

/// Returns a JSON snapshot of backend execution counters and kernel cache provenance.
#[no_mangle]
pub extern "C" fn fire_execution_stats_json() -> *mut c_char {
    catch_cstring(|| {
        let s = execution_stats();
        Ok(json!({
            "cpu_ops": s.cpu_ops,
            "igpu_ops": s.igpu_ops,
            "meta_ops": s.meta_ops,
            "cpu_fallback_ops": s.cpu_fallback_ops,
            "last_kernel_compile_us": s.last_kernel_compile_us,
            "last_kernel_cache_hit": s.last_kernel_cache_hit,
        })
        .to_string())
    })
}

/// Resets global backend execution counters to zero.
#[no_mangle]
pub extern "C" fn fire_reset_execution_stats() -> i32 {
    catch_status(|| {
        reset_execution_stats();
        Ok(())
    })
}

/// Frees a heap-allocated C string returned by any `fire_*_json` FFI function.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by this library and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn fire_string_free(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(CString::from_raw(ptr));
    }));
}
