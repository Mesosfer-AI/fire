//! C-ABI entrypoints for stateful RNG (`Generator`), tensor factories, in-place mutations,
//! shape combinations, boolean comparisons, indexing, and sorting.

use std::sync::{Mutex, OnceLock};

use fire_tensor::{CompareOp, Tensor};
use fire_types::{FireError, FireResult, Generator};

use crate::handles::{
    catch_handle, catch_i32, catch_status, decode_device, decode_dtype, get_tensor,
    insert_generator, insert_tensor, read_slice, remove_generator, remove_tensor,
    with_generator_mut,
};

static DEFAULT_GENERATOR: OnceLock<Mutex<Generator>> = OnceLock::new();

fn with_gen_or_default<F, R>(gen_handle: u64, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    if gen_handle == 0 {
        let mut g = DEFAULT_GENERATOR
            .get_or_init(|| Mutex::new(Generator::new(0)))
            .lock()
            .map_err(|_| FireError::BackendError("Poisoned default generator lock".into()))?;
        f(&mut g)
    } else {
        with_generator_mut(gen_handle, f)
    }
}

fn decode_compare_op(code: i32) -> FireResult<CompareOp> {
    match code {
        0 => Ok(CompareOp::Eq),
        1 => Ok(CompareOp::Ne),
        2 => Ok(CompareOp::Lt),
        3 => Ok(CompareOp::Le),
        4 => Ok(CompareOp::Gt),
        5 => Ok(CompareOp::Ge),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown compare op code {code}"
        ))),
    }
}

unsafe fn collect_tensors(handles: *const u64, count: usize) -> FireResult<Vec<Tensor>> {
    let ids = read_slice(handles, count, "handles")?;
    let mut out = Vec::with_capacity(ids.len());
    for &id in ids {
        out.push(get_tensor(id)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Stateful PRNG (`Generator`)
// ---------------------------------------------------------------------------

/// Creates a new deterministic PRNG `Generator` seeded with `seed`.
#[no_mangle]
pub extern "C" fn fire_generator_new(seed: u64) -> u64 {
    catch_handle(|| insert_generator(Generator::new(seed)))
}

/// Releases a `Generator` handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_generator_free(handle: u64) -> i32 {
    catch_status(|| remove_generator(handle))
}

/// Resets a `Generator` handle to a new deterministic `seed`.
#[no_mangle]
pub extern "C" fn fire_generator_manual_seed(handle: u64, seed: u64) -> i32 {
    catch_status(|| {
        with_generator_mut(handle, |g| {
            g.manual_seed(seed);
            Ok(())
        })
    })
}

/// Returns the initial seed last set on a `Generator` handle (check `fire_last_error` if `0`).
#[no_mangle]
pub extern "C" fn fire_generator_initial_seed(handle: u64) -> u64 {
    catch_handle(|| with_generator_mut(handle, |g| Ok(g.initial_seed())))
}

/// Returns the internal 64-bit PRNG state of a `Generator` handle (check `fire_last_error` if `0`).
#[no_mangle]
pub extern "C" fn fire_generator_get_state(handle: u64) -> u64 {
    catch_handle(|| with_generator_mut(handle, |g| Ok(g.get_state())))
}

/// Restores the internal 64-bit PRNG state of a `Generator` handle.
#[no_mangle]
pub extern "C" fn fire_generator_set_state(handle: u64, state: u64) -> i32 {
    catch_status(|| {
        with_generator_mut(handle, |g| {
            g.set_state(state);
            Ok(())
        })
    })
}

// ---------------------------------------------------------------------------
// Factories & In-place Mutations
// ---------------------------------------------------------------------------

/// Allocates an uninitialized/zeroed tensor of `shape`, `dtype`, and `device`.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_empty(
    shape: *const usize,
    rank: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::empty(dims, dt, dev)?)
    })
}

/// Allocates a tensor of `shape` filled with scalar `val` in `dtype` on `device`.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_full_dtype(
    shape: *const usize,
    rank: usize,
    val: f64,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::full_with_dtype(dims, val, dt, dev)?)
    })
}

/// Allocates a tensor of `shape` filled with exact integer `val` in `dtype` on `device`.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_full_i64(
    shape: *const usize,
    rank: usize,
    val: i64,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::full_i64(dims, val, dt, dev)?)
    })
}

/// Creates a 1D tensor with evenly spaced values in `[start, end)` spaced by `step`.
#[no_mangle]
pub extern "C" fn fire_tensor_arange(
    start: f64,
    end: f64,
    step: f64,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        insert_tensor(Tensor::arange(start, end, step, dt, dev)?)
    })
}

/// Creates a 1D integer tensor with exact `i64` arithmetic in `[start, end)` spaced by `step`.
#[no_mangle]
pub extern "C" fn fire_tensor_arange_i64(
    start: i64,
    end: i64,
    step: i64,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        insert_tensor(Tensor::arange_i64(start, end, step, dt, dev)?)
    })
}

/// Creates a 1D tensor of `steps` evenly spaced points from `start` to `end` inclusive.
#[no_mangle]
pub extern "C" fn fire_tensor_linspace(
    start: f64,
    end: f64,
    steps: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        insert_tensor(Tensor::linspace(start, end, steps, dt, dev)?)
    })
}

/// Creates a uniform `[0, 1)` `F32` tensor using `gen_handle` (or the default generator if `0`).
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_rand_gen(
    shape: *const usize,
    rank: usize,
    gen_handle: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        let t = with_gen_or_default(gen_handle, |g| Tensor::rand_with_gen(dims, g, dev))?;
        insert_tensor(t)
    })
}

/// Creates a standard normal `N(0, 1)` `F32` tensor using `gen_handle` (or default if `0`).
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_randn_gen(
    shape: *const usize,
    rank: usize,
    gen_handle: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        let t = with_gen_or_default(gen_handle, |g| Tensor::randn_with_gen(dims, g, dev))?;
        insert_tensor(t)
    })
}

/// Creates a random integer tensor in `[low, high)` using `gen_handle` (or default if `0`).
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_randint_gen(
    shape: *const usize,
    rank: usize,
    low: i64,
    high: i64,
    dtype: i32,
    gen_handle: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        let t = with_gen_or_default(gen_handle, |g| {
            Tensor::randint_with_gen(dims, low, high, dt, g, dev)
        })?;
        insert_tensor(t)
    })
}

/// Creates a Bernoulli random tensor with probability `p` using `gen_handle` (or default if `0`).
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_bernoulli_gen(
    shape: *const usize,
    rank: usize,
    p: f32,
    dtype: i32,
    gen_handle: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        let t = with_gen_or_default(gen_handle, |g| {
            Tensor::bernoulli_with_gen(dims, p, dt, g, dev)
        })?;
        insert_tensor(t)
    })
}

/// Draws `num_samples` indices per row from multinomial weights `probs`.
#[no_mangle]
pub extern "C" fn fire_tensor_multinomial(
    probs: u64,
    num_samples: usize,
    replacement: i32,
    gen_handle: u64,
) -> u64 {
    catch_handle(|| {
        let t = get_tensor(probs)?;
        let out = with_gen_or_default(gen_handle, |g| {
            t.multinomial(num_samples, replacement != 0, g)
        })?;
        insert_tensor(out)
    })
}

/// Fills a tensor in-place with scalar `val`, bumping its storage version counter.
#[no_mangle]
pub extern "C" fn fire_tensor_fill_inplace(handle: u64, val: f64) -> i32 {
    catch_status(|| get_tensor(handle)?.fill_(val))
}

/// Fills a tensor in-place with exact integer `val`, bumping its storage version counter.
#[no_mangle]
pub extern "C" fn fire_tensor_fill_i64_inplace(handle: u64, val: i64) -> i32 {
    catch_status(|| get_tensor(handle)?.fill_i64_(val))
}

/// Zeros a tensor in-place, bumping its storage version counter.
#[no_mangle]
pub extern "C" fn fire_tensor_zero_inplace(handle: u64) -> i32 {
    catch_status(|| get_tensor(handle)?.zero_())
}

/// Copies `src` into `handle` in-place (with broadcasting), bumping storage version.
#[no_mangle]
pub extern "C" fn fire_tensor_copy_inplace(handle: u64, src: u64) -> i32 {
    catch_status(|| {
        let dst = get_tensor(handle)?;
        let s = get_tensor(src)?;
        dst.copy_(&s)
    })
}

/// Fills a tensor in-place with uniform samples in `[low, high)`.
#[no_mangle]
pub extern "C" fn fire_tensor_uniform_inplace(
    handle: u64,
    low: f32,
    high: f32,
    gen_handle: u64,
) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        with_gen_or_default(gen_handle, |g| t.uniform_(low, high, g))
    })
}

/// Fills a tensor in-place with normal `N(mean, std^2)` samples.
#[no_mangle]
pub extern "C" fn fire_tensor_normal_inplace(
    handle: u64,
    mean: f32,
    std: f32,
    gen_handle: u64,
) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        with_gen_or_default(gen_handle, |g| t.normal_(mean, std, g))
    })
}

// ---------------------------------------------------------------------------
// Shape & Structural Ops
// ---------------------------------------------------------------------------

/// Concatenates `count` tensors along dimension `dim`.
///
/// # Safety
/// `handles` must be valid for reads of `count` elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_op_cat(handles: *const u64, count: usize, dim: isize) -> u64 {
    catch_handle(|| {
        let tensors = collect_tensors(handles, count)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(Tensor::cat(&refs, dim)?)
    })
}

/// Stacks `count` tensors along a newly inserted dimension `dim`.
///
/// # Safety
/// `handles` must be valid for reads of `count` elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_op_stack(handles: *const u64, count: usize, dim: isize) -> u64 {
    catch_handle(|| {
        let tensors = collect_tensors(handles, count)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(Tensor::stack(&refs, dim)?)
    })
}

/// Repeats each element `repeats` times consecutively along dimension `dim`.
#[no_mangle]
pub extern "C" fn fire_op_repeat_interleave(x: u64, repeats: usize, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.repeat_interleave(repeats, dim)?))
}

/// Returns the upper-triangular part of a matrix (or batch of matrices) with offset `diagonal`.
#[no_mangle]
pub extern "C" fn fire_op_triu(x: u64, diagonal: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.triu(diagonal)?))
}

/// Returns the lower-triangular part of a matrix (or batch of matrices) with offset `diagonal`.
#[no_mangle]
pub extern "C" fn fire_op_tril(x: u64, diagonal: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.tril(diagonal)?))
}

// ---------------------------------------------------------------------------
// Comparisons & Logical Ops
// ---------------------------------------------------------------------------

/// Compares two tensors (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`), returning a `Bool` tensor.
#[no_mangle]
pub extern "C" fn fire_op_compare(code: i32, a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let op = decode_compare_op(code)?;
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(ta.compare(op, &tb)?)
    })
}

/// Compares a tensor against scalar `val` (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`).
#[no_mangle]
pub extern "C" fn fire_op_compare_scalar(code: i32, a: u64, val: f64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let out = match code {
            0 => ta.eq_scalar(val)?,
            1 => ta.ne_scalar(val)?,
            2 => ta.lt_scalar(val)?,
            3 => ta.le_scalar(val)?,
            4 => ta.gt_scalar(val)?,
            5 => ta.ge_scalar(val)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown compare op code {code}"
                )))
            }
        };
        insert_tensor(out)
    })
}

/// Compares a tensor against an exact `i64` scalar (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`).
#[no_mangle]
pub extern "C" fn fire_op_compare_scalar_i64(op_code: i32, a: u64, val: i64) -> u64 {
    catch_handle(|| {
        let op = decode_compare_op(op_code)?;
        let ta = get_tensor(a)?;
        insert_tensor(ta.compare_scalar_i64(op, val)?)
    })
}

/// Returns a `Bool` tensor indicating NaN elements.
#[no_mangle]
pub extern "C" fn fire_op_isnan(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.isnan()?))
}

/// Returns a `Bool` tensor indicating infinite elements.
#[no_mangle]
pub extern "C" fn fire_op_isinf(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.isinf()?))
}

/// Elementwise logical negation, returning a `Bool` tensor.
#[no_mangle]
pub extern "C" fn fire_op_logical_not(x: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(x)?.logical_not()?))
}

/// Broadcasting elementwise logical AND, returning a `Bool` tensor.
#[no_mangle]
pub extern "C" fn fire_op_logical_and(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.logical_and(&get_tensor(b)?)?))
}

/// Broadcasting elementwise logical OR, returning a `Bool` tensor.
#[no_mangle]
pub extern "C" fn fire_op_logical_or(a: u64, b: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(a)?.logical_or(&get_tensor(b)?)?))
}

/// Returns `1` if `any` (`is_all == 0`) or `all` (`is_all != 0`) elements are truthy, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_op_any_all(handle: u64, is_all: i32) -> i32 {
    catch_i32(|| {
        let t = get_tensor(handle)?;
        let res = if is_all != 0 { t.all()? } else { t.any()? };
        Ok(i32::from(res))
    })
}

/// Reduces `any` (`is_all == 0`) or `all` (`is_all != 0`) over all elements into a 0-D `Bool` tensor.
#[no_mangle]
pub extern "C" fn fire_op_any_all_tensor(handle: u64, is_all: i32) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let out = if is_all != 0 {
            t.all_tensor()?
        } else {
            t.any_tensor()?
        };
        insert_tensor(out)
    })
}

/// Reduces `any` (`is_all == 0`) or `all` (`is_all != 0`) along `dim`, returning a `Bool` tensor.
#[no_mangle]
pub extern "C" fn fire_op_any_all_dim(handle: u64, dim: isize, keepdim: i32, is_all: i32) -> u64 {
    catch_handle(|| {
        let t = get_tensor(handle)?;
        let kd = keepdim != 0;
        let out = if is_all != 0 {
            t.all_dim(dim, kd)?
        } else {
            t.any_dim(dim, kd)?
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// Indexing & Sorting
// ---------------------------------------------------------------------------

/// Selects elements from `x` where `cond` is true, else from `y` (broadcasting supported).
#[no_mangle]
pub extern "C" fn fire_op_where(cond: u64, x: u64, y: u64) -> u64 {
    catch_handle(|| {
        let tc = get_tensor(cond)?;
        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        insert_tensor(Tensor::where_cond(&tc, &tx, &ty)?)
    })
}

/// Returns a copy of `x` with elements filled with `value` where `mask` is true.
#[no_mangle]
pub extern "C" fn fire_op_masked_fill(x: u64, mask: u64, value: f64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tm = get_tensor(mask)?;
        insert_tensor(tx.masked_fill(&tm, value)?)
    })
}

/// Fills elements of `x` in-place with `value` where `mask` is true, bumping storage version.
#[no_mangle]
pub extern "C" fn fire_op_masked_fill_inplace(x: u64, mask: u64, value: f64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(x)?;
        let tm = get_tensor(mask)?;
        tx.masked_fill_(&tm, value)
    })
}

/// Returns a copy of `handle` with elements filled with exact integer `value` where `mask` is true.
#[no_mangle]
pub extern "C" fn fire_op_masked_fill_i64(handle: u64, mask: u64, value: i64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(handle)?;
        let tm = get_tensor(mask)?;
        insert_tensor(tx.masked_fill_i64(&tm, value)?)
    })
}

/// Fills elements of `handle` in-place with exact integer `value` where `mask` is true.
#[no_mangle]
pub extern "C" fn fire_op_masked_fill_i64_inplace(handle: u64, mask: u64, value: i64) -> i32 {
    catch_status(|| {
        let tx = get_tensor(handle)?;
        let tm = get_tensor(mask)?;
        tx.masked_fill_i64_(&tm, value)
    })
}

/// Selects elements from `handle` where `mask` is true into a 1D tensor.
#[no_mangle]
pub extern "C" fn fire_op_masked_select(handle: u64, mask: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(handle)?;
        let tm = get_tensor(mask)?;
        insert_tensor(tx.masked_select(&tm)?)
    })
}

/// Selects slices along `dim` using 1D integer tensor `index`.
#[no_mangle]
pub extern "C" fn fire_op_index_select(x: u64, dim: isize, index: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        insert_tensor(tx.index_select(dim, &ti)?)
    })
}

/// Gathers values along `dim` specified by integer tensor `index`.
#[no_mangle]
pub extern "C" fn fire_op_gather(x: u64, dim: isize, index: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        insert_tensor(tx.gather(dim, &ti)?)
    })
}

/// Out-of-place scatter-add accumulating `src` into a copy of `x` at positions `index` along `dim`.
#[no_mangle]
pub extern "C" fn fire_op_scatter_add(x: u64, dim: isize, index: u64, src: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ti = get_tensor(index)?;
        let ts = get_tensor(src)?;
        insert_tensor(tx.scatter_add(dim, &ti, &ts)?)
    })
}

/// Returns top-`k` values along `dim` and writes the index tensor handle into `out_indices`.
///
/// # Safety
/// `out_indices` must be a valid non-null writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_op_topk(
    x: u64,
    k: usize,
    dim: isize,
    largest: i32,
    sorted: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        if out_indices.is_null() {
            return Err(FireError::InvalidArgument(
                "Null out_indices pointer for fire_op_topk".into(),
            ));
        }
        let (values, indices) = get_tensor(x)?.topk(k, dim, largest != 0, sorted != 0)?;
        let val_handle = insert_tensor(values)?;
        match insert_tensor(indices) {
            Ok(idx_handle) => {
                *out_indices = idx_handle;
                Ok(val_handle)
            }
            Err(err) => {
                let _ = remove_tensor(val_handle);
                Err(err)
            }
        }
    })
}

/// Sorts `x` along `dim`, returning sorted values and writing the index handle into `out_indices`.
///
/// # Safety
/// `out_indices` must be a valid non-null writable pointer to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_op_sort(
    x: u64,
    dim: isize,
    descending: i32,
    out_indices: *mut u64,
) -> u64 {
    catch_handle(|| {
        if out_indices.is_null() {
            return Err(FireError::InvalidArgument(
                "Null out_indices pointer for fire_op_sort".into(),
            ));
        }
        let (values, indices) = get_tensor(x)?.sort(dim, descending != 0)?;
        let val_handle = insert_tensor(values)?;
        match insert_tensor(indices) {
            Ok(idx_handle) => {
                *out_indices = idx_handle;
                Ok(val_handle)
            }
            Err(err) => {
                let _ = remove_tensor(val_handle);
                Err(err)
            }
        }
    })
}

/// Returns indices that sort `handle` along `dim`.
#[no_mangle]
pub extern "C" fn fire_op_argsort(handle: u64, dim: isize, descending: i32) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.argsort(dim, descending != 0)?))
}

/// Raises each element of `handle` to the floating-point scalar power `exp`.
#[no_mangle]
pub extern "C" fn fire_op_pow_scalar(handle: u64, exp: f64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.pow_scalar(exp)?))
}

/// Raises elements of `handle` to elementwise powers in `exp` (with broadcasting).
#[no_mangle]
pub extern "C" fn fire_op_pow_tensor(handle: u64, exp: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(handle)?;
        let te = get_tensor(exp)?;
        insert_tensor(tx.pow_tensor(&te)?)
    })
}
