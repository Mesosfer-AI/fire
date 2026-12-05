//! C-ABI Tensor lifecycle, metadata inspection, zero-copy views, transfer, and autograd entrypoints.

use std::cell::RefCell;

use fire_tensor::{is_grad_enabled, NoGradGuard, Tensor};
use fire_types::FireError;

use crate::handles::{
    catch_handle, catch_i32, catch_i64, catch_status, decode_device, decode_dtype, encode_device,
    get_tensor, insert_tensor, read_slice, remove_tensor, replace_tensor, write_slice,
};

thread_local! {
    static NO_GRAD_GUARD: RefCell<Option<NoGradGuard>> = const { RefCell::new(None) };
}

/// Creates a float32 tensor from host memory on the target device.
///
/// # Safety
/// `data` must be valid for `data_len` reads and `shape` for `rank` reads when non-zero.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_f32(
    data: *const f32,
    data_len: usize,
    shape: *const usize,
    rank: usize,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let vals = read_slice(data, data_len, "data")?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::from_f32(vals, dims, dev)?)
    })
}

/// Creates an int32 tensor from host memory on the target device.
///
/// # Safety
/// `data` must be valid for `data_len` reads and `shape` for `rank` reads when non-zero.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_i32(
    data: *const i32,
    data_len: usize,
    shape: *const usize,
    rank: usize,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let vals = read_slice(data, data_len, "data")?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::from_i32(vals, dims, dev)?)
    })
}

/// Creates a tensor from raw little-endian bytes for `dtype` on the target device.
///
/// # Safety
/// `data` must be valid for `byte_len` reads when `byte_len > 0` and `shape` for `rank` reads when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_from_bytes(
    data: *const u8,
    byte_len: usize,
    shape: *const usize,
    rank: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let bytes = read_slice(data, byte_len, "data")?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::from_bytes(bytes, dims, dt, dev)?)
    })
}

/// Allocates a zero-initialized tensor of the given shape, dtype, and device.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_zeros(
    shape: *const usize,
    rank: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::zeros(dims, dt, dev)?)
    })
}

/// Allocates a one-initialized tensor of the given shape, dtype, and device.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_ones(
    shape: *const usize,
    rank: usize,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::ones(dims, dt, dev)?)
    })
}

/// Allocates a standard normal random float32 tensor using a deterministic seed.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_randn(
    shape: *const usize,
    rank: usize,
    seed: u64,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(Tensor::randn(dims, seed, dev)?)
    })
}

/// Releases a tensor handle from the FFI registry.
#[no_mangle]
pub extern "C" fn fire_tensor_free(handle: u64) -> i32 {
    catch_status(|| remove_tensor(handle))
}

/// Deep-clones a tensor into independent storage (preserving autograd when enabled).
#[no_mangle]
pub extern "C" fn fire_tensor_clone(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.clone_tensor()?))
}

/// Returns the tensor rank (number of dimensions), or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_rank(handle: u64) -> i64 {
    catch_i64(|| Ok(get_tensor(handle)?.rank() as i64))
}

/// Copies tensor shape dimensions into `out_buf` and returns rank, or `-1` on error.
///
/// # Safety
/// `out_buf` must be valid for writes of at least `max_len` elements when `max_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_shape(
    handle: u64,
    out_buf: *mut usize,
    max_len: usize,
) -> i64 {
    catch_i64(|| {
        let t = get_tensor(handle)?;
        let dims = t.dims();
        if dims.len() > max_len {
            return Err(FireError::InvalidArgument(format!(
                "Output buffer too small for shape: need {}, got {max_len}",
                dims.len()
            )));
        }
        let dst = write_slice(out_buf, dims.len(), "out_buf")?;
        dst.copy_from_slice(dims);
        Ok(dims.len() as i64)
    })
}

/// Copies tensor element strides into `out_buf` and returns rank, or `-1` on error.
///
/// # Safety
/// `out_buf` must be valid for writes of at least `max_len` elements when `max_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_strides(
    handle: u64,
    out_buf: *mut usize,
    max_len: usize,
) -> i64 {
    catch_i64(|| {
        let t = get_tensor(handle)?;
        let strides = t.strides().as_slice();
        if strides.len() > max_len {
            return Err(FireError::InvalidArgument(format!(
                "Output buffer too small for strides: need {}, got {max_len}",
                strides.len()
            )));
        }
        let dst = write_slice(out_buf, strides.len(), "out_buf")?;
        dst.copy_from_slice(strides);
        Ok(strides.len() as i64)
    })
}

/// Returns the element offset into the underlying storage buffer, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_storage_offset(handle: u64) -> i64 {
    catch_i64(|| Ok(get_tensor(handle)?.storage_offset() as i64))
}

/// Returns the unique underlying storage allocation identifier, or `0` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_storage_id(handle: u64) -> u64 {
    catch_handle(|| Ok(get_tensor(handle)?.storage_id()))
}

/// Returns the number of elements in the underlying storage buffer, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_storage_numel(handle: u64) -> i64 {
    catch_i64(|| Ok(get_tensor(handle)?.storage_numel() as i64))
}

/// Returns the mutation version counter of the underlying storage, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_storage_version(handle: u64) -> i64 {
    catch_i64(|| Ok(get_tensor(handle)?.storage_version() as i64))
}

/// Returns `1` if the tensor is a view over shared storage, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_is_view(handle: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(handle)?.is_view())))
}

/// Returns `1` if the tensor is C-contiguous, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_is_contiguous(handle: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(handle)?.is_contiguous())))
}

/// Returns the integer dtype code of the tensor, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_dtype(handle: u64) -> i32 {
    catch_i32(|| Ok(get_tensor(handle)?.dtype() as i32))
}

/// Returns the integer device code of the tensor, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_device(handle: u64) -> i32 {
    catch_i32(|| Ok(encode_device(get_tensor(handle)?.device())))
}

/// Returns the logical element count of the tensor, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_numel(handle: u64) -> i64 {
    catch_i64(|| Ok(get_tensor(handle)?.numel() as i64))
}

/// Returns `1` if gradient tracking is enabled on the tensor, `0` otherwise, or `-1` on error.
#[no_mangle]
pub extern "C" fn fire_tensor_requires_grad(handle: u64) -> i32 {
    catch_i32(|| Ok(i32::from(get_tensor(handle)?.requires_grad())))
}

/// Updates gradient tracking on the tensor handle in-place (rejects non-float `req != 0`).
#[no_mangle]
pub extern "C" fn fire_tensor_set_requires_grad(handle: u64, req: i32) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        replace_tensor(handle, t.with_requires_grad_checked(req != 0)?)
    })
}

/// Returns a detached tensor sharing underlying storage without autograd history.
#[no_mangle]
pub extern "C" fn fire_tensor_detach(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.detach()))
}

/// Transfers a tensor to the target device (returns a new handle).
#[no_mangle]
pub extern "C" fn fire_tensor_to_device(handle: u64, device: i32) -> u64 {
    catch_handle(|| {
        let dev = decode_device(device)?;
        insert_tensor(get_tensor(handle)?.to_device(dev)?)
    })
}

/// Casts a tensor to the target dtype (returns a new handle).
#[no_mangle]
pub extern "C" fn fire_tensor_to_dtype(handle: u64, dtype: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        insert_tensor(get_tensor(handle)?.to_dtype(dt)?)
    })
}

/// Returns a C-contiguous tensor (materializing a copy only if non-contiguous).
#[no_mangle]
pub extern "C" fn fire_tensor_contiguous(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.contiguous()?))
}

/// Copies logical tensor values as `f32` into `out_buf` and returns elements written, or `-1`.
///
/// # Safety
/// `out_buf` must be valid for writes of at least `max_len` elements when `max_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_to_f32(
    handle: u64,
    out_buf: *mut f32,
    max_len: usize,
) -> i64 {
    catch_i64(|| {
        let vals = get_tensor(handle)?.to_f32_vec()?;
        if vals.len() > max_len {
            return Err(FireError::InvalidArgument(format!(
                "Output f32 buffer too small: need {}, got {max_len}",
                vals.len()
            )));
        }
        let dst = write_slice(out_buf, vals.len(), "out_buf")?;
        dst.copy_from_slice(&vals);
        Ok(vals.len() as i64)
    })
}

/// Copies logical tensor values as `i32` into `out_buf` and returns elements written, or `-1`.
///
/// # Safety
/// `out_buf` must be valid for writes of at least `max_len` elements when `max_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_to_i32(
    handle: u64,
    out_buf: *mut i32,
    max_len: usize,
) -> i64 {
    catch_i64(|| {
        let vals = get_tensor(handle)?.to_i32_vec()?;
        if vals.len() > max_len {
            return Err(FireError::InvalidArgument(format!(
                "Output i32 buffer too small: need {}, got {max_len}",
                vals.len()
            )));
        }
        let dst = write_slice(out_buf, vals.len(), "out_buf")?;
        dst.copy_from_slice(&vals);
        Ok(vals.len() as i64)
    })
}

/// Copies logical row-major raw bytes into `out_buf` and returns bytes written, or `-1`.
///
/// # Safety
/// `out_buf` must be valid for writes of at least `max_bytes` bytes when `max_bytes > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_copy_to_bytes(
    handle: u64,
    out_buf: *mut u8,
    max_bytes: usize,
) -> i64 {
    catch_i64(|| {
        let bytes = get_tensor(handle)?.to_bytes()?;
        if bytes.len() > max_bytes {
            return Err(FireError::InvalidArgument(format!(
                "Output byte buffer too small: need {}, got {max_bytes}",
                bytes.len()
            )));
        }
        let dst = write_slice(out_buf, bytes.len(), "out_buf")?;
        dst.copy_from_slice(&bytes);
        Ok(bytes.len() as i64)
    })
}

/// Returns a zero-copy view with a new compatible shape.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_view(handle: u64, shape: *const usize, rank: usize) -> u64 {
    catch_handle(|| {
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(get_tensor(handle)?.view(dims)?)
    })
}

/// Returns a reshaped tensor (zero-copy when compatible, contiguous copy otherwise).
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_reshape(handle: u64, shape: *const usize, rank: usize) -> u64 {
    catch_handle(|| {
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(get_tensor(handle)?.reshape(dims)?)
    })
}

/// Returns a zero-copy transposed view swapping `dim0` and `dim1`.
#[no_mangle]
pub extern "C" fn fire_tensor_transpose(handle: u64, dim0: isize, dim1: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.transpose(dim0, dim1)?))
}

/// Returns a zero-copy narrowed slice along `dim` starting at `start` with `length`.
#[no_mangle]
pub extern "C" fn fire_tensor_narrow(handle: u64, dim: isize, start: usize, length: usize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.narrow(dim, start, length)?))
}

/// Returns a zero-copy expanded view using `stride = 0` on broadcast dimensions.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_expand(handle: u64, shape: *const usize, rank: usize) -> u64 {
    catch_handle(|| {
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(get_tensor(handle)?.expand(dims)?)
    })
}

/// Returns a zero-copy narrowed slice along `dim` starting at signed `start` with `length`.
#[no_mangle]
pub extern "C" fn fire_tensor_narrow_signed(
    handle: u64,
    dim: isize,
    start: isize,
    length: usize,
) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.narrow_signed(dim, start, length)?))
}

/// Returns a zero-copy expanded view supporting `-1` to keep existing dimension sizes.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_expand_signed(
    handle: u64,
    shape: *const isize,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(get_tensor(handle)?.expand_signed(dims)?)
    })
}

/// Returns a zero-copy view supporting at most one `-1` inferred dimension.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_view_signed(
    handle: u64,
    shape: *const isize,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(get_tensor(handle)?.view_signed(dims)?)
    })
}

/// Returns a reshaped tensor supporting at most one `-1` inferred dimension.
///
/// # Safety
/// `shape` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_reshape_signed(
    handle: u64,
    shape: *const isize,
    rank: usize,
) -> u64 {
    catch_handle(|| {
        let dims = read_slice(shape, rank, "shape")?;
        insert_tensor(get_tensor(handle)?.reshape_signed(dims)?)
    })
}

/// Inserts a singleton dimension of size 1 at `dim` (zero-copy view).
#[no_mangle]
pub extern "C" fn fire_tensor_unsqueeze(handle: u64, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.unsqueeze(dim)?))
}

/// Removes all singleton dimensions of size 1 (zero-copy view).
#[no_mangle]
pub extern "C" fn fire_tensor_squeeze(handle: u64) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.squeeze()?))
}

/// Removes dimension `dim` if its size is 1 (zero-copy view).
#[no_mangle]
pub extern "C" fn fire_tensor_squeeze_dim(handle: u64, dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.squeeze_dim(dim)?))
}

/// Flattens dimensions from `start_dim` through `end_dim` inclusive.
#[no_mangle]
pub extern "C" fn fire_tensor_flatten(handle: u64, start_dim: isize, end_dim: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.flatten(start_dim, end_dim)?))
}

/// Selects a single `index` along `dim`, reducing tensor rank by 1 (zero-copy view).
#[no_mangle]
pub extern "C" fn fire_tensor_select(handle: u64, dim: isize, index: isize) -> u64 {
    catch_handle(|| insert_tensor(get_tensor(handle)?.select(dim, index)?))
}

/// Returns a stepped zero-copy slice along `dim`.
#[no_mangle]
pub extern "C" fn fire_tensor_slice(
    handle: u64,
    dim: isize,
    has_start: i32,
    start: isize,
    has_end: i32,
    end: isize,
    step: usize,
) -> u64 {
    catch_handle(|| {
        let start_opt = (has_start != 0).then_some(start);
        let end_opt = (has_end != 0).then_some(end);
        insert_tensor(get_tensor(handle)?.slice(dim, start_opt, end_opt, step)?)
    })
}

/// Permutes tensor dimensions according to `dims` (zero-copy view).
///
/// # Safety
/// `dims` must be valid for reads of `rank` elements when `rank > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_tensor_permute(handle: u64, dims: *const usize, rank: usize) -> u64 {
    catch_handle(|| {
        let order = read_slice(dims, rank, "dims")?;
        insert_tensor(get_tensor(handle)?.permute(order)?)
    })
}

/// Performs in-place `self += alpha * other`, bumping the underlying storage version counter.
#[no_mangle]
pub extern "C" fn fire_tensor_add_scaled_inplace(handle: u64, other: u64, alpha: f32) -> i32 {
    catch_status(|| {
        let a = get_tensor(handle)?;
        let b = get_tensor(other)?;
        a.add_scaled_(&b, alpha)
    })
}

/// Runs reverse-mode automatic differentiation starting from a scalar tensor.
#[no_mangle]
pub extern "C" fn fire_tensor_backward(handle: u64) -> i32 {
    catch_status(|| get_tensor(handle)?.backward())
}

/// Returns a handle to the tensor's accumulated gradient, or `0` if none (with empty error).
#[no_mangle]
pub extern "C" fn fire_tensor_grad(handle: u64) -> u64 {
    catch_handle(|| match get_tensor(handle)?.grad() {
        Some(g) => insert_tensor(g),
        None => Ok(0),
    })
}

/// Sets or clears (`grad_handle == 0`) the gradient stored on a leaf tensor.
#[no_mangle]
pub extern "C" fn fire_tensor_set_grad(handle: u64, grad_handle: u64) -> i32 {
    catch_status(|| {
        let t = get_tensor(handle)?;
        let g = if grad_handle == 0 {
            None
        } else {
            Some(get_tensor(grad_handle)?)
        };
        t.set_grad(g);
        Ok(())
    })
}

/// Clears the gradient attached to a tensor.
#[no_mangle]
pub extern "C" fn fire_tensor_zero_grad(handle: u64) -> i32 {
    catch_status(|| {
        get_tensor(handle)?.zero_grad();
        Ok(())
    })
}

/// Enables (`enabled != 0`) or disables (`enabled == 0`) autograd recording on the current thread.
#[no_mangle]
pub extern "C" fn fire_set_grad_enabled(enabled: i32) -> i32 {
    catch_status(|| {
        NO_GRAD_GUARD.with(|slot| {
            let mut guard = slot.borrow_mut();
            if enabled == 0 {
                if guard.is_none() {
                    *guard = Some(NoGradGuard::new());
                }
            } else {
                *guard = None;
            }
        });
        Ok(())
    })
}

/// Returns `1` if autograd recording is currently enabled on this thread, `0` otherwise.
#[no_mangle]
pub extern "C" fn fire_is_grad_enabled() -> i32 {
    catch_i32(|| Ok(i32::from(is_grad_enabled())))
}
