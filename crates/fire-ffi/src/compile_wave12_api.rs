//! Wave 12 C-ABI `GraphBuilder` entrypoints exposing all 15 new static SSA compiler IR ops
//! (`Permute`, `Slice`, `Select`, `Unsqueeze`, `Squeeze`, `Cat`, `Stack`, `LogSoftmax`,
//! `LogSumExp`, `Amax`, `Amin`, `Conv3d`, `Interpolate`, `GridSample`, `Addcmul`) on `u64`
//! `GraphBuilder` handles matching `compile_api.rs`.

use std::os::raw::c_int;

use fire_types::FireResult;

use crate::handles::{catch_i64, read_slice, with_graph_mut};

/// Reads a fixed 3-element `usize` array from a C pointer.
///
/// # Safety
/// `ptr` must be valid and aligned for reads of 3 `usize` elements.
unsafe fn read_array3(ptr: *const usize, name: &str) -> FireResult<[usize; 3]> {
    // SAFETY: Caller guarantees `ptr` is readable for 3 `usize` elements; `read_slice` validates
    // non-null, alignment, and byte-length overflow.
    let s = unsafe { read_slice(ptr, 3, name)? };
    Ok([s[0], s[1], s[2]])
}

/// Appends a dimension permutation node (`IrOp::Permute`) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `dims` must be valid for reads of `ndim` elements when `ndim > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_permute(
    graph: u64,
    input: usize,
    dims: *const usize,
    ndim: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndim` elements when `ndim > 0`.
        let dims_vec = unsafe { read_slice(dims, ndim, "dims")? }.to_vec();
        with_graph_mut(graph, |g| Ok(g.permute(input, dims_vec)? as i64))
    })
}

/// Appends a strided slice node (`IrOp::Slice`) along `dim` over `[start, end)` with `step` and
/// returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_slice(
    graph: u64,
    input: usize,
    dim: usize,
    start: usize,
    end: usize,
    step: usize,
) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.slice(input, dim, start, end, step)? as i64)))
}

/// Appends a dimension-removing index select node (`IrOp::Select`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_select(graph: u64, input: usize, dim: usize, index: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.select(input, dim, index)? as i64)))
}

/// Appends a size-1 axis insertion node (`IrOp::Unsqueeze`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_unsqueeze(graph: u64, input: usize, dim: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.unsqueeze(input, dim)? as i64)))
}

/// Appends a squeeze node (`IrOp::Squeeze`; `has_dim == 0` squeezes all size-1 axes) and returns
/// its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_squeeze(graph: u64, input: usize, has_dim: c_int, dim: usize) -> i64 {
    catch_i64(|| {
        let dim_opt = (has_dim != 0).then_some(dim);
        with_graph_mut(graph, |g| Ok(g.squeeze(input, dim_opt)? as i64))
    })
}

/// Appends a concatenation node (`IrOp::Cat`) joining `inputs[0..count]` along `dim` and returns
/// its `ValueId`, or `-1`.
///
/// # Safety
/// `inputs` must be valid for reads of `count` `ValueId` (`usize`) elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_cat(
    graph: u64,
    inputs: *const usize,
    count: usize,
    dim: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `inputs` is readable for `count` elements when `count > 0`.
        let in_vec = unsafe { read_slice(inputs, count, "inputs")? }.to_vec();
        with_graph_mut(graph, |g| Ok(g.cat(in_vec, dim)? as i64))
    })
}

/// Appends a stack node (`IrOp::Stack`) joining `inputs[0..count]` along new axis `dim` and
/// returns its `ValueId`, or `-1`.
///
/// # Safety
/// `inputs` must be valid for reads of `count` `ValueId` (`usize`) elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_stack(
    graph: u64,
    inputs: *const usize,
    count: usize,
    dim: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `inputs` is readable for `count` elements when `count > 0`.
        let in_vec = unsafe { read_slice(inputs, count, "inputs")? }.to_vec();
        with_graph_mut(graph, |g| Ok(g.stack(in_vec, dim)? as i64))
    })
}

/// Appends a numerically stable `log_softmax` node (`IrOp::LogSoftmax`) along `dim` and returns
/// its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_log_softmax(graph: u64, input: usize, dim: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph, |g| Ok(g.log_softmax(input, dim)? as i64)))
}

/// Appends a numerically stable `logsumexp` reduction node (`IrOp::LogSumExp`) over `dims[0..ndims]`
/// (empty = all axes) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `dims` must be valid for reads of `ndims` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_logsumexp(
    graph: u64,
    input: usize,
    dims: *const usize,
    ndims: usize,
    keepdim: c_int,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
        let dims_vec = unsafe { read_slice(dims, ndims, "dims")? }.to_vec();
        with_graph_mut(graph, |g| {
            Ok(g.logsumexp(input, dims_vec, keepdim != 0)? as i64)
        })
    })
}

/// Appends an elementwise maximum reduction node (`IrOp::Amax`) over `dims[0..ndims]`
/// (empty = all axes) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `dims` must be valid for reads of `ndims` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_amax(
    graph: u64,
    input: usize,
    dims: *const usize,
    ndims: usize,
    keepdim: c_int,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
        let dims_vec = unsafe { read_slice(dims, ndims, "dims")? }.to_vec();
        with_graph_mut(graph, |g| Ok(g.amax(input, dims_vec, keepdim != 0)? as i64))
    })
}

/// Appends an elementwise minimum reduction node (`IrOp::Amin`) over `dims[0..ndims]`
/// (empty = all axes) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `dims` must be valid for reads of `ndims` elements when `ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_graph_amin(
    graph: u64,
    input: usize,
    dims: *const usize,
    ndims: usize,
    keepdim: c_int,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
        let dims_vec = unsafe { read_slice(dims, ndims, "dims")? }.to_vec();
        with_graph_mut(graph, |g| Ok(g.amin(input, dims_vec, keepdim != 0)? as i64))
    })
}

/// Appends a 3D convolution node (`IrOp::Conv3d`, `has_bias == 0` indicates no bias) and returns
/// its `ValueId`, or `-1`.
///
/// # Safety
/// `stride`, `padding`, and `dilation` must each be valid for reads of 3 `usize` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_graph_conv3d(
    graph: u64,
    input: usize,
    weight: usize,
    has_bias: c_int,
    bias: usize,
    stride: *const usize,
    padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `stride`, `padding`, and `dilation` each point to 3 `usize`s.
        let s = unsafe { read_array3(stride, "stride")? };
        // SAFETY: See above.
        let p = unsafe { read_array3(padding, "padding")? };
        // SAFETY: See above.
        let d = unsafe { read_array3(dilation, "dilation")? };
        let bias_opt = (has_bias != 0).then_some(bias);
        with_graph_mut(graph, |g| {
            Ok(g.conv3d(input, weight, bias_opt, s, p, d, groups)? as i64)
        })
    })
}

/// Appends a 2D spatial interpolation node (`IrOp::Interpolate`, `mode`: `0=nearest, 1=bilinear, 2=bicubic`)
/// and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_interpolate(
    graph: u64,
    input: usize,
    out_h: usize,
    out_w: usize,
    mode: u8,
    align_corners: c_int,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph, |g| {
            Ok(g.interpolate(input, out_h, out_w, mode, align_corners != 0)? as i64)
        })
    })
}

/// Appends a 2D/3D differentiable grid sampling node (`IrOp::GridSample`, `mode`: `0=bilinear, 1=nearest, 2=bicubic`;
/// `padding_mode`: `0=zeros, 1=border, 2=reflection`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_grid_sample(
    graph: u64,
    input: usize,
    grid: usize,
    mode: u8,
    padding_mode: u8,
    align_corners: c_int,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph, |g| {
            Ok(g.grid_sample(input, grid, mode, padding_mode, align_corners != 0)? as i64)
        })
    })
}

/// Appends a fused multiply-add node `input + value * tensor1 * tensor2` (`IrOp::Addcmul`) and
/// returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_graph_addcmul(
    graph: u64,
    input: usize,
    tensor1: usize,
    tensor2: usize,
    value: f64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph, |g| {
            Ok(g.addcmul(input, tensor1, tensor2, value)? as i64)
        })
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_api::{
        fire_compiled_free, fire_compiled_run, fire_graph_compile, fire_graph_free,
        fire_graph_input, fire_graph_new,
    };
    use crate::handles::{get_tensor, insert_tensor, remove_tensor};
    use fire_tensor::Tensor;
    use fire_types::{DType, Device};

    #[test]
    fn wave12_graph_ops_build_compile_and_run() -> FireResult<()> {
        // Chain 1: Permute -> Slice -> Unsqueeze -> Squeeze -> Cat -> Stack -> LogSoftmax -> LogSumExp -> Amax -> Amin -> Addcmul
        let g = fire_graph_new();
        assert_ne!(g, 0);
        let sh = [2usize, 4];
        // SAFETY: `sh` is a valid 2-element shape array.
        let a = unsafe { fire_graph_input(g, sh.as_ptr(), sh.len(), 0) };
        let b = unsafe { fire_graph_input(g, sh.as_ptr(), sh.len(), 0) };
        assert!(a >= 0 && b >= 0);

        let perm_dims = [1usize, 0];
        // SAFETY: `perm_dims` is valid for 2 elements.
        let p = unsafe { fire_graph_permute(g, a as usize, perm_dims.as_ptr(), 2) };
        assert!(p >= 0);
        let sl = fire_graph_slice(g, p as usize, 0, 0, 2, 1);
        assert!(sl >= 0);
        let us = fire_graph_unsqueeze(g, sl as usize, 0);
        assert!(us >= 0);
        let sq = fire_graph_squeeze(g, us as usize, 1, 0);
        assert!(sq >= 0);
        let sel = fire_graph_select(g, b as usize, 0, 0);
        assert!(sel >= 0);
        let sel_sl = fire_graph_slice(g, sel as usize, 0, 0, 2, 1);
        assert!(sel_sl >= 0);

        let cat_ins = [sq as usize, sq as usize];
        // SAFETY: `cat_ins` is valid for 2 elements.
        let cat = unsafe { fire_graph_cat(g, cat_ins.as_ptr(), 2, 1) };
        assert!(cat >= 0);
        let stack_ins = [cat as usize, b as usize];
        // SAFETY: `stack_ins` is valid for 2 elements.
        let st = unsafe { fire_graph_stack(g, stack_ins.as_ptr(), 2, 0) };
        assert!(st >= 0);
        let lsm = fire_graph_log_softmax(g, st as usize, 2);
        assert!(lsm >= 0);
        let red_dim = [2usize];
        // SAFETY: `red_dim` is valid for 1 element.
        let lse = unsafe { fire_graph_logsumexp(g, lsm as usize, red_dim.as_ptr(), 1, 0) };
        assert!(lse >= 0);
        let red_dim0 = [0usize];
        // SAFETY: `red_dim0` is valid for 1 element.
        let amx = unsafe { fire_graph_amax(g, lse as usize, red_dim0.as_ptr(), 1, 0) };
        assert!(amx >= 0);
        // SAFETY: `red_dim0` is valid for 1 element.
        let amn = unsafe { fire_graph_amin(g, lse as usize, red_dim0.as_ptr(), 1, 0) };
        assert!(amn >= 0);
        let acm = fire_graph_addcmul(g, amx as usize, amn as usize, sel_sl as usize, 0.5);
        assert!(acm >= 0);

        let compiled = fire_graph_compile(g, acm as usize, 0);
        assert_ne!(compiled, 0);
        let ta = insert_tensor(Tensor::ones(&sh, DType::F32, Device::Cpu)?)?;
        let tb = insert_tensor(Tensor::ones(&sh, DType::F32, Device::Cpu)?)?;
        let ins = [ta, tb];
        // SAFETY: `ins` is a valid 2-element handle array.
        let out = unsafe { fire_compiled_run(compiled, ins.as_ptr(), ins.len()) };
        assert_ne!(out, 0);
        assert_eq!(get_tensor(out)?.dims(), &[2]);
        assert_eq!(fire_compiled_free(compiled), 0);
        for h in [ta, tb, out] {
            remove_tensor(h)?;
        }

        // Chain 2: Conv3d + Interpolate + GridSample
        let g2 = fire_graph_new();
        let x5 = [1usize, 1, 3, 3, 3];
        let w5 = [1usize, 1, 2, 2, 2];
        let b1 = [1usize];
        let x4 = [1usize, 1, 2, 2];
        let grid4 = [1usize, 4, 4, 2];
        // SAFETY: Shape arrays are valid stack arrays.
        let (ix5, iw5, ib1, ix4, igrid) = unsafe {
            (
                fire_graph_input(g2, x5.as_ptr(), 5, 0),
                fire_graph_input(g2, w5.as_ptr(), 5, 0),
                fire_graph_input(g2, b1.as_ptr(), 1, 0),
                fire_graph_input(g2, x4.as_ptr(), 4, 0),
                fire_graph_input(g2, grid4.as_ptr(), 4, 0),
            )
        };
        let ones3 = [1usize, 1, 1];
        let zeros3 = [0usize, 0, 0];
        // SAFETY: `ones3` and `zeros3` are valid 3-element arrays.
        let c3 = unsafe {
            fire_graph_conv3d(
                g2,
                ix5 as usize,
                iw5 as usize,
                1,
                ib1 as usize,
                ones3.as_ptr(),
                zeros3.as_ptr(),
                ones3.as_ptr(),
                1,
            )
        };
        assert!(c3 >= 0);
        let interp = fire_graph_interpolate(g2, ix4 as usize, 4, 4, 1, 0);
        assert!(interp >= 0);
        let gs = fire_graph_grid_sample(g2, interp as usize, igrid as usize, 0, 0, 0);
        assert!(gs >= 0);
        assert_eq!(fire_graph_free(g2), 0);
        Ok(())
    }
}
