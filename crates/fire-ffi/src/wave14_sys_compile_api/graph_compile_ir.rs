//! All 24 Wave 14 static SSA `GraphBuilder` IR C-ABI entrypoints (`fire_w14_graph_*`).

use fire_types::FireResult;

use crate::handles::{catch_i64, read_slice, with_graph_mut};

#[inline]
fn decode_opt_vid(id: i64) -> Option<usize> {
    if id < 0 {
        None
    } else {
        Some(id as usize)
    }
}

/// Reads a fixed 2-element `usize` array from a C pointer.
///
/// # Safety
/// `ptr` must be valid and aligned for reads of 2 `usize` elements.
unsafe fn read_array2(ptr: *const usize, name: &str) -> FireResult<[usize; 2]> {
    // SAFETY: Caller guarantees `ptr` is readable for 2 `usize` elements; `read_slice` checks null/align/overflow.
    let s = unsafe { read_slice(ptr, 2, name)? };
    Ok([s[0], s[1]])
}

/// Reads a fixed 3-element `usize` array from a C pointer.
///
/// # Safety
/// `ptr` must be valid and aligned for reads of 3 `usize` elements.
unsafe fn read_array3(ptr: *const usize, name: &str) -> FireResult<[usize; 3]> {
    // SAFETY: Caller guarantees `ptr` is readable for 3 `usize` elements; `read_slice` checks null/align/overflow.
    let s = unsafe { read_slice(ptr, 3, name)? };
    Ok([s[0], s[1], s[2]])
}

/// Appends `IrOp::GroupedMm` (`offs < 0` / `bias < 0` mean `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_grouped_mm(
    graph_id: u64,
    a: usize,
    b: usize,
    offs: i64,
    bias: i64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.grouped_mm(a, b, decode_opt_vid(offs), decode_opt_vid(bias))? as i64)
        })
    })
}

/// Appends `IrOp::ScaledGroupedMm` (`offs < 0` / `bias < 0` mean `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_scaled_grouped_mm(
    graph_id: u64,
    a: usize,
    b: usize,
    scale_a: usize,
    scale_b: usize,
    offs: i64,
    bias: i64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.scaled_grouped_mm(
                a,
                b,
                scale_a,
                scale_b,
                decode_opt_vid(offs),
                decode_opt_vid(bias),
            )? as i64)
        })
    })
}

/// Appends `IrOp::RoPE` (`x`, `cos`, `sin`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_rope(graph_id: u64, x: usize, cos: usize, sin: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.rope(x, cos, sin)? as i64)))
}

/// Appends `IrOp::LinearCrossEntropy` (`bias < 0` means `None`; `has_ignore_index == 0` means `None`)
/// and returns its `ValueId`, or `-1`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_graph_linear_cross_entropy(
    graph_id: u64,
    hidden: usize,
    weight: usize,
    bias: i64,
    targets: usize,
    has_ignore_index: i32,
    ignore_index: i64,
    label_smoothing: f64,
) -> i64 {
    catch_i64(|| {
        let ign = (has_ignore_index != 0).then_some(ignore_index);
        with_graph_mut(graph_id, |g| {
            Ok(g.linear_cross_entropy(
                hidden,
                weight,
                decode_opt_vid(bias),
                targets,
                ign,
                label_smoothing,
            )? as i64)
        })
    })
}

/// Appends `IrOp::FlexAttention` (`score_mod_code`: `0=Noop, 1=Causal, 2=SlidingWindow, 3=Alibi,
/// 4=Softcap, 5=SoftcapCausal`) and returns its `ValueId`, or `-1`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_graph_flex_attention(
    graph_id: u64,
    q: usize,
    k: usize,
    v: usize,
    score_mod_code: u8,
    param: f64,
    window: usize,
    enable_gqa: i32,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.flex_attention(q, k, v, score_mod_code, param, window, enable_gqa != 0)? as i64)
        })
    })
}

/// Appends `IrOp::ConvTranspose1d` (`bias < 0` means `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_w14_graph_conv_transpose1d(
    graph_id: u64,
    input: usize,
    weight: usize,
    bias: i64,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.conv_transpose1d(
                input,
                weight,
                decode_opt_vid(bias),
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )? as i64)
        })
    })
}

/// Appends `IrOp::ConvTranspose2d` (`bias < 0` means `None`) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `stride`, `padding`, `output_padding`, and `dilation` must each be readable for 2 `usize`s.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_graph_conv_transpose2d(
    graph_id: u64,
    input: usize,
    weight: usize,
    bias: i64,
    stride: *const usize,
    padding: *const usize,
    output_padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees each pointer points to 2 `usize` elements; `read_array2` validates.
        let s = unsafe { read_array2(stride, "stride")? };
        // SAFETY: See above.
        let p = unsafe { read_array2(padding, "padding")? };
        // SAFETY: See above.
        let op = unsafe { read_array2(output_padding, "output_padding")? };
        // SAFETY: See above.
        let d = unsafe { read_array2(dilation, "dilation")? };
        with_graph_mut(graph_id, |g| {
            Ok(
                g.conv_transpose2d(input, weight, decode_opt_vid(bias), s, p, op, d, groups)?
                    as i64,
            )
        })
    })
}

/// Appends `IrOp::ConvTranspose3d` (`bias < 0` means `None`) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `stride`, `padding`, `output_padding`, and `dilation` must each be readable for 3 `usize`s.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_graph_conv_transpose3d(
    graph_id: u64,
    input: usize,
    weight: usize,
    bias: i64,
    stride: *const usize,
    padding: *const usize,
    output_padding: *const usize,
    dilation: *const usize,
    groups: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees each pointer points to 3 `usize` elements; `read_array3` validates.
        let s = unsafe { read_array3(stride, "stride")? };
        // SAFETY: See above.
        let p = unsafe { read_array3(padding, "padding")? };
        // SAFETY: See above.
        let op = unsafe { read_array3(output_padding, "output_padding")? };
        // SAFETY: See above.
        let d = unsafe { read_array3(dilation, "dilation")? };
        with_graph_mut(graph_id, |g| {
            Ok(
                g.conv_transpose3d(input, weight, decode_opt_vid(bias), s, p, op, d, groups)?
                    as i64,
            )
        })
    })
}

/// Appends `IrOp::InstanceNorm` (`weight < 0` / `bias < 0` mean `None`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_instance_norm(
    graph_id: u64,
    input: usize,
    weight: i64,
    bias: i64,
    eps: f32,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.instance_norm(input, decode_opt_vid(weight), decode_opt_vid(bias), eps)? as i64)
        })
    })
}

/// Appends `IrOp::AdaptiveMaxPool2d` targeting `[out_h, out_w]` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_adaptive_max_pool2d(
    graph_id: u64,
    input: usize,
    out_h: usize,
    out_w: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.adaptive_max_pool2d(input, [out_h, out_w])? as i64)
        })
    })
}

/// Appends `IrOp::AffineGrid` targeting `size_ptr[0..size_len]` and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `size_ptr` must be readable for `size_len` `usize` elements when `size_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_graph_affine_grid(
    graph_id: u64,
    theta: usize,
    size_ptr: *const usize,
    size_len: usize,
    align_corners: i32,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `size_ptr` is readable for `size_len` elements when non-zero.
        let size_vec = unsafe { read_slice(size_ptr, size_len, "size_ptr")? }.to_vec();
        with_graph_mut(graph_id, |g| {
            Ok(g.affine_grid(theta, size_vec, align_corners != 0)? as i64)
        })
    })
}

/// Appends `IrOp::Cdist` pairwise `p`-norm distance and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_cdist(graph_id: u64, x1: usize, x2: usize, p: f64) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.cdist(x1, x2, p)? as i64)))
}

/// Appends `IrOp::Kron` Kronecker product and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_kron(graph_id: u64, a: usize, b: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.kron(a, b)? as i64)))
}

/// Appends `IrOp::Unfold` sliding-window view and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_unfold(
    graph_id: u64,
    input: usize,
    dim: usize,
    size: usize,
    step: usize,
) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.unfold(input, dim, size, step)? as i64)))
}

/// Appends `IrOp::Cumsum` along `dim` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_cumsum(graph_id: u64, input: usize, dim: usize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.cumsum(input, dim)? as i64)))
}

/// Appends `IrOp::Topk` values along `dim` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_topk(
    graph_id: u64,
    input: usize,
    k: usize,
    dim: usize,
    largest: i32,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(
            graph_id,
            |g| Ok(g.topk(input, k, dim, largest != 0)? as i64),
        )
    })
}

/// Appends `IrOp::ScatterAdd` along `dim` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_scatter_add(
    graph_id: u64,
    input: usize,
    dim: usize,
    index: usize,
    src: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.scatter_add(input, dim, index, src)? as i64)
        })
    })
}

/// Appends `IrOp::Triu` upper-triangular mask and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_triu(graph_id: u64, input: usize, diagonal: isize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.triu(input, diagonal)? as i64)))
}

/// Appends `IrOp::Tril` lower-triangular mask and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_tril(graph_id: u64, input: usize, diagonal: isize) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.tril(input, diagonal)? as i64)))
}

/// Appends `IrOp::MaskedFill` and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_masked_fill(
    graph_id: u64,
    input: usize,
    mask: usize,
    value: f64,
) -> i64 {
    catch_i64(|| with_graph_mut(graph_id, |g| Ok(g.masked_fill(input, mask, value)? as i64)))
}

/// Appends `IrOp::Roll` circular shift along `dims_ptr[0..dims_len]` by `shifts_ptr[0..shifts_len]`
/// (pass `dims_len == 0` with `shifts_len == 1` for flat roll) and returns its `ValueId`, or `-1`.
///
/// # Safety
/// - `shifts_ptr` must be readable for `shifts_len` `isize` elements when `shifts_len > 0`.
/// - `dims_ptr` must be readable for `dims_len` `usize` elements when `dims_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_graph_roll(
    graph_id: u64,
    input: usize,
    shifts_ptr: *const isize,
    shifts_len: usize,
    dims_ptr: *const usize,
    dims_len: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `shifts_ptr` is readable for `shifts_len` elements when non-zero.
        let shifts = unsafe { read_slice(shifts_ptr, shifts_len, "shifts_ptr")? }.to_vec();
        // SAFETY: Caller guarantees `dims_ptr` is readable for `dims_len` elements when non-zero.
        let dims = unsafe { read_slice(dims_ptr, dims_len, "dims_ptr")? }.to_vec();
        with_graph_mut(graph_id, |g| Ok(g.roll(input, shifts, dims)? as i64))
    })
}

/// Appends `IrOp::Flip` reversing elements along `dims_ptr[0..dims_len]` and returns its `ValueId`, or `-1`.
///
/// # Safety
/// `dims_ptr` must be readable for `dims_len` `usize` elements when `dims_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_w14_graph_flip(
    graph_id: u64,
    input: usize,
    dims_ptr: *const usize,
    dims_len: usize,
) -> i64 {
    catch_i64(|| {
        // SAFETY: Caller guarantees `dims_ptr` is readable for `dims_len` elements when non-zero.
        let dims = unsafe { read_slice(dims_ptr, dims_len, "dims_ptr")? }.to_vec();
        with_graph_mut(graph_id, |g| Ok(g.flip(input, dims)? as i64))
    })
}

/// Appends `IrOp::RepeatInterleave` repeating slices `repeats` times along `dim` and returns its
/// `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_repeat_interleave(
    graph_id: u64,
    input: usize,
    repeats: usize,
    dim: usize,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.repeat_interleave(input, repeats, dim)? as i64)
        })
    })
}

/// Appends `IrOp::Addcdiv` (`input + value * tensor1 / tensor2`) and returns its `ValueId`, or `-1`.
#[no_mangle]
pub extern "C" fn fire_w14_graph_addcdiv(
    graph_id: u64,
    input: usize,
    tensor1: usize,
    tensor2: usize,
    value: f64,
) -> i64 {
    catch_i64(|| {
        with_graph_mut(graph_id, |g| {
            Ok(g.addcdiv(input, tensor1, tensor2, value)? as i64)
        })
    })
}
