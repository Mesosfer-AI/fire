use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, require_cpu_buf, try_as_f32_slice, write_f64_at};
use crate::TensorView;

use super::{
    checked_byte_len, checked_mul_all, f64_vec_to_cpu_buf, i64_vec_to_cpu_buf, materialize_f64,
    materialize_i64, read_view_flat_f64, validate_view_strides,
};

// Conv TBC Forward & Backward (PyTorch `ConvolutionTBC.cpp`)

/// Validates `conv_tbc` forward inputs (`input [T, B, C_in]`, `weight [K, C_in, C_out]`, `bias [C_out]`)
/// and returns the output shape `[T_out, B, C_out]`.
pub(crate) fn validate_conv_tbc_fwd(
    input: &TensorView<'_>,
    weight: &TensorView<'_>,
    bias: &TensorView<'_>,
    pad: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(input.dtype, "conv_tbc")?;
    if input.dtype != weight.dtype || input.dtype != bias.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_tbc dtype mismatch: input={}, weight={}, bias={}",
            input.dtype, weight.dtype, bias.dtype
        )));
    }
    validate_view_strides(input, "conv_tbc")?;
    validate_view_strides(weight, "conv_tbc")?;
    validate_view_strides(bias, "conv_tbc")?;
    if input.shape.rank() != 3 || weight.shape.rank() != 3 || bias.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc expects input [T, B, Cin], weight [K, Cin, Cout], bias [Cout]; got {}, {}, {}",
            input.shape, weight.shape, bias.shape
        )));
    }
    let (ilen, batch, c_in) = (
        input.shape.dims()[0],
        input.shape.dims()[1],
        input.shape.dims()[2],
    );
    let (kw, w_cin, c_out) = (
        weight.shape.dims()[0],
        weight.shape.dims()[1],
        weight.shape.dims()[2],
    );
    if kw == 0 {
        return Err(FireError::InvalidArgument(
            "conv_tbc: kernel width K must be > 0".into(),
        ));
    }
    if c_in != w_cin {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc: input channels ({c_in}) != weight dim 1 ({w_cin})"
        )));
    }
    if bias.shape.dims()[0] != c_out {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc: bias length ({}) != output channels ({c_out})",
            bias.shape.dims()[0]
        )));
    }
    let padded_plus_one = pad
        .checked_mul(2)
        .and_then(|p2| ilen.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::OutOfBounds("conv_tbc: output length overflow".into()))?;
    if padded_plus_one < kw {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc: padded length {} < kernel width {kw}",
            padded_plus_one - 1
        )));
    }
    let olen = padded_plus_one - kw;
    let _ = checked_mul_all(&[olen, batch, c_out], "conv_tbc output")?;
    Ok(Shape::new(&[olen, batch, c_out]))
}

/// Validates `conv_tbc` backward inputs and returns expected `grad_out` shape `[T_out, B, C_out]`.
pub(crate) fn validate_conv_tbc_bwd(
    grad_out: &TensorView<'_>,
    input: &TensorView<'_>,
    weight: &TensorView<'_>,
    pad: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(input.dtype, "conv_tbc_bwd")?;
    if grad_out.dtype != input.dtype || weight.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "conv_tbc_bwd dtype mismatch: grad_out={}, input={}, weight={}",
            grad_out.dtype, input.dtype, weight.dtype
        )));
    }
    validate_view_strides(grad_out, "conv_tbc_bwd")?;
    validate_view_strides(input, "conv_tbc_bwd")?;
    validate_view_strides(weight, "conv_tbc_bwd")?;
    if grad_out.shape.rank() != 3 || input.shape.rank() != 3 || weight.shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd expects 3D grad_out, input, weight; got {}, {}, {}",
            grad_out.shape, input.shape, weight.shape
        )));
    }
    let (ilen, batch, c_in) = (
        input.shape.dims()[0],
        input.shape.dims()[1],
        input.shape.dims()[2],
    );
    let (kw, w_cin, c_out) = (
        weight.shape.dims()[0],
        weight.shape.dims()[1],
        weight.shape.dims()[2],
    );
    if kw == 0 {
        return Err(FireError::InvalidArgument(
            "conv_tbc_bwd: kernel width K must be > 0".into(),
        ));
    }
    if c_in != w_cin {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: input channels ({c_in}) != weight dim 1 ({w_cin})"
        )));
    }
    let padded_plus_one = pad
        .checked_mul(2)
        .and_then(|p2| ilen.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::OutOfBounds("conv_tbc_bwd: output length overflow".into()))?;
    if padded_plus_one < kw {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: padded length {} < kernel width {kw}",
            padded_plus_one - 1
        )));
    }
    let expected = Shape::new(&[padded_plus_one - kw, batch, c_out]);
    if grad_out.shape != &expected {
        return Err(FireError::ShapeMismatch(format!(
            "conv_tbc_bwd: grad_out shape {} != expected {expected}",
            grad_out.shape
        )));
    }
    Ok(expected)
}

/// CPU `conv_tbc` forward matching PyTorch `ConvolutionTBC.cpp`.
pub(crate) fn run_conv_tbc_fwd(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    pad: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_conv_tbc_fwd(&input, &weight, &bias, pad)?;
    let out_numel = out_shape.numel();
    if out_numel == 0 {
        return pool.alloc_zeroed(0);
    }

    let ilen = input.shape.dims()[0];
    let batch = input.shape.dims()[1];
    let c_in = input.shape.dims()[2];
    let kw = weight.shape.dims()[0];
    let c_out = weight.shape.dims()[2];
    let olen = out_shape.dims()[0];
    let real_pad = (olen as isize - ilen as isize + kw as isize - 1) / 2;

    let inp = materialize_f64(&input)?;
    let wt = materialize_f64(&weight)?;
    let bs = materialize_f64(&bias)?;

    let mut out = vec![0.0f64; out_numel];
    for ot in 0..olen {
        for b in 0..batch {
            let base = (ot * batch + b) * c_out;
            out[base..base + c_out].copy_from_slice(&bs);
        }
    }

    for k in 0..kw {
        let k_is = k as isize;
        let i_shift = (k_is - real_pad).max(0) as usize;
        let o_shift = (real_pad - k_is).max(0) as usize;
        let t_end = (ilen as isize + real_pad - k_is).min(olen as isize);
        if t_end <= o_shift as isize {
            continue;
        }
        let t_len = (t_end - o_shift as isize) as usize;
        let w_k = k * c_in * c_out;
        for dt in 0..t_len {
            let it = i_shift + dt;
            let ot = o_shift + dt;
            for b in 0..batch {
                let in_row = (it * batch + b) * c_in;
                let out_row = (ot * batch + b) * c_out;
                for ci in 0..c_in {
                    let x_val = inp[in_row + ci];
                    let w_row = w_k + ci * c_out;
                    for co in 0..c_out {
                        out[out_row + co] += x_val * wt[w_row + co];
                    }
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, input.dtype, &out)
}

/// CPU `conv_tbc` backward returning `(d_input, d_weight, d_bias)` matching `ConvolutionTBC.cpp`.
pub(crate) fn run_conv_tbc_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    weight: TensorView<'_>,
    pad: usize,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer, PooledCpuBuffer)> {
    let out_shape = validate_conv_tbc_bwd(&grad_out, &input, &weight, pad)?;
    let ilen = input.shape.dims()[0];
    let batch = input.shape.dims()[1];
    let c_in = input.shape.dims()[2];
    let kw = weight.shape.dims()[0];
    let c_out = weight.shape.dims()[2];
    let olen = out_shape.dims()[0];
    let real_pad = (olen as isize - ilen as isize + kw as isize - 1) / 2;

    let mut d_input = vec![0.0f64; input.shape.numel()];
    let mut d_weight = vec![0.0f64; weight.shape.numel()];
    let mut d_bias = vec![0.0f64; c_out];

    if grad_out.shape.numel() > 0 {
        let go = materialize_f64(&grad_out)?;
        let inp = materialize_f64(&input)?;
        let wt = materialize_f64(&weight)?;

        for ot in 0..olen {
            for b in 0..batch {
                let go_row = (ot * batch + b) * c_out;
                for co in 0..c_out {
                    d_bias[co] += go[go_row + co];
                }
            }
        }

        for k in 0..kw {
            let k_is = k as isize;
            let i_shift = (k_is - real_pad).max(0) as usize;
            let o_shift = (real_pad - k_is).max(0) as usize;
            let t_end = (ilen as isize + real_pad - k_is).min(olen as isize);
            if t_end <= o_shift as isize {
                continue;
            }
            let t_len = (t_end - o_shift as isize) as usize;
            let w_k = k * c_in * c_out;
            for dt in 0..t_len {
                let it = i_shift + dt;
                let ot = o_shift + dt;
                for b in 0..batch {
                    let go_row = (ot * batch + b) * c_out;
                    let in_row = (it * batch + b) * c_in;
                    for ci in 0..c_in {
                        let x_val = inp[in_row + ci];
                        let w_row = w_k + ci * c_out;
                        let mut acc_di = 0.0f64;
                        for co in 0..c_out {
                            let g = go[go_row + co];
                            acc_di += g * wt[w_row + co];
                            d_weight[w_row + co] += x_val * g;
                        }
                        d_input[in_row + ci] += acc_di;
                    }
                }
            }
        }
    }

    Ok((
        f64_vec_to_cpu_buf(pool, input.dtype, &d_input)?,
        f64_vec_to_cpu_buf(pool, weight.dtype, &d_weight)?,
        f64_vec_to_cpu_buf(pool, input.dtype, &d_bias)?,
    ))
}

// Fractional Max Pool 2D & 3D (Exact PyTorch `generate_intervals`)

/// Exact PyTorch `FractionalMaxPooling.h::generate_intervals` in `f32` or `f64` precision.
fn generate_intervals(
    sample: f64,
    input_size: usize,
    output_size: usize,
    pool_size: usize,
    use_f64: bool,
) -> FireResult<Vec<usize>> {
    if !sample.is_finite() || !(0.0..1.0).contains(&sample) {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool: random sample must be in [0, 1), got {sample}"
        )));
    }
    let max_start = input_size - pool_size;
    let max_start_i64 = max_start.min(i64::MAX as usize) as i64;
    let mut seq = vec![0usize; output_size];
    if output_size > 1 {
        if use_f64 {
            let alpha = (max_start as f64) / ((output_size - 1) as f64);
            let offset = (sample * alpha) as i64;
            for (i, slot) in seq.iter_mut().take(output_size - 1).enumerate() {
                let raw = (((i as f64) + sample) * alpha) as i64 - offset;
                *slot = raw.clamp(0, max_start_i64) as usize;
            }
        } else {
            let s32 = sample as f32;
            let alpha = (max_start as f32) / ((output_size - 1) as f32);
            let offset = (s32 * alpha) as i64;
            for (i, slot) in seq.iter_mut().take(output_size - 1).enumerate() {
                let raw = (((i as f32) + s32) * alpha) as i64 - offset;
                *slot = raw.clamp(0, max_start_i64) as usize;
            }
        }
    }
    if output_size > 0 {
        seq[output_size - 1] = max_start;
    }
    Ok(seq)
}

/// Validated layout for `fractional_max_pool2d_fwd`.
#[derive(Debug, Clone)]
pub(crate) struct Fmp2dLayout {
    pub unbatched: bool,
    pub n: usize,
    pub c: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub out_shape: Shape,
}

pub(crate) fn validate_fractional_max_pool2d_fwd(
    input: &TensorView<'_>,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: &TensorView<'_>,
) -> FireResult<Fmp2dLayout> {
    ensure_float_dtype(input.dtype, "fractional_max_pool2d")?;
    ensure_float_dtype(random_samples.dtype, "fractional_max_pool2d random_samples")?;
    validate_view_strides(input, "fractional_max_pool2d")?;
    validate_view_strides(random_samples, "fractional_max_pool2d")?;

    let (kh, kw) = (kernel_size[0], kernel_size[1]);
    let (oh, ow) = (output_size[0], output_size[1]);
    if kh == 0 || kw == 0 || oh == 0 || ow == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
        )));
    }
    let (unbatched, n, c, h_in, w_in) = match input.shape.dims() {
        [c, h, w] => (true, 1usize, *c, *h, *w),
        [n, c, h, w] => (false, *n, *c, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                input.shape
            )));
        }
    };
    if c == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: non-batch dims must be non-zero, got {}",
            input.shape
        )));
    }
    if kh > h_in || oh - 1 > h_in - kh || kw > w_in || ow - 1 > w_in - kw {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool2d: output_size ({oh}, {ow}) + kernel_size ({kh}, {kw}) - 1 exceeds input ({h_in}, {w_in})"
        )));
    }
    let expected_samples = if unbatched { vec![c, 2] } else { vec![n, c, 2] };
    let rs_dims = random_samples.shape.dims();
    if rs_dims != expected_samples.as_slice() && !(unbatched && rs_dims == [1, c, 2]) {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool2d: expected random_samples shape {expected_samples:?}, got {}",
            random_samples.shape
        )));
    }
    let out_shape = if unbatched {
        Shape::new(&[c, oh, ow])
    } else {
        Shape::new(&[n, c, oh, ow])
    };
    let _ = checked_mul_all(out_shape.dims(), "fractional_max_pool2d output")?;
    Ok(Fmp2dLayout {
        unbatched,
        n,
        c,
        h_in,
        w_in,
        out_shape,
    })
}

/// CPU `fractional_max_pool2d` forward matching PyTorch `FractionalMaxPool2d.cpp`.
/// Note: PyTorch orders `random_samples` per plane as `[sample_W, sample_H]`.
pub(crate) fn run_fractional_max_pool2d_fwd(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let layout =
        validate_fractional_max_pool2d_fwd(&input, kernel_size, output_size, &random_samples)?;
    let out_numel = layout.out_shape.numel();
    if out_numel == 0 {
        return Ok((pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }

    let (kh, kw) = (kernel_size[0], kernel_size[1]);
    let (oh, ow) = (output_size[0], output_size[1]);
    let xd = materialize_f64(&input)?;
    let samples = materialize_f64(&random_samples)?;
    let use_f64 = input.dtype == DType::F64;

    let planes = layout.n * layout.c;
    let in_hw = layout.h_in * layout.w_in;
    let out_hw = oh * ow;
    let mut out_vals = vec![0.0f64; out_numel];
    let mut idx_vals = vec![0i64; out_numel];

    for p in 0..planes {
        let sample_w = samples[p * 2];
        let sample_h = samples[p * 2 + 1];
        let seq_w = generate_intervals(sample_w, layout.w_in, ow, kw, use_f64)?;
        let seq_h = generate_intervals(sample_h, layout.h_in, oh, kh, use_f64)?;
        let in_base = p * in_hw;
        let out_base = p * out_hw;

        for (h_o, &h_start) in seq_h.iter().enumerate() {
            for (w_o, &w_start) in seq_w.iter().enumerate() {
                let mut max_val = f64::NEG_INFINITY;
                let mut max_idx = (h_start * layout.w_in + w_start) as i64;
                for h2 in h_start..(h_start + kh) {
                    let row_off = h2 * layout.w_in;
                    for w2 in w_start..(w_start + kw) {
                        let plane_idx = row_off + w2;
                        let val = xd[in_base + plane_idx];
                        if val > max_val || val.is_nan() {
                            max_val = val;
                            max_idx = plane_idx as i64;
                        }
                    }
                }
                let o_pos = out_base + h_o * ow + w_o;
                out_vals[o_pos] = max_val;
                idx_vals[o_pos] = max_idx;
            }
        }
    }

    Ok((
        f64_vec_to_cpu_buf(pool, input.dtype, &out_vals)?,
        i64_vec_to_cpu_buf(pool, &idx_vals)?,
    ))
}

pub(crate) fn validate_fractional_max_pool2d_bwd(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: [usize; 4],
) -> FireResult<(usize, usize, usize, usize, usize, usize)> {
    ensure_float_dtype(grad_out.dtype, "fractional_max_pool2d_bwd")?;
    if !matches!(indices.dtype, DType::I64 | DType::I32) {
        return Err(FireError::DTypeMismatch(format!(
            "fractional_max_pool2d_bwd: indices must be I64 or I32, got {}",
            indices.dtype
        )));
    }
    validate_view_strides(grad_out, "fractional_max_pool2d_bwd")?;
    validate_view_strides(indices, "fractional_max_pool2d_bwd")?;
    if grad_out.shape != indices.shape {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool2d_bwd: grad_out {} != indices {}",
            grad_out.shape, indices.shape
        )));
    }
    let [n, c, h_in, w_in] = in_shape;
    let (oh, ow) = match grad_out.shape.dims() {
        [gc, oh, ow] if n == 1 && *gc == c => (*oh, *ow),
        [gn, gc, oh, ow] if *gn == n && *gc == c => (*oh, *ow),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d_bwd: grad_out {} incompatible with in_shape {in_shape:?}",
                grad_out.shape
            )));
        }
    };
    let _ = checked_mul_all(&in_shape, "fractional_max_pool2d_bwd output")?;
    Ok((n, c, h_in, w_in, oh, ow))
}

/// CPU `fractional_max_pool2d` backward scatter-add matching `FractionalMaxPool2d.cpp`.
pub(crate) fn run_fractional_max_pool2d_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 4],
) -> FireResult<PooledCpuBuffer> {
    let (n, c, h_in, w_in, oh, ow) =
        validate_fractional_max_pool2d_bwd(&grad_out, &indices, in_shape)?;
    let in_numel = n * c * h_in * w_in;
    if in_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let go = materialize_f64(&grad_out)?;
    let idx = materialize_i64(&indices)?;
    let planes = n * c;
    let in_hw = h_in * w_in;
    let out_hw = oh * ow;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let gi_base = p * in_hw;
        let go_base = p * out_hw;
        for o in 0..out_hw {
            let target = idx[go_base + o];
            if target < 0 || (target as usize) >= in_hw {
                return Err(FireError::OutOfBounds(format!(
                    "fractional_max_pool2d_bwd: index {target} out of bounds for plane size {in_hw}"
                )));
            }
            grad_in[gi_base + target as usize] += go[go_base + o];
        }
    }
    f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

/// Validated layout for `fractional_max_pool3d_fwd`.
#[derive(Debug, Clone)]
pub(crate) struct Fmp3dLayout {
    pub unbatched: bool,
    pub n: usize,
    pub c: usize,
    pub d_in: usize,
    pub h_in: usize,
    pub w_in: usize,
    pub out_shape: Shape,
}

pub(crate) fn validate_fractional_max_pool3d_fwd(
    input: &TensorView<'_>,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: &TensorView<'_>,
) -> FireResult<Fmp3dLayout> {
    ensure_float_dtype(input.dtype, "fractional_max_pool3d")?;
    ensure_float_dtype(random_samples.dtype, "fractional_max_pool3d random_samples")?;
    validate_view_strides(input, "fractional_max_pool3d")?;
    validate_view_strides(random_samples, "fractional_max_pool3d")?;

    let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
    let (od, oh, ow) = (output_size[0], output_size[1], output_size[2]);
    if kd == 0 || kh == 0 || kw == 0 || od == 0 || oh == 0 || ow == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
        )));
    }
    let (unbatched, n, c, d_in, h_in, w_in) = match input.shape.dims() {
        [c, d, h, w] => (true, 1usize, *c, *d, *h, *w),
        [n, c, d, h, w] => (false, *n, *c, *d, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                input.shape
            )));
        }
    };
    if c == 0 || d_in == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: non-batch dims must be non-zero, got {}",
            input.shape
        )));
    }
    if kd > d_in
        || od - 1 > d_in - kd
        || kh > h_in
        || oh - 1 > h_in - kh
        || kw > w_in
        || ow - 1 > w_in - kw
    {
        return Err(FireError::InvalidArgument(format!(
            "fractional_max_pool3d: output_size ({od}, {oh}, {ow}) + kernel_size ({kd}, {kh}, {kw}) - 1 exceeds input ({d_in}, {h_in}, {w_in})"
        )));
    }
    let expected_samples = if unbatched { vec![c, 3] } else { vec![n, c, 3] };
    let rs_dims = random_samples.shape.dims();
    if rs_dims != expected_samples.as_slice() && !(unbatched && rs_dims == [1, c, 3]) {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool3d: expected random_samples shape {expected_samples:?}, got {}",
            random_samples.shape
        )));
    }
    let out_shape = if unbatched {
        Shape::new(&[c, od, oh, ow])
    } else {
        Shape::new(&[n, c, od, oh, ow])
    };
    let _ = checked_mul_all(out_shape.dims(), "fractional_max_pool3d output")?;
    Ok(Fmp3dLayout {
        unbatched,
        n,
        c,
        d_in,
        h_in,
        w_in,
        out_shape,
    })
}

/// CPU `fractional_max_pool3d` forward matching PyTorch `FractionalMaxPool3d.cpp`.
/// Note: PyTorch orders `random_samples` per plane as `[sample_T(D), sample_H, sample_W]`.
pub(crate) fn run_fractional_max_pool3d_fwd(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: TensorView<'_>,
) -> FireResult<(PooledCpuBuffer, PooledCpuBuffer)> {
    let layout =
        validate_fractional_max_pool3d_fwd(&input, kernel_size, output_size, &random_samples)?;
    let out_numel = layout.out_shape.numel();
    if out_numel == 0 {
        return Ok((pool.alloc_zeroed(0)?, pool.alloc_zeroed(0)?));
    }

    let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
    let (od, oh, ow) = (output_size[0], output_size[1], output_size[2]);
    let xd = materialize_f64(&input)?;
    let samples = materialize_f64(&random_samples)?;
    let use_f64 = input.dtype == DType::F64;

    let planes = layout.n * layout.c;
    let in_hw = layout.h_in * layout.w_in;
    let in_dhw = layout.d_in * in_hw;
    let out_dhw = od * oh * ow;
    let mut out_vals = vec![0.0f64; out_numel];
    let mut idx_vals = vec![0i64; out_numel];

    for p in 0..planes {
        let sample_d = samples[p * 3];
        let sample_h = samples[p * 3 + 1];
        let sample_w = samples[p * 3 + 2];
        let seq_d = generate_intervals(sample_d, layout.d_in, od, kd, use_f64)?;
        let seq_h = generate_intervals(sample_h, layout.h_in, oh, kh, use_f64)?;
        let seq_w = generate_intervals(sample_w, layout.w_in, ow, kw, use_f64)?;
        let in_base = p * in_dhw;
        let out_base = p * out_dhw;

        for (d_o, &d_start) in seq_d.iter().enumerate() {
            for (h_o, &h_start) in seq_h.iter().enumerate() {
                for (w_o, &w_start) in seq_w.iter().enumerate() {
                    let mut max_val = f64::NEG_INFINITY;
                    let mut max_idx = (d_start * in_hw + h_start * layout.w_in + w_start) as i64;
                    for d2 in d_start..(d_start + kd) {
                        let d_off = d2 * in_hw;
                        for h2 in h_start..(h_start + kh) {
                            let h_off = d_off + h2 * layout.w_in;
                            for w2 in w_start..(w_start + kw) {
                                let plane_idx = h_off + w2;
                                let val = xd[in_base + plane_idx];
                                if val > max_val || val.is_nan() {
                                    max_val = val;
                                    max_idx = plane_idx as i64;
                                }
                            }
                        }
                    }
                    let o_pos = out_base + (d_o * oh + h_o) * ow + w_o;
                    out_vals[o_pos] = max_val;
                    idx_vals[o_pos] = max_idx;
                }
            }
        }
    }

    Ok((
        f64_vec_to_cpu_buf(pool, input.dtype, &out_vals)?,
        i64_vec_to_cpu_buf(pool, &idx_vals)?,
    ))
}

pub(crate) type Pool3dBwdDims = (usize, usize, usize, usize, usize, usize, usize, usize);

pub(crate) fn validate_fractional_max_pool3d_bwd(
    grad_out: &TensorView<'_>,
    indices: &TensorView<'_>,
    in_shape: [usize; 5],
) -> FireResult<Pool3dBwdDims> {
    ensure_float_dtype(grad_out.dtype, "fractional_max_pool3d_bwd")?;
    if !matches!(indices.dtype, DType::I64 | DType::I32) {
        return Err(FireError::DTypeMismatch(format!(
            "fractional_max_pool3d_bwd: indices must be I64 or I32, got {}",
            indices.dtype
        )));
    }
    validate_view_strides(grad_out, "fractional_max_pool3d_bwd")?;
    validate_view_strides(indices, "fractional_max_pool3d_bwd")?;
    if grad_out.shape != indices.shape {
        return Err(FireError::ShapeMismatch(format!(
            "fractional_max_pool3d_bwd: grad_out {} != indices {}",
            grad_out.shape, indices.shape
        )));
    }
    let [n, c, d_in, h_in, w_in] = in_shape;
    let (od, oh, ow) = match grad_out.shape.dims() {
        [gc, od, oh, ow] if n == 1 && *gc == c => (*od, *oh, *ow),
        [gn, gc, od, oh, ow] if *gn == n && *gc == c => (*od, *oh, *ow),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d_bwd: grad_out {} incompatible with in_shape {in_shape:?}",
                grad_out.shape
            )));
        }
    };
    let _ = checked_mul_all(&in_shape, "fractional_max_pool3d_bwd output")?;
    Ok((n, c, d_in, h_in, w_in, od, oh, ow))
}

/// CPU `fractional_max_pool3d` backward scatter-add matching `FractionalMaxPool3d.cpp`.
pub(crate) fn run_fractional_max_pool3d_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: [usize; 5],
) -> FireResult<PooledCpuBuffer> {
    let (n, c, d_in, h_in, w_in, od, oh, ow) =
        validate_fractional_max_pool3d_bwd(&grad_out, &indices, in_shape)?;
    let in_numel = n * c * d_in * h_in * w_in;
    if in_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let go = materialize_f64(&grad_out)?;
    let idx = materialize_i64(&indices)?;
    let planes = n * c;
    let in_dhw = d_in * h_in * w_in;
    let out_dhw = od * oh * ow;
    let mut grad_in = vec![0.0f64; in_numel];

    for p in 0..planes {
        let gi_base = p * in_dhw;
        let go_base = p * out_dhw;
        for o in 0..out_dhw {
            let target = idx[go_base + o];
            if target < 0 || (target as usize) >= in_dhw {
                return Err(FireError::OutOfBounds(format!(
                    "fractional_max_pool3d_bwd: index {target} out of bounds for volume size {in_dhw}"
                )));
            }
            grad_in[gi_base + target as usize] += go[go_base + o];
        }
    }
    f64_vec_to_cpu_buf(pool, grad_out.dtype, &grad_in)
}

// Threshold & RReLU Forward / Backward

pub(crate) fn validate_threshold_fwd(
    x: &TensorView<'_>,
    threshold: f64,
    value: f64,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "threshold")?;
    validate_view_strides(x, "threshold")?;
    if !threshold.is_finite() || !value.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold: threshold ({threshold}) and value ({value}) must be finite"
        )));
    }
    Ok(())
}

pub(crate) fn run_threshold_fwd(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    threshold: f64,
    value: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_threshold_fwd(&x, threshold, value)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "threshold")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let x_buf = require_cpu_buf(&x)?;
    let x_bytes = x_buf.as_slice();
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let t64 = threshold;
    let v64 = value;

    for flat in 0..numel {
        let v = read_view_flat_f64(&x, x_bytes, x_f32, flat)?;
        let y = if v <= t64 { v64 } else { v };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = y as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, y)?;
        }
    }
    Ok(out)
}

pub(crate) fn validate_threshold_bwd(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    threshold: f64,
) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "threshold_bwd")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "threshold_bwd: grad_out dtype {} != x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "threshold_bwd: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    validate_view_strides(grad_out, "threshold_bwd")?;
    validate_view_strides(x, "threshold_bwd")?;
    if !threshold.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold_bwd: threshold ({threshold}) must be finite"
        )));
    }
    Ok(())
}

pub(crate) fn run_threshold_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    threshold: f64,
) -> FireResult<PooledCpuBuffer> {
    validate_threshold_bwd(&grad_out, &x, threshold)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "threshold_bwd")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let t64 = threshold;

    for flat in 0..numel {
        let xv = read_view_flat_f64(&x, x_buf.as_slice(), x_f32, flat)?;
        let g = if xv <= t64 {
            0.0
        } else {
            read_view_flat_f64(&grad_out, go_buf.as_slice(), go_f32, flat)?
        };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = g as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, g)?;
        }
    }
    Ok(out)
}

pub(crate) fn validate_rrelu_fwd(x: &TensorView<'_>, noise: &TensorView<'_>) -> FireResult<()> {
    ensure_float_dtype(x.dtype, "rrelu")?;
    if noise.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "rrelu: noise dtype {} != x dtype {}",
            noise.dtype, x.dtype
        )));
    }
    if noise.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "rrelu: noise shape {} != x shape {}",
            noise.shape, x.shape
        )));
    }
    validate_view_strides(x, "rrelu")?;
    validate_view_strides(noise, "rrelu")?;
    Ok(())
}

pub(crate) fn run_rrelu_fwd(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    validate_rrelu_fwd(&x, &noise)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "rrelu")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&noise)?;
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let n_f32 = try_as_f32_slice(n_buf, noise.dtype);

    for flat in 0..numel {
        let xv = read_view_flat_f64(&x, x_buf.as_slice(), x_f32, flat)?;
        let y = if xv <= 0.0 {
            let nv = read_view_flat_f64(&noise, n_buf.as_slice(), n_f32, flat)?;
            xv * nv
        } else {
            xv
        };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = y as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, y)?;
        }
    }
    Ok(out)
}

pub(crate) fn validate_rrelu_bwd(
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    noise: &TensorView<'_>,
) -> FireResult<()> {
    validate_rrelu_fwd(x, noise)?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "rrelu_bwd: grad_out dtype {} != x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "rrelu_bwd: grad_out shape {} != x shape {}",
            grad_out.shape, x.shape
        )));
    }
    validate_view_strides(grad_out, "rrelu_bwd")?;
    Ok(())
}

pub(crate) fn run_rrelu_bwd(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    noise: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    validate_rrelu_bwd(&grad_out, &x, &noise)?;
    let numel = x.shape.numel();
    let mut out = pool.alloc_zeroed(checked_byte_len(numel, x.dtype, "rrelu_bwd")?)?;
    if numel == 0 {
        return Ok(out);
    }
    let go_buf = require_cpu_buf(&grad_out)?;
    let x_buf = require_cpu_buf(&x)?;
    let n_buf = require_cpu_buf(&noise)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let x_f32 = try_as_f32_slice(x_buf, x.dtype);
    let n_f32 = try_as_f32_slice(n_buf, noise.dtype);

    for flat in 0..numel {
        let xv = read_view_flat_f64(&x, x_buf.as_slice(), x_f32, flat)?;
        let go = read_view_flat_f64(&grad_out, go_buf.as_slice(), go_f32, flat)?;
        let g = if xv > 0.0 {
            go
        } else {
            let nv = read_view_flat_f64(&noise, n_buf.as_slice(), n_f32, flat)?;
            go * nv
        };
        if x.dtype == DType::F32 {
            out.as_f32_mut_slice()[flat] = g as f32;
        } else {
            write_f64_at(out.as_mut_slice(), x.dtype, flat, g)?;
        }
    }
    Ok(out)
}

// BSR SpMM & Sampled AddMM (CSR)

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_bsr_spmm(
    crow: &TensorView<'_>,
    col: &TensorView<'_>,
    vals: &TensorView<'_>,
    dense: &TensorView<'_>,
    m_blocks: usize,
    block_r: usize,
    block_c: usize,
    n_cols: usize,
) -> FireResult<Shape> {
    ensure_float_dtype(vals.dtype, "bsr_spmm")?;
    if dense.dtype != vals.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "bsr_spmm: dense dtype {} != vals dtype {}",
            dense.dtype, vals.dtype
        )));
    }
    if !matches!(crow.dtype, DType::I32 | DType::I64)
        || !matches!(col.dtype, DType::I32 | DType::I64)
    {
        return Err(FireError::DTypeMismatch(format!(
            "bsr_spmm: crow ({}) and col ({}) must be I32 or I64",
            crow.dtype, col.dtype
        )));
    }
    validate_view_strides(crow, "bsr_spmm")?;
    validate_view_strides(col, "bsr_spmm")?;
    validate_view_strides(vals, "bsr_spmm")?;
    validate_view_strides(dense, "bsr_spmm")?;
    if block_r == 0 || block_c == 0 {
        return Err(FireError::InvalidArgument(format!(
            "bsr_spmm: block dimensions ({block_r}, {block_c}) must be > 0"
        )));
    }
    let exp_crow = m_blocks
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds("bsr_spmm: m_blocks + 1 overflow".into()))?;
    if crow.shape.dims() != [exp_crow] {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: expected crow shape [{exp_crow}], got {}",
            crow.shape
        )));
    }
    if col.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: expected 1D col, got {}",
            col.shape
        )));
    }
    let nnz_blocks = col.shape.dims()[0];
    if vals.shape.dims() != [nnz_blocks, block_r, block_c] {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: expected vals shape [{nnz_blocks}, {block_r}, {block_c}], got {}",
            vals.shape
        )));
    }
    if dense.shape.rank() != 2
        || dense.shape.dims()[1] != n_cols
        || !dense.shape.dims()[0].is_multiple_of(block_c)
    {
        return Err(FireError::ShapeMismatch(format!(
            "bsr_spmm: dense shape {} incompatible with block_c={block_c}, n_cols={n_cols}",
            dense.shape
        )));
    }
    let m_rows = m_blocks
        .checked_mul(block_r)
        .ok_or_else(|| FireError::OutOfBounds("bsr_spmm: m_blocks * block_r overflow".into()))?;
    let _ = checked_mul_all(&[m_rows, n_cols], "bsr_spmm output")?;
    Ok(Shape::new(&[m_rows, n_cols]))
}

/// CPU Block Sparse Row SpMM: `BSR([m_blocks*block_r, k_blocks*block_c]) @ dense([K, n_cols])`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_bsr_spmm(
    pool: &Arc<CpuSlabPool>,
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    dense: TensorView<'_>,
    m_blocks: usize,
    block_r: usize,
    block_c: usize,
    n_cols: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_bsr_spmm(
        &crow, &col, &vals, &dense, m_blocks, block_r, block_c, n_cols,
    )?;
    let out_numel = out_shape.numel();
    let crow_vals = materialize_i64(&crow)?;
    let col_vals = materialize_i64(&col)?;
    let nnz_blocks = col_vals.len();
    let k_blocks = dense.shape.dims()[0] / block_c;

    // Always validate CSR/BSR index structure even when output is empty.
    if crow_vals[0] < 0 || (crow_vals[0] as usize) > nnz_blocks {
        return Err(FireError::InvalidArgument(format!(
            "bsr_spmm: invalid crow[0] = {}",
            crow_vals[0]
        )));
    }
    for br in 0..m_blocks {
        let start = crow_vals[br];
        let end = crow_vals[br + 1];
        if start < 0 || end < start || (end as usize) > nnz_blocks {
            return Err(FireError::InvalidArgument(format!(
                "bsr_spmm: invalid crow range [{start}, {end}) at block row {br} (nnz_blocks={nnz_blocks})"
            )));
        }
        for &bc in &col_vals[start as usize..end as usize] {
            if bc < 0 || (bc as usize) >= k_blocks {
                return Err(FireError::OutOfBounds(format!(
                    "bsr_spmm: block column index {bc} out of bounds for k_blocks={k_blocks}"
                )));
            }
        }
    }

    if out_numel == 0 {
        return pool.alloc_zeroed(0);
    }

    let val_f64 = materialize_f64(&vals)?;
    let dense_f64 = materialize_f64(&dense)?;
    let mut out = vec![0.0f64; out_numel];
    let block_area = block_r * block_c;

    for br in 0..m_blocks {
        let start = crow_vals[br] as usize;
        let end = crow_vals[br + 1] as usize;
        for (offset, &bc_raw) in col_vals[start..end].iter().enumerate() {
            let blk = start + offset;
            let bc = bc_raw as usize;
            let blk_off = blk * block_area;
            for lr in 0..block_r {
                let out_row = (br * block_r + lr) * n_cols;
                let v_row = blk_off + lr * block_c;
                for lc in 0..block_c {
                    let a_val = val_f64[v_row + lc];
                    let d_row = (bc * block_c + lc) * n_cols;
                    for j in 0..n_cols {
                        out[out_row + j] += a_val * dense_f64[d_row + j];
                    }
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, vals.dtype, &out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_sampled_addmm_csr(
    crow: &TensorView<'_>,
    col: &TensorView<'_>,
    vals: &TensorView<'_>,
    mat1: &TensorView<'_>,
    mat2: &TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
    beta: f32,
    alpha: f32,
) -> FireResult<Shape> {
    ensure_float_dtype(vals.dtype, "sampled_addmm_csr")?;
    if mat1.dtype != vals.dtype || mat2.dtype != vals.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "sampled_addmm_csr: dtype mismatch vals={}, mat1={}, mat2={}",
            vals.dtype, mat1.dtype, mat2.dtype
        )));
    }
    if !matches!(crow.dtype, DType::I32 | DType::I64)
        || !matches!(col.dtype, DType::I32 | DType::I64)
    {
        return Err(FireError::DTypeMismatch(format!(
            "sampled_addmm_csr: crow ({}) and col ({}) must be I32 or I64",
            crow.dtype, col.dtype
        )));
    }
    if !beta.is_finite() || !alpha.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "sampled_addmm_csr: beta ({beta}) and alpha ({alpha}) must be finite"
        )));
    }
    validate_view_strides(crow, "sampled_addmm_csr")?;
    validate_view_strides(col, "sampled_addmm_csr")?;
    validate_view_strides(vals, "sampled_addmm_csr")?;
    validate_view_strides(mat1, "sampled_addmm_csr")?;
    validate_view_strides(mat2, "sampled_addmm_csr")?;

    let exp_crow = m
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds("sampled_addmm_csr: m + 1 overflow".into()))?;
    if crow.shape.dims() != [exp_crow] {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: expected crow shape [{exp_crow}], got {}",
            crow.shape
        )));
    }
    if col.shape.rank() != 1
        || vals.shape.rank() != 1
        || col.shape.dims()[0] != vals.shape.dims()[0]
    {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: col ({}) and vals ({}) must be 1D with equal nnz",
            col.shape, vals.shape
        )));
    }
    if mat1.shape.dims() != [m, k] {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: expected mat1 shape [{m}, {k}], got {}",
            mat1.shape
        )));
    }
    if mat2.shape.dims() != [k, n] {
        return Err(FireError::ShapeMismatch(format!(
            "sampled_addmm_csr: expected mat2 shape [{k}, {n}], got {}",
            mat2.shape
        )));
    }
    Ok(vals.shape.clone())
}

/// CPU `sampled_addmm_csr`: computes `beta * vals[p] + alpha * dot(mat1[i, :], mat2[:, col[p]])`
/// at every non-zero coordinate `(i, col[p])` of the CSR sparsity pattern.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sampled_addmm_csr(
    pool: &Arc<CpuSlabPool>,
    crow: TensorView<'_>,
    col: TensorView<'_>,
    vals: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
    beta: f32,
    alpha: f32,
) -> FireResult<PooledCpuBuffer> {
    let out_shape =
        validate_sampled_addmm_csr(&crow, &col, &vals, &mat1, &mat2, m, k, n, beta, alpha)?;
    let nnz = out_shape.numel();
    let crow_vals = materialize_i64(&crow)?;
    let col_vals = materialize_i64(&col)?;

    if crow_vals[0] < 0 || (crow_vals[0] as usize) > nnz {
        return Err(FireError::InvalidArgument(format!(
            "sampled_addmm_csr: invalid crow[0] = {}",
            crow_vals[0]
        )));
    }
    for row in 0..m {
        let start = crow_vals[row];
        let end = crow_vals[row + 1];
        if start < 0 || end < start || (end as usize) > nnz {
            return Err(FireError::InvalidArgument(format!(
                "sampled_addmm_csr: invalid crow range [{start}, {end}) at row {row} (nnz={nnz})"
            )));
        }
        for &c_idx in &col_vals[start as usize..end as usize] {
            if c_idx < 0 || (c_idx as usize) >= n {
                return Err(FireError::OutOfBounds(format!(
                    "sampled_addmm_csr: column index {c_idx} out of bounds for n={n}"
                )));
            }
        }
    }

    if nnz == 0 {
        return pool.alloc_zeroed(0);
    }

    let val_f64 = materialize_f64(&vals)?;
    let m1 = materialize_f64(&mat1)?;
    let m2 = materialize_f64(&mat2)?;
    let beta64 = f64::from(beta);
    let alpha64 = f64::from(alpha);
    let mut out = vec![0.0f64; nnz];

    for row in 0..m {
        let start = crow_vals[row] as usize;
        let end = crow_vals[row + 1] as usize;
        let m1_row = row * k;
        for p in start..end {
            let c_idx = col_vals[p] as usize;
            let base_term = if beta64 == 0.0 {
                0.0
            } else {
                beta64 * val_f64[p]
            };
            let mm_term = if alpha64 == 0.0 {
                0.0
            } else {
                let mut dot = 0.0f64;
                for t in 0..k {
                    dot += m1[m1_row + t] * m2[t * n + c_idx];
                }
                alpha64 * dot
            };
            out[p] = base_term + mm_term;
        }
    }

    f64_vec_to_cpu_buf(pool, vals.dtype, &out)
}

// Semi-Structured 2:4 Sparse Matrix Multiplication

pub(crate) fn validate_semi_structured_2_4_mm(
    compressed_values: &TensorView<'_>,
    metadata: &TensorView<'_>,
    rhs: &TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<Shape> {
    let op = "semi_structured_2_4_mm";
    ensure_float_dtype(compressed_values.dtype, op)?;
    if rhs.dtype != compressed_values.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: rhs dtype {} != compressed_values dtype {}",
            rhs.dtype, compressed_values.dtype
        )));
    }
    if metadata.dtype != DType::U8 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: metadata must have U8 dtype, got {}",
            metadata.dtype
        )));
    }
    validate_view_strides(compressed_values, op)?;
    validate_view_strides(metadata, op)?;
    validate_view_strides(rhs, op)?;
    if !k.is_multiple_of(4) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: trailing dimension K ({k}) must be divisible by 4"
        )));
    }
    let comp_k = k / 2;
    let groups = k / 4;
    if compressed_values.shape.dims() != [m, comp_k] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected compressed_values shape [{m}, {comp_k}], got {}",
            compressed_values.shape
        )));
    }
    if metadata.shape.dims() != [m, groups] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected metadata shape [{m}, {groups}], got {}",
            metadata.shape
        )));
    }
    if rhs.shape.dims() != [k, n] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected rhs shape [{k}, {n}], got {}",
            rhs.shape
        )));
    }
    let out_shape = Shape::try_new(&[m, n])?;
    let _ = out_shape.checked_numel()?;
    Ok(out_shape)
}

/// CPU `2:4` semi-structured sparse-dense matrix multiplication:
/// `out[i, j] = sum_{g=0..K/4} (comp[i, 2g] * rhs[4g + i0, j] + comp[i, 2g + 1] * rhs[4g + i1, j])`.
pub(crate) fn run_semi_structured_2_4_mm(
    pool: &Arc<CpuSlabPool>,
    compressed_values: TensorView<'_>,
    metadata: TensorView<'_>,
    rhs: TensorView<'_>,
    m: usize,
    k: usize,
    n: usize,
) -> FireResult<PooledCpuBuffer> {
    let out_shape = validate_semi_structured_2_4_mm(&compressed_values, &metadata, &rhs, m, k, n)?;
    let out_numel = out_shape.checked_numel()?;
    let groups = k / 4;
    let comp_k = k / 2;

    // Validate all metadata bytes even when `n == 0`.
    let meta_numel = checked_mul_all(&[m, groups], "semi_structured_2_4_mm metadata")?;
    let mut meta_pairs = Vec::with_capacity(meta_numel);
    if meta_numel > 0 {
        let meta_buf = require_cpu_buf(&metadata)?;
        let meta_raw = meta_buf.as_slice();
        let m_st = metadata.strides.as_slice();
        for i in 0..m {
            for g in 0..groups {
                let idx = metadata.offset + i * m_st[0] + g * m_st[1];
                let byte = *meta_raw.get(idx).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "semi_structured_2_4_mm: metadata index {idx} out of bounds for buffer of {} bytes",
                        meta_raw.len()
                    ))
                })?;
                let upper = byte >> 4;
                let i0 = (byte & 3) as usize;
                let i1 = ((byte >> 2) & 3) as usize;
                if upper != 0 || i0 >= i1 {
                    return Err(FireError::InvalidArgument(format!(
                        "semi_structured_2_4_mm: invalid 2:4 metadata byte 0x{byte:02x} at ({i}, {g}) (expected upper 4 bits 0 and i0 < i1)"
                    )));
                }
                meta_pairs.push((i0, i1));
            }
        }
    }

    if out_numel == 0 {
        return pool.alloc_zeroed(0);
    }
    if groups == 0 {
        return pool.alloc_zeroed(checked_byte_len(
            out_numel,
            compressed_values.dtype,
            "semi_structured_2_4_mm",
        )?);
    }

    let comp = materialize_f64(&compressed_values)?;
    let b = materialize_f64(&rhs)?;
    let mut out = vec![0.0f64; out_numel];

    for i in 0..m {
        let out_row = i * n;
        let comp_row = i * comp_k;
        let meta_row = i * groups;
        for g in 0..groups {
            let (i0, i1) = meta_pairs[meta_row + g];
            let v0 = comp[comp_row + 2 * g];
            let v1 = comp[comp_row + 2 * g + 1];
            let b0_row = (4 * g + i0) * n;
            let b1_row = (4 * g + i1) * n;
            for j in 0..n {
                out[out_row + j] += v0 * b[b0_row + j] + v1 * b[b1_row + j];
            }
        }
    }

    f64_vec_to_cpu_buf(pool, compressed_values.dtype, &out)
}
