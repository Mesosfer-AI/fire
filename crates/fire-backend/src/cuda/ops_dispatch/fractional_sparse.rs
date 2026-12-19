//! `conv_tbc`, 2D/3D fractional max pooling, BSR SpMM, CSR SDDMM (`sampled_addmm`),
//! `threshold`, and `rrelu` CUDA dispatchers.

use fire_types::{DType, FireError, FireResult, Shape};

use super::flex_attention::{
    f32_to_le_bytes, i64_to_le_bytes, read_f32_slice, read_i64_slice, read_idx_as_i64, require_f32,
    require_index_dtype,
};
use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_strided as grid_1d,
    is_mock_cuda, CudaBufRef, BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_flex_sparse::{
    CudaRreluThresholdMode, CUDA_WAVE14_BSR_SPMM_F32_SRC, CUDA_WAVE14_CONV_TBC_BWD_F32_SRC,
    CUDA_WAVE14_CONV_TBC_FWD_F32_SRC, CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
    CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC, CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
    CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

#[inline]
pub(super) fn frac_pool_start_host(
    sample: f32,
    out_idx: usize,
    input_size: usize,
    output_size: usize,
    pool_size: usize,
) -> usize {
    let max_start = input_size - pool_size;
    if output_size <= 1 || out_idx + 1 >= output_size {
        return max_start;
    }
    let alpha = max_start as f32 / (output_size - 1) as f32;
    let offset = (sample * alpha) as isize;
    let v = (((out_idx as f32 + sample) * alpha) as isize) - offset;
    v.clamp(0, max_start as isize) as usize
}

#[inline]
fn splitmix_uniform_host(seed: u64, idx: u64, lower: f32, upper: f32) -> f32 {
    let mut z = seed.wrapping_add(idx.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
    let mut val = (f64::from(lower) + u * (f64::from(upper) - f64::from(lower))) as f32;
    if lower < upper && val >= upper {
        val = lower + 0.999_999_9f32 * (upper - lower);
    }
    val
}

impl CudaContext {
    // 5. Conv TBC Forward (`run_conv_tbc_fwd_cuda`)

    /// Executes `conv_tbc` forward on CUDA via `fire_cuda_conv_tbc_fwd_f32`.
    ///
    /// Shapes: `input [T_in, B, C_in]`, `weight [K, C_in, C_out]`, optional `bias [C_out]`.
    pub fn run_conv_tbc_fwd_cuda(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        pad: usize,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_conv_tbc_fwd_cuda";
        require_f32(&input, OP, "input")?;
        require_f32(&weight, OP, "weight")?;
        if input.shape.rank() != 3 || weight.shape.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: input [T, B, Cin] and weight [K, Cin, Cout] must be 3D, got {} and {}",
                input.shape, weight.shape
            )));
        }
        let id = input.shape.dims();
        let wd = weight.shape.dims();
        let (t_in, batch, c_in) = (id[0], id[1], id[2]);
        let (k_size, w_cin, c_out) = (wd[0], wd[1], wd[2]);
        if c_in != w_cin || k_size == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: channel mismatch ({c_in} vs {w_cin}) or zero kernel width ({k_size})"
            )));
        }
        let padded_plus_one = pad
            .checked_mul(2)
            .and_then(|p2| t_in.checked_add(p2))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: padded T overflow")))?;
        if padded_plus_one < k_size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: padded input length {} < kernel width {k_size}",
                padded_plus_one - 1
            )));
        }
        let t_out = padded_plus_one - k_size;
        let out_shape = Shape::try_new(&[t_out, batch, c_out])?;

        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda_w14(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda_w14(weight, OP, "weight")?;
        let (b_ref, b_off_sz) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            if bv.shape.rank() != 1 || bv.shape.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: bias must have shape [{c_out}], got {}",
                    bv.shape
                )));
            }
            let (buf, off) = self.ensure_contiguous_cuda_w14(bv, OP, "bias")?;
            (Some(buf), off)
        } else {
            (None, 0)
        };

        let out_numel = out_shape.checked_numel()?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf));
        }

        let mut in_ptr = in_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr);
        let mut out_ptr = out_buf.device_ptr();
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut ti_u32 = checked_u32(t_in, OP, "t_in")?;
        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut cin_u32 = checked_u32(c_in, OP, "c_in")?;
        let mut k_u32 = checked_u32(k_size, OP, "k_size")?;
        let mut cout_u32 = checked_u32(c_out, OP, "c_out")?;
        let mut to_u32 = checked_u32(t_out, OP, "t_out")?;
        let mut pad_u32 = checked_u32(pad, OP, "pad")?;

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut ti_u32),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut cin_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut cout_u32),
            arg_ptr(&mut to_u32),
            arg_ptr(&mut pad_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_conv_tbc_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_conv_tbc_fwd_f32",
                CUDA_WAVE14_CONV_TBC_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(in_buf.as_buf(), in_off_sz, input.shape.checked_numel()?)?;
            let wv = read_f32_slice(w_buf.as_buf(), w_off_sz, weight.shape.checked_numel()?)?;
            let bv = match &b_ref {
                Some(br) => Some(read_f32_slice(br.as_buf(), b_off_sz, c_out)?),
                None => None,
            };
            let mut ov = vec![0.0f32; out_numel];
            for to in 0..t_out {
                for b in 0..batch {
                    for oc in 0..c_out {
                        let mut acc = bv.as_ref().map_or(0.0f32, |v| v[oc]);
                        for k in 0..k_size {
                            let ti = (to + k) as isize - pad as isize;
                            if ti < 0 || ti >= t_in as isize {
                                continue;
                            }
                            let x_base = (ti as usize * batch + b) * c_in;
                            let w_base = k * c_in * c_out + oc;
                            for ic in 0..c_in {
                                acc += xv[x_base + ic] * wv[w_base + ic * c_out];
                            }
                        }
                        ov[(to * batch + b) * c_out + oc] = acc;
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok((out_shape, out_buf))
    }

    // 6. Conv TBC Backward (`run_conv_tbc_bwd_cuda`)

    /// Executes atomic-free `conv_tbc` backward `(grad_input, grad_weight, Option<grad_bias>)`
    /// on CUDA via `fire_cuda_conv_tbc_bwd_f32`.
    pub fn run_conv_tbc_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        has_bias: bool,
        pad: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_conv_tbc_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&input, OP, "input")?;
        require_f32(&weight, OP, "weight")?;
        if grad_out.shape.rank() != 3 || input.shape.rank() != 3 || weight.shape.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out, input, and weight must all be 3D"
            )));
        }
        let id = input.shape.dims();
        let wd = weight.shape.dims();
        let gd = grad_out.shape.dims();
        let (t_in, batch, c_in) = (id[0], id[1], id[2]);
        let (k_size, w_cin, c_out) = (wd[0], wd[1], wd[2]);
        if c_in != w_cin || k_size == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: channel mismatch ({c_in} vs {w_cin}) or zero kernel width ({k_size})"
            )));
        }
        let padded_plus_one = pad
            .checked_mul(2)
            .and_then(|p2| t_in.checked_add(p2))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: padded T overflow")))?;
        if padded_plus_one < k_size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: padded input length {} < kernel width {k_size}",
                padded_plus_one - 1
            )));
        }
        let t_out = padded_plus_one - k_size;
        if gd != [t_out, batch, c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible shapes grad_out={}, input={}, weight={}",
                grad_out.shape, input.shape, weight.shape
            )));
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, OP, "grad_out")?;
        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda_w14(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda_w14(weight, OP, "weight")?;

        let in_numel = input.shape.checked_numel()?;
        let w_numel = weight.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;

        let mut gx_buf =
            self.pool
                .alloc_uninit(checked_elem_bytes(in_numel, 4, OP, "grad_input")?)?;
        let mut gw_buf =
            self.pool
                .alloc_uninit(checked_elem_bytes(w_numel, 4, OP, "grad_weight")?)?;
        let mut gb_buf = if has_bias {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(c_out, 4, OP, "grad_bias")?)?,
            )
        } else {
            None
        };

        let mut go_ptr = go_buf.device_ptr();
        let mut in_ptr = in_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut ti_u32 = checked_u32(t_in, OP, "t_in")?;
        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut cin_u32 = checked_u32(c_in, OP, "c_in")?;
        let mut k_u32 = checked_u32(k_size, OP, "k_size")?;
        let mut cout_u32 = checked_u32(c_out, OP, "c_out")?;
        let mut to_u32 = checked_u32(t_out, OP, "t_out")?;
        let mut pad_u32 = checked_u32(pad, OP, "pad")?;

        for (mode_val, dst_ptr_opt, count) in [
            (0u32, Some(gx_buf.device_ptr()), in_numel),
            (1u32, Some(gw_buf.device_ptr()), w_numel),
            (2u32, gb_buf.as_ref().map(CudaBuffer::device_ptr), c_out),
        ] {
            let Some(mut dst_ptr) = dst_ptr_opt else {
                continue;
            };
            if count == 0 {
                continue;
            }
            let mut mode = mode_val;
            let mut args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut in_ptr),
                arg_ptr(&mut w_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut in_off),
                arg_ptr(&mut w_off),
                arg_ptr(&mut ti_u32),
                arg_ptr(&mut b_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut k_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut to_u32),
                arg_ptr(&mut pad_u32),
                arg_ptr(&mut mode),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_cuda_conv_tbc_bwd_f32`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_conv_tbc_bwd_f32",
                    CUDA_WAVE14_CONV_TBC_BWD_F32_SRC,
                    &[],
                    grid_1d(count, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, go_numel)?;
            let xv = read_f32_slice(in_buf.as_buf(), in_off_sz, in_numel)?;
            let wv = read_f32_slice(w_buf.as_buf(), w_off_sz, w_numel)?;

            let mut gx = vec![0.0f32; in_numel];
            for ti in 0..t_in {
                for b in 0..batch {
                    for ic in 0..c_in {
                        let mut acc = 0.0f32;
                        for k in 0..k_size {
                            let to = (ti + pad) as isize - k as isize;
                            if to < 0 || to >= t_out as isize {
                                continue;
                            }
                            let go_base = (to as usize * batch + b) * c_out;
                            let w_base = (k * c_in + ic) * c_out;
                            for oc in 0..c_out {
                                acc += gov[go_base + oc] * wv[w_base + oc];
                            }
                        }
                        gx[(ti * batch + b) * c_in + ic] = acc;
                    }
                }
            }
            gx_buf.write_from_host_bytes(&f32_to_le_bytes(&gx))?;

            let mut gw = vec![0.0f32; w_numel];
            for k in 0..k_size {
                for ic in 0..c_in {
                    for oc in 0..c_out {
                        let mut acc = 0.0f32;
                        for to in 0..t_out {
                            let ti = (to + k) as isize - pad as isize;
                            if ti < 0 || ti >= t_in as isize {
                                continue;
                            }
                            for b in 0..batch {
                                acc += xv[(ti as usize * batch + b) * c_in + ic]
                                    * gov[(to * batch + b) * c_out + oc];
                            }
                        }
                        gw[(k * c_in + ic) * c_out + oc] = acc;
                    }
                }
            }
            gw_buf.write_from_host_bytes(&f32_to_le_bytes(&gw))?;

            if let Some(ref mut gb) = gb_buf {
                let mut gbv = vec![0.0f32; c_out];
                for to in 0..t_out {
                    for b in 0..batch {
                        for (oc, slot) in gbv.iter_mut().enumerate() {
                            *slot += gov[(to * batch + b) * c_out + oc];
                        }
                    }
                }
                gb.write_from_host_bytes(&f32_to_le_bytes(&gbv))?;
            }
        }

        Ok((gx_buf, gw_buf, gb_buf))
    }

    // 7. Fractional Max Pool 2D Forward (`run_fractional_max_pool2d_fwd_cuda`)

    /// Executes 2D fractional max pooling forward via `fire_cuda_fractional_max_pool2d_fwd_f32`.
    ///
    /// Returns `(out_shape, out_buf [F32], indices_buf [I64])`.
    pub fn run_fractional_max_pool2d_fwd_cuda(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        output_size: [usize; 2],
        random_samples: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fractional_max_pool2d_fwd_cuda";
        require_f32(&x, OP, "x")?;
        require_f32(&random_samples, OP, "random_samples")?;
        let (unbatched, n, c, h_in, w_in) = match x.shape.rank() {
            3 => (
                true,
                1,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
            ),
            4 => (
                false,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape
                )));
            }
        };
        let (kh, kw) = (kernel_size[0], kernel_size[1]);
        let (h_out, w_out) = (output_size[0], output_size[1]);
        if kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: kernel_size and output_size must be positive"
            )));
        }
        if h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: output_size + kernel_size - 1 exceeds input ({h_in}, {w_in})"
            )));
        }
        let rs_ok = if unbatched {
            random_samples.shape.dims() == [c, 2] || random_samples.shape.dims() == [1, c, 2]
        } else {
            random_samples.shape.dims() == [n, c, 2]
        };
        if !rs_ok {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: random_samples shape {} incompatible with (N={n}, C={c}, 2)",
                random_samples.shape
            )));
        }

        let out_shape = if unbatched {
            Shape::try_new(&[c, h_out, w_out])?
        } else {
            Shape::try_new(&[n, c, h_out, w_out])?
        };
        let planes = n * c;
        let out_numel = out_shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (rs_buf, rs_off_sz) =
            self.ensure_contiguous_cuda_w14(random_samples, OP, "random_samples")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let mut idx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "indices")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf, idx_buf));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut rs_ptr = rs_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut rs_off = checked_u64(rs_off_sz, OP, "rs_off")?;
        let mut p_u32 = checked_u32(planes, OP, "planes")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut kh_u32 = checked_u32(kh, OP, "kh")?;
        let mut kw_u32 = checked_u32(kw, OP, "kw")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut rs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rs_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_fractional_max_pool2d_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fractional_max_pool2d_fwd_f32",
                CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, x.shape.checked_numel()?)?;
            let rsv = read_f32_slice(rs_buf.as_buf(), rs_off_sz, planes * 2)?;
            let mut ov = vec![0.0f32; out_numel];
            let mut iv = vec![0i64; out_numel];
            let in_hw = h_in * w_in;
            let out_hw = h_out * w_out;
            for p in 0..planes {
                let u_w = rsv[p * 2];
                let u_h = rsv[p * 2 + 1];
                let in_base = p * in_hw;
                let out_base = p * out_hw;
                for oh in 0..h_out {
                    let h0 = frac_pool_start_host(u_h, oh, h_in, h_out, kh);
                    for ow in 0..w_out {
                        let w0 = frac_pool_start_host(u_w, ow, w_in, w_out, kw);
                        let mut best_val = f32::NEG_INFINITY;
                        let mut best_idx = (h0 * w_in + w0) as i64;
                        let mut first = true;
                        for ih in h0..(h0 + kh) {
                            for iw in w0..(w0 + kw) {
                                let flat = ih * w_in + iw;
                                let v = xv[in_base + flat];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat as i64;
                                    first = false;
                                }
                            }
                        }
                        let o_pos = out_base + oh * w_out + ow;
                        ov[o_pos] = best_val;
                        iv[o_pos] = best_idx;
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            idx_buf.write_from_host_bytes(&i64_to_le_bytes(&iv))?;
        }

        Ok((out_shape, out_buf, idx_buf))
    }

    // 8. Fractional Max Pool 2D Backward (`run_fractional_max_pool2d_bwd_cuda`)

    /// Executes 2D fractional max pooling backward via `fire_cuda_fractional_max_pool2d_bwd_f32`.
    pub fn run_fractional_max_pool2d_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_fractional_max_pool2d_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        if indices.dtype != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: indices must have dtype I64, got {}",
                indices.dtype
            )));
        }
        if grad_out.shape != indices.shape || grad_out.shape.rank() != input_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}), indices ({}), input_shape ({input_shape}) mismatch",
                grad_out.shape, indices.shape
            )));
        }
        let (planes, in_spatial, out_spatial) = match input_shape.rank() {
            3 => {
                if grad_out.shape.dims()[0] != input_shape.dims()[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading channel dim must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0],
                    input_shape.dims()[1] * input_shape.dims()[2],
                    grad_out.shape.dims()[1] * grad_out.shape.dims()[2],
                )
            }
            4 => {
                if grad_out.shape.dims()[..2] != input_shape.dims()[..2] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading [N, C] dims must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0] * input_shape.dims()[1],
                    input_shape.dims()[2] * input_shape.dims()[3],
                    grad_out.shape.dims()[2] * grad_out.shape.dims()[3],
                )
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 3D or 4D input_shape, got {input_shape}"
                )));
            }
        };
        self.run_fractional_max_pool_bwd_common(
            grad_out,
            indices,
            input_shape,
            planes,
            in_spatial,
            out_spatial,
            OP,
        )
    }

    // 9. Fractional Max Pool 3D Forward (`run_fractional_max_pool3d_fwd_cuda`)

    /// Executes 3D fractional max pooling forward via `fire_cuda_fractional_max_pool3d_fwd_f32`.
    ///
    /// Returns `(out_shape, out_buf [F32], indices_buf [I64])`.
    pub fn run_fractional_max_pool3d_fwd_cuda(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 3],
        output_size: [usize; 3],
        random_samples: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fractional_max_pool3d_fwd_cuda";
        require_f32(&x, OP, "x")?;
        require_f32(&random_samples, OP, "random_samples")?;
        let (unbatched, n, c, d_in, h_in, w_in) = match x.shape.rank() {
            4 => (
                true,
                1,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
            ),
            5 => (
                false,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
                x.shape.dims()[4],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    x.shape
                )));
            }
        };
        let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
        let (d_out, h_out, w_out) = (output_size[0], output_size[1], output_size[2]);
        if kd == 0 || kh == 0 || kw == 0 || d_out == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: kernel_size and output_size must be positive"
            )));
        }
        if d_in < kd + d_out - 1 || h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: output_size + kernel_size - 1 exceeds input ({d_in}, {h_in}, {w_in})"
            )));
        }
        let rs_ok = if unbatched {
            random_samples.shape.dims() == [c, 3] || random_samples.shape.dims() == [1, c, 3]
        } else {
            random_samples.shape.dims() == [n, c, 3]
        };
        if !rs_ok {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: random_samples shape {} incompatible with (N={n}, C={c}, 3)",
                random_samples.shape
            )));
        }

        let out_shape = if unbatched {
            Shape::try_new(&[c, d_out, h_out, w_out])?
        } else {
            Shape::try_new(&[n, c, d_out, h_out, w_out])?
        };
        let planes = n * c;
        let out_numel = out_shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (rs_buf, rs_off_sz) =
            self.ensure_contiguous_cuda_w14(random_samples, OP, "random_samples")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let mut idx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "indices")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf, idx_buf));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut rs_ptr = rs_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut rs_off = checked_u64(rs_off_sz, OP, "rs_off")?;
        let mut p_u32 = checked_u32(planes, OP, "planes")?;
        let mut din_u32 = checked_u32(d_in, OP, "d_in")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut dout_u32 = checked_u32(d_out, OP, "d_out")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut kd_u32 = checked_u32(kd, OP, "kd")?;
        let mut kh_u32 = checked_u32(kh, OP, "kh")?;
        let mut kw_u32 = checked_u32(kw, OP, "kw")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut rs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rs_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut din_u32),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut dout_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut kd_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_fractional_max_pool3d_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fractional_max_pool3d_fwd_f32",
                CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, x.shape.checked_numel()?)?;
            let rsv = read_f32_slice(rs_buf.as_buf(), rs_off_sz, planes * 3)?;
            let mut ov = vec![0.0f32; out_numel];
            let mut iv = vec![0i64; out_numel];
            let in_hw = h_in * w_in;
            let in_dhw = d_in * in_hw;
            let out_dhw = d_out * h_out * w_out;
            for p in 0..planes {
                let u_d = rsv[p * 3];
                let u_h = rsv[p * 3 + 1];
                let u_w = rsv[p * 3 + 2];
                let in_base = p * in_dhw;
                let out_base = p * out_dhw;
                for od in 0..d_out {
                    let d0 = frac_pool_start_host(u_d, od, d_in, d_out, kd);
                    for oh in 0..h_out {
                        let h0 = frac_pool_start_host(u_h, oh, h_in, h_out, kh);
                        for ow in 0..w_out {
                            let w0 = frac_pool_start_host(u_w, ow, w_in, w_out, kw);
                            let mut best_val = f32::NEG_INFINITY;
                            let mut best_idx = (d0 * in_hw + h0 * w_in + w0) as i64;
                            let mut first = true;
                            for id in d0..(d0 + kd) {
                                for ih in h0..(h0 + kh) {
                                    for iw in w0..(w0 + kw) {
                                        let flat = id * in_hw + ih * w_in + iw;
                                        let v = xv[in_base + flat];
                                        if first || v > best_val || v.is_nan() {
                                            best_val = v;
                                            best_idx = flat as i64;
                                            first = false;
                                        }
                                    }
                                }
                            }
                            let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                            ov[o_pos] = best_val;
                            iv[o_pos] = best_idx;
                        }
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            idx_buf.write_from_host_bytes(&i64_to_le_bytes(&iv))?;
        }

        Ok((out_shape, out_buf, idx_buf))
    }

    // 10. Fractional Max Pool 3D Backward (`run_fractional_max_pool3d_bwd_cuda`)

    /// Executes 3D fractional max pooling backward via `fire_cuda_fractional_max_pool2d_bwd_f32`.
    pub fn run_fractional_max_pool3d_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_fractional_max_pool3d_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        if indices.dtype != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: indices must have dtype I64, got {}",
                indices.dtype
            )));
        }
        if grad_out.shape != indices.shape || grad_out.shape.rank() != input_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}), indices ({}), input_shape ({input_shape}) mismatch",
                grad_out.shape, indices.shape
            )));
        }
        let (planes, in_spatial, out_spatial) = match input_shape.rank() {
            4 => {
                if grad_out.shape.dims()[0] != input_shape.dims()[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading channel dim must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0],
                    input_shape.dims()[1] * input_shape.dims()[2] * input_shape.dims()[3],
                    grad_out.shape.dims()[1] * grad_out.shape.dims()[2] * grad_out.shape.dims()[3],
                )
            }
            5 => {
                if grad_out.shape.dims()[..2] != input_shape.dims()[..2] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading [N, C] dims must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0] * input_shape.dims()[1],
                    input_shape.dims()[2] * input_shape.dims()[3] * input_shape.dims()[4],
                    grad_out.shape.dims()[2] * grad_out.shape.dims()[3] * grad_out.shape.dims()[4],
                )
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 4D or 5D input_shape, got {input_shape}"
                )));
            }
        };
        self.run_fractional_max_pool_bwd_common(
            grad_out,
            indices,
            input_shape,
            planes,
            in_spatial,
            out_spatial,
            OP,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fractional_max_pool_bwd_common(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
        planes: usize,
        in_spatial: usize,
        out_spatial: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let in_numel = input_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, op, "grad_out")?;
        let (idx_buf, idx_off_sz) = self.ensure_contiguous_cuda_w14(indices, op, "indices")?;
        let mut gi_buf = self.alloc_zeroed_f32_stream_safe(in_numel, op)?;
        if in_numel == 0 || out_numel == 0 {
            return Ok(gi_buf);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut gi_ptr = gi_buf.device_ptr();
        let mut go_off = checked_u64(go_off_sz, op, "go_off")?;
        let mut idx_off = checked_u64(idx_off_sz, op, "idx_off")?;
        let mut p_u32 = checked_u32(planes, op, "planes")?;
        let mut in_sp = checked_u64(in_spatial, op, "in_spatial")?;
        let mut out_sp = checked_u64(out_spatial, op, "out_spatial")?;

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut in_sp),
            arg_ptr(&mut out_sp),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_fractional_max_pool2d_bwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fractional_max_pool2d_bwd_f32",
                CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
                &[],
                grid_1d(out_numel, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, out_numel)?;
            let idxv = read_i64_slice(idx_buf.as_buf(), idx_off_sz, out_numel)?;
            let mut gi = vec![0.0f32; in_numel];
            for gid in 0..out_numel {
                let p = gid / out_spatial;
                let idx = idxv[gid];
                if idx >= 0 && (idx as usize) < in_spatial {
                    gi[p * in_spatial + idx as usize] += gov[gid];
                }
            }
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&gi))?;
        }

        Ok(gi_buf)
    }

    // 11. Block Sparse Row SpMM (`run_bsr_spmm_cuda`)

    /// Executes Block CSR SpMM `C [M, N] = A_bsr [M, K] @ B [K, N]` via `fire_cuda_bsr_spmm_f32`.
    pub fn run_bsr_spmm_cuda(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        dense_b: TensorView<'_>,
        m: usize,
        k: usize,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_bsr_spmm_cuda";
        let crow_is_i64 = require_index_dtype(&crow_indices, OP, "crow_indices")?;
        let col_is_i64 = require_index_dtype(&col_indices, OP, "col_indices")?;
        if crow_is_i64 != col_is_i64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: crow_indices ({}) and col_indices ({}) must share dtype",
                crow_indices.dtype, col_indices.dtype
            )));
        }
        require_f32(&values, OP, "values")?;
        require_f32(&dense_b, OP, "dense_b")?;
        if values.shape.rank() != 3 || dense_b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: values must be 3D [nnzb, br, bc] and dense_b 2D [K, N], got {} and {}",
                values.shape, dense_b.shape
            )));
        }
        let vd = values.shape.dims();
        let bd = dense_b.shape.dims();
        let (nnzb, br, bc) = (vd[0], vd[1], vd[2]);
        let (kb_dense, n) = (bd[0], bd[1]);
        if br == 0 || bc == 0 || !m.is_multiple_of(br) || !k.is_multiple_of(bc) || kb_dense != k {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid BSR block/matrix dims m={m}, k={k}, br={br}, bc={bc}, dense_b={}",
                dense_b.shape
            )));
        }
        let mb = m / br;
        let kb = k / bc;
        if crow_indices.shape.dims() != [mb + 1] || col_indices.shape.dims() != [nnzb] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: crow ({}) or col ({}) shape mismatch (expected [{}], [{nnzb}])",
                crow_indices.shape,
                col_indices.shape,
                mb + 1
            )));
        }

        let out_shape = Shape::try_new(&[m, n])?;
        let out_numel = out_shape.checked_numel()?;
        let (crow_buf, crow_off_sz) =
            self.ensure_contiguous_cuda_w14(crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) =
            self.ensure_contiguous_cuda_w14(col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_cuda_w14(values, OP, "values")?;
        let (b_buf, b_off_sz) = self.ensure_contiguous_cuda_w14(dense_b, OP, "dense_b")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf));
        }

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut br_u32 = checked_u32(br, OP, "br")?;
        let mut bc_u32 = checked_u32(bc, OP, "bc")?;
        let mut nnzb_u64 = checked_u64(nnzb, OP, "nnzb")?;
        let mut idx_i64 = i32::from(crow_is_i64);

        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut br_u32),
            arg_ptr(&mut bc_u32),
            arg_ptr(&mut nnzb_u64),
            arg_ptr(&mut idx_i64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_bsr_spmm_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_bsr_spmm_f32",
                CUDA_WAVE14_BSR_SPMM_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let crow = read_idx_as_i64(crow_buf.as_buf(), crow_off_sz, mb + 1, crow_is_i64)?;
            let cols = read_idx_as_i64(col_buf.as_buf(), col_off_sz, nnzb, col_is_i64)?;
            let vals = read_f32_slice(val_buf.as_buf(), val_off_sz, nnzb * br * bc)?;
            let bv = read_f32_slice(b_buf.as_buf(), b_off_sz, k * n)?;
            let mut ov = vec![0.0f32; out_numel];
            let blk_elems = br * bc;
            for row in 0..m {
                let br_idx = row / br;
                let r_in = row % br;
                let rs = crow[br_idx].max(0) as usize;
                let re = (crow[br_idx + 1].max(0) as usize).max(rs).min(nnzb);
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for (b_idx, &cb_raw) in cols.iter().enumerate().take(re).skip(rs) {
                        if cb_raw < 0 || (cb_raw as usize) >= kb {
                            continue;
                        }
                        let k_base = (cb_raw as usize) * bc;
                        let v_base = b_idx * blk_elems + r_in * bc;
                        for c_in in 0..bc {
                            acc += vals[v_base + c_in] * bv[(k_base + c_in) * n + col];
                        }
                    }
                    ov[row * n + col] = acc;
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok((out_shape, out_buf))
    }

    // 12. Sampled AddMM CSR / SDDMM (`run_sampled_addmm_csr_cuda`)

    /// Executes CSR SDDMM `out_vals = alpha * (mat1 @ mat2)[csr] + beta * vals` via
    /// `fire_cuda_sampled_addmm_csr_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sampled_addmm_csr_cuda(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        alpha: f32,
        beta: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_sampled_addmm_csr_cuda";
        let crow_is_i64 = require_index_dtype(&crow_indices, OP, "crow_indices")?;
        let col_is_i64 = require_index_dtype(&col_indices, OP, "col_indices")?;
        if crow_is_i64 != col_is_i64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: crow_indices ({}) and col_indices ({}) must share dtype",
                crow_indices.dtype, col_indices.dtype
            )));
        }
        require_f32(&values, OP, "values")?;
        require_f32(&mat1, OP, "mat1")?;
        require_f32(&mat2, OP, "mat2")?;
        if mat1.shape.rank() != 2 || mat2.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: mat1 and mat2 must be 2D, got {} and {}",
                mat1.shape, mat2.shape
            )));
        }
        let m = mat1.shape.dims()[0];
        let k = mat1.shape.dims()[1];
        let k2 = mat2.shape.dims()[0];
        let n = mat2.shape.dims()[1];
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: alpha ({alpha}) and beta ({beta}) must be finite"
            )));
        }
        if k != k2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: inner dim mismatch mat1={} vs mat2={}",
                mat1.shape, mat2.shape
            )));
        }
        if crow_indices.shape.dims() != [m + 1]
            || col_indices.shape.rank() != 1
            || values.shape != col_indices.shape
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid CSR shapes crow={}, col={}, values={}",
                crow_indices.shape, col_indices.shape, values.shape
            )));
        }
        let nnz = values.shape.dims()[0];
        if nnz > 0 && (m == 0 || n == 0) {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: non-empty CSR values (nnz={nnz}) require positive matrix dimensions, got m={m}, n={n}"
            )));
        }

        let (crow_buf, crow_off_sz) =
            self.ensure_contiguous_cuda_w14(crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) =
            self.ensure_contiguous_cuda_w14(col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_cuda_w14(values, OP, "values")?;
        let (m1_buf, m1_off_sz) = self.ensure_contiguous_cuda_w14(mat1, OP, "mat1")?;
        let (m2_buf, m2_off_sz) = self.ensure_contiguous_cuda_w14(mat2, OP, "mat2")?;

        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(nnz, 4, OP, "out_values")?)?;
        if nnz == 0 {
            return Ok(out_buf);
        }

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut m1_ptr = m1_buf.device_ptr();
        let mut m2_ptr = m2_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut m1_off = checked_u64(m1_off_sz, OP, "m1_off")?;
        let mut m2_off = checked_u64(m2_off_sz, OP, "m2_off")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let mut alpha_f = alpha;
        let mut beta_f = beta;
        let mut idx_i64 = i32::from(crow_is_i64);

        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut m1_ptr),
            arg_ptr(&mut m2_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut m1_off),
            arg_ptr(&mut m2_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut nnz_u64),
            arg_ptr(&mut alpha_f),
            arg_ptr(&mut beta_f),
            arg_ptr(&mut idx_i64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_sampled_addmm_csr_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_sampled_addmm_csr_f32",
                CUDA_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
                &[],
                grid_1d(nnz, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let crow = read_idx_as_i64(crow_buf.as_buf(), crow_off_sz, m + 1, crow_is_i64)?;
            let cols = read_idx_as_i64(col_buf.as_buf(), col_off_sz, nnz, col_is_i64)?;
            let vals = read_f32_slice(val_buf.as_buf(), val_off_sz, nnz)?;
            let m1v = read_f32_slice(m1_buf.as_buf(), m1_off_sz, m * k)?;
            let m2v = read_f32_slice(m2_buf.as_buf(), m2_off_sz, k * n)?;
            let mut ov = vec![0.0f32; nnz];
            for nz in 0..nnz {
                let mut lo = 0usize;
                let mut hi = m;
                while lo + 1 < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if crow[mid] <= nz as i64 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let row = lo;
                let col_raw = cols[nz];
                let mut dot = 0.0f32;
                if alpha != 0.0f32 && col_raw >= 0 && (col_raw as usize) < n {
                    let col = col_raw as usize;
                    for kk in 0..k {
                        dot += m1v[row * k + kk] * m2v[kk * n + col];
                    }
                }
                let a_term = if alpha == 0.0f32 { 0.0f32 } else { alpha * dot };
                let b_term = if beta == 0.0f32 {
                    0.0f32
                } else {
                    beta * vals[nz]
                };
                ov[nz] = a_term + b_term;
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok(out_buf)
    }

    // 13-16. Threshold & RReLU Forward/Backward (`fire_cuda_rrelu_threshold_f32`)

    /// Executes `threshold` forward (`x > threshold ? x : value`) via `fire_cuda_rrelu_threshold_f32`.
    pub fn run_threshold_fwd_cuda(
        &self,
        x: TensorView<'_>,
        threshold: f32,
        value: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_threshold_fwd_cuda";
        require_f32(&x, OP, "x")?;
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: threshold ({threshold}) and value ({value}) must be finite"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "out")?)?;
        if numel == 0 {
            return Ok(out_buf);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut null_ptr = 0u64;
        let mut out_ptr = out_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::ThresholdFwd.code();
        let mut p0 = threshold;
        let mut p1 = value;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let ov: Vec<f32> = xv
                .into_iter()
                .map(|v| if v > threshold { v } else { value })
                .collect();
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }
        Ok(out_buf)
    }

    /// Executes `threshold` backward (`x > threshold ? grad_out : 0.0`) via
    /// `fire_cuda_rrelu_threshold_f32`.
    pub fn run_threshold_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        threshold: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_threshold_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&x, OP, "x")?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and x ({}) shapes must match",
                grad_out.shape, x.shape
            )));
        }
        if !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: threshold ({threshold}) must be finite"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, OP, "grad_out")?;
        let mut gi_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "grad_in")?)?;
        if numel == 0 {
            return Ok(gi_buf);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut go_ptr = go_buf.device_ptr();
        let mut null_ptr = 0u64;
        let mut gi_ptr = gi_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::ThresholdBwd.code();
        let mut p0 = threshold;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut go_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, numel)?;
            let giv: Vec<f32> = xv
                .iter()
                .zip(gov.iter())
                .map(|(&v, &g)| if v > threshold { g } else { 0.0f32 })
                .collect();
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&giv))?;
        }
        Ok(gi_buf)
    }

    /// Executes `rrelu` forward via `fire_cuda_rrelu_threshold_f32`.
    ///
    /// Returns `(out_buf, noise_buf)` where `noise_buf` holds the exact per-element negative slope
    /// applied so [`Self::run_rrelu_bwd_cuda`] computes exact gradients.
    pub fn run_rrelu_fwd_cuda(
        &self,
        x: TensorView<'_>,
        lower: f32,
        upper: f32,
        training: bool,
        seed: u64,
        provided_noise: Option<TensorView<'_>>,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_rrelu_fwd_cuda";
        require_f32(&x, OP, "x")?;
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (prov_ref, prov_off_sz) = if let Some(nv) = provided_noise {
            require_f32(&nv, OP, "provided_noise")?;
            if nv.shape != x.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: provided_noise shape {} must match x {}",
                    nv.shape, x.shape
                )));
            }
            let (b, off) = self.ensure_contiguous_cuda_w14(nv, OP, "provided_noise")?;
            (Some(b), off)
        } else {
            (None, 0)
        };

        let bytes = checked_elem_bytes(numel, 4, OP, "out")?;
        let mut out_buf = self.pool.alloc_uninit(bytes)?;
        let mut noise_buf = self.pool.alloc_uninit(bytes)?;
        if numel == 0 {
            return Ok((out_buf, noise_buf));
        }

        let use_prov = training && lower < upper && prov_ref.is_some();
        let mut x_ptr = x_buf.device_ptr();
        let mut prov_ptr = if use_prov {
            prov_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr)
        } else {
            0u64
        };
        let mut noise_ptr = noise_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut prov_off = if use_prov {
            checked_u64(prov_off_sz, OP, "prov_off")?
        } else {
            0u64
        };
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::RreluFwd.code();
        let mut p0 = lower;
        let mut p1 = upper;
        let mut train_i32 = i32::from(training);
        let mut use_prov_i32 = i32::from(use_prov);
        let mut seed_u64 = seed;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut prov_ptr),
            arg_ptr(&mut noise_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut prov_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train_i32),
            arg_ptr(&mut use_prov_i32),
            arg_ptr(&mut seed_u64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        // `noise_buf` (`noise_ptr`) is always written directly on-stream (including when
        // `use_prov` reads `prov_ptr` at `prov_off`), so graph capture never needs host sync
        // and `noise_buf` is never left uninitialized.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let prov_v = if use_prov {
                match &prov_ref {
                    Some(pr) => Some(read_f32_slice(pr.as_buf(), prov_off_sz, numel)?),
                    None => None,
                }
            } else {
                None
            };
            let mut ov = vec![0.0f32; numel];
            let mut nv = vec![0.0f32; numel];
            let mid = 0.5f32 * (lower + upper);
            for i in 0..numel {
                let v = xv[i];
                if !training || lower == upper {
                    if v > 0.0f32 {
                        ov[i] = v;
                        nv[i] = 1.0f32;
                    } else {
                        ov[i] = v * mid;
                        nv[i] = mid;
                    }
                } else if let Some(ref p) = prov_v {
                    ov[i] = if v > 0.0f32 { v } else { v * p[i] };
                    nv[i] = p[i];
                } else if v > 0.0f32 {
                    ov[i] = v;
                    nv[i] = 1.0f32;
                } else {
                    let slope = splitmix_uniform_host(seed, i as u64, lower, upper);
                    ov[i] = v * slope;
                    nv[i] = slope;
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            noise_buf.write_from_host_bytes(&f32_to_le_bytes(&nv))?;
        }

        Ok((out_buf, noise_buf))
    }

    /// Executes `rrelu` backward via `fire_cuda_rrelu_threshold_f32` using saved `noise`
    /// (or midpoint slope `0.5 * (lower + upper)` when `noise` is `None`).
    pub fn run_rrelu_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        noise: Option<TensorView<'_>>,
        lower: f32,
        upper: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_rrelu_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&x, OP, "x")?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and x ({}) shapes must match",
                grad_out.shape, x.shape
            )));
        }
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, OP, "grad_out")?;
        let (noise_ref, noise_off_sz) = if let Some(nv) = noise {
            require_f32(&nv, OP, "noise")?;
            if nv.shape != x.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: noise shape {} must match x {}",
                    nv.shape, x.shape
                )));
            }
            let (b, off) = self.ensure_contiguous_cuda_w14(nv, OP, "noise")?;
            (Some(b), off)
        } else {
            (None, 0)
        };

        let mut gi_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "grad_in")?)?;
        if numel == 0 {
            return Ok(gi_buf);
        }

        let mid = 0.5f32 * (lower + upper);
        let mut x_ptr = x_buf.device_ptr();
        let mut go_ptr = go_buf.device_ptr();
        let mut noise_ptr = noise_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr);
        let mut gi_ptr = gi_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut n_off = checked_u64(noise_off_sz, OP, "noise_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = CudaRreluThresholdMode::RreluBwd.code();
        let mut p0 = mid;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut noise_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut go_off),
            arg_ptr(&mut n_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_rrelu_threshold_f32",
                CUDA_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, numel)?;
            let nv = match &noise_ref {
                Some(nr) => Some(read_f32_slice(nr.as_buf(), noise_off_sz, numel)?),
                None => None,
            };
            let mut giv = vec![0.0f32; numel];
            for i in 0..numel {
                if xv[i] > 0.0f32 {
                    giv[i] = gov[i];
                } else {
                    let slope = nv.as_ref().map_or(mid, |n| n[i]);
                    giv[i] = gov[i] * slope;
                }
            }
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&giv))?;
        }
        Ok(gi_buf)
    }
}
