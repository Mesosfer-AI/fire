//! ROCm runtime dispatch for Conv3d, ConvTranspose2d, grid_sample (fwd/bwd),
//! affine_grid, 1D FFT, and CSR SpMM.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult};

use super::spatial_sim as mock_sim;
use super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm, index_is_i64,
    is_mock_rocm, read_device_err_flag, require_rocm_view, validate_dim_and_layout, BLOCK_1D,
};
use crate::cpu::grid_pool_adv::{
    validate_affine_grid, validate_grid_sample, validate_grid_sample_backward,
};
use crate::cpu::spatial_ext::{
    validate_conv3d, validate_conv_transpose2d, validate_csr_spmm, Conv3dParams,
    ConvTranspose2dParams,
};
use crate::dispatch_adv_vision::{GridSampleMode, GridSamplePaddingMode};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels::rocm_float_dtype_code;
use crate::rocm::kernels_spatial_fft::{
    HIP_WAVE12_CONV3D_FWD_SRC, HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC, HIP_WAVE12_FFT_SPMM_SRC,
    HIP_WAVE12_GRID_SAMPLE_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::TensorView;

fn check_csr_spmm_err_flag(
    flag_buf: &RocmBuffer,
    op: &str,
    k: usize,
    nnz: usize,
) -> FireResult<()> {
    let code = read_device_err_flag(flag_buf)?;
    if (code & 1u32) != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid CSR crow_indices range (must satisfy monotonic 0 == crow[0] <= ... <= crow[m] == nnz={nnz}, device error flag {code})"
        )));
    }
    if (code & 2u32) != 0 {
        return Err(FireError::OutOfBounds(format!(
            "{op}: CSR col_indices out of bounds for k={k} (device error flag {code})"
        )));
    }
    Ok(())
}

fn decode_grid_sample_modes(
    mode: u32,
    padding_mode: u32,
    op: &str,
) -> FireResult<(GridSampleMode, GridSamplePaddingMode)> {
    let gs_mode = match mode {
        0 => GridSampleMode::Bilinear,
        1 => GridSampleMode::Nearest,
        2 => GridSampleMode::Bicubic,
        _ => {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid grid_sample mode {mode} (expected 0=bilinear, 1=nearest, 2=bicubic)"
            )));
        }
    };
    let gs_pad = match padding_mode {
        0 => GridSamplePaddingMode::Zeros,
        1 => GridSamplePaddingMode::Border,
        2 => GridSamplePaddingMode::Reflection,
        _ => {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid grid_sample padding_mode {padding_mode} (expected 0=zeros, 1=border, 2=reflection)"
            )));
        }
    };
    Ok((gs_mode, gs_pad))
}

impl RocmContext {
    /// 15. Launches grouped dilated 3D convolution `fire_hip_wave12_conv3d_fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_conv3d_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_conv3d_fwd";
        let params = Conv3dParams {
            stride,
            padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv3d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm(self, &weight, OP, "weight")?;
        let b_pair = match bias.as_ref() {
            Some(bv) => Some(ensure_contiguous_rocm(self, bv, OP, "bias")?),
            None => None,
        };
        let (mut b_ptr, mut b_off, mut has_bias): (HipDevicePtr, u64, i32) =
            if let Some((ref bb, bo)) = b_pair {
                (bb.device_ptr(), checked_u64(bo, OP, "b_offset")?, 1)
            } else {
                (ptr::null_mut(), 0, 0)
            };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, input.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let x_d = input.shape.dims();
        let w_d = weight.shape.dims();
        let o_d = out_shape.dims();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;
        let mut batch = checked_u32(x_d[0], OP, "batch")?;
        let mut c_in = checked_u32(x_d[1], OP, "c_in")?;
        let mut d_in = checked_u32(x_d[2], OP, "d_in")?;
        let mut h_in = checked_u32(x_d[3], OP, "h_in")?;
        let mut w_in = checked_u32(x_d[4], OP, "w_in")?;
        let mut c_out = checked_u32(o_d[1], OP, "c_out")?;
        let mut k_d = checked_u32(w_d[2], OP, "k_d")?;
        let mut k_h = checked_u32(w_d[3], OP, "k_h")?;
        let mut k_w = checked_u32(w_d[4], OP, "k_w")?;
        let mut d_out = checked_u32(o_d[2], OP, "d_out")?;
        let mut h_out = checked_u32(o_d[3], OP, "h_out")?;
        let mut w_out = checked_u32(o_d[4], OP, "w_out")?;
        let mut sd = checked_u32(stride[0], OP, "stride_d")?;
        let mut sh = checked_u32(stride[1], OP, "stride_h")?;
        let mut sw = checked_u32(stride[2], OP, "stride_w")?;
        let mut pd = checked_u32(padding[0], OP, "pad_d")?;
        let mut ph = checked_u32(padding[1], OP, "pad_h")?;
        let mut pw = checked_u32(padding[2], OP, "pad_w")?;
        let mut dd = checked_u32(dilation[0], OP, "dil_d")?;
        let mut dh = checked_u32(dilation[1], OP, "dil_h")?;
        let mut dw = checked_u32(dilation[2], OP, "dil_w")?;
        let mut gr = checked_u32(groups, OP, "groups")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 31] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut w_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut c_in as *mut u32).cast(),
            (&mut d_in as *mut u32).cast(),
            (&mut h_in as *mut u32).cast(),
            (&mut w_in as *mut u32).cast(),
            (&mut c_out as *mut u32).cast(),
            (&mut k_d as *mut u32).cast(),
            (&mut k_h as *mut u32).cast(),
            (&mut k_w as *mut u32).cast(),
            (&mut d_out as *mut u32).cast(),
            (&mut h_out as *mut u32).cast(),
            (&mut w_out as *mut u32).cast(),
            (&mut sd as *mut u32).cast(),
            (&mut sh as *mut u32).cast(),
            (&mut sw as *mut u32).cast(),
            (&mut pd as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut dd as *mut u32).cast(),
            (&mut dh as *mut u32).cast(),
            (&mut dw as *mut u32).cast(),
            (&mut gr as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_conv3d_fwd` in `HIP_WAVE12_CONV3D_FWD_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_conv3d_fwd",
                HIP_WAVE12_CONV3D_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let b_buf = b_pair.as_ref().map(|(bb, bo)| (bb.as_buf(), *bo));
            mock_sim::sim_conv3d_fwd(
                x_buf.as_buf(),
                w_buf.as_buf(),
                b_buf,
                &out,
                x_off_sz,
                w_off_sz,
                x_d,
                w_d,
                o_d,
                stride,
                padding,
                dilation,
                groups,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 16. Launches grouped dilated 2D transposed convolution `fire_hip_wave12_conv_transpose2d_fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_conv_transpose2d_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_conv_transpose2d_fwd";
        let params = ConvTranspose2dParams {
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv_transpose2d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm(self, &weight, OP, "weight")?;
        let b_pair = match bias.as_ref() {
            Some(bv) => Some(ensure_contiguous_rocm(self, bv, OP, "bias")?),
            None => None,
        };
        let (mut b_ptr, mut b_off, mut has_bias): (HipDevicePtr, u64, i32) =
            if let Some((ref bb, bo)) = b_pair {
                (bb.device_ptr(), checked_u64(bo, OP, "b_offset")?, 1)
            } else {
                (ptr::null_mut(), 0, 0)
            };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, input.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let x_d = input.shape.dims();
        let w_d = weight.shape.dims();
        let o_d = out_shape.dims();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;
        let mut batch = checked_u32(x_d[0], OP, "batch")?;
        let mut c_in = checked_u32(x_d[1], OP, "c_in")?;
        let mut h_in = checked_u32(x_d[2], OP, "h_in")?;
        let mut w_in = checked_u32(x_d[3], OP, "w_in")?;
        let mut c_out = checked_u32(o_d[1], OP, "c_out")?;
        let mut k_h = checked_u32(w_d[2], OP, "k_h")?;
        let mut k_w = checked_u32(w_d[3], OP, "k_w")?;
        let mut h_out = checked_u32(o_d[2], OP, "h_out")?;
        let mut w_out = checked_u32(o_d[3], OP, "w_out")?;
        let mut sh = checked_u32(stride[0], OP, "stride_h")?;
        let mut sw = checked_u32(stride[1], OP, "stride_w")?;
        let mut ph = checked_u32(padding[0], OP, "pad_h")?;
        let mut pw = checked_u32(padding[1], OP, "pad_w")?;
        let mut dh = checked_u32(dilation[0], OP, "dil_h")?;
        let mut dw = checked_u32(dilation[1], OP, "dil_w")?;
        let mut gr = checked_u32(groups, OP, "groups")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 25] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut w_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut c_in as *mut u32).cast(),
            (&mut h_in as *mut u32).cast(),
            (&mut w_in as *mut u32).cast(),
            (&mut c_out as *mut u32).cast(),
            (&mut k_h as *mut u32).cast(),
            (&mut k_w as *mut u32).cast(),
            (&mut h_out as *mut u32).cast(),
            (&mut w_out as *mut u32).cast(),
            (&mut sh as *mut u32).cast(),
            (&mut sw as *mut u32).cast(),
            (&mut ph as *mut u32).cast(),
            (&mut pw as *mut u32).cast(),
            (&mut dh as *mut u32).cast(),
            (&mut dw as *mut u32).cast(),
            (&mut gr as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_conv_transpose2d_fwd` in
        // `HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC`; buffers were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_conv_transpose2d_fwd",
                HIP_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let b_buf = b_pair.as_ref().map(|(bb, bo)| (bb.as_buf(), *bo));
            mock_sim::sim_conv_transpose2d_fwd(
                x_buf.as_buf(),
                w_buf.as_buf(),
                b_buf,
                &out,
                x_off_sz,
                w_off_sz,
                x_d,
                w_d,
                o_d,
                stride,
                padding,
                dilation,
                groups,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 17. Launches 4D/5D `fire_hip_wave12_grid_sample_fwd`.
    pub fn run_wave12_grid_sample_fwd(
        &self,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_grid_sample_fwd";
        let (gs_mode, gs_pad) = decode_grid_sample_modes(mode, padding_mode, OP)?;
        let out_shape = validate_grid_sample(&input, &grid, gs_mode, gs_pad, align_corners)?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (inp_buf, inp_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (grid_buf, grid_off_sz) = ensure_contiguous_rocm(self, &grid, OP, "grid")?;

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, input.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let o_d = out_shape.dims();
        let (d_in_v, h_in_v, w_in_v, d_out_v, h_out_v, w_out_v) = if is_5d_bool {
            (in_d[2], in_d[3], in_d[4], o_d[2], o_d[3], o_d[4])
        } else {
            (1, in_d[2], in_d[3], 1, o_d[2], o_d[3])
        };

        let mut inp_ptr = inp_buf.device_ptr();
        let mut grid_ptr = grid_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut inp_off = checked_u64(inp_off_sz, OP, "inp_offset")?;
        let mut grid_off = checked_u64(grid_off_sz, OP, "grid_offset")?;
        let mut batch = checked_u32(in_d[0], OP, "batch")?;
        let mut channels = checked_u32(in_d[1], OP, "channels")?;
        let mut d_in = checked_u32(d_in_v, OP, "d_in")?;
        let mut h_in = checked_u32(h_in_v, OP, "h_in")?;
        let mut w_in = checked_u32(w_in_v, OP, "w_in")?;
        let mut d_out = checked_u32(d_out_v, OP, "d_out")?;
        let mut h_out = checked_u32(h_out_v, OP, "h_out")?;
        let mut w_out = checked_u32(w_out_v, OP, "w_out")?;
        let mut is_5d = u32::from(is_5d_bool);
        let mut mode_u32 = mode;
        let mut pad_u32 = padding_mode;
        let mut ac_u32 = u32::from(align_corners);
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 18] = [
            (&mut inp_ptr as *mut HipDevicePtr).cast(),
            (&mut grid_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut inp_off as *mut u64).cast(),
            (&mut grid_off as *mut u64).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut channels as *mut u32).cast(),
            (&mut d_in as *mut u32).cast(),
            (&mut h_in as *mut u32).cast(),
            (&mut w_in as *mut u32).cast(),
            (&mut d_out as *mut u32).cast(),
            (&mut h_out as *mut u32).cast(),
            (&mut w_out as *mut u32).cast(),
            (&mut is_5d as *mut u32).cast(),
            (&mut mode_u32 as *mut u32).cast(),
            (&mut pad_u32 as *mut u32).cast(),
            (&mut ac_u32 as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_grid_sample_fwd` in `HIP_WAVE12_GRID_SAMPLE_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_grid_sample_fwd",
                HIP_WAVE12_GRID_SAMPLE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_grid_sample_fwd(
                inp_buf.as_buf(),
                grid_buf.as_buf(),
                &out,
                inp_off_sz,
                grid_off_sz,
                in_d[0],
                in_d[1],
                d_in_v,
                h_in_v,
                w_in_v,
                d_out_v,
                h_out_v,
                w_out_v,
                is_5d_bool,
                mode,
                padding_mode,
                align_corners,
                input.dtype,
            )?;
        }
        Ok(out)
    }

    /// 18. Launches 4D/5D `fire_hip_wave12_grid_sample_bwd`, returning `(grad_input, grad_grid)`.
    pub fn run_wave12_grid_sample_bwd(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_wave12_grid_sample_bwd";
        let (gs_mode, gs_pad) = decode_grid_sample_modes(mode, padding_mode, OP)?;
        let out_shape = validate_grid_sample_backward(
            &grad_out,
            &input,
            &grid,
            gs_mode,
            gs_pad,
            align_corners,
        )?;
        let mut dtype_code = rocm_float_dtype_code(input.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm(self, &grad_out, OP, "grad_out")?;
        let (inp_buf, inp_off_sz) = ensure_contiguous_rocm(self, &input, OP, "input")?;
        let (grid_buf, grid_off_sz) = ensure_contiguous_rocm(self, &grid, OP, "grid")?;

        let in_numel = input.shape.checked_numel()?;
        let grid_numel = grid.shape.checked_numel()?;
        let grad_in_f32 = self.alloc_zeroed(checked_bytes(in_numel, 4, OP)?)?;
        let grad_grid =
            self.alloc_zeroed(checked_bytes(grid_numel, grid.dtype.byte_size(), OP)?)?;

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let o_d = out_shape.dims();
        let (d_in_v, h_in_v, w_in_v, d_out_v, h_out_v, w_out_v) = if is_5d_bool {
            (in_d[2], in_d[3], in_d[4], o_d[2], o_d[3], o_d[4])
        } else {
            (1, in_d[2], in_d[3], 1, o_d[2], o_d[3])
        };

        let spatial_total = in_d[0]
            .checked_mul(d_out_v)
            .and_then(|v| v.checked_mul(h_out_v))
            .and_then(|v| v.checked_mul(w_out_v))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: spatial total overflow")))?;
        let has_work = spatial_total > 0 && grad_out.shape.checked_numel()? > 0 && in_numel > 0;

        if has_work {
            let mut go_ptr = go_buf.device_ptr();
            let mut inp_ptr = inp_buf.device_ptr();
            let mut grid_ptr = grid_buf.device_ptr();
            let mut gif_ptr = grad_in_f32.device_ptr();
            let mut gg_ptr = grad_grid.device_ptr();
            let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
            let mut inp_off = checked_u64(inp_off_sz, OP, "inp_offset")?;
            let mut grid_off = checked_u64(grid_off_sz, OP, "grid_offset")?;
            let mut batch = checked_u32(in_d[0], OP, "batch")?;
            let mut channels = checked_u32(in_d[1], OP, "channels")?;
            let mut d_in = checked_u32(d_in_v, OP, "d_in")?;
            let mut h_in = checked_u32(h_in_v, OP, "h_in")?;
            let mut w_in = checked_u32(w_in_v, OP, "w_in")?;
            let mut d_out = checked_u32(d_out_v, OP, "d_out")?;
            let mut h_out = checked_u32(h_out_v, OP, "h_out")?;
            let mut w_out = checked_u32(w_out_v, OP, "w_out")?;
            let mut is_5d = u32::from(is_5d_bool);
            let mut mode_u32 = mode;
            let mut pad_u32 = padding_mode;
            let mut ac_u32 = u32::from(align_corners);
            let grid_x = checked_grid_1d(spatial_total, OP)?;

            let mut args: [*mut c_void; 21] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut inp_ptr as *mut HipDevicePtr).cast(),
                (&mut grid_ptr as *mut HipDevicePtr).cast(),
                (&mut gif_ptr as *mut HipDevicePtr).cast(),
                (&mut gg_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut inp_off as *mut u64).cast(),
                (&mut grid_off as *mut u64).cast(),
                (&mut batch as *mut u32).cast(),
                (&mut channels as *mut u32).cast(),
                (&mut d_in as *mut u32).cast(),
                (&mut h_in as *mut u32).cast(),
                (&mut w_in as *mut u32).cast(),
                (&mut d_out as *mut u32).cast(),
                (&mut h_out as *mut u32).cast(),
                (&mut w_out as *mut u32).cast(),
                (&mut is_5d as *mut u32).cast(),
                (&mut mode_u32 as *mut u32).cast(),
                (&mut pad_u32 as *mut u32).cast(),
                (&mut ac_u32 as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];

            // SAFETY: `args` matches `fire_hip_wave12_grid_sample_bwd` in
            // `HIP_WAVE12_GRID_SAMPLE_SRC`; buffers were bounds-verified above.
            unsafe {
                self.launch_cached_kernel(
                    "fire_hip_wave12_grid_sample_bwd",
                    HIP_WAVE12_GRID_SAMPLE_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let grad_in = if input.dtype == DType::F32 {
            grad_in_f32
        } else {
            let casted =
                self.alloc_zeroed(checked_bytes(in_numel, input.dtype.byte_size(), OP)?)?;
            if in_numel > 0 {
                let mut src_ptr = grad_in_f32.device_ptr();
                let mut dst_ptr = casted.device_ptr();
                let mut n_u64 = checked_u64(in_numel, OP, "in_numel")?;
                let grid_x = checked_grid_1d(in_numel, OP)?;
                let mut cast_args: [*mut c_void; 4] = [
                    (&mut src_ptr as *mut HipDevicePtr).cast(),
                    (&mut dst_ptr as *mut HipDevicePtr).cast(),
                    (&mut n_u64 as *mut u64).cast(),
                    (&mut dtype_code as *mut i32).cast(),
                ];
                // SAFETY: `cast_args` matches `fire_hip_wave12_cast_f32_to_dtype` in
                // `HIP_WAVE12_GRID_SAMPLE_SRC`; both buffers belong to `self.pool`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_hip_wave12_cast_f32_to_dtype",
                        HIP_WAVE12_GRID_SAMPLE_SRC,
                        &[],
                        [grid_x, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut cast_args,
                    )?;
                }
            }
            casted
        };

        if is_mock_rocm(self) && has_work {
            mock_sim::sim_grid_sample_bwd(
                go_buf.as_buf(),
                inp_buf.as_buf(),
                grid_buf.as_buf(),
                &grad_in,
                &grad_grid,
                go_off_sz,
                inp_off_sz,
                grid_off_sz,
                in_d[0],
                in_d[1],
                d_in_v,
                h_in_v,
                w_in_v,
                d_out_v,
                h_out_v,
                w_out_v,
                is_5d_bool,
                mode,
                padding_mode,
                align_corners,
                input.dtype,
            )?;
        }
        Ok((grad_in, grad_grid))
    }

    /// 19. Launches 4D/5D `fire_hip_wave12_affine_grid`.
    pub fn run_wave12_affine_grid(
        &self,
        theta: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_affine_grid";
        let out_shape = validate_affine_grid(&theta, size)?;
        let mut dtype_code = rocm_float_dtype_code(theta.dtype)?;
        let (th_buf, th_off_sz) = ensure_contiguous_rocm(self, &theta, OP, "theta")?;

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, theta.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let is_5d_bool = size.len() == 5;
        let (n_v, d_v, h_v, w_v) = if is_5d_bool {
            (size[0], size[2], size[3], size[4])
        } else {
            (size[0], 1, size[2], size[3])
        };
        let total_pts = n_v
            .checked_mul(d_v)
            .and_then(|v| v.checked_mul(h_v))
            .and_then(|v| v.checked_mul(w_v))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: grid points overflow")))?;

        let mut th_ptr = th_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut th_off = checked_u64(th_off_sz, OP, "th_offset")?;
        let mut batch = checked_u32(n_v, OP, "batch")?;
        let mut depth = checked_u32(d_v, OP, "depth")?;
        let mut height = checked_u32(h_v, OP, "height")?;
        let mut width = checked_u32(w_v, OP, "width")?;
        let mut is_5d = u32::from(is_5d_bool);
        let mut ac_u32 = u32::from(align_corners);
        let grid_x = checked_grid_1d(total_pts, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut th_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut th_off as *mut u64).cast(),
            (&mut batch as *mut u32).cast(),
            (&mut depth as *mut u32).cast(),
            (&mut height as *mut u32).cast(),
            (&mut width as *mut u32).cast(),
            (&mut is_5d as *mut u32).cast(),
            (&mut ac_u32 as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_affine_grid` in `HIP_WAVE12_GRID_SAMPLE_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_affine_grid",
                HIP_WAVE12_GRID_SAMPLE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_affine_grid(
                th_buf.as_buf(),
                &out,
                th_off_sz,
                n_v,
                d_v,
                h_v,
                w_v,
                is_5d_bool,
                align_corners,
                theta.dtype,
            )?;
        }
        Ok(out)
    }

    /// 20. Launches arbitrary-length 1D `fire_hip_wave12_fft1d` along `dim` producing `Complex64`.
    pub fn run_wave12_fft1d(
        &self,
        x: TensorView<'_>,
        dim: usize,
        inverse: bool,
        norm_scale: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_fft1d";
        let (mut input_is_complex, mut dtype_code) = match x.dtype {
            DType::Complex64 => (1i32, 0i32),
            other => (0i32, rocm_float_dtype_code(other)?),
        };
        let (x_buf, x_off_sz) = ensure_contiguous_rocm(self, &x, OP, "x")?;
        let (outer, axis_len, inner) = validate_dim_and_layout(x.shape, dim, OP)?;
        let total = x.shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(total, 8, OP)?)?;
        if total == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut inv_i32 = i32::from(inverse);
        let mut scale_f32 = norm_scale as f32;
        let grid_x = checked_grid_1d(total, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut input_is_complex as *mut i32).cast(),
            (&mut inv_i32 as *mut i32).cast(),
            (&mut scale_f32 as *mut f32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_fft1d` in `HIP_WAVE12_FFT_SPMM_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_fft1d",
                HIP_WAVE12_FFT_SPMM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_fft1d(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                outer,
                axis_len,
                inner,
                input_is_complex != 0,
                inverse,
                norm_scale,
                x.dtype,
            )?;
        }
        Ok(out)
    }

    /// 21. Launches CSR sparse-dense matrix multiplication `fire_hip_wave12_csr_spmm`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_csr_spmm(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        rhs: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_wave12_csr_spmm";
        let _out_shape = validate_csr_spmm(&crow_indices, &col_indices, &values, &rhs, m, k, n)?;
        let mut dtype_code = rocm_float_dtype_code(values.dtype)?;
        let mut crow_i64 = index_is_i64(crow_indices.dtype, OP, "crow_indices")?;
        let mut col_i64 = index_is_i64(col_indices.dtype, OP, "col_indices")?;

        let (crow_buf, crow_off_sz) =
            ensure_contiguous_rocm(self, &crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) = ensure_contiguous_rocm(self, &col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = ensure_contiguous_rocm(self, &values, OP, "values")?;
        let rhs_buf = require_rocm_view(self, &rhs, OP, "rhs", false)?;

        let total = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflow")))?;
        let out = self.alloc_zeroed(checked_bytes(total, values.dtype.byte_size(), OP)?)?;
        if m == 0 {
            return Ok(out);
        }

        let nnz = values.shape.dims()[0];
        let rhs_s = rhs.strides.as_slice();
        let err_flag = self.alloc_zeroed(4)?;
        let launch_work = if n == 0 { m } else { total };

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut rhs_ptr = rhs_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_offset")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_offset")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_offset")?;
        let mut rhs_off = checked_u64(rhs.offset, OP, "rhs_offset")?;
        let mut rhs_sr = checked_u64(rhs_s[0], OP, "rhs_stride_r")?;
        let mut rhs_sc = checked_u64(rhs_s[1], OP, "rhs_stride_c")?;
        let mut m_u64 = checked_u64(m, OP, "m")?;
        let mut k_u64 = checked_u64(k, OP, "k")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let grid_x = checked_grid_1d(launch_work, OP)?;

        let mut args: [*mut c_void; 19] = [
            (&mut crow_ptr as *mut HipDevicePtr).cast(),
            (&mut col_ptr as *mut HipDevicePtr).cast(),
            (&mut val_ptr as *mut HipDevicePtr).cast(),
            (&mut rhs_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut crow_off as *mut u64).cast(),
            (&mut col_off as *mut u64).cast(),
            (&mut val_off as *mut u64).cast(),
            (&mut rhs_off as *mut u64).cast(),
            (&mut rhs_sr as *mut u64).cast(),
            (&mut rhs_sc as *mut u64).cast(),
            (&mut m_u64 as *mut u64).cast(),
            (&mut k_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut nnz_u64 as *mut u64).cast(),
            (&mut crow_i64 as *mut i32).cast(),
            (&mut col_i64 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_wave12_csr_spmm` in `HIP_WAVE12_FFT_SPMM_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_wave12_csr_spmm",
                HIP_WAVE12_FFT_SPMM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_sim::sim_csr_spmm(
                crow_buf.as_buf(),
                col_buf.as_buf(),
                val_buf.as_buf(),
                rhs_buf,
                &out,
                crow_off_sz,
                col_off_sz,
                val_off_sz,
                rhs.offset,
                rhs_s[0],
                rhs_s[1],
                m,
                k,
                n,
                nnz,
                crow_indices.dtype,
                col_indices.dtype,
                values.dtype,
            )?;
        } else {
            check_csr_spmm_err_flag(&err_flag, OP, k, nnz)?;
        }
        Ok(out)
    }
}
