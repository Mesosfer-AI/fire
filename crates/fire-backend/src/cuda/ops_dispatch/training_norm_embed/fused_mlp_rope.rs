//! Fused residual RMSNorm, weighted residual backward, MLP/ReLU^2 blocks, sigmoid-gated
//! add, and half-split RoPE CUDA kernel launchers.

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::training_pointwise::grid_rows_strided;
use super::super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u64, ensure_buf_capacity,
    grid_1d_strided, BLOCK_1D,
};
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::{
    cuda_nanochat_float_dtype_code, CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC,
    CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

pub(crate) type WeightedResidualBwdCudaOut = (
    Option<CudaBuffer>,
    Option<CudaBuffer>,
    Option<CudaBuffer>,
    Option<CudaBuffer>,
);

/// Fused backward for weighted residual `sx * x + sb * branch` across `F32`/`F16`/`BF16`.
///
/// Computes optional `dx`, `db`, and warp-reduced FP32 `dsx`/`dsb` scalar gradients in one launch.
pub(crate) const CUDA_WEIGHTED_RESIDUAL_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_weighted_residual_bwd(
    const unsigned char* grad, const unsigned char* x, const unsigned char* branch,
    const unsigned char* sx, const unsigned char* sb,
    unsigned char* dx, unsigned char* db, float* dsx, float* dsb,
    unsigned long long go, unsigned long long xo, unsigned long long bo,
    unsigned long long sx_off, unsigned long long sb_off, unsigned long long n,
    int grad_dt, int x_dt, int b_dt, int sx_dt, int sb_dt) {
    float sa = sx ? fire_load_elem(sx, sx_off, sx_dt) : 1.f;
    float s_b = sb ? fire_load_elem(sb, sb_off, sb_dt) : 1.f;
    float acc_sx = 0.f;
    float acc_sb = 0.f;
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float g = fire_load_elem(grad, go + i, grad_dt);
        if (dx) fire_store_elem(dx, i, x_dt, __fmul_rn(g, sa));
        if (db) fire_store_elem(db, i, b_dt, __fmul_rn(g, s_b));
        if (dsx) acc_sx += __fmul_rn(g, fire_load_elem(x, xo + i, x_dt));
        if (dsb) acc_sb += __fmul_rn(g, fire_load_elem(branch, bo + i, b_dt));
    }
    if (dsx || dsb) {
        for (int d = 16; d; d >>= 1) {
            if (dsx) acc_sx += __shfl_down_sync(0xffffffffu, acc_sx, d);
            if (dsb) acc_sb += __shfl_down_sync(0xffffffffu, acc_sb, d);
        }
        if ((threadIdx.x & 31) == 0) {
            if (dsx) atomicAdd(dsx, acc_sx);
            if (dsb) atomicAdd(dsb, acc_sb);
        }
    }
}
"#
);

/// Fused forward and backward for `v + (scale * sigmoid(gate)) * ve` across `F32`/`F16`/`BF16`.
///
/// Uses one warp per row with warp-shuffle reduction for `dgate` (zero atomics, zero scratch).
pub(crate) const CUDA_SIGMOID_GATED_ADD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_sigmoid_gated_add_fwd(
    const unsigned char* v, const unsigned char* ve, const unsigned char* gate,
    unsigned char* out,
    unsigned long long vo, unsigned long long veo, unsigned long long go,
    unsigned long long rows, unsigned long long dim,
    int dt, int g_dt, float scale) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (threadIdx.x >> 5u);
         row < rows; row += step) {
        float gl = (lane == 0u) ? fire_load_elem(gate, go + row, g_dt) : 0.f;
        gl = __shfl_sync(0xffffffffu, gl, 0);
        float sig = 1.f / (1.f + expf(-gl));
        float g = scale * sig;
        unsigned long long base = row * dim;
        for (unsigned long long d = lane; d < dim; d += 32ULL) {
            float val = fire_load_elem(v, vo + base + d, dt)
                      + g * fire_load_elem(ve, veo + base + d, dt);
            fire_store_elem(out, base + d, dt, val);
        }
    }
}

extern "C" __global__ void fire_sigmoid_gated_add_bwd(
    const unsigned char* grad_out, const unsigned char* ve, const unsigned char* gate,
    unsigned char* dve, unsigned char* dgate,
    unsigned long long goo, unsigned long long veo, unsigned long long go,
    unsigned long long rows, unsigned long long dim,
    int dt, int g_dt, float scale) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (threadIdx.x >> 5u);
         row < rows; row += step) {
        float gl = (lane == 0u) ? fire_load_elem(gate, go + row, g_dt) : 0.f;
        gl = __shfl_sync(0xffffffffu, gl, 0);
        float sig = 1.f / (1.f + expf(-gl));
        float g = scale * sig;
        float dg_factor = g * (1.f - sig);
        float acc = 0.f;
        unsigned long long base = row * dim;
        for (unsigned long long d = lane; d < dim; d += 32ULL) {
            float dy = fire_load_elem(grad_out, goo + base + d, dt);
            if (dve) fire_store_elem(dve, base + d, dt, dy * g);
            if (dgate) acc += dy * fire_load_elem(ve, veo + base + d, dt);
        }
        if (dgate) {
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            if (lane == 0u) fire_store_elem(dgate, row, g_dt, acc * dg_factor);
        }
    }
}
"#
);

fn validate_sigmoid_gated_add_shapes(
    main_shape: &Shape,
    gate_shape: &Shape,
    scale: f32,
    op: &str,
) -> FireResult<(usize, usize, usize)> {
    if !scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: scale must be finite, got {scale}"
        )));
    }
    let dims = main_shape.dims();
    if dims.len() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expects rank >= 2, got {main_shape}"
        )));
    }
    let dim = dims[dims.len() - 1];
    if dim == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: last dim must be >= 1, got {main_shape}"
        )));
    }
    if gate_shape.dims() != &dims[..dims.len() - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: gate shape {gate_shape} must match leading dims of {main_shape}"
        )));
    }
    let n = main_shape.checked_numel()?;
    let rows = gate_shape.checked_numel()?;
    Ok((rows, dim, n))
}

impl CudaContext {
    fn validate_scalar_cuda_view(
        &self,
        view: TensorView<'_>,
        op: &str,
        label: &str,
    ) -> FireResult<(u64, u64, i32)> {
        let dt = cuda_nanochat_float_dtype_code(view.dtype)?;
        if !view.shape.dims().is_empty() {
            return Err(FireError::ShapeMismatch("expected scalar scale".into()));
        }
        let buf = self.require_cuda_buf_nc(&view, op, label)?;
        let end = checked_range_bytes(view.offset, 1, view.dtype.byte_size(), op, label)?;
        ensure_buf_capacity(buf, end, op, label)?;
        Ok((buf.device_ptr(), checked_u64(view.offset, op, label)?, dt))
    }

    pub(crate) fn run_residual_rms768(
        &self,
        x: TensorView<'_>,
        branch: TensorView<'_>,
        mut eps: f32,
        norm_dtype: DType,
        scales: Option<[TensorView<'_>; 2]>,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "residual_rms768";
        let mut x_dtype = cuda_nanochat_float_dtype_code(x.dtype)?;
        let mut branch_dtype = cuda_nanochat_float_dtype_code(branch.dtype)?;
        let mut norm_dt_code = cuda_nanochat_float_dtype_code(norm_dtype)?;
        let Some(&dim) = x.shape.dims().last() else {
            return Err(FireError::ShapeMismatch(
                "residual_rms_norm expects at least 1D inputs".into(),
            ));
        };
        if x.shape != branch.shape || dim == 0 {
            return Err(FireError::ShapeMismatch(
                "residual_rms_norm expects matching non-empty last dimension".into(),
            ));
        }
        let (mut sx, mut sx_off, mut sx_dtype) = (0u64, 0u64, 0i32);
        let (mut sb, mut sb_off, mut sb_dtype) = (0u64, 0u64, 0i32);
        if let Some([sa_view, sb_view]) = scales {
            (sx, sx_off, sx_dtype) = self.validate_scalar_cuda_view(sa_view, OP, "scale_x")?;
            (sb, sb_off, sb_dtype) = self.validate_scalar_cuda_view(sb_view, OP, "scale_b")?;
        }
        let n = x.shape.checked_numel()?;
        let (a, ao) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let (b, bo) = self.ensure_contiguous_cuda_nc(branch, OP, "branch")?;
        let residual =
            self.pool
                .alloc_uninit(checked_elem_bytes(n, x.dtype.byte_size(), OP, "residual")?)?;
        let normalized = self.pool.alloc_uninit(checked_elem_bytes(
            n,
            norm_dtype.byte_size(),
            OP,
            "normalized",
        )?)?;
        if n == 0 {
            return Ok((residual, normalized));
        }
        let mut ap = a.as_buf().device_ptr();
        let mut bp = b.as_buf().device_ptr();
        let mut rp = residual.device_ptr();
        let mut yp = normalized.device_ptr();
        let mut xo = checked_u64(ao, OP, "x offset")?;
        let mut bo = checked_u64(bo, OP, "branch offset")?;
        let row_count = n / dim;
        let mut rows = checked_u64(row_count, OP, "rows")?;
        let grid = grid_rows_strided(row_count, OP)?;
        if dim == 768 {
            let mut args = [
                arg_ptr(&mut ap),
                arg_ptr(&mut bp),
                arg_ptr(&mut rp),
                arg_ptr(&mut yp),
                arg_ptr(&mut xo),
                arg_ptr(&mut bo),
                arg_ptr(&mut rows),
                arg_ptr(&mut x_dtype),
                arg_ptr(&mut branch_dtype),
                arg_ptr(&mut norm_dt_code),
                arg_ptr(&mut eps),
                arg_ptr(&mut sx),
                arg_ptr(&mut sx_off),
                arg_ptr(&mut sx_dtype),
                arg_ptr(&mut sb),
                arg_ptr(&mut sb_off),
                arg_ptr(&mut sb_dtype),
            ];
            // SAFETY: Input and scale ranges are validated above; each block writes complete rows.
            unsafe {
                self.launch_cached_kernel(
                    "fire_residual_rms768",
                    crate::cuda::kernels_nanochat::CUDA_RESIDUAL_RMS768_SRC,
                    &[],
                    grid,
                    [256, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let mut dim_u64 = checked_u64(dim, OP, "dim")?;
            let mut args = [
                arg_ptr(&mut ap),
                arg_ptr(&mut bp),
                arg_ptr(&mut rp),
                arg_ptr(&mut yp),
                arg_ptr(&mut xo),
                arg_ptr(&mut bo),
                arg_ptr(&mut rows),
                arg_ptr(&mut dim_u64),
                arg_ptr(&mut x_dtype),
                arg_ptr(&mut branch_dtype),
                arg_ptr(&mut norm_dt_code),
                arg_ptr(&mut eps),
                arg_ptr(&mut sx),
                arg_ptr(&mut sx_off),
                arg_ptr(&mut sx_dtype),
                arg_ptr(&mut sb),
                arg_ptr(&mut sb_off),
                arg_ptr(&mut sb_dtype),
            ];
            // SAFETY: Input and scale ranges are validated above; each block reduces and writes complete rows.
            unsafe {
                self.launch_cached_kernel(
                    "fire_residual_rms_norm",
                    crate::cuda::kernels_nanochat::CUDA_RESIDUAL_RMS768_SRC,
                    &[],
                    grid,
                    [256, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }
        Ok((residual, normalized))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_weighted_residual_bwd(
        &self,
        grad: TensorView<'_>,
        x: Option<TensorView<'_>>,
        branch: Option<TensorView<'_>>,
        sx: Option<TensorView<'_>>,
        sb: Option<TensorView<'_>>,
        need_dx: bool,
        need_db: bool,
        need_dsx: bool,
        need_dsb: bool,
        dx_dtype: DType,
        db_dtype: DType,
    ) -> FireResult<WeightedResidualBwdCudaOut> {
        const OP: &str = "weighted_residual_bwd";
        let mut grad_dt = cuda_nanochat_float_dtype_code(grad.dtype)?;
        let mut x_dt = cuda_nanochat_float_dtype_code(dx_dtype)?;
        let mut b_dt = cuda_nanochat_float_dtype_code(db_dtype)?;
        let _ = self.require_cuda_buf_nc(&grad, OP, "grad")?;
        if need_dsx && x.is_none() {
            return Err(FireError::InvalidArgument(
                "weighted_residual_bwd requires x when need_dsx is true".into(),
            ));
        }
        if need_dsb && branch.is_none() {
            return Err(FireError::InvalidArgument(
                "weighted_residual_bwd requires branch when need_dsb is true".into(),
            ));
        }
        if let Some(xv) = x {
            if xv.dtype != dx_dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: x dtype {} != dx_dtype {dx_dtype}",
                    xv.dtype
                )));
            }
            if xv.shape != grad.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: x shape {} != grad shape {}",
                    xv.shape, grad.shape
                )));
            }
            let _ = self.require_cuda_buf_nc(&xv, OP, "x")?;
        }
        if let Some(bv) = branch {
            if bv.dtype != db_dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: branch dtype {} != db_dtype {db_dtype}",
                    bv.dtype
                )));
            }
            if bv.shape != grad.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: branch shape {} != grad shape {}",
                    bv.shape, grad.shape
                )));
            }
            let _ = self.require_cuda_buf_nc(&bv, OP, "branch")?;
        }
        let (mut sx_ptr, mut sx_off, mut sx_dt) = match sx {
            Some(sv) => self.validate_scalar_cuda_view(sv, OP, "sx")?,
            None => (0u64, 0u64, 0i32),
        };
        let (mut sb_ptr, mut sb_off, mut sb_dt) = match sb {
            Some(sv) => self.validate_scalar_cuda_view(sv, OP, "sb")?,
            None => (0u64, 0u64, 0i32),
        };

        let n = grad.shape.checked_numel()?;
        if !(need_dx || need_db || need_dsx || need_dsb) {
            return Ok((None, None, None, None));
        }
        let dx = if need_dx {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(n, dx_dtype.byte_size(), OP, "dx")?)?,
            )
        } else {
            None
        };
        let db = if need_db {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(n, db_dtype.byte_size(), OP, "db")?)?,
            )
        } else {
            None
        };
        let dsx = if need_dsx {
            Some(self.pool.alloc_zeroed(4)?)
        } else {
            None
        };
        let dsb = if need_dsb {
            Some(self.pool.alloc_zeroed(4)?)
        } else {
            None
        };
        if n == 0 {
            return Ok((dx, db, dsx, dsb));
        }

        let (g_ref, g_off) = self.ensure_contiguous_cuda_nc(grad, OP, "grad")?;
        let x_ref = if need_dsx {
            x.map(|v| self.ensure_contiguous_cuda_nc(v, OP, "x"))
                .transpose()?
        } else {
            None
        };
        let b_ref = if need_dsb {
            branch
                .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "branch"))
                .transpose()?
        } else {
            None
        };

        let mut g_ptr = g_ref.device_ptr();
        let (mut x_ptr, x_off_sz) = x_ref
            .as_ref()
            .map_or((0u64, 0usize), |(b, off)| (b.device_ptr(), *off));
        let (mut b_ptr, b_off_sz) = b_ref
            .as_ref()
            .map_or((0u64, 0usize), |(b, off)| (b.device_ptr(), *off));
        let mut dx_ptr = dx.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut db_ptr = db.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dsx_ptr = dsx.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dsb_ptr = dsb.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut go = checked_u64(g_off, OP, "go")?;
        let mut xo = checked_u64(x_off_sz, OP, "xo")?;
        let mut bo = checked_u64(b_off_sz, OP, "bo")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut g_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut sx_ptr),
            arg_ptr(&mut sb_ptr),
            arg_ptr(&mut dx_ptr),
            arg_ptr(&mut db_ptr),
            arg_ptr(&mut dsx_ptr),
            arg_ptr(&mut dsb_ptr),
            arg_ptr(&mut go),
            arg_ptr(&mut xo),
            arg_ptr(&mut bo),
            arg_ptr(&mut sx_off),
            arg_ptr(&mut sb_off),
            arg_ptr(&mut count),
            arg_ptr(&mut grad_dt),
            arg_ptr(&mut x_dt),
            arg_ptr(&mut b_dt),
            arg_ptr(&mut sx_dt),
            arg_ptr(&mut sb_dt),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated capacities and offsets;
        // `dsx`/`dsb` are zeroed 4-byte F32 buffers; `args` matches `fire_weighted_residual_bwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_weighted_residual_bwd",
                CUDA_WEIGHTED_RESIDUAL_BWD_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok((dx, db, dsx, dsb))
    }

    pub(crate) fn run_mlp_residual4(
        &self,
        stream: TensorView<'_>,
        projection: Option<TensorView<'_>>,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "mlp_residual4";
        let mut stream_dtype = cuda_nanochat_float_dtype_code(stream.dtype)?;
        let mut out_dt_code = cuda_nanochat_float_dtype_code(out_dtype)?;
        let mut projection_dtype = match projection {
            Some(p) => cuda_nanochat_float_dtype_code(p.dtype)?,
            None => 0,
        };
        if projection.is_some_and(|p| p.shape != stream.shape) {
            return Err(FireError::ShapeMismatch(
                "MLP projection must match residual".into(),
            ));
        }
        let n = stream.shape.checked_numel()?;
        let (s, so) = self.ensure_contiguous_cuda_nc(stream, OP, "stream")?;
        let p = projection
            .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "projection"))
            .transpose()?;
        let out =
            self.pool
                .alloc_uninit(checked_elem_bytes(n, out_dtype.byte_size(), OP, "out")?)?;
        if n == 0 {
            return Ok(out);
        }
        let mut sp = s.as_buf().device_ptr();
        let (mut pp, po) = p
            .as_ref()
            .map_or((0, 0), |(b, off)| (b.as_buf().device_ptr(), *off));
        let mut dst = out.device_ptr();
        let mut so = checked_u64(so, OP, "stream offset")?;
        let mut po = checked_u64(po, OP, "projection offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut sp),
            arg_ptr(&mut pp),
            arg_ptr(&mut dst),
            arg_ptr(&mut so),
            arg_ptr(&mut po),
            arg_ptr(&mut count),
            arg_ptr(&mut stream_dtype),
            arg_ptr(&mut projection_dtype),
            arg_ptr(&mut out_dt_code),
        ];
        // SAFETY: Checked contiguous views and output capacity; null pp selects gradient output.
        unsafe {
            self.launch_cached_kernel(
                "fire_mlp_residual4",
                crate::cuda::kernels_nanochat::CUDA_MLP_RESIDUAL_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_scaled_relu2(
        &self,
        x: TensorView<'_>,
        grad: Option<TensorView<'_>>,
        mut scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "scaled_relu2";
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        if grad.is_some_and(|g| g.dtype != x.dtype) {
            return Err(FireError::DTypeMismatch(
                "scaled_relu2 gradient dtype must match input".into(),
            ));
        }
        if grad.is_some_and(|g| g.shape != x.shape) {
            return Err(FireError::ShapeMismatch(
                "scaled_relu2 gradient shape".into(),
            ));
        }
        let n = x.shape.checked_numel()?;
        let (input, offset) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let upstream = grad
            .map(|g| self.ensure_contiguous_cuda_nc(g, OP, "grad"))
            .transpose()?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let out = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, x.dtype.byte_size(), OP, "out")?)?;
        let mut xp = input.as_buf().device_ptr();
        let (mut gp, grad_offset) = upstream
            .as_ref()
            .map_or((0, 0), |(buf, off)| (buf.as_buf().device_ptr(), *off));
        let mut yp = out.device_ptr();
        let mut xo = checked_u64(offset, OP, "offset")?;
        let mut go = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut xp),
            arg_ptr(&mut gp),
            arg_ptr(&mut yp),
            arg_ptr(&mut xo),
            arg_ptr(&mut go),
            arg_ptr(&mut count),
            arg_ptr(&mut dtype_code),
            arg_ptr(&mut scale),
        ];
        // SAFETY: Contiguous views have checked capacities and offsets; null gp selects forward.
        unsafe {
            self.launch_cached_kernel(
                "fire_scaled_relu2",
                crate::cuda::kernels_nanochat::CUDA_SCALED_RELU2_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_sigmoid_gated_add_fwd(
        &self,
        v: TensorView<'_>,
        ve: TensorView<'_>,
        gate: TensorView<'_>,
        mut scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "sigmoid_gated_add";
        let (rows, dim, n) = validate_sigmoid_gated_add_shapes(v.shape, gate.shape, scale, OP)?;
        if v.shape != ve.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: v shape {} != ve shape {}",
                v.shape, ve.shape
            )));
        }
        if v.dtype != ve.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: v dtype {} != ve dtype {}",
                v.dtype, ve.dtype
            )));
        }
        let mut dt = cuda_nanochat_float_dtype_code(v.dtype)?;
        let mut g_dt = cuda_nanochat_float_dtype_code(gate.dtype)?;
        let _ = self.require_cuda_buf_nc(&v, OP, "v")?;
        let _ = self.require_cuda_buf_nc(&ve, OP, "ve")?;
        let _ = self.require_cuda_buf_nc(&gate, OP, "gate")?;
        let out = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, v.dtype.byte_size(), OP, "out")?)?;
        if n == 0 {
            return Ok(out);
        }
        let (v_ref, vo_sz) = self.ensure_contiguous_cuda_nc(v, OP, "v")?;
        let (ve_ref, veo_sz) = self.ensure_contiguous_cuda_nc(ve, OP, "ve")?;
        let (g_ref, go_sz) = self.ensure_contiguous_cuda_nc(gate, OP, "gate")?;
        let mut v_ptr = v_ref.device_ptr();
        let mut ve_ptr = ve_ref.device_ptr();
        let mut g_ptr = g_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut vo = checked_u64(vo_sz, OP, "vo")?;
        let mut veo = checked_u64(veo_sz, OP, "veo")?;
        let mut go = checked_u64(go_sz, OP, "go")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut args = [
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut ve_ptr),
            arg_ptr(&mut g_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut vo),
            arg_ptr(&mut veo),
            arg_ptr(&mut go),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut dt),
            arg_ptr(&mut g_dt),
            arg_ptr(&mut scale),
        ];
        // SAFETY: All input and output buffers belong to `self.pool` with validated contiguous
        // ranges; `args` matches `fire_sigmoid_gated_add_fwd` (12 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_sigmoid_gated_add_fwd",
                CUDA_SIGMOID_GATED_ADD_SRC,
                &[],
                grid_rows_strided(rows.div_ceil(8), OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_sigmoid_gated_add_bwd(
        &self,
        grad_out: TensorView<'_>,
        ve: Option<TensorView<'_>>,
        gate: TensorView<'_>,
        need_dve: bool,
        need_dgate: bool,
        mut scale: f32,
    ) -> FireResult<(Option<CudaBuffer>, Option<CudaBuffer>)> {
        const OP: &str = "sigmoid_gated_add_bwd";
        let (rows, dim, n) =
            validate_sigmoid_gated_add_shapes(grad_out.shape, gate.shape, scale, OP)?;
        let mut dt = cuda_nanochat_float_dtype_code(grad_out.dtype)?;
        let mut g_dt = cuda_nanochat_float_dtype_code(gate.dtype)?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&gate, OP, "gate")?;
        if need_dgate && ve.is_none() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires ve when need_dgate is true"
            )));
        }
        if let Some(vev) = ve {
            if vev.shape != grad_out.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: ve shape {} != grad_out shape {}",
                    vev.shape, grad_out.shape
                )));
            }
            if vev.dtype != grad_out.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: ve dtype {} != grad_out dtype {}",
                    vev.dtype, grad_out.dtype
                )));
            }
            let _ = self.require_cuda_buf_nc(&vev, OP, "ve")?;
        }
        if !need_dve && !need_dgate {
            return Ok((None, None));
        }
        let dve = need_dve
            .then(|| {
                self.pool.alloc_uninit(checked_elem_bytes(
                    n,
                    grad_out.dtype.byte_size(),
                    OP,
                    "dve",
                )?)
            })
            .transpose()?;
        let dgate = need_dgate
            .then(|| {
                self.pool.alloc_uninit(checked_elem_bytes(
                    rows,
                    gate.dtype.byte_size(),
                    OP,
                    "dgate",
                )?)
            })
            .transpose()?;
        if n == 0 {
            return Ok((dve, dgate));
        }
        let (go_ref, goo_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let ve_ref = if need_dgate {
            ve.map(|v| self.ensure_contiguous_cuda_nc(v, OP, "ve"))
                .transpose()?
        } else {
            None
        };
        let (g_ref, go_sz) = self.ensure_contiguous_cuda_nc(gate, OP, "gate")?;
        let mut go_ptr = go_ref.device_ptr();
        let (mut ve_ptr, veo_sz) = ve_ref
            .as_ref()
            .map_or((0u64, 0usize), |(b, off)| (b.device_ptr(), *off));
        let mut g_ptr = g_ref.device_ptr();
        let mut dve_ptr = dve.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dg_ptr = dgate.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut goo = checked_u64(goo_sz, OP, "goo")?;
        let mut veo = checked_u64(veo_sz, OP, "veo")?;
        let mut go = checked_u64(go_sz, OP, "go")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut ve_ptr),
            arg_ptr(&mut g_ptr),
            arg_ptr(&mut dve_ptr),
            arg_ptr(&mut dg_ptr),
            arg_ptr(&mut goo),
            arg_ptr(&mut veo),
            arg_ptr(&mut go),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut dt),
            arg_ptr(&mut g_dt),
            arg_ptr(&mut scale),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated contiguous ranges;
        // `ve` is non-null whenever `dgate` is non-null; `args` matches `fire_sigmoid_gated_add_bwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_sigmoid_gated_add_bwd",
                CUDA_SIGMOID_GATED_ADD_SRC,
                &[],
                grid_rows_strided(rows.div_ceil(8), OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok((dve, dgate))
    }

    fn run_apply_rope_impl(
        &self,
        input: TensorView<'_>,
        theta: f32,
        offset: usize,
        backward: bool,
    ) -> FireResult<CudaBuffer> {
        let op = if backward {
            "CudaContext::run_apply_rope_backward"
        } else {
            "CudaContext::run_apply_rope"
        };
        let mut dtype_code = cuda_nanochat_float_dtype_code(input.dtype)?;
        if input.shape.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects 4D input [B, H, T, D], got {}",
                input.shape
            )));
        }
        let dims = input.shape.dims();
        let (batch, heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: requires positive even head_dim D, got shape {}",
                input.shape
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires finite theta > 0, got {theta}"
            )));
        }
        let _ = offset.checked_add(seq_len).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: position overflow: offset={offset}, seq_len={seq_len}"
            ))
        })?;

        let _ = self.require_cuda_buf_nc(&input, op, "input")?;
        let numel = input.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, input.dtype.byte_size(), op, "out")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let (in_ref, in_off_sz) = self.ensure_contiguous_cuda_nc(input, op, "input")?;
        let bh_total = batch
            .checked_mul(heads)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: B * H overflow")))?;
        let total_pairs = numel / 2;
        let grid = grid_1d_strided(total_pairs, op)?;

        let mut in_ptr = in_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut in_off = checked_u64(in_off_sz, op, "in_off")?;
        let mut bh_u64 = checked_u64(bh_total, op, "bh_total")?;
        let mut seq_u64 = checked_u64(seq_len, op, "seq_len")?;
        let mut dim_u64 = checked_u64(head_dim, op, "head_dim")?;
        let mut pos_off = checked_u64(offset, op, "pos_offset")?;
        let mut theta_f32 = theta;

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut bh_u64),
            arg_ptr(&mut seq_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut pos_off),
            arg_ptr(&mut theta_f32),
            arg_ptr(&mut dtype_code),
        ];
        let (kname, ksrc) = if backward {
            ("fire_cuda_apply_rope_bwd", CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC)
        } else {
            ("fire_cuda_apply_rope_fwd", CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC)
        };
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_apply_rope_fwd` / `fire_cuda_apply_rope_bwd`.
        unsafe {
            self.launch_cached_kernel(kname, ksrc, &[], grid, [BLOCK_1D, 1, 1], 0, &mut args)?;
        }
        Ok(out)
    }

    /// Runs half-split Rotary Positional Embedding (RoPE) forward natively on CUDA for 4D
    /// `[B, H, T, D]` tensors (`F32`/`F16`/`BF16`).
    pub fn run_apply_rope(
        &self,
        x: TensorView<'_>,
        theta: f32,
        offset: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_apply_rope_impl(x, theta, offset, false)
    }

    /// Runs half-split Rotary Positional Embedding (RoPE) backward natively on CUDA for 4D
    /// `[B, H, T, D]` tensors (`F32`/`F16`/`BF16`).
    pub fn run_apply_rope_backward(
        &self,
        grad_out: TensorView<'_>,
        theta: f32,
        offset: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_apply_rope_impl(grad_out, theta, offset, true)
    }
}
