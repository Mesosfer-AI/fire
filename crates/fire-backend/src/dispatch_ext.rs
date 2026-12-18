//! Extended Waves 2-6 backend parameter structs and dispatchers (`clamp`, multi-reduce,
//! N-D linalg, conv/pool/pad, fused backwards, extended cross-entropy, tiled GQA/window SDPA, CUDA probe).

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::dispatch_cuda_rocm::{
    ensure_discrete_gpu_ready, is_discrete_gpu_native_float, run_cuda_addmm, run_cuda_cat,
    run_cuda_lp_norm, run_cuda_matmul_nd, run_cuda_or_rocm_matmul, run_cuda_or_rocm_rms_norm_opt,
    run_cuda_outer, run_cuda_reduce_dims, run_discrete_gpu_host_fallback,
    run_discrete_gpu_host_fallback_pair, run_discrete_gpu_host_fallback_scalar,
    run_discrete_gpu_host_fallback_shaped, run_discrete_gpu_host_fallback_shaped_pair,
    run_discrete_gpu_host_fallback_triple, run_discrete_gpu_host_fallback_with,
    upload_to_discrete_gpu,
};
use crate::dispatch_wave14::FlexScoreModKind;
use crate::{
    cpu, cuda, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_cuda_op, record_fallback_op, record_igpu_op, record_meta_op, require_igpu, ReduceOp,
    StorageBuffer, TensorView, UnaryOp,
};

/// 1D convolution hyperparameters matching `torch.nn.functional.conv1d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv1dParams {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv1dParams {
    fn default() -> Self {
        Self {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        }
    }
}

/// 2D convolution hyperparameters matching `torch.nn.functional.conv2d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Conv2dParams {
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for Conv2dParams {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            padding: [0, 0],
            dilation: [1, 1],
            groups: 1,
        }
    }
}

/// 2D pooling hyperparameters matching `torch.nn.functional.{max_pool2d, avg_pool2d}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pool2dParams {
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub count_include_pad: bool,
}

/// Loss reduction mode matching PyTorch `reduction` (`none` / `mean` / `sum`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReductionMode {
    None,
    Mean,
    Sum,
}

/// Extended cross-entropy options matching `torch.nn.functional.cross_entropy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossEntropyOpts {
    pub ignore_index: i64,
    pub reduction: ReductionMode,
    pub label_smoothing: f32,
}

impl Default for CrossEntropyOpts {
    fn default() -> Self {
        Self {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
        }
    }
}

/// Extended SDPA options matching `torch.nn.functional.scaled_dot_product_attention` + sliding window.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SdpaOpts {
    pub is_causal: bool,
    pub enable_gqa: bool,
    pub window_size: Option<usize>,
    pub scale: Option<f32>,
}

/// Returns the number of discovered CUDA GPUs via dynamic runtime driver probing (`0` if unavailable).
pub fn cuda_device_count() -> usize {
    cuda::cuda_device_count()
}

/// Returns `true` if a live CUDA driver + at least one CUDA device is available.
pub fn cuda_is_available() -> bool {
    cuda::cuda_is_available()
}

#[inline]
pub(crate) fn is_igpu_native_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

#[inline]
fn sdpa_opts_to_flex_args(opts: SdpaOpts, head_dim: usize) -> FireResult<Option<(u8, f32, i32)>> {
    let score_mod = match (opts.is_causal, opts.window_size) {
        (false, None) => FlexScoreModKind::Noop,
        (true, None) => FlexScoreModKind::Causal,
        (true, Some(_)) => FlexScoreModKind::SlidingWindow,
        (false, Some(_)) => return Ok(None),
    };
    let window = opts
        .window_size
        .map(|w| {
            i32::try_from(w).map_err(|_| {
                FireError::InvalidArgument(format!("sdpa_ext window_size ({w}) overflows i32"))
            })
        })
        .transpose()?
        .unwrap_or(0);
    let scale = opts.scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());
    Ok(Some((score_mod.as_code(), scale, window)))
}

/// Dispatches elementwise `clamp(x, min, max)`.
pub fn run_clamp(
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "clamp")?;
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp requires at least one of min or max".into(),
        ));
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_clamp(crate::cpu_pool(), x, min, max)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) =
                    ctx.run_clamp(x, min.map(|v| v as f32), max.map(|v| v as f32))?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::elementwise::run_clamp(crate::cpu_pool(), rebind_view(x, &hx), min, max)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_clamp(x, min, max)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::elementwise::run_clamp(crate::cpu_pool(), rebind_view(x, &hx), min, max)
        }),
    }
}

/// Dispatches multi-axis or global reduction (`dims: &[]` reduces all axes).
pub fn run_reduce_dims(
    op: ReduceOp,
    x: TensorView<'_>,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let i16_ok = x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max);
    if !i16_ok {
        cpu::ensure_float_dtype(x.dtype, "reduce_dims")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::reduce::run_reduce_dims(crate::cpu_pool(), op, x, dims, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_reduce_dims(op, x, dims, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu::reduce::run_reduce_dims(
                crate::cpu_pool(),
                op,
                rebind_view(x, &hx),
                dims,
                keepdim,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
            if cpu::reduce::reduce_dims_count(x.shape, dims) == 0 && matches!(op, ReduceOp::Max) {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) || x.dtype == DType::I16 => {
            run_cuda_reduce_dims(ord, op, x, dims, keepdim)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_reduce_dims(
                    crate::cpu_pool(),
                    op,
                    rebind_view(x, &hx),
                    dims,
                    keepdim,
                )
            })
        }
    }
}

/// Dispatches multi-axis / global variance with configurable Bessel `correction` (PyTorch `torch.var`).
pub fn run_var_ext(
    x: TensorView<'_>,
    dims: &[usize],
    correction: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "var_ext")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::reduce::run_var_ext(crate::cpu_pool(), x, dims, correction, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_var_ext(x, dims, correction, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu::reduce::run_var_ext(
                crate::cpu_pool(),
                rebind_view(x, &hx),
                dims,
                correction,
                keepdim,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_var_ext(
                    crate::cpu_pool(),
                    rebind_view(x, &hx),
                    dims,
                    correction,
                    keepdim,
                )
            })
        }
    }
}

/// Dispatches `min(dim)` returning `(shape, values, i32_indices)`.
pub fn run_min_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.dtype != DType::I16 {
        cpu::ensure_float_dtype(x.dtype, "min_dim")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu::reduce::run_min_dim(crate::cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, vals, idxs, cu, hit) = ctx.run_min_dim(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu::reduce::run_min_dim(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute min over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((
                shape.clone(),
                meta::empty_output(&shape, x.dtype),
                meta::empty_output(&shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_min_dim(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)
            })
        }
    }
}

/// Dispatches `max(dim)` returning `(shape, values, i32_indices)`.
pub fn run_max_dim(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.dtype != DType::I16 {
        cpu::ensure_float_dtype(x.dtype, "max_dim")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu::reduce::run_max_dim(crate::cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_dim(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu::reduce::run_max_dim(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((
                shape.clone(),
                meta::empty_output(&shape, x.dtype),
                meta::empty_output(&shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_max_dim(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)
            })
        }
    }
}

/// Dispatches `argmin(dim)` returning compact `I32` indices.
pub fn run_argmin(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.dtype != DType::I16 {
        cpu::ensure_float_dtype(x.dtype, "argmin")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_argmin(crate::cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_argmin(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::reduce::run_argmin(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute argmin over an empty dimension".into(),
                ));
            }
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, DType::I32)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_argmin(crate::cpu_pool(), rebind_view(x, &hx), dim, keepdim)
            })
        }
    }
}

/// Dispatches Lp / Inf vector norm along `dims` (`dims: &[]` reduces all axes).
pub fn run_lp_norm(
    x: TensorView<'_>,
    ord: f64,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "lp_norm")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_lp_norm(crate::cpu_pool(), x, ord, dims, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_lp_norm(x, ord as f32, dims, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) = cpu::reduce::run_lp_norm(
                crate::cpu_pool(),
                rebind_view(x, &hx),
                ord,
                dims,
                keepdim,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::reduce::reduce_dims_output_shape(x.shape, dims, keepdim)?;
            if cpu::reduce::reduce_dims_count(x.shape, dims) == 0
                && (ord < 0.0 || ord == f64::INFINITY)
            {
                return Err(FireError::InvalidArgument(format!(
                    "Cannot compute vector norm with ord={ord} over an empty dimension"
                )));
            }
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        Device::Cuda(dev_ord)
            if is_discrete_gpu_native_float(x.dtype)
                && (ord == 2.0
                    || ord == 1.0
                    || ord == f64::INFINITY
                    || ord == f64::NEG_INFINITY) =>
        {
            run_cuda_lp_norm(dev_ord, x, ord, dims, keepdim)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::reduce::run_lp_norm(crate::cpu_pool(), rebind_view(x, &hx), ord, dims, keepdim)
            })
        }
    }
}

/// Dispatches general N-D broadcasting PyTorch `matmul` (`1D`..`N-D`).
pub fn run_matmul_nd(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "matmul_nd")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "matmul_nd dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "matmul_nd")?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu::matmul::run_matmul_nd(crate::cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_matmul_nd(a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu::matmul::run_matmul_nd(
                crate::cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::matmul::matmul_nd_output_shape(a.shape, b.shape)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, a.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(a.dtype) => run_cuda_matmul_nd(ord, a, b),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if (a.shape.rank() == 2 && b.shape.rank() == 2)
                || (a.shape.rank() == 3
                    && b.shape.rank() == 3
                    && a.shape.dims()[0] == b.shape.dims()[0])
            {
                run_cuda_or_rocm_matmul(a, b)
            } else {
                run_discrete_gpu_host_fallback_shaped(dev, || {
                    let ha = host_copy_buffer(a)?;
                    let hb = host_copy_buffer(b)?;
                    cpu::matmul::run_matmul_nd(
                        crate::cpu_pool(),
                        rebind_view(a, &ha),
                        rebind_view(b, &hb),
                    )
                })
            }
        }
    }
}

/// Dispatches fused `addmm(bias, mat1, mat2, beta, alpha) = beta * bias + alpha * (mat1 @ mat2)`.
pub fn run_addmm(
    bias: TensorView<'_>,
    mat1: TensorView<'_>,
    mat2: TensorView<'_>,
    beta: f64,
    alpha: f64,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(bias.device(), mat1.device(), "addmm")?;
    ensure_same_device(mat1.device(), mat2.device(), "addmm")?;
    if bias.dtype != mat1.dtype || mat1.dtype != mat2.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "addmm dtype mismatch: {}, {}, {}",
            bias.dtype, mat1.dtype, mat2.dtype
        )));
    }
    cpu::ensure_float_dtype(mat1.dtype, "addmm")?;
    match mat1.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::matmul::run_addmm(crate::cpu_pool(), bias, mat1, mat2, beta, alpha)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(mat1.dtype) {
                let (shape, out, cu, hit) =
                    ctx.run_addmm(bias, mat1, mat2, beta as f32, alpha as f32)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h0 = host_copy_buffer(bias)?;
            let h1 = host_copy_buffer(mat1)?;
            let h2 = host_copy_buffer(mat2)?;
            let (shape, cpu_out) = cpu::matmul::run_addmm(
                crate::cpu_pool(),
                rebind_view(bias, &h0),
                rebind_view(mat1, &h1),
                rebind_view(mat2, &h2),
                beta,
                alpha,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::matmul::validate_addmm(bias.shape, mat1.shape, mat2.shape)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, mat1.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(mat1.dtype) => {
            run_cuda_addmm(ord, bias, mat1, mat2, beta, alpha)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let h0 = host_copy_buffer(bias)?;
                let h1 = host_copy_buffer(mat1)?;
                let h2 = host_copy_buffer(mat2)?;
                cpu::matmul::run_addmm(
                    crate::cpu_pool(),
                    rebind_view(bias, &h0),
                    rebind_view(mat1, &h1),
                    rebind_view(mat2, &h2),
                    beta,
                    alpha,
                )
            })
        }
    }
}

/// Dispatches 1D outer product `outer(a [M], b [N]) -> [M, N]`.
pub fn run_outer(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "outer")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "outer dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "outer")?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu::matmul::run_outer(crate::cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_outer(a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) = cpu::matmul::run_outer(
                crate::cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            if a.shape.rank() != 1 || b.shape.rank() != 1 {
                return Err(FireError::ShapeMismatch(
                    "outer requires two 1D tensors".into(),
                ));
            }
            let shape = Shape::new(&[a.shape.dims()[0], b.shape.dims()[0]]);
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, a.dtype)))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(a.dtype) => run_cuda_outer(ord, a, b),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                cpu::matmul::run_outer(crate::cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))
            })
        }
    }
}

/// Dispatches 1D convolution forward.
pub fn run_conv1d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv1dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv1d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv1d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_conv1d(crate::cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv1d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = match (bias, hb.as_ref()) {
                (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::conv_pool::run_conv1d(
                crate::cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_conv1d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = match (bias, hb.as_ref()) {
                    (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                    _ => None,
                };
                cpu::conv_pool::run_conv1d(
                    crate::cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 1D convolution backward returning `(grad_x, grad_w, grad_bias)`.
pub fn run_conv1d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv1dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv1d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv1d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) = cpu::conv_pool::run_conv1d_backward(
                crate::cpu_pool(),
                grad_out,
                x,
                w,
                has_bias,
                params,
            )?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv1d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu::conv_pool::run_conv1d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            let gb_gpu = match gb {
                Some(b) => Some(StorageBuffer::from_bytes(Device::Igpu, b.as_slice())?),
                None => None,
            };
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb_gpu,
            ))
        }
        Device::Meta => {
            let _ = cpu::conv_pool::validate_conv1d_backward(&grad_out, &x, &w, params)?;
            record_meta_op();
            let gb = if has_bias {
                Some(meta::empty_output(
                    &Shape::new(&[w.shape.dims()[0]]),
                    x.dtype,
                ))
            } else {
                None
            };
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                gb,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu::conv_pool::run_conv1d_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            },
            |(gx, gw, gb), d| {
                Ok((
                    upload_to_discrete_gpu(d, gx.as_slice())?,
                    upload_to_discrete_gpu(d, gw.as_slice())?,
                    gb.as_ref()
                        .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                        .transpose()?,
                ))
            },
        ),
    }
}

/// Dispatches 2D convolution forward.
pub fn run_conv2d(
    x: TensorView<'_>,
    w: TensorView<'_>,
    bias: Option<TensorView<'_>>,
    params: Conv2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w.device(), "conv2d")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "conv2d")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_conv2d(crate::cpu_pool(), x, w, bias, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_conv2d(x, w, bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bv = match (bias, hb.as_ref()) {
                (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::conv_pool::run_conv2d(
                crate::cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                bv,
                params,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_conv2d(&x, &w, bias.as_ref(), params)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                let hb = bias.map(host_copy_buffer).transpose()?;
                let bv = match (bias, hb.as_ref()) {
                    (Some(b), Some(buf)) => Some(rebind_view(b, buf)),
                    _ => None,
                };
                cpu::conv_pool::run_conv2d(
                    crate::cpu_pool(),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    bv,
                    params,
                )
            })
        }
    }
}

/// Dispatches 2D convolution backward returning `(grad_x, grad_w, grad_bias)`.
pub fn run_conv2d_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    w: TensorView<'_>,
    has_bias: bool,
    params: Conv2dParams,
) -> FireResult<(StorageBuffer, StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "conv2d_backward")?;
    ensure_same_device(x.device(), w.device(), "conv2d_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) = cpu::conv_pool::run_conv2d_backward(
                crate::cpu_pool(),
                grad_out,
                x,
                w,
                has_bias,
                params,
            )?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                gb.map(StorageBuffer::Cpu),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_conv2d_backward(grad_out, x, w, has_bias, params)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    gb.map(StorageBuffer::Igpu),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w)?;
            let (gx, gw, gb) = cpu::conv_pool::run_conv2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                rebind_view(w, &hw),
                has_bias,
                params,
            )?;
            record_fallback_op();
            let gb_gpu = match gb {
                Some(b) => Some(StorageBuffer::from_bytes(Device::Igpu, b.as_slice())?),
                None => None,
            };
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                gb_gpu,
            ))
        }
        Device::Meta => {
            let _ = cpu::conv_pool::validate_conv2d_backward(&grad_out, &x, &w, params)?;
            record_meta_op();
            let gb = if has_bias {
                Some(meta::empty_output(
                    &Shape::new(&[w.shape.dims()[0]]),
                    x.dtype,
                ))
            } else {
                None
            };
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(w.shape, w.dtype),
                gb,
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hgo = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(w)?;
                cpu::conv_pool::run_conv2d_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(x, &hx),
                    rebind_view(w, &hw),
                    has_bias,
                    params,
                )
            },
            |(gx, gw, gb), d| {
                Ok((
                    upload_to_discrete_gpu(d, gx.as_slice())?,
                    upload_to_discrete_gpu(d, gw.as_slice())?,
                    gb.as_ref()
                        .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                        .transpose()?,
                ))
            },
        ),
    }
}

/// Dispatches 2D max pooling returning `(shape, values, i32_argmax_indices)`.
pub fn run_max_pool2d(
    x: TensorView<'_>,
    params: Pool2dParams,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "max_pool2d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, vals, idxs) = cpu::conv_pool::run_max_pool2d(crate::cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(vals), StorageBuffer::Cpu(idxs)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, vals, idxs, cu, hit) = ctx.run_max_pool2d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, vals, idxs) =
                cpu::conv_pool::run_max_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, vals.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, idxs.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_pool2d(&x, params)?;
            record_meta_op();
            Ok((
                shape.clone(),
                meta::empty_output(&shape, x.dtype),
                meta::empty_output(&shape, DType::I32),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped_pair(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::conv_pool::run_max_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 2D max pooling backward.
pub fn run_max_pool2d_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    in_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), "max_pool2d_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::conv_pool::run_max_pool2d_backward(
                crate::cpu_pool(),
                grad_out,
                indices,
                in_shape,
                grad_out.dtype,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_max_pool2d_backward(grad_out, indices, in_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu::conv_pool::run_max_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                in_shape,
                grad_out.dtype,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            cpu::conv_pool::validate_max_pool2d_backward(
                &grad_out,
                &indices,
                in_shape,
                grad_out.dtype,
            )?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu::conv_pool::run_max_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                in_shape,
                grad_out.dtype,
            )
        }),
    }
}

/// Dispatches 2D average pooling forward.
pub fn run_avg_pool2d(
    x: TensorView<'_>,
    params: Pool2dParams,
) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "avg_pool2d")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_avg_pool2d(crate::cpu_pool(), x, params)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_avg_pool2d(x, params)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::conv_pool::run_avg_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_pool2d(&x, params)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::conv_pool::run_avg_pool2d(crate::cpu_pool(), rebind_view(x, &hx), params)
            })
        }
    }
}

/// Dispatches 2D average pooling backward.
pub fn run_avg_pool2d_backward(
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    params: Pool2dParams,
) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(grad_out.dtype, "avg_pool2d_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::conv_pool::run_avg_pool2d_backward(
                crate::cpu_pool(),
                grad_out,
                in_shape,
                params,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) = ctx.run_avg_pool2d_backward(grad_out, in_shape, params)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let cpu_out = cpu::conv_pool::run_avg_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                params,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::conv_pool::validate_avg_pool2d_backward(&grad_out, in_shape, params)?;
            record_meta_op();
            Ok(meta::empty_output(in_shape, grad_out.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            cpu::conv_pool::run_avg_pool2d_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                in_shape,
                params,
            )
        }),
    }
}

/// Dispatches constant N-D padding (PyTorch `F.pad` last-dim-first pairs).
pub fn run_pad(x: TensorView<'_>, pad: &[isize], value: f64) -> FireResult<(Shape, StorageBuffer)> {
    cpu::ensure_float_dtype(x.dtype, "pad")?;
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_pad(crate::cpu_pool(), x, pad, value)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_pad(x, pad, value as f32)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::conv_pool::run_pad(crate::cpu_pool(), rebind_view(x, &hx), pad, value)?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let shape = cpu::conv_pool::validate_pad(&x, pad)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, x.dtype)))
        }
        Device::Cuda(ord) if x.shape.rank() <= 8 => {
            crate::dispatch_cuda_rocm::run_cuda_pad(ord, x, pad, value)
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hx = host_copy_buffer(x)?;
                cpu::conv_pool::run_pad(crate::cpu_pool(), rebind_view(x, &hx), pad, value)
            })
        }
    }
}

/// Dispatches `RMSNorm` with optional learnable `weight`.
pub fn run_rms_norm_opt(
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    if let Some(w) = weight {
        ensure_same_device(x.device(), w.device(), "rms_norm_opt")?;
        if x.dtype != w.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "RMSNorm dtype mismatch: {} vs {}",
                x.dtype, w.dtype
            )));
        }
    }
    cpu::ensure_float_dtype(x.dtype, "rms_norm_opt")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::fused::run_rms_norm_opt(crate::cpu_pool(), x, weight, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_rms_norm_opt(x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            let cpu_out =
                cpu::fused::run_rms_norm_opt(crate::cpu_pool(), rebind_view(x, &hx), wv, eps)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let Some(&d) = x.shape.dims().last() else {
                return Err(FireError::ShapeMismatch(
                    "RMSNorm requires input rank >= 1".into(),
                ));
            };
            if let Some(w) = weight {
                if w.shape.dims() != [d] {
                    return Err(FireError::ShapeMismatch(format!(
                        "RMSNorm weight shape {} must match last dim [{d}]",
                        w.shape
                    )));
                }
            }
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_rms_norm_opt(x, weight, eps),
    }
}

/// Dispatches fused `RMSNorm` backward returning `(grad_x, Option<grad_weight>)`.
pub fn run_rms_norm_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: Option<TensorView<'_>>,
    eps: f32,
) -> FireResult<(StorageBuffer, Option<StorageBuffer>)> {
    ensure_same_device(grad_out.device(), x.device(), "rms_norm_backward")?;
    if let Some(w) = weight {
        ensure_same_device(x.device(), w.device(), "rms_norm_backward")?;
    }
    cpu::ensure_float_dtype(x.dtype, "rms_norm_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw) =
                cpu::fused::run_rms_norm_backward(crate::cpu_pool(), grad_out, x, weight, eps)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(gx), gw.map(StorageBuffer::Cpu)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, cu, hit) = ctx.run_rms_norm_backward(grad_out, x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(gx), gw.map(StorageBuffer::Igpu)));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = weight.map(host_copy_buffer).transpose()?;
            let wv = match (weight, hw.as_ref()) {
                (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                _ => None,
            };
            let (gx, gw) = cpu::fused::run_rms_norm_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                wv,
                eps,
            )?;
            record_fallback_op();
            let gw_gpu = match gw {
                Some(b) => Some(StorageBuffer::from_bytes(Device::Igpu, b.as_slice())?),
                None => None,
            };
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                gw_gpu,
            ))
        }
        Device::Meta => {
            let _ = cpu::fused::validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;
            record_meta_op();
            let gw = weight.map(|w| meta::empty_output(w.shape, w.dtype));
            Ok((meta::empty_output(x.shape, x.dtype), gw))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (gx, gw) = ctx.run_rms_norm_backward(grad_out, x, weight, eps)?;
            record_cuda_op(ord);
            Ok((StorageBuffer::Cuda(gx), gw.map(StorageBuffer::Cuda)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback_with(
            dev,
            || {
                let hg = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = weight.map(host_copy_buffer).transpose()?;
                let wv = match (weight, hw.as_ref()) {
                    (Some(w), Some(buf)) => Some(rebind_view(w, buf)),
                    _ => None,
                };
                cpu::fused::run_rms_norm_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(x, &hx),
                    wv,
                    eps,
                )
            },
            |(gx, gw), d| {
                Ok((
                    upload_to_discrete_gpu(d, gx.as_slice())?,
                    gw.as_ref()
                        .map(|b| upload_to_discrete_gpu(d, b.as_slice()))
                        .transpose()?,
                ))
            },
        ),
    }
}

/// Dispatches fused `LayerNorm` backward returning `(grad_x, grad_weight, grad_bias)`.
pub fn run_layer_norm_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), x.device(), "layer_norm_backward")?;
    ensure_same_device(x.device(), weight.device(), "layer_norm_backward")?;
    cpu::ensure_float_dtype(x.dtype, "layer_norm_backward")?;
    match x.device() {
        Device::Cpu => {
            let (gx, gw, gb) =
                cpu::fused::run_layer_norm_backward(crate::cpu_pool(), grad_out, x, weight, eps)?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(gx),
                StorageBuffer::Cpu(gw),
                StorageBuffer::Cpu(gb),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (gx, gw, gb, cu, hit) =
                    ctx.run_layer_norm_backward(grad_out, x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(gx),
                    StorageBuffer::Igpu(gw),
                    StorageBuffer::Igpu(gb),
                ));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let (gx, gw, gb) = cpu::fused::run_layer_norm_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
                eps,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, gx.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gw.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, gb.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = cpu::fused::validate_layer_norm_backward(&grad_out, &x, &weight)?;
            record_meta_op();
            Ok((
                meta::empty_output(x.shape, x.dtype),
                meta::empty_output(weight.shape, weight.dtype),
                meta::empty_output(weight.shape, weight.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_triple(dev, || {
                let hg = host_copy_buffer(grad_out)?;
                let hx = host_copy_buffer(x)?;
                let hw = host_copy_buffer(weight)?;
                cpu::fused::run_layer_norm_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hg),
                    rebind_view(x, &hx),
                    rebind_view(weight, &hw),
                    eps,
                )
            })
        }
    }
}

/// Dispatches native device `embedding` backward returning `grad_weight [vocab_size, embed_dim]`.
pub fn run_embedding_backward(
    grad_out: TensorView<'_>,
    indices: TensorView<'_>,
    vocab_size: usize,
    embed_dim: usize,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), indices.device(), "embedding_backward")?;
    cpu::ensure_float_dtype(grad_out.dtype, "embedding_backward")?;
    match grad_out.device() {
        Device::Cpu => {
            let out = cpu::fused::run_embedding_backward(
                crate::cpu_pool(),
                grad_out,
                indices,
                vocab_size,
                embed_dim,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(grad_out.dtype) {
                let (out, cu, hit) =
                    ctx.run_embedding_backward(grad_out, indices, vocab_size, embed_dim)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            let cpu_out = cpu::fused::run_embedding_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                vocab_size,
                embed_dim,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::fused::validate_embedding_backward(
                &grad_out, &indices, vocab_size, embed_dim,
            )?;
            record_meta_op();
            Ok(meta::empty_output(
                &Shape::new(&[vocab_size, embed_dim]),
                grad_out.dtype,
            ))
        }
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(grad_out.dtype)
                && matches!(indices.dtype, DType::I32 | DType::I64) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_embedding_backward(grad_out, indices, vocab_size, embed_dim)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hi = host_copy_buffer(indices)?;
            cpu::fused::run_embedding_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(indices, &hi),
                vocab_size,
                embed_dim,
            )
        }),
    }
}

/// Dispatches extended cross-entropy (`ignore_index`, `reduction`, `label_smoothing`).
pub fn run_cross_entropy_ext(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(logits.device(), targets.device(), "cross_entropy_ext")?;
    match logits.device() {
        Device::Cpu => {
            let (shape, out) =
                cpu::fused::run_cross_entropy_ext(crate::cpu_pool(), logits, targets, opts)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (shape, out, cu, hit) = ctx.run_cross_entropy_ext(logits, targets, opts)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let (shape, cpu_out) = cpu::fused::run_cross_entropy_ext(
                crate::cpu_pool(),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                opts,
            )?;
            record_fallback_op();
            Ok((
                shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let (n, _) = cpu::fused::validate_cross_entropy_ext(&logits, &targets, opts)?;
            let shape = match opts.reduction {
                ReductionMode::None => Shape::new(&[n]),
                ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
            };
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, logits.dtype)))
        }
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(logits.dtype)
                && matches!(targets.dtype, DType::I32 | DType::I64) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let (shape, out) = ctx.run_cross_entropy_ext(logits, targets, opts)?;
            record_cuda_op(ord);
            Ok((shape, StorageBuffer::Cuda(out)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let hl = host_copy_buffer(logits)?;
                let ht = host_copy_buffer(targets)?;
                cpu::fused::run_cross_entropy_ext(
                    crate::cpu_pool(),
                    rebind_view(logits, &hl),
                    rebind_view(targets, &ht),
                    opts,
                )
            })
        }
    }
}

/// Dispatches extended cross-entropy backward wrt `logits`.
pub fn run_cross_entropy_ext_backward(
    grad_out: TensorView<'_>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<StorageBuffer> {
    run_cross_entropy_ext_backward_scaled(grad_out, logits, targets, opts, 1.0)
}

/// Dispatches extended cross-entropy backward wrt `logits`, multiplying each valid row's
/// gradient scale by `scale` in op-math (`f64` on CPU, `f32` on iGPU).
pub fn run_cross_entropy_ext_backward_scaled(
    grad_out: TensorView<'_>,
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
    scale: f64,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        logits.device(),
        "cross_entropy_ext_backward",
    )?;
    ensure_same_device(
        logits.device(),
        targets.device(),
        "cross_entropy_ext_backward",
    )?;
    match logits.device() {
        Device::Cpu => {
            let out = cpu::fused::run_cross_entropy_ext_backward_scaled(
                crate::cpu_pool(),
                grad_out,
                logits,
                targets,
                opts,
                scale,
            )?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (out, cu, hit) = ctx.run_cross_entropy_ext_backward_scaled(
                    grad_out,
                    logits,
                    targets,
                    opts,
                    scale as f32,
                )?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let cpu_out = cpu::fused::run_cross_entropy_ext_backward_scaled(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                opts,
                scale,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::fused::validate_cross_entropy_ext_backward(
                &grad_out, &logits, &targets, opts,
            )?;
            record_meta_op();
            Ok(meta::empty_output(logits.shape, logits.dtype))
        }
        Device::Cuda(ord)
            if is_discrete_gpu_native_float(logits.dtype)
                && matches!(targets.dtype, DType::I32 | DType::I64) =>
        {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_cross_entropy_ext_backward_scaled(
                grad_out,
                logits,
                targets,
                opts,
                scale as f32,
            )?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            cpu::fused::run_cross_entropy_ext_backward_scaled(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                opts,
                scale,
            )
        }),
    }
}

/// Dispatches tiled `O(T)` SDPA with GQA, sliding window, custom scale, returning `(out, lse [B, Hq, Tq] F32)`.
pub fn run_sdpa_ext(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(q.device(), k.device(), "sdpa_ext")?;
    ensure_same_device(q.device(), v.device(), "sdpa_ext")?;
    match q.device() {
        Device::Cpu => {
            let (out, lse) = cpu::fused::run_sdpa_ext(crate::cpu_pool(), q, k, v, opts)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), StorageBuffer::Cpu(lse)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(q.dtype) {
                let (out, lse, cu, hit) = ctx.run_sdpa_ext(q, k, v, opts)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(out), StorageBuffer::Igpu(lse)));
            }
            let hq = host_copy_buffer(q)?;
            let hk = host_copy_buffer(k)?;
            let hv = host_copy_buffer(v)?;
            let (out, lse) = cpu::fused::run_sdpa_ext(
                crate::cpu_pool(),
                rebind_view(q, &hq),
                rebind_view(k, &hk),
                rebind_view(v, &hv),
                opts,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, out.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, lse.as_slice())?,
            ))
        }
        Device::Meta => {
            let (b, hq, _, tq, _, _, dv) = cpu::fused::validate_sdpa_ext(&q, &k, &v, opts)?;
            let lse_dtype = if q.dtype == DType::F64 {
                DType::F64
            } else {
                DType::F32
            };
            record_meta_op();
            Ok((
                meta::empty_output(&Shape::new(&[b, hq, tq, dv]), q.dtype),
                meta::empty_output(&Shape::new(&[b, hq, tq]), lse_dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if is_discrete_gpu_native_float(q.dtype) {
                ensure_discrete_gpu_ready(dev)?;
                let (_b, _hq, _hk, _tq, _tk, d, _dv) =
                    cpu::fused::validate_sdpa_ext(&q, &k, &v, opts)?;
                if let Some((score_mod_code, scale, window)) = sdpa_opts_to_flex_args(opts, d)? {
                    return crate::dispatch_cuda_rocm_wave14::cuda_rocm_flex_attention_fwd(
                        q,
                        k,
                        v,
                        None,
                        None,
                        None,
                        None,
                        score_mod_code,
                        scale,
                        0.0,
                        window,
                    );
                }
            }
            run_discrete_gpu_host_fallback_pair(dev, || {
                let hq = host_copy_buffer(q)?;
                let hk = host_copy_buffer(k)?;
                let hv = host_copy_buffer(v)?;
                cpu::fused::run_sdpa_ext(
                    crate::cpu_pool(),
                    rebind_view(q, &hq),
                    rebind_view(k, &hk),
                    rebind_view(v, &hv),
                    opts,
                )
            })
        }
    }
}

/// Dispatches tiled `O(T)` Flash-style SDPA backward returning `(grad_q, grad_k, grad_v)`.
#[allow(clippy::too_many_arguments)]
pub fn run_sdpa_ext_backward(
    grad_out: TensorView<'_>,
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    out: TensorView<'_>,
    lse: TensorView<'_>,
    opts: SdpaOpts,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    ensure_same_device(grad_out.device(), q.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), k.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), v.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), out.device(), "sdpa_ext_backward")?;
    ensure_same_device(q.device(), lse.device(), "sdpa_ext_backward")?;
    match q.device() {
        Device::Cpu => {
            let (dq, dk, dv) = cpu::fused::run_sdpa_ext_backward(
                crate::cpu_pool(),
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                opts,
            )?;
            record_cpu_op();
            Ok((
                StorageBuffer::Cpu(dq),
                StorageBuffer::Cpu(dk),
                StorageBuffer::Cpu(dv),
            ))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(q.dtype) {
                let (dq, dk, dv, cu, hit) =
                    ctx.run_sdpa_ext_backward(grad_out, q, k, v, out, lse, opts)?;
                record_igpu_op(cu, hit);
                return Ok((
                    StorageBuffer::Igpu(dq),
                    StorageBuffer::Igpu(dk),
                    StorageBuffer::Igpu(dv),
                ));
            }
            let hgo = host_copy_buffer(grad_out)?;
            let hq = host_copy_buffer(q)?;
            let hk = host_copy_buffer(k)?;
            let hv = host_copy_buffer(v)?;
            let ho = host_copy_buffer(out)?;
            let hl = host_copy_buffer(lse)?;
            let (dq, dk, dv) = cpu::fused::run_sdpa_ext_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(q, &hq),
                rebind_view(k, &hk),
                rebind_view(v, &hv),
                rebind_view(out, &ho),
                rebind_view(lse, &hl),
                opts,
            )?;
            record_fallback_op();
            Ok((
                StorageBuffer::from_bytes(Device::Igpu, dq.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, dk.as_slice())?,
                StorageBuffer::from_bytes(Device::Igpu, dv.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ =
                cpu::fused::validate_sdpa_ext_backward(&grad_out, &q, &k, &v, &out, &lse, opts)?;
            record_meta_op();
            Ok((
                meta::empty_output(q.shape, q.dtype),
                meta::empty_output(k.shape, k.dtype),
                meta::empty_output(v.shape, v.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if is_discrete_gpu_native_float(q.dtype) {
                ensure_discrete_gpu_ready(dev)?;
                let (_b, _hq, _hk, _tq, _tk, d, _dv) = cpu::fused::validate_sdpa_ext_backward(
                    &grad_out, &q, &k, &v, &out, &lse, opts,
                )?;
                if let Some((score_mod_code, scale, window)) = sdpa_opts_to_flex_args(opts, d)? {
                    let (dq, dk, dv, _dbias) =
                        crate::dispatch_cuda_rocm_wave14::cuda_rocm_flex_attention_bwd(
                            grad_out,
                            q,
                            k,
                            v,
                            out,
                            lse,
                            None,
                            None,
                            None,
                            None,
                            score_mod_code,
                            scale,
                            0.0,
                            window,
                            false,
                        )?;
                    return Ok((dq, dk, dv));
                }
            }
            run_discrete_gpu_host_fallback_triple(dev, || {
                let hgo = host_copy_buffer(grad_out)?;
                let hq = host_copy_buffer(q)?;
                let hk = host_copy_buffer(k)?;
                let hv = host_copy_buffer(v)?;
                let ho = host_copy_buffer(out)?;
                let hl = host_copy_buffer(lse)?;
                cpu::fused::run_sdpa_ext_backward(
                    crate::cpu_pool(),
                    rebind_view(grad_out, &hgo),
                    rebind_view(q, &hq),
                    rebind_view(k, &hk),
                    rebind_view(v, &hv),
                    rebind_view(out, &ho),
                    rebind_view(lse, &hl),
                    opts,
                )
            })
        }
    }
}

/// Dispatches native concatenation along `dim` across CPU, OpenCL iGPU, and Meta (zero host fallback).
pub fn run_cat(views: &[TensorView<'_>], dim: usize) -> FireResult<(Shape, StorageBuffer)> {
    let first = views.first().ok_or_else(|| {
        FireError::InvalidArgument("cat() expects a non-empty list of tensors".into())
    })?;
    let device = first.device();
    for v in views {
        ensure_same_device(device, v.device(), "cat")?;
    }
    match device {
        Device::Cpu => {
            let (shape, out) = cpu::conv_pool::run_cat(crate::cpu_pool(), views, dim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (shape, out, cu, hit) = ctx.run_cat(views, dim)?;
            record_igpu_op(cu, hit);
            Ok((shape, StorageBuffer::Igpu(out)))
        }
        Device::Meta => {
            let rank = first.shape.rank();
            if rank == 0 || dim >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "cat(): dim {dim} invalid for rank {rank}"
                )));
            }
            let ref_dims = first.shape.dims();
            let mut axis_total = 0usize;
            for v in views {
                if v.dtype != first.dtype {
                    return Err(FireError::DTypeMismatch(format!(
                        "cat(): dtype mismatch ({} vs {})",
                        first.dtype, v.dtype
                    )));
                }
                if v.shape.rank() != rank {
                    return Err(FireError::ShapeMismatch(format!(
                        "cat(): rank mismatch (expected {rank}, got {})",
                        v.shape.rank()
                    )));
                }
                for (ax, (&e, &a)) in ref_dims.iter().zip(v.shape.dims()).enumerate() {
                    if ax != dim && e != a {
                        return Err(FireError::ShapeMismatch(format!(
                            "cat(): size mismatch at dim {ax} (expected {e}, got {a})"
                        )));
                    }
                }
                axis_total = axis_total.checked_add(v.shape.dims()[dim]).ok_or_else(|| {
                    FireError::InvalidArgument("cat(): output dim overflow".into())
                })?;
            }
            let mut out_dims = ref_dims.to_vec();
            out_dims[dim] = axis_total;
            let shape = Shape::try_new(&out_dims)?;
            record_meta_op();
            Ok((shape.clone(), meta::empty_output(&shape, first.dtype)))
        }
        Device::Cuda(ord) if first.shape.rank() <= 8 => run_cuda_cat(ord, views, dim),
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            run_discrete_gpu_host_fallback_shaped(dev, || {
                let host_bufs: Vec<StorageBuffer> = views
                    .iter()
                    .map(|&v| host_copy_buffer(v))
                    .collect::<FireResult<Vec<_>>>()?;
                let host_views: Vec<TensorView<'_>> = views
                    .iter()
                    .zip(&host_bufs)
                    .map(|(&v, b)| rebind_view(v, b))
                    .collect();
                cpu::conv_pool::run_cat(crate::cpu_pool(), &host_views, dim)
            })
        }
    }
}

/// Copies dense contiguous bytes from `src` into a strided destination view on `Device::Igpu`
/// without any host-CPU round-trip.
pub fn run_copy_into_strided_igpu(
    dst: &mut StorageBuffer,
    dst_shape: &Shape,
    dst_strides: &fire_types::Strides,
    dst_offset: usize,
    dtype: DType,
    src: &StorageBuffer,
) -> FireResult<()> {
    match (dst, src) {
        (StorageBuffer::Igpu(d), StorageBuffer::Igpu(s)) => {
            let ctx = require_igpu()?;
            let (cu, hit) =
                ctx.copy_into_strided(d, dst_shape, dst_strides, dst_offset, dtype.byte_size(), s)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        (d, s) => Err(FireError::DeviceMismatch(format!(
            "run_copy_into_strided_igpu requires Igpu buffers, got {} and {}",
            d.device(),
            s.device()
        ))),
    }
}

/// Casts `x` to `dst_dtype` natively on CPU, Meta, and OpenCL iGPU across ALL 17x17 dtype pairs
/// with zero CPU fallback on `Device::Igpu`.
pub fn run_cast(x: TensorView<'_>, dst_dtype: DType) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_cast(crate::cpu_pool(), x, dst_dtype)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (out, cu, hit) = ctx.run_cast(x, dst_dtype)?;
            record_igpu_op(cu, hit);
            Ok(StorageBuffer::Igpu(out))
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, dst_dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            crate::dispatch_cuda_rocm_wave13::run_cast_gpu(x, dst_dtype)
        }
    }
}

/// Counts elements in `targets` (`I32` or `I64`) not equal to `ignore_index` natively on device.
pub fn run_count_valid_targets(targets: TensorView<'_>, ignore_index: i64) -> FireResult<usize> {
    if !matches!(targets.dtype, DType::I32 | DType::I64) {
        return Err(FireError::DTypeMismatch(format!(
            "count_valid_targets requires I32 or I64 targets, got {}",
            targets.dtype
        )));
    }
    match targets.device() {
        Device::Cpu => {
            let cnt = cpu::fused::run_count_valid_targets(targets, ignore_index)?;
            record_cpu_op();
            Ok(cnt)
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (cnt, cu, hit) = ctx.run_count_valid_targets(targets, ignore_index)?;
            record_igpu_op(cu, hit);
            Ok(cnt)
        }
        Device::Meta => {
            record_meta_op();
            Ok(targets.numel())
        }
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let cnt = ctx.run_count_valid_targets(targets, ignore_index)?;
            record_cuda_op(ord);
            Ok(cnt)
        }
        dev @ Device::Rocm(_) => run_discrete_gpu_host_fallback_scalar(dev, || {
            let ht = host_copy_buffer(targets)?;
            cpu::fused::run_count_valid_targets(rebind_view(targets, &ht), ignore_index)
        }),
    }
}

/// Dispatches elementwise `clamp` backward natively on CPU, OpenCL iGPU, and Meta.
pub fn run_clamp_backward(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    min: Option<f64>,
    max: Option<f64>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "clamp_backward")?;
    cpu::ensure_float_dtype(x.dtype, "clamp_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "clamp_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "clamp_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    if min.is_none() && max.is_none() {
        return Err(FireError::InvalidArgument(
            "clamp_backward requires at least one of min or max".into(),
        ));
    }
    match x.device() {
        Device::Cpu => {
            let out =
                cpu::elementwise::run_clamp_backward(crate::cpu_pool(), grad_out, x, min, max)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_clamp_backward(grad_out, x, min, max)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_clamp_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                min,
                max,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_clamp_backward(grad_out, x, min, max)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            cpu::elementwise::run_clamp_backward(
                crate::cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                min,
                max,
            )
        }),
    }
}

/// Dispatches analytical unary backward (`Relu`, `Abs`, `Gelu`) natively on CPU, iGPU, and Meta.
pub fn run_unary_backward(
    op: UnaryOp,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(grad_out.device(), x.device(), "unary_backward")?;
    if !matches!(op, UnaryOp::Relu | UnaryOp::Abs | UnaryOp::Gelu) {
        return Err(FireError::InvalidArgument(format!(
            "unary_backward only supports Relu, Abs, and Gelu; got {op:?}"
        )));
    }
    cpu::ensure_float_dtype(x.dtype, "unary_backward")?;
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "unary_backward dtype mismatch: grad_out={} vs x={}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "unary_backward shape mismatch: grad_out={} vs x={}",
            grad_out.shape, x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_unary_backward(crate::cpu_pool(), op, grad_out, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_unary_backward(op, grad_out, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_unary_backward(
                crate::cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(ord) if is_discrete_gpu_native_float(x.dtype) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_unary_backward(op, grad_out, x)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            cpu::elementwise::run_unary_backward(
                crate::cpu_pool(),
                op,
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
            )
        }),
    }
}

/// Computes FP32 tanh backward from the saved forward output on CUDA.
pub fn run_tanh_backward_from_output_cuda(
    grad_out: TensorView<'_>,
    output: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        output.device(),
        "tanh_backward_from_output",
    )?;
    let Device::Cuda(ordinal) = output.device() else {
        return Err(FireError::DeviceMismatch(
            "tanh_backward_from_output expects CUDA inputs".into(),
        ));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let grad_in = ctx.run_tanh_backward_from_output_f32(grad_out, output)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(grad_in))
}

/// Add a branch to the FP32 stream and produce its unweighted FP16 RMSNorm.
pub fn run_residual_rms768_cuda(
    x: TensorView<'_>,
    branch: TensorView<'_>,
    eps: f32,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    run_weighted_residual_rms768_cuda(x, branch, eps, None)
}

/// Optional trainable scalar coefficients remain on the device.
pub fn run_weighted_residual_rms768_cuda(
    x: TensorView<'_>,
    branch: TensorView<'_>,
    eps: f32,
    scales: Option<[TensorView<'_>; 2]>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(x.device(), branch.device(), "residual_rms768")?;
    if let Some(pair) = scales {
        for s in pair {
            ensure_same_device(x.device(), s.device(), "residual_rms768")?;
        }
    }
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch("residual_rms768 expects CUDA".into()));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let (sum, norm) = ctx.run_residual_rms768(x, branch, eps, scales)?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(sum), StorageBuffer::Cuda(norm)))
}

/// Add a restored FP16 or FP32 projection or return its FP16 gradient.
pub fn run_mlp_residual4_cuda(
    stream: TensorView<'_>,
    projection: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = stream.device() else {
        return Err(FireError::DeviceMismatch("mlp_residual4 expects CUDA".into()));
    };
    if let Some(p) = projection {
        ensure_same_device(stream.device(), p.device(), "mlp_residual4")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_mlp_residual4(stream, projection)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// CUDA FP16 logit softcap, or its gradient with FP32 upstream.
pub fn run_softcap15_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch("softcap15 expects CUDA".into()));
    };
    if let Some(g) = grad {
        ensure_same_device(x.device(), g.device(), "softcap15")?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_softcap15(x, grad)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused scaled squared ReLU, or its vector-Jacobian product when grad is supplied.
pub fn run_scaled_relu2_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch("scaled_relu2 expects CUDA".into()));
    };
    if let Some(g) = grad {
        ensure_same_device(x.device(), g.device(), "scaled_relu2")?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_scaled_relu2(x, grad)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fills a strided view in-place on `Device::Igpu` with zero host fallback.
pub fn run_fill_strided_igpu(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    val: f64,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Igpu(d) => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.run_fill_strided(d, shape, strides, offset, dtype, val)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_strided_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
/// (`F32`/`F16`/`BF16`) natively on `Device::Igpu`.
#[allow(clippy::too_many_arguments)]
pub fn run_axpy_strided_igpu(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    rhs: TensorView<'_>,
    alpha: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), rhs.device(), "run_axpy_strided_igpu")?;
    match dst {
        StorageBuffer::Igpu(d) => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.run_axpy_strided(d, shape, strides, offset, dtype, rhs, alpha)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_axpy_strided_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Multiplies `grad` in-place by `inv_scale` in `f32` (`F32`/`F16`/`BF16`) natively on
/// `Device::Igpu` and returns `true` if any non-finite (`NaN`/`±Inf`) element is observed.
pub fn run_unscale_check_inf_igpu(
    grad: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    inv_scale: f32,
) -> FireResult<bool> {
    match grad {
        StorageBuffer::Igpu(g) => {
            let ctx = require_igpu()?;
            let (found_inf, cu, hit) =
                ctx.run_unscale_check_inf(g, shape, strides, offset, dtype, inv_scale)?;
            record_igpu_op(cu, hit);
            Ok(found_inf)
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_unscale_check_inf_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Runs broadcasted tensor or scalar comparison natively on `Device::Igpu`
/// (`op_code`: `0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`), returning a `DType::Bool` buffer.
pub fn run_compare_igpu(
    a: TensorView<'_>,
    b: Option<TensorView<'_>>,
    scalar: f64,
    op_code: u32,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_compare_igpu requires Igpu input, got {}",
            a.device()
        )));
    }
    if let Some(bv) = b {
        ensure_same_device(a.device(), bv.device(), "run_compare_igpu")?;
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_compare(a, b, scalar, op_code, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs broadcasted `where(cond, x, y)` natively on `Device::Igpu`.
pub fn run_where_igpu(
    cond: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if cond.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_where_igpu requires Igpu inputs, got {}",
            cond.device()
        )));
    }
    ensure_same_device(cond.device(), x.device(), "run_where_igpu")?;
    ensure_same_device(cond.device(), y.device(), "run_where_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_where(cond, x, y, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs broadcasted logical ops (`0=And, 1=Or, 2=Not`) natively on `Device::Igpu`,
/// returning a `DType::Bool` buffer.
pub fn run_logical_igpu(
    a: TensorView<'_>,
    b: Option<TensorView<'_>>,
    op_code: u32,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_logical_igpu requires Igpu input, got {}",
            a.device()
        )));
    }
    if let Some(bv) = b {
        ensure_same_device(a.device(), bv.device(), "run_logical_igpu")?;
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_logical(a, b, op_code, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer unary ops (`Neg`, `Abs`, `Sign`) natively on `Device::Igpu` across all 8 integer dtypes.
pub fn run_unary_int_igpu(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_unary_int_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_unary(op, x)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer broadcast binary ops (`Add`, `Sub`, `Mul`, `Div`, `Maximum`, `Minimum`) natively on `Device::Igpu`.
pub fn run_binary_int_igpu(
    op: crate::BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_binary_int_igpu requires Igpu inputs, got {}",
            a.device()
        )));
    }
    ensure_same_device(a.device(), b.device(), "run_binary_int_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_binary(op, a, b, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) natively on `Device::Igpu`.
pub fn run_int_reduce_igpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    op_code: u32,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_reduce_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_int_reduce(x, dim, keepdim, op_code, out_dtype)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs integer `min(dim)`, `max(dim)`, `argmin(dim)`, `argmax(dim)` natively on `Device::Igpu`.
pub fn run_int_extremum_igpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_min: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_extremum_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, vals, idxs, cu, hit) = if is_min {
        ctx.run_min_dim(x, dim, keepdim)?
    } else {
        ctx.run_max_dim(x, dim, keepdim)?
    };
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs `any` (`is_all = false`) or `all` (`is_all = true`) natively on `Device::Igpu` across all 17 dtypes.
pub fn run_any_all_igpu(
    x: TensorView<'_>,
    dim: Option<usize>,
    keepdim: bool,
    is_all: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_any_all_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_any_all(x, dim, keepdim, is_all)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs `gather(x, dim, index)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_gather_igpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_gather_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), index.device(), "run_gather_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_gather(x, dim, index)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs `index_select(x, dim, index)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_index_select_igpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_index_select_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), index.device(), "run_index_select_igpu")?;
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_index_select(x, dim, index)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs broadcasted `masked_fill(x, mask, value)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_masked_fill_igpu(
    x: TensorView<'_>,
    mask: TensorView<'_>,
    value: f64,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_masked_fill_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), mask.device(), "run_masked_fill_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_masked_fill(x, mask, value, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs `tril` (`upper = false`) or `triu` (`upper = true`) natively on `Device::Igpu` across all 17 dtypes.
pub fn run_tril_triu_igpu(
    x: TensorView<'_>,
    diagonal: isize,
    upper: bool,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_tril_triu_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_tril_triu(x, diagonal, upper)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs stable `sort` along `dim` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_sort_igpu(
    x: TensorView<'_>,
    dim: usize,
    descending: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_sort_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (vals, idxs, cu, hit) = ctx.run_sort(x, dim, descending)?;
    record_igpu_op(cu, hit);
    Ok((StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs stable `topk` along `dim` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_topk_igpu(
    x: TensorView<'_>,
    k: usize,
    dim: usize,
    largest: bool,
    sorted: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_topk_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, vals, idxs, cu, hit) = ctx.run_topk(x, k, dim, largest, sorted)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs `unique` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_unique_igpu(
    x: TensorView<'_>,
    sorted: bool,
    return_inverse: bool,
    return_counts: bool,
) -> FireResult<(
    StorageBuffer,
    usize,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_unique_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (vals, uniq_len, inv, cnt, cu, hit) =
        ctx.run_unique(x, sorted, return_inverse, return_counts)?;
    record_igpu_op(cu, hit);
    Ok((
        StorageBuffer::Igpu(vals),
        uniq_len,
        inv.map(StorageBuffer::Igpu),
        cnt.map(StorageBuffer::Igpu),
    ))
}
