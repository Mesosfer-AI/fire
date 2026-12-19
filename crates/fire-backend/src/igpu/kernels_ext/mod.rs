//! Extended native OpenCL C 1.2/3.0 kernels and `IgpuContext` methods
//! (`clamp`, multi-axis reductions, `var_ext`, `min_dim`, `argmin`, `lp_norm`, N-D `matmul`,
//! `addmm`, `outer`, `conv1d`/`conv2d` fwd+bwd, `max_pool2d`/`avg_pool2d` fwd+bwd, `pad`,
//! `rms_norm_backward`, `layer_norm` fwd+bwd, `embedding` fwd+bwd, `cross_entropy(_ext)` fwd+bwd,
//! and tiled `O(T)` GQA/window `sdpa(_ext)` fwd+bwd) across `F32`, `F16`, and `BF16`.

mod conv_pool_ops;
mod conv_pool_src;
mod indexing_sort_ops;
mod indexing_sort_src;
mod norm_loss_attn_ops;
mod norm_loss_attn_src;
mod reduce_linalg_ops;
mod reduce_linalg_src;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

#[inline]
pub(super) fn any_igpu_dtype_code(dtype: DType, op: &str) -> FireResult<i32> {
    let _ = op;
    Ok(all17_dtype_code(dtype))
}

#[inline]
pub(super) fn all17_dtype_code(dtype: DType) -> i32 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::I32 => 3,
        DType::I64 => 4,
        DType::I8 => 5,
        DType::U8 => 6,
        DType::Bool => 7,
        DType::F8E4M3Fn => 8,
        DType::F8E5M2 => 9,
        DType::I16 => 10,
        DType::U16 => 11,
        DType::U32 => 12,
        DType::U64 => 13,
        DType::F64 => 14,
        DType::Complex64 => 15,
        DType::Complex128 => 16,
    }
}

#[inline]
pub(super) fn encode_scalar_raw_bits(dtype: DType, val: f64) -> u64 {
    match dtype {
        DType::F32 | DType::Complex64 => u64::from((val as f32).to_bits()),
        DType::F16 => u64::from(DType::f32_to_f16_bits(val as f32)),
        DType::BF16 => u64::from(DType::f32_to_bf16_bits(val as f32)),
        DType::F8E4M3Fn => u64::from(DType::f32_to_f8e4m3fn_bits(val as f32)),
        DType::F8E5M2 => u64::from(DType::f32_to_f8e5m2_bits(val as f32)),
        DType::F64 | DType::Complex128 => val.to_bits(),
        DType::I32 => u64::from((val as i32) as u32),
        DType::I64 => (val as i64) as u64,
        DType::I16 => u64::from((val as i16) as u16),
        DType::U16 => u64::from(val as u16),
        DType::U32 => u64::from(val as u32),
        DType::U64 => val as u64,
        DType::I8 => u64::from((val as i8) as u8),
        DType::U8 => u64::from(val as u8),
        DType::Bool => u64::from(val != 0.0),
    }
}

pub(super) struct ReduceDimsPlan {
    pub(super) out_shape: Shape,
    pub(super) kept_dims: Vec<usize>,
    pub(super) kept_strides: Vec<usize>,
    pub(super) red_dims: Vec<usize>,
    pub(super) red_strides: Vec<usize>,
    pub(super) red_numel: usize,
}

pub(super) fn plan_reduce_dims(
    shape: &Shape,
    strides: &Strides,
    dims: &[usize],
    keepdim: bool,
) -> FireResult<ReduceDimsPlan> {
    let rank = shape.rank();
    let x_dims = shape.dims();
    let x_strides = strides.as_slice();
    let mut mask = vec![false; rank];

    if dims.is_empty() {
        mask.fill(true);
    } else {
        for &d in dims {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "Reduction dimension {d} out of range for shape {shape}"
                )));
            }
            if mask[d] {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate reduction dimension {d} in {dims:?}"
                )));
            }
            mask[d] = true;
        }
    }

    let mut out_dims = Vec::with_capacity(rank);
    let mut kept_dims = Vec::new();
    let mut kept_strides = Vec::new();
    let mut red_dims = Vec::new();
    let mut red_strides = Vec::new();
    let mut red_numel: usize = 1;

    for ((&is_red, &d), &s) in mask.iter().zip(x_dims).zip(x_strides) {
        if is_red {
            if keepdim {
                out_dims.push(1);
            }
            red_dims.push(d);
            red_strides.push(s);
            red_numel = red_numel.saturating_mul(d);
        } else {
            out_dims.push(d);
            kept_dims.push(d);
            kept_strides.push(s);
        }
    }

    Ok(ReduceDimsPlan {
        out_shape: Shape::from(out_dims),
        kept_dims,
        kept_strides,
        red_dims,
        red_strides,
        red_numel,
    })
}
