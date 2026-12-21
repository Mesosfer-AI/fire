//! CPU kernels for packed INT4, QLoRA NF4 (with optional double quantization),
//! and per-tensor / per-channel fake quantization (forward + STE backward).

pub mod fake_quant;
pub mod int4_nf4;

pub use int4_nf4::*;

pub(crate) use fake_quant::*;
pub(crate) use int4_nf4::{
    run_int4_dequant, run_int4_linear, run_int4_linear_backward_x, run_nf4_dequant, run_nf4_linear,
    run_nf4_linear_backward_x, validate_int4_weight, validate_linear_backward_x,
    validate_linear_input, validate_nf4_weight,
};
#[allow(unused_imports)]
pub(crate) use int4_nf4::{Int4WeightLayout, Nf4WeightLayout};

use fire_types::{FireError, FireResult};

use crate::cpu::{read_f64_at, read_float_at};
use crate::TensorView;

#[inline]
fn view_elem_idx(view: &TensorView<'_>, flat: usize) -> usize {
    if view.is_contiguous() {
        view.offset + flat
    } else {
        view.strides.offset_for_flat(view.shape, view.offset, flat)
    }
}

#[inline]
fn read_view_f64(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f64> {
    let idx = view_elem_idx(view, flat);
    if let Some(s) = f32_slice {
        s.get(idx).copied().map(f64::from).ok_or_else(|| {
            FireError::OutOfBounds(format!("Index {idx} out of bounds for length {}", s.len()))
        })
    } else {
        read_f64_at(bytes, view.dtype, idx)
    }
}

#[inline]
fn read_view_f32(
    view: &TensorView<'_>,
    bytes: &[u8],
    f32_slice: Option<&[f32]>,
    flat: usize,
) -> FireResult<f32> {
    let idx = view_elem_idx(view, flat);
    if let Some(s) = f32_slice {
        s.get(idx).copied().ok_or_else(|| {
            FireError::OutOfBounds(format!("Index {idx} out of bounds for length {}", s.len()))
        })
    } else {
        read_float_at(bytes, view.dtype, idx)
    }
}
