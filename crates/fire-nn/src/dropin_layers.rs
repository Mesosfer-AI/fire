//! Wave 11 Group 26B `nn` functional helpers, activation/pooling/loss `Module` wrappers,
//! `ParameterList`/`ParameterDict`, `Lazy*` thread-safe deferred-init modules, 1D/2D/3D padding
//! layers, `LPPool*`, `FractionalMaxPool*`, `MaxUnpool*`, and margin losses matching PyTorch 2.14.1.

mod activations;
mod containers;
mod functional_ops;
mod lazy_modules;
mod margin_losses;
mod padding_nd;
mod pooling_unpool;

#[cfg(test)]
mod tests;

pub use fire_backend::ReductionMode;

pub use activations::*;
pub use containers::*;
pub use functional_ops::*;
pub use lazy_modules::*;
pub use margin_losses::*;
pub use padding_nd::*;
pub use pooling_unpool::*;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

fn validate_float_single(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn scalar_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let t = Tensor::from_f64(vals, shape, device)?;
    if dtype == DType::F64 {
        Ok(t)
    } else {
        t.to_dtype(dtype)
    }
}
