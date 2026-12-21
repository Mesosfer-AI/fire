//! Neural network parameter utilities (`parameters_to_vector`, `vector_to_parameters`),
//! Conv/Linear-BatchNorm weight fusion (`fuse_conv_bn_weights`, `fuse_linear_bn_weights`),
//! weight/spectral norm removal, `skip_init`, and thread-safe lazy modules
//! (`LazyConvTranspose1d/2d/3d`, `LazyInstanceNorm1d/2d/3d`) matching PyTorch 2.14.1.

use std::collections::BTreeMap;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::module::LoadStateDictReport;

pub mod lazy_conv_transpose;
pub mod lazy_instance_norm;
pub mod param_bn_fusion_utils;

#[cfg(test)]
mod tests;

pub use lazy_conv_transpose::*;
pub use lazy_instance_norm::*;
pub use param_bn_fusion_utils::*;

fn missing_unexpected_report(
    expected: &[&str],
    state: &BTreeMap<String, Tensor>,
    strict: bool,
    layer_name: &str,
) -> FireResult<LoadStateDictReport> {
    let missing_keys: Vec<String> = expected
        .iter()
        .filter(|&&k| !state.contains_key(k))
        .map(|&k| k.to_string())
        .collect();
    let unexpected_keys: Vec<String> = state
        .keys()
        .filter(|k| !expected.contains(&k.as_str()))
        .cloned()
        .collect();
    if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
        return Err(FireError::InvalidArgument(format!(
            "{layer_name}::load_state_dict(strict=true) failed: missing_keys={missing_keys:?}, unexpected_keys={unexpected_keys:?}"
        )));
    }
    Ok(LoadStateDictReport {
        missing_keys,
        unexpected_keys,
    })
}
