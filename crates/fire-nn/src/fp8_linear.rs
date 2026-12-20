//! Dynamic tensorwise FP8 training (`to_fp8_dynamic`, `float8_matmul`, `Float8Linear`,
//! `Float8LinearConfig`, `convert_to_float8_training`) matching `nanochat/fp8.py`.

use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{is_grad_enabled, no_grad, Tensor};
use fire_types::{finfo, DType, Device, FireError, FireResult};

use crate::linear::Linear;
use crate::module::{convert_tensor, Module};

/// Minimum amax clamp preventing division by zero on all-zero tensors (`EPS = 1e-12`).
pub const EPS_FP8: f64 = 1e-12;

/// Dynamically quantizes `x` into `fp8_dtype` (`F8E4M3Fn` or `F8E5M2`) using tensorwise scaling.
///
/// Matches `nanochat/fp8.py::_to_fp8`:
/// 1. `fp8_max = finfo(fp8_dtype)?.max`
/// 2. `amax = max(|x.to_dtype(F32)|)`
/// 3. `scale = (fp8_max / amax.max(EPS_FP8)) as f32` (division in `f64`, then cast to `f32`)
/// 4. `x_fp8 = clamp(x.to_dtype(F32) * scale, -fp8_max, fp8_max).to_dtype(fp8_dtype)`
/// 5. `inv_scale = 1.0 / scale`
///
/// Returns `(x_fp8, inv_scale)` ready for [`Tensor::scaled_mm`].
pub fn to_fp8_dynamic(x: &Tensor, fp8_dtype: DType) -> FireResult<(Tensor, f32)> {
    if !matches!(fp8_dtype, DType::F8E4M3Fn | DType::F8E5M2) {
        return Err(FireError::DTypeMismatch(format!(
            "to_fp8_dynamic requires F8E4M3Fn or F8E5M2, got {fp8_dtype}"
        )));
    }
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "to_fp8_dynamic requires floating-point input, got {}",
            x.dtype()
        )));
    }

    no_grad(|| {
        let fp8_max = finfo(fp8_dtype)?.max;
        let x_f32 = if x.dtype() == DType::F32 {
            x.detach()
        } else {
            x.detach().to_dtype(DType::F32)?
        };

        if x_f32.device() == Device::Meta {
            let x_fp8 = x_f32.to_dtype(fp8_dtype)?;
            return Ok((x_fp8, 1.0f32));
        }
        if x_f32.numel() == 0 {
            let scale = (fp8_max / EPS_FP8) as f32;
            let x_fp8 = Tensor::zeros(x_f32.dims(), fp8_dtype, x_f32.device())?;
            return Ok((x_fp8, 1.0f32 / scale));
        }

        let abs_flat = x_f32.abs()?.reshape(&[x_f32.numel()])?;
        let amax_f32 = abs_flat.max_dim(0, false)?.item_f32()?;
        let amax = f64::from(amax_f32);
        let clamped_amax = if amax.is_nan() {
            amax
        } else {
            amax.max(EPS_FP8)
        };
        let scale = (fp8_max / clamped_amax) as f32;
        let scale_shape: &[usize] = if x_f32.rank() == 0 { &[] } else { &[1] };
        let scale_t = Tensor::full(scale_shape, scale, x_f32.device())?;
        let x_scaled = x_f32.mul(&scale_t)?;
        let x_clamped = x_scaled.clamp(Some(-fp8_max), Some(fp8_max))?;
        let x_fp8 = x_clamped.to_dtype(fp8_dtype)?;
        let inv_scale = 1.0f32 / scale;
        Ok((x_fp8, inv_scale))
    })
}

/// Rearranges a 2D tensor's memory into column-major layout (`x.t().contiguous().t()`),
/// matching `nanochat/fp8.py::_to_col_major`.
fn to_col_major(x: &Tensor) -> FireResult<Tensor> {
    x.transpose(0, 1)?.contiguous()?.transpose(0, 1)
}

/// Differentiable 2D FP8 scaled matrix multiplication `input_2d @ weight^T` using tensorwise
/// dynamic scaling (`F8E4M3Fn` forward, `F8E5M2` backward `grad_output`), matching
/// `nanochat/fp8.py::_Float8Matmul`.
pub fn float8_matmul(input_2d: &Tensor, weight: &Tensor) -> FireResult<Tensor> {
    if input_2d.rank() != 2 || weight.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "float8_matmul expects 2D input [B, K] and weight [N, K], got {} and {}",
            input_2d.shape(),
            weight.shape()
        )));
    }
    if input_2d.dims()[1] != weight.dims()[1] {
        return Err(FireError::ShapeMismatch(format!(
            "float8_matmul inner dim mismatch: input {} vs weight {}",
            input_2d.shape(),
            weight.shape()
        )));
    }
    if input_2d.device() != weight.device() {
        return Err(FireError::DeviceMismatch(format!(
            "float8_matmul device mismatch ({} vs {})",
            input_2d.device(),
            weight.device()
        )));
    }
    if !matches!(input_2d.dtype(), DType::F32 | DType::BF16 | DType::F16) {
        return Err(FireError::DTypeMismatch(format!(
            "float8_matmul input dtype must be F32, BF16, or F16, got {}",
            input_2d.dtype()
        )));
    }

    let need_in_grad = input_2d.requires_grad();
    let need_w_grad = weight.requires_grad();
    let in_dtype = input_2d.dtype();
    let w_dtype = weight.dtype();

    if matches!(input_2d.device(), Device::Cuda(_)) {
        let (in_fp8, in_inv) = input_2d.fp8_quantize(DType::F8E4M3Fn, false)?;
        let (w_fp8, w_inv) = weight.fp8_quantize(DType::F8E4M3Fn, false)?;
        let w_fp8_t = w_fp8.transpose(0, 1)?;
        let out_raw =
            in_fp8.scaled_mm_device_scales(&w_fp8_t, &in_inv, &w_inv, None, in_dtype, true)?;

        if !is_grad_enabled() || (!need_in_grad && !need_w_grad) {
            return Ok(out_raw);
        }

        let mut saved: Vec<Tensor> = Vec::with_capacity(4);
        let w_slot = if need_in_grad {
            let (w_t_fp8, w_t_inv) = weight.fp8_quantize(DType::F8E4M3Fn, true)?;
            let idx = saved.len();
            saved.push(w_t_fp8);
            saved.push(w_t_inv);
            Some(idx)
        } else {
            None
        };
        let in_slot = if need_w_grad {
            let (in_t_fp8, in_t_inv) = input_2d.fp8_quantize(DType::F8E4M3Fn, true)?;
            let idx = saved.len();
            saved.push(in_t_fp8);
            saved.push(in_t_inv);
            Some(idx)
        } else {
            None
        };
        drop((w_fp8_t, w_fp8, in_fp8, in_inv, w_inv));

        return apply_custom_function(
            &[input_2d.clone(), weight.clone()],
            out_raw,
            &saved,
            move |saved, grad_output| {
                let grad_input = if let Some(idx) = w_slot {
                    let w_t_fp8 = &saved[idx];
                    let w_t_inv = &saved[idx + 1];
                    let (go_fp8, go_inv) = grad_output.fp8_quantize(DType::F8E5M2, false)?;
                    let w_col = w_t_fp8.transpose(0, 1)?;
                    let gi = go_fp8.scaled_mm_device_scales(
                        &w_col,
                        &go_inv,
                        w_t_inv,
                        None,
                        grad_output.dtype(),
                        false,
                    )?;
                    Some(if gi.dtype() == in_dtype {
                        gi
                    } else {
                        gi.to_dtype(in_dtype)?
                    })
                } else {
                    None
                };

                let grad_weight = if let Some(idx) = in_slot {
                    let in_t_fp8 = &saved[idx];
                    let in_t_inv = &saved[idx + 1];
                    let (go_t_fp8, go_t_inv) = grad_output.fp8_quantize(DType::F8E5M2, true)?;
                    let in_col = in_t_fp8.transpose(0, 1)?;
                    let gw = go_t_fp8.scaled_mm_device_scales(
                        &in_col,
                        &go_t_inv,
                        in_t_inv,
                        None,
                        grad_output.dtype(),
                        false,
                    )?;
                    Some(if gw.dtype() == w_dtype {
                        gw
                    } else {
                        gw.to_dtype(w_dtype)?
                    })
                } else {
                    None
                };

                Ok(vec![grad_input, grad_weight])
            },
        );
    }

    let (in_fp8, in_inv) = to_fp8_dynamic(input_2d, DType::F8E4M3Fn)?;
    let (w_fp8, w_inv) = to_fp8_dynamic(weight, DType::F8E4M3Fn)?;
    let w_fp8_t = w_fp8.transpose(0, 1)?;
    let out_raw = Tensor::scaled_mm(
        &in_fp8,
        &w_fp8_t,
        in_inv,
        w_inv,
        None,
        input_2d.dtype(),
        true,
    )?;

    apply_custom_function(
        &[input_2d.clone(), weight.clone()],
        out_raw,
        &[in_fp8, w_fp8],
        move |saved, grad_output| {
            let in_fp8 = &saved[0];
            let w_fp8 = &saved[1];

            let go_contig = grad_output.contiguous()?;
            let (go_fp8, go_inv) = to_fp8_dynamic(&go_contig, DType::F8E5M2)?;

            let grad_input = if need_in_grad {
                let w_col = to_col_major(w_fp8)?;
                let gi = Tensor::scaled_mm(
                    &go_fp8,
                    &w_col,
                    go_inv,
                    w_inv,
                    None,
                    grad_output.dtype(),
                    false,
                )?;
                Some(if gi.dtype() == in_dtype {
                    gi
                } else {
                    gi.to_dtype(in_dtype)?
                })
            } else {
                None
            };

            let grad_weight = if need_w_grad {
                let go_t = go_fp8.transpose(0, 1)?.contiguous()?;
                let in_col = to_col_major(in_fp8)?;
                let gw = Tensor::scaled_mm(
                    &go_t,
                    &in_col,
                    go_inv,
                    in_inv,
                    None,
                    grad_output.dtype(),
                    false,
                )?;
                Some(if gw.dtype() == w_dtype {
                    gw
                } else {
                    gw.to_dtype(w_dtype)?
                })
            } else {
                None
            };

            Ok(vec![grad_input, grad_weight])
        },
    )
}

/// Drop-in [`Linear`] replacement that keeps master weights/biases in full precision
/// (`F32`/`BF16`/`F16`) and executes the forward/backward GEMMs in FP8 via [`Tensor::scaled_mm`],
/// matching `nanochat/fp8.py::Float8Linear`.
#[derive(Debug, Clone)]
pub struct Float8Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    in_features: usize,
    out_features: usize,
}

impl Float8Linear {
    /// Creates a new `Float8Linear` with deterministic Kaiming-style normal weights.
    pub fn new(
        in_f: usize,
        out_f: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let lin = Linear::new(in_f, out_f, bias, seed, device)?;
        Self::from_linear(&lin)
    }

    /// Creates a `Float8Linear` sharing the exact same `weight` and `bias` tensors as `linear`
    /// with zero copies (matching `nanochat/fp8.py::Float8Linear.from_float`).
    pub fn from_linear(linear: &Linear) -> FireResult<Self> {
        Self::from_tensors(linear.weight().clone(), linear.bias().cloned())
    }

    /// Constructs a `Float8Linear` from pre-existing `weight [out_f, in_f]` and optional `bias [out_f]`.
    pub fn from_weights(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self> {
        Self::from_tensors(weight, bias)
    }

    /// Constructs a `Float8Linear` from pre-existing `weight [out_f, in_f]` and optional `bias [out_f]`.
    pub fn from_tensors(weight: Tensor, bias: Option<Tensor>) -> FireResult<Self> {
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Float8Linear weight must be 2D [out_f, in_f], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        if out_features == 0 || in_features == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Float8Linear weight dimensions must be > 0, got {}",
                weight.shape()
            )));
        }
        if !weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Float8Linear weight must be floating-point, got {}",
                weight.dtype()
            )));
        }

        if let Some(ref b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "Float8Linear bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            if b.device() != weight.device() {
                return Err(FireError::DeviceMismatch(format!(
                    "Float8Linear bias device {} differs from weight device {}",
                    b.device(),
                    weight.device()
                )));
            }
            if !b.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "Float8Linear bias must be floating-point, got {}",
                    b.dtype()
                )));
            }
        }

        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
        })
    }

    /// Returns a reference to the `[out_features, in_features]` master weight tensor.
    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    /// Returns a reference to the optional `[out_features]` bias tensor.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Input feature dimension (`K`).
    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output feature dimension (`N`).
    #[inline]
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Moves master parameters to `dev`, preserving `requires_grad` flags.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        let bias = match &self.bias {
            Some(b) => Some(convert_tensor(b, Some(dev), None, true)?),
            None => None,
        };
        Ok(Self {
            weight,
            bias,
            in_features: self.in_features,
            out_features: self.out_features,
        })
    }

    /// Projects `x` of shape `[..., in_features]` (including 1D `[in_features]`, 2D `[M, in_features]`,
    /// and higher-rank inputs) to `[..., out_features]` using dynamic FP8 matmul (with custom FP8
    /// backward) and full-precision bias addition.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "Float8Linear expects rank >= 1 input [..., {}], got {}",
                self.in_features,
                x.shape()
            )));
        }
        if self.weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Float8Linear weight must be 2D [out_f, in_f], got {}",
                self.weight.shape()
            )));
        }
        let out_features = self.weight.dims()[0];
        let in_features = self.weight.dims()[1];
        let last_dim = x.dims()[x.rank() - 1];
        if last_dim != in_features {
            return Err(FireError::ShapeMismatch(format!(
                "Float8Linear input trailing dim {last_dim} does not match in_features {in_features}"
            )));
        }
        if x.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Float8Linear input on {} does not match weight on {}",
                x.device(),
                self.weight.device()
            )));
        }

        let orig_dims = x.dims();
        let leading = &orig_dims[..orig_dims.len() - 1];
        let rows: usize = leading.iter().copied().product();
        let input_2d = if x.rank() == 2 {
            x.clone()
        } else {
            x.reshape(&[rows, in_features])?
        };
        let y2d = float8_matmul(&input_2d, &self.weight)?;
        let mut out = if x.rank() == 2 {
            y2d
        } else {
            let mut out_dims = Vec::with_capacity(x.rank());
            out_dims.extend_from_slice(leading);
            out_dims.push(out_features);
            y2d.reshape(&out_dims)?
        };

        if let Some(ref b) = self.bias {
            if b.dtype() != out.dtype() {
                let b_cast = b.to_dtype(out.dtype())?;
                out = out.add(&b_cast)?;
            } else {
                out = out.add(b)?;
            }
        }
        Ok(out)
    }

    /// Returns all trainable parameters (`[weight]` or `[weight, bias]`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2);
        params.push(self.weight.clone());
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    /// Returns named parameters (`"weight"` and optional `"bias"`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(2);
        params.push(("weight".to_string(), self.weight.clone()));
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

impl Module for Float8Linear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Float8Linear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Float8Linear::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Float8Linear::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        if let Some(ref b) = self.bias {
            self.bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Minimal FP8 training recipe configuration matching `nanochat/fp8.py::Float8LinearConfig`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Float8LinearConfig;

impl Float8LinearConfig {
    /// Creates a `Float8LinearConfig` for `recipe_name` (only `"tensorwise"` is supported).
    pub fn from_recipe_name(recipe_name: &str) -> FireResult<Self> {
        if recipe_name != "tensorwise" {
            return Err(FireError::InvalidArgument(format!(
                "Only 'tensorwise' recipe is supported, got '{recipe_name}'"
            )));
        }
        Ok(Self)
    }
}

/// Returns `true` if `linear`'s input and output dimensions are both divisible by
/// `min_dim_multiple` (when `min_dim_multiple <= 1`, all linear layers are eligible).
#[inline]
pub fn is_float8_eligible(linear: &Linear, min_dim_multiple: usize) -> bool {
    if min_dim_multiple <= 1 {
        return true;
    }
    linear.in_features().is_multiple_of(min_dim_multiple)
        && linear.out_features().is_multiple_of(min_dim_multiple)
}

/// Converts a single [`Linear`] into a [`Float8Linear`] sharing its weight/bias when both
/// dimensions satisfy `min_dim_multiple`, or returns `Ok(None)` if skipped.
pub fn convert_linear_to_float8_if_eligible(
    linear: &Linear,
    min_dim_multiple: usize,
) -> FireResult<Option<Float8Linear>> {
    if !is_float8_eligible(linear, min_dim_multiple) {
        return Ok(None);
    }
    Float8Linear::from_linear(linear).map(Some)
}

/// Converts eligible [`Linear`] layers whose `in_features` and `out_features` are both
/// multiples of `min_dim_multiple` into [`Float8Linear`] layers sharing the original parameter
/// tensors (skipping ineligible layers, matching `nanochat/fp8.py::convert_to_float8_training`).
pub fn convert_to_float8_training(
    linears: Vec<Linear>,
    min_dim_multiple: usize,
) -> FireResult<Vec<Float8Linear>> {
    let mut converted = Vec::with_capacity(linears.len());
    for linear in &linears {
        if let Some(fp8) = convert_linear_to_float8_if_eligible(linear, min_dim_multiple)? {
            converted.push(fp8);
        }
    }
    Ok(converted)
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult};

    use super::*;
    use crate::linear::Linear;
    use crate::module::Module;

    fn deterministic_weight(shape: &[usize], device: Device) -> FireResult<Tensor> {
        let numel: usize = shape.iter().product();
        let vals: Vec<f32> = (0..numel)
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        Tensor::from_f32(&vals, shape, device)
    }

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "idx {i}: actual {a} != expected {e} (tol {tol})"
            );
        }
    }

    #[test]
    fn to_fp8_dynamic_handles_zeros_and_validation() -> FireResult<()> {
        let z = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?;
        let (z_fp8, inv) = to_fp8_dynamic(&z, DType::F8E4M3Fn)?;
        assert_eq!(z_fp8.dtype(), DType::F8E4M3Fn);
        assert!(inv.is_finite() && inv > 0.0);
        assert_eq!(z_fp8.to_f32_vec()?, vec![0.0; 6]);

        let err = to_fp8_dynamic(&z, DType::F32).expect_err("non-FP8 target must fail");
        assert!(matches!(err, FireError::DTypeMismatch(_)));
        Ok(())
    }

    #[test]
    fn float8_linear_matches_pytorch_baseline_forward_and_backward() -> FireResult<()> {
        // Exact setup of `hp_fp8_float8_linear_bwd` in synthetic-cases.jsonl & baseline.jsonl:
        // x [4, 6] seed=464 scale=0.9, weight [5, 6] seed=465 scale=0.7, bias [5] seed=466 scale=0.2
        let x =
            Tensor::deterministic_sin(&[4, 6], 464.0, 0.9, Device::Cpu)?.with_requires_grad(true);
        let w =
            Tensor::deterministic_sin(&[5, 6], 465.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::deterministic_sin(&[5], 466.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let layer = Float8Linear::from_tensors(w.clone(), Some(b.clone()))?;

        let out = layer.forward(&x)?;
        assert_eq!(out.dims(), &[4, 5]);
        let loss_w = deterministic_weight(out.dims(), Device::Cpu)?;
        out.mul(&loss_w)?.sum_dims(&[], false)?.backward()?;

        let expected_vals = [
            1.361f32, -2.339, 1.167, 0.857, -2.057, 0.359, 0.502, -1.242, 0.935, 0.284, -2.272,
            1.47, 0.237, -1.801, 2.117, 1.896, -2.547, 0.881, 1.409, -2.439,
        ];
        let expected_gx = [
            0.333f32, 0.445, 0.46, 0.458, 0.355, 0.233, -0.445, -0.378, -0.235, -0.089, 0.107,
            0.247, -0.201, -0.347, -0.424, -0.471, -0.436, -0.351, 0.463, 0.488, 0.406, 0.315,
            0.134, -0.019,
        ];
        let expected_gw = [
            -0.306f32, 0.418, 1.1, 1.597, 1.867, 1.949, -0.715, -0.144, 0.457, 0.95, 1.316, 1.568,
            -1.05, -0.71, -0.268, 0.16, 0.581, 0.975, -1.217, -1.129, -0.887, -0.57, -0.151, 0.322,
            -1.241, -1.424, -1.419, -1.258, -0.895, -0.402,
        ];
        let expected_gb = [-0.54f32, -0.364, -0.139, 0.105, 0.335];

        assert_close(&out.to_f32_vec()?, &expected_vals, 2e-3);
        assert_close(&x.grad().expect("grad_x").to_f32_vec()?, &expected_gx, 2e-3);
        assert_close(&w.grad().expect("grad_w").to_f32_vec()?, &expected_gw, 2e-3);
        assert_close(&b.grad().expect("grad_b").to_f32_vec()?, &expected_gb, 2e-3);
        Ok(())
    }

    #[test]
    fn float8_linear_3d_input_and_conversion_helpers() -> FireResult<()> {
        let l1 = Linear::new(16, 32, true, 1, Device::Cpu)?;
        let l2 = Linear::new(10, 32, false, 2, Device::Cpu)?;
        let l3 = Linear::new(32, 16, false, 3, Device::Cpu)?;

        let l1_w_sid = l1.weight().storage_id();
        let l1_b_sid = l1.bias().expect("bias").storage_id();

        assert!(is_float8_eligible(&l1, 16));
        assert!(!is_float8_eligible(&l2, 16));
        assert!(convert_linear_to_float8_if_eligible(&l2, 16)?.is_none());

        let converted = convert_to_float8_training(vec![l1, l2, l3], 16)?;
        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0].weight().storage_id(), l1_w_sid);
        assert_eq!(converted[0].bias().expect("bias").storage_id(), l1_b_sid);
        assert_eq!(converted[0].state_dict().len(), 2);
        assert_eq!(converted[1].state_dict().len(), 1);

        // 3D [B=2, T=3, K=16] forward + backward
        let x3d = Tensor::deterministic_sin(&[2, 3, 16], 11.0, 0.5, Device::Cpu)?
            .with_requires_grad(true);
        let y3d = converted[0].forward(&x3d)?;
        assert_eq!(y3d.dims(), &[2, 3, 32]);
        y3d.sum_dims(&[], false)?.backward()?;
        assert_eq!(x3d.grad().expect("grad_x").dims(), &[2, 3, 16]);
        assert_eq!(
            converted[0].weight().grad().expect("grad_w").dims(),
            &[32, 16]
        );

        assert!(Float8LinearConfig::from_recipe_name("tensorwise").is_ok());
        assert!(matches!(
            Float8LinearConfig::from_recipe_name("rowwise"),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn float8_linear_1d_input_forward_and_backward() -> FireResult<()> {
        let w1 =
            Tensor::deterministic_sin(&[5, 6], 470.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let b1 = Tensor::deterministic_sin(&[5], 471.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let layer_1d = Float8Linear::from_tensors(w1.clone(), Some(b1.clone()))?;

        let w2 = w1.detach().with_requires_grad(true);
        let b2 = b1.detach().with_requires_grad(true);
        let layer_2d = Float8Linear::from_tensors(w2.clone(), Some(b2.clone()))?;

        let x1d =
            Tensor::deterministic_sin(&[6], 472.0, 0.9, Device::Cpu)?.with_requires_grad(true);
        let x2d = x1d.detach().reshape(&[1, 6])?.with_requires_grad(true);

        let y1d = layer_1d.forward(&x1d)?;
        let y2d = layer_2d.forward(&x2d)?;
        assert_eq!(y1d.dims(), &[5]);
        assert_eq!(y2d.dims(), &[1, 5]);
        assert_close(&y1d.to_f32_vec()?, &y2d.to_f32_vec()?, 1e-6);

        let loss_w1 = deterministic_weight(&[5], Device::Cpu)?;
        let loss_w2 = loss_w1.reshape(&[1, 5])?;
        y1d.mul(&loss_w1)?.sum_dims(&[], false)?.backward()?;
        y2d.mul(&loss_w2)?.sum_dims(&[], false)?.backward()?;

        let gx1 = x1d.grad().expect("1D grad_x");
        let gx2 = x2d.grad().expect("2D grad_x");
        assert_eq!(gx1.dims(), &[6]);
        assert_close(&gx1.to_f32_vec()?, &gx2.to_f32_vec()?, 1e-6);
        assert_close(
            &w1.grad().expect("1D grad_w").to_f32_vec()?,
            &w2.grad().expect("2D grad_w").to_f32_vec()?,
            1e-6,
        );
        assert_close(
            &b1.grad().expect("1D grad_b").to_f32_vec()?,
            &b2.grad().expect("2D grad_b").to_f32_vec()?,
            1e-6,
        );

        // 0D scalar input must still fail with ShapeMismatch.
        let scalar = Tensor::full(&[], 1.0, Device::Cpu)?;
        assert!(matches!(
            layer_1d.forward(&scalar),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    struct MockCudaGuard {
        ordinal: usize,
    }

    impl MockCudaGuard {
        fn install(ordinal: usize) -> FireResult<Self> {
            let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
            let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
            Ok(Self { ordinal })
        }
    }

    impl Drop for MockCudaGuard {
        fn drop(&mut self) {
            let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
        }
    }

    #[test]
    fn float8_linear_cuda_zero_sync_forward_backward_and_partial_grad_parity() -> FireResult<()> {
        let _guard = MockCudaGuard::install(885)?;
        let dev = Device::Cuda(885);

        let x_cpu =
            Tensor::deterministic_sin(&[4, 6], 464.0, 0.9, Device::Cpu)?.with_requires_grad(true);
        let w_cpu =
            Tensor::deterministic_sin(&[5, 6], 465.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let b_cpu =
            Tensor::deterministic_sin(&[5], 466.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let loss_w_cpu = deterministic_weight(&[4, 5], Device::Cpu)?;

        let layer_cpu = Float8Linear::from_tensors(w_cpu.clone(), Some(b_cpu.clone()))?;
        let out_cpu = layer_cpu.forward(&x_cpu)?;
        out_cpu.mul(&loss_w_cpu)?.sum_dims(&[], false)?.backward()?;

        // CUDA zero-sync forward + backward matches CPU parity.
        let x_gpu = x_cpu.detach().to_device(dev)?.with_requires_grad(true);
        let w_gpu = w_cpu.detach().to_device(dev)?.with_requires_grad(true);
        let b_gpu = b_cpu.detach().to_device(dev)?.with_requires_grad(true);
        let loss_w_gpu = loss_w_cpu.to_device(dev)?;
        let layer_gpu = Float8Linear::from_tensors(w_gpu.clone(), Some(b_gpu.clone()))?;
        let out_gpu = layer_gpu.forward(&x_gpu)?;
        out_gpu.mul(&loss_w_gpu)?.sum_dims(&[], false)?.backward()?;

        assert_close(&out_gpu.to_f32_vec()?, &out_cpu.to_f32_vec()?, 1e-3);
        assert_close(
            &x_gpu.grad().expect("cuda gx").to_f32_vec()?,
            &x_cpu.grad().expect("cpu gx").to_f32_vec()?,
            1e-3,
        );
        assert_close(
            &w_gpu.grad().expect("cuda gw").to_f32_vec()?,
            &w_cpu.grad().expect("cpu gw").to_f32_vec()?,
            1e-3,
        );
        assert_close(
            &b_gpu.grad().expect("cuda gb").to_f32_vec()?,
            &b_cpu.grad().expect("cpu gb").to_f32_vec()?,
            1e-3,
        );

        // Inference (no_grad) and partial requires_grad paths on CUDA.
        let x_ng = x_cpu.detach().to_device(dev)?;
        let w_ng = w_cpu.detach().to_device(dev)?;
        let y_ng = no_grad(|| float8_matmul(&x_ng, &w_ng))?;
        assert!(!y_ng.requires_grad());

        let x_only = x_cpu.detach().to_device(dev)?.with_requires_grad(true);
        let w_frozen = w_cpu.detach().to_device(dev)?;
        let y_xo = float8_matmul(&x_only, &w_frozen)?;
        y_xo.mul(&loss_w_gpu)?.sum_dims(&[], false)?.backward()?;
        assert!(x_only.grad().is_some());
        assert!(w_frozen.grad().is_none());

        let x_frozen = x_cpu.detach().to_device(dev)?;
        let w_only = w_cpu.detach().to_device(dev)?.with_requires_grad(true);
        let y_wo = float8_matmul(&x_frozen, &w_only)?;
        y_wo.mul(&loss_w_gpu)?.sum_dims(&[], false)?.backward()?;
        assert!(x_frozen.grad().is_none());
        assert!(w_only.grad().is_some());
        Ok(())
    }
}
