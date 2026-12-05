//! Automatic Mixed Precision (AMP) thread-local `autocast` context and dynamic `GradScaler`
//! matching PyTorch `torch.amp.autocast_mode` and `torch.amp.GradScaler`.

use std::cell::Cell;
use std::collections::HashSet;

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::ops::validate_float_dtype;
use crate::tensor::Tensor;

thread_local! {
    static AUTOCAST_ENABLED: Cell<bool> = const { Cell::new(false) };
    static AUTOCAST_DTYPE: Cell<Option<DType>> = const { Cell::new(None) };
}

/// Returns `true` if mixed-precision autocasting is active on the current thread.
#[inline]
pub fn is_autocast_enabled() -> bool {
    AUTOCAST_ENABLED.with(Cell::get)
}

/// Returns the active autocast target dtype on the current thread, or `None` if disabled.
#[inline]
pub fn autocast_dtype() -> Option<DType> {
    if is_autocast_enabled() {
        AUTOCAST_DTYPE.with(Cell::get)
    } else {
        None
    }
}

/// RAII guard activating a thread-local autocast dtype and restoring the previous state on drop.
pub struct AutocastGuard {
    prev_enabled: bool,
    prev_dtype: Option<DType>,
}

impl AutocastGuard {
    /// Activates thread-local autocast for `dtype` (`BF16`, `F16`, or `F32`).
    pub fn new(dtype: DType) -> FireResult<Self> {
        if !matches!(dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(FireError::DTypeMismatch(format!(
                "autocast() only supports BF16, F16, or F32, got {dtype}"
            )));
        }
        let prev_enabled = AUTOCAST_ENABLED.with(|flag| flag.replace(true));
        let prev_dtype = AUTOCAST_DTYPE.with(|dt| dt.replace(Some(dtype)));
        Ok(Self {
            prev_enabled,
            prev_dtype,
        })
    }

    /// Temporarily disables autocast on the current thread and restores the previous state on drop.
    pub fn disabled() -> Self {
        Self::restore_state(false, None)
    }

    /// Explicitly sets thread-local autocast state and restores the prior state on drop.
    pub(crate) fn restore_state(enabled: bool, dtype: Option<DType>) -> Self {
        let prev_enabled = AUTOCAST_ENABLED.with(|flag| flag.replace(enabled));
        let prev_dtype = AUTOCAST_DTYPE.with(|dt| dt.replace(if enabled { dtype } else { None }));
        Self {
            prev_enabled,
            prev_dtype,
        }
    }
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        AUTOCAST_ENABLED.with(|flag| flag.set(self.prev_enabled));
        AUTOCAST_DTYPE.with(|dt| dt.set(self.prev_dtype));
    }
}

/// Runs `f` inside a thread-local autocast region with target `dtype` (`BF16`, `F16`, or `F32`).
pub fn autocast<F, R>(dtype: DType, f: F) -> FireResult<R>
where
    F: FnOnce() -> R,
{
    let _guard = AutocastGuard::new(dtype)?;
    Ok(f())
}

/// Casts `F32` tensors to the active low-precision autocast dtype (`BF16` or `F16`).
///
/// Zero-cost clone when autocast is disabled or `t` is not `F32`.
#[inline]
pub(crate) fn autocast_low_precision(t: &Tensor) -> FireResult<Tensor> {
    if is_autocast_enabled() && t.dtype() == DType::F32 {
        if let Some(dt @ (DType::BF16 | DType::F16)) = autocast_dtype() {
            return t.to_dtype(dt);
        }
    }
    Ok(t.clone())
}

/// Promotes low-precision (`BF16` or `F16`) tensors to `F32` when autocast is active.
///
/// Zero-cost clone when autocast is disabled or `t` is not `BF16`/`F16`.
#[inline]
pub(crate) fn autocast_fp32(t: &Tensor) -> FireResult<Tensor> {
    if is_autocast_enabled() && matches!(t.dtype(), DType::BF16 | DType::F16) {
        return t.to_dtype(DType::F32);
    }
    Ok(t.clone())
}

/// Configuration parameters for dynamic loss scaling (matching PyTorch `torch.amp.GradScaler`).
#[derive(Debug, Clone, Copy)]
pub struct GradScalerConfig {
    pub init_scale: f64,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: usize,
    pub enabled: bool,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            init_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            enabled: true,
        }
    }
}

/// Dynamic gradient scaler preventing float16/bfloat16 gradient underflow during mixed-precision
/// training while skipping optimizer updates on `Inf`/`NaN` overflow (matching PyTorch `GradScaler`).
#[derive(Debug, Clone)]
pub struct GradScaler {
    scale: f64,
    growth_factor: f64,
    backoff_factor: f64,
    growth_interval: usize,
    growth_tracker: usize,
    enabled: bool,
    scaled_called: bool,
    unscaled_grad_ids: HashSet<u64>,
    checked_this_step: bool,
    found_inf: bool,
}

impl Default for GradScaler {
    fn default() -> Self {
        let cfg = GradScalerConfig::default();
        Self {
            scale: cfg.init_scale,
            growth_factor: cfg.growth_factor,
            backoff_factor: cfg.backoff_factor,
            growth_interval: cfg.growth_interval,
            growth_tracker: 0,
            enabled: cfg.enabled,
            scaled_called: false,
            unscaled_grad_ids: HashSet::new(),
            checked_this_step: false,
            found_inf: false,
        }
    }
}

impl GradScaler {
    /// Creates a new `GradScaler` after validating all scaling hyperparameters.
    pub fn new(config: GradScalerConfig) -> FireResult<Self> {
        if !config.init_scale.is_finite() || config.init_scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler: init_scale must be finite and > 0.0, got {}",
                config.init_scale
            )));
        }
        if !config.growth_factor.is_finite() || config.growth_factor <= 1.0 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler: growth_factor must be finite and > 1.0, got {}",
                config.growth_factor
            )));
        }
        if !config.backoff_factor.is_finite()
            || config.backoff_factor <= 0.0
            || config.backoff_factor >= 1.0
        {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler: backoff_factor must be in (0.0, 1.0), got {}",
                config.backoff_factor
            )));
        }
        if config.growth_interval < 1 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler: growth_interval must be >= 1, got {}",
                config.growth_interval
            )));
        }

        Ok(Self {
            scale: config.init_scale,
            growth_factor: config.growth_factor,
            backoff_factor: config.backoff_factor,
            growth_interval: config.growth_interval,
            growth_tracker: 0,
            enabled: config.enabled,
            scaled_called: false,
            unscaled_grad_ids: HashSet::new(),
            checked_this_step: false,
            found_inf: false,
        })
    }

    /// Returns `true` if gradient scaling is enabled.
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Returns `true` if any unscaled gradient in the current step contained `Inf` or `NaN`.
    #[inline]
    pub fn is_found_inf(&self) -> bool {
        self.found_inf
    }

    /// Returns the current loss scale factor, or `1.0` when disabled.
    #[inline]
    pub fn get_scale(&self) -> f64 {
        if self.enabled {
            self.scale
        } else {
            1.0
        }
    }

    /// Returns the number of consecutive unskipped steps since the last scale adjustment.
    #[inline]
    pub fn get_growth_tracker(&self) -> usize {
        if self.enabled {
            self.growth_tracker
        } else {
            0
        }
    }

    /// Multiplies `loss` by the current scale factor when enabled, or returns a clone when disabled.
    ///
    /// Promotes `F16`/`BF16` losses to `F32` before scaling so default scales (e.g. `65536.0`)
    /// never overflow `F16`.
    pub fn scale(&mut self, loss: &Tensor) -> FireResult<Tensor> {
        if !self.enabled {
            return Ok(loss.clone());
        }
        validate_float_dtype("GradScaler::scale", loss)?;
        let work_loss = if matches!(loss.dtype(), DType::F16 | DType::BF16) {
            loss.to_dtype(DType::F32)?
        } else {
            loss.clone()
        };
        let shape: &[usize] = if work_loss.rank() == 0 { &[] } else { &[1] };
        let scale_t =
            Tensor::full_with_dtype(shape, self.scale, work_loss.dtype(), work_loss.device())?;
        let scaled = work_loss.mul(&scale_t)?;
        self.scaled_called = true;
        Ok(scaled)
    }

    /// Unscales each parameter's `.grad` in place by `1.0 / scale` (at most once per gradient tensor
    /// per step, supporting multi-optimizer loops) and checks all gradients for `NaN` or `Inf`.
    ///
    /// Returns `Ok(true)` if any non-finite gradient element was found in this step, or `Ok(false)`
    /// otherwise. Requires [`Self::scale`] to have been called earlier in the current step.
    pub fn unscale_grads(&mut self, params: &[Tensor]) -> FireResult<bool> {
        if !self.enabled {
            return Ok(false);
        }
        if !self.scaled_called {
            return Err(FireError::InvalidArgument(
                "GradScaler::unscale_grads() called before scale() in this step".into(),
            ));
        }

        for param in params {
            let Some(g) = param.grad() else {
                continue;
            };
            if self.unscaled_grad_ids.contains(&g.id()) {
                continue;
            }
            validate_float_dtype("GradScaler::unscale_grads", &g)?;
            if !matches!(
                g.dtype(),
                DType::F64 | DType::F32 | DType::F16 | DType::BF16
            ) {
                return Err(FireError::DTypeMismatch(format!(
                    "GradScaler does not support unscaling {} gradients directly",
                    g.dtype()
                )));
            }
        }

        let inv_scale = 1.0_f64 / self.scale;
        let mut local_found_inf = false;

        for param in params {
            let Some(g) = param.grad() else {
                continue;
            };
            if self.unscaled_grad_ids.contains(&g.id()) {
                continue;
            }
            validate_float_dtype("GradScaler::unscale_grads", &g)?;
            if g.device() == Device::Meta || g.numel() == 0 {
                self.unscaled_grad_ids.insert(g.id());
                continue;
            }

            // Native zero-fallback on-device unscale + inf/nan detection on iGPU.
            if g.device() == Device::Igpu
                && matches!(g.dtype(), DType::F32 | DType::F16 | DType::BF16)
            {
                if g.rank() <= 8 {
                    let has_inf = g.storage().with_buffer_mut(|buf| {
                        fire_backend::run_unscale_check_inf_igpu(
                            buf,
                            g.shape(),
                            g.strides(),
                            g.storage_offset(),
                            g.dtype(),
                            inv_scale as f32,
                        )
                    })?;
                    g.storage().bump_version();
                    if has_inf {
                        local_found_inf = true;
                    }
                    self.unscaled_grad_ids.insert(g.id());
                    continue;
                } else if g.is_contiguous() {
                    let flat_shape = Shape::new(&[g.numel()]);
                    let flat_strides = Strides::new(&[1]);
                    let has_inf = g.storage().with_buffer_mut(|buf| {
                        fire_backend::run_unscale_check_inf_igpu(
                            buf,
                            &flat_shape,
                            &flat_strides,
                            g.storage_offset(),
                            g.dtype(),
                            inv_scale as f32,
                        )
                    })?;
                    g.storage().bump_version();
                    if has_inf {
                        local_found_inf = true;
                    }
                    self.unscaled_grad_ids.insert(g.id());
                    continue;
                }
            }

            crate::record_host_fallback(g.device());
            let dtype = g.dtype();
            let vals = g.to_f64_vec()?;
            let mut bytes = Vec::with_capacity(vals.len() * dtype.byte_size());

            for v in vals {
                let u = v * inv_scale;
                let is_finite = match dtype {
                    DType::F64 => {
                        bytes.extend_from_slice(&u.to_le_bytes());
                        u.is_finite()
                    }
                    DType::F32 => {
                        let uf = u as f32;
                        bytes.extend_from_slice(&uf.to_le_bytes());
                        uf.is_finite()
                    }
                    DType::F16 => {
                        let bits = DType::f32_to_f16_bits(u as f32);
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        DType::f16_bits_to_f32(bits).is_finite()
                    }
                    DType::BF16 => {
                        let bits = DType::f32_to_bf16_bits(u as f32);
                        bytes.extend_from_slice(&bits.to_le_bytes());
                        DType::bf16_bits_to_f32(bits).is_finite()
                    }
                    other => {
                        return Err(FireError::DTypeMismatch(format!(
                            "GradScaler does not support unscaling {other} gradients directly"
                        )));
                    }
                };
                if !is_finite {
                    local_found_inf = true;
                }
            }

            let unscaled_t = Tensor::from_bytes(&bytes, g.dims(), dtype, g.device())?;
            g.copy_(&unscaled_t)?;
            self.unscaled_grad_ids.insert(g.id());
        }

        self.found_inf |= local_found_inf;
        self.checked_this_step = true;
        Ok(self.found_inf)
    }

    /// Unscales gradients if not already unscaled and runs `step_fn` only when all gradients are
    /// finite.
    ///
    /// Returns `Ok(true)` if `step_fn` executed and `Ok(false)` if it was skipped due to
    /// `Inf`/`NaN` gradients. When disabled, runs `step_fn` unconditionally and returns `Ok(true)`.
    pub fn step_with<F>(&mut self, params: &[Tensor], step_fn: F) -> FireResult<bool>
    where
        F: FnOnce() -> FireResult<()>,
    {
        if !self.enabled {
            step_fn()?;
            return Ok(true);
        }
        if !self.scaled_called {
            return Err(FireError::InvalidArgument(
                "GradScaler::step_with() called before scale() in this step".into(),
            ));
        }

        let found_inf = self.unscale_grads(params)?;
        if found_inf {
            return Ok(false);
        }
        step_fn()?;
        Ok(true)
    }

    /// Updates the dynamic loss scale factor for the next iteration and resets per-step state.
    pub fn update(&mut self) {
        let _ = self.update_with_scale(None);
    }

    /// Updates the dynamic loss scale factor, optionally overriding it with an explicit `new_scale`
    /// (validated to be finite and `> 0.0`), and resets per-step state.
    ///
    /// Matches PyTorch `GradScaler.update()`: when no inf/nan checks ran this step
    /// (`!checked_this_step`), the scale and `growth_tracker` remain unchanged.
    pub fn update_with_scale(&mut self, new_scale: Option<f64>) -> FireResult<()> {
        if let Some(s) = new_scale {
            if !s.is_finite() || s <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "GradScaler::update_with_scale: new_scale must be finite and > 0.0, got {s}"
                )));
            }
        }
        if !self.enabled {
            self.unscaled_grad_ids.clear();
            self.checked_this_step = false;
            self.found_inf = false;
            self.scaled_called = false;
            return Ok(());
        }

        if let Some(s) = new_scale {
            self.scale = s;
        } else if self.checked_this_step {
            if self.found_inf {
                self.scale *= self.backoff_factor;
                self.growth_tracker = 0;
            } else {
                self.growth_tracker += 1;
                if self.growth_tracker >= self.growth_interval {
                    self.scale *= self.growth_factor;
                    self.growth_tracker = 0;
                }
            }
        }

        self.unscaled_grad_ids.clear();
        self.checked_this_step = false;
        self.found_inf = false;
        self.scaled_called = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grad_scaler_unscale_rejects_fp8_grads_without_panic() -> FireResult<()> {
        for fp8_dt in [DType::F8E4M3Fn, DType::F8E5M2] {
            let mut scaler = GradScaler::new(GradScalerConfig {
                init_scale: 8.0,
                ..Default::default()
            })?;
            let loss = Tensor::from_f32(&[1.0], &[], Device::Cpu)?;
            let _ = scaler.scale(&loss)?;

            let p_ok = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
            p_ok.set_grad(Some(Tensor::from_f32(&[8.0, 16.0], &[2], Device::Cpu)?));

            let p_fp8 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
            let g_fp8 = Tensor::from_f32(&[4.0, 8.0], &[2], Device::Cpu)?.to_dtype(fp8_dt)?;
            p_fp8.set_grad(Some(g_fp8));

            let err = scaler
                .unscale_grads(&[p_ok.clone(), p_fp8])
                .expect_err("expected DTypeMismatch for FP8 grad");
            assert!(matches!(err, FireError::DTypeMismatch(_)));
            // Pre-validation must not have mutated `p_ok`'s gradient.
            assert_eq!(
                p_ok.grad().expect("p_ok grad").to_f32_vec()?,
                vec![8.0, 16.0]
            );
        }
        Ok(())
    }
}
