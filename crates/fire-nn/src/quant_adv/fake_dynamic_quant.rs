//! Differentiable `FakeQuantize` QAT/PTQ module and `DynamicQuantizedLinear` layer.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::RwLock;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::observers::{
    validate_observer_config, HistogramObserver, MinMaxObserver, MovingAverageMinMaxObserver,
    PerChannelMinMaxObserver, QScheme,
};
use crate::linear::Linear;
use crate::module::{convert_tensor, LoadStateDictReport, Module};
use crate::quant::Int8Linear;

/// Polymorphic observer backend held inside [`FakeQuantize`].
#[derive(Debug, Clone)]
pub enum Observer {
    MinMax(MinMaxObserver),
    MovingAverageMinMax(MovingAverageMinMaxObserver),
    PerChannelMinMax(PerChannelMinMaxObserver),
    Histogram(HistogramObserver),
}

impl Observer {
    pub fn qscheme(&self) -> QScheme {
        match self {
            Self::MinMax(o) => o.qscheme(),
            Self::MovingAverageMinMax(o) => o.qscheme(),
            Self::PerChannelMinMax(o) => o.qscheme(),
            Self::Histogram(o) => o.qscheme(),
        }
    }

    pub fn quant_min(&self) -> i32 {
        match self {
            Self::MinMax(o) => o.quant_min(),
            Self::MovingAverageMinMax(o) => o.quant_min(),
            Self::PerChannelMinMax(o) => o.quant_min(),
            Self::Histogram(o) => o.quant_min(),
        }
    }

    pub fn quant_max(&self) -> i32 {
        match self {
            Self::MinMax(o) => o.quant_max(),
            Self::MovingAverageMinMax(o) => o.quant_max(),
            Self::PerChannelMinMax(o) => o.quant_max(),
            Self::Histogram(o) => o.quant_max(),
        }
    }

    pub fn ch_axis(&self) -> usize {
        match self {
            Self::PerChannelMinMax(o) => o.ch_axis(),
            Self::MinMax(_) | Self::MovingAverageMinMax(_) | Self::Histogram(_) => 0,
        }
    }

    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        match self {
            Self::MinMax(o) => o.observe(x),
            Self::MovingAverageMinMax(o) => o.observe(x),
            Self::PerChannelMinMax(o) => o.observe(x),
            Self::Histogram(o) => o.observe(x),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::MinMax(o) => o.reset(),
            Self::MovingAverageMinMax(o) => o.reset(),
            Self::PerChannelMinMax(o) => o.reset(),
            Self::Histogram(o) => o.reset(),
        }
    }
}

#[derive(Debug, Clone)]
struct FakeQuantState {
    observer: Observer,
    scale: f64,
    zero_point: i32,
    scale_buf: Tensor,
    zero_point_buf: Tensor,
    per_channel_initialized: bool,
    scale_buf_version: usize,
    zp_buf_version: usize,
}

impl FakeQuantState {
    fn sync_scalar_to_buffers(&mut self) -> FireResult<()> {
        no_grad(|| -> FireResult<()> {
            let s_src = Tensor::full_with_dtype(
                &[1],
                self.scale,
                self.scale_buf.dtype(),
                self.scale_buf.device(),
            )?;
            self.scale_buf.copy_(&s_src)?;
            let z_src = Tensor::full_i64(
                &[1],
                i64::from(self.zero_point),
                self.zero_point_buf.dtype(),
                self.zero_point_buf.device(),
            )?;
            self.zero_point_buf.copy_(&z_src)?;
            self.scale_buf_version = self.scale_buf.storage_version();
            self.zp_buf_version = self.zero_point_buf.storage_version();
            Ok(())
        })
    }

    fn sync_scalar_from_buffers_if_mutated(&mut self) -> FireResult<()> {
        let cur_s_ver = self.scale_buf.storage_version();
        let cur_z_ver = self.zero_point_buf.storage_version();
        if cur_s_ver != self.scale_buf_version {
            if self.scale_buf.device() != Device::Meta && self.scale_buf.numel() > 0 {
                let vals = self.scale_buf.to_f64_vec()?;
                if let Some(&v) = vals.first() {
                    self.scale = v;
                }
            }
            self.scale_buf_version = cur_s_ver;
        }
        if cur_z_ver != self.zp_buf_version {
            if self.zero_point_buf.device() != Device::Meta && self.zero_point_buf.numel() > 0 {
                let z_i32 = if self.zero_point_buf.dtype() == DType::I32 {
                    self.zero_point_buf.clone()
                } else {
                    self.zero_point_buf.to_dtype(DType::I32)?
                };
                let vals = z_i32.to_i32_vec()?;
                if let Some(&v) = vals.first() {
                    self.zero_point = v;
                }
            }
            self.zp_buf_version = cur_z_ver;
        }
        Ok(())
    }

    fn update_per_channel_buffers(&mut self, scale: Tensor, zero_point: Tensor) -> FireResult<()> {
        let s_det = scale.detach();
        let z_det = zero_point.detach();
        no_grad(|| -> FireResult<()> {
            if self.per_channel_initialized
                && self.scale_buf.shape() == s_det.shape()
                && self.scale_buf.device() == s_det.device()
                && self.zero_point_buf.shape() == z_det.shape()
                && self.zero_point_buf.device() == z_det.device()
            {
                let s_aligned = if s_det.dtype() == self.scale_buf.dtype() {
                    s_det
                } else {
                    s_det.to_dtype(self.scale_buf.dtype())?
                };
                let z_aligned = if z_det.dtype() == self.zero_point_buf.dtype() {
                    z_det
                } else {
                    z_det.to_dtype(self.zero_point_buf.dtype())?
                };
                self.scale_buf.copy_(&s_aligned)?;
                self.zero_point_buf.copy_(&z_aligned)?;
            } else {
                self.scale_buf = s_det.clone_tensor()?;
                self.zero_point_buf = z_det.clone_tensor()?;
            }
            Ok(())
        })?;
        self.per_channel_initialized = true;
        self.scale_buf_version = self.scale_buf.storage_version();
        self.zp_buf_version = self.zero_point_buf.storage_version();
        Ok(())
    }

    #[inline]
    fn is_per_channel_ready(&self) -> bool {
        self.per_channel_initialized
            || self.scale_buf.storage_version() != self.scale_buf_version
            || self.zero_point_buf.storage_version() != self.zp_buf_version
    }
}

/// Differentiable fake-quantization module supporting PTQ calibration and QAT Straight-Through
/// Estimator (STE) gradients across per-tensor and per-channel quantization schemes.
pub struct FakeQuantize {
    pub observer_enabled: bool,
    pub fake_quant_enabled: bool,
    pub per_channel: bool,
    pub ch_axis: usize,
    pub quant_min: i32,
    pub quant_max: i32,
    pub qscheme: QScheme,
    training: bool,
    state: RwLock<FakeQuantState>,
}

impl FakeQuantize {
    /// Creates a per-tensor `FakeQuantize` module backed by a [`MinMaxObserver`].
    pub fn new_per_tensor(
        qscheme: QScheme,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        if qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_per_tensor expects per-tensor QScheme, got {qscheme:?}"
            )));
        }
        let obs = MinMaxObserver::new(quant_min, quant_max, qscheme.is_symmetric(), eps)?;
        Self::from_observer(Observer::MinMax(obs))
    }

    /// Creates a per-tensor `FakeQuantize` module backed by a [`MovingAverageMinMaxObserver`].
    pub fn new_moving_average(
        qscheme: QScheme,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
        averaging_constant: f64,
    ) -> FireResult<Self> {
        if qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_moving_average expects per-tensor QScheme, got {qscheme:?}"
            )));
        }
        let obs = MovingAverageMinMaxObserver::new(
            quant_min,
            quant_max,
            qscheme.is_symmetric(),
            eps,
            averaging_constant,
        )?;
        Self::from_observer(Observer::MovingAverageMinMax(obs))
    }

    /// Creates a per-tensor `FakeQuantize` module backed by a [`HistogramObserver`].
    pub fn new_histogram(
        qscheme: QScheme,
        quant_min: i32,
        quant_max: i32,
        bins: usize,
        eps: f64,
    ) -> FireResult<Self> {
        if qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_histogram expects per-tensor QScheme, got {qscheme:?}"
            )));
        }
        let obs = HistogramObserver::new(bins, quant_min, quant_max, qscheme.is_symmetric(), eps)?;
        Self::from_observer(Observer::Histogram(obs))
    }

    /// Creates a per-channel `FakeQuantize` module backed by a [`PerChannelMinMaxObserver`].
    pub fn new_per_channel(
        qscheme: QScheme,
        ch_axis: usize,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        if !qscheme.is_per_channel() {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize::new_per_channel expects per-channel QScheme, got {qscheme:?}"
            )));
        }
        let obs = PerChannelMinMaxObserver::new(
            ch_axis,
            quant_min,
            quant_max,
            qscheme.is_symmetric(),
            eps,
        )?;
        Self::from_observer(Observer::PerChannelMinMax(obs))
    }

    /// Wraps any configured [`Observer`] in a `FakeQuantize` module with observer and fake-quant
    /// both initially enabled.
    pub fn from_observer(observer: Observer) -> FireResult<Self> {
        let qscheme = observer.qscheme();
        let quant_min = observer.quant_min();
        let quant_max = observer.quant_max();
        let per_channel = qscheme.is_per_channel();
        let ch_axis = observer.ch_axis();
        let init_zp = 0_i32.clamp(quant_min, quant_max);
        let scale_buf = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
        let zero_point_buf = Tensor::from_i32(&[init_zp], &[1], Device::Cpu)?;
        let scale_buf_version = scale_buf.storage_version();
        let zp_buf_version = zero_point_buf.storage_version();
        Ok(Self {
            observer_enabled: true,
            fake_quant_enabled: true,
            per_channel,
            ch_axis,
            quant_min,
            quant_max,
            qscheme,
            training: true,
            state: RwLock::new(FakeQuantState {
                observer,
                scale: 1.0,
                zero_point: init_zp,
                scale_buf,
                zero_point_buf,
                per_channel_initialized: false,
                scale_buf_version,
                zp_buf_version,
            }),
        })
    }

    pub fn enable_observer(&mut self) {
        self.observer_enabled = true;
    }

    pub fn disable_observer(&mut self) {
        self.observer_enabled = false;
    }

    pub fn enable_fake_quant(&mut self) {
        self.fake_quant_enabled = true;
    }

    pub fn disable_fake_quant(&mut self) {
        self.fake_quant_enabled = false;
    }

    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    pub fn eval(&mut self) {
        self.training = false;
    }

    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Overrides the cached per-tensor `(scale, zero_point)`.
    pub fn set_qparams_per_tensor(&self, scale: f64, zero_point: i32) -> FireResult<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "FakeQuantize scale ({scale}) must be finite and > 0"
            )));
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.scale = scale;
        st.zero_point = zero_point;
        st.sync_scalar_to_buffers()?;
        Ok(())
    }

    /// Overrides the cached per-channel `(scale [C], zero_point [C])` tensors.
    pub fn set_qparams_per_channel(&self, scale: Tensor, zero_point: Tensor) -> FireResult<()> {
        if scale.rank() != 1 || zero_point.rank() != 1 || scale.dims() != zero_point.dims() {
            return Err(FireError::ShapeMismatch(format!(
                "FakeQuantize per-channel scale {} and zero_point {} must be matching 1D tensors",
                scale.shape(),
                zero_point.shape()
            )));
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.update_per_channel_buffers(scale, zero_point)?;
        Ok(())
    }

    /// Returns cached scalar `(scale, zero_point)` for per-tensor mode.
    pub fn qparams_per_tensor(&self) -> (f64, i32) {
        {
            let st = self.state.read().unwrap_or_else(|e| e.into_inner());
            if st.scale_buf.storage_version() == st.scale_buf_version
                && st.zero_point_buf.storage_version() == st.zp_buf_version
            {
                return (st.scale, st.zero_point);
            }
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let _ = st.sync_scalar_from_buffers_if_mutated();
        (st.scale, st.zero_point)
    }

    /// Returns cached `(scale, zero_point)` tensors for per-channel mode, if initialized.
    pub fn qparams_per_channel(&self) -> Option<(Tensor, Tensor)> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        if st.is_per_channel_ready() {
            Some((st.scale_buf.clone(), st.zero_point_buf.clone()))
        } else {
            None
        }
    }

    /// Resets the internal observer and restores cached qparams to defaults.
    pub fn reset_observer(&self) {
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        st.observer.reset();
        st.scale = 1.0;
        st.zero_point = 0_i32.clamp(self.quant_min, self.quant_max);
        if self.per_channel {
            st.per_channel_initialized = false;
            let dev = st.scale_buf.device();
            let dt = st.scale_buf.dtype();
            if let Ok((s, z)) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
                let s = Tensor::full_with_dtype(&[1], 1.0, dt, dev)?;
                let z = Tensor::full_i64(&[1], i64::from(st.zero_point), DType::I32, dev)?;
                Ok((s, z))
            }) {
                st.scale_buf = s;
                st.zero_point_buf = z;
                st.scale_buf_version = st.scale_buf.storage_version();
                st.zp_buf_version = st.zero_point_buf.storage_version();
            }
        } else {
            let _ = st.sync_scalar_to_buffers();
        }
    }

    /// Observes `x` (when `observer_enabled`) and applies differentiable fake quantization
    /// (when `fake_quant_enabled`). Safe to call via `&self` or `&mut self` and via `Module`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if self.observer_enabled {
            let x_det = x.detach();
            no_grad(|| -> FireResult<()> {
                let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                st.observer.observe(&x_det)?;
                match &st.observer {
                    Observer::MinMax(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.scale = s;
                        st.zero_point = z;
                        st.sync_scalar_to_buffers()?;
                    }
                    Observer::MovingAverageMinMax(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.scale = s;
                        st.zero_point = z;
                        st.sync_scalar_to_buffers()?;
                    }
                    Observer::Histogram(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.scale = s;
                        st.zero_point = z;
                        st.sync_scalar_to_buffers()?;
                    }
                    Observer::PerChannelMinMax(o) => {
                        let (s, z) = o.calculate_qparams()?;
                        st.update_per_channel_buffers(s, z)?;
                    }
                }
                Ok(())
            })?;
        }

        if !self.fake_quant_enabled {
            return Ok(x.clone());
        }

        if self.per_channel {
            let (scale_t, zp_t) = {
                let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                if st.is_per_channel_ready() {
                    (st.scale_buf.clone(), st.zero_point_buf.clone())
                } else {
                    return Err(FireError::InvalidArgument(
                        "Per-channel FakeQuantize has no calibrated scale/zero_point; observe a tensor or call set_qparams_per_channel first".into(),
                    ));
                }
            };
            let scale_dev = if scale_t.device() == x.device() {
                scale_t
            } else {
                convert_tensor(&scale_t, Some(x.device()), None, false)?
            };
            let zp_dev = if zp_t.device() == x.device() {
                zp_t
            } else {
                convert_tensor(&zp_t, Some(x.device()), None, false)?
            };
            x.fake_quantize_per_channel_affine(
                &scale_dev,
                &zp_dev,
                self.ch_axis as isize,
                self.quant_min,
                self.quant_max,
            )
        } else {
            let (scale, zp) = {
                let need_sync = {
                    let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                    st.scale_buf.storage_version() != st.scale_buf_version
                        || st.zero_point_buf.storage_version() != st.zp_buf_version
                };
                if need_sync {
                    let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
                    st.sync_scalar_from_buffers_if_mutated()?;
                    (st.scale, st.zero_point)
                } else {
                    let st = self.state.read().unwrap_or_else(|e| e.into_inner());
                    (st.scale, st.zero_point)
                }
            };
            x.fake_quantize_per_tensor_affine(scale, zp, self.quant_min, self.quant_max)
        }
    }
}

impl Clone for FakeQuantize {
    fn clone(&self) -> Self {
        let st = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let scale_buf = no_grad(|| guard.scale_buf.clone_tensor())
                .unwrap_or_else(|_| guard.scale_buf.clone());
            let zero_point_buf = no_grad(|| guard.zero_point_buf.clone_tensor())
                .unwrap_or_else(|_| guard.zero_point_buf.clone());
            let scale_buf_version = if guard.scale_buf.storage_version() == guard.scale_buf_version
            {
                scale_buf.storage_version()
            } else {
                scale_buf.storage_version().wrapping_sub(1)
            };
            let zp_buf_version = if guard.zero_point_buf.storage_version() == guard.zp_buf_version {
                zero_point_buf.storage_version()
            } else {
                zero_point_buf.storage_version().wrapping_sub(1)
            };
            FakeQuantState {
                observer: guard.observer.clone(),
                scale: guard.scale,
                zero_point: guard.zero_point,
                scale_buf,
                zero_point_buf,
                per_channel_initialized: guard.per_channel_initialized,
                scale_buf_version,
                zp_buf_version,
            }
        };
        Self {
            observer_enabled: self.observer_enabled,
            fake_quant_enabled: self.fake_quant_enabled,
            per_channel: self.per_channel,
            ch_axis: self.ch_axis,
            quant_min: self.quant_min,
            quant_max: self.quant_max,
            qscheme: self.qscheme,
            training: self.training,
            state: RwLock::new(st),
        }
    }
}

impl fmt::Debug for FakeQuantize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("FakeQuantize")
            .field("qscheme", &self.qscheme)
            .field("quant_min", &self.quant_min)
            .field("quant_max", &self.quant_max)
            .field("observer_enabled", &self.observer_enabled)
            .field("fake_quant_enabled", &self.fake_quant_enabled)
            .field("per_channel", &self.per_channel)
            .field("ch_axis", &self.ch_axis)
            .field("scale", &st.scale)
            .field("zero_point", &st.zero_point)
            .finish()
    }
}

impl Module for FakeQuantize {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FakeQuantize::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let st = self.state.read().unwrap_or_else(|e| e.into_inner());
        vec![
            ("scale".to_string(), st.scale_buf.clone()),
            ("zero_point".to_string(), st.zero_point_buf.clone()),
        ]
    }

    fn load_state_dict(
        &mut self,
        state: &BTreeMap<String, Tensor>,
        strict: bool,
    ) -> FireResult<LoadStateDictReport> {
        let mut missing_keys = Vec::new();
        for key in ["scale", "zero_point"] {
            if !state.contains_key(key) {
                missing_keys.push(key.to_string());
            }
        }
        let mut unexpected_keys = Vec::new();
        for key in state.keys() {
            if key != "scale" && key != "zero_point" {
                unexpected_keys.push(key.clone());
            }
        }
        if strict && (!missing_keys.is_empty() || !unexpected_keys.is_empty()) {
            return Err(FireError::InvalidArgument(format!(
                "load_state_dict(strict=true) failed: missing_keys={missing_keys:?}, unexpected_keys={unexpected_keys:?}"
            )));
        }

        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        let src_scale = state.get("scale");
        let src_zp = state.get("zero_point");

        if let Some(s) = src_scale {
            if !s.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "load_state_dict: key 'scale' must be floating-point, got {}",
                    s.dtype()
                )));
            }
            if s.device() == Device::Meta && st.scale_buf.device() != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "load_state_dict: cannot copy Meta tensor for key 'scale' into materialized {} tensor",
                    st.scale_buf.device()
                )));
            }
        }
        if let Some(z) = src_zp {
            if z.device() == Device::Meta && st.zero_point_buf.device() != Device::Meta {
                return Err(FireError::InvalidArgument(format!(
                    "load_state_dict: cannot copy Meta tensor for key 'zero_point' into materialized {} tensor",
                    st.zero_point_buf.device()
                )));
            }
        }

        if self.per_channel {
            if let Some(s) = src_scale {
                if s.rank() != 1 || s.dims()[0] == 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: per-channel 'scale' must be non-empty 1D tensor, got {}",
                        s.shape()
                    )));
                }
                if s.device() != Device::Meta {
                    let vals = s.to_f64_vec()?;
                    if vals.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                        return Err(FireError::InvalidArgument(
                            "load_state_dict: FakeQuantize per-channel scale values must be finite and > 0".into(),
                        ));
                    }
                }
            }
            if let Some(z) = src_zp {
                if z.rank() != 1 || z.dims()[0] == 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: per-channel 'zero_point' must be non-empty 1D tensor, got {}",
                        z.shape()
                    )));
                }
            }
            if let (Some(s), Some(z)) = (src_scale, src_zp) {
                if s.dims() != z.dims() {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: per-channel 'scale' {} and 'zero_point' {} shapes must match",
                        s.shape(),
                        z.shape()
                    )));
                }
            } else if st.per_channel_initialized {
                if let Some(s) = src_scale {
                    if s.shape() != st.scale_buf.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "load_state_dict: shape mismatch for key 'scale': expected {}, got {}",
                            st.scale_buf.shape(),
                            s.shape()
                        )));
                    }
                }
                if let Some(z) = src_zp {
                    if z.shape() != st.zero_point_buf.shape() {
                        return Err(FireError::ShapeMismatch(format!(
                            "load_state_dict: shape mismatch for key 'zero_point': expected {}, got {}",
                            st.zero_point_buf.shape(),
                            z.shape()
                        )));
                    }
                }
            }

            let target_dev = st.scale_buf.device();
            let target_scale_dtype = st.scale_buf.dtype();
            let (prepared_scale, prepared_zp) = no_grad(|| -> FireResult<_> {
                let ps = match src_scale {
                    Some(s) if s.device() == target_dev && s.dtype() == target_scale_dtype => {
                        Some(s.detach().clone_tensor()?)
                    }
                    Some(s) => Some(convert_tensor(
                        s,
                        Some(target_dev),
                        Some(target_scale_dtype),
                        false,
                    )?),
                    None => None,
                };
                let pz = match src_zp {
                    Some(z) if z.device() == target_dev && z.dtype() == DType::I32 => {
                        Some(z.detach().clone_tensor()?)
                    }
                    Some(z) => Some(convert_tensor(
                        z,
                        Some(target_dev),
                        Some(DType::I32),
                        false,
                    )?),
                    None => None,
                };
                Ok((ps, pz))
            })?;
            // Keep per-channel scale_buf and zero_point_buf shapes synchronized even on partial
            // non-strict loads onto an uncalibrated module, and commit atomically.
            let companion_zp = if let (Some(ref ps), None) = (&prepared_scale, &prepared_zp) {
                if ps.shape() != st.zero_point_buf.shape() {
                    Some(Tensor::zeros(ps.dims(), DType::I32, target_dev)?)
                } else {
                    None
                }
            } else {
                None
            };
            let companion_scale = if let (None, Some(ref pz)) = (&prepared_scale, &prepared_zp) {
                if pz.shape() != st.scale_buf.shape() {
                    Some(Tensor::ones(pz.dims(), target_scale_dtype, target_dev)?)
                } else {
                    None
                }
            } else {
                None
            };
            no_grad(|| -> FireResult<()> {
                if let Some(ps) = prepared_scale {
                    if st.scale_buf.shape() == ps.shape() {
                        st.scale_buf.copy_(&ps)?;
                    } else {
                        st.scale_buf = ps;
                    }
                    st.scale_buf_version = st.scale_buf.storage_version();
                } else if let Some(cs) = companion_scale {
                    st.scale_buf = cs;
                    st.scale_buf_version = st.scale_buf.storage_version();
                }
                if let Some(pz) = prepared_zp {
                    if st.zero_point_buf.shape() == pz.shape() {
                        st.zero_point_buf.copy_(&pz)?;
                    } else {
                        st.zero_point_buf = pz;
                    }
                    st.zp_buf_version = st.zero_point_buf.storage_version();
                } else if let Some(cz) = companion_zp {
                    st.zero_point_buf = cz;
                    st.zp_buf_version = st.zero_point_buf.storage_version();
                }
                Ok(())
            })?;
            if src_scale.is_some() && src_zp.is_some() {
                st.per_channel_initialized = true;
            }
        } else {
            if let Some(s) = src_scale {
                if s.shape() != st.scale_buf.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: shape mismatch for key 'scale': expected {}, got {}",
                        st.scale_buf.shape(),
                        s.shape()
                    )));
                }
            }
            if let Some(z) = src_zp {
                if z.shape() != st.zero_point_buf.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "load_state_dict: shape mismatch for key 'zero_point': expected {}, got {}",
                        st.zero_point_buf.shape(),
                        z.shape()
                    )));
                }
            }

            let parsed_scale = if let Some(s) = src_scale {
                if s.device() != Device::Meta {
                    let vals = s.to_f64_vec()?;
                    let v = vals.first().copied().ok_or_else(|| {
                        FireError::ShapeMismatch("load_state_dict: empty 'scale' tensor".into())
                    })?;
                    if !v.is_finite() || v <= 0.0 {
                        return Err(FireError::InvalidArgument(format!(
                            "load_state_dict: FakeQuantize scale ({v}) must be finite and > 0"
                        )));
                    }
                    Some(v)
                } else {
                    None
                }
            } else {
                None
            };

            let parsed_zp = if let Some(z) = src_zp {
                if z.device() != Device::Meta {
                    let z_i32 = if z.dtype() == DType::I32 {
                        z.clone()
                    } else {
                        z.to_dtype(DType::I32)?
                    };
                    let vals = z_i32.to_i32_vec()?;
                    let v = vals.first().copied().ok_or_else(|| {
                        FireError::ShapeMismatch(
                            "load_state_dict: empty 'zero_point' tensor".into(),
                        )
                    })?;
                    Some(v)
                } else {
                    None
                }
            } else {
                None
            };

            no_grad(|| -> FireResult<()> {
                if let Some(s) = src_scale {
                    st.scale_buf.copy_(s)?;
                    st.scale_buf_version = st.scale_buf.storage_version();
                }
                if let Some(z) = src_zp {
                    st.zero_point_buf.copy_(z)?;
                    st.zp_buf_version = st.zero_point_buf.storage_version();
                }
                Ok(())
            })?;
            if let Some(v) = parsed_scale {
                st.scale = v;
            }
            if let Some(v) = parsed_zp {
                st.zero_point = v;
            }
        }

        Ok(LoadStateDictReport {
            missing_keys,
            unexpected_keys,
        })
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        if let Some(dt) = dtype {
            if !dt.is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "FakeQuantize::to_device_dtype requires floating-point dtype, got {dt}"
                )));
            }
        }
        let mut st = self.state.write().unwrap_or_else(|e| e.into_inner());
        if !self.per_channel {
            st.sync_scalar_from_buffers_if_mutated()?;
        }
        let new_scale = convert_tensor(&st.scale_buf, device, dtype, false)?;
        let new_zp = convert_tensor(&st.zero_point_buf, device, None, false)?;
        st.scale_buf = new_scale;
        st.zero_point_buf = new_zp;
        st.scale_buf_version = st.scale_buf.storage_version();
        st.zp_buf_version = st.zero_point_buf.storage_version();
        if let Some(dev) = device {
            if let Observer::PerChannelMinMax(ref mut obs) = st.observer {
                obs.device = dev;
            }
        }
        Ok(())
    }
}

/// Dynamic post-training quantized linear layer matching `torch.ao.nn.quantized.dynamic.Linear`.
///
/// Weights are pre-quantized once into per-channel Int8 ([`Int8Linear`]); on every forward pass,
/// input activations are dynamically observed (`min`/`max`), fake-quantized to 8-bit integer grid,
/// and projected through the quantized weights.
#[derive(Debug, Clone)]
pub struct DynamicQuantizedLinear {
    weight_q: Int8Linear,
    symmetric_activations: bool,
    quant_min: i32,
    quant_max: i32,
    eps: f64,
}

impl DynamicQuantizedLinear {
    /// Quantizes `linear` into a `DynamicQuantizedLinear` using asymmetric `quint8` (`[0, 255]`)
    /// dynamic activation quantization and per-channel symmetric `Int8` weights.
    pub fn from_linear(linear: &Linear) -> FireResult<Self> {
        Self::from_linear_with_config(linear, false, 0, 255, 1e-7)
    }

    /// Quantizes `linear` with explicit dynamic activation quantization range and symmetry.
    pub fn from_linear_with_config(
        linear: &Linear,
        symmetric_activations: bool,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("DynamicQuantizedLinear", quant_min, quant_max, eps)?;
        let weight_q = Int8Linear::quantize_from_linear(linear)?;
        Ok(Self {
            weight_q,
            symmetric_activations,
            quant_min,
            quant_max,
            eps,
        })
    }

    /// Wraps a pre-quantized [`Int8Linear`] layer with dynamic activation quantization settings.
    pub fn from_int8_linear(
        weight_q: Int8Linear,
        symmetric_activations: bool,
        quant_min: i32,
        quant_max: i32,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("DynamicQuantizedLinear", quant_min, quant_max, eps)?;
        Ok(Self {
            weight_q,
            symmetric_activations,
            quant_min,
            quant_max,
            eps,
        })
    }

    #[inline]
    pub fn inner(&self) -> &Int8Linear {
        &self.weight_q
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.weight_q.weight_q().dims()[1]
    }

    #[inline]
    pub fn out_features(&self) -> usize {
        self.weight_q.weight_q().dims()[0]
    }

    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weight_q.weight_bytes()
    }

    /// Dynamically observes activation range, fake-quantizes `x` to 8-bit grid, and runs Int8 linear.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.device() == Device::Meta {
            return self.weight_q.forward(x);
        }
        let mut obs = MinMaxObserver::new(
            self.quant_min,
            self.quant_max,
            self.symmetric_activations,
            self.eps,
        )?;
        obs.observe(&x.detach())?;
        let (scale, zp) = obs.calculate_qparams()?;
        let x_fq = x.fake_quantize_per_tensor_affine(scale, zp, self.quant_min, self.quant_max)?;
        self.weight_q.forward(&x_fq)
    }

    /// Moves quantized weights, scales, and optional bias to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        Ok(Self {
            weight_q: self.weight_q.to_device(dev)?,
            symmetric_activations: self.symmetric_activations,
            quant_min: self.quant_min,
            quant_max: self.quant_max,
            eps: self.eps,
        })
    }
}

impl Module for DynamicQuantizedLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        DynamicQuantizedLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.weight_q.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.weight_q.named_parameters()
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("w_q".to_string(), self.weight_q.weight_q().clone()),
            ("scales".to_string(), self.weight_q.scales().clone()),
        ]
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_q.to_device_dtype(device, dtype)
    }
}
