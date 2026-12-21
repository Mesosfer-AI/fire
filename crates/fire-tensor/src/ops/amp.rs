//! Automatic Mixed Precision (AMP) thread-local `autocast` context and dynamic `GradScaler`
//! matching PyTorch `torch.amp.autocast_mode` and `torch.amp.GradScaler`.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{RwLockReadGuard, RwLockWriteGuard};

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::ops::validate_float_dtype;
use crate::storage::Storage;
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
    grad_scale: f64,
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
            grad_scale: 1.0,
        }
    }
}

enum UnscaleLockEntry<'a> {
    Write(&'a Storage),
    Read(&'a Storage),
}

enum LockedCudaUnscale<'a> {
    Mut {
        guard: RwLockWriteGuard<'a, StorageBuffer>,
        offset: usize,
        numel: usize,
        dtype: DType,
    },
    Ref {
        storage_id: u64,
        offset: usize,
        numel: usize,
        dtype: DType,
    },
}

struct CudaUnscaleWork {
    orig: Tensor,
    work: Tensor,
    needs_copy_back: bool,
    read_only: bool,
}

struct CoalescedCudaSpan<'a> {
    storage_id: u64,
    storage: &'a Storage,
    offset: usize,
    numel: usize,
    dtype: DType,
    read_only: bool,
}

#[inline]
fn tensor_byte_range(t: &Tensor) -> Option<(usize, usize)> {
    if t.numel() == 0 {
        return None;
    }
    let elem_bytes = t.dtype().byte_size();
    let off = t.storage_offset();
    let max_elem_off = t
        .dims()
        .iter()
        .zip(t.strides().as_slice().iter())
        .fold(0usize, |acc, (&d, &s)| {
            acc.saturating_add((d - 1).saturating_mul(s))
        });
    let byte_start = off.saturating_mul(elem_bytes);
    let byte_end = off
        .saturating_add(max_elem_off)
        .saturating_add(1)
        .saturating_mul(elem_bytes);
    Some((byte_start, byte_end))
}

#[inline]
fn byte_ranges_overlap(ranges: &[(usize, usize)], range: (usize, usize)) -> bool {
    ranges.iter().any(|&(a0, a1)| a0 < range.1 && range.0 < a1)
}

fn try_merge_cuda_span(
    last: &mut CoalescedCudaSpan<'_>,
    storage_id: u64,
    read_only: bool,
    dtype: DType,
    offset: usize,
    numel: usize,
) -> bool {
    if last.storage_id != storage_id || last.read_only != read_only || last.dtype != dtype {
        return false;
    }
    let Some(last_end) = last.offset.checked_add(last.numel) else {
        return false;
    };
    if !read_only {
        if last_end == offset {
            if let Some(merged_numel) = last.numel.checked_add(numel) {
                last.numel = merged_numel;
                return true;
            }
        }
        return false;
    }
    if offset <= last_end {
        if let Some(next_end) = offset.checked_add(numel) {
            last.numel = last_end.max(next_end) - last.offset;
            return true;
        }
    }
    false
}

fn plan_cuda_unscale_groups(items: Vec<(Tensor, bool)>) -> Vec<Vec<(Tensor, bool)>> {
    let mut groups: Vec<Vec<(Tensor, bool)>> = Vec::new();
    let mut cur_group: Vec<(Tensor, bool)> = Vec::new();
    let mut write_ranges: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
    let mut read_ranges: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();

    for (g, read_only) in items {
        let sid = g.storage_id();
        let range = tensor_byte_range(&g);
        let conflicts = match range {
            None => false,
            Some(r) => {
                let hits_write = write_ranges
                    .get(&sid)
                    .is_some_and(|rs| byte_ranges_overlap(rs, r));
                if read_only {
                    hits_write
                } else {
                    let hits_read = read_ranges
                        .get(&sid)
                        .is_some_and(|rs| byte_ranges_overlap(rs, r));
                    hits_write || hits_read
                }
            }
        };
        if conflicts && !cur_group.is_empty() {
            groups.push(std::mem::take(&mut cur_group));
            write_ranges.clear();
            read_ranges.clear();
        }
        if let Some(r) = range {
            if read_only {
                read_ranges.entry(sid).or_default().push(r);
            } else {
                write_ranges.entry(sid).or_default().push(r);
            }
        }
        cur_group.push((g, read_only));
    }
    if !cur_group.is_empty() {
        groups.push(cur_group);
    }
    groups
}

fn run_cuda_unscale_group(
    group: &[(Tensor, bool)],
    inv_scale: f32,
    unscaled_grad_ids: &mut HashSet<u64>,
) -> FireResult<bool> {
    if group.is_empty() {
        return Ok(false);
    }

    let mut work_items = Vec::with_capacity(group.len());
    for (orig, read_only) in group {
        if orig.is_contiguous() && (*read_only || !orig.has_internal_overlap()) {
            work_items.push(CudaUnscaleWork {
                orig: orig.clone(),
                work: orig.clone(),
                needs_copy_back: false,
                read_only: *read_only,
            });
        } else {
            let tmp = crate::autograd::no_grad(|| orig.contiguous())?;
            work_items.push(CudaUnscaleWork {
                orig: orig.clone(),
                work: tmp,
                needs_copy_back: !*read_only,
                read_only: *read_only,
            });
        }
    }

    // Coalesce adjacent contiguous views sharing `(storage_id, read_only, dtype)` (e.g. QKV
    // weight gradient slices) into a single mutable span so they execute in one CUDA batch.
    type CudaSpanKey = (u64, bool, u8);
    type CudaSpanEntry<'a> = (&'a Storage, usize, usize, DType);
    let mut grouped: BTreeMap<CudaSpanKey, Vec<CudaSpanEntry<'_>>> = BTreeMap::new();
    for item in &work_items {
        let numel = item.work.numel();
        if numel == 0 {
            continue;
        }
        let storage = item.work.storage();
        let dtype = item.work.dtype();
        grouped
            .entry((storage.storage_id(), item.read_only, dtype as u8))
            .or_default()
            .push((storage, item.work.storage_offset(), numel, dtype));
    }

    let mut spans: Vec<CoalescedCudaSpan<'_>> = Vec::with_capacity(work_items.len());
    for ((storage_id, read_only, _), mut entries) in grouped {
        entries.sort_unstable_by_key(|&(_, off, _, _)| off);
        for (storage, offset, numel, dtype) in entries {
            if spans.last_mut().is_some_and(|last| {
                try_merge_cuda_span(last, storage_id, read_only, dtype, offset, numel)
            }) {
                continue;
            }
            spans.push(CoalescedCudaSpan {
                storage_id,
                storage,
                offset,
                numel,
                dtype,
                read_only,
            });
        }
    }

    // Partition disjoint spans on the same storage that could not be coalesced (e.g. gapped
    // mutable slices or disjoint mutable + read-only views) into borrow-compatible waves.
    let mut waves: Vec<Vec<usize>> = Vec::new();
    let mut wave_locks: Vec<HashMap<u64, bool>> = Vec::new();
    for (idx, span) in spans.iter().enumerate() {
        let placed = wave_locks
            .iter_mut()
            .enumerate()
            .find_map(|(w_idx, locks)| match locks.get(&span.storage_id) {
                None => {
                    locks.insert(span.storage_id, !span.read_only);
                    Some(w_idx)
                }
                Some(&false) if span.read_only => Some(w_idx),
                _ => None,
            });
        match placed {
            Some(w_idx) => waves[w_idx].push(idx),
            None => {
                let mut locks = HashMap::new();
                locks.insert(span.storage_id, !span.read_only);
                wave_locks.push(locks);
                waves.push(vec![idx]);
            }
        }
    }

    let mut group_inf = false;
    for wave in waves {
        let mut lock_entries: BTreeMap<u64, UnscaleLockEntry<'_>> = BTreeMap::new();
        for &span_idx in &wave {
            let span = &spans[span_idx];
            if !span.read_only {
                if lock_entries
                    .insert(span.storage_id, UnscaleLockEntry::Write(span.storage))
                    .is_some()
                {
                    return Err(FireError::BackendError(
                        "Duplicate write storage lock in GradScaler CUDA batch".into(),
                    ));
                }
            } else {
                match lock_entries.get(&span.storage_id) {
                    Some(UnscaleLockEntry::Write(_)) => {
                        return Err(FireError::BackendError(
                            "Read/write storage lock conflict in GradScaler CUDA batch".into(),
                        ));
                    }
                    Some(UnscaleLockEntry::Read(_)) => {}
                    None => {
                        lock_entries.insert(span.storage_id, UnscaleLockEntry::Read(span.storage));
                    }
                }
            }
        }

        let mut write_guards: HashMap<u64, RwLockWriteGuard<'_, StorageBuffer>> = HashMap::new();
        let mut read_guards: HashMap<u64, RwLockReadGuard<'_, StorageBuffer>> = HashMap::new();
        for (sid, entry) in lock_entries {
            match entry {
                UnscaleLockEntry::Write(storage) => {
                    write_guards.insert(sid, storage.lock_buffer_mut()?);
                }
                UnscaleLockEntry::Read(storage) => {
                    read_guards.insert(sid, storage.lock_buffer()?);
                }
            }
        }

        let mut locked = Vec::with_capacity(wave.len());
        for &span_idx in &wave {
            let span = &spans[span_idx];
            if !span.read_only {
                let guard = write_guards.remove(&span.storage_id).ok_or_else(|| {
                    FireError::BackendError("Missing write storage lock in GradScaler batch".into())
                })?;
                locked.push(LockedCudaUnscale::Mut {
                    guard,
                    offset: span.offset,
                    numel: span.numel,
                    dtype: span.dtype,
                });
            } else {
                locked.push(LockedCudaUnscale::Ref {
                    storage_id: span.storage_id,
                    offset: span.offset,
                    numel: span.numel,
                    dtype: span.dtype,
                });
            }
        }

        let mut backend_items = Vec::with_capacity(locked.len());
        for entry in &mut locked {
            match entry {
                LockedCudaUnscale::Mut {
                    guard,
                    offset,
                    numel,
                    dtype,
                } => backend_items.push(fire_backend::UnscaleCudaItem {
                    buf: fire_backend::UnscaleCudaBuf::Mut(guard),
                    offset: *offset,
                    numel: *numel,
                    dtype: *dtype,
                    read_only: false,
                }),
                LockedCudaUnscale::Ref {
                    storage_id,
                    offset,
                    numel,
                    dtype,
                } => {
                    let guard = read_guards.get(storage_id).ok_or_else(|| {
                        FireError::BackendError(
                            "Missing read storage lock in GradScaler batch".into(),
                        )
                    })?;
                    backend_items.push(fire_backend::UnscaleCudaItem {
                        buf: fire_backend::UnscaleCudaBuf::Ref(guard),
                        offset: *offset,
                        numel: *numel,
                        dtype: *dtype,
                        read_only: true,
                    });
                }
            }
        }

        if fire_backend::run_unscale_check_inf_cuda(&mut backend_items, inv_scale)? {
            group_inf = true;
        }
    }

    for item in &work_items {
        if !item.read_only {
            if item.needs_copy_back {
                crate::autograd::no_grad(|| item.orig.copy_(&item.work))?;
            } else {
                item.orig.storage().bump_version();
            }
            unscaled_grad_ids.insert(item.orig.id());
        }
    }
    Ok(group_inf)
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
            grad_scale: 1.0,
        })
    }

    /// Returns the deferred gradient multiplier (`1.0 / scale`) when read-only unscaling succeeded
    /// without overflow in this step, or `1.0` otherwise.
    #[inline]
    pub fn get_grad_scale(&self) -> f64 {
        if self.enabled {
            self.grad_scale
        } else {
            1.0
        }
    }

    /// Exports `(scale, growth_factor, backoff_factor, growth_interval, growth_tracker)`.
    #[inline]
    pub fn get_state(&self) -> (f64, f64, f64, usize, usize) {
        (
            self.scale,
            self.growth_factor,
            self.backoff_factor,
            self.growth_interval,
            self.growth_tracker,
        )
    }

    /// Validates and restores persistent scaler state while resetting per-step transient flags.
    pub fn set_state(
        &mut self,
        scale: f64,
        growth_factor: f64,
        backoff_factor: f64,
        growth_interval: usize,
        growth_tracker: usize,
    ) -> FireResult<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler::set_state: scale must be finite and > 0.0, got {scale}"
            )));
        }
        if !growth_factor.is_finite() || growth_factor <= 1.0 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler::set_state: growth_factor must be finite and > 1.0, got {growth_factor}"
            )));
        }
        if !backoff_factor.is_finite() || backoff_factor <= 0.0 || backoff_factor >= 1.0 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler::set_state: backoff_factor must be in (0.0, 1.0), got {backoff_factor}"
            )));
        }
        if growth_interval < 1 {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler::set_state: growth_interval must be >= 1, got {growth_interval}"
            )));
        }
        if growth_tracker >= growth_interval {
            return Err(FireError::InvalidArgument(format!(
                "GradScaler::set_state: growth_tracker ({growth_tracker}) must be < growth_interval ({growth_interval})"
            )));
        }

        self.scale = scale;
        self.growth_factor = growth_factor;
        self.backoff_factor = backoff_factor;
        self.growth_interval = growth_interval;
        self.growth_tracker = growth_tracker;
        self.unscaled_grad_ids.clear();
        self.checked_this_step = false;
        self.found_inf = false;
        self.scaled_called = false;
        self.grad_scale = 1.0;
        Ok(())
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
        self.unscale_grads_with_flags(params, None, true)
    }

    /// Unscales gradients across `params` with optional per-parameter `read_only_flags` (deferred
    /// unscaling) and configurable `require_scale_called` check.
    ///
    /// When `read_only_flags[i]` is `true`, gradient `i` is checked for `Inf`/`NaN` at target
    /// dtype precision without mutating its buffer; if no overflow is found across the step and
    /// at least one gradient used read-only mode, [`Self::get_grad_scale`] becomes `1.0 / scale`.
    pub fn unscale_grads_with_flags(
        &mut self,
        params: &[Tensor],
        read_only_flags: Option<&[bool]>,
        require_scale_called: bool,
    ) -> FireResult<bool> {
        if let Some(flags) = read_only_flags {
            if flags.len() != params.len() {
                return Err(FireError::InvalidArgument(format!(
                    "GradScaler::unscale_grads_with_flags: read_only_flags len {} != params len {}",
                    flags.len(),
                    params.len()
                )));
            }
        }
        if !self.enabled {
            self.grad_scale = 1.0;
            return Ok(false);
        }
        if require_scale_called && !self.scaled_called {
            return Err(FireError::InvalidArgument(
                "GradScaler::unscale_grads() called before scale() in this step".into(),
            ));
        }

        for (idx, param) in params.iter().enumerate() {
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
            let read_only = read_only_flags.is_some_and(|flags| flags[idx]);
            if !read_only && g.device() != Device::Meta && g.numel() > 0 {
                g.storage().ensure_writable()?;
            }
        }

        let inv_scale = 1.0_f64 / self.scale;
        let mut local_found_inf = false;
        let mut any_read_only = false;
        let mut scheduled_mut_ids: HashSet<u64> = HashSet::new();
        let mut scheduled_ro_ids: HashSet<u64> = HashSet::new();
        let mut cuda_by_ord: BTreeMap<usize, Vec<(Tensor, bool)>> = BTreeMap::new();

        for (idx, param) in params.iter().enumerate() {
            let Some(g) = param.grad() else {
                continue;
            };
            if self.unscaled_grad_ids.contains(&g.id()) || scheduled_mut_ids.contains(&g.id()) {
                continue;
            }
            let read_only = read_only_flags.is_some_and(|flags| flags[idx]);
            if read_only {
                any_read_only = true;
                if !scheduled_ro_ids.insert(g.id()) {
                    continue;
                }
            } else {
                scheduled_mut_ids.insert(g.id());
            }

            if g.device() == Device::Meta || g.numel() == 0 {
                if !read_only {
                    self.unscaled_grad_ids.insert(g.id());
                }
                continue;
            }

            // Native batched zero-fallback CUDA unscale + inf/nan detection.
            if let Device::Cuda(ord) = g.device() {
                if matches!(g.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                    cuda_by_ord.entry(ord).or_default().push((g, read_only));
                    continue;
                }
            }

            // Native zero-fallback on-device unscale + inf/nan detection on iGPU.
            if g.device() == Device::Igpu
                && matches!(g.dtype(), DType::F32 | DType::F16 | DType::BF16)
            {
                if read_only {
                    if g.rank() <= 8 || g.is_contiguous() {
                        let tmp = crate::autograd::no_grad(|| g.clone_tensor())?;
                        let flat_shape = Shape::new(&[tmp.numel()]);
                        let flat_strides = Strides::new(&[1]);
                        let has_inf = tmp.storage().with_buffer_mut(|buf| {
                            fire_backend::run_unscale_check_inf_igpu(
                                buf,
                                &flat_shape,
                                &flat_strides,
                                tmp.storage_offset(),
                                tmp.dtype(),
                                inv_scale as f32,
                            )
                        })?;
                        if has_inf {
                            local_found_inf = true;
                        }
                        continue;
                    }
                } else if g.rank() <= 8 {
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
            let mut bytes = if read_only {
                Vec::new()
            } else {
                Vec::with_capacity(vals.len() * dtype.byte_size())
            };

            for v in vals {
                let u = v * inv_scale;
                let is_finite = match dtype {
                    DType::F64 => {
                        if !read_only {
                            bytes.extend_from_slice(&u.to_le_bytes());
                        }
                        u.is_finite()
                    }
                    DType::F32 => {
                        let uf = u as f32;
                        if !read_only {
                            bytes.extend_from_slice(&uf.to_le_bytes());
                        }
                        uf.is_finite()
                    }
                    DType::F16 => {
                        let bits = DType::f32_to_f16_bits(u as f32);
                        if !read_only {
                            bytes.extend_from_slice(&bits.to_le_bytes());
                        }
                        DType::f16_bits_to_f32(bits).is_finite()
                    }
                    DType::BF16 => {
                        let bits = DType::f32_to_bf16_bits(u as f32);
                        if !read_only {
                            bytes.extend_from_slice(&bits.to_le_bytes());
                        }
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

            if !read_only {
                let unscaled_t = Tensor::from_bytes(&bytes, g.dims(), dtype, g.device())?;
                g.copy_(&unscaled_t)?;
                self.unscaled_grad_ids.insert(g.id());
            }
        }

        for (_ord, items) in cuda_by_ord {
            for group in plan_cuda_unscale_groups(items) {
                if run_cuda_unscale_group(&group, inv_scale as f32, &mut self.unscaled_grad_ids)? {
                    local_found_inf = true;
                }
            }
        }

        self.found_inf |= local_found_inf;
        self.checked_this_step = true;
        self.grad_scale = if !self.found_inf && any_read_only {
            inv_scale
        } else {
            1.0
        };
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
            self.grad_scale = 1.0;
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
        self.grad_scale = 1.0;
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

    #[test]
    fn grad_scaler_get_set_state_validation_and_roundtrip() -> FireResult<()> {
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 128.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 10,
            enabled: true,
        })?;
        assert_eq!(scaler.get_state(), (128.0, 2.0, 0.5, 10, 0));

        scaler.set_state(512.0, 3.0, 0.25, 20, 7)?;
        assert_eq!(scaler.get_state(), (512.0, 3.0, 0.25, 20, 7));
        assert_eq!(scaler.get_scale(), 512.0);
        assert_eq!(scaler.get_growth_tracker(), 7);
        assert_eq!(scaler.get_grad_scale(), 1.0);
        assert!(!scaler.is_found_inf());

        // Invalid values must fail without mutating existing state.
        for bad in [
            (0.0, 2.0, 0.5, 10, 0),
            (-1.0, 2.0, 0.5, 10, 0),
            (f64::NAN, 2.0, 0.5, 10, 0),
            (16.0, 1.0, 0.5, 10, 0),
            (16.0, 2.0, 0.0, 10, 0),
            (16.0, 2.0, 1.0, 10, 0),
            (16.0, 2.0, 0.5, 0, 0),
            (16.0, 2.0, 0.5, 10, 10),
        ] {
            assert!(matches!(
                scaler.set_state(bad.0, bad.1, bad.2, bad.3, bad.4),
                Err(FireError::InvalidArgument(_))
            ));
        }
        assert_eq!(scaler.get_state(), (512.0, 3.0, 0.25, 20, 7));
        Ok(())
    }

    #[test]
    fn grad_scaler_unscale_with_flags_readonly_and_overflow() -> FireResult<()> {
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 8.0,
            ..Default::default()
        })?;
        let p = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        p.set_grad(Some(Tensor::from_f32(&[16.0, -24.0], &[2], Device::Cpu)?));

        // Mismatched flags slice length is rejected.
        assert!(matches!(
            scaler.unscale_grads_with_flags(std::slice::from_ref(&p), Some(&[]), false),
            Err(FireError::InvalidArgument(_))
        ));
        // require_scale_called=true rejects unscale before scale().
        assert!(matches!(
            scaler.unscale_grads_with_flags(std::slice::from_ref(&p), Some(&[true]), true),
            Err(FireError::InvalidArgument(_))
        ));

        // Read-only unscale preserves gradient tensor and exposes deferred grad_scale == 1/scale.
        let found_inf =
            scaler.unscale_grads_with_flags(std::slice::from_ref(&p), Some(&[true]), false)?;
        assert!(!found_inf);
        assert_eq!(p.grad().expect("grad").to_f32_vec()?, vec![16.0, -24.0]);
        assert!((scaler.get_grad_scale() - 0.125).abs() < 1e-12);

        // Overflow resets grad_scale to 1.0 without mutating read-only gradients.
        scaler.update();
        assert_eq!(scaler.get_grad_scale(), 1.0);
        p.set_grad(Some(Tensor::from_f32(
            &[8.0, f32::INFINITY],
            &[2],
            Device::Cpu,
        )?));
        let found_inf_ov =
            scaler.unscale_grads_with_flags(std::slice::from_ref(&p), Some(&[true]), false)?;
        assert!(found_inf_ov);
        assert_eq!(scaler.get_grad_scale(), 1.0);
        let after = p.grad().expect("grad").to_f32_vec()?;
        assert_eq!(after[0], 8.0);
        assert!(after[1].is_infinite());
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
    fn grad_scaler_cuda_byte_interval_batching_disjoint_qkv_and_overlap() -> FireResult<()> {
        let _guard = MockCudaGuard::install(884)?;
        let dev = Device::Cuda(884);

        let base_vals: Vec<f32> = (1..=24).map(|i| (i as f32) * 8.0).collect();
        let shared = Tensor::from_f32(&base_vals, &[12, 2], dev)?;
        let dw_q = shared.narrow(0, 0, 4)?;
        let dw_k = shared.narrow(0, 4, 4)?;
        let dw_v = shared.narrow(0, 8, 4)?;

        // 1. Disjoint views sharing one storage_id plan into a single CUDA unscale group.
        let planned = plan_cuda_unscale_groups(vec![
            (dw_q.clone(), false),
            (dw_k.clone(), false),
            (dw_v.clone(), false),
        ]);
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].len(), 3);

        // Overlapping write views split into two sequential groups; overlapping reads stay in one.
        let ov_a = shared.narrow(0, 0, 6)?;
        let ov_b = shared.narrow(0, 4, 6)?;
        assert_eq!(
            plan_cuda_unscale_groups(vec![(ov_a.clone(), false), (ov_b.clone(), false)]).len(),
            2
        );
        assert_eq!(
            plan_cuda_unscale_groups(vec![(ov_a.clone(), false), (ov_b.clone(), true)]).len(),
            2
        );
        assert_eq!(
            plan_cuda_unscale_groups(vec![(ov_a, true), (ov_b, true)]).len(),
            1
        );
        // Zero-numel view has no byte range.
        let empty = Tensor::zeros(&[0, 2], DType::F32, dev)?;
        assert!(tensor_byte_range(&empty).is_none());

        // 2. End-to-end unscale on adjacent disjoint QKV weight gradient slices.
        let mut scaler = GradScaler::new(GradScalerConfig {
            init_scale: 8.0,
            ..Default::default()
        })?;
        let p_q = Tensor::zeros(&[4, 2], DType::F32, dev)?.with_requires_grad(true);
        let p_k = Tensor::zeros(&[4, 2], DType::F32, dev)?.with_requires_grad(true);
        let p_v = Tensor::zeros(&[4, 2], DType::F32, dev)?.with_requires_grad(true);
        p_q.set_grad(Some(dw_q));
        p_k.set_grad(Some(dw_k));
        p_v.set_grad(Some(dw_v));
        let found_inf = scaler.unscale_grads_with_flags(&[p_q, p_k, p_v], None, false)?;
        assert!(!found_inf);
        let expected_all: Vec<f32> = (1..=24).map(|i| i as f32).collect();
        assert_eq!(shared.to_f32_vec()?, expected_all);

        // 3. Gapped disjoint slices leave the middle slice untouched; mixed write + read-only
        //    on disjoint ranges of the same storage succeeds cleanly.
        scaler.update();
        let gapped = Tensor::from_f32(&base_vals, &[12, 2], dev)?;
        let g0 = gapped.narrow(0, 0, 4)?;
        let g2 = gapped.narrow(0, 8, 4)?;
        let pg0 = Tensor::zeros(&[4, 2], DType::F32, dev)?.with_requires_grad(true);
        let pg2 = Tensor::zeros(&[4, 2], DType::F32, dev)?.with_requires_grad(true);
        pg0.set_grad(Some(g0));
        pg2.set_grad(Some(g2));
        let found_inf2 =
            scaler.unscale_grads_with_flags(&[pg0, pg2], Some(&[false, true]), false)?;
        assert!(!found_inf2);
        let got = gapped.to_f32_vec()?;
        let expected_first: Vec<f32> = (1..=8).map(|i| i as f32).collect();
        assert_eq!(&got[0..8], &expected_first[..]);
        assert_eq!(&got[8..16], &base_vals[8..16]);
        assert_eq!(&got[16..24], &base_vals[16..24]);
        Ok(())
    }
}
