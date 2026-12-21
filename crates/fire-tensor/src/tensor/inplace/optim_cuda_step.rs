use std::collections::{BTreeMap, HashMap};

use fire_types::{DType, Device, FireError, FireResult};

use crate::autograd::is_grad_enabled;
use crate::storage::Storage;
use crate::tensor::Tensor;

#[inline]
fn is_adamw_cuda_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

pub(super) enum AdamwLockEntry<'a> {
    Write(&'a Storage),
    Read(&'a Storage),
}

pub(super) fn collect_adamw_multi_locks<'a>(
    items: &[(&'a Tensor, &'a Tensor, &'a Tensor, &'a Tensor, [f32; 7])],
) -> Option<BTreeMap<u64, AdamwLockEntry<'a>>> {
    let mut entries = BTreeMap::new();
    for &(param, _, first, second, _) in items {
        for target in [param, first, second] {
            let storage = target.storage();
            if entries
                .insert(storage.storage_id(), AdamwLockEntry::Write(storage))
                .is_some()
            {
                return None;
            }
        }
    }
    for &(_, grad, _, _, _) in items {
        let storage = grad.storage();
        match entries.get(&storage.storage_id()) {
            Some(AdamwLockEntry::Write(_)) => return None,
            Some(AdamwLockEntry::Read(_)) => {}
            None => {
                entries.insert(storage.storage_id(), AdamwLockEntry::Read(storage));
            }
        }
    }
    Some(entries)
}

pub(super) fn collect_muon_locks<'a>(
    weights: &'a Tensor,
    mom: &'a Tensor,
    var: &'a Tensor,
    work: &'a Tensor,
    grads: &[&'a Tensor],
) -> Option<BTreeMap<u64, AdamwLockEntry<'a>>> {
    let mut entries = BTreeMap::new();
    for target in [weights, mom, var, work] {
        let storage = target.storage();
        if entries
            .insert(storage.storage_id(), AdamwLockEntry::Write(storage))
            .is_some()
        {
            return None;
        }
    }
    for &grad in grads {
        let storage = grad.storage();
        match entries.get(&storage.storage_id()) {
            Some(AdamwLockEntry::Write(_)) => return None,
            Some(AdamwLockEntry::Read(_)) => {}
            None => {
                entries.insert(storage.storage_id(), AdamwLockEntry::Read(storage));
            }
        }
    }
    Some(entries)
}

impl Tensor {
    /// Attempts a fused NanoChat AdamW step on four distinct packed CUDA `F32`/`F16`/`BF16` tensors.
    ///
    /// The coefficients are the decay multiplier, first and second interpolation weights,
    /// second bias correction, epsilon, and negative bias-corrected step size. A return value
    /// of `false` leaves all buffers intact so the caller can use its original optimizer step.
    pub fn try_adamw_f32_cuda_(
        &self,
        grad: &Tensor,
        first: &Tensor,
        second: &Tensor,
        coefficients: [f32; 6],
    ) -> FireResult<bool> {
        let device = self.device();
        if is_grad_enabled()
            || !matches!(device, Device::Cuda(_))
            || self.numel() == 0
            || coefficients.iter().any(|value| !value.is_finite())
            || coefficients[3] <= 0.0
            || coefficients[4] < 0.0
            || [self, first, second, grad].iter().any(|tensor| {
                tensor.device() != device
                    || !is_adamw_cuda_dtype(tensor.dtype())
                    || tensor.shape() != self.shape()
                    || !tensor.is_dense_packed()
            })
        {
            return Ok(false);
        }

        let targets = [self, first, second];
        let storages = [
            self.storage(),
            first.storage(),
            second.storage(),
            grad.storage(),
        ];
        let mut order = [0, 1, 2, 3];
        order.sort_unstable_by_key(|&i| storages[i].storage_id());
        if order
            .windows(2)
            .any(|pair| storages[pair[0]].storage_id() == storages[pair[1]].storage_id())
        {
            return Ok(false);
        }
        for target in targets {
            target.ensure_inplace_allowed("adamw_f32_cuda_")?;
        }

        // Match the storage ID order used by other tensor operations to avoid lock inversion.
        let mut writes = [None, None, None];
        let mut read = None;
        for i in order {
            if i == 3 {
                read = Some(storages[i].lock_buffer()?);
            } else {
                writes[i] = Some(storages[i].lock_buffer_mut()?);
            }
        }
        let [param_buf, first_buf, second_buf] = &mut writes;
        let param_b = param_buf
            .as_deref_mut()
            .ok_or_else(|| FireError::BackendError("Missing parameter lock".into()))?;
        let grad_b = read
            .as_deref()
            .ok_or_else(|| FireError::BackendError("Missing gradient lock".into()))?;
        let first_b = first_buf
            .as_deref_mut()
            .ok_or_else(|| FireError::BackendError("Missing first moment lock".into()))?;
        let second_b = second_buf
            .as_deref_mut()
            .ok_or_else(|| FireError::BackendError("Missing second moment lock".into()))?;
        let dtypes = [self.dtype(), grad.dtype(), first.dtype(), second.dtype()];
        fire_backend::run_adamw_f32_cuda(
            param_b,
            grad_b,
            first_b,
            second_b,
            dtypes,
            self.numel(),
            coefficients,
        )?;
        for storage in &storages[..3] {
            storage.bump_version();
        }
        Ok(true)
    }

    /// Attempts a batched fused scaled AdamW step across packed CUDA `F32`/`F16`/`BF16` tensor quadruples.
    ///
    /// Coefficients per item are `[decay, first_weight, second_weight, bias2, eps, negative_step_size, grad_scale]`.
    /// Returns `Ok(false)` without mutating any tensor if any item is ineligible or aliased.
    pub fn try_adamw_f32_multi_cuda_(
        items: &[(&Tensor, &Tensor, &Tensor, &Tensor, [f32; 7])],
    ) -> FireResult<bool> {
        if is_grad_enabled() || items.is_empty() {
            return Ok(false);
        }
        let device = items[0].0.device();
        if !matches!(device, Device::Cuda(_)) {
            return Ok(false);
        }
        for &(param, grad, first, second, coefficients) in items {
            if param.numel() == 0
                || coefficients.iter().any(|value| !value.is_finite())
                || coefficients[3] <= 0.0
                || coefficients[4] < 0.0
                || [param, grad, first, second].iter().any(|tensor| {
                    tensor.device() != device
                        || !is_adamw_cuda_dtype(tensor.dtype())
                        || tensor.shape() != param.shape()
                        || !tensor.is_dense_packed()
                })
            {
                return Ok(false);
            }
        }

        let Some(entries) = collect_adamw_multi_locks(items) else {
            return Ok(false);
        };
        for &(param, _, first, second, _) in items {
            for target in [param, first, second] {
                target.ensure_inplace_allowed("adamw_f32_multi_cuda_")?;
            }
        }

        {
            let mut write_guards = HashMap::with_capacity(items.len() * 3);
            let mut read_guards = HashMap::with_capacity(items.len());
            for (id, entry) in entries {
                match entry {
                    AdamwLockEntry::Write(storage) => {
                        write_guards.insert(id, storage.lock_buffer_mut()?);
                    }
                    AdamwLockEntry::Read(storage) => {
                        read_guards.insert(id, storage.lock_buffer()?);
                    }
                }
            }
            let mut locked_items = Vec::with_capacity(items.len());
            for &(param, grad, first, second, coefficients) in items {
                let p_guard = write_guards
                    .remove(&param.storage_id())
                    .ok_or_else(|| FireError::BackendError("Missing parameter lock".into()))?;
                let f_guard = write_guards
                    .remove(&first.storage_id())
                    .ok_or_else(|| FireError::BackendError("Missing first moment lock".into()))?;
                let s_guard = write_guards
                    .remove(&second.storage_id())
                    .ok_or_else(|| FireError::BackendError("Missing second moment lock".into()))?;
                let dtypes = [param.dtype(), grad.dtype(), first.dtype(), second.dtype()];
                locked_items.push((
                    p_guard,
                    grad.storage_id(),
                    f_guard,
                    s_guard,
                    dtypes,
                    param.numel(),
                    coefficients,
                ));
            }
            let mut backend_items = Vec::with_capacity(locked_items.len());
            for (p_guard, grad_id, f_guard, s_guard, dtypes, numel, coefficients) in
                &mut locked_items
            {
                let grad_guard = read_guards
                    .get(grad_id)
                    .ok_or_else(|| FireError::BackendError("Missing gradient lock".into()))?;
                backend_items.push(fire_backend::AdamwF32MultiItem {
                    param: p_guard,
                    grad: grad_guard,
                    first: f_guard,
                    second: s_guard,
                    dtypes: *dtypes,
                    numel: *numel,
                    coefficients: *coefficients,
                });
            }
            fire_backend::run_adamw_f32_multi_cuda(&mut backend_items)?;
        }

        for &(param, _, first, second, _) in items {
            param.storage().bump_version();
            first.storage().bump_version();
            second.storage().bump_version();
        }
        Ok(true)
    }

    /// Attempts a fused FP32 CUDA Muon optimizer step across stacked weights/moments/variance,
    /// scratch workspace, and per-matrix gradient views.
    ///
    /// Returns `Ok(false)` without mutating any tensor if autograd is enabled, any tensor is
    /// ineligible, dimensions are not multiples of 32, or writable storages alias each other or
    /// any gradient storage.
    #[allow(clippy::too_many_arguments)]
    pub fn try_muon_f32_cuda_step_(
        weights: &Tensor,
        mom: &Tensor,
        var: &Tensor,
        work: &Tensor,
        grads: &[&Tensor],
        start_idx: usize,
        rows: usize,
        cols: usize,
        mu: f32,
        beta: f32,
        lr: f32,
        wd: f32,
        coeffs: &[[f32; 3]],
        steps: usize,
        chunk: usize,
        compact: bool,
        tc_level: u8,
        grad_scale: f32,
    ) -> FireResult<bool> {
        if is_grad_enabled() || grads.is_empty() {
            return Ok(false);
        }
        let device = weights.device();
        if !matches!(device, Device::Cuda(_)) {
            return Ok(false);
        }
        if rows < 32 || !rows.is_multiple_of(32) || cols < 32 || !cols.is_multiple_of(32) {
            return Ok(false);
        }
        let Some(mat_elems) = rows.checked_mul(cols) else {
            return Ok(false);
        };
        let Some(end_idx) = start_idx.checked_add(grads.len()) else {
            return Ok(false);
        };
        let Some(stacked_mat_elems) = end_idx.checked_mul(mat_elems) else {
            return Ok(false);
        };
        let Some(stacked_var_elems) = end_idx.checked_mul(rows.max(cols)) else {
            return Ok(false);
        };
        if [weights, mom, var, work].iter().any(|t| {
            t.device() != device
                || t.dtype() != DType::F32
                || !t.is_contiguous()
                || t.storage_offset() != 0
        }) || weights.numel() < stacked_mat_elems
            || mom.numel() < stacked_mat_elems
            || var.numel() < stacked_var_elems
        {
            return Ok(false);
        }
        if grads.iter().any(|g| {
            g.device() != device
                || g.dtype() != DType::F32
                || !g.is_contiguous()
                || g.numel() != mat_elems
        }) {
            return Ok(false);
        }

        let Some(entries) = collect_muon_locks(weights, mom, var, work, grads) else {
            return Ok(false);
        };
        for target in [weights, mom, var, work] {
            target.ensure_inplace_allowed("muon_f32_cuda_step_")?;
        }

        {
            let mut write_guards = HashMap::with_capacity(4);
            let mut read_guards = HashMap::with_capacity(grads.len());
            for (id, entry) in entries {
                match entry {
                    AdamwLockEntry::Write(storage) => {
                        write_guards.insert(id, storage.lock_buffer_mut()?);
                    }
                    AdamwLockEntry::Read(storage) => {
                        read_guards.insert(id, storage.lock_buffer()?);
                    }
                }
            }
            let mut w_guard = write_guards
                .remove(&weights.storage_id())
                .ok_or_else(|| FireError::BackendError("Missing weights lock".into()))?;
            let mut m_guard = write_guards
                .remove(&mom.storage_id())
                .ok_or_else(|| FireError::BackendError("Missing momentum lock".into()))?;
            let mut v_guard = write_guards
                .remove(&var.storage_id())
                .ok_or_else(|| FireError::BackendError("Missing variance lock".into()))?;
            let mut work_guard = write_guards
                .remove(&work.storage_id())
                .ok_or_else(|| FireError::BackendError("Missing workspace lock".into()))?;

            let mut backend_grads = Vec::with_capacity(grads.len());
            for &grad in grads {
                let g_guard = read_guards
                    .get(&grad.storage_id())
                    .ok_or_else(|| FireError::BackendError("Missing gradient lock".into()))?;
                backend_grads.push((&**g_guard, grad.storage_offset()));
            }

            let mut params = fire_backend::MuonF32CudaParams {
                weights: &mut w_guard,
                mom: &mut m_guard,
                var: &mut v_guard,
                work: &mut work_guard,
                grads: &backend_grads,
                start_idx,
                rows,
                cols,
                mu,
                beta,
                lr,
                wd,
                coeffs,
                steps,
                chunk,
                compact,
                tc_level,
                grad_scale,
            };
            fire_backend::run_muon_f32_cuda_step(&mut params)?;
        }

        for target in [weights, mom, var, work] {
            target.storage().bump_version();
        }
        Ok(true)
    }
}
