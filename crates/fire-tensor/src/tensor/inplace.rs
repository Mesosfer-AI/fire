//! Version-bumping in-place storage mutations (`add_scaled_`, `copy_from_f32_`,
//! `fill_`, `zero_`, `copy_`, `uniform_`, `normal_`, `scatter_*_`, `index_*_`,
//! `adv_index_put_`, `lerp_*_`).

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::storage::Storage;
use crate::tensor::convert::convert_raw_bytes;
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

#[inline]
fn is_adamw_cuda_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F16 | DType::BF16)
}

enum AdamwLockEntry<'a> {
    Write(&'a Storage),
    Read(&'a Storage),
}

fn collect_adamw_multi_locks<'a>(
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

fn collect_muon_locks<'a>(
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

    /// In-place scaled addition `self += alpha * other`, bumping the shared storage version.
    ///
    /// Any `SavedTensor` referencing this storage (or any view of it) will fail with
    /// `FireError::VersionMismatch` during `backward()`.
    pub fn add_scaled_(&self, other: &Tensor, alpha: f32) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if self.device() != other.device() {
            return Err(FireError::DeviceMismatch(format!(
                "add_scaled_: device mismatch ({} vs {})",
                self.device(),
                other.device()
            )));
        }
        if self.dtype() != other.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "add_scaled_: dtype mismatch ({} vs {})",
                self.dtype(),
                other.dtype()
            )));
        }
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "add_scaled_ requires floating-point dtype, got {}",
                self.dtype()
            )));
        }

        let aligned_other = if self.shape() == other.shape() {
            other.clone()
        } else {
            other.expand(self.dims())?
        };

        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }

        // Native zero-fallback on-device strided AXPY (with f32 accumulation for F16/BF16).
        if matches!(self.device(), Device::Igpu | Device::Cuda(_))
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && self.rank() <= 8
            && !self.has_internal_overlap()
        {
            let rhs = if self.storage_id() == aligned_other.storage_id() {
                crate::autograd::no_grad(|| aligned_other.clone_tensor())?
            } else {
                aligned_other
            };
            let is_cuda = matches!(self.device(), Device::Cuda(_));
            let run_axpy = |dst_buf: &mut fire_backend::StorageBuffer,
                            vrhs: fire_backend::TensorView<'_>| {
                if is_cuda {
                    fire_backend::run_axpy_strided_cuda(
                        dst_buf,
                        self.shape(),
                        self.strides(),
                        self.storage_offset(),
                        self.dtype(),
                        vrhs,
                        alpha,
                    )
                } else {
                    fire_backend::run_axpy_strided_igpu(
                        dst_buf,
                        self.shape(),
                        self.strides(),
                        self.storage_offset(),
                        self.dtype(),
                        vrhs,
                        alpha,
                    )
                }
            };
            let rhs_id = rhs.storage_id();
            let dst_id = self.storage_id();
            if rhs_id < dst_id {
                rhs.with_view(|vrhs| {
                    self.storage()
                        .with_buffer_mut(|dst_buf| run_axpy(dst_buf, vrhs))
                })?;
            } else {
                self.storage()
                    .with_buffer_mut(|dst_buf| rhs.with_view(|vrhs| run_axpy(dst_buf, vrhs)))?;
            }
            self.storage().bump_version();
            return Ok(());
        }

        // Read RHS before acquiring write lock on `self` to avoid self-aliasing lock deadlock.
        crate::record_host_fallback(self.device());
        let dtype = self.dtype();
        if dtype == DType::F64 {
            let rhs = aligned_other.to_f64_vec()?;
            let alpha64 = f64::from(alpha);
            let apply_strided = |raw: &mut [u8]| -> FireResult<()> {
                for (flat, &delta) in rhs.iter().enumerate() {
                    let elem_off =
                        self.strides()
                            .offset_for_flat(self.shape(), self.storage_offset(), flat);
                    let cur = read_f64_at(raw, elem_off)?;
                    write_f64_at(raw, elem_off, cur + alpha64 * delta)?;
                }
                Ok(())
            };
            self.storage().with_buffer_mut(|buf| {
                if self.device() == Device::Cpu {
                    let bytes = buf.cpu_bytes_mut()?;
                    if self.is_dense_packed() {
                        let (chunks, _) = bytes.as_chunks_mut::<8>();
                        for (chunk, &delta) in chunks.iter_mut().zip(&rhs) {
                            let cur = f64::from_le_bytes(*chunk);
                            *chunk = (cur + alpha64 * delta).to_le_bytes();
                        }
                        return Ok(());
                    }
                    return apply_strided(bytes);
                }
                let mut raw = buf.copy_to_host_bytes()?;
                apply_strided(&mut raw)?;
                buf.write_from_host_bytes(&raw)
            })?;
            self.storage().bump_version();
            return Ok(());
        }

        let rhs = aligned_other.to_f32_vec()?;
        let apply_strided = |raw: &mut [u8]| -> FireResult<()> {
            for (flat, &delta) in rhs.iter().enumerate() {
                let elem_off =
                    self.strides()
                        .offset_for_flat(self.shape(), self.storage_offset(), flat);
                let cur = read_float_at(raw, elem_off, dtype)?;
                write_float_at(raw, elem_off, dtype, cur + alpha * delta)?;
            }
            Ok(())
        };
        self.storage().with_buffer_mut(|buf| {
            if self.device() == Device::Cpu {
                let bytes = buf.cpu_bytes_mut()?;
                if dtype == DType::F32 && self.is_dense_packed() {
                    let (chunks, _) = bytes.as_chunks_mut::<4>();
                    for (chunk, &delta) in chunks.iter_mut().zip(&rhs) {
                        let cur = f32::from_le_bytes(*chunk);
                        *chunk = (cur + alpha * delta).to_le_bytes();
                    }
                    return Ok(());
                }
                return apply_strided(bytes);
            }

            let mut raw = buf.copy_to_host_bytes()?;
            apply_strided(&mut raw)?;
            buf.write_from_host_bytes(&raw)
        })?;

        self.storage().bump_version();
        Ok(())
    }

    /// Overwrites this tensor's storage elements in place from `vals`, bumping storage version.
    pub fn copy_from_f32_(&self, vals: &[f32]) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "copy_from_f32_ requires floating-point dtype, got {}",
                self.dtype()
            )));
        }
        if vals.len() != self.numel() {
            return Err(FireError::ShapeMismatch(format!(
                "copy_from_f32_: expected {} elements for shape {}, got {}",
                self.numel(),
                self.shape(),
                vals.len()
            )));
        }
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }

        let dtype = self.dtype();
        crate::record_host_fallback(self.device());
        let write_strided = |raw: &mut [u8]| -> FireResult<()> {
            for (flat, &v) in vals.iter().enumerate() {
                let elem_off =
                    self.strides()
                        .offset_for_flat(self.shape(), self.storage_offset(), flat);
                write_float_at(raw, elem_off, dtype, v)?;
            }
            Ok(())
        };
        self.storage().with_buffer_mut(|buf| {
            if self.is_dense_packed() {
                let encoded = encode_f32_slice(vals, dtype)?;
                return buf.write_from_host_bytes(&encoded);
            }
            if self.device() == Device::Cpu {
                return write_strided(buf.cpu_bytes_mut()?);
            }
            let mut raw = buf.copy_to_host_bytes()?;
            write_strided(&mut raw)?;
            buf.write_from_host_bytes(&raw)
        })?;

        self.storage().bump_version();
        Ok(())
    }

    fn fill_pattern_(&self, pat: [u8; 16], width: usize) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }
        if matches!(self.device(), Device::Cuda(_)) && self.rank() <= 8 {
            self.storage().with_buffer_mut(|dst_buf| {
                fire_backend::run_fill_pattern_strided_cuda(
                    dst_buf,
                    self.shape(),
                    self.strides(),
                    self.storage_offset(),
                    pat,
                    width,
                )
            })?;
            self.storage().bump_version();
            return Ok(());
        }
        let dtype = self.dtype();
        let pat_slice = &pat[..width];
        crate::record_host_fallback(self.device());

        self.storage().with_buffer_mut(|buf| {
            if self.is_dense_packed() {
                if self.device() == Device::Cpu {
                    let bytes = buf.cpu_bytes_mut()?;
                    if width == 1 {
                        bytes.fill(pat[0]);
                    } else {
                        for chunk in bytes.chunks_exact_mut(width) {
                            chunk.copy_from_slice(pat_slice);
                        }
                    }
                    return Ok(());
                }
                let byte_len = checked_byte_len(self.numel(), dtype)?;
                let mut encoded = Vec::with_capacity(byte_len);
                if width == 1 {
                    encoded.resize(byte_len, pat[0]);
                } else {
                    for _ in 0..self.numel() {
                        encoded.extend_from_slice(pat_slice);
                    }
                }
                return buf.write_from_host_bytes(&encoded);
            }

            if self.device() == Device::Cpu {
                return write_pattern_strided(buf.cpu_bytes_mut()?, self, pat_slice);
            }
            let mut raw = buf.copy_to_host_bytes()?;
            write_pattern_strided(&mut raw, self, pat_slice)?;
            buf.write_from_host_bytes(&raw)
        })?;

        self.storage().bump_version();
        Ok(())
    }

    /// Fills all elements of this tensor (including strided views and any dtype) with `val` in place.
    pub fn fill_(&self, val: f64) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }
        if matches!(self.device(), Device::Cuda(_)) && self.rank() <= 8 {
            self.storage().with_buffer_mut(|dst_buf| {
                fire_backend::run_fill_strided_cuda(
                    dst_buf,
                    self.shape(),
                    self.strides(),
                    self.storage_offset(),
                    self.dtype(),
                    val,
                )
            })?;
            self.storage().bump_version();
            return Ok(());
        }
        if self.device() == Device::Igpu && self.dtype() != DType::F64 && self.rank() <= 8 {
            self.storage().with_buffer_mut(|dst_buf| {
                fire_backend::run_fill_strided_igpu(
                    dst_buf,
                    self.shape(),
                    self.strides(),
                    self.storage_offset(),
                    self.dtype(),
                    val,
                )
            })?;
            self.storage().bump_version();
            return Ok(());
        }
        let (pat, width) = encode_scalar(val, self.dtype());
        self.fill_pattern_(pat, width)
    }

    /// Fills all elements of this tensor with an exact 64-bit integer `val` in place.
    pub fn fill_i64_(&self, val: i64) -> FireResult<()> {
        if self.device() == Device::Igpu
            && !matches!(self.dtype(), DType::F64 | DType::I64)
            && self.rank() <= 8
        {
            return self.fill_(val as f64);
        }
        let (pat, width) = encode_scalar_i64(val, self.dtype());
        self.fill_pattern_(pat, width)
    }

    /// Fills this tensor with zeros in place, bumping the shared storage version.
    pub fn zero_(&self) -> FireResult<()> {
        self.fill_(0.0)
    }

    /// Copies elements from `src` into `self` in place (supporting broadcasting, dtype casts,
    /// cross-device copies, strided views, and self-aliasing), bumping the storage version.
    pub fn copy_(&self, src: &Tensor) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if self.has_internal_overlap() {
            return Err(FireError::InvalidArgument(
                "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
                    .into(),
            ));
        }
        let aligned_src = if src.shape() == self.shape() {
            src.clone()
        } else {
            src.expand(self.dims())?
        };
        if self.device() == Device::Meta {
            self.storage().bump_version();
            return Ok(());
        }
        if aligned_src.device() == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "Cannot copy materialized data from Meta device to {}",
                self.device()
            )));
        }
        if self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }

        // On CUDA, perform same-device cross-dtype casts natively on device before D2D copy.
        let aligned_src = if matches!(self.device(), Device::Cuda(_))
            && self.device() == aligned_src.device()
            && self.dtype() != aligned_src.dtype()
        {
            crate::autograd::no_grad(|| aligned_src.to_dtype(self.dtype()))?
        } else {
            aligned_src
        };

        // Zero-host-fallback device-to-device copy when on the same device & dtype.
        if self.device() == aligned_src.device() && self.dtype() == aligned_src.dtype() {
            // Unbinding a stacked optimizer update gives contiguous views into a
            // larger allocation. Copy their logical ranges directly, keeping the
            // snapshot path below for overlapping views of the same storage.
            if matches!(self.device(), Device::Cuda(_))
                && self.storage_id() != aligned_src.storage_id()
                && self.is_contiguous()
                && aligned_src.is_contiguous()
                && (!self.is_dense_packed() || !aligned_src.is_dense_packed())
            {
                use fire_backend::StorageBuffer;
                let dst_off = checked_byte_len(self.storage_offset(), self.dtype())?;
                let src_off = checked_byte_len(aligned_src.storage_offset(), self.dtype())?;
                let len = checked_byte_len(self.numel(), self.dtype())?;
                let copy = |dst: &mut StorageBuffer, src: &StorageBuffer| match (dst, src) {
                    (StorageBuffer::Cuda(d), StorageBuffer::Cuda(s)) => {
                        d.copy_from_device_range(dst_off, s, src_off, len)
                    }
                    _ => Err(FireError::DeviceMismatch(
                        "copy_ expected CUDA buffers".into(),
                    )),
                };
                if aligned_src.storage_id() < self.storage_id() {
                    aligned_src
                        .storage()
                        .with_buffer(|src| self.storage().with_buffer_mut(|dst| copy(dst, src)))?;
                } else {
                    self.storage().with_buffer_mut(|dst| {
                        aligned_src.storage().with_buffer(|src| copy(dst, src))
                    })?;
                }
                self.storage().bump_version();
                return Ok(());
            }
            if self.is_dense_packed() {
                let src_dense = if aligned_src.is_dense_packed() {
                    if self.storage_id() == aligned_src.storage_id() {
                        self.storage().bump_version();
                        return Ok(());
                    }
                    aligned_src.clone()
                } else {
                    aligned_src.contiguous()?
                };
                if self.storage_id() != src_dense.storage_id() {
                    let src_id = src_dense.storage_id();
                    let dst_id = self.storage_id();
                    if src_id < dst_id {
                        src_dense.storage().with_buffer(|src_buf| {
                            self.storage()
                                .with_buffer_mut(|dst_buf| dst_buf.copy_from_device(src_buf))
                        })?;
                    } else {
                        self.storage().with_buffer_mut(|dst_buf| {
                            src_dense
                                .storage()
                                .with_buffer(|src_buf| dst_buf.copy_from_device(src_buf))
                        })?;
                    }
                    self.storage().bump_version();
                    return Ok(());
                }
            } else if matches!(self.device(), Device::Igpu | Device::Cuda(_)) && self.rank() <= 8 {
                let src_dense = if aligned_src.is_dense_packed()
                    && self.storage_id() != aligned_src.storage_id()
                {
                    aligned_src.clone()
                } else {
                    crate::autograd::no_grad(|| aligned_src.clone_tensor())?
                };
                let is_cuda = matches!(self.device(), Device::Cuda(_));
                let run_copy_strided =
                    |dst_buf: &mut fire_backend::StorageBuffer,
                     src_buf: &fire_backend::StorageBuffer| {
                        if is_cuda {
                            fire_backend::run_copy_into_strided_cuda(
                                dst_buf,
                                self.shape(),
                                self.strides(),
                                self.storage_offset(),
                                self.dtype(),
                                src_buf,
                            )
                        } else {
                            fire_backend::run_copy_into_strided_igpu(
                                dst_buf,
                                self.shape(),
                                self.strides(),
                                self.storage_offset(),
                                self.dtype(),
                                src_buf,
                            )
                        }
                    };
                let src_id = src_dense.storage_id();
                let dst_id = self.storage_id();
                if src_id < dst_id {
                    src_dense.storage().with_buffer(|src_buf| {
                        self.storage()
                            .with_buffer_mut(|dst_buf| run_copy_strided(dst_buf, src_buf))
                    })?;
                } else {
                    self.storage().with_buffer_mut(|dst_buf| {
                        src_dense
                            .storage()
                            .with_buffer(|src_buf| run_copy_strided(dst_buf, src_buf))
                    })?;
                }
                self.storage().bump_version();
                return Ok(());
            }
        }

        // Zero-copy dense host-to-device transfer matching `Tensor::to_device` without a host fallback.
        if self.device() != aligned_src.device()
            && aligned_src.device() == Device::Cpu
            && self.dtype() == aligned_src.dtype()
            && self.is_dense_packed()
            && aligned_src.is_contiguous()
        {
            let src_off = checked_byte_len(aligned_src.storage_offset(), aligned_src.dtype())?;
            let len = checked_byte_len(self.numel(), self.dtype())?;
            let end = src_off
                .checked_add(len)
                .ok_or_else(|| FireError::InvalidArgument("copy_ byte offset overflow".into()))?;
            let write_h2d = |dst_buf: &mut fire_backend::StorageBuffer,
                             src_buf: &fire_backend::StorageBuffer| {
                let bytes = src_buf.cpu_bytes()?.get(src_off..end).ok_or_else(|| {
                    FireError::InvalidArgument("copy_ source slice out of bounds".into())
                })?;
                dst_buf.write_from_host_bytes(bytes)
            };
            if aligned_src.storage_id() < self.storage_id() {
                aligned_src.storage().with_buffer(|src_buf| {
                    self.storage()
                        .with_buffer_mut(|dst_buf| write_h2d(dst_buf, src_buf))
                })?;
            } else {
                self.storage().with_buffer_mut(|dst_buf| {
                    aligned_src
                        .storage()
                        .with_buffer(|src_buf| write_h2d(dst_buf, src_buf))
                })?;
            }
            self.storage().bump_version();
            return Ok(());
        }

        // Read `src` completely before acquiring the write lock on `self` to stay deadlock-free
        // when `src` aliases `self`'s storage.
        crate::record_host_fallback(self.device());
        let raw_src = aligned_src.to_bytes()?;
        let src_bytes = if aligned_src.dtype() == self.dtype() {
            raw_src
        } else {
            convert_raw_bytes(&raw_src, aligned_src.dtype(), self.dtype())?
        };
        let width = self.dtype().byte_size();

        self.storage().with_buffer_mut(|buf| {
            if self.is_dense_packed() {
                return buf.write_from_host_bytes(&src_bytes);
            }
            if self.device() == Device::Cpu {
                return write_bytes_strided(buf.cpu_bytes_mut()?, self, &src_bytes, width);
            }
            let mut raw = buf.copy_to_host_bytes()?;
            write_bytes_strided(&mut raw, self, &src_bytes, width)?;
            buf.write_from_host_bytes(&raw)
        })?;

        self.storage().bump_version();
        Ok(())
    }

    /// Fills a floating-point tensor in place with uniform samples in `[low, high)`.
    pub fn uniform_(&self, low: f32, high: f32, rng: &mut Generator) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "uniform_() requires floating-point dtype, got {}",
                self.dtype()
            )));
        }
        if low.is_nan() || high.is_nan() || low > high {
            return Err(FireError::InvalidArgument(format!(
                "uniform_(): expected low <= high, got low={low}, high={high}"
            )));
        }
        if self.device() == Device::Meta {
            self.storage().bump_version();
            return Ok(());
        }
        let vals: Vec<f32> = (0..self.numel())
            .map(|_| rng.next_uniform_f32(low, high))
            .collect();
        self.copy_from_f32_(&vals)
    }

    /// Fills a floating-point tensor in place with normal `N(mean, std^2)` samples.
    pub fn normal_(&self, mean: f32, std: f32, rng: &mut Generator) -> FireResult<()> {
        self.storage().ensure_writable()?;
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "normal_() requires floating-point dtype, got {}",
                self.dtype()
            )));
        }
        if std.is_nan() || std < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "normal_(): expected std >= 0.0, got {std}"
            )));
        }
        if self.device() == Device::Meta {
            self.storage().bump_version();
            return Ok(());
        }
        let vals: Vec<f32> = (0..self.numel())
            .map(|_| rng.next_normal_scaled_f32(mean, std))
            .collect();
        self.copy_from_f32_(&vals)
    }

    /// Rejects in-place mutation of read-only external buffers, inference tensors outside
    /// `inference_mode()`, and any `requires_grad` tensor (leaf, leaf view, or non-leaf without
    /// `grad_fn` rebasing) while gradient tracking is enabled.
    pub(crate) fn ensure_inplace_allowed(&self, op: &str) -> FireResult<()> {
        self.ensure_writable()?;
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: in-place update to inference tensor outside inference_mode is not allowed"
            )));
        }
        if is_grad_enabled() {
            if self.requires_grad() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: in-place operation is not allowed on a tensor that requires grad while grad is enabled"
                )));
            }
            if self.is_view() && self.view_base_is_leaf_req_grad() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: a view of a leaf Variable that requires grad is being used in an in-place operation"
                )));
            }
        }
        Ok(())
    }

    /// In-place scatter writing elements from `src` into `self` along `dim` via `index`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn scatter_(&self, dim: isize, index: &Tensor, src: &Tensor) -> FireResult<()> {
        self.ensure_inplace_allowed("scatter_")?;
        let out = no_grad(|| self.scatter(dim, index, src))?;
        self.copy_(&out)
    }

    /// In-place scatter filling scalar `value` into `self` along `dim` via `index`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn scatter_scalar_(&self, dim: isize, index: &Tensor, value: f64) -> FireResult<()> {
        self.ensure_inplace_allowed("scatter_scalar_")?;
        let out = no_grad(|| self.scatter_scalar(dim, index, value))?;
        self.copy_(&out)
    }

    /// In-place scatter-add accumulating `src` into `self` along `dim` via `index`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn scatter_add_(&self, dim: isize, index: &Tensor, src: &Tensor) -> FireResult<()> {
        self.ensure_inplace_allowed("scatter_add_")?;
        let out = no_grad(|| self.scatter_add(dim, index, src))?;
        self.copy_(&out)
    }

    /// In-place scaled index accumulation `self[index] += alpha * source` along `dim`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn index_add_(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        alpha: f64,
    ) -> FireResult<()> {
        self.ensure_inplace_allowed("index_add_")?;
        let out = no_grad(|| self.index_add(dim, index, source, alpha))?;
        self.copy_(&out)
    }

    /// In-place slice copy `self[index] = source` along `dim`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn index_copy_(&self, dim: isize, index: &Tensor, source: &Tensor) -> FireResult<()> {
        self.ensure_inplace_allowed("index_copy_")?;
        let out = no_grad(|| self.index_copy(dim, index, source))?;
        self.copy_(&out)
    }

    /// In-place slice fill `self[index] = value` along `dim`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn index_fill_(&self, dim: isize, index: &Tensor, value: f64) -> FireResult<()> {
        self.ensure_inplace_allowed("index_fill_")?;
        let out = no_grad(|| self.index_fill(dim, index, value))?;
        self.copy_(&out)
    }

    /// In-place multi-tensor indexed assignment or accumulation (`torch.index_put_`),
    /// bumping storage version and copying back device-to-device on iGPU.
    pub fn adv_index_put_(
        &self,
        indices: &[Tensor],
        values: &Tensor,
        accumulate: bool,
    ) -> FireResult<()> {
        self.ensure_inplace_allowed("adv_index_put_")?;
        let out = no_grad(|| self.adv_index_put(indices, values, accumulate))?;
        self.copy_(&out)
    }

    /// In-place linear interpolation `self = lerp(self, end, weight)` with scalar `weight`,
    /// bumping the shared storage version.
    pub fn lerp_scalar_(&self, end: &Tensor, weight: f64) -> FireResult<()> {
        self.ensure_inplace_allowed("lerp_")?;
        validate_same_device("lerp_", self, end)?;
        validate_float_dtype("lerp_", self)?;
        validate_same_dtype("lerp_", self, end)?;
        let out_shape = Shape::broadcast(self.shape(), end.shape())?;
        if out_shape != *self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "lerp_: broadcast shape {out_shape} cannot write in-place into shape {}",
                self.shape()
            )));
        }
        if matches!(self.device(), Device::Cuda(_))
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && self.shape() == end.shape()
            && self.is_contiguous()
            && end.is_contiguous()
            && self.storage_id() != end.storage_id()
        {
            let dst = self.storage();
            let run = |dst_buf: &mut fire_backend::StorageBuffer,
                       end_view: fire_backend::TensorView<'_>| {
                fire_backend::run_lerp_scalar_inplace_cuda(
                    dst_buf,
                    self.storage_offset(),
                    end_view,
                    weight as f32,
                )
            };
            if dst.storage_id() < end.storage_id() {
                dst.with_buffer_mut(|dst_buf| end.with_view(|end_view| run(dst_buf, end_view)))?;
            } else {
                end.with_view(|end_view| dst.with_buffer_mut(|dst_buf| run(dst_buf, end_view)))?;
            }
            dst.bump_version();
            return Ok(());
        }
        let out = no_grad(|| self.lerp_scalar(end, weight))?;
        self.copy_(&out)
    }

    /// In-place linear interpolation `self = lerp(self, end, weight)` with broadcasted tensor `weight`,
    /// bumping storage version and copying back device-to-device with zero CPU fallback on iGPU.
    pub fn lerp_tensor_(&self, end: &Tensor, weight: &Tensor) -> FireResult<()> {
        self.ensure_inplace_allowed("lerp_")?;
        validate_same_device("lerp_", self, end)?;
        validate_same_device("lerp_", self, weight)?;
        validate_float_dtype("lerp_", self)?;
        validate_same_dtype("lerp_", self, end)?;
        validate_float_dtype("lerp_", weight)?;
        if weight.rank() > 0 && weight.dtype() != self.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "lerp_: expected weight dtype {}, got {}",
                self.dtype(),
                weight.dtype()
            )));
        }
        let se_shape = Shape::broadcast(self.shape(), end.shape())?;
        let out_shape = Shape::broadcast(&se_shape, weight.shape())?;
        if out_shape != *self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "lerp_: broadcast shape {out_shape} cannot write in-place into shape {}",
                self.shape()
            )));
        }
        let out = no_grad(|| {
            let w = if weight.dtype() == self.dtype() {
                weight.clone()
            } else {
                weight.to_dtype(self.dtype())?
            };
            self.lerp_tensor(end, &w)
        })?;
        self.copy_(&out)
    }
}

fn elem_byte_range(elem_off: usize, elem_size: usize) -> FireResult<Range<usize>> {
    let byte_off = elem_off
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("Element byte offset overflow".into()))?;
    let byte_end = byte_off
        .checked_add(elem_size)
        .ok_or_else(|| FireError::OutOfBounds("Element byte end overflow".into()))?;
    Ok(byte_off..byte_end)
}

fn write_pattern_strided(raw: &mut [u8], tensor: &Tensor, pat: &[u8]) -> FireResult<()> {
    let width = pat.len();
    for flat in 0..tensor.numel() {
        let elem_off =
            tensor
                .strides()
                .offset_for_flat(tensor.shape(), tensor.storage_offset(), flat);
        let range = elem_byte_range(elem_off, width)?;
        let dst = raw
            .get_mut(range)
            .ok_or_else(|| FireError::OutOfBounds("Storage write out of bounds".into()))?;
        dst.copy_from_slice(pat);
    }
    Ok(())
}

fn write_bytes_strided(
    raw: &mut [u8],
    tensor: &Tensor,
    src_bytes: &[u8],
    width: usize,
) -> FireResult<()> {
    for (flat, src_chunk) in src_bytes.chunks_exact(width).enumerate() {
        let elem_off =
            tensor
                .strides()
                .offset_for_flat(tensor.shape(), tensor.storage_offset(), flat);
        let range = elem_byte_range(elem_off, width)?;
        let dst = raw
            .get_mut(range)
            .ok_or_else(|| FireError::OutOfBounds("Storage write out of bounds".into()))?;
        dst.copy_from_slice(src_chunk);
    }
    Ok(())
}

fn read_f64_at(raw: &[u8], elem_off: usize) -> FireResult<f64> {
    let slice = raw
        .get(elem_byte_range(elem_off, 8)?)
        .ok_or_else(|| FireError::OutOfBounds("Storage read out of bounds".into()))?;
    Ok(f64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn write_f64_at(raw: &mut [u8], elem_off: usize, val: f64) -> FireResult<()> {
    let slice = raw
        .get_mut(elem_byte_range(elem_off, 8)?)
        .ok_or_else(|| FireError::OutOfBounds("Storage write out of bounds".into()))?;
    slice.copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn read_float_at(raw: &[u8], elem_off: usize, dtype: DType) -> FireResult<f32> {
    let slice = raw
        .get(elem_byte_range(elem_off, dtype.byte_size())?)
        .ok_or_else(|| FireError::OutOfBounds("Storage read out of bounds".into()))?;
    match dtype {
        DType::F64 => Ok(f64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as f32),
        DType::F32 => Ok(f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        DType::F16 => Ok(DType::f16_bits_to_f32(u16::from_le_bytes([
            slice[0], slice[1],
        ]))),
        DType::BF16 => Ok(DType::bf16_bits_to_f32(u16::from_le_bytes([
            slice[0], slice[1],
        ]))),
        DType::F8E4M3Fn => Ok(DType::f8e4m3fn_bits_to_f32(slice[0])),
        DType::F8E5M2 => Ok(DType::f8e5m2_bits_to_f32(slice[0])),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected floating-point dtype, got {other}"
        ))),
    }
}

fn write_float_at(raw: &mut [u8], elem_off: usize, dtype: DType, val: f32) -> FireResult<()> {
    let slice = raw
        .get_mut(elem_byte_range(elem_off, dtype.byte_size())?)
        .ok_or_else(|| FireError::OutOfBounds("Storage write out of bounds".into()))?;
    match dtype {
        DType::F64 => slice.copy_from_slice(&f64::from(val).to_le_bytes()),
        DType::F32 => slice.copy_from_slice(&val.to_le_bytes()),
        DType::F16 => slice.copy_from_slice(&DType::f32_to_f16_bits(val).to_le_bytes()),
        DType::BF16 => slice.copy_from_slice(&DType::f32_to_bf16_bits(val).to_le_bytes()),
        DType::F8E4M3Fn => slice[0] = DType::f32_to_f8e4m3fn_bits(val),
        DType::F8E5M2 => slice[0] = DType::f32_to_f8e5m2_bits(val),
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected floating-point dtype, got {other}"
            )));
        }
    }
    Ok(())
}

fn encode_f32_slice(vals: &[f32], dtype: DType) -> FireResult<Vec<u8>> {
    let mut out = Vec::with_capacity(checked_byte_len(vals.len(), dtype)?);
    match dtype {
        DType::F64 => {
            for &v in vals {
                out.extend_from_slice(&f64::from(v).to_le_bytes());
            }
        }
        DType::F32 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::F16 => {
            for &v in vals {
                out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
            }
        }
        DType::BF16 => {
            for &v in vals {
                out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        DType::F8E4M3Fn => {
            for &v in vals {
                out.push(DType::f32_to_f8e4m3fn_bits(v));
            }
        }
        DType::F8E5M2 => {
            for &v in vals {
                out.push(DType::f32_to_f8e5m2_bits(v));
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected floating-point dtype, got {other}"
            )));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_f32(vals: &[f32]) -> FireResult<Tensor> {
        Tensor::from_f32(vals, &[vals.len()], Device::Cpu)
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

    fn quantize_f32(val: f32, dtype: DType) -> f32 {
        match dtype {
            DType::F32 => val,
            DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(val)),
            DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(val)),
            other => panic!("unexpected dtype {other}"),
        }
    }

    fn cuda_tensor_typed(
        vals: &[f32],
        shape: &[usize],
        dtype: DType,
        dev: Device,
    ) -> FireResult<Tensor> {
        let t = Tensor::from_f32(vals, shape, dev)?;
        if dtype == DType::F32 {
            Ok(t)
        } else {
            no_grad(|| t.to_dtype(dtype))
        }
    }

    fn ref_adamw_step(
        p: &[f32],
        g: &[f32],
        m: &[f32],
        v: &[f32],
        dtypes: [DType; 4],
        coeffs: [f32; 7],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let [decay, m_w, v_w, bias2, eps, step, grad_scale] = coeffs;
        let lerp = |start: f32, end: f32, weight: f32| {
            let delta = end - start;
            if weight.abs() < 0.5 {
                weight.mul_add(delta, start)
            } else {
                (weight - 1.0).mul_add(delta, end)
            }
        };
        let mut out_p = Vec::with_capacity(p.len());
        let mut out_m = Vec::with_capacity(m.len());
        let mut out_v = Vec::with_capacity(v.len());
        for i in 0..p.len() {
            let pv = quantize_f32(p[i], dtypes[0]);
            let raw_g = quantize_f32(g[i], dtypes[1]);
            let gv = if grad_scale == 1.0 {
                raw_g
            } else {
                raw_g * grad_scale
            };
            let mv = quantize_f32(m[i], dtypes[2]);
            let vv = quantize_f32(v[i], dtypes[3]);
            let decayed = pv * decay;
            let m_new = lerp(mv, gv, m_w);
            let v_new = lerp(vv, gv * gv, v_w);
            let denom = (v_new / bias2).sqrt() + eps;
            let update = step * (m_new / denom);
            out_p.push(quantize_f32(decayed + update, dtypes[0]));
            out_m.push(quantize_f32(m_new, dtypes[2]));
            out_v.push(quantize_f32(v_new, dtypes[3]));
        }
        (out_p, out_m, out_v)
    }

    fn assert_f32_bits_eq(got: &[f32], expected: &[f32], label: &str) {
        let got_bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
        let exp_bits: Vec<u32> = expected.iter().map(|x| x.to_bits()).collect();
        assert_eq!(got_bits, exp_bits, "{label}: {got:?} vs {expected:?}");
    }

    #[test]
    fn try_adamw_f32_cuda_supports_bf16_f16_and_mixed_dtypes() -> FireResult<()> {
        let ordinal = 710;
        let _guard = MockCudaGuard::install(ordinal)?;
        let dev = Device::Cuda(ordinal);

        let p_vals = [1.25f32, -0.75, 0.5, 2.0, -3.5, 0.125];
        let g_vals = [0.25f32, -0.5, 1.0, -0.125, 0.75, -0.25];
        let m_vals = [0.05f32, -0.02, 0.01, 0.0, 0.03, -0.04];
        let v_vals = [0.01f32, 0.02, 0.03, 0.005, 0.04, 0.015];
        let c6 = [0.998f32, 0.2, 0.05, 0.09, 1e-8, -0.01];
        let c7 = [c6[0], c6[1], c6[2], c6[3], c6[4], c6[5], 1.0];

        for dtypes in [
            [DType::BF16; 4],
            [DType::F16; 4],
            [DType::BF16, DType::BF16, DType::F32, DType::F32],
            [DType::F16, DType::F32, DType::F32, DType::F16],
        ] {
            let p = cuda_tensor_typed(&p_vals, &[2, 3], dtypes[0], dev)?;
            let g = cuda_tensor_typed(&g_vals, &[2, 3], dtypes[1], dev)?;
            let m = cuda_tensor_typed(&m_vals, &[2, 3], dtypes[2], dev)?;
            let v = cuda_tensor_typed(&v_vals, &[2, 3], dtypes[3], dev)?;
            let v_before = [
                p.storage_version(),
                m.storage_version(),
                v.storage_version(),
            ];

            assert!(no_grad(|| p.try_adamw_f32_cuda_(&g, &m, &v, c6))?);
            assert_eq!(
                [
                    p.storage_version(),
                    m.storage_version(),
                    v.storage_version()
                ],
                v_before.map(|x| x + 1)
            );
            assert_eq!(g.storage_version(), 0);

            let (exp_p, exp_m, exp_v) =
                ref_adamw_step(&p_vals, &g_vals, &m_vals, &v_vals, dtypes, c7);
            assert_f32_bits_eq(&p.to_f32_vec()?, &exp_p, &format!("param {dtypes:?}"));
            assert_f32_bits_eq(&m.to_f32_vec()?, &exp_m, &format!("first {dtypes:?}"));
            assert_f32_bits_eq(&v.to_f32_vec()?, &exp_v, &format!("second {dtypes:?}"));
        }

        // Unsupported dtypes (I32, F64), aliased buffers, and non-packed views must return Ok(false).
        let p_bf16 = cuda_tensor_typed(&p_vals, &[2, 3], DType::BF16, dev)?;
        let g_bf16 = cuda_tensor_typed(&g_vals, &[2, 3], DType::BF16, dev)?;
        let m_bf16 = cuda_tensor_typed(&m_vals, &[2, 3], DType::BF16, dev)?;
        let v_bf16 = cuda_tensor_typed(&v_vals, &[2, 3], DType::BF16, dev)?;
        let i32_t = Tensor::zeros(&[2, 3], DType::I32, dev)?;
        let f64_t = Tensor::zeros(&[2, 3], DType::F64, dev)?;
        let g_transposed = g_bf16.transpose(0, 1)?.reshape(&[3, 2])?;
        let p_32 = cuda_tensor_typed(&p_vals, &[3, 2], DType::BF16, dev)?;
        let m_32 = cuda_tensor_typed(&m_vals, &[3, 2], DType::BF16, dev)?;
        let v_32 = cuda_tensor_typed(&v_vals, &[3, 2], DType::BF16, dev)?;
        let g_nonpacked = g_bf16.transpose(0, 1)?;
        assert!(!g_nonpacked.is_dense_packed());
        assert!(g_transposed.is_dense_packed());

        let ver = p_bf16.storage_version();
        assert!(!no_grad(
            || p_bf16.try_adamw_f32_cuda_(&i32_t, &m_bf16, &v_bf16, c6)
        )?);
        assert!(!no_grad(
            || p_bf16.try_adamw_f32_cuda_(&f64_t, &m_bf16, &v_bf16, c6)
        )?);
        assert!(!no_grad(
            || i32_t.try_adamw_f32_cuda_(&g_bf16, &m_bf16, &v_bf16, c6)
        )?);
        assert!(!no_grad(
            || f64_t.try_adamw_f32_cuda_(&g_bf16, &m_bf16, &v_bf16, c6)
        )?);
        assert!(!no_grad(
            || p_bf16.try_adamw_f32_cuda_(&g_bf16, &p_bf16, &v_bf16, c6)
        )?);
        assert!(!no_grad(|| p_32.try_adamw_f32_cuda_(
            &g_nonpacked,
            &m_32,
            &v_32,
            c6
        ))?);
        assert_eq!(p_bf16.storage_version(), ver);
        assert_eq!(p_32.storage_version(), 0);
        Ok(())
    }

    #[test]
    fn try_adamw_f32_multi_cuda_supports_bf16_f16_and_mixed_batches() -> FireResult<()> {
        let ordinal = 711;
        let _guard = MockCudaGuard::install(ordinal)?;
        let dev = Device::Cuda(ordinal);

        let specs: Vec<([usize; 2], [DType; 4], [f32; 7])> = vec![
            (
                [2, 4],
                [DType::F32; 4],
                [0.998, 0.2, 0.01, 0.09, 1e-8, -0.01, 1.0],
            ),
            (
                [3, 4],
                [DType::BF16; 4],
                [0.999, 0.7, 0.05, 0.12, 1e-8, -0.015, 0.25],
            ),
            (
                [2, 3],
                [DType::F16; 4],
                [0.997, 0.2, 0.6, 0.08, 1e-8, -0.008, 0.5],
            ),
            (
                [4, 2],
                [DType::BF16, DType::BF16, DType::F32, DType::F32],
                [0.996, 0.25, 0.02, 0.1, 1e-8, -0.012, 1.0 / 256.0],
            ),
        ];

        struct Case {
            p: Tensor,
            g: Tensor,
            m: Tensor,
            v: Tensor,
            exp_p: Vec<f32>,
            exp_m: Vec<f32>,
            exp_v: Vec<f32>,
            coeffs: [f32; 7],
            dtypes: [DType; 4],
        }

        let mut cases = Vec::with_capacity(specs.len());
        for (idx, (shape, dtypes, coeffs)) in specs.into_iter().enumerate() {
            let n = shape[0] * shape[1];
            let p_vals: Vec<f32> = (0..n)
                .map(|i| ((i + idx * 3) as f32 - 5.0) * 0.25)
                .collect();
            let g_vals: Vec<f32> = (0..n)
                .map(|i| ((i * 5 + idx) % 11) as f32 * 0.2 - 1.0)
                .collect();
            let m_vals: Vec<f32> = (0..n).map(|i| (i % 4) as f32 * 0.02).collect();
            let v_vals: Vec<f32> = (0..n).map(|i| (i % 3 + 1) as f32 * 0.01).collect();
            let (exp_p, exp_m, exp_v) =
                ref_adamw_step(&p_vals, &g_vals, &m_vals, &v_vals, dtypes, coeffs);
            cases.push(Case {
                p: cuda_tensor_typed(&p_vals, &shape, dtypes[0], dev)?,
                g: cuda_tensor_typed(&g_vals, &shape, dtypes[1], dev)?,
                m: cuda_tensor_typed(&m_vals, &shape, dtypes[2], dev)?,
                v: cuda_tensor_typed(&v_vals, &shape, dtypes[3], dev)?,
                exp_p,
                exp_m,
                exp_v,
                coeffs,
                dtypes,
            });
        }

        let refs: Vec<(&Tensor, &Tensor, &Tensor, &Tensor, [f32; 7])> = cases
            .iter()
            .map(|c| (&c.p, &c.g, &c.m, &c.v, c.coeffs))
            .collect();
        assert!(no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&refs))?);

        for (idx, c) in cases.iter().enumerate() {
            assert_eq!(c.p.storage_version(), 1);
            assert_eq!(c.m.storage_version(), 1);
            assert_eq!(c.v.storage_version(), 1);
            assert_eq!(c.g.storage_version(), 0);
            assert_f32_bits_eq(
                &c.p.to_f32_vec()?,
                &c.exp_p,
                &format!("item {idx} p {:?}", c.dtypes),
            );
            assert_f32_bits_eq(
                &c.m.to_f32_vec()?,
                &c.exp_m,
                &format!("item {idx} m {:?}", c.dtypes),
            );
            assert_f32_bits_eq(
                &c.v.to_f32_vec()?,
                &c.exp_v,
                &format!("item {idx} v {:?}", c.dtypes),
            );
        }

        // Batch containing any I32, F64, aliased, or non-packed item returns Ok(false) untouched.
        let i32_t = Tensor::zeros(&[2, 4], DType::I32, dev)?;
        let f64_t = Tensor::zeros(&[2, 4], DType::F64, dev)?;
        let nonpacked = cases[2].g.transpose(0, 1)?;
        let p_32 = cuda_tensor_typed(&[1.0; 6], &[3, 2], DType::F16, dev)?;
        let m_32 = cuda_tensor_typed(&[0.0; 6], &[3, 2], DType::F16, dev)?;
        let v_32 = cuda_tensor_typed(&[0.0; 6], &[3, 2], DType::F16, dev)?;
        let c0 = cases[0].coeffs;

        assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[
            (
                &cases[1].p,
                &cases[1].g,
                &cases[1].m,
                &cases[1].v,
                cases[1].coeffs
            ),
            (&cases[0].p, &i32_t, &cases[0].m, &cases[0].v, c0),
        ]))?);
        assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[
            (
                &cases[1].p,
                &cases[1].g,
                &cases[1].m,
                &cases[1].v,
                cases[1].coeffs
            ),
            (&cases[0].p, &f64_t, &cases[0].m, &cases[0].v, c0),
        ]))?);
        assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[
            (
                &cases[1].p,
                &cases[1].g,
                &cases[1].m,
                &cases[1].v,
                cases[1].coeffs
            ),
            (
                &cases[1].p,
                &cases[1].g,
                &cases[1].m,
                &cases[1].v,
                cases[1].coeffs
            ),
        ]))?);
        assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[
            (
                &cases[1].p,
                &cases[1].g,
                &cases[1].m,
                &cases[1].v,
                cases[1].coeffs
            ),
            (&p_32, &nonpacked, &m_32, &v_32, c0),
        ]))?);
        assert_eq!(cases[1].p.storage_version(), 1);
        assert_eq!(cases[0].p.storage_version(), 1);
        assert_eq!(p_32.storage_version(), 0);
        Ok(())
    }

    #[test]
    fn try_adamw_f32_multi_cuda_rejects_non_cuda_invalid_and_aliased() -> FireResult<()> {
        let valid_coeffs = [0.998f32, 0.2, 0.01, 0.09, 1e-8, -0.01, 1.0];

        // Empty batch is ineligible.
        assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[]))?);

        let p0 = cpu_f32(&[1.0, 2.0, 3.0, 4.0])?;
        let g0 = cpu_f32(&[0.5, -0.5, 0.25, -0.25])?;
        let m0 = cpu_f32(&[0.0, 0.0, 0.0, 0.0])?;
        let v0 = cpu_f32(&[0.0, 0.0, 0.0, 0.0])?;

        // Grad-enabled and CPU tensors both return Ok(false) without mutating version.
        assert!(!Tensor::try_adamw_f32_multi_cuda_(&[(
            &p0,
            &g0,
            &m0,
            &v0,
            valid_coeffs,
        )])?);
        assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[(
            &p0,
            &g0,
            &m0,
            &v0,
            valid_coeffs,
        )]))?);
        assert_eq!(p0.storage().version(), 0);

        // Invalid coefficients return Ok(false).
        for bad in [
            [0.998, 0.2, 0.01, 0.0, 1e-8, -0.01, 1.0],
            [0.998, 0.2, 0.01, 0.09, -1e-8, -0.01, 1.0],
            [0.998, 0.2, 0.01, 0.09, 1e-8, -0.01, f32::NAN],
            [0.998, 0.2, 0.01, 0.09, 1e-8, -0.01, f32::INFINITY],
        ] {
            assert!(!no_grad(|| Tensor::try_adamw_f32_multi_cuda_(&[(
                &p0, &g0, &m0, &v0, bad,
            )]))?);
        }

        // Aliasing & lock-order verification across single and multiple items.
        let p1 = cpu_f32(&[5.0, 6.0, 7.0, 8.0])?;
        let m1 = cpu_f32(&[0.0, 0.0, 0.0, 0.0])?;
        let v1 = cpu_f32(&[0.0, 0.0, 0.0, 0.0])?;

        // Same-item write-write and write-read aliasing must be rejected.
        assert!(collect_adamw_multi_locks(&[(&p0, &g0, &p0, &v0, valid_coeffs)]).is_none());
        assert!(collect_adamw_multi_locks(&[(&p0, &p0, &m0, &v0, valid_coeffs)]).is_none());
        // Cross-item write-write and write-read aliasing must be rejected.
        assert!(collect_adamw_multi_locks(&[
            (&p0, &g0, &m0, &v0, valid_coeffs),
            (&p0, &g0, &m1, &v1, valid_coeffs),
        ])
        .is_none());
        assert!(collect_adamw_multi_locks(&[
            (&p0, &g0, &m0, &v0, valid_coeffs),
            (&p1, &p0, &m1, &v1, valid_coeffs),
        ])
        .is_none());
        // Shared read-only gradient across distinct write targets is allowed and deduplicated in sorted order.
        let locks = collect_adamw_multi_locks(&[
            (&p1, &g0, &m1, &v1, valid_coeffs),
            (&p0, &g0, &m0, &v0, valid_coeffs),
        ])
        .expect("distinct write targets with shared read-only grad");
        assert_eq!(locks.len(), 7);
        let ids: Vec<u64> = locks.keys().copied().collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        Ok(())
    }

    #[test]
    fn try_muon_f32_cuda_step_rejects_cpu_grad_enabled_unaligned_and_aliased() -> FireResult<()> {
        let coeffs = [[3.4445f32, -4.7750, 2.0315]];
        let weights = cpu_f32(&[1.0; 32 * 32])?;
        let mom = cpu_f32(&[0.0; 32 * 32])?;
        let var = cpu_f32(&[0.0; 32])?;
        let work = cpu_f32(&[0.0; 8 * 32 * 32])?;
        let grad = cpu_f32(&[0.25; 32 * 32])?;

        // Empty batch returns Ok(false).
        assert!(!no_grad(|| {
            Tensor::try_muon_f32_cuda_step_(
                &weights,
                &mom,
                &var,
                &work,
                &[],
                0,
                32,
                32,
                0.95,
                0.95,
                0.02,
                0.01,
                &coeffs,
                1,
                1,
                false,
                0,
                1.0,
            )
        })?);

        // Grad-enabled returns Ok(false) without mutating version.
        assert!(!Tensor::try_muon_f32_cuda_step_(
            &weights,
            &mom,
            &var,
            &work,
            &[&grad],
            0,
            32,
            32,
            0.95,
            0.95,
            0.02,
            0.01,
            &coeffs,
            1,
            1,
            false,
            0,
            1.0,
        )?);

        // CPU tensors inside no_grad return Ok(false) without mutating version.
        assert!(!no_grad(|| {
            Tensor::try_muon_f32_cuda_step_(
                &weights,
                &mom,
                &var,
                &work,
                &[&grad],
                0,
                32,
                32,
                0.95,
                0.95,
                0.02,
                0.01,
                &coeffs,
                1,
                1,
                false,
                0,
                1.0,
            )
        })?);
        assert_eq!(weights.storage().version(), 0);
        assert_eq!(mom.storage().version(), 0);
        assert_eq!(var.storage().version(), 0);
        assert_eq!(work.storage().version(), 0);

        // Unaligned dimensions return Ok(false).
        for (rows, cols) in [(16, 32), (32, 48), (48, 64)] {
            assert!(!no_grad(|| {
                Tensor::try_muon_f32_cuda_step_(
                    &weights,
                    &mom,
                    &var,
                    &work,
                    &[&grad],
                    0,
                    rows,
                    cols,
                    0.95,
                    0.95,
                    0.02,
                    0.01,
                    &coeffs,
                    1,
                    1,
                    false,
                    0,
                    1.0,
                )
            })?);
        }

        // Aliasing among writable targets or between any writable target and grad is rejected.
        assert!(collect_muon_locks(&weights, &weights, &var, &work, &[&grad]).is_none());
        assert!(collect_muon_locks(&weights, &mom, &weights, &work, &[&grad]).is_none());
        assert!(collect_muon_locks(&weights, &mom, &var, &mom, &[&grad]).is_none());
        assert!(collect_muon_locks(&weights, &mom, &var, &work, &[&weights]).is_none());
        assert!(collect_muon_locks(&weights, &mom, &var, &work, &[&work]).is_none());

        // Distinct writable storages with shared read-only grad storage succeed in ascending ID order.
        let locks = collect_muon_locks(&work, &var, &mom, &weights, &[&grad, &grad])
            .expect("distinct writable storages with shared grad storage");
        assert_eq!(locks.len(), 5);
        let ids: Vec<u64> = locks.keys().copied().collect();
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
        Ok(())
    }
}
