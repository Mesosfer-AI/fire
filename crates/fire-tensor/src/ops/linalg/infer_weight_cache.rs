//! Automatic low-precision inference weight cache for CUDA `linear_fp32_grad` and
//! `qkv_linear_fp32_grad` when autograd is disabled (`no_grad` / `inference_mode`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use fire_types::{DType, Device, FireResult, Shape, Strides};

use crate::autograd::no_grad;
use crate::tensor::Tensor;

static CACHE_NON_EMPTY: AtomicBool = AtomicBool::new(false);

const MAX_SINGLE_ENTRIES: usize = 256;
const MAX_QKV_ENTRIES: usize = 128;

#[derive(Clone, PartialEq, Eq)]
struct SingleWeightKey {
    device: Device,
    storage_id: u64,
    storage_offset: usize,
    shape: Shape,
    strides: Strides,
    storage_version: usize,
    src_dt: DType,
    act_dt: DType,
}

#[derive(Clone, PartialEq, Eq)]
struct QkvWeightSliceKey {
    storage_id: u64,
    storage_offset: usize,
    storage_version: usize,
    strides: Strides,
    dtype: DType,
}

impl QkvWeightSliceKey {
    fn from_tensor(t: &Tensor) -> Self {
        Self {
            storage_id: t.storage_id(),
            storage_offset: t.storage_offset(),
            storage_version: t.storage_version(),
            strides: t.strides().clone(),
            dtype: t.dtype(),
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct QkvWeightKey {
    device: Device,
    q: QkvWeightSliceKey,
    k: QkvWeightSliceKey,
    v: QkvWeightSliceKey,
    dq: usize,
    dk: usize,
    dv: usize,
    d: usize,
    act_dt: DType,
}

impl QkvWeightKey {
    fn has_older_storage(&self, storage_id: u64, current_version: usize) -> bool {
        (self.q.storage_id == storage_id && self.q.storage_version < current_version)
            || (self.k.storage_id == storage_id && self.k.storage_version < current_version)
            || (self.v.storage_id == storage_id && self.v.storage_version < current_version)
    }
}

#[derive(Default)]
struct InferWeightCache {
    single: VecDeque<(SingleWeightKey, Tensor, Tensor)>,
    qkv: VecDeque<(QkvWeightKey, Tensor, Tensor)>,
}

static CACHE: OnceLock<Mutex<InferWeightCache>> = OnceLock::new();

fn cache_lock() -> &'static Mutex<InferWeightCache> {
    CACHE.get_or_init(|| Mutex::new(InferWeightCache::default()))
}

fn drain_matching<K>(
    entries: &mut VecDeque<(K, Tensor, Tensor)>,
    mut predicate: impl FnMut(&K) -> bool,
    dropped: &mut Vec<(Tensor, Tensor)>,
) {
    let mut idx = 0;
    while idx < entries.len() {
        if predicate(&entries[idx].0) {
            if let Some((_, low_w, wt)) = entries.remove(idx) {
                dropped.push((low_w, wt));
            }
        } else {
            idx += 1;
        }
    }
}

impl InferWeightCache {
    fn evict_stale_storage(
        &mut self,
        device: Device,
        storage_id: u64,
        current_version: usize,
        dropped: &mut Vec<(Tensor, Tensor)>,
    ) {
        drain_matching(
            &mut self.single,
            |k| {
                k.device == device
                    && k.storage_id == storage_id
                    && k.storage_version < current_version
            },
            dropped,
        );
        drain_matching(
            &mut self.qkv,
            |k| k.device == device && k.has_older_storage(storage_id, current_version),
            dropped,
        );
    }
}

/// Releases all cached low-precision inference weights across every device.
pub fn clear_inference_weight_cache() {
    let Some(lock) = CACHE.get() else {
        CACHE_NON_EMPTY.store(false, Ordering::Release);
        return;
    };
    let (old_single, old_qkv) = {
        let mut cache = lock.lock().unwrap_or_else(|e| e.into_inner());
        CACHE_NON_EMPTY.store(false, Ordering::Release);
        (
            std::mem::take(&mut cache.single),
            std::mem::take(&mut cache.qkv),
        )
    };
    drop((old_single, old_qkv));
}

/// Releases all cached low-precision inference weights for `device`.
pub fn clear_inference_weight_cache_for_device(device: Device) {
    purge_if_non_empty(device);
}

/// Fast-path training guard: drops cached inference weights on `device` when grad is enabled.
pub(crate) fn purge_if_non_empty(device: Device) {
    if !CACHE_NON_EMPTY.load(Ordering::Acquire) {
        return;
    }
    let Some(lock) = CACHE.get() else {
        return;
    };
    let mut dropped: Vec<(Tensor, Tensor)> = Vec::new();
    {
        let mut cache = lock.lock().unwrap_or_else(|e| e.into_inner());
        drain_matching(&mut cache.single, |k| k.device == device, &mut dropped);
        drain_matching(&mut cache.qkv, |k| k.device == device, &mut dropped);
        if cache.single.is_empty() && cache.qkv.is_empty() {
            CACHE_NON_EMPTY.store(false, Ordering::Release);
        }
    }
    drop(dropped);
}

/// Returns cached `(low_w, low_w.t())` for `weight` in `act_dt`, casting on miss outside the lock.
pub(crate) fn get_or_cast_single(weight: &Tensor, act_dt: DType) -> FireResult<(Tensor, Tensor)> {
    let key = SingleWeightKey {
        device: weight.device(),
        storage_id: weight.storage_id(),
        storage_offset: weight.storage_offset(),
        shape: weight.shape().clone(),
        strides: weight.strides().clone(),
        storage_version: weight.storage_version(),
        src_dt: weight.dtype(),
        act_dt,
    };
    let capture_ord = match key.device {
        Device::Cuda(ord) if fire_backend::is_cuda_stream_capturing(ord) => Some(ord),
        _ => None,
    };

    if let Some(lock) = CACHE.get() {
        let cache = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, low_w, wt)) = cache.single.iter().find(|(k, _, _)| k == &key) {
            let pair = (low_w.clone(), wt.clone());
            drop(cache);
            if let Some(ord) = capture_ord {
                fire_backend::pin_cuda_capture_resource(ord, Box::new(pair.0.clone()));
            }
            return Ok(pair);
        }
    }

    let (low_w, wt) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        let low_w = weight.to_dtype(act_dt)?;
        let wt = low_w.transpose(0, 1)?;
        Ok((low_w, wt))
    })?;

    // Never publish unexecuted capture-stream allocations into the global cache.
    if capture_ord.is_some() {
        return Ok((low_w, wt));
    }

    let mut dropped: Vec<(Tensor, Tensor)> = Vec::new();
    let result = {
        let mut cache = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
        if weight.storage_version() == key.storage_version {
            cache.evict_stale_storage(
                key.device,
                key.storage_id,
                key.storage_version,
                &mut dropped,
            );
            if let Some((_, existing_low, existing_wt)) =
                cache.single.iter().find(|(k, _, _)| k == &key)
            {
                let out = (existing_low.clone(), existing_wt.clone());
                dropped.push((low_w, wt));
                out
            } else {
                while cache.single.len() >= MAX_SINGLE_ENTRIES {
                    if let Some((_, old_low, old_wt)) = cache.single.pop_front() {
                        dropped.push((old_low, old_wt));
                    }
                }
                cache.single.push_back((key, low_w.clone(), wt.clone()));
                CACHE_NON_EMPTY.store(true, Ordering::Release);
                (low_w, wt)
            }
        } else {
            (low_w, wt)
        }
    };
    drop(dropped);
    Ok(result)
}

/// Returns cached concatenated `(low_w, low_w.t())` for `(w_q, w_k, w_v)` in `act_dt`.
pub(crate) fn get_or_cast_qkv(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    qkv_dims: (usize, usize, usize, usize),
    act_dt: DType,
    try_concat: impl FnOnce() -> Option<Tensor>,
) -> FireResult<(Tensor, Tensor)> {
    let (dq, dk, dv, d) = qkv_dims;
    let key = QkvWeightKey {
        device: w_q.device(),
        q: QkvWeightSliceKey::from_tensor(w_q),
        k: QkvWeightSliceKey::from_tensor(w_k),
        v: QkvWeightSliceKey::from_tensor(w_v),
        dq,
        dk,
        dv,
        d,
        act_dt,
    };

    let capture_ord = match key.device {
        Device::Cuda(ord) if fire_backend::is_cuda_stream_capturing(ord) => Some(ord),
        _ => None,
    };

    if let Some(lock) = CACHE.get() {
        let cache = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, low_w, wt)) = cache.qkv.iter().find(|(k, _, _)| k == &key) {
            let pair = (low_w.clone(), wt.clone());
            drop(cache);
            if let Some(ord) = capture_ord {
                fire_backend::pin_cuda_capture_resource(ord, Box::new(pair.0.clone()));
            }
            return Ok(pair);
        }
    }

    let (low_w, wt) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        let w_cat = try_concat()
            .map(Ok)
            .unwrap_or_else(|| Tensor::cat(&[w_q, w_k, w_v], 0))?;
        let low_w = w_cat.to_dtype(act_dt)?;
        drop(w_cat);
        let wt = low_w.transpose(0, 1)?;
        Ok((low_w, wt))
    })?;

    // Never publish unexecuted capture-stream allocations into the global cache.
    if capture_ord.is_some() {
        return Ok((low_w, wt));
    }

    let mut dropped: Vec<(Tensor, Tensor)> = Vec::new();
    let result = {
        let mut cache = cache_lock().lock().unwrap_or_else(|e| e.into_inner());
        if w_q.storage_version() == key.q.storage_version
            && w_k.storage_version() == key.k.storage_version
            && w_v.storage_version() == key.v.storage_version
        {
            cache.evict_stale_storage(
                key.device,
                key.q.storage_id,
                key.q.storage_version,
                &mut dropped,
            );
            if key.k.storage_id != key.q.storage_id {
                cache.evict_stale_storage(
                    key.device,
                    key.k.storage_id,
                    key.k.storage_version,
                    &mut dropped,
                );
            }
            if key.v.storage_id != key.q.storage_id && key.v.storage_id != key.k.storage_id {
                cache.evict_stale_storage(
                    key.device,
                    key.v.storage_id,
                    key.v.storage_version,
                    &mut dropped,
                );
            }
            if let Some((_, existing_low, existing_wt)) =
                cache.qkv.iter().find(|(k, _, _)| k == &key)
            {
                let out = (existing_low.clone(), existing_wt.clone());
                dropped.push((low_w, wt));
                out
            } else {
                while cache.qkv.len() >= MAX_QKV_ENTRIES {
                    if let Some((_, old_low, old_wt)) = cache.qkv.pop_front() {
                        dropped.push((old_low, old_wt));
                    }
                }
                cache.qkv.push_back((key, low_w.clone(), wt.clone()));
                CACHE_NON_EMPTY.store(true, Ordering::Release);
                (low_w, wt)
            }
        } else {
            (low_w, wt)
        }
    };
    drop(dropped);
    Ok(result)
}

#[cfg(test)]
pub(crate) fn cache_entry_counts() -> (usize, usize) {
    let Some(lock) = CACHE.get() else {
        return (0, 0);
    };
    let cache = lock.lock().unwrap_or_else(|e| e.into_inner());
    (cache.single.len(), cache.qkv.len())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;
    use std::sync::{Mutex, MutexGuard};

    use fire_types::{DType, Device, FireResult};

    use super::{
        cache_entry_counts, clear_inference_weight_cache, get_or_cast_qkv, get_or_cast_single,
        CACHE_NON_EMPTY,
    };
    use crate::autograd::{inference_mode, is_grad_enabled, no_grad};
    use crate::tensor::Tensor;

    static CACHE_TEST_MUTEX: Mutex<()> = Mutex::new(());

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

    struct CacheTestScope {
        _reset_on_drop: CacheResetGuard,
        _cuda: MockCudaGuard,
        _lock: MutexGuard<'static, ()>,
    }

    struct CacheResetGuard;

    impl Drop for CacheResetGuard {
        fn drop(&mut self) {
            clear_inference_weight_cache();
        }
    }

    impl CacheTestScope {
        fn enter(ordinal: usize) -> FireResult<Self> {
            let lock = CACHE_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            let cuda = MockCudaGuard::install(ordinal)?;
            clear_inference_weight_cache();
            Ok(Self {
                _reset_on_drop: CacheResetGuard,
                _cuda: cuda,
                _lock: lock,
            })
        }
    }

    #[test]
    fn no_grad_linear_and_qkv_hit_cache_with_identical_storage_and_output() -> FireResult<()> {
        let ordinal = 951usize;
        let _scope = CacheTestScope::enter(ordinal)?;
        let dev = Device::Cuda(ordinal);
        let ctx = fire_backend::cuda::ops_dispatch::cuda_context_for_ordinal(ordinal)?;

        let (rows, d, out_f, dq, dk, dv) = (2usize, 8usize, 6usize, 4usize, 4usize, 4usize);
        let x = Tensor::deterministic_sin(&[rows, d], 1.0, 0.5, Device::Cpu)?
            .to_device(dev)?
            .to_dtype(DType::F16)?;
        let w = Tensor::deterministic_sin(&[out_f, d], 2.0, 0.4, Device::Cpu)?.to_device(dev)?;
        let wq = Tensor::deterministic_sin(&[dq, d], 3.0, 0.4, Device::Cpu)?.to_device(dev)?;
        let wk = Tensor::deterministic_sin(&[dk, d], 4.0, 0.4, Device::Cpu)?.to_device(dev)?;
        let wv = Tensor::deterministic_sin(&[dv, d], 5.0, 0.4, Device::Cpu)?.to_device(dev)?;

        no_grad(|| -> FireResult<()> {
            let miss_alloc_start = ctx.memory_stats().alloc_calls;
            let y1 = x.linear_fp32_grad(&w, false)?;
            let miss_allocs = ctx.memory_stats().alloc_calls - miss_alloc_start;
            assert_eq!(cache_entry_counts(), (1, 0));

            let sid1 = get_or_cast_single(&w, DType::F16)?.0.storage_id();

            let hit_alloc_start = ctx.memory_stats().alloc_calls;
            let y2 = x.linear_fp32_grad(&w, false)?;
            let hit_allocs = ctx.memory_stats().alloc_calls - hit_alloc_start;
            assert_eq!(cache_entry_counts(), (1, 0));
            assert_eq!(get_or_cast_single(&w, DType::F16)?.0.storage_id(), sid1);
            assert_eq!(y1.to_f32_vec()?, y2.to_f32_vec()?);
            assert!(
                hit_allocs < miss_allocs,
                "expected single cache hit allocs ({hit_allocs}) < miss allocs ({miss_allocs})"
            );

            let qkv_miss_start = ctx.memory_stats().alloc_calls;
            let (q1, k1, v1) = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
            let qkv_miss_allocs = ctx.memory_stats().alloc_calls - qkv_miss_start;
            assert_eq!(cache_entry_counts(), (1, 1));

            let qkv_sid = get_or_cast_qkv(&wq, &wk, &wv, (dq, dk, dv, d), DType::F16, || None)?
                .0
                .storage_id();

            let qkv_hit_start = ctx.memory_stats().alloc_calls;
            let (q2, k2, v2) = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
            let qkv_hit_allocs = ctx.memory_stats().alloc_calls - qkv_hit_start;
            assert_eq!(cache_entry_counts(), (1, 1));
            let qkv_sid2 = get_or_cast_qkv(&wq, &wk, &wv, (dq, dk, dv, d), DType::F16, || None)?
                .0
                .storage_id();
            assert_eq!(qkv_sid2, qkv_sid);
            assert_eq!(q1.to_f32_vec()?, q2.to_f32_vec()?);
            assert_eq!(k1.to_f32_vec()?, k2.to_f32_vec()?);
            assert_eq!(v1.to_f32_vec()?, v2.to_f32_vec()?);
            assert!(
                qkv_hit_allocs < qkv_miss_allocs,
                "expected qkv hit allocs ({qkv_hit_allocs}) < miss allocs ({qkv_miss_allocs})"
            );

            let y_inf = inference_mode(|| x.linear_fp32_grad(&w, false))?;
            assert_eq!(cache_entry_counts(), (1, 1));
            assert_eq!(y1.to_f32_vec()?, y_inf.to_f32_vec()?);
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn inplace_weight_mutation_evicts_stale_entry_and_updates_output() -> FireResult<()> {
        let ordinal = 952usize;
        let _scope = CacheTestScope::enter(ordinal)?;
        let dev = Device::Cuda(ordinal);

        let (rows, d, out_f) = (2usize, 4usize, 3usize);
        let x = Tensor::full(&[rows, d], 1.0, dev)?.to_dtype(DType::F16)?;
        let w = Tensor::full(&[out_f, d], 1.0, dev)?;
        let w_two = Tensor::full(&[out_f, d], 2.0, dev)?;
        let w_delta = Tensor::full(&[out_f, d], 0.5, dev)?;

        let wq = Tensor::full(&[out_f, d], 1.0, dev)?;
        let wk = Tensor::full(&[out_f, d], 1.0, dev)?;
        let wv = Tensor::full(&[out_f, d], 1.0, dev)?;

        no_grad(|| -> FireResult<()> {
            let y1 = x.linear_fp32_grad(&w, false)?;
            assert_eq!(cache_entry_counts(), (1, 0));
            assert_eq!(y1.to_f32_vec()?, vec![4.0; rows * out_f]);
            let sid_v0 = get_or_cast_single(&w, DType::F16)?.0.storage_id();

            w.copy_(&w_two)?;
            let y2 = x.linear_fp32_grad(&w, false)?;
            assert_eq!(cache_entry_counts(), (1, 0));
            assert_ne!(get_or_cast_single(&w, DType::F16)?.0.storage_id(), sid_v0);
            assert_eq!(y2.to_f32_vec()?, vec![8.0; rows * out_f]);

            let sid_v1 = get_or_cast_single(&w, DType::F16)?.0.storage_id();
            let _ = w.add_(&w_delta, 1.0)?;
            let y3 = x.linear_fp32_grad(&w, false)?;
            assert_eq!(cache_entry_counts(), (1, 0));
            assert_ne!(get_or_cast_single(&w, DType::F16)?.0.storage_id(), sid_v1);
            assert_eq!(y3.to_f32_vec()?, vec![10.0; rows * out_f]);

            let (q1, k1, v1) = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
            assert_eq!(cache_entry_counts(), (1, 1));
            assert_eq!(k1.to_f32_vec()?, vec![4.0; rows * out_f]);

            let _ = wk.add_(&w_delta, 2.0)?;
            let (q2, k2, v2) = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
            assert_eq!(cache_entry_counts(), (1, 1));
            assert_eq!(q1.to_f32_vec()?, q2.to_f32_vec()?);
            assert_eq!(v1.to_f32_vec()?, v2.to_f32_vec()?);
            assert_eq!(k2.to_f32_vec()?, vec![8.0; rows * out_f]);
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn grad_enabled_linear_and_qkv_purge_inference_cache() -> FireResult<()> {
        let ordinal = 953usize;
        let _scope = CacheTestScope::enter(ordinal)?;
        let dev = Device::Cuda(ordinal);

        let (rows, d, out_f) = (2usize, 4usize, 3usize);
        let x = Tensor::full(&[rows, d], 1.0, dev)?.to_dtype(DType::F16)?;
        let w = Tensor::full(&[out_f, d], 1.0, dev)?;
        let wq = Tensor::full(&[out_f, d], 1.0, dev)?;
        let wk = Tensor::full(&[out_f, d], 1.0, dev)?;
        let wv = Tensor::full(&[out_f, d], 1.0, dev)?;

        no_grad(|| -> FireResult<()> {
            let _ = x.linear_fp32_grad(&w, false)?;
            let _ = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
            Ok(())
        })?;
        assert_eq!(cache_entry_counts(), (1, 1));
        assert!(CACHE_NON_EMPTY.load(Ordering::Acquire));

        assert!(is_grad_enabled());
        let _ = x.linear_fp32_grad(&w, false)?;
        assert_eq!(cache_entry_counts(), (0, 0));
        assert!(!CACHE_NON_EMPTY.load(Ordering::Acquire));

        no_grad(|| -> FireResult<()> {
            let _ = x.linear_fp32_grad(&w, false)?;
            let _ = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
            Ok(())
        })?;
        assert_eq!(cache_entry_counts(), (1, 1));

        let _ = x.qkv_linear_fp32_grad(&wq, &wk, &wv)?;
        assert_eq!(cache_entry_counts(), (0, 0));
        assert!(!CACHE_NON_EMPTY.load(Ordering::Acquire));
        Ok(())
    }
}
